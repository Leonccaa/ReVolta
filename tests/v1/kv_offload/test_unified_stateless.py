# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Units without STATE groups: window (DRAFT) pages plus the MAIN chain.

Models whose only non-main groups are sliding windows (no Mamba state) store
the last window of each group at a boundary. These tests cover building such
a unit, writing it to SSD, restoring it after a restart byte for byte,
latest-only reclaim, an incomplete manifest, and the scheduler build path.
"""

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.v1.kv_offload.test_host_page_ssd import ROW, key, options, payload
from tests.v1.kv_offload.test_unified_latest import env_point
from tests.v1.kv_offload.test_unified_ssd_transactions import LAYOUT, UnitEnv
from tests.v1.kv_offload.test_unified_units import (
    assert_conserved,
    complete_boundary,
    manager,
    publish,
)
from vllm.utils.hashing import sha256
from vllm.v1.kv_offload.host.page_table import HostPageTable, PageHandle, PageKind
from vllm.v1.kv_offload.host.persist import HostPageSsd
from vllm.v1.kv_offload.unified.units import UnitIndex, VariantOffer

pytestmark = pytest.mark.cpu_test
WINDOW_GROUPS = (1, 2, 3)


class StatelessEnv(UnitEnv):
    """UnitEnv whose groups 1-3 are windows and which has no STATE group."""

    def __init__(self, root, pages=60, latest_only=False):
        # Same wiring as UnitEnv.__init__, with the group kinds set before the
        # SSD store scans committed manifests.

        self.table = HostPageTable(pages, num_workers=1)
        self.backing = bytearray(pages * ROW)
        self.manager = manager(pages=pages, workers=1)
        self.manager.attached = False
        self.manager.latest_only = latest_only
        self.manager.attach(SimpleNamespace(host_pages=self.table, elastic=False))
        self.manager.kind_by_group = dict.fromkeys(WINDOW_GROUPS, PageKind.DRAFT)
        view = memoryview(self.backing).cast("B", shape=[pages, ROW])
        spec, opts = options(root, write_delay_s=300)
        self.clock = time.monotonic
        self.ssd = HostPageSsd(self.table, view, spec, LAYOUT, opts, clock=self.clock)
        self.manager.attach_ssd(self.ssd)
        self.store = self.ssd.unit_store

    def variant(self, boundary=5):  # type: ignore[override]
        main = [key(i) for i in range(boundary)] + [key(boundary)]
        drafts = [key(boundary - j, g) for g in WINDOW_GROUPS for j in (1, 0)]
        for n, k in enumerate(drafts + main):
            if self.table.lookup(k) is None:
                h = publish(self.table, k, self.table.kind_for_key(k))
                self.backing[h.page_id * ROW : (h.page_id + 1) * ROW] = payload(n)
        b = self.manager.units.begin(sha256(boundary), drafts)
        assert self.manager.units.finish(b.uid, b.gen)
        length = len(main) * 16
        unit = self.manager.units.register(
            VariantOffer(
                b.uid,
                b.gen,
                sha256(boundary),
                tuple(main),
                length,
                length,
                (length - 32, length),
            )
        )
        assert unit is not None
        return unit

    def row(self, k):
        h = self.table.lookup(k)
        return bytes(self.backing[h.page_id * ROW : (h.page_id + 1) * ROW])


def snapshot(env, unit):
    return {k: env.row(k) for k in unit.keys}


def test_build_persist_and_restore_identical_bytes(tmp_path):
    writer = StatelessEnv(tmp_path)
    unit = writer.variant(5)
    assert not any(writer.table.kind_for_key(k) == PageKind.STATE for k in unit.keys)
    assert not writer.manager.units.interior(unit)
    expected = snapshot(writer, unit)
    writer.persist(unit)
    doc = writer.store.document(unit)
    assert doc["state"] == {} and len(doc["draft"]) == 6
    writer.ssd.close(io_grace_s=5)

    reader = StatelessEnv(tmp_path)
    try:
        assert unit.uid in reader.manager.units.units
        assert unit.uid in reader.store.manifests
        assert reader.manager.units.cold_recoverable(unit.uid)
        got = reader.ssd.prefetch("restart", [key(i) for i in range(6)])
        assert set(got) == set(unit.keys)
        assert reader.settle(lambda: not reader.ssd.waiting("restart"))
        assert snapshot(reader, unit) == expected
        reader.ssd.cancel("restart")
        assert_conserved(reader.manager)
    finally:
        reader.ssd.close(io_grace_s=5)


def test_manifest_missing_a_window_page_is_not_restored(tmp_path):
    """Design C4: a manifest that lists fewer window pages than its
    descriptors is an incomplete unit after a restart, not a hit."""
    writer = StatelessEnv(tmp_path)
    unit = writer.variant(5)
    writer.persist(unit)
    path = Path(writer.store.manifest_path(unit))
    writer.ssd.close(io_grace_s=5)
    record = json.loads(path.read_text())
    record["draft"] = record["draft"][1:]
    path.write_text(json.dumps(record))

    reader = StatelessEnv(tmp_path)
    try:
        assert unit.uid not in reader.store.manifests
        assert reader.store.events["bad_manifests"] == 1
    finally:
        reader.ssd.close(io_grace_s=5)


def test_manager_builds_a_stateless_unit():
    """The scheduler path: begin_boundary accepts window pages only when the
    layout has no STATE group, and still refuses them when it has one."""
    qfn = manager()
    assert qfn.begin_boundary("r", sha256(1), [key(1, 2)]) is None
    hy4 = manager()
    hy4.kind_by_group = {1: PageKind.DRAFT, 2: PageKind.DRAFT}
    b = complete_boundary(hy4, 1, [key(1, 1), key(1, 2)])
    unit = hy4.units.units[b.uid]
    assert unit.complete
    assert all(hy4.kind(k) == PageKind.DRAFT for k in unit.keys)
    assert_conserved(hy4)


def test_latest_only_reclaims_old_boundary(tmp_path):
    env = StatelessEnv(tmp_path, pages=100, latest_only=True)
    env.manager.spec.unified_frame_bytes = ROW

    try:
        old = env_point(env, 2)
        new = env_point(env, 4)
        env.manager.retention.step()
        assert old.parent not in env.manager.units.units
        assert new.parent in env.manager.units.units
        assert env.manager.events["superseded_revoked"] == 1
        assert not env.manager.is_ready_resident(key(2, 1))
        assert_conserved(env.manager)
    finally:
        env.ssd.close(io_grace_s=5)


def test_state_component_still_needs_the_boundary_hash():
    """Allowing units without STATE must not loosen the STATE identity check:
    a STATE page from another boundary is still refused, with or without
    window pages beside it."""
    units = UnitIndex()
    state, window = key(1, 1), key(1, 2)
    units.cpu_ready(state, PageHandle(1, 0), PageKind.STATE)
    units.cpu_ready(window, PageHandle(2, 0), PageKind.DRAFT)
    for keys in ([state], [state, window]):
        with pytest.raises(ValueError, match="STATE"):
            units.begin(sha256(2), keys)
    b = units.begin(sha256(1), [state, window])
    assert units.finish(b.uid, b.gen)
