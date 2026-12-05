# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefill lane's host-history view next to the main store, CPU interpreter.

The main store decodes while the lane view prefills another request chunk by
chunk (staged writes, union windows) on the shared-region IDs lent to its
job. Both arms of every step must match the GPU arm bit for bit, host pages
must equal the paged cache, and neither side's runner state may change while
the other one runs.
"""

import contextlib
import os
from typing import Any

import pytest
import torch

from vllm.models.qwen4_exp.nvidia.host_kv.history import HostHistoryRunnerView

from .test_host_kv_forward import _cpu_kernels as _forward_cpu_kernels  # noqa: F401
from .test_host_kv_history import (
    DIM,
    HEADS,
    SCALES,
    _bits,
    _interpreter_boolean_comparison,  # noqa: F401  (autouse fixture)
)
from .test_host_kv_shared_region import K, SharedEngine, _shared_shape
from .test_host_kv_union import UnionEngine, _history

pytestmark = pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1",
    reason="The host KV kernels run on the CPU interpreter here",
)

RUNNER_TENSORS = (
    "group_to_slot",
    "slot_owner",
    "age",
    "clock",
    "eviction_hand",
    "wanted",
    "wanted_groups",
    "wanted_count",
    "miss_groups",
    "miss_slots",
    "miss_count",
    "victim_slots",
    "victim_counts",
    "indices",
    "staging",
    "write_stage",
    "write_targets",
)


def _raw(x: torch.Tensor) -> torch.Tensor:
    return _bits(x.reshape(-1)).clone()


def _snapshot(state) -> dict[str, torch.Tensor]:
    out = {
        name: _raw(getattr(state, name))
        for name in RUNNER_TENSORS
        if getattr(state, name) is not None
    }
    out.update({f"union_scratch.{k}": _raw(v) for k, v in state.union_scratch.items()})
    return out


def _assert_unchanged(state, before: dict[str, torch.Tensor]) -> None:
    after = _snapshot(state)
    for name, value in before.items():
        assert torch.equal(after[name], value), name


class LaneEngine(SharedEngine, UnionEngine):
    """Shared-region engine with a lane view; ``lane()`` runs the engine's
    writes and steps on the view, as the lane runner does on its thread."""

    store: Any
    layer: Any
    inuse: set[int]
    free: list[int]

    def __init__(self, shape, *, seed=7):
        self.lent: list[int] = []
        SharedEngine.__init__(self, shape, seed=seed)
        self.grouped_mock = False
        self.results = []
        self.main_store, self.main_layer = self.store, self.layer
        self.view = HostHistoryRunnerView(self.store)

    @contextlib.contextmanager
    def lane(self):
        self.store, self.layer = self.view, self.view.layer("l1")
        try:
            yield
        finally:
            self.store, self.layer = self.main_store, self.main_layer

    def hot_slots(self) -> int:
        return super().hot_slots() - len(self.lent) * K

    def check_roles(self):
        # Lent IDs are claimed: reserved in the main store.
        inuse = self.inuse
        self.inuse = inuse | set(self.lent)
        try:
            super().check_roles()
        finally:
            self.inuse = inuse

    def write(self, req, positions):
        # Engine.write with a staged plan prepared on the running side.
        self.ensure_blocks(req, positions[-1] + 1)
        key = torch.randn((len(positions), HEADS, DIM), generator=self.gen).half()
        value = torch.randn(key.shape, generator=self.gen).half()
        slots = [self.slot(req, p) if self.owned(p) else -1 for p in positions]
        self.store.prepare_write(slots)
        self.layer.write(
            key,
            value,
            torch.tensor(slots, dtype=torch.int64),
            "fp8_e4m3" if self.e4m3 else "auto",
            torch.tensor(SCALES.key),
            torch.tensor(SCALES.value),
        )
        k_enc, v_enc = self.store.staging[: len(positions), :, 0].unbind(1)
        for row, slot in enumerate(slots):
            if slot >= 0:
                self.paged[slot // 16, 0, slot % 16] = k_enc[row]
                self.paged[slot // 16, 1, slot % 16] = v_enc[row]
        self.length[req] = max(self.length.get(req, 0), positions[-1] + 1)

    def union_step(self, rows, **kw):
        self.scribble()
        kw.setdefault("capacity", self.store.available_slots)
        out = UnionEngine.union_step(self, rows, **kw)
        if self.store is self.main_store:
            self.check_roles()
        return out

    # -- scheduler and worker step heads around a lane job ------------------
    def admit(self, req, end, num_lent):
        self.ensure_blocks(req, end)  # allocate, claim, zero, begin
        self.lent = [self.free.pop(0) for _ in range(num_lent)]
        self.main_store.apply_roles([], self.lent)
        self.main_store.set_step_plan(self.hot_slots(), None)
        self.view.begin_job(self.lent)

    def settle(self):
        self.main_store.apply_roles(self.lent, [])
        self.free = self.lent + self.free
        self.lent = []
        self.main_store.set_step_plan(self.hot_slots(), None)

    def decode(self, req):
        self.write(req, [self.length[req]])
        return self.union_step([(req, self.length[req] - 1)])


def run_interleaved(engine: LaneEngine, *, end=120, chunk=20, num_lent=6):
    _history(engine, reqs=("a",), lengths=(90,))
    engine.decode("a")
    engine.admit("L", end, num_lent)
    for lo in range(0, end, chunk):
        hi = min(lo + chunk, end)
        lane_before = _snapshot(engine.view)
        engine.decode("a")
        _assert_unchanged(engine.view, lane_before)
        main_before = _snapshot(engine.main_store)
        with engine.lane():
            engine.write("L", list(range(lo, hi)))
            engine.union_step([("L", q) for q in range(lo, hi)])
        _assert_unchanged(engine.main_store, main_before)
    engine.settle()
    # The main path takes the request over and reads what the lane wrote.
    for _ in range(3):
        engine.write("L", [engine.length["L"]])
        engine.write("a", [engine.length["a"]])
        engine.union_step(
            [("L", engine.length["L"] - 1), ("a", engine.length["a"] - 1)]
        )
    return engine


@pytest.mark.parametrize("e4m3", [True, False])
def test_lane_view_interleaves_with_the_main_store(e4m3):
    shape = _shared_shape(
        e4m3, blocks=60, prefill_gather="union", staged_writethrough=True
    )
    engine = run_interleaved(LaneEngine(shape, seed=5))
    levels = {r.level for r in engine.results}
    assert "l2" in levels or "l3_groups" in levels or len(levels) > 1


def test_begin_job_frees_only_the_lent_slots():
    engine = LaneEngine(_shared_shape(blocks=12))
    view, s = engine.view, engine.shape
    view.group_to_slot.fill_(3)
    view.wanted.fill_(1)
    view.begin_job([2, 5])
    owner = view.slot_owner
    free = torch.zeros_like(owner, dtype=torch.bool)
    for hid in (2, 5):
        free[:, hid * K : (hid + 1) * K] = True
    assert (owner[free] == -1).all() and (owner[~free] == -2).all()
    assert (view.group_to_slot == -1).all() and not view.wanted.any()
    assert view.available_slots == 2 * K
    # Shared with the main store, the rest is the view's own.
    store = engine.main_store
    assert view.page_of is store.page_of and view.ready is store.ready
    assert view.hot is store.hot and view.layer("l1").hot is store.layer("l1").hot
    assert view.layer("l1").store is view
    for name in RUNNER_TENSORS:
        mine, main = getattr(view, name), getattr(store, name)
        if mine is not None:
            assert mine.data_ptr() != main.data_ptr(), name
    assert s.slots_per_block == K
