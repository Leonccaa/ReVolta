# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``host_hot_mode=shared``: one hot map for the main store and the prefill
lane view, partitioned by history ID, CPU interpreter.

Reads are checked column by column against the host page bytes (and, in the
interleaved runs, against the GPU arm bit for bit). Kernel-granularity
interleavings run one stream's whole fill inside the other's, or change the
copy source between the other's collect and install.
"""

import contextlib
import functools
import os
from typing import Any
from unittest import mock

import pytest
import torch

from vllm.models.qwen4_exp.nvidia.host_kv import history_kernels as hk
from vllm.models.qwen4_exp.nvidia.host_kv import kernels
from vllm.models.qwen4_exp.nvidia.host_kv.history import HostHistoryStore
from vllm.triton_utils import tl, triton

from . import test_host_kv_shared_region as shared_region
from .test_host_kv_forward import _cpu_kernels as _forward_cpu_kernels  # noqa: F401
from .test_host_kv_history import (
    KBS,
    _bits,
    _interpreter_boolean_comparison,  # noqa: F401  (autouse fixture)
    _prefill,
)
from .test_host_kv_lane_view import LaneEngine
from .test_host_kv_shared_region import K, _shared_shape
from .test_host_kv_union import _history

pytestmark = pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1",
    reason="The host KV kernels run on the CPU interpreter here",
)

OK, FAIL, INVALIDATE, ORPHAN = range(4)


class _NoOrphans:
    """A layer as the union engine's map checks see it: orphans (an owner
    whose group maps to another slot, by design in shared mode) read as
    free. Everything else is the layer's own."""

    def __init__(self, layer):
        self._layer = layer

    def __getattr__(self, name):
        return getattr(self._layer, name)

    @property
    def slot_owner(self):
        owner = self._layer.slot_owner
        slots = torch.arange(owner.numel(), dtype=owner.dtype)
        mapped = self._layer.group_to_slot[owner.clamp(min=0).long()]
        return torch.where((owner >= 0) & (mapped != slots), -1, owner)


class SharedLaneEngine(LaneEngine):
    """LaneEngine on a shared hot map: lent IDs move partitions instead of
    being claimed. Layer 0 (the counted layer) is the one exercised."""

    store: Any
    layer: Any
    main_store: Any
    main_layer: Any
    view: Any
    lent: list[int]
    free: list[int]
    inuse: set[int]

    def __init__(self, shape, *, seed=7):
        assert shape.hot_mode == "shared"
        with mock.patch.object(
            shared_region,
            "HostHistoryStore",
            functools.partial(HostHistoryStore, store_metrics=True),
        ):
            super().__init__(shape, seed=seed)
        self.main_layer = self.layer = self.store.layer("l0")

    @contextlib.contextmanager
    def side(self, main: bool):
        before = self.store, self.layer
        if main:
            self.store, self.layer = self.main_store, self.main_layer
        else:
            self.store, self.layer = self.view, self.view.layer("l0")
        try:
            yield
        finally:
            self.store, self.layer = before

    def lane(self):
        return self.side(False)

    def lend(self, ids):
        self.lent += list(ids)
        self.free = [b for b in self.free if b not in ids]
        self.main_store.apply_roles([], [], lend=list(ids))
        self.main_store.set_step_plan(self.hot_slots(), None)
        return list(ids)

    def admit(self, req, end, num_lent):
        self.ensure_blocks(req, end)
        return self.lend(self.free[:num_lent])

    def settle(self):
        self.main_store.apply_roles([], [], unlend=self.lent)
        self.free = self.lent + self.free
        self.lent = []
        self.main_store.set_step_plan(self.hot_slots(), None)

    def check_roles(self):
        owner = self.main_store.slot_owner
        for block in [0, *self.inuse]:
            assert (owner[:, block * K : (block + 1) * K] == -2).all()
        for block in set(range(1, self.shape.num_blocks)) - self.inuse:
            assert (owner[:, block * K : (block + 1) * K] >= -1).all()
        assert self.main_store.check_shared_invariants() == 0

    def union_step(self, rows, **kw):
        real = self.layer
        self.layer = _NoOrphans(real)
        try:
            return super().union_step(rows, **kw)
        finally:
            self.layer = real

    def stats(self) -> list[int]:
        return self.main_store.shared_stats.tolist()


def _engine(blocks=40, **kwargs) -> SharedLaneEngine:
    shape = _shared_shape(blocks=blocks, hot_mode="shared", **kwargs)
    return SharedLaneEngine(shape, seed=5)


def _read(engine, rows, *, decode=False) -> dict[int, int]:
    """Gather ``rows`` on the engine's current side; every selected column
    must read its group's slot holding exactly the host page bytes. Returns
    each read group's slot."""
    store, layer = engine.store, engine.layer
    reqs = sorted({r for r, _ in rows})
    table = engine.table(reqs)
    seq_lens = torch.tensor([engine.length[r] for r in reqs], dtype=torch.int32)
    token_to_req = torch.tensor([reqs.index(r) for r, _ in rows], dtype=torch.int32)
    selection = torch.tensor(
        [engine.selection(r, q) for r, q in rows], dtype=torch.int32
    )
    hot = layer.gather(selection, token_to_req, table, seq_lens, decode=decode)
    used: dict[int, int] = {}
    for row, ids in enumerate(hot.tolist()):
        for col, hot_id in enumerate(ids):
            token = int(selection[row, col])
            if token < 0:
                assert hot_id == -1
                continue
            kb = int(table[int(token_to_req[row]), token // KBS])
            gid = kb * (KBS // 4) + token % KBS // 4
            slot = hot_id // 4
            assert int(layer.slot_owner[slot]) == gid
            page = int(store.page_of[kb])
            assert torch.equal(
                _bits(layer.hot[slot, :, token % 4]),
                _bits(layer.host_view[page, 0, :, token % KBS]),
            )
            assert used.setdefault(gid, slot) == slot
    return used


def _lane_part(engine, slot) -> int:
    return int(engine.main_store.lane_part[slot // K])


def _misses(store) -> set[int]:
    return set(store.miss_groups[: int(store.miss_count)].tolist())


def _ids_of(slots) -> set[int]:
    return {slot // K for slot in slots}


@triton.jit
def _bucket_probe(Out, Wanted, Owner, Age, Clock, Resolved, Part,
                  S: tl.constexpr, KPB: tl.constexpr, MINE: tl.constexpr,
                  B: tl.constexpr):  # fmt: skip
    x = tl.program_id(0) * B + tl.arange(0, B)
    bucket = kernels.shared_victim_bucket(
        x, Wanted, Owner, Age, Clock, Resolved, Part, S, KPB, MINE
    )
    tl.store(Out + x, bucket, x < S)


def _buckets(store, layer) -> torch.Tensor:
    """The selector's victim bucket of every slot as the store sees it now
    (3: not a victim)."""
    n = layer.slot_owner.numel()
    out = torch.empty(n, dtype=torch.int32)
    _bucket_probe[(triton.cdiv(n, 256),)](
        out, store.wanted, layer.slot_owner, layer.age, layer.clock,
        store.resolved, store.part_mask, n, K, store.part_mine, 256,
    )  # fmt: skip
    return out


# ----- cross-partition hits ------------------------------------------------


@pytest.mark.parametrize("decode", [False, True])
def test_cross_hit_migrates_and_back(decode):
    e = _engine()
    _prefill(e, "a", 0, 40)
    main = _read(e, [("a", 39)], decode=decode)
    lent = e.lend([b for b in e.free if b not in _ids_of(main.values())][:6])
    e.view.begin_job(lent)
    with e.lane():
        lane = _read(e, [("a", 39)], decode=decode)
    m = e.main_layer
    for gid, slot in main.items():
        if gid not in lane:
            continue
        # The lane copied main's slot into its own; main's is an orphan.
        assert _lane_part(e, lane[gid]) == 1
        assert int(m.group_to_slot[gid]) == lane[gid]
        assert int(m.slot_owner[slot]) == gid
    assert e.stats()[OK] >= len(set(main) & set(lane)) > 0
    assert e.stats()[FAIL] == 0
    # Main reading them again migrates back into new main slots.
    again = _read(e, [("a", 39)], decode=decode)
    both = set(main) & set(lane) & set(again)
    for gid in both:
        assert _lane_part(e, again[gid]) == 0 and again[gid] != main[gid]
        assert int(m.group_to_slot[gid]) == again[gid]
    # Occupancy counts what the capacity counts: main-partition slots their
    # group maps to (not orphans, not the lane's).
    meter = e.main_store.hot_metrics
    meter.harvest(1, m.slot_owner)
    mapped = m.group_to_slot[m.group_to_slot >= 0].long()
    assert meter.harvest(2, m.slot_owner)[3] == int(
        (e.main_store.lane_part[mapped // K] == 0).sum()
    )
    # Main's old copies are orphans now: victims for its next eviction.
    orphan_ids = _ids_of(main.values())
    e.free = [b for b in e.free if b not in orphan_ids] + [
        b for b in e.free if b in orphan_ids
    ]
    _prefill(e, "b", 0, 30)
    _read(e, [("b", 29)])
    orphans = [main[g] for g in both]
    assert orphans and (_buckets(e.main_store, m)[orphans] != 3).all()
    assert e.main_store.check_shared_invariants() == 0


@pytest.mark.parametrize("odd", [True, False])
def test_seqlock_failure_reads_the_host(odd):
    e = _engine()
    _prefill(e, "a", 0, 40)
    main = _read(e, [("a", 39)])
    lent = e.lend([b for b in e.free if b not in _ids_of(main.values())][:6])
    e.view.begin_job(lent)
    m = e.main_layer
    for slot in (m.slot_owner >= 0).nonzero().flatten().tolist():
        if odd:
            m.slot_version[slot] += 1  # an install in flight
        else:
            m.slot_owner[slot] = -1  # replaced since the collect
            m.hot[slot] = 0
    with e.lane():
        lane = _read(e, [("a", 39)])
    # Tails migrate too: at least the selected groups both sides read.
    assert e.stats()[FAIL] >= len(set(main) & set(lane)) > 0
    assert e.stats()[OK] == 0


# ----- kernel-granularity interleavings -------------------------------------


@pytest.mark.parametrize("main_first", [True, False])
def test_other_stream_migrates_between_fill_and_remap(main_first, monkeypatch):
    e = _engine()
    _prefill(e, "a", 0, 40)
    lent = e.lend(e.free[:8])
    e.view.begin_job(lent)
    inner: dict[int, int] = {}

    with e.side(main_first):
        layer = e.layer
        fill = layer._fill_from_marks

        def fill_then_other(**kw):
            fill(**kw)
            with e.side(not main_first):
                inner.update(_read(e, [("a", 39)]))

        monkeypatch.setattr(layer, "_fill_from_marks", fill_then_other)
        outer = _read(e, [("a", 39)])
    # The inner read copied the outer's slots; the outer still attended its
    # own slots (checked in _read), not the live map.
    common = set(outer) & set(inner)
    assert common and e.stats()[OK] >= len(common)
    for gid in common:
        assert outer[gid] != inner[gid]
        assert int(e.main_layer.group_to_slot[gid]) == inner[gid]


def test_source_evicted_between_collect_and_install_reads_the_host(monkeypatch):
    e = _engine()
    _prefill(e, "a", 0, 40)
    main = _read(e, [("a", 39)])
    lent = e.lend([b for b in e.free if b not in _ids_of(main.values())][:6])
    e.view.begin_job(lent)
    m, view = e.main_layer, e.view
    collect = hk.collect_misses_shared
    evicted: list[int] = []

    class Hook:
        def __getitem__(self, grid):
            def run(*args, **kwargs):
                collect[grid](*args, **kwargs)
                # Main installs other groups into the lane's copy sources.
                n = int(view.miss_count)
                for src in view.miss_src[:n].tolist():
                    if src >= 0:
                        gid = int(m.slot_owner[src])
                        m.slot_version[src] += 2
                        m.slot_owner[src] = e.shape.num_groups - 1 - len(evicted)
                        m.group_to_slot[gid] = -1
                        m.hot[src] = 0x5A
                        evicted.append(src)

            return run

    monkeypatch.setattr(hk, "collect_misses_shared", Hook())
    with e.lane():
        _read(e, [("a", 39)])
    assert evicted and e.stats()[FAIL] == len(evicted) and e.stats()[OK] == 0


# ----- roles ----------------------------------------------------------------


def test_lend_and_unlend_keep_residents_for_the_handoff():
    e = _engine()
    _prefill(e, "a", 0, 40)
    main = _read(e, [("a", 39)])
    # Lend IDs that hold main's residents: the lane hits them in place.
    held = sorted(_ids_of(main.values()))[:4]
    lent = e.lend(held + [b for b in e.free if b not in held][: 10 - len(held)])
    assert (e.main_layer.age.view(-1, K)[lent] == 0).all()
    e.view.begin_job(lent)
    with e.lane():
        lane = _read(e, [("a", 39)])
    kept = {g: s for g, s in main.items() if s // K in lent}
    assert kept and all(lane[g] == s for g, s in kept.items() if g in lane)
    assert not _misses(e.view) & set(kept)
    # The lane prefills L in its slots; unlend hands them to main as is.
    e.ensure_blocks("L", 30)
    with e.lane():
        _prefill(e, "L", 0, 30)
        lane = _read(e, [("L", 29)])
    in_lent = {g: s for g, s in lane.items() if s // K in lent}
    assert in_lent
    e.settle()
    clock = int(e.main_layer.clock)
    assert all(int(e.main_layer.age[s]) == clock for s in in_lent.values())
    after = _read(e, [("L", 29)])
    assert all(after[g] == s for g, s in in_lent.items() if g in after)
    assert not _misses(e.main_store) & set(in_lent)
    assert e.main_store.check_shared_invariants() == 0


def test_claim_unmaps_and_holds_an_odd_version_until_donated():
    e = _engine()
    _prefill(e, "a", 0, 40)
    main = _read(e, [("a", 39)])
    hid = next(iter(_ids_of(main.values()) - set(e.inuse)))
    span = slice(hid * K, (hid + 1) * K)
    groups = [g for g, s in main.items() if s // K == hid]
    store = e.main_store
    store.apply_roles([], [hid])
    assert (store.slot_owner[:, span] == -2).all()
    assert (store.slot_version[:, span] % 2 == 1).all()
    assert (store.group_to_slot[0][groups] == -1).all()
    assert store.check_shared_invariants() == 0
    store.apply_roles([hid], [])
    assert (store.slot_owner[:, span] == -1).all()
    assert (store.slot_version[:, span] % 2 == 0).all()


def test_retired_lane_slot_is_an_orphan_only_the_lane_reclaims():
    e = _engine()
    e.ensure_blocks("L", 30)
    lent = e.lend(e.free[:8])
    e.view.begin_job(lent)
    with e.lane():
        _prefill(e, "L", 0, 30)
        lane = _read(e, [("L", 29)])
    block = e.blocks["L"][0]
    gids = {g: s for g, s in lane.items() if g // (KBS // 4) == block}
    assert gids
    e.main_store.begin_blocks([block])  # the block is reallocated
    m = e.main_layer
    for gid, slot in gids.items():
        assert int(m.group_to_slot[gid]) == -1 and int(m.slot_owner[slot]) == gid
    slots = list(gids.values())
    _prefill(e, "a", 0, 40)
    _read(e, [("a", 39)])
    assert (_buckets(e.main_store, m)[slots] == 3).all()
    _prefill(e, "b", 0, 20)
    with e.lane():
        _read(e, [("b", 19)])
        assert (_buckets(e.view, e.layer)[slots] != 3).all()


def test_two_lane_jobs_alternate_and_one_settles():
    """Jobs A and B take turns on the lane (A, B, A); A settles and its IDs
    return to main while B continues. Every read resolves to the job's own
    lent slots holding the host bytes (``_read``); B reaches A's former
    slots only through a seqlock copy; main adopts A's residents."""
    e = _engine(blocks=80)
    _prefill(e, "s", 0, 20)  # main history both jobs read
    for req in ("A", "B"):
        e.ensure_blocks(req, 40)
    ids = {"A": e.lend(e.free[:10]), "B": e.lend(e.free[:10])}
    view = e.view
    saved: dict[str, Any] = {}

    def run(job, lo, hi, rows):
        if job in saved:
            view.restore_job(saved[job])
        else:
            view.begin_job(ids[job])
        with e.lane():
            _prefill(e, job, lo, hi)
            used = _read(e, rows)
        saved[job] = view.save_job()
        assert _ids_of(used.values()) <= set(ids[job])
        return used

    run("A", 0, 20, [("A", 19), ("s", 19)])
    run("B", 0, 20, [("B", 19)])
    a = run("A", 20, 40, [("A", 39), ("s", 19)])
    # A settles: its IDs return to main with their residents.
    e.main_store.apply_roles([], [], unlend=ids["A"])
    e.lent = ids["B"]
    e.free = ids["A"] + e.free
    e.main_store.set_step_plan(e.hot_slots(), None)
    ok = e.stats()[OK]
    b = run("B", 20, 40, [("B", 39), ("s", 19)])
    # B read s from A's former slots (now main's) by copy, not in place.
    from_a = {g for g, slot in a.items() if g in b and slot // K in ids["A"]}
    assert from_a and e.stats()[OK] - ok >= len(from_a)
    assert e.stats()[FAIL] == 0
    # Main adopts what A left: hits in place, no misses.
    after = _read(e, [("A", 39)])
    kept = {g: s for g, s in a.items() if g in after and s // K in ids["A"]}
    assert kept and all(after[g] == s for g, s in kept.items())
    assert not _misses(e.main_store) & set(kept)
    assert e.main_store.check_shared_invariants() == 0


@pytest.mark.parametrize("other", ["job", "main"])
def test_wanted_orphans_fit_a_tight_lane_partition(other):
    """A lane job's partition holds just its working set (ceil(groups/k)
    IDs). The other side (a second job, or main) migrates those groups
    away, leaving the job's slots orphans it still wants; when the job
    reads them again each is a miss, and its orphans must be victims, not
    protected, or the partition cannot fit the misses."""
    e = _engine(blocks=80)
    _prefill(e, "s", 0, 20)
    rows = [("s", q) for q in range(12, 20)]
    groups = 5  # the groups ``rows`` read
    n_ids = -(-groups // K)
    ids = {"A": e.lend(e.free[:n_ids])}
    if other == "job":
        ids["B"] = e.lend(e.free[:n_ids])
    view = e.view
    saved: dict[str, Any] = {}

    def run(job):
        if job == "main":
            return _read(e, rows)
        if job in saved:
            view.restore_job(saved[job])
        else:
            view.begin_job(ids[job])
        with e.lane():
            used = _read(e, rows)
        saved[job] = view.save_job()
        assert _ids_of(used.values()) <= set(ids[job])
        return used

    first = run("A")
    assert len(first) == groups
    second = run("B" if other == "job" else "main")
    # The other side took every group: A's slots are wanted orphans.
    assert all(int(e.main_layer.group_to_slot[g]) == second[g] for g in first)
    again = run("A")
    assert set(again) == set(first) and _misses(view) == set(first)
    assert e.stats()[FAIL] == 0


@pytest.mark.parametrize("staged", [False, True])
def test_write_invalidates_a_foreign_copy(staged):
    e = _engine(staged_writethrough=staged)
    _prefill(e, "a", 0, 39)
    _read(e, [("a", 38)])
    tail = e.blocks["a"][-1] * (KBS // 4) + (38 % KBS) // 4
    slot = int(e.main_layer.group_to_slot[tail])
    assert slot >= 0
    e.lend([slot // K])
    before = e.main_layer.hot[slot].clone()
    e.write("a", [39])  # main writes into the group the lane partition holds
    assert int(e.main_layer.group_to_slot[tail]) == -1
    assert torch.equal(e.main_layer.hot[slot], before)
    assert e.stats()[INVALIDATE] == 1
    after = _read(e, [("a", 39)])
    assert _lane_part(e, after[tail]) == 0


def test_invariant_checker_catches_injected_violations():
    e = _engine()
    _prefill(e, "a", 0, 40)
    main = _read(e, [("a", 39)])
    store = e.main_store
    assert store.check_shared_invariants() == 0
    gid, slot = next(iter(main.items()))
    store.slot_owner[0, slot] = gid + 1
    assert store.check_shared_invariants() == 1
    store.slot_owner[0, slot] = gid
    store.slot_version[0, slot] += 1
    assert store.check_shared_invariants() == 1
    store.slot_version[0, slot] += 1
    store.lane_part[e.free[0]] = 1
    assert store.check_shared_invariants() == 1


# ----- interleaved prefill lane and main decode (union, staged writes) -------


@pytest.mark.parametrize("e4m3", [True, False])
def test_shared_lane_interleaves_and_hands_over(e4m3):
    e = SharedLaneEngine(
        _shared_shape(
            e4m3,
            blocks=60,
            prefill_gather="union",
            staged_writethrough=True,
            hot_mode="shared",
        ),
        seed=5,
    )
    _history(e, reqs=("a",), lengths=(90,))
    e.decode("a")
    e.view.begin_job(e.admit("L", 120, 6))
    for lo in range(0, 120, 20):
        e.decode("a")
        with e.lane():
            e.write("L", list(range(lo, lo + 20)))
            e.union_step([("L", q) for q in range(lo, lo + 20)])
        e.check_roles()
    lent = set(e.lent)
    layer = e.main_layer
    resident = {
        g: int(layer.group_to_slot[g])
        for b in e.blocks["L"]
        for g in range(b * (KBS // 4), (b + 1) * (KBS // 4))
        if int(layer.group_to_slot[g]) // K in lent
    }
    assert resident
    e.settle()
    e.write("L", [e.length["L"]])
    e.union_step([("L", e.length["L"] - 1)])
    # Handoff: the lane's resident groups main read were hits in place.
    store = e.main_store
    wanted = set(store.wanted_groups[: int(store.wanted_count)].tolist())
    hits = wanted & set(resident)
    assert hits and not _misses(store) & hits
    assert all(int(layer.group_to_slot[g]) == resident[g] for g in hits)
    for _ in range(2):
        e.write("L", [e.length["L"]])
        e.write("a", [e.length["a"]])
        e.union_step([("L", e.length["L"] - 1), ("a", e.length["a"] - 1)])


# ----- planar (per-token-head scale) slots ----------------------------------


def test_planar_cross_hit_migrates_payload_and_scales():
    """INT8 planar slots: a lane hit on main's resident copies the whole hot
    stride (payload and both scale planes) into the lane's own slot."""
    from vllm.models.qwen4_exp.nvidia.host_kv.history import (
        HostHistoryRunnerView,
        hot_alias_view,
    )
    from vllm.v1.attention.kv_codecs import INT8 as codec

    from .test_host_kv_history import _shape

    blocks, heads, dim = 12, 2, 64
    shape = _shape(
        blocks=blocks,
        requests=1,
        kv_heads=heads,
        head_dim=dim,
        dtype=codec.storage_dtype,
        layout_cache_dtype=codec.name,
        hot_slots=blocks * K,
        slots_per_block=K,
        hot_mode="shared",
    )
    assert shape.planar_scales
    slot_bytes = shape.page_size_bytes(shape.group_tokens)
    index = [torch.zeros((blocks, K * slot_bytes), dtype=torch.uint8)]
    index.append(index[0].clone())
    store = HostHistoryStore(
        shape,
        ["l0", "l1"],
        device="cpu",
        hot_views=[hot_alias_view(t, shape) for t in index],
        store_metrics=True,
    )
    store.bind_pages([(1, 2)])
    store.apply_roles([], [1])
    store.begin_blocks([1])
    layer = store.layers[0]
    gen = torch.Generator().manual_seed(3)
    key = torch.randn((KBS, heads, dim), generator=gen).half()
    value = torch.randn((KBS, heads, dim), generator=gen).half()
    layer.write(
        key,
        value,
        torch.arange(KBS, 2 * KBS),
        codec.name,
        torch.tensor(9.0),
        torch.tensor(11.0),
    )
    table = torch.tensor([[1]], dtype=torch.int32)
    seq_lens = torch.tensor([KBS], dtype=torch.int32)
    req = torch.zeros(1, dtype=torch.int32)
    selection = torch.tensor([[0, 5, 10, 15]], dtype=torch.int32)
    caches = ("key_cache", "value_cache", "key_scale_cache", "value_scale_cache")

    def slots(hot):
        return {int(t) // 4 for t in hot.flatten().tolist() if t >= 0}

    store.set_step_plan((blocks - 2) * K, None)
    main = slots(layer.gather(selection, req, table, seq_lens))
    assert len(main) == 4
    lend = [b for b in range(2, blocks) if b not in {s // K for s in main}][:6]
    store.apply_roles([], [], lend=lend)
    view = HostHistoryRunnerView(store, store.shape.max_write_rows)
    view.begin_job(lend)
    lane_layer = view.layers[0]
    lane = slots(lane_layer.gather(selection, req, table, seq_lens))
    assert {s // K for s in lane} <= set(lend)
    assert store.shared_stats.tolist()[OK] == 4
    assert store.shared_stats.tolist()[FAIL] == 0
    for src in main:
        gid = int(layer.slot_owner[src])
        dst = next(s for s in lane if int(layer.slot_owner[s]) == gid)
        for name in caches:
            a, b = getattr(layer, name)[src], getattr(lane_layer, name)[dst]
            assert torch.equal(_bits(a), _bits(b)), name
        assert layer.key_scale_cache[src].abs().sum() > 0
