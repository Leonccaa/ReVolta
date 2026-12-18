# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A twin of the lane's host-history view (prefill_lane_config.twin_pipeline),
CPU interpreter.

A lane job's chunks alternate between the lane view and its twin. Each
chunk's reads match the GPU arm bit for bit (``union_step`` checks it), and
the run ends exactly where the lane view alone ends: same gather levels,
same main store and job state, same host pages. Across job switches the
two runners must also match independent job views and leave the main
request's resident KV intact.
"""

import torch

from vllm.models.qwen4_exp.nvidia.host_kv.history import HostHistoryRunnerView
from vllm.v1.lane.prefill import PrefillLaneRunner

from .test_host_kv_forward import _cpu_kernels as _forward_cpu_kernels  # noqa: F401
from .test_host_kv_history import (
    SCALES,
    _bits,
    _interpreter_boolean_comparison,  # noqa: F401  (autouse fixture)
)
from .test_host_kv_lane_view import (
    LaneEngine,
    _assert_unchanged,
    _snapshot,
    pytestmark,  # noqa: F401
)
from .test_host_kv_shared_region import K, _shared_shape
from .test_host_kv_union import _history

# The gather's group marks and the list of those set (shared with the twin).
MARKS = ("wanted", "wanted_groups", "wanted_count")
JOB_STATE = (
    "group_to_slot",
    "slot_owner",
    "age",
    "clock",
    "eviction_hand",
)
# What must end equal (wanted_groups past wanted_count is never set).
STATE = JOB_STATE + ("wanted", "wanted_count")


def _run(use_twin: bool, *, end=120, chunk=20, num_lent=6):
    engine = LaneEngine(
        _shared_shape(blocks=60, prefill_gather="union", staged_writethrough=True),
        seed=5,
    )
    _history(engine, reqs=("a",), lengths=(90,))
    engine.decode("a")
    view = engine.view
    twin = view.twin(engine.main_store) if use_twin else None
    view.begin_job(engine.admit("L", end, num_lent))
    for k, lo in enumerate(range(0, end, chunk)):
        hi = min(lo + chunk, end)
        engine.decode("a")
        if twin is not None and k % 2:
            twin.follow(view)
            engine.view = twin
        try:
            with engine.lane():
                engine.write("L", list(range(lo, hi)))
                engine.union_step([("L", q) for q in range(lo, hi)])
        finally:
            engine.view = view
    job = _snapshot(view)
    engine.settle()
    for _ in range(3):
        engine.write("L", [engine.length["L"]])
        engine.write("a", [engine.length["a"]])
        engine.union_step(
            [("L", engine.length["L"] - 1), ("a", engine.length["a"] - 1)]
        )
    return engine, twin, job


def test_twin_view_shares_the_job_state_only():
    engine, twin, _ = _run(True, end=40)
    view = engine.view
    assert twin is not None and twin is not view
    for name in view._JOB_STATE + MARKS:
        assert getattr(twin, name) is getattr(view, name), name
    for name in ("staging", "write_stage", "write_targets", "indices", "miss_groups"):
        assert getattr(twin, name).data_ptr() != getattr(view, name).data_ptr(), name
    assert twin.shape == view.shape
    assert [layer.store for layer in twin.layers] == [twin] * len(twin.layers)


def test_alternating_chunks_with_the_twin_match_the_view_alone():
    alone, _, job_alone = _run(False)
    paired, _, job_paired = _run(True)
    assert [r.level for r in paired.results] == [r.level for r in alone.results]
    # The job state; the per-call scratch holds whichever view ran last.
    for name in STATE:
        assert torch.equal(job_paired[name], job_alone[name]), name
    main_alone, main_paired = _snapshot(alone.main_store), _snapshot(paired.main_store)
    for name in STATE:
        assert torch.equal(main_paired[name], main_alone[name]), name
    assert torch.equal(_bits(paired.store.host), _bits(alone.store.host))


def _warm_view(engine, view):
    # Before any loans, the dummy batch reads logical block zero and writes
    # padding only. Its groups can only occupy non-null slots.
    engine.view = view
    engine.blocks["dummy"] = [0]
    engine.length["dummy"] = 8
    with engine.lane():
        view.prepare_write([-1] * 8)
        kv = torch.ones((8, view.shape.kv_heads, view.shape.head_dim), dtype=torch.half)
        engine.layer.write(
            kv,
            kv,
            torch.full((8,), -1),
            "fp8_e4m3",
            torch.tensor(SCALES.key),
            torch.tensor(SCALES.value),
        )
        engine.union_step([("dummy", q) for q in range(8)])
        assert (engine.layer.group_to_slot[:2] >= K).all()
        assert (engine.layer.slot_owner[:K] == -2).all()


def _assert_job(view, reference, addresses):
    assert view.available_slots == reference.available_slots
    for name in JOB_STATE:
        table = getattr(view, name)
        assert table.data_ptr() == addresses[name], name
        assert torch.equal(table, getattr(reference, name)), name
        for i, layer in enumerate(view.layers):
            assert getattr(layer, name).data_ptr() == table[i].data_ptr(), name
    for i, layer in enumerate(view.layers):
        assert layer.read_map.data_ptr() == view.group_to_slot[i].data_ptr()


def _chunk(engine, view, req):
    engine.view = view
    start = engine.length.get(req, 0)
    positions = list(range(start, start + 12))
    with engine.lane():
        engine.write(req, positions)
        engine.union_step([(req, q) for q in positions])


def test_twin_job_switches_match_independent_views():
    # One engine switches jobs in place. The other keeps each job's own
    # view throughout, with no snapshots or restores. Both run the same rows.
    # Recent insertion gives nonzero ages. X and Y switch after different
    # numbers of chunks so a stale clock is observable too.
    shape = _shared_shape(
        blocks=40,
        prefill_gather="union",
        prefill_insert_age="recent",
        staged_writethrough=True,
    )
    actual, ref = LaneEngine(shape), LaneEngine(shape)
    primary = actual.view
    twin = primary.twin(actual.main_store)
    runner = object.__new__(PrefillLaneRunner)
    runner.host_history = primary
    runner._host_job, runner._host_saved = None, {}
    addresses = {n: getattr(primary, n).data_ptr() for n in JOB_STATE}
    _warm_view(actual, primary)
    _warm_view(actual, twin)
    actual.main_store.reset_hot_state()
    # Start both engines with identical request data after the dummy batches.
    ends = {"X": 72, "Y": 60, "Z": 12}
    for engine in (actual, ref):
        engine.gen.manual_seed(5)
        engine.rng.seed(5)
        _history(engine, reqs=("a",), lengths=(9,))
        engine.ensure_blocks("Z", ends["Z"])
    loans = {}
    for req, count in (("X", 5), ("Y", 7)):
        loans[req] = actual.admit(req, ends[req], count)
        ref_ids = ref.admit(req, ends[req], count)
        assert ref_ids == loans[req]
    # After X ends, Z borrows exactly its IDs. No intervening device role
    # updates, so begin_job alone must clear X while Y remains suspended.
    loans["Z"] = loans["X"]
    job_ids = {"X": 1, "Y": 2, "Z": 3}
    views = {}
    # Later claims could evict the main request. Populate it after all loans.
    for engine in (actual, ref):
        engine.decode("a")
    # Boolean indexing copies only the main request's resident KV. Keep
    # the original mask even as the lane writes its own slots.
    resident = actual.main_layer.slot_owner >= 0
    assert resident.any()
    main_kv = actual.main_layer.hot[resident]
    main = _snapshot(actual.main_store)
    for req, paired in (
        ("X", True),
        ("X", True),
        ("Y", False),
        ("Y", True),
        ("X", True),
        ("Z", False),
        ("Y", True),
    ):
        if req not in views:
            views[req] = HostHistoryRunnerView(ref.main_store, shape.max_write_rows)
            views[req].begin_job(loans[req])
            # Both engines use begin_job. Check its exact partition independently.
            owner = torch.full_like(views[req].slot_owner, -2)
            owner.view(shape.num_layers, -1, K)[:, loans[req]] = -1
            assert torch.equal(views[req].slot_owner, owner)
        expected = views[req]
        runner.enter_job(job_ids[req], loans[req])
        assert primary.available_slots == len(loans[req]) * K
        _assert_job(primary, expected, addresses)
        if paired:
            twin.follow(primary)
            _assert_job(twin, expected, addresses)
        for frame in (primary, twin) if paired else (primary,):
            _chunk(actual, frame, req)
            _chunk(ref, expected, req)
            _assert_job(frame, expected, addresses)
            _assert_unchanged(actual.main_store, main)
            assert actual.main_store.available_slots == actual.hot_slots()
            assert torch.equal(actual.main_layer.hot[resident], main_kv)
            # Restoring one job must not roll back another job's committed rows.
            assert torch.equal(actual.main_store.ready, ref.main_store.ready)
        if actual.length[req] == ends[req]:
            runner.end_job(job_ids[req])
    assert {req: actual.length[req] for req in ends} == ends
    assert torch.equal(_bits(actual.main_store.host), _bits(ref.main_store.host))
