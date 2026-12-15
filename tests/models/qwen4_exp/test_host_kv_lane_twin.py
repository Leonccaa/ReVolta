# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A twin of the lane's host-history view (prefill_lane_config.twin_pipeline),
CPU interpreter.

A lane job's chunks alternate between the lane view and its twin. Each
chunk's reads match the GPU arm bit for bit (``union_step`` checks it), and
the run ends exactly where the lane view alone ends: same gather levels,
same main store and job state, same host pages.
"""

import torch

from .test_host_kv_forward import _cpu_kernels as _forward_cpu_kernels  # noqa: F401
from .test_host_kv_history import (
    _bits,
    _interpreter_boolean_comparison,  # noqa: F401  (autouse fixture)
)
from .test_host_kv_lane_view import LaneEngine, _snapshot, pytestmark  # noqa: F401
from .test_host_kv_shared_region import _shared_shape
from .test_host_kv_union import _history

# The gather's group marks and the list of those set (shared with the twin).
MARKS = ("wanted", "wanted_groups", "wanted_count")
# What must end equal (``wanted_groups`` past ``wanted_count`` is never set).
STATE = (
    "group_to_slot",
    "slot_owner",
    "age",
    "clock",
    "eviction_hand",
    "wanted",
    "wanted_count",
)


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
