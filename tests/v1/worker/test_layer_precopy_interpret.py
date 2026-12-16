# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU interpreter: the align precopy run layer by layer equals one run."""

import functools
import os
from types import SimpleNamespace as NS

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.lane import pipeline as lp
from vllm.v1.lane.scope import scoped_get, scoped_set
from vllm.v1.worker.gpu.mamba_align import (
    LAYER_PRECOPY,
    DeferredPrecopy,
    layer_state_ranges,
    layer_views,
    run_layer_precopy,
    run_mamba_align_precopy,
)


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    interpret = os.environ.get("TRITON_INTERPRET") == "1"
    if request.param == "cpu" and not interpret:
        pytest.skip("CPU requires TRITON_INTERPRET=1")
    if request.param == "cuda" and (interpret or not current_platform.is_cuda()):
        pytest.skip("CUDA requires a GPU and compiled Triton execution")
    with torch.device(request.param):
        yield


def _layers():
    # Two GDN layers (conv + temporal) and one PLE layer (conv), as the
    # state index orders them.
    gdn = [
        (
            torch.randn(8, 7, 4),
            torch.randn(8, 16),
        )
        for _ in range(2)
    ]
    ple = (torch.randn(8, 13, 4),)
    return {"gdn.0": gdn[0], "gdn.1": gdn[1], "ple.0": ple}


def _precopy(layers, bias):
    states = [s for layer in layers.values() for s in layer]
    gt = torch.tensor([[1, 2, 3, 4, 5, 6, 0, 0]], dtype=torch.int32)
    pt = torch.tensor([[1, 2, 0, 0, 0, 0, 0, 0]], dtype=torch.int32)
    # Group 0: the GDN layers; group 1: the PLE layer.
    ranges = layer_state_ranges(
        NS(
            kv_cache_groups=[
                NS(layer_names=["gdn.0", "gdn.1"]),
                NS(layer_names=["ple.0"]),
            ]
        ),
        [0, 1],
        {name: NS(kv_cache=layer) for name, layer in layers.items()},
    )
    assert ranges == {"gdn.0": (0, 2), "gdn.1": (2, 4), "ple.0": (4, 5)}
    ctx = NS(
        is_initialized=True,
        num_states=len(states),
        block_size=16,
        block_table_ptrs=torch.tensor(
            [gt.data_ptr(), pt.data_ptr()], dtype=torch.int64
        ),
        block_table_stride_req=8,
        state_base_addrs=torch.tensor(
            [x.data_ptr() for x in states], dtype=torch.int64
        ),
        state_block_strides=torch.tensor(
            [x.stride(0) * 4 for x in states], dtype=torch.int64
        ),
        state_elem_sizes=torch.tensor([4] * len(states), dtype=torch.int32),
        state_inner_sizes=torch.tensor([4, 16, 4, 16, 4], dtype=torch.int64),
        state_conv_widths=torch.tensor([7, 0, 7, 0, 13], dtype=torch.int32),
        state_group_indices=torch.tensor([0, 0, 0, 0, 1], dtype=torch.int32),
        num_accepted_tokens_out=torch.empty(1, dtype=torch.int32),
        tables=(gt, pt),  # the kernel reads them by address
    )
    precopy = functools.partial(
        run_mamba_align_precopy,
        num_reqs=1,
        state_idx=torch.tensor([1], dtype=torch.int32),
        src_col=torch.tensor([0], dtype=torch.int32),
        token_bias=torch.tensor([bias], dtype=torch.int32),
        idx_mapping=torch.tensor([0], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 5], dtype=torch.int32),
    )
    return ctx, precopy, states, ranges


@pytest.mark.parametrize("bias", [0, 2, 4])
def test_layer_by_layer_precopy_equals_one_precopy(bias, device, monkeypatch):
    torch.manual_seed(bias)
    whole = _layers()
    per_layer = {k: tuple(s.clone() for s in v) for k, v in whole.items()}
    before = [s.clone() for v in whole.values() for s in v]

    ctx, precopy, whole_states, _ = _precopy(whole, bias)
    precopy(ctx)
    ctx, precopy, layer_states, ranges = _precopy(per_layer, bias)
    deferred = DeferredPrecopy(precopy, layer_views(ctx, ranges))
    scoped_set(LAYER_PRECOPY, "hook", deferred)
    # The first forward of a pipelined segment, as PrefillLane._pipeline_seat
    # runs it: the hook runs at each layer it enters.
    baton = lp.Baton(None, None, None)
    monkeypatch.setattr(lp, "active", True)
    lp.set_baton(baton)
    try:
        with baton.seat(0):
            baton.acquire(0)
            assert deferred.pending() == ["gdn.0", "gdn.1", "ple.0"]
            # Layer order of a forward; a layer's later ops copy nothing again.
            for name in ("ple.0", "gdn.0", "gdn.0", "gdn.1"):
                snapshot = [s.clone() for s in layer_states]
                run_layer_precopy(name)
                lo, hi = ranges[name]
                for i, (now, then) in enumerate(zip(layer_states, snapshot)):
                    if not lo <= i < hi:
                        torch.testing.assert_close(now, then, rtol=0, atol=0)
            assert deferred.pending() == []
            assert baton._ops[0] == 4  # each layer entered
            baton.end_chunk(0)
    finally:
        lp.set_baton(None)
        scoped_set(LAYER_PRECOPY, "hook", None)
    assert scoped_get(LAYER_PRECOPY, "hook") is None
    run_layer_precopy("gdn.0")  # no hook: nothing to do

    changed = False
    for got, want, old in zip(layer_states, whole_states, before):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
        changed |= not torch.equal(got, old)
    assert changed


def test_no_pipelined_job_runs_no_layer_precopy(device):
    # Outside a pipelined job (no baton) the layers' hook returns at once,
    # even with a deferred precopy left installed.
    ctx, precopy, states, ranges = _precopy(_layers(), 0)
    deferred = DeferredPrecopy(precopy, layer_views(ctx, ranges))
    scoped_set(LAYER_PRECOPY, "hook", deferred)
    before = [s.clone() for s in states]
    try:
        assert not lp.active
        for name in ("gdn.0", "gdn.1", "ple.0"):
            run_layer_precopy(name)
    finally:
        scoped_set(LAYER_PRECOPY, "hook", None)
    assert deferred.pending() == ["gdn.0", "gdn.1", "ple.0"]
    for now, then in zip(states, before):
        torch.testing.assert_close(now, then, rtol=0, atol=0)
