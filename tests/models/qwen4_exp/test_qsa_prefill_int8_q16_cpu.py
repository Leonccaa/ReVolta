# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from contextlib import contextmanager, nullcontext
from functools import partial
from types import SimpleNamespace as NS

import pytest
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import parallel_state
from vllm.forward_context import BatchDescriptor
from vllm.models.qwen4_exp.nvidia import qsa as owner
from vllm.models.qwen4_exp.nvidia.ops import qsa
from vllm.v1.attention.kv_cache_view import KVCacheView
from vllm.v1.attention.kv_codecs import INT8
from vllm.v1.lane.prefill import PrefillLane, PrefillLaneRunner
from vllm.v1.lane.scope import RunnerScope, lane_scope
from vllm.v1.worker import workspace


@pytest.mark.parametrize(
    "change",
    [
        "ok",
        "off",
        "unresolved",
        "v1",
        "small",
        "draft",
        "dcp",
        "host",
        "tp",
        "hidden",
        "heads",
        "dtype",
        "kv",
        "arch",
        "extension",
        "op",
    ],
)
def test_int8_initial_admission(monkeypatch, change):
    cfg = NS(
        prefill_lane_config=NS(enabled=False, cuda_graphs=False),
        kernel_config=NS(
            sm70_qsa_prefill_page4=None if change == "unresolved" else change != "off",
            long_context_kv=NS(
                enabled=change == "host",
                main_kv_placement="host",
                prefill_gather="passes",
            ),
        ),
        use_v2_model_runner=change != "v1",
        scheduler_config=NS(max_num_batched_tokens=15 if change == "small" else 16),
        is_speculative_draft=change == "draft",
        parallel_config=NS(decode_context_parallel_size=2 if change == "dcp" else 1),
        model_config=NS(dtype=torch.bfloat16 if change == "dtype" else torch.float16),
    )
    monkeypatch.setattr(
        owner.current_platform, "is_device_capability", lambda c: change != "arch"
    )
    monkeypatch.setattr(
        owner, "has_sm70_flashnext_prefill_ops", lambda: change != "extension"
    )
    native = NS()
    if change != "op":
        native.qsa_sparse_page4_fwd_d256_int8_sm70 = object()
    monkeypatch.setattr(torch.ops, "vllm_sm70_fn_prefill", native, raising=False)
    admit = owner._sm70_qsa_prefill_page4_routes(
        cfg,
        "fp8_e4m3" if change == "kv" else "int8",
        2 if change == "tp" else 4,
        2560 if change == "hidden" else 2048,
        (6, 1, 256) if change == "heads" else (4, 1, 256),
    )
    assert admit == (change == "ok", False)
    if change == "op":
        # No INT8 extension does not disable the existing FP16 path.
        assert owner._sm70_qsa_prefill_page4_routes(
            cfg, "float16", 4, 2048, (4, 1, 256)
        ) == (True, False)


@pytest.mark.parametrize("host", [False, True])
@pytest.mark.parametrize(
    "link,enabled,graphs,expect_lane",
    [
        ("pex_p2p", True, False, True),
        ("pex_p2p", False, False, False),
        ("pex_p2p", True, True, False),
        ("pex_p2p", True, None, False),
        ("nvlink", True, False, False),
        ("no_p2p", True, False, False),
    ],
)
def test_int8_main_and_lane_routes(
    monkeypatch, host, link, enabled, graphs, expect_lane
):
    from vllm import distributed

    ca = NS(disabled=False, interconnect_mode=link)
    group = NS(device_communicator=NS(ca_comm=ca))
    monkeypatch.setattr(distributed, "get_tp_group", lambda: group)
    monkeypatch.setattr(owner.current_platform, "is_device_capability", lambda c: True)
    monkeypatch.setattr(owner, "has_sm70_flashnext_prefill_ops", lambda: True)
    monkeypatch.setattr(owner, "has_qsa_prefill_page4_int8_op", lambda: True)
    cfg = NS(
        prefill_lane_config=NS(enabled=enabled, cuda_graphs=graphs),
        kernel_config=NS(
            sm70_qsa_prefill_page4=True,
            long_context_kv=NS(
                enabled=host, main_kv_placement="host", prefill_gather="union"
            ),
        ),
        use_v2_model_runner=True,
        scheduler_config=NS(max_num_batched_tokens=8192),
        is_speculative_draft=False,
        parallel_config=NS(decode_context_parallel_size=1),
        model_config=NS(dtype=torch.float16),
    )
    main, lane = owner._sm70_qsa_prefill_page4_routes(cfg, "int8", 4, 2048, (4, 1, 256))
    assert lane is expect_lane
    assert main is (not host or expect_lane or not enabled)


@pytest.mark.parametrize("block_size", [16, 32, 400])
@pytest.mark.parametrize(
    "mode",
    [
        "normal",
        "full",
        "off",
        "no_prefill",
        "dummy",
        "multi",
        "capture",
        "over",
        "no_bound",
        "no_small_bound",
        "short",
        "lane_eager",
        "lane_piecewise",
        "lane_capture",
        "lane_dummy",
        "lane_off",
        "lane_multi",
        "lane_over",
        "lane_missing",
        "lane_no_bound",
        "lane_short_bound",
        "lane_short",
    ],
)
def test_int8_route(monkeypatch, block_size, mode):
    lane = mode.startswith("lane_")
    case = mode.removeprefix("lane_")
    rows = 15 if case == "short" else 32 if case == "full" else 33
    end = {"eager": 4096, "piecewise": 32768, "over": 32769}.get(case, rows)
    bound = (
        None
        if case in ("no_bound", "no_small_bound")
        else rows - 1
        if case == "short_bound"
        else end
    )
    q = torch.zeros((rows, 4, 256), dtype=torch.float16)
    output = torch.empty_like(q)
    # A padded physical page, with separately addressed K/V and scale planes.
    page_bytes = 2 * block_size * (256 + 4) + 64
    raw = torch.empty(2 * page_bytes, dtype=torch.int8)
    cache = raw.as_strided(
        (2, 2, block_size, 1, 260), (page_bytes, block_size * 260, 260, 260, 1)
    )
    view = KVCacheView.bind(cache, INT8, 256)
    view.key_scale.fill_(0.25)
    view.value_scale.fill_(0.75)
    ids = torch.full((rows, 2051), -1, dtype=torch.int32)
    slots = 2 if case == "multi" else 1
    table = torch.zeros((slots, 2), dtype=torch.int32)
    requests = torch.zeros(rows, dtype=torch.int32)
    if case == "multi":
        requests[rows // 2 :] = 1
    positions = torch.arange(end - rows, end, dtype=torch.int64)
    lengths = torch.full((slots,), end, dtype=torch.int32)
    layer = NS(
        topk_indices_buffer=ids,
        qsa_draft_native_scales=None,
        sm70_qsa_paged_int8_h6=False,
        sm70_qsa_prefill_page4=case != "off",
        sm70_qsa_lane_page4=case != "piecewise",
        _k_scale_float=1.0,
        _v_scale_float=1.0,
    )
    impl = NS(
        alibi_slopes=None,
        sinks=None,
        sliding_window=(-1, -1),
        kv_cache_dtype="int8",
        head_size=256,
    )
    metadata = NS(
        num_actual_tokens=rows,
        max_query_len=rows,
        max_seq_len=rows if case in ("no_small_bound", "missing") else 131072,
        block_table=table,
    )
    calls = []

    def plan(sel, bt, req, pos, lens, pages, masks, glens, block, blocks, group, small):
        assert sel.shape == (32, 2051)
        assert (block, blocks, group, small) == (block_size, 2, 16, end <= 14336)
        assert pages.shape == masks.shape == (2, (end + 3) // 4)
        assert pos.tolist() == positions[:32].tolist()
        assert lens.tolist() == [end]
        calls.append("plan")

    def reader(out, query, k, v, sk, sv, pages, masks, glens, scale):
        assert out.shape == query.shape == (32, 4, 256)
        for actual, expected in zip(
            (k, v, sk, sv), (view.key, view.value, view.key_scale, view.value_scale)
        ):
            assert actual.data_ptr() == expected.data_ptr()
            assert actual.stride() == expected.stride()
        assert sk[0, 0, 0] == 0.25 and sv[0, 0, 0] == 0.75
        assert scale == 256**-0.5
        out.fill_(2)
        calls.append("int8")

    def baseline(query, k, v, sel, bt, req, out, **kwargs):
        assert kwargs["k_scale_cache"].data_ptr() == view.key_scale.data_ptr()
        assert kwargs["v_scale_cache"].data_ptr() == view.value_scale.data_ptr()
        assert kwargs["query_positions"].shape[0] == query.shape[0]
        out.fill_(3)
        calls.append("fallback")

    native = NS(
        qsa_sparse_page4_plan_sm70=plan, qsa_sparse_page4_fwd_d256_int8_sm70=reader
    )
    monkeypatch.setattr(torch.ops, "vllm_sm70_fn_prefill", native, raising=False)
    ctx = NS(
        additional_kwargs={"qsa_has_prefill": not lane and case != "no_prefill"},
        batch_descriptor=BatchDescriptor(num_tokens=rows),
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
    )
    if lane:
        runner = object.__new__(PrefillLaneRunner)
        if case in ("piecewise", "capture"):
            runner.graph_sizes = frozenset([rows])
            runner.full_tier_mode = CUDAGraphMode.PIECEWISE
        runner._prepare_forward_context(ctx)
        assert (ctx.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE) == (
            case in ("piecewise", "capture")
        )
    monkeypatch.setattr(owner, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(owner, "in_lane", lambda: lane)
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: case == "capture"
    )
    monkeypatch.setattr(
        workspace, "_manager", workspace.WorkspaceManager(torch.device("cpu"))
    )
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(qsa, "qsa_sparse_paged_attention", baseline)
    monkeypatch.setattr(qsa, "_qsa_output_gate", lambda out, gate: out.mul_(0.5))
    owner.Qwen4ExpQSAFlashAttentionImpl.forward_qsa(
        impl,
        layer,
        q,
        q,
        q,
        cache,
        metadata,
        output,
        requests,
        None if case == "full" else torch.zeros_like(q),
        positions,
        lengths,
        page4_metadata=(
            None
            if case == "missing"
            else NS(max_seq_len=bound, is_dummy_batch=case == "dummy")
        ),
    )
    if block_size == 400:
        assert calls == ["fallback"] and torch.all(output == 3)
    elif case in ("normal", "no_small_bound", "eager"):
        assert calls == ["plan", "int8", "fallback"]
        assert torch.all(output[:32] == 1) and torch.all(output[32:] == 3)
    elif case == "full":
        assert calls == ["plan", "int8"] and torch.all(output == 2)
    else:
        assert calls == ["fallback"] and torch.all(output == 3)


@pytest.mark.parametrize(
    "bad", ["missing", "dtype", "shape", "stride", "payload", "heads", "multi"]
)
def test_int8_layout_rejected(bad):
    q = torch.zeros((16, 4, 256), dtype=torch.float16)
    carrier = torch.empty((2, 2, 32, 1, 260), dtype=torch.int8)
    view = KVCacheView.bind(carrier, INT8, 256)
    k, v, sk, sv = view.key, view.value, view.key_scale, view.value_scale
    indices = torch.zeros((16, 2051), dtype=torch.int32)
    table = torch.zeros((1, 2), dtype=torch.int32)
    req = torch.zeros(16, dtype=torch.int32)
    positions = torch.arange(16, dtype=torch.int64)
    lengths = torch.ones(1, dtype=torch.int32)
    out = torch.empty_like(q)
    assert qsa._qsa_prefill_page4_int8_shape_supported(
        q, k, v, indices, table, req, positions, lengths, out, sk, sv
    )
    if bad == "missing":
        sk = None
    elif bad == "dtype":
        sk = sk.half()
    elif bad == "shape":
        sk = sk[:, :-1]
    elif bad == "stride":
        sv = torch.empty((2, 32, 1), dtype=torch.float32)
    elif bad == "payload":
        v = v.transpose(1, 3)
    elif bad == "heads":
        q = torch.empty((16, 8, 256), dtype=torch.float16)
    else:
        table = torch.zeros((2, 2), dtype=torch.int32)
        lengths = torch.ones(2, dtype=torch.int32)
    assert not qsa._qsa_prefill_page4_int8_shape_supported(
        q, k, v, indices, table, req, positions, lengths, out, sk, sv
    )


@pytest.mark.parametrize("graphs", [False, True])
def test_int8_lane_workspace_and_warmup(monkeypatch, graphs):
    device = torch.device("cpu")
    main_ws = workspace.WorkspaceManager(device, release_on_grow=False)
    lane_ws = workspace.WorkspaceManager(device, release_on_grow=False)
    monkeypatch.setattr(workspace, "_manager", main_ws)
    monkeypatch.setattr(parallel_state, "use_tp_lane", nullcontext)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(owner, "reserve_qsa_prefill_workspaces", lambda *a, **kw: None)
    monkeypatch.setattr(qsa, "_qsa_output_gate", lambda *args: None)

    stream = "full"
    plans = []
    reads = []

    @contextmanager
    def use_stream(tier):
        nonlocal stream
        stream = tier.name
        try:
            yield
        finally:
            stream = "full"

    def plan(
        sel, bt, req, pos, lens, pages, masks, lengths, block, blocks, group, small
    ):
        assert sel[0, :4].tolist() == [0, 1, 2, 3]
        assert (block, blocks, group) == (16, 1, 16)
        assert lens.tolist() == [16]
        plans.append((stream, small, pages.data_ptr()))

    native = NS(
        qsa_sparse_page4_plan_sm70=plan,
        qsa_sparse_page4_fwd_d256_int8_sm70=lambda *args: reads.append(stream),
    )
    monkeypatch.setattr(torch.ops, "vllm_sm70_fn_prefill", native, raising=False)
    monkeypatch.setattr(torch.cuda, "stream", use_stream)

    runner = object.__new__(PrefillLaneRunner)
    runner._hc_sp_enabled = False
    runner.state_block_size = None
    runner._warmup_chunk = lambda n, profile: 0
    attention = NS(
        sm70_qsa_prefill_page4=True,
        sm70_qsa_lane_page4=not graphs,
        qsa_dcp_sharded=False,
        dcp_partial_output_buffer=None,
        dcp_local_indices_buffer=None,
        dcp_partial_lse_buffer=None,
        num_heads=4,
        kv_cache_dtype="int8",
        topk_indices_buffer=torch.empty(0),
        sm70_qsa_tuning=None,
    )
    attention.warmup_lane_qsa_prefill = partial(
        owner.Qwen4ExpQSAAttention.warmup_lane_qsa_prefill, attention
    )
    runner.compilation_config = NS(static_forward_context={"attention": attention})
    lane = object.__new__(PrefillLane)
    lane.tiers = [
        NS(),
        NS(stream=NS(name="restricted", wait_stream=lambda other: None)),
    ]
    lane.runner = runner
    lane.scope = RunnerScope(name="prefill_lane")
    lane.chunk_limit = 4096

    main_pages, *_ = qsa.qsa_prefill_page4_workspace(16, 8192)
    with lane_scope(lane.scope, workspace_manager=lane_ws):
        if graphs:
            lane_ws.lock()
        owner.Qwen4ExpQSAAttention._reserve_reader_workspaces(attention, 8192, False, 1)
        if graphs:
            runner.warmup(8192, profile=False)
            assert not plans and not reads
            return
        reserved, *_ = qsa.qsa_prefill_page4_workspace(8192, 8192)
        runner.warmup(8192, profile=True)
        assert not plans
        runner.warmup(8192, profile=False)
        lane._warm_restricted_tiers(profile=False)
        lane_ws.lock()
        reused, *_ = qsa.qsa_prefill_page4_workspace(8192, 8192)

    ptr = reserved.data_ptr()
    assert reused.data_ptr() == ptr != main_pages.data_ptr()
    assert plans == [
        ("full", True, ptr),
        ("full", False, ptr),
        ("restricted", True, ptr),
        ("restricted", False, ptr),
    ]
    assert reads == ["full", "full", "restricted", "restricted"]
