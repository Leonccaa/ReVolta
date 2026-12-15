# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace as NS

import pytest
import torch

from vllm.models.qwen4_exp.nvidia.ops import qsa


@pytest.mark.parametrize("blocks", [21, 82, 656])
def test_exact_m1_cache_geometry(monkeypatch, blocks):
    monkeypatch.setattr(qsa.current_platform, "is_device_capability", lambda c: c == 70)
    q = NS(shape=(1, 6, 256), dtype=torch.float16)
    k = NS(shape=(blocks, 400, 1, 256), dtype=torch.float16)
    ids = NS(shape=(1, 2051), dtype=torch.int32)
    assert qsa._use_sm70_qsa_resolved_indices(q, k, ids, "float16")


@pytest.mark.parametrize(
    "bad", ["arch", "rows", "dtype", "page", "width", "overflow", "kv"]
)
def test_unsupported_routes_unchanged(monkeypatch, bad):
    monkeypatch.setattr(
        qsa.current_platform, "is_device_capability", lambda c: bad != "arch"
    )
    q = NS(shape=(1, 6, 256), dtype=torch.float16)
    k = NS(shape=(656, 400, 1, 256), dtype=torch.float16)
    ids = NS(shape=(1, 2051), dtype=torch.int32)
    if bad == "rows":
        q.shape = (2, 6, 256)
    if bad == "dtype":
        q.dtype = torch.bfloat16
    if bad == "page":
        k.shape = (400, 784, 1, 256)
    if bad == "width":
        ids.shape = (1, 512)
    if bad == "overflow":
        k.shape = (2**31, 400, 1, 256)
    dtype = "fp8_e4m3" if bad == "kv" else "float16"
    assert not qsa._use_sm70_qsa_resolved_indices(q, k, ids, dtype)


@pytest.mark.parametrize(
    "heads,enabled,prefill,mode,expected_rows",
    [
        (4, True, True, "single", 128),
        (4, True, True, "dummy", 0),
        (4, True, True, "multi", 0),
        (4, True, True, "lane", 0),
        (4, True, True, "over", 0),
        (4, True, True, "capture", 0),
        (4, False, True, "single", 0),
        (4, True, False, "single", 0),
        (6, True, True, "single", 0),
    ],
)
def test_qwen4_prefill_page4_dispatch(
    monkeypatch, heads, enabled, prefill, mode, expected_rows
):
    from vllm.models.qwen4_exp.nvidia import qsa as owner
    from vllm.v1.worker import workspace

    rows = 129
    query = torch.zeros(rows, heads, 256, dtype=torch.float16)
    gate = torch.zeros_like(query)
    output = torch.empty_like(query)
    cache = torch.empty((1, 2, 400, 1, 256), dtype=torch.float16)
    indices = torch.full((rows, 2051), -1, dtype=torch.int32)
    layer = NS(
        topk_indices_buffer=indices,
        qsa_draft_native_scales=None,
        sm70_qsa_paged_int8_h6=False,
        sm70_qsa_lane_page4=False,
        sm70_qsa_prefill_page4=enabled,
        _k_scale_float=1.0,
        _v_scale_float=1.0,
    )
    impl = NS(
        alibi_slopes=None,
        sinks=None,
        sliding_window=(-1, -1),
        kv_cache_dtype="float16",
        head_size=256,
    )
    slots = 2 if mode == "multi" else 1
    owners = torch.zeros(rows, dtype=torch.int32)
    if slots == 2:
        owners[rows // 2 :] = 1
    metadata = NS(
        num_actual_tokens=rows,
        max_query_len=rows,
        max_seq_len=131072,
        block_table=torch.zeros((slots, 1), dtype=torch.int32),
    )
    calls = []

    def plan(
        ids,
        table,
        req,
        positions,
        lens,
        pages,
        masks,
        lengths,
        block_size,
        blocks,
        q_group,
        small,
    ):
        assert ids.shape == (expected_rows, 2051)
        assert pages.shape == masks.shape == (expected_rows // 16, 33)
        assert lengths.shape == (expected_rows // 16,)
        assert (block_size, blocks, q_group, small) == (400, 1, 16, True)
        calls.append("plan")

    def reader(out, *_):
        out.fill_(2)
        calls.append("reader")

    def baseline(q, k, v, ids, table, req, out, **kwargs):
        assert q.shape[0] == rows - expected_rows
        assert kwargs["output_gate"].shape == out.shape
        assert kwargs["query_positions"][0].item() == expected_rows
        out.fill_(3)
        calls.append("baseline")

    monkeypatch.setattr(
        owner,
        "get_forward_context",
        lambda: NS(additional_kwargs={"qsa_has_prefill": prefill}),
    )
    monkeypatch.setattr(
        workspace, "_manager", workspace.WorkspaceManager(torch.device("cpu"))
    )
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(owner, "in_lane", lambda: mode == "lane")
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: mode == "capture"
    )
    monkeypatch.setattr(
        torch.ops,
        "vllm_sm70_fn_prefill",
        NS(qsa_sparse_page4_plan_sm70=plan, qsa_sparse_page4_fwd_d256_sm70=reader),
        raising=False,
    )
    monkeypatch.setattr(qsa, "_qsa_output_gate", lambda out, gate: out.mul_(0.5))
    monkeypatch.setattr(qsa, "qsa_sparse_paged_attention", baseline)
    actual = owner.Qwen4ExpQSAFlashAttentionImpl.forward_qsa(
        impl,
        layer,
        query,
        query,
        query,
        cache,
        metadata,
        output,
        owners,
        gate,
        torch.arange(rows),
        torch.full((slots,), rows, dtype=torch.int32),
        page4_metadata=NS(
            max_seq_len=32769 if mode == "over" else rows,
            is_dummy_batch=mode == "dummy",
        ),
    )
    assert actual is output
    assert calls == (["plan", "reader", "baseline"] if expected_rows else ["baseline"])
    assert torch.all(output[:expected_rows] == 1)
    assert torch.all(output[expected_rows:] == 3)


@pytest.mark.parametrize(
    "lane, dtype, step, expected",
    [
        (False, "float16", 8192, 8192),
        (True, "float16", 8192, 0),
        (False, "int8", 65536, 32768),
        (True, "int8", 65536, 32768),
    ],
)
def test_qwen4_prefill_page4_reservation(monkeypatch, lane, dtype, step, expected):
    from vllm.models.qwen4_exp.nvidia import qsa as owner

    layer = NS(
        sm70_qsa_lane_page4=lane and dtype == "int8",
        sm70_qsa_prefill_page4=True,
        qsa_dcp_sharded=False,
        dcp_partial_output_buffer=None,
        dcp_local_indices_buffer=None,
        dcp_partial_lse_buffer=None,
        num_heads=4,
        kv_cache_dtype=dtype,
        topk_indices_buffer=torch.empty(0),
        sm70_qsa_tuning=None,
    )
    calls: list[str | tuple[int, int]] = []
    monkeypatch.setattr(owner, "in_lane", lambda: lane)
    monkeypatch.setattr(
        owner,
        "qsa_prefill_page4_workspace",
        lambda rows, pages: calls.append((rows, pages)),
    )
    monkeypatch.setattr(
        owner,
        "reserve_qsa_prefill_workspaces",
        lambda *a, **kw: calls.append("grouped"),
    )
    owner.Qwen4ExpQSAAttention._reserve_reader_workspaces(layer, step, False, 1)
    assert calls == ([(expected, 8192), "grouped"] if expected else ["grouped"])
