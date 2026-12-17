# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SM70 NVFP4 MoE's fused-SwiGLU W13 routes write the intermediate
directly, so their eager buffers hold no gate/up rows. CPU: the CUDA ops are
replaced by references, so these check the buffers and the route, not the
kernels."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm import _sm70_ops as sm70_ops
from vllm.model_executor.layers.quantization import nvfp4_sm70_moe as moe

E, H, INTER, TOP_K = 512, 2560, 160, 10


def _layer(device: str = "cpu") -> NS:
    return NS(
        moe_config=NS(tp_size=4, moe_parallel_config=NS(use_ep=False)),
        global_num_experts=E,
        local_num_experts=E,
        expert_map=None,
        swiglu_limit=None,
        sm70_nvfp4_num_experts=E,
        sm70_nvfp4_hidden_size=H,
        sm70_nvfp4_intermediate_size=INTER,
        sm70_nvfp4_top_k=TOP_K,
        sm70_nvfp4_w13_k_dim=H,
        sm70_nvfp4_w13_n_dim=2 * INTER,
        sm70_nvfp4_w2_k_dim=INTER,
        sm70_nvfp4_w2_n_dim=H,
        sm70_nvfp4_group_size=16,
        sm70_nvfp4_qwen38_indexed_prefill=True,
        sm70_nvfp4_qwen38_fused_swiglu_prefill=True,
        sm70_nvfp4_qwen38_fast_prefill=True,
        sm70_nvfp4_qwen38_raw_scale=True,
        _nvfp4_raw_grouped_narrow_plan=None,
        _nvfp4_raw_grouped_m48_plan=None,
        _nvfp4_sm70_dense_expert_ids=torch.arange(E, dtype=torch.int32, device=device),
        w13_tm_weight=torch.empty(0, device=device),
        w13_raw_scale_codes=None,
        w13_raw_global_scales=None,
        w2_raw_scale_codes=None,
        w2_raw_global_scales=None,
        w2_strided_ptrs_w=object(),
    )


@pytest.fixture
def sort_workspace(monkeypatch):
    monkeypatch.setattr(
        torch.ops._moe_C,
        "moe_permute_sort_workspace_size",
        lambda *args: 16,
        raising=False,
    )


@pytest.mark.usefixtures("sort_workspace")
def test_fused_w13_eager_buffers_hold_no_gate_up():
    layer = _layer("meta")
    method = object.__new__(moe.ModelOptNvFp4SM70MoEMethod)
    plain = method._eager_buffers(layer, 8160, True, False)
    fused = method._eager_buffers(layer, 8160, True, True)
    assert plain["gate_up"].shape == (81600, 2 * INTER)
    assert fused["gate_up"].shape == (0, 2 * INTER)
    # 49.8 MiB per MoE layer at a lane chunk of 8160 tokens.
    gate_up = plain["gate_up"]
    assert gate_up.numel() * gate_up.element_size() == 81600 * 320 * 2
    for name, buf in plain.items():
        if name != "gate_up":
            assert fused[name].shape == buf.shape, name


def _route(topk_ids: torch.Tensor):
    """Expert-major rows: (sorted row -> slot, inv [T, K], int32 offsets)."""
    flat = topk_ids.reshape(-1).long()
    order = torch.argsort(flat, stable=True)
    offsets = torch.zeros(E + 1, dtype=torch.int64)
    offsets[1:] = torch.cumsum(torch.bincount(flat, minlength=E), 0)
    inv = torch.empty_like(flat)
    inv[order] = torch.arange(flat.numel())
    return order, inv.view(topk_ids.shape).int(), offsets.int()


@pytest.mark.usefixtures("sort_workspace")
def test_m64_route_runs_without_gate_up(monkeypatch):
    # The lane's 8160-token chunks take the M64 fused-W13 route (raw scales,
    # fast prefill, at least 1536 tokens).
    tokens = 2048
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(tokens, H, generator=gen).half()
    ids = torch.rand(tokens, E, generator=gen).topk(TOP_K, dim=1).indices.int()
    weights = torch.rand(tokens, TOP_K, generator=gen)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(moe, "is_exact_sm70_cuda", lambda *a, **k: True)
    monkeypatch.setattr(
        moe,
        "_raw_scale_tables",
        lambda layer, raw: NS(w2_tm_scales=None, w2_strided_ptrs_s=object()),
    )
    monkeypatch.setattr(sm70_ops, "nvfp4_expand_raw_scales_sm70_out", Mock())

    def m64_w13(intermediate, offsets, inv, input_rows, x_, topk_ids, *weights_):
        order, inv_, offsets_ = _route(topk_ids)
        intermediate.copy_(x_[order // TOP_K, :INTER])
        offsets.copy_(offsets_)
        inv.copy_(inv_)
        input_rows.copy_((order // TOP_K).int())

    def dense_stage(out, inp, *args):
        out.copy_(inp.repeat(1, H // INTER))

    def unpermute(routed, weights_, inv, offsets, top_k, out):
        out.copy_(
            sum(weights_[:, k : k + 1] * routed[inv[:, k].long()] for k in range(top_k))
        )

    m64 = Mock(side_effect=m64_w13)
    monkeypatch.setattr(
        torch.ops._C, "nvfp4_prefill_m64_w13_sm70_out", m64, raising=False
    )
    monkeypatch.setattr(sm70_ops, "nvfp4_moe_dense_stage_sm70_out", dense_stage)
    monkeypatch.setattr(torch.ops._moe_C, "moe_unpermute", unpermute, raising=False)
    method = object.__new__(moe.ModelOptNvFp4SM70MoEMethod)
    method._apply_swiglu = Mock(side_effect=AssertionError("fused route"))
    get_buffers = method._get_buffers
    seen: dict[str, torch.Tensor] = {}

    def spy(*args):
        seen.update(get_buffers(*args))
        return seen

    method._get_buffers = spy
    out = method.apply(_layer(), x, weights, ids, None, None)
    assert m64.call_count == 1
    assert seen["gate_up"].shape == (0, 2 * INTER)
    expected = sum(
        weights[:, k : k + 1] * x[:, :INTER].repeat(1, H // INTER) for k in range(TOP_K)
    )
    torch.testing.assert_close(out, expected.half(), atol=1e-2, rtol=1e-3)
