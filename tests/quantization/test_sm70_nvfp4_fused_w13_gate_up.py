# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SM70 NVFP4 MoE's fused-SwiGLU W13 routes write the intermediate
directly, so their eager buffers hold no gate/up rows. CPU: the CUDA ops are
mocked, so these check the buffers and the route, not the kernels."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm import _sm70_ops as sm70_ops
from vllm.model_executor.layers.quantization import nvfp4_sm70_moe as moe

E, H, INTER, TOP_K = 512, 2560, 160, 10


def _layer(device: str = "cpu") -> NS:
    return NS(
        moe_config=NS(tp_size=4),
        global_num_experts=E,
        expert_map=None,
        sm70_nvfp4_num_experts=E,
        sm70_nvfp4_hidden_size=H,
        sm70_nvfp4_intermediate_size=INTER,
        sm70_nvfp4_top_k=TOP_K,
        sm70_nvfp4_w2_k_dim=INTER,
        sm70_nvfp4_w2_n_dim=H,
        sm70_nvfp4_group_size=16,
        sm70_nvfp4_qwen38_indexed_prefill=True,
        sm70_nvfp4_qwen38_fused_swiglu_prefill=True,
        sm70_nvfp4_qwen38_fast_prefill=True,
        sm70_nvfp4_qwen38_raw_scale=True,
        _nvfp4_sm70_dense_expert_ids=torch.arange(E, dtype=torch.int32, device=device),
        w13_tm_weight=torch.empty(0, device=device),
        w2_tm_weight=None,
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
    # 81600 x 320 fp16 (49.8 MiB) per MoE layer at an 8160-token lane chunk.
    layer = _layer("meta")
    method = object.__new__(moe.ModelOptNvFp4SM70MoEMethod)
    plain = method._eager_buffers(layer, 8160, True, False)
    fused = method._eager_buffers(layer, 8160, True, True)
    assert plain["gate_up"].shape == (81600, 2 * INTER)
    assert plain["gate_up"].dtype == torch.float16
    assert fused["gate_up"].shape == (0, 2 * INTER)
    for name, buf in plain.items():
        if name != "gate_up":
            assert fused[name].shape == buf.shape, name
            assert fused[name].dtype == buf.dtype, name


@pytest.mark.usefixtures("sort_workspace")
def test_m64_route_runs_without_gate_up(monkeypatch):
    # The lane's chunks take the M64 fused-W13 route (raw scales, fast
    # prefill, at least 1536 tokens).
    tokens = 1536
    x = torch.zeros(tokens, H, dtype=torch.float16)
    ids = torch.arange(tokens * TOP_K, dtype=torch.int32).view(tokens, TOP_K) % E
    weights = torch.ones(tokens, TOP_K)
    monkeypatch.setattr(sm70_ops, "onecat_sm70", lambda device: None)
    # The indexed prefill also reads this switch (on by default).
    monkeypatch.setenv("VLLM_SM70_NVFP4_MOE_GROUPED_PREFILL", "1")
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(moe, "is_exact_sm70_cuda", lambda *a, **k: True)
    monkeypatch.setattr(
        moe,
        "_raw_scale_tables",
        lambda layer, raw: NS(w2_tm_scales=None, w2_strided_ptrs_s=object()),
    )
    monkeypatch.setattr(sm70_ops, "nvfp4_expand_raw_scales_sm70_out", Mock())
    m64 = Mock()
    monkeypatch.setattr(
        torch.ops._C, "nvfp4_prefill_m64_w13_sm70_out", m64, raising=False
    )
    w2 = Mock()
    monkeypatch.setattr(sm70_ops, "nvfp4_moe_dense_stage_sm70_out", w2)
    monkeypatch.setattr(torch.ops._moe_C, "moe_unpermute", Mock(), raising=False)
    method = object.__new__(moe.ModelOptNvFp4SM70MoEMethod)
    method._apply_swiglu = Mock(side_effect=AssertionError("fused route"))
    get_buffers = method._get_buffers
    seen: dict[str, torch.Tensor] = {}

    def spy(*args):
        seen.update(get_buffers(*args))
        return seen

    method._get_buffers = spy
    method.apply(_layer(), x, weights, ids, None, None)
    assert m64.call_count == 1
    assert seen["gate_up"].shape == (0, 2 * INTER)
    # W13 writes, and W2 reads, the intermediate (not the empty gate/up).
    w2.assert_called_once()
    assert m64.call_args.args[0] is seen["intermediate"]
    assert w2.call_args.args[1] is seen["intermediate"]


def test_native_prefill_route(monkeypatch):
    # The optional 1CatRT kernels take the layer's own weights and scales.
    layer = _layer()
    x = torch.zeros(512, H, dtype=torch.float16)
    ids = torch.zeros(512, TOP_K, dtype=torch.int32)
    monkeypatch.setenv("VLLM_SM70_NVFP4_MOE_GROUPED_PREFILL", "1")
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(moe, "is_exact_sm70_cuda", lambda *a, **k: True)
    prefill = Mock()
    native = NS(nvfp4_prefill=prefill)
    monkeypatch.setattr(sm70_ops, "onecat_sm70", lambda device: native)
    method = object.__new__(moe.ModelOptNvFp4SM70MoEMethod)
    out = method.apply(layer, x, torch.ones(512, TOP_K), ids, None, None)
    args = prefill.call_args.args
    assert out is prefill.return_value and args[0] is x
    assert args[3] is layer.w13_tm_weight
