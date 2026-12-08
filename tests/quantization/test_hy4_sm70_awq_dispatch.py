# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm.model_executor.layers.quantization import awq_sm70_moe as moe
from vllm.model_executor.warmup import awq_sm70_warmup as warmup

pytestmark = pytest.mark.skip_global_cleanup


def _awq_layer(qwen=False):
    hidden, intermediate, topk = (2560, 160, 10) if qwen else (1536, 384, 16)
    return NS(
        moe_config=NS(tp_size=4),
        expert_map=None,
        apply_router_weight_on_input=False,
        global_num_experts=512,
        local_num_experts=512,
        sm70_num_experts=512,
        swiglu_limit=None if qwen else 10.0,
        sm70_hidden_logical_size=hidden,
        sm70_w13_k_dim=hidden,
        sm70_w13_n_dim=intermediate * 2,
        sm70_w2_k_dim=intermediate,
        sm70_w2_n_dim=hidden,
        sm70_awq_moe_batched_gemm=True,
        sm70_awq_moe_w13_interleaved=qwen,
        sm70_awq_moe_int4_zero=False,
        sm70_awq_checkpoint_group_size=32,
        sm70_awq_moe_legacy_single_token_compact=False,
        sm70_awq_qwen38_grouped_qpn=qwen,
        sm70_awq_qwen38_grouped_qpn_max_tokens=40,
        w13_tm_weight=torch.empty(512, hidden, intermediate // 4, device="meta"),
        w2_tm_weight=torch.empty(512, intermediate, hidden // 8, device="meta"),
        w13_tm_scales=object(),
        w2_tm_scales=object(),
    ), topk


@pytest.mark.parametrize(
    "field,value",
    [
        ("moe_config", NS(tp_size=2)),
        ("expert_map", torch.empty(512)),
        ("swiglu_limit", None),
        ("sm70_awq_moe_w13_interleaved", True),
        ("sm70_awq_moe_int4_zero", True),
        ("sm70_awq_checkpoint_group_size", 64),
        ("w2_tm_weight", torch.empty(512, 320, 192, device="meta")),
    ],
)
def test_hy4_admits_only_supported_layout(field, value):
    layer, topk = _awq_layer()
    assert moe._hy4_grouped_layer_contract(layer, 32, topk)
    setattr(layer, field, value)
    assert not moe._hy4_grouped_layer_contract(layer, 32, topk)


@pytest.mark.parametrize(
    "qwen,m,max_chunks,expected",
    [
        (False, 1, 2, [1]),
        (False, 32, 2, [32]),
        (False, 33, 2, [17, 16]),
        (False, 48, 2, [24, 24]),
        (False, 64, 2, [32, 32]),
        (False, 65, 2, []),
        (False, 65, 3, [22, 22, 21]),
        (False, 97, 3, []),
        (True, 6, 2, [6]),
    ],
)
def test_awq_apply_dispatch(monkeypatch, qwen, m, max_chunks, expected):
    layer, topk = _awq_layer(qwen)
    layer.sm70_grouped_moe_tuning = moe.Sm70GroupedMoeConfig(hy4_max_chunks=max_chunks)
    layer.sm70_awq_hy4_grouped_decode = moe._hy4_grouped_layer_contract(layer, 32, topk)
    assert layer.sm70_awq_hy4_grouped_decode is not qwen
    hidden = layer.sm70_hidden_logical_size
    x = torch.zeros(m, hidden, dtype=torch.float16)
    weights = torch.full((m, topk), 1 / topk, dtype=torch.float32)
    ids = torch.arange(topk, dtype=torch.int32).expand(m, -1).contiguous()
    buffers = dict(
        output=torch.empty_like(x),
        topk_ids=torch.empty_like(ids),
        intermediate=torch.empty(m * topk, layer.sm70_w2_k_dim),
        grouped_plan=torch.empty(2056, dtype=torch.int32),
        sorted_output=torch.empty(m * topk, hidden),
        token_expert_indices=torch.empty_like(ids),
        permuted_input=torch.empty_like(x),
        expert_offsets64=torch.empty(513),
        inv_permuted_idx=torch.empty_like(ids),
        permuted_idx=torch.empty(m * topk, dtype=torch.int32),
        sort_workspace=torch.empty(0),
        permuted_experts_id=torch.empty(0),
        sorted_row_idx=torch.empty(0),
        topk_ids_for_sort=torch.empty(0),
    )
    method = object.__new__(moe.AWQSM70MoEMethod)
    monkeypatch.setattr(method, "_get_buffers", lambda *args: buffers)
    qwen_op, hy4_op = Mock(), Mock()
    monkeypatch.setattr(moe.sm70_ops, "awq_moe_grouped_decode_sm70_out", qwen_op)
    monkeypatch.setattr(moe.sm70_ops, "hy4_awq_grouped_decode_sm70_out", hy4_op)
    permute = Mock(side_effect=RuntimeError("TurboMind permute"))
    monkeypatch.setattr(
        torch.ops._moe_C, "moe_permute_with_scratch", permute, raising=False
    )
    if not expected:
        with pytest.raises(RuntimeError, match="TurboMind permute"):
            method.apply(layer, x, weights, ids, None, None)
        qwen_op.assert_not_called()
        hy4_op.assert_not_called()
        return

    assert method.apply(layer, x, weights, ids, None, None) is buffers["output"]
    permute.assert_not_called()
    if qwen:
        hy4_op.assert_not_called()
        qwen_op.assert_called_once()
        assert qwen_op.call_args.args[3].shape[0] == m
    else:
        qwen_op.assert_not_called()
        assert [call.args[4].shape[0] for call in hy4_op.call_args_list] == expected
        assert all(
            call.args[3] is buffers["grouped_plan"] for call in hy4_op.call_args_list
        )


def test_qwen_grouped_warmup_args(monkeypatch):
    layer, _ = _awq_layer(qwen=True)
    layer.sm70_awq_hy4_grouped_decode = False
    layer.w13_tm_scales = torch.empty(0, device="cpu")
    layer.sm70_awq_qwen38_grouped_qpn_pack_rows = 16
    monkeypatch.setenv("VLLM_SM70_AWQ_QWEN38_GROUPED_QPN_SPLIT", "8")
    qwen_op, hy4_op = Mock(), Mock()
    monkeypatch.setattr(warmup.sm70_ops, "awq_moe_grouped_decode_sm70_out", qwen_op)
    monkeypatch.setattr(warmup.sm70_ops, "hy4_awq_grouped_decode_sm70_out", hy4_op)

    assert warmup._warmup_moe_grouped_qpn([layer]) == qwen_op.call_count == 39
    assert warmup._warmup_moe_hy4_grouped([layer]) == 0
    hy4_op.assert_not_called()
    for rows, call in enumerate(qwen_op.call_args_list, start=2):
        out, intermediate, plan, x, w13, s13, w2, s2, ids, topk, split, pack = call.args
        for tensor, shape, dtype in (
            (out, (rows, 2560), torch.float16),
            (intermediate, (rows * 10, 160), torch.float16),
            (plan, (1928,), torch.int32),
        ):
            assert tensor.shape == shape and tensor.dtype == dtype
            assert tensor.device == x.device and tensor.is_contiguous()
        torch.testing.assert_close(
            x, torch.zeros(rows, 2560, dtype=torch.float16), atol=0, rtol=0
        )
        expected_ids = (torch.arange(rows * 10, dtype=torch.int32) % 512).view(rows, 10)
        torch.testing.assert_close(ids, expected_ids, atol=0, rtol=0)
        torch.testing.assert_close(
            topk, torch.full((rows, 10), 0.1, dtype=torch.float32), atol=0, rtol=0
        )
        assert w13 is layer.w13_tm_weight and s13 is layer.w13_tm_scales
        assert w2 is layer.w2_tm_weight and s2 is layer.w2_tm_scales
        assert (split, pack) == (8, 16)
