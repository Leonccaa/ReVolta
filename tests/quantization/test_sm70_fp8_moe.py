# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.model_executor.layers.quantization import fp8_sm70_moe as moe


@pytest.mark.parametrize("dense_permute", (False, True))
def test_qwen4_35b_batched_fp8_uses_router_ids_and_written_buffers(
    monkeypatch, dense_permute
):
    rows, hidden, top_k = 4, 2048, 8
    x = torch.empty((rows, hidden), dtype=torch.float16)
    ids = torch.arange(rows * top_k, dtype=torch.int32).view(rows, top_k)
    weights = torch.full((rows, top_k), 1 / top_k)
    output = torch.full_like(x, 1)
    permuted_idx = torch.full((rows * top_k,), -1, dtype=torch.int32)
    buffers = dict.fromkeys(
        (
            "gate_up",
            "intermediate",
            "inv_permuted_idx",
            "permuted_experts_id",
            "permuted_input",
            "sort_workspace",
            "sorted_output",
            "sorted_row_idx",
            "token_expert_indices",
            "topk_ids_for_sort",
        )
    )
    buffers.update(
        output=output,
        permuted_idx=permuted_idx,
        expert_offsets=torch.zeros(257, dtype=torch.int32),
        expert_offsets64=torch.ones(257, dtype=torch.int64),
        topk_ids=torch.empty_like(ids),
    )
    layer = SimpleNamespace(
        apply_router_weight_on_input=False,
        local_num_experts=256,
        global_num_experts=256,
        expert_map=None,
        sm70_fp8_moe_permute_with_scratch=True,
        sm70_fp8_moe_batched_gemm=True,
        sm70_fp8_moe_batched_w13_per_expert_dispatch=False,
        sm70_fp8_moe_batched_w2_per_expert_dispatch=False,
        sm70_num_experts=256,
        sm70_w13_k_dim=2048,
        sm70_w13_n_dim=256,
        sm70_w2_k_dim=128,
        sm70_w2_n_dim=2048,
        w13_strided_ptrs_w=None,
        w13_strided_ptrs_s=None,
        w2_strided_ptrs_w=None,
        w2_strided_ptrs_s=None,
    )
    method = object.__new__(moe.Fp8SM70MoEMethod)
    method.group_size = 128
    monkeypatch.setattr(method, "_get_buffers", lambda *args: buffers)
    permute, unpermute = Mock(), Mock()
    monkeypatch.setattr(
        torch.ops._moe_C, "moe_permute_with_scratch", permute, raising=False
    )
    monkeypatch.setattr(torch.ops._moe_C, "moe_unpermute", unpermute, raising=False)
    monkeypatch.setattr(moe.sm70_ops, "fp8_moe_gemm_sm70_out", Mock())
    native_ops = SimpleNamespace(silu_and_mul=Mock())
    native_permute = Mock()
    if dense_permute:
        native_ops.qwen38_moe_permute_dense_sm70_out = native_permute
    monkeypatch.setattr(torch.ops, "_C", native_ops)

    assert method.apply(layer, x, weights, ids, None, None) is output
    if dense_permute:
        assert native_permute.call_args.args[1] is ids
        assert unpermute.call_args.args[3] is None
        assert torch.all(buffers["expert_offsets"] == 0)
        permute.assert_not_called()
    else:
        assert permute.call_args.args[1] is ids
        assert unpermute.call_args.args[3] is buffers["expert_offsets64"]
        assert torch.all(buffers["expert_offsets"] == 1)
    assert unpermute.call_args.args[-1] is output
    assert torch.all(permuted_idx == -1)
    assert torch.all(output == 1)
