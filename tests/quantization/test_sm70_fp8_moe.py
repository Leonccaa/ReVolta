# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.nn import functional as F

from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
    _sm70_native_router_available,
)
from vllm.model_executor.layers.quantization import fp8_sm70_moe as moe


@pytest.mark.parametrize(
    ("flag", "experts", "hidden", "inter", "top_k", "expected"),
    [
        (False, 256, 2048, 128, 8, False),
        (True, 256, 2048, 128, 8, True),
        (True, 512, 2560, 160, 10, False),
    ],
)
def test_fp8_fused_decode_pack_admission(
    monkeypatch, flag, experts, hidden, inter, top_k, expected
):
    monkeypatch.setenv("VLLM_SM70_QWEN4_FP8_MOE_FUSED_DECODE", str(int(flag)))
    # The single-token compact route claims the weight layout where it is
    # available; the profile turns it off for this model.
    monkeypatch.setattr(moe, "_legacy_single_token_compact_enabled", lambda: False)
    moe.envs.disable_envs_cache()
    method = object.__new__(moe.Fp8SM70MoEMethod)
    method.weight_block_size = (128, 128)
    method.use_batched_gemm = True
    method.compact_compare_reference = False
    method.moe = SimpleNamespace(experts_per_token=top_k)
    layer = torch.nn.Module()
    layer.moe_config = SimpleNamespace(tp_size=4)
    layer.expert_map = None
    layer.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(architecture="Qwen4MoeForConditionalGeneration")
    )
    with torch.device("meta"):
        method.create_weights(layer, experts, hidden, inter, torch.float16)

    assert layer.sm70_fp8_fused_decode == expected


@pytest.mark.parametrize(
    ("rows", "dense_permute", "fused_decode", "decode_graph", "native"),
    [
        (4, False, False, True, False),
        (4, True, False, True, True),
        (4, True, True, True, False),
        (5, True, True, True, True),
        (16, True, True, True, True),
        (16, True, True, False, True),
    ],
)
def test_qwen4_35b_batched_fp8_uses_router_ids_and_written_buffers(
    monkeypatch, rows, dense_permute, fused_decode, decode_graph, native
):
    hidden, top_k = 2048, 8
    x = torch.empty((rows, hidden), dtype=torch.float16)
    ids = torch.arange(rows * top_k, dtype=torch.int32).view(rows, top_k)
    weights = torch.full((rows, top_k), 1 / top_k)
    output = torch.full_like(x, 1)
    permuted_idx = torch.full((rows * top_k,), -1, dtype=torch.int32)
    buffers = dict.fromkeys(
        (
            "permuted_experts_id",
            "permuted_input",
            "sort_workspace",
            "sorted_output",
            "token_expert_indices",
            "topk_ids_for_sort",
        )
    )
    buffers.update(
        output=output,
        intermediate=torch.empty(rows * top_k, 128),
        gate_up=torch.empty(rows * top_k, 256),
        sorted_row_idx=torch.empty(rows * top_k, dtype=torch.int32),
        inv_permuted_idx=torch.empty_like(ids),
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
        sm70_fp8_fused_decode=fused_decode,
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
        w2_tm_weight=torch.empty(0),
        w2_tm_scales=torch.empty(0),
    )
    method = object.__new__(moe.Fp8SM70MoEMethod)
    method.group_size = 128
    monkeypatch.setattr(method, "_get_buffers", lambda *args: buffers)
    permute, unpermute = Mock(), Mock()
    monkeypatch.setattr(
        torch.ops._moe_C, "moe_permute_with_scratch", permute, raising=False
    )
    monkeypatch.setattr(torch.ops._moe_C, "moe_unpermute", unpermute, raising=False)
    gemm = Mock()
    interleaved_silu = Mock()
    monkeypatch.setattr(moe.sm70_ops, "fp8_moe_gemm_sm70_out", gemm)
    monkeypatch.setattr(moe.sm70_ops, "silu_and_mul_interleaved", interleaved_silu)
    monkeypatch.setattr(moe, "use_sm70_decode_graph_semantics", lambda: decode_graph)
    native_ops = SimpleNamespace(silu_and_mul=Mock())
    native_permute = Mock()
    if dense_permute:
        native_ops.qwen38_moe_permute_dense_sm70_out = native_permute
    indexed_plan, indexed_w13, fused_w2 = Mock(), Mock(), Mock()
    if native:
        native_ops.qwen4_fp8_moe_indexed_plan_sm70_out = indexed_plan
        native_ops.fp8_moe_indexed_gated_w13_sm70_out = indexed_w13
        native_ops.fp8_moe_w2_batch_reduce_sm70_out = fused_w2
    monkeypatch.setattr(torch.ops, "_C", native_ops)

    assert method.apply(layer, x, weights, ids, None, None) is output
    use_fused = fused_decode and decode_graph
    use_native = use_fused and native
    if use_native:
        indexed_plan.assert_called_once_with(
            ids,
            buffers["expert_offsets"],
            buffers["sorted_row_idx"],
            buffers["inv_permuted_idx"],
        )
        indexed_w13.assert_called_once_with(
            buffers["intermediate"],
            x,
            buffers["sorted_row_idx"],
            buffers["expert_offsets"],
            layer.w13_strided_ptrs_w,
            layer.w13_strided_ptrs_s,
            False,
        )
        native_permute.assert_not_called()
        gemm.assert_not_called()
    elif use_fused:
        w13 = gemm.call_args_list[0].args
        assert w13[0] is buffers["intermediate"]
        assert w13[-1] is True
    else:
        w13 = gemm.call_args_list[0].args
        assert w13[0] is buffers["gate_up"]
        assert w13[-1] is False
        activation = interleaved_silu if fused_decode else native_ops.silu_and_mul
        activation.assert_called_once_with(buffers["intermediate"], buffers["gate_up"])
    if use_fused:
        interleaved_silu.assert_not_called()
        native_ops.silu_and_mul.assert_not_called()
    if use_native:
        unpermute.assert_not_called()
        fused_w2.assert_called_once_with(
            output,
            buffers["intermediate"],
            layer.w2_tm_weight,
            layer.w2_tm_scales,
            buffers["expert_offsets"],
            buffers["inv_permuted_idx"],
            weights,
        )
    else:
        indexed_plan.assert_not_called()
        indexed_w13.assert_not_called()
        fused_w2.assert_not_called()
        assert gemm.call_count == 2
        assert unpermute.call_args.args[-1] is output
        offsets = None if dense_permute else buffers["expert_offsets64"]
        assert unpermute.call_args.args[3] is offsets
    if dense_permute:
        if not use_native:
            assert native_permute.call_args.args[1] is ids
        assert torch.all(buffers["expert_offsets"] == 0)
        permute.assert_not_called()
    else:
        assert permute.call_args.args[1] is ids
        assert torch.all(buffers["expert_offsets"] == 1)
    assert torch.all(permuted_idx == -1)
    assert torch.all(output == 1)


@pytest.mark.parametrize("native_w2", [False, True])
def test_qwen4_fp8_prefill_uses_indexed_w13_and_matching_w2_routes(
    monkeypatch, native_w2
):
    rows, hidden, top_k = 1536, 2048, 8
    x = torch.empty(rows, hidden, dtype=torch.float16)
    ids = (torch.arange(rows * top_k, dtype=torch.int32) % 256).view(rows, top_k)
    weights = torch.full((rows, top_k), 1 / top_k)
    expert_offsets = torch.zeros(257, dtype=torch.int32)
    expert_offsets64 = torch.ones(257, dtype=torch.int64)
    buffers = dict.fromkeys(
        (
            "token_expert_indices",
            "inv_permuted_idx",
            "sort_workspace",
            "permuted_experts_id",
            "topk_ids_for_sort",
            "intermediate",
            "sorted_output",
        )
    )
    buffers.update(
        output=torch.empty_like(x),
        sorted_row_idx=torch.empty(rows * top_k, dtype=torch.int32),
        sorted_expert_ids=torch.empty(rows * top_k, dtype=torch.int32),
        permuted_idx=torch.empty(rows * top_k, dtype=torch.int32),
        expert_offsets=expert_offsets,
        expert_offsets64=expert_offsets64,
    )
    layer = SimpleNamespace(
        apply_router_weight_on_input=False,
        local_num_experts=256,
        global_num_experts=256,
        expert_map=None,
        sm70_fp8_fused_decode=True,
        sm70_fp8_moe_permute_with_scratch=True,
        sm70_fp8_moe_batched_gemm=True,
        sm70_fp8_moe_batched_w13_per_expert_dispatch=False,
        sm70_fp8_moe_batched_w2_per_expert_dispatch=False,
        sm70_num_experts=256,
        sm70_w2_k_dim=128,
        sm70_w2_n_dim=hidden,
        w13_strided_ptrs_w=object(),
        w13_strided_ptrs_s=object(),
        w2_strided_ptrs_w=object(),
        w2_strided_ptrs_s=object(),
        w2_tm_weight=object(),
        w2_tm_scales=object(),
    )
    method = object.__new__(moe.Fp8SM70MoEMethod)
    method.group_size = 128
    get_buffers = Mock(return_value=buffers)
    monkeypatch.setattr(method, "_get_buffers", get_buffers)
    monkeypatch.setattr(moe, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        moe,
        "get_forward_context",
        lambda: SimpleNamespace(additional_kwargs={"qsa_has_prefill": True}),
    )
    metadata, unpermute, grouped_w2 = Mock(), Mock(), Mock()
    monkeypatch.setattr(
        torch.ops._moe_C, "moe_permute_metadata_with_scratch", metadata, raising=False
    )
    monkeypatch.setattr(torch.ops._moe_C, "moe_unpermute", unpermute, raising=False)
    monkeypatch.setattr(moe.sm70_ops, "fp8_moe_gemm_sm70_out", grouped_w2)
    indexed_w13, prefill_w2 = Mock(), Mock()
    ops = SimpleNamespace(fp8_moe_indexed_gated_w13_sm70_out=indexed_w13)
    if native_w2:
        ops.qwen4_fp8_m64_w2_prefill_sm70_out = prefill_w2
    monkeypatch.setattr(torch.ops, "_C", ops)

    assert method.apply(layer, x, weights, ids, None, None) is buffers["output"]
    get_buffers.assert_called_once_with(
        layer, rows * top_k, rows, indexed_prefill=True, fused_prefill_w2=native_w2
    )
    assert metadata.call_args.args[1] is ids
    assert metadata.call_args.args[9] is buffers["permuted_idx"]
    assert metadata.call_args.args[10] is buffers["sorted_expert_ids"]
    assert indexed_w13.call_args.args[2] is buffers["sorted_expert_ids"]
    assert torch.equal(expert_offsets.long(), expert_offsets64)
    if native_w2:
        assert prefill_w2.call_args.args[3] is buffers["permuted_idx"]
        assert prefill_w2.call_args.args[4] is weights
        grouped_w2.assert_not_called()
        unpermute.assert_not_called()
    else:
        prefill_w2.assert_not_called()
        grouped_w2.assert_called_once()
        unpermute.assert_called_once()


def test_qwen4_35b_fp8_fused_decode_matches_turbomind(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("SM70 CUDA required")

    torch.manual_seed(42)
    rows, experts, hidden, inter, top_k = 16, 256, 2048, 128, 8
    slots = rows * top_k
    ops = torch.ops._C
    sm70_ops = moe.sm70_ops

    def pack(n, k, interleave):
        prepared = []
        reference = []
        for _ in range(top_k):
            weight = torch.randn(n, k, device="cuda").to(torch.float8_e4m3fn)
            scales = torch.rand(n // 128, k // 128, device="cuda") * 0.04 + 0.01
            prepared.append(sm70_ops.fp8_sm70_prepare(weight, scales, 128, interleave))
            scale_half = scales.half().repeat_interleave(128, 0)
            reference.append(weight.half() * scale_half.repeat_interleave(128, 1))
        packed_weights, packed_scales, metadata = zip(*prepared)
        expert_to_weight = torch.arange(experts, device="cuda") % top_k
        weight = torch.stack(packed_weights)[expert_to_weight]
        scales = torch.stack(packed_scales)[expert_to_weight]
        ld, scale_ld = metadata[0].tolist()
        ptrs = sm70_ops.awq_moe_build_strided_ptrs(
            weight, scales, ld, scale_ld, experts
        )
        return weight, scales, ptrs, torch.stack(reference)

    x = torch.randn(rows, hidden, device="cuda", dtype=torch.float16) * 0.1
    # Reuse each expert across more than eight tokens and vary the top-k order.
    ids = (
        torch.arange(top_k, device="cuda") + torch.arange(rows, device="cuda")[:, None]
    )
    ids = ((ids % top_k) * 31).to(torch.int32)
    weights = torch.rand(rows, top_k, device="cuda").softmax(dim=-1)
    offsets = torch.empty(experts + 1, device="cuda", dtype=torch.int32)
    indices = torch.empty(slots, device="cuda", dtype=torch.int32)
    inverse = torch.empty_like(ids)
    gathered = x.new_empty((slots, hidden))
    _w13, _s13, ptr13, ref_w13 = pack(2 * inter, hidden, True)
    w2, s2, ptr2, ref_w2 = pack(hidden, inter, False)

    ops.qwen38_moe_permute_dense_sm70_out(x, ids, gathered, offsets, indices, inverse)
    gate_up = x.new_empty((slots, 2 * inter))
    expected_inter = x.new_empty((slots, inter))
    sm70_ops.fp8_moe_gemm_sm70_out(
        gate_up, gathered, offsets, *ptr13, experts, hidden, 2 * inter, 128, False
    )
    sm70_ops.silu_and_mul_interleaved(expected_inter, gate_up)
    sorted_w2 = x.new_empty((slots, hidden))
    expected = torch.empty_like(x)
    sm70_ops.fp8_moe_gemm_sm70_out(
        sorted_w2, expected_inter, offsets, *ptr2, experts, inter, hidden, 128, False
    )
    torch.ops._moe_C.moe_unpermute(sorted_w2, weights, inverse, None, top_k, expected)

    indexed_offsets = torch.empty_like(offsets)
    indexed_rows = torch.empty_like(indices)
    indexed_inverse = torch.empty_like(inverse)
    ops.qwen4_fp8_moe_indexed_plan_sm70_out(
        ids, indexed_offsets, indexed_rows, indexed_inverse
    )
    torch.testing.assert_close(indexed_offsets, offsets)
    torch.testing.assert_close(indexed_rows, indices // top_k)
    torch.testing.assert_close(indexed_inverse, inverse)
    actual_inter = torch.empty_like(expected_inter)
    ops.fp8_moe_indexed_gated_w13_sm70_out(
        actual_inter, x, indexed_rows, indexed_offsets, *ptr13, False
    )
    torch.testing.assert_close(actual_inter, expected_inter, rtol=2e-3, atol=2e-3)

    actual = torch.empty_like(x)
    ops.fp8_moe_w2_batch_reduce_sm70_out(
        actual, expected_inter, w2, s2, indexed_offsets, indexed_inverse, weights
    )
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)

    assert _sm70_native_router_available()
    router = torch.ops.vllm_sm70_router
    shared_act = x.new_empty((rows, inter)).normal_(std=0.15)
    shared_down = x.new_empty((hidden, inter)).normal_(std=0.05)
    shared_gate = x.new_empty((1, hidden)).normal_(std=0.05)
    # All eight selected experts stay active past one HMMA row tile at M16.
    # Ramp the logits so the reference has no near-ties.
    logits = torch.arange(experts, device=x.device, dtype=x.dtype) / 32
    logits = logits.expand(rows, -1).contiguous()
    for m in (1, 4, 8, 9, 16):
        mx, ma = x[:m], shared_act[:m]
        weights_m = weights[:m]
        rows_m = indexed_rows[: m * top_k]
        inverse_m = indexed_inverse.view(-1)[: m * top_k]
        inter_m = actual_inter[: m * top_k]
        router.select_and_plan_e256_k8_dense(
            weights_m, indexed_offsets, rows_m, inverse_m, logits[:m]
        )
        selected, ids_m = logits[:m].float().topk(top_k, dim=1)
        torch.testing.assert_close(weights_m, selected.softmax(dim=1))
        torch.testing.assert_close(
            indexed_offsets[1:] - indexed_offsets[:-1],
            ids_m.flatten().bincount(minlength=experts).int(),
        )
        torch.testing.assert_close(
            torch.searchsorted(indexed_offsets[1:], inverse_m, right=True),
            ids_m.flatten(),
        )
        torch.testing.assert_close(
            rows_m[inverse_m.long()],
            torch.arange(m, device=x.device, dtype=torch.int32).repeat_interleave(
                top_k
            ),
        )
        ops.fp8_moe_indexed_gated_w13_sm70_out(
            inter_m, mx, rows_m, indexed_offsets, *ptr13, False
        )
        ops.fp8_moe_w2_batch_reduce_sm70_out(
            expected[:m], inter_m, w2, s2, indexed_offsets, inverse_m, weights_m
        )
        ops.fp8_moe_w2_batch_reduce_shared_sm70_out(
            actual[:m],
            inter_m,
            w2,
            s2,
            indexed_offsets,
            inverse_m,
            weights_m,
            mx,
            ma,
            shared_down,
            shared_gate,
        )
        shared = F.linear(ma, shared_down) * F.linear(mx, shared_gate).sigmoid()
        torch.testing.assert_close(
            actual[:m], expected[:m] + shared, rtol=2e-3, atol=2e-3
        )

    from vllm.config.compilation import CUDAGraphMode
    from vllm.models.qwen4_exp.nvidia import sm70_moe_decode as block_moe
    from vllm.v1.worker.workspace import WorkspaceManager

    manager = WorkspaceManager(torch.device("cuda"))
    monkeypatch.setattr(block_moe, "current_workspace_manager", lambda: manager)
    router_w = x.new_zeros((experts, hidden))
    router_w[:, 0] = torch.arange(experts, device=x.device) / 32
    # One expert is selected by every row, even when the other routes change.
    router_w[experts // 2, 0] = 0
    router_w[experts // 2, 1] = 9
    up_w = x.new_empty((2 * inter, hidden)).normal_(std=0.03)
    runner = block_moe.MoERunner.__new__(block_moe.MoERunner)
    torch.nn.Module.__init__(runner)
    runner._encode_layer_name = lambda: "mlp"
    block = SimpleNamespace(
        experts=SimpleNamespace(
            runner=runner,
            w13_strided_ptrs_w=ptr13[0],
            w13_strided_ptrs_s=ptr13[1],
            sm70_fp8_moe_batched_w13_per_expert_dispatch=False,
            w2_tm_weight=w2,
            w2_tm_scales=s2,
        ),
        gate=SimpleNamespace(weight=router_w),
        shared_expert_gate=SimpleNamespace(weight=shared_gate),
        shared_expert=SimpleNamespace(
            gate_up_proj=SimpleNamespace(weight=up_w),
            down_proj=SimpleNamespace(weight=shared_down),
        ),
        _sm70_moe_shared_up=None,
    )
    monkeypatch.setattr(block_moe, "_enabled", lambda: False)
    monkeypatch.setattr(block_moe, "_fp8_enabled", lambda: True)
    monkeypatch.setattr(block_moe, "_fp8_runner", lambda _: runner)
    import vllm.distributed.parallel_state as parallel_state

    # No TP group in this single-process test: the coordinated W13 tuning in
    # reserve_capture_workspace then measures on this device alone.
    monkeypatch.setattr(
        parallel_state, "get_tp_group", lambda: SimpleNamespace(world_size=1)
    )
    block_moe.reserve_capture_workspace(block)
    manager.lock()
    monkeypatch.setattr(block_moe, "get_layer_from_name", lambda _: None)
    monkeypatch.setattr(
        block_moe,
        "get_forward_context",
        lambda: SimpleNamespace(
            no_compile_layers={"mlp": block},
            cudagraph_runtime_mode=CUDAGraphMode.FULL,
            is_uniform_decode=True,
            additional_kwargs={},
        ),
    )

    def check_block(mx, actual):
        m = mx.shape[0]
        _, _, route_weights, rows, inverse, offsets, w13_out = block_moe._fp8_workspace(
            m
        )
        logits = F.linear(mx, router_w)
        selected, selected_ids = logits.float().topk(top_k, dim=1)
        selected_weights = selected.softmax(dim=1)
        token_ids = torch.arange(m, device=x.device)
        torch.testing.assert_close(route_weights, selected_weights)
        torch.testing.assert_close(
            offsets[1:] - offsets[:-1],
            selected_ids.flatten().bincount(minlength=experts).int(),
        )
        torch.testing.assert_close(
            torch.searchsorted(offsets[1:], inverse, right=True),
            selected_ids.flatten(),
        )
        torch.testing.assert_close(
            rows[inverse.long()], token_ids.int().repeat_interleave(top_k)
        )
        weight_ids = selected_ids % top_k
        gate, up = (mx @ ref_w13.transpose(1, 2)).chunk(2, dim=-1)
        inter_ref = F.silu(gate) * up
        torch.testing.assert_close(
            w13_out[inverse.long()].view(m, top_k, inter),
            inter_ref[weight_ids, token_ids[:, None]],
            rtol=2e-3,
            atol=2e-3,
        )
        w2_ref = torch.bmm(inter_ref, ref_w2.transpose(1, 2))
        routed = w2_ref[weight_ids, token_ids[:, None]].float()
        expected = (routed * selected_weights[..., None]).sum(dim=1).half()
        gate, up = F.linear(mx, up_w).chunk(2, dim=-1)
        expected += (
            F.linear(F.silu(gate) * up, shared_down)
            * F.linear(mx, shared_gate).sigmoid()
        )
        torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)

    decode = torch.ops.vllm.qwen4_sm70_moe_decode
    for m in (17, 24, 32, 40, 41, 48, 64):
        mx = x.new_empty((m, hidden)).normal_(std=0.1)
        mx[:, 0] = torch.where(torch.arange(m, device=x.device) % 2 == 0, 1, -1)
        mx[:, 1] = 1
        check_block(mx, decode(mx, "mlp", False))

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = decode(mx, "mlp", False)
        mx[:, 0].neg_()
        graph.replay()
        check_block(mx, captured)
