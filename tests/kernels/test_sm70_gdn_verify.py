# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

import vllm._custom_ops  # noqa: F401
from vllm.model_executor.layers.fla.ops.fused_sigmoid_gating import (
    fused_sigmoid_gating_delta_rule_update,
    fused_sigmoid_gating_delta_rule_update_mixed_qkv,
)
from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import PAD_SLOT_ID

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
    reason="requires SM70 and sm70_gdn_verify_out",
)

H, HV, K = 4, 8, 128  # TP4 shard of Qwen4-35B-A3B GDN


def test_cuda_qwen4_tp2_flashqla_decode_matches_triton():
    from flash_qla.ops.gated_delta_rule.chunk.sm70.fused_fwd import (
        gdn_decode_mixed_qkv_global_state_sm70,
    )

    torch.manual_seed(123)
    h, hv, tokens = 8, 16, 2
    qkv = torch.randn(tokens, 6144, device="cuda", dtype=torch.float16)[:, :4096]
    a, b = torch.randn(2, tokens, hv, device="cuda", dtype=torch.float16)
    a_log = torch.randn(hv, device="cuda") * 0.5
    dt_bias = torch.randn(hv, device="cuda") * 0.5
    state = torch.randn(3, hv, K, K, device="cuda") * 0.1
    ref_state = state.clone()
    slots = torch.tensor([2, 1], device="cuda", dtype=torch.int32)
    out = qkv.new_empty((tokens, hv, K))
    gdn_decode_mixed_qkv_global_state_sm70(qkv, a, b, a_log, dt_bias, state, slots, out)
    ref, _ = fused_sigmoid_gating_delta_rule_update_mixed_qkv(
        A_log=a_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        mixed_qkv=qkv,
        num_q_heads=h,
        num_v_heads=hv,
        head_k_dim=K,
        head_v_dim=K,
        initial_state=ref_state,
        inplace_final_state=True,
        cu_seqlens=torch.arange(tokens + 1, device="cuda", dtype=torch.int32),
        ssm_state_indices=slots,
        use_qk_l2norm_in_kernel=True,
    )
    torch.testing.assert_close(out.float(), ref[0].float(), atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(state, ref_state, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("tokens", [1, 5, 8])
@pytest.mark.parametrize("accepted", [1, 3])
def test_cuda_verify_matches_triton(tokens, accepted):
    torch.manual_seed(tokens * 7 + accepted)
    dev = "cuda"
    slots = 8
    qkv = (torch.randn(tokens, 2 * H * K + HV * K, device=dev) * 0.5).half()
    a = torch.randn(tokens, HV, device=dev).half()
    b = torch.randn(tokens, HV, device=dev).half()
    A_log = torch.randn(HV, device=dev) * 0.5
    dt_bias = torch.randn(HV, device=dev) * 0.5
    state = torch.randn(slots + 1, HV, K, K, device=dev) * 0.1
    cu = torch.tensor([0, tokens], device=dev, dtype=torch.int32)
    idx = torch.arange(1, tokens + 1, device=dev, dtype=torch.int32).view(1, tokens)
    nacc = torch.tensor([min(accepted, tokens)], device=dev, dtype=torch.int32)
    ref_state = state.clone()
    ref, _ = fused_sigmoid_gating_delta_rule_update_mixed_qkv(
        A_log=A_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        mixed_qkv=qkv,
        num_q_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=K,
        initial_state=ref_state,
        inplace_final_state=True,
        cu_seqlens=cu,
        ssm_state_indices=idx,
        num_accepted_tokens=nacc,
        use_qk_l2norm_in_kernel=True,
    )
    out = torch.empty(tokens, HV, K, device=dev, dtype=torch.half)
    new_state = state.clone()
    torch.ops._C.sm70_gdn_verify_out(
        qkv,
        a,
        b,
        A_log,
        dt_bias,
        new_state,
        out,
        cu,
        idx,
        nacc,
        H,
        HV,
        K**-0.5,
        1,
        None,
        None,
        None,
        tokens,
    )
    torch.testing.assert_close(
        out.float(), ref.reshape(tokens, HV, K).float(), atol=2e-3, rtol=2e-3
    )
    torch.testing.assert_close(new_state, ref_state, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize(
    "requests,hv",
    [(n, hv) for hv in (12, 24) for n in (1, 2, 4, 8)] + [(1, 16), (8, 16)],
)
def test_cuda_verify_head_groups_and_batches(requests, hv):
    torch.manual_seed(100 + requests * 13 + hv)
    dev = "cuda"
    h = 4 if hv == 12 else 8
    per_req = 5
    tokens = requests * per_req
    slots = requests * per_req + 4
    qkv = (torch.randn(tokens, 2 * h * K + hv * K, device=dev) * 0.5).half()
    a = torch.randn(tokens, hv, device=dev).half()
    b = torch.randn(tokens, hv, device=dev).half()
    A_log = torch.randn(hv, device=dev) * 0.5
    dt_bias = torch.randn(hv, device=dev) * 0.5
    state = torch.randn(slots, hv, K, K, device=dev) * 0.1
    cu = torch.arange(0, tokens + 1, per_req, device=dev, dtype=torch.int32)
    idx = (
        torch.arange(1, requests * per_req + 1, device=dev, dtype=torch.int32)
        .view(requests, per_req)
        .contiguous()
    )
    nacc = torch.tensor(
        [(r % per_req) + 1 for r in range(requests)], device=dev, dtype=torch.int32
    )
    ref_state = state.clone()
    ref, _ = fused_sigmoid_gating_delta_rule_update_mixed_qkv(
        A_log=A_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        mixed_qkv=qkv,
        num_q_heads=h,
        num_v_heads=hv,
        head_k_dim=K,
        head_v_dim=K,
        initial_state=ref_state,
        inplace_final_state=True,
        cu_seqlens=cu,
        ssm_state_indices=idx,
        num_accepted_tokens=nacc,
        use_qk_l2norm_in_kernel=True,
    )
    out = torch.empty(tokens, hv, K, device=dev, dtype=torch.half)
    new_state = state.clone()
    torch.ops._C.sm70_gdn_verify_out(
        qkv,
        a,
        b,
        A_log,
        dt_bias,
        new_state,
        out,
        cu,
        idx,
        nacc,
        h,
        hv,
        K**-0.5,
        1,
        None,
        None,
        None,
        per_req,
    )
    torch.testing.assert_close(
        out.float(), ref.reshape(tokens, hv, K).float(), atol=2e-3, rtol=2e-3
    )
    torch.testing.assert_close(new_state, ref_state, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize(
    ("tp", "requests", "query_len"),
    [
        (4, 1, 4),
        (4, 3, 4),
        (4, 8, 2),
        (4, 9, 2),
        (4, 12, 2),
        (4, 16, 2),
        (4, 12, 4),
        (4, 16, 4),
        (2, 1, 4),
        (2, 9, 2),
    ],
)
def test_cuda_gated_norm_verify_writes_per_position_states(
    monkeypatch, tp, requests, query_len
):
    torch.manual_seed(123)
    device = "cuda"
    width = 4  # The state table keeps the MTP3 capacity when DSD selects q2.
    h, hv = (16 // tp, 32 // tp)
    qkv_width = (2 * h + hv) * K
    tokens = requests * query_len
    proj = 0.25 * torch.randn(tokens, qkv_width + hv * K, device=device).half()
    qkv = proj[:, :qkv_width]
    z = proj[:, qkv_width:].view(tokens, hv, K)
    a, b = torch.randn(2, tokens, hv, device=device, dtype=torch.float16)
    indices = torch.arange(requests * width, device=device, dtype=torch.int32).view(
        requests, width
    )
    cu = torch.arange(0, tokens + 1, query_len, device=device, dtype=torch.int32)
    selectors = (
        torch.arange(requests, device=device, dtype=torch.int32) + 2
    ) % width + 1
    conv = 0.25 * torch.randn(requests * width, qkv_width, 6, device=device).half()
    ssm = 0.1 * torch.randn(requests * width, hv, K, K, device=device)
    ref_conv, ref_ssm = conv.clone(), ssm.clone()
    out = torch.full((tokens, hv, K), float("nan"), device=device, dtype=torch.half)
    weight = 0.1 * torch.randn(qkv_width, 4, device=device).half()
    layer = object.__new__(gdn.QwenGatedDeltaNetAttention)
    torch.nn.Module.__init__(layer)
    layer.tp_size, layer.num_k_heads, layer.num_v_heads = tp, 16, 32
    layer.conv1d = SimpleNamespace(weight=weight.unsqueeze(1), bias=None)
    layer.activation = "silu"
    layer.A_log = torch.randn(hv, device=device) * 0.5
    layer.dt_bias = torch.randn(hv, device=device, dtype=torch.half) * 0.5
    layer.norm = SimpleNamespace(
        weight=torch.randn(K, device=device, dtype=torch.half),
        eps=1e-6,
        activation="sigmoid",
    )
    monkeypatch.setattr(gdn, "is_conv_state_dim_first", lambda: True)
    metadata = GDNAttentionMetadata(
        0,
        0,
        0,
        0,
        requests,
        tokens,
        tokens,
        spec_query_start_loc=cu,
        spec_state_indices_tensor=indices,
        spec_state_slot_selectors=selectors,
    )

    def verify():
        assert layer._forward_sm70_direct_verify_norm(
            metadata, qkv, a, b, z, out, (conv, ssm)
        )

    ref_qkv = qkv.clone()
    live_tokens = tokens
    if query_len == 2:
        # Capture the full tier, then replay with an empty trailing sequence.
        verify()
        qkv.copy_(ref_qkv)
        conv.copy_(ref_conv)
        ssm.copy_(ref_ssm)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            verify()
        qkv.copy_(ref_qkv)
        conv.copy_(ref_conv)
        ssm.copy_(ref_ssm)
        live_tokens -= query_len
        cu[-1] = live_tokens
        indices[-1].fill_(PAD_SLOT_ID)
        selectors[-1] = 1
        graph.replay()
    else:
        verify()

    ref_qkv = causal_conv1d_update(
        ref_qkv,
        ref_conv,
        weight,
        activation="silu",
        conv_state_indices=indices[:, 0],
        num_accepted_tokens=selectors,
        query_start_loc=cu,
        max_query_len=width,
    )
    q, k, v = [
        part.contiguous().view(1, tokens, heads, K)
        for part, heads in zip(
            ref_qkv.split((h * K, h * K, hv * K), dim=-1), (h, h, hv)
        )
    ]
    ref, _ = fused_sigmoid_gating_delta_rule_update(
        A_log=layer.A_log,
        a=a,
        b=b,
        dt_bias=layer.dt_bias,
        q=q,
        k=k,
        v=v,
        initial_state=ref_ssm,
        inplace_final_state=True,
        cu_seqlens=cu,
        ssm_state_indices=indices,
        num_accepted_tokens=selectors,
        use_qk_l2norm_in_kernel=True,
    )
    ref_norm = torch.ops.vllm.sm70_rmsnorm_gated_exact(
        ref[0, :live_tokens].reshape(-1, K),
        z[:live_tokens].reshape(-1, K).contiguous(),
        layer.norm.weight,
        layer.norm.eps,
        False,
    )
    torch.testing.assert_close(
        out[:live_tokens].reshape_as(ref_norm), ref_norm, atol=2e-3, rtol=2e-3
    )
    torch.testing.assert_close(ssm, ref_ssm, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(conv, ref_conv, atol=0, rtol=0)
    assert torch.count_nonzero(out[live_tokens:]) == 0


# Corners of 9..16 requests x widths 2..8, plus one middle point.
_WIDE_REPLAY_CASES = [(9, 2), (9, 8), (16, 2), (16, 8), (12, 4)]


@pytest.mark.parametrize(
    "requests,width,value_heads",
    [(*case, hv) for hv in (8, 12) for case in _WIDE_REPLAY_CASES] + [(16, 8, 16)],
)
def test_sync_replay_wide_matches_triton(requests, width, value_heads):
    _check_sync_replay_sequence([requests], width, value_heads)


def test_sync_replay_request_count_changes():
    _check_sync_replay_sequence([8, 9, 8], 4)


def _check_sync_replay_sequence(counts, width, value_heads=HV):
    torch.manual_seed(818)
    device = "cuda"
    h = 8 if value_heads == 16 else H
    state = torch.randn(17, value_heads, K, K, device=device) * 0.1
    ref_state = state.clone()
    A_log = torch.randn(value_heads, device=device) * 0.5
    dt_bias = torch.randn(value_heads, device=device) * 0.5
    for requests in counts:
        tokens = requests * width
        qkv = torch.randn(tokens, (2 * h + value_heads) * K, device=device).half() * 0.1
        a = torch.randn(tokens, value_heads, device=device).half()
        b = torch.randn_like(a)
        cu = torch.arange(0, tokens + 1, width, device=device, dtype=torch.int32)
        table = torch.full((requests, 9), PAD_SLOT_ID, device=device, dtype=torch.int32)
        table[:, -1] = torch.arange(requests, device=device, dtype=torch.int32)
        selectors = torch.full((requests,), 9, device=device, dtype=torch.int32)
        out = torch.zeros(tokens, value_heads, K, device=device, dtype=torch.float16)
        ref, _ = fused_sigmoid_gating_delta_rule_update_mixed_qkv(
            A_log=A_log,
            a=a,
            b=b,
            dt_bias=dt_bias,
            mixed_qkv=qkv,
            num_q_heads=h,
            num_v_heads=value_heads,
            head_k_dim=K,
            head_v_dim=K,
            initial_state=ref_state,
            inplace_final_state=True,
            cu_seqlens=cu,
            ssm_state_indices=table,
            num_accepted_tokens=selectors,
            use_qk_l2norm_in_kernel=True,
        )
        torch.ops._C.sm70_gdn_verify_out(
            qkv,
            a,
            b,
            A_log,
            dt_bias,
            state,
            out,
            cu,
            table,
            selectors,
            h,
            value_heads,
            K**-0.5,
            1,
            None,
            None,
            None,
            8,
        )
        torch.testing.assert_close(
            out.float(), ref.reshape_as(out).float(), atol=2e-3, rtol=2e-3
        )
        accepted = torch.arange(requests, device=device, dtype=torch.int32) % width + 1
        split_table = torch.full(
            (2 * requests, 9), PAD_SLOT_ID, device=device, dtype=torch.int32
        )
        split_table[::2, -1] = table[:, -1]
        rows = torch.arange(requests, device=device)
        split_table[2 * rows, accepted.long() - 1] = table[:, -1]
        split_cu = torch.empty(2 * requests + 1, device=device, dtype=torch.int32)
        split_cu[::2] = cu
        split_cu[1::2] = cu[:-1] + accepted
        split_selectors = torch.full(
            (2 * requests,), 9, device=device, dtype=torch.int32
        )
        fused_sigmoid_gating_delta_rule_update_mixed_qkv(
            A_log=A_log,
            a=a,
            b=b,
            dt_bias=dt_bias,
            mixed_qkv=qkv,
            num_q_heads=h,
            num_v_heads=value_heads,
            head_k_dim=K,
            head_v_dim=K,
            initial_state=ref_state,
            inplace_final_state=True,
            cu_seqlens=split_cu,
            ssm_state_indices=split_table,
            num_accepted_tokens=split_selectors,
            use_qk_l2norm_in_kernel=True,
        )
        torch.ops._C.sm70_gdn_verify_out(
            qkv,
            a,
            b,
            A_log,
            dt_bias,
            state,
            out,
            split_cu,
            split_table,
            split_selectors,
            h,
            value_heads,
            K**-0.5,
            1,
            None,
            None,
            None,
            8,
        )
        torch.testing.assert_close(state, ref_state, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize(
    "capacity,live_counts", [(12, (9, 11, 12)), (16, (13, 15, 16))]
)
def test_sync_replay_graph_padding(capacity, live_counts):
    from vllm.v1.worker.gpu.gdn_spec_replay import build_replay_prefix_launch

    torch.manual_seed(822)
    device, width = "cuda", 4
    tokens = capacity * width
    qkv = (torch.randn(tokens, (2 * H + HV) * K, device=device) * 0.1).half()
    a = torch.randn(tokens, HV, device=device).half()
    b = torch.randn_like(a)
    A_log = torch.randn(HV, device=device) * 0.5
    dt_bias = torch.randn(HV, device=device) * 0.5
    state = torch.randn(capacity + 1, HV, K, K, device=device) * 0.1
    initial_state = state.clone()
    base = torch.full((capacity,), PAD_SLOT_ID, device=device, dtype=torch.int32)
    cu = torch.zeros(capacity + 1, device=device, dtype=torch.int32)
    rows = torch.full((capacity,), -1, device=device, dtype=torch.int64)
    idx = torch.arange(capacity, device=device, dtype=torch.int32)
    accepted = torch.arange(capacity, device=device, dtype=torch.int32) % width + 1
    computed = torch.full((capacity,), 10, device=device, dtype=torch.int32)
    blocks = torch.zeros(capacity, 2, device=device, dtype=torch.int32)
    out = torch.zeros(tokens, HV, K, device=device, dtype=torch.float16)
    selectors = torch.full((2 * capacity,), 9, device=device, dtype=torch.int32)

    def launch():
        table, split_cu = build_replay_prefix_launch(
            base_state_ids=base,
            cu_seqlens=cu,
            num_reqs=capacity,
            num_columns=9,
            spec_rows=rows,
            idx_mapping=idx,
            num_sampled=accepted,
            num_computed_tokens=computed,
            block_table=blocks,
            block_size=1024,
        )
        torch.ops._C.sm70_gdn_verify_out(
            qkv,
            a,
            b,
            A_log,
            dt_bias,
            state,
            out,
            split_cu,
            table,
            selectors,
            H,
            HV,
            K**-0.5,
            1,
            None,
            None,
            None,
            8,
        )
        return table, split_cu

    launch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        table, split_cu = launch()
    for live in live_counts:
        base.fill_(PAD_SLOT_ID)
        base[:live] = idx[:live]
        rows.fill_(-1)
        rows[:live] = idx[:live]
        cu[: live + 1] = (
            torch.arange(live + 1, device=device, dtype=torch.int32) * width
        )
        cu[live + 1 :] = live * width
        state.copy_(initial_state)
        ref_state = initial_state.clone()
        graph.replay()
        assert torch.all(table[2 * live :] == PAD_SLOT_ID)
        fused_sigmoid_gating_delta_rule_update_mixed_qkv(
            A_log=A_log,
            a=a,
            b=b,
            dt_bias=dt_bias,
            mixed_qkv=qkv,
            num_q_heads=H,
            num_v_heads=HV,
            head_k_dim=K,
            head_v_dim=K,
            initial_state=ref_state,
            inplace_final_state=True,
            cu_seqlens=split_cu,
            ssm_state_indices=table,
            num_accepted_tokens=selectors,
            use_qk_l2norm_in_kernel=True,
        )
        torch.testing.assert_close(state, ref_state, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize(
    "requests,width,tp",
    [(*case, 4) for case in [*_WIDE_REPLAY_CASES, (12, 3)]] + [(9, 8, 2)],
)
def test_sync_replay_fused_conv_zero(requests, width, tp):
    from tests.v1.worker.test_gdn_verify_preprocess import QWEN4_HEADS, check_verify

    check_verify(
        requests,
        width,
        3072 * (4 // tp),
        10,
        torch.device("cuda"),
        graph=requests in (12, 16),
        heads=QWEN4_HEADS,
        tp=tp,
    )
