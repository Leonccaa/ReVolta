# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adapted from the 1Cat #904/#924 bitwise verifier preprocessing tests."""

import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm.forward_context import ForwardContext, override_forward_context
from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn
from vllm.model_executor.models import qwen3_5
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import PAD_SLOT_ID

pytestmark = [
    pytest.mark.cpu_test,
    pytest.mark.skip_global_cleanup,
    pytest.mark.skipif(os.getenv("TRITON_INTERPRET") != "1", reason="CPU interpreter"),
]

CASES = [
    (1, 8, 2560, 10),
    (2, 8, 4096, 10),
    (3, 8, 4096, 10),
    (4, 4, 4096, 10),
    (8, 5, 4096, 10),
    (1, 5, 2560, 7),
    (4, 5, 4096, 7),
]
FLASH_NEXT_HEADS = (16, 48)
# Qwen4-35B-A3B: TP4 shards hold 4 key and 8 value heads, a 2048-wide QKV row
# inside the 3072-wide QKVZ projection. MTP3 (q4), MTP4 (q5) and DFlash (q8).
QWEN4_HEADS = (16, 32)
QWEN4_CASES = [
    (9, 2, 3072, 10),
    (12, 3, 3072, 10),
    (1, 4, 3072, 6),
    (4, 4, 3072, 6),
    (8, 4, 2048, 6),
    (1, 5, 3072, 7),
    (2, 8, 3072, 10),
    (8, 8, 3072, 10),
]


@pytest.mark.parametrize("heads", [QWEN4_HEADS, FLASH_NEXT_HEADS])
@pytest.mark.parametrize("requests", [8, 9, 12, 16, 17])
@pytest.mark.parametrize("width", [2, 3, 4, 8])
def test_sync_replay_native_admission(requests, width, heads):
    layer = object.__new__(gdn.QwenGatedDeltaNetAttention)
    torch.nn.Module.__init__(layer)
    layer._native_gdn_verify = True
    layer._replay_slots = 8
    layer.tp_size = 4
    layer.num_k_heads, layer.num_v_heads = heads
    layer.kv_cache = (None, torch.empty(1, 1, 128, 128))
    metadata = GDNAttentionMetadata(
        0, 0, 0, 0, requests, requests * width, requests * width
    )
    assert layer.native_gdn_verify_width(metadata, requests, requests * width) == (
        8 if requests <= 16 else 0
    )
    if requests == 9 and width == 2 and heads == QWEN4_HEADS:
        ragged = GDNAttentionMetadata(0, 0, 0, 0, requests, 17, 17)
        assert layer.native_gdn_verify_width(ragged, requests, 17) == 0


def _make_layer(batch, tokens, slots, conv, ssm, weight, heads=FLASH_NEXT_HEADS, tp=4):
    layer = object.__new__(gdn.QwenGatedDeltaNetAttention)
    torch.nn.Module.__init__(layer)
    layer.prefix = "gdn"
    layer.tp_size = tp
    layer.num_k_heads, layer.num_v_heads = heads
    layer.head_k_dim = layer.head_v_dim = 128
    v_heads = heads[1] // tp
    qkv_width = (2 * heads[0] + heads[1]) // tp * 128
    layer.enable_packed_recurrent_decode = False
    layer.enable_sm70_dflash2_fused_gdn_verify = False
    layer.enable_sm70_fused_sigmoid_mixed_qkv = True
    layer.spec_state_replay = True
    layer._native_gdn_verify = False
    layer._native_spec_replay = None
    layer.activation = "silu"
    layer.conv1d = SimpleNamespace(weight=weight.unsqueeze(1), bias=None)
    layer.kv_cache = (conv, ssm)
    layer.A_log = torch.linspace(-1, 1, v_heads, device=conv.device)
    layer.dt_bias = torch.linspace(-0.5, 0.5, v_heads, device=conv.device)
    layer._replay_slots = slots
    layer._replay_qkv = conv.new_empty(tokens, qkv_width)
    layer._replay_a = conv.new_empty(tokens, v_heads)
    layer._replay_b = conv.new_empty(tokens, v_heads)
    layer._replay_out = conv.new_empty(1, tokens, v_heads, 128)
    layer._replay_table = torch.full(
        (batch, slots + 1), PAD_SLOT_ID, dtype=torch.int32, device=conv.device
    )
    layer._replay_selectors = layer._replay_table.new_full((2 * batch,), slots + 1)
    return layer


def check_verify(
    batch,
    q,
    row_stride,
    history,
    device,
    *,
    graph=False,
    fuse=True,
    heads=FLASH_NEXT_HEADS,
    tp=4,
):
    """Run the target's opaque recurrent op and accepted replay on one shard."""
    slots = history - 2
    tokens = batch * q
    v_heads = heads[1] // tp
    qkv_width = (2 * heads[0] + heads[1]) // tp * 128
    gen = torch.Generator().manual_seed(17)

    def rand(*shape, dtype=torch.float16):
        return (torch.randn(shape, generator=gen) * 0.1).to(device, dtype)

    def i32(values):
        return torch.tensor(values, dtype=torch.int32, device=device)

    raw = rand(tokens, row_stride)
    conv = rand(batch + 1, history, qkv_width)
    if gdn.is_conv_state_dim_first():
        conv = conv.transpose(1, 2).contiguous()
    ssm = rand(batch + 1, v_heads, 128, 128, dtype=torch.float32)
    weight = rand(qkv_width, 4)
    a, b = rand(tokens, v_heads), rand(tokens, v_heads)
    layers = [
        _make_layer(batch, tokens, slots, conv.clone(), ssm.clone(), weight, heads, tp)
        for _ in range(2)
    ]
    inputs = [raw.clone(), raw.clone()]
    outputs = [raw.new_empty(tokens + 1, v_heads, 128) for _ in layers]
    state_ids = i32([[PAD_SLOT_ID] * slots for _ in range(tokens)])
    selectors = i32([1] * tokens)
    cu = i32([0] * (tokens + 1))
    replay_ids = i32([[PAD_SLOT_ID] * (slots + 1) for _ in range(batch)])
    masks = torch.zeros(tokens, dtype=torch.bool, device=device)
    meta = GDNAttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=batch,
        num_spec_decode_tokens=tokens if fuse else tokens - 1,
        num_actual_tokens=tokens,
        spec_query_start_loc=cu,
        spec_state_indices_tensor=state_ids,
        spec_sequence_masks=masks,
        num_accepted_tokens=selectors,
        spec_state_slot_selectors=selectors,
    )
    meta.max_query_len = q
    update = gdn.causal_conv1d_update
    recurrent = gdn.fused_sigmoid_gating_delta_rule_update_mixed_qkv

    def run(index, *, all_live=False):
        layer = layers[index]

        def conv_update(*args, **kwargs):
            fused_out = kwargs.pop("zero_core_out", None)
            assert (fused_out is not None) == fuse
            if index == 0:
                outputs[index].zero_()
                # Original call uses the physical state table width. For PAD
                # replay the reference shares the existing explicit output
                # buffer, because the allocator-owned recurrent result has
                # undefined values in the skipped rows.
                kwargs["max_query_len"] = state_ids.size(1)
                return update(*args, **kwargs)
            if fused_out is not None:
                kwargs["zero_core_out"] = fused_out
            return update(*args, **kwargs)

        def recurrent_update(**kwargs):
            if index == 0 and all_live:
                kwargs["out"] = None
            return recurrent(**kwargs)

        context = ForwardContext({layer.prefix: layer}, {layer.prefix: meta}, {})
        with (
            override_forward_context(context),
            patch.object(gdn, "causal_conv1d_update", conv_update),
            patch.object(
                gdn,
                "fused_sigmoid_gating_delta_rule_update_mixed_qkv",
                recurrent_update,
            ),
        ):
            args = (
                inputs[index][:, :qkv_width],
                b,
                a,
                outputs[index],
                *layer.kv_cache,
            )
            gdn.qwen_gdn_attention_core_standard_spec(
                *args,
                cu[:0],
                selectors[:0],
                cu,
                state_ids,
                selectors[:0],
                selectors[:0],
                masks,
                selectors,
                selectors,
                layer.prefix,
            )
        layer.replay_spec_states(replay_ids, cu[: batch + 1], tokens)

    def set_metadata(lengths, rows, counts, prefix):
        cu[1 : batch + 1].copy_(i32(lengths).cumsum(0))
        cu[batch + 1 :].fill_(sum(lengths))
        state_ids[:batch, 0].copy_(i32(rows))
        selectors[:batch].copy_(i32(counts))
        masks[:batch].copy_(i32([int(length > 0) for length in lengths]).bool())
        replay_ids.fill_(PAD_SLOT_ID)
        for request, (length, slot) in enumerate(zip(lengths, rows)):
            if length and slot != PAD_SLOT_ID:
                replay_ids[request, -1] = slot
                replay_ids[request, min(length, prefix) - 1] = slot

    live_rows = list(range(batch))
    cases = (
        [
            ([q] * batch, live_rows, [1] * batch, 1),
            ([q - 1] + [q] * (batch - 1), live_rows[::-1], [slots] * batch, q - 1),
            ([q] * (batch - 1) + [0], live_rows, [2] * batch, 2),
            ([q] * batch, [PAD_SLOT_ID] + live_rows[1:], [1] * batch, 2),
        ]
        if fuse
        else [([q - 1] + [q] * (batch - 1), live_rows, [1] * batch, 1)]
    )
    graph_runs = []
    if graph:
        # Capture metadata has PAD states, as in MRv2. Replay updates the same
        # storage, including an initially inactive slot that becomes live.
        set_metadata([q] * batch, [PAD_SLOT_ID] * batch, [1] * batch, 1)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for index in range(2):
                run(index)
        torch.cuda.current_stream().wait_stream(stream)
        for index in range(2):
            captured = torch.cuda.CUDAGraph()
            with torch.cuda.graph(captured):
                run(index)
            graph_runs.append(captured)

    for lengths, rows, counts, prefix in cases:
        set_metadata(lengths, rows, counts, prefix)
        for index in range(2):
            inputs[index].copy_(raw)
            outputs[index].fill_(float("nan"))
            layers[index].kv_cache[0].copy_(conv)
            layers[index].kv_cache[1].copy_(ssm)
            if graph:
                graph_runs[index].replay()
            else:
                run(
                    index,
                    all_live=all(lengths)
                    and rows == live_rows
                    and sum(lengths) == tokens,
                )
        out_pair = outputs if fuse else [out[: sum(lengths)] for out in outputs]
        pairs = [
            inputs,
            out_pair,
            [layer.kv_cache[0] for layer in layers],
            [layer.kv_cache[1] for layer in layers],
            [layer._replay_qkv for layer in layers],
            [layer._replay_a for layer in layers],
            [layer._replay_b for layer in layers],
        ]
        for left, right in pairs:
            assert torch.equal(left.view(torch.int16), right.view(torch.int16))
        if fuse:
            start = 0
            for length, slot in zip(lengths, rows):
                if slot == PAD_SLOT_ID:
                    assert not outputs[1][start : start + length].count_nonzero()
                start += length
            assert not outputs[1][start:].count_nonzero()
        assert torch.equal(outputs[1][-1], torch.zeros_like(outputs[1][-1]))


@pytest.mark.parametrize("batch,q,row_stride,history", CASES)
def test_gdn_verify_preprocess(monkeypatch, batch, q, row_stride, history):
    monkeypatch.setattr(
        gdn.current_platform, "is_device_capability", lambda cap: cap == 70
    )
    check_verify(batch, q, row_stride, history, torch.device("cpu"))


@pytest.mark.parametrize(
    "batch,q,row_stride,history,tp",
    [(*case, 4) for case in QWEN4_CASES] + [(2, 5, 6144, 7, 2)],
)
def test_gdn_verify_preprocess_qwen4_geometry(
    monkeypatch, batch, q, row_stride, history, tp
):
    monkeypatch.setattr(
        gdn.current_platform, "is_device_capability", lambda cap: cap == 70
    )
    check_verify(
        batch, q, row_stride, history, torch.device("cpu"), heads=QWEN4_HEADS, tp=tp
    )


def test_ragged_verify_uses_original_conv(monkeypatch):
    monkeypatch.setattr(
        gdn.current_platform, "is_device_capability", lambda cap: cap == 70
    )
    check_verify(2, 8, 4096, 10, torch.device("cpu"), fuse=False)


@pytest.mark.parametrize(
    "tp,value_heads,head_dim,mtp,width",
    [
        (4, 48, 128, True, 4),
        (4, 32, 128, True, 4),
        (4, 36, 128, True, 0),
        (2, 32, 128, True, 4),
        (2, 32, 128, False, 4),
        (2, 32, 64, True, 0),
        (2, 48, 128, False, 0),
        (1, 32, 128, False, 0),
    ],
)
def test_native_gdn_verify_admits_local_head_groups(
    monkeypatch, tp, value_heads, head_dim, mtp, width
):
    layer = object.__new__(gdn.QwenGatedDeltaNetAttention)
    torch.nn.Module.__init__(layer)
    layer.tp_size = tp
    layer.num_k_heads, layer.num_v_heads = 16, value_heads
    layer.head_k_dim = layer.head_v_dim = head_dim
    layer.key_dim, layer.value_dim = 16 * head_dim, value_heads * head_dim
    h, hv = 16 // tp, value_heads // tp
    state = torch.zeros(2, hv, head_dim, head_dim)
    layer.kv_cache = (None, state)
    layer.A_log = torch.zeros(hv)
    layer.dt_bias = torch.zeros(hv, dtype=torch.float16)
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            num_speculative_state_tokens=lambda: 3,
            use_qwen4_exp_mtp=lambda: mtp,
            use_dflash=lambda: not mtp,
        ),
        model_config=SimpleNamespace(dtype=torch.float16),
        scheduler_config=SimpleNamespace(max_num_seqs=2),
    )
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(torch.ops._C, "sm70_gdn_verify_out", object(), raising=False)
    monkeypatch.setenv("VLLM_SM70_MTP_GDN_NATIVE_VERIFY", "1")
    layer._init_spec_state_replay(config)
    metadata = GDNAttentionMetadata(0, 0, 0, 0, 1, 4, 4)
    assert layer.native_gdn_verify_width(metadata, 1, 4) == width

    if width:
        assert layer._replay_qkv.shape == (8, (2 * h + hv) * 128)
        assert layer._replay_out.shape == (1, 8, hv, 128)
        calls = []
        monkeypatch.setattr(
            gdn.ops, "sm70_gdn_verify_out", lambda *args: calls.append(args[10:12])
        )
        cu = torch.tensor([0, 4], dtype=torch.int32)
        layer.replay_spec_states(layer._replay_table[:1], cu, 4, native_width=width)
        assert calls == [(h, hv)]


@pytest.mark.parametrize(
    "reqs,width,proj_width,qkv_width,heads",
    [
        (1, 4, 3072, 2048, 8),
        (4, 4, 3072, 2048, 8),
        (8, 2, 3072, 2048, 8),
        (2, 4, 4096, 2560, 12),
    ],
)
def test_replay_record_kernel_matches_copies(reqs, width, proj_width, qkv_width, heads):
    """The single record launch writes what the four copies wrote."""
    tokens = reqs * width
    slots = width
    gen = torch.Generator().manual_seed(tokens + heads)
    proj = torch.randn(tokens, proj_width, generator=gen).half()
    qkv = proj[:, :qkv_width]
    a = torch.randn(tokens, heads, generator=gen).half()
    b = torch.randn(tokens, heads, generator=gen).half()
    indices = torch.arange(reqs * (slots + 1), dtype=torch.int32).view(reqs, -1)
    replay_qkv = torch.zeros(tokens + 3, qkv_width, dtype=torch.float16)
    replay_a = torch.zeros(tokens + 3, heads, dtype=torch.float16)
    replay_b = torch.zeros_like(replay_a)
    table = torch.full((reqs + 1, slots + 1), PAD_SLOT_ID, dtype=torch.int32)
    start = indices[:, 0]
    gdn._gdn_spec_replay_record_kernel[(tokens,)](
        qkv,
        qkv.stride(0),
        a,
        a.stride(0),
        b,
        b.stride(0),
        start,
        start.stride(0),
        replay_qkv,
        replay_a,
        replay_b,
        table[:, slots],
        table.stride(0),
        reqs,
        QKV_WIDTH=qkv_width,
        HEADS=heads,
        BLOCK_QKV=gdn.triton.next_power_of_2(qkv_width),
        BLOCK_HEADS=gdn.triton.next_power_of_2(heads),
    )
    assert torch.equal(replay_qkv[:tokens], qkv)
    assert torch.equal(replay_a[:tokens], a) and torch.equal(replay_b[:tokens], b)
    assert (replay_qkv[tokens:] == 0).all()
    assert torch.equal(table[:reqs, slots], start)
    assert (table[:, :slots] == PAD_SLOT_ID).all() and table[reqs, slots] == PAD_SLOT_ID


@pytest.mark.parametrize(
    "tp,value_heads,activation",
    [(4, hv, act) for hv in (32, 48) for act in ("silu", "sigmoid")]
    + [(2, 32, "sigmoid")],
)
def test_native_verify_fuses_gated_norm(monkeypatch, tp, value_heads, activation):
    layer = object.__new__(gdn.QwenGatedDeltaNetAttention)
    torch.nn.Module.__init__(layer)
    layer.tp_size = tp
    layer.num_k_heads, layer.num_v_heads = 16, value_heads
    layer.head_k_dim = layer.head_v_dim = 128
    layer.key_dim, layer.value_dim = 16 * 128, value_heads * 128
    h, hv = 16 // tp, value_heads // tp
    layer.kv_cache = (None, torch.zeros(2, hv, 128, 128))
    layer.A_log = torch.zeros(hv)
    layer.dt_bias = torch.zeros(hv, dtype=torch.float16)
    layer.norm = SimpleNamespace(
        weight=torch.ones(128, dtype=torch.float16),
        group_size=None,
        norm_before_gate=True,
        activation=activation,
        eps=1e-6,
    )
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            num_speculative_state_tokens=lambda: 3,
            use_qwen4_exp_mtp=lambda: True,
        ),
        model_config=SimpleNamespace(dtype=torch.float16),
        scheduler_config=SimpleNamespace(max_num_seqs=2),
    )
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    for name in ("sm70_gdn_verify_out", "sm70_gdn_verify_gated_norm_out"):
        monkeypatch.setattr(torch.ops._C, name, object(), raising=False)
    monkeypatch.setenv("VLLM_SM70_MTP_GDN_NATIVE_VERIFY", "1")
    layer._init_spec_state_replay(config)
    assert layer._sm70_fused_verify_norm

    calls = []
    monkeypatch.setattr(
        gdn.ops, "sm70_gdn_verify_gated_norm_out", lambda *args: calls.append(args)
    )
    monkeypatch.setattr(
        gdn.ops, "sm70_gdn_verify_out", lambda *args: calls.append(("plain",))
    )
    out = torch.empty(8, hv, 128, dtype=torch.float16)
    z = torch.randn(10, hv, 128).half()
    cu = torch.tensor([0, 4, 8], dtype=torch.int32)
    table = layer._replay_table[:2]
    sel = layer._replay_selectors[:2]
    layer._launch_native_gdn_verify(out, layer.kv_cache[1], table, cu, sel, 4, z)
    (args,) = calls
    assert args[10:12] == (h, hv) and args[17] == 4
    assert torch.equal(args[21], z[:8]) and args[22] is layer.norm.weight
    assert args[23] == (-1e-6 if activation == "sigmoid" else 1e-6)
    calls.clear()
    layer._launch_native_gdn_verify(out, layer.kv_cache[1], table, cu, sel, 4)
    assert calls == [("plain",)]


@pytest.mark.parametrize(
    ("hidden_size", "heads", "tp", "async_scheduling", "is_mtp", "enabled"),
    [
        (2048, QWEN4_HEADS, 4, True, True, True),
        (2048, QWEN4_HEADS, 4, True, True, False),
        (2048, QWEN4_HEADS, 4, False, True, True),
        (2048, QWEN4_HEADS, 4, True, False, True),
        (2560, FLASH_NEXT_HEADS, 4, True, True, True),
        (2048, QWEN4_HEADS, 2, True, True, True),
        (2048, QWEN4_HEADS, 1, True, True, True),
    ],
)
def test_direct_native_verify_norm_policy(
    monkeypatch, hidden_size, heads, tp, async_scheduling, is_mtp, enabled
):
    layer = object.__new__(gdn.QwenGatedDeltaNetAttention)
    torch.nn.Module.__init__(layer)
    layer.hidden_size = hidden_size
    layer.num_k_heads, layer.num_v_heads = heads
    layer.tp_size = tp
    layer.head_k_dim = layer.head_v_dim = 128
    layer.norm = SimpleNamespace(
        weight=torch.ones(128, dtype=torch.float16),
        group_size=None,
        norm_before_gate=True,
        activation="sigmoid",
    )
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(use_qwen4_exp_mtp=lambda: is_mtp),
        model_config=SimpleNamespace(dtype=torch.float16),
        scheduler_config=SimpleNamespace(async_scheduling=async_scheduling),
        use_v2_model_runner=True,
    )
    monkeypatch.setattr(
        torch.ops._C, "sm70_gdn_verify_gated_norm_out", object(), raising=False
    )
    monkeypatch.setenv("VLLM_SM70_MTP_GDN_NATIVE_VERIFY", str(int(enabled)))
    layer._init_sm70_direct_verify_norm(config)
    expected = enabled and is_mtp and heads == QWEN4_HEADS and tp in (2, 4)
    assert layer._sm70_direct_verify_norm is expected
    assert layer._sm70_fused_verify_norm is expected


@pytest.mark.parametrize(
    ("requests", "query_len"),
    [(1, 4), (3, 4), (8, 2), (9, 2), (12, 2), (16, 2), (12, 4), (16, 4)],
)
def test_direct_native_verify_uses_per_position_slots(monkeypatch, requests, query_len):
    tokens = requests * query_len
    conv = torch.zeros(requests, 2048, 6, dtype=torch.float16)
    ssm = torch.zeros(requests * 4, 8, 128, 128)
    layer = _make_layer(
        requests, tokens, 4, conv, ssm, torch.zeros(2048, 4), heads=QWEN4_HEADS
    )
    layer.spec_state_replay = False
    layer._sm70_direct_verify_norm = True
    layer.norm = SimpleNamespace(
        weight=torch.ones(128, dtype=torch.float16), activation="sigmoid", eps=1e-6
    )
    table = torch.arange(requests * 4, dtype=torch.int32).view(requests, 4)
    cu = torch.arange(0, tokens + 1, query_len, dtype=torch.int32)
    # Align-mode metadata can set a different slot selector from the count.
    selectors = torch.full((requests,), 3, dtype=torch.int32)
    metadata = GDNAttentionMetadata(
        0,
        0,
        0,
        0,
        requests,
        tokens,
        tokens,
        spec_state_indices_tensor=table,
        spec_query_start_loc=cu,
        spec_state_slot_selectors=selectors,
        num_accepted_tokens=torch.ones_like(selectors),
    )
    qkv = torch.ones(tokens + 2, 3072, dtype=torch.float16)[:, :2048]
    out = torch.full((tokens + 2, 8, 128), float("nan"), dtype=torch.float16)
    z = torch.ones_like(out)
    a = torch.ones(tokens + 2, 8, dtype=torch.float16)
    b = -a
    calls = []

    def conv_update(qkv_in, state, weight, bias, activation, **kwargs):
        assert qkv_in.shape == (tokens, 2048) and qkv_in.stride(0) == 3072
        assert state is conv
        assert torch.equal(kwargs["conv_state_indices"], table[:, 0])
        assert torch.equal(kwargs["num_accepted_tokens"], selectors)
        assert torch.equal(kwargs["query_start_loc"], cu)
        assert kwargs["max_query_len"] == 4
        assert kwargs["zero_core_out"] is out
        out.zero_()
        return qkv_in

    monkeypatch.setattr(gdn, "is_conv_state_dim_first", lambda: True)
    monkeypatch.setattr(gdn, "causal_conv1d_update", conv_update)
    monkeypatch.setattr(
        gdn.ops, "sm70_gdn_verify_gated_norm_out", lambda *args: calls.append(args)
    )
    monkeypatch.setattr(
        gdn,
        "get_forward_context",
        lambda: SimpleNamespace(
            no_compile_layers={"gdn": layer}, attn_metadata={"gdn": metadata}
        ),
    )
    assert (
        gdn.qwen_gdn_attention_core_fused_norm(qkv, b, a, z, out, conv, ssm, "gdn")
        is out
    )
    (args,) = calls
    assert [arg.data_ptr() for arg in args[:3]] == [t.data_ptr() for t in (qkv, a, b)]
    assert args[5] is ssm and args[6].shape == (tokens, 8, 128)
    assert torch.equal(args[7], cu)
    assert torch.equal(args[8], table)
    assert torch.equal(args[9], selectors)
    assert args[10:12] == (4, 8) and args[14:21] == (
        None,
        None,
        None,
        4,
        None,
        None,
        None,
    )
    assert not layer._forward_sm70_direct_verify_norm(
        GDNAttentionMetadata(1, 1, 0, 0, requests, tokens, tokens + 1),
        qkv,
        a,
        b,
        z,
        out,
        (conv, ssm),
    )


@pytest.mark.parametrize("direct", [False, True])
def test_fused_norm_core_norms_other_batches(monkeypatch, direct):
    """Batches the native verifier does not take get the norm in the core op."""
    layer = SimpleNamespace(
        _sm70_fused_norm_z=None,
        _sm70_norm_fused_done=False,
        _sm70_direct_verify_norm=direct,
    )
    seen = []

    def core(self, **kwargs):
        seen.append(self._sm70_fused_norm_z)
        assert (kwargs["core_attn_out"] == 0).all()
        kwargs["core_attn_out"].fill_(2)

    def norm(rows, z, num_tokens, layer_name):
        assert rows.shape == z.shape == (6, 128) and num_tokens == 3
        return rows + z

    layer._gated_norm = norm
    monkeypatch.setattr(gdn, "_qwen_gdn_run_recurrent_core", core)
    monkeypatch.setattr(
        gdn,
        "get_forward_context",
        lambda: SimpleNamespace(no_compile_layers={"gdn": layer}, attn_metadata=None),
    )
    z = torch.ones(3, 2, 128)
    out = torch.full((3, 2, 128), float("nan") if direct else 0.0)
    empty = torch.empty(0)
    res = gdn.qwen_gdn_attention_core_fused_norm(
        empty, empty, empty, z, out, empty, empty, "gdn"
    )
    assert res is out and (out == 3).all() and seen[0] is z
    assert layer._sm70_fused_norm_z is None

    def fused_core(self, **kwargs):
        kwargs["core_attn_out"].fill_(5)
        self._sm70_norm_fused_done = True

    monkeypatch.setattr(gdn, "_qwen_gdn_run_recurrent_core", fused_core)
    gdn.qwen_gdn_attention_core_fused_norm(
        empty, empty, empty, z, out, empty, empty, "gdn"
    )
    assert (out == 5).all() and not layer._sm70_norm_fused_done


@pytest.mark.parametrize("fused", [False, True])
def test_qwen3_5_gdn_forward_norms_once(monkeypatch, fused):
    """Its own forward_cuda must agree with the shared output projection."""
    layer = object.__new__(qwen3_5.Qwen3_5GatedDeltaNet)
    torch.nn.Module.__init__(layer)
    layer.prefix = "gdn"
    layer.tp_size, layer.num_v_heads, layer.head_v_dim = 1, 2, 128
    layer.key_dim = layer.value_dim = 256
    layer.use_split_input_projections = False
    layer.enable_sm70_dflash2_fused_gdn_combined_split = False
    layer._sm70_fused_verify_norm = fused
    row = torch.cat([torch.zeros(768), torch.full((256,), 3.0), torch.zeros(4)])
    layer.in_proj_qkvz = lambda x: (row.expand(len(x), -1).clone(), None)
    layer.out_proj = lambda x: (x, None)
    layer._gated_norm = lambda rows, z, *_: rows + z

    def core(self, *, core_attn_out, **_):
        return core_attn_out.fill_(2)

    monkeypatch.setattr(gdn, "_qwen_gdn_run_recurrent_core", core)
    monkeypatch.setattr(
        qwen3_5, "_sm70_gdn_qpn8_ba_dispatch_eligible", lambda *_: False
    )
    monkeypatch.setattr(
        gdn,
        "get_forward_context",
        lambda: SimpleNamespace(no_compile_layers={"gdn": layer}, attn_metadata=None),
    )
    monkeypatch.setattr(
        torch.ops.vllm,
        "qwen_gdn_attention_core_fused_norm",
        gdn.qwen_gdn_attention_core_fused_norm,
    )
    assert (layer.forward_cuda(torch.zeros(3, 8), None) == 5).all()
