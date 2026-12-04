# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill IPC producer, shared gate ordering, and fused MoE ownership."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm import _sm70_flashnext_prefill_ops as prefill
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts import skinny_sm70_moe as skinny
from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4FusedMoE
from vllm.models.qwen4_exp.nvidia import sm70_hc_prefill_peer as peer


def test_attention_projection_writes_the_rs_slot():
    rows = 323
    x = torch.randn((rows, 8), dtype=torch.float16)
    weight = torch.randn((2048, 8), dtype=torch.float16)
    slot = torch.full((324, 2048), float("nan"), dtype=torch.float16)
    owner = SimpleNamespace(
        get_next_rs_view=Mock(return_value=slot), mark_rs_prestaged=Mock()
    )
    with peer.hc_prefill_peer_context(owner):
        output = prefill._hc_prefill_output_projection(x, weight)

    owner.get_next_rs_view.assert_called_once_with(324)
    assert output.data_ptr() == slot.data_ptr()
    torch.testing.assert_close(output, torch.nn.functional.linear(x, weight))
    assert torch.count_nonzero(slot[rows:]).item() == 0
    owner.mark_rs_prestaged.assert_called_once_with(
        output.data_ptr(), 0, False, slot.data_ptr()
    )


@pytest.mark.parametrize("rows", [65, 256, 323])
def test_gate_is_local_when_shared_expert_can_run_after_routed(monkeypatch, rows):
    x = torch.ones((rows, 2), dtype=torch.float16)
    packed = torch.ones((10, 2), dtype=torch.float16)
    down = torch.ones((2, 1), dtype=torch.float16)
    owner = peer.HcPrefillPeerRuntime.__new__(peer.HcPrefillPeerRuntime)
    owner._ag_pending = None
    monkeypatch.setattr(owner, "can_prestage_rows", lambda _: True)

    def split(act, logits, raw):
        act.copy_(torch.nn.functional.silu(raw[:, :1]) * raw[:, 1:2])
        logits.copy_(raw[:, 2:3])

    def apply_gate(out, logits):
        out.mul_(logits.sigmoid())

    native_gate = Mock(side_effect=apply_gate)
    monkeypatch.setattr(
        torch.ops,
        "vllm_sm70_fn_prefill",
        SimpleNamespace(
            silu_mul_split_gate_gen=split, shared_gate_mul_inplace=native_gate
        ),
        raising=False,
    )
    monkeypatch.setattr(prefill.envs, "VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD", 256)

    with peer.hc_prefill_peer_context(owner):
        shared = prefill._hc_prefill_shared_expert(x, packed, down)
    gate_logits = prefill.pop_pending_shared_gate_logits(down)
    reference = torch.full_like(shared, 2) * torch.nn.functional.silu(
        torch.full_like(shared, 2)
    )
    if rows <= 256:
        native_gate.assert_called_once()
        assert gate_logits is None
        reference *= torch.full_like(shared, 2).sigmoid()
    else:
        native_gate.assert_not_called()
        torch.testing.assert_close(gate_logits, torch.full_like(gate_logits, 2))
    torch.testing.assert_close(shared, reference)


def test_modelopt_prestages_fused_shared_and_hc_reads_it_once(monkeypatch):
    rows, width = 323, 2048
    x = torch.empty((rows, width), dtype=torch.float16)
    first_bank = x.new_empty((324, width))
    shared = torch.full_like(x, 3)
    gate = x.new_zeros((rows, 1))
    down_weight = x.new_empty((width, 128))
    hidden = x.new_zeros((81, 4 * width))
    injection, weight = x.new_zeros((81, 4)), x.new_zeros((4 * width,))
    owner = peer.HcPrefillPeerRuntime.__new__(peer.HcPrefillPeerRuntime)
    owner.device = x.device
    owner.rank = 0
    owner.padded_max_rows = 324
    owner.rs_bank_bytes = 324 * width * 2
    owner.rs_ptrs = [first_bank.data_ptr(), 2, 3, 4]
    owner.rs_sync = [5, 6, 7, 8]
    owner.rs_ep = torch.zeros(2, dtype=torch.int32)
    owner._rs_ep_host = 0
    owner._rs_prestaged = None
    native = Mock()
    monkeypatch.setattr(
        torch.ops,
        "vllm_sm70_fn_prefill",
        SimpleNamespace(
            wrap_ipc_half_2d=lambda *_: first_bank,
            hc_p2p_reduce_combine_norm=native,
        ),
        raising=False,
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(peer, "get_tp_hc_prefill_peer", lambda: owner)
    reduce_scatter = Mock()
    monkeypatch.setattr(peer, "sp_reduce_scatter", reduce_scatter)
    monkeypatch.setitem(
        prefill._PENDING_SHARED_GATE_LOGITS, (x.device, down_weight.data_ptr()), gate
    )
    experts = skinny.Nvfp4SkinnySm70Experts.__new__(skinny.Nvfp4SkinnySm70Experts)
    experts._sm70_skinny_pf_prefill = True
    monkeypatch.setattr(experts, "_use_qwen4_prefill", lambda *_: True)

    def epilogue(out, tokens, *_args, shared_out, shared_gate_logits, scale_0125):
        assert scale_0125
        staged = (4 + shared_out.float() * shared_gate_logits.float().sigmoid()) * 0.125
        out[: tokens.shape[0]].copy_(staged)
        out[tokens.shape[0] :].zero_()

    monkeypatch.setattr(experts, "_apply_prefill", epilogue)
    shared_experts = SimpleNamespace(
        _layer=SimpleNamespace(
            _sm70_hc_prefill_shared_weight=object(),
            down_proj=SimpleNamespace(weight=down_weight),
        ),
        _output=[shared],
        _output_idx=0,
    )
    layer = SimpleNamespace(
        w13_weight=x.new_empty((1, 256, 1)),
        w2_weight=x.new_empty((1, width, 1)),
        activation=MoEActivation.SILU,
        expert_map=None,
        apply_router_weight_on_input=False,
    )
    ordinary = Mock()
    method = SimpleNamespace(
        is_monolithic=False,
        moe_kernel=SimpleNamespace(fused_experts=experts, apply=ordinary),
    )
    with peer.hc_prefill_peer_context(owner):
        routed = ModelOptNvFp4FusedMoE.apply(
            method,
            layer,
            x,
            x.new_empty((rows, 8)),
            torch.empty((rows, 8), dtype=torch.int32),
            shared_experts,
            x,
        )
        peer._combine_norm(hidden, routed, shared, injection, weight, 1e-6, True)

    ordinary.assert_not_called()
    reduce_scatter.assert_not_called()
    native.assert_called_once()
    assert native.call_args.args[4] is None
    assert native.call_args.args[-3:] == (True, True, False)
    assert routed.data_ptr() == first_bank.data_ptr()
    torch.testing.assert_close(routed.float() * 8, torch.full((rows, width), 5.5))
    assert torch.count_nonzero(first_bank[rows:]).item() == 0
    assert prefill.pop_pending_shared_gate_logits(down_weight) is None
