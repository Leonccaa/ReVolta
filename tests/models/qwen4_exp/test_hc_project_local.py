# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The HC projection's local op, shared by the all-gather op's generic path
and the prefill lane's projection (local op, then a plain all-gather)."""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.qwen4_exp.nvidia import hyperconnection as hc
from vllm.models.qwen4_exp.nvidia import sm70_hc_prefill_peer as peer

ROWS = 5
TP = 4
HIDDEN = 2048


def _split_silu(lora, injection, projected):
    lora.copy_(torch.nn.functional.silu(projected[:, :256]))
    injection.copy_(projected[:, 256 : 256 + TP])


def _up_gate_mix(block, x, lora, up):
    gate = torch.sigmoid(lora @ up.t()).view(-1, TP, HIDDEN)
    block.copy_((x.view(-1, TP, HIDDEN) * gate).sum(1))


def _gather(block):
    # Stands in for the TP all-gather: every rank's rows, rank order.
    return torch.cat([block + rank for rank in range(TP)])


@pytest.fixture
def inputs(monkeypatch):
    # CPU stand-ins for the CUDA kernels; the two paths must run the same ones.
    monkeypatch.setattr(
        torch.ops,
        "vllm_sm70_fn_prefill",
        SimpleNamespace(
            hc_split_silu_h256=_split_silu, hc_up_gate_mix_h2048=_up_gate_mix
        ),
    )
    monkeypatch.setattr(peer, "sp_all_gather", _gather)
    monkeypatch.setattr(hc, "sp_all_gather", _gather)
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(ROWS, TP * HIDDEN, generator=gen)
    down = torch.randn(272, TP * HIDDEN, generator=gen) / 64
    up = torch.randn(TP * HIDDEN, 256, generator=gen) / 16
    return x, down, up


def test_lane_projection_matches_the_allgather_op(monkeypatch, inputs):
    x, down, up = inputs
    module = SimpleNamespace(
        use_combine=True,
        _sm70_hc_prefill_gathers=True,
        input_mix_weight_down_block_inject=SimpleNamespace(weight=down),
        input_mix_weight_up=SimpleNamespace(weight=up),
    )
    # The op without an active peer: its generic path.
    gathered, injection = peer._project_allgather(x, down, up, False)
    # The lane's group with graphs emits out variants.
    monkeypatch.setattr(hc, "get_tp_group", lambda: SimpleNamespace(emit_out_ops=True))
    lane_gathered, lane_injection = hc.GatedResidual._project(module, x, hc_sp=True)
    assert lane_gathered.shape == (ROWS * TP, HIDDEN)
    assert torch.equal(lane_gathered, gathered)
    assert torch.equal(lane_injection, injection)

    # Every other group keeps the all-gather op.
    calls = []

    def allgather(*args):
        calls.append(args)
        return gathered, injection

    monkeypatch.setattr(hc, "get_tp_group", lambda: SimpleNamespace(emit_out_ops=False))
    monkeypatch.setattr(
        torch.ops.vllm, "qwen4exp_sm70_hc_prefill_project_allgather", allgather
    )
    assert hc.GatedResidual._project(module, x, hc_sp=True) == (gathered, injection)
    assert len(calls) == 1
