# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-SM70 loopback of the TP4 prefill RS banks and peer epochs."""

import pytest
import torch

from vllm._sm70_flashnext_prefill_ops import (
    _hc_prefill_shared_expert,
    _linear_with_ag_overlap,
    has_sm70_hc_prefill_peer_ops,
)
from vllm.models.qwen4_exp.nvidia.sm70_hc_prefill_peer import (
    HcPrefillPeerRuntime,
    hc_prefill_peer_context,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
    reason="SM70 CUDA only",
)


def test_hc_prefill_peer_reduce_loopback():
    assert has_sm70_hc_prefill_peer_ops()
    native = torch.ops.vllm_sm70_fn_prefill
    torch.manual_seed(0)
    rank, local_rows, hidden_size = 3, 82, 2048
    padded_rows = 4 * local_rows
    rows = padded_rows - 1
    owned = slice(rank * local_rows, padded_rows)
    banks = [
        torch.empty((2, padded_rows, hidden_size), device="cuda", dtype=torch.float16)
        for _ in range(4)
    ]
    sync = [torch.zeros(64, device="cuda", dtype=torch.int32) for _ in range(4)]
    pointers = [buf.data_ptr() for buf in banks]
    sync_pointers = [buf.data_ptr() for buf in sync]
    epoch = torch.zeros(2, device="cuda", dtype=torch.int32)
    bank_bytes = padded_rows * hidden_size * 2
    residual = torch.randn((local_rows, 4, hidden_size), device="cuda") * 0.25
    residual = residual.half()
    injection = torch.randn((local_rows, 4), device="cuda").half()
    weight = (torch.randn((4, hidden_size), device="cuda") * 0.1).half()

    for seq, (prestaged, normalize) in enumerate(
        [(False, True), (True, True), (False, False)], start=1
    ):
        slot = (seq - 1) & 1
        partials = (torch.randn((4, rows, hidden_size), device="cuda") * 0.125).half()
        wire = partials if not prestaged else (partials.float() * 0.125).half()
        for p in range(4):
            if p != rank:
                banks[p][slot, :rows].copy_(wire[p])
                banks[p][slot, rows:].zero_()
                sync[rank][p] = seq
        if prestaged:
            view = native.wrap_ipc_half_2d(
                pointers[rank] + slot * bank_bytes,
                padded_rows,
                hidden_size,
                residual.device.index,
            )
            view[:rows].copy_(wire[rank])
            view[rows:].zero_()
            first = view[:rows]
        else:
            first = partials[rank]
        updated = torch.empty_like(residual)
        normalized = (
            torch.empty_like(residual) if normalize else residual.new_empty((0,))
        )
        native.hc_p2p_reduce_combine_norm(
            updated.view(local_rows, -1),
            normalized,
            residual.view(local_rows, -1),
            first,
            None,
            injection,
            weight,
            1e-6,
            normalize,
            *pointers,
            *sync_pointers,
            epoch,
            bank_bytes,
            rank,
            prestaged,
            prestaged,
            False,
        )

        block = torch.nn.functional.pad(
            wire.float().sum(0) * (8 if prestaged else 1), (0, 0, 0, 1)
        )[owned]
        factor = 2 * torch.sigmoid(injection.float() * 0.25)
        expected = (
            residual.float() + block.half().float()[:, None] * factor[:, :, None]
        ).half()
        torch.testing.assert_close(updated, expected, atol=1e-3, rtol=1e-3)
        if normalize:
            v = expected.float()
            ref = v * (v.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
            ref = (ref * (1 + weight.float())).half()
            torch.testing.assert_close(normalized, ref, atol=3e-3, rtol=2e-3)
        for p in range(4):
            assert sync[p][rank].item() == seq
        assert epoch[0].item() == seq
        assert torch.count_nonzero(banks[rank][slot, rows:]).item() == 0


def test_packed_hc_prefill_shared_expert_matches_separate_linears():
    assert has_sm70_hc_prefill_peer_ops()
    torch.manual_seed(0)
    x = (torch.randn((323, 2048), device="cuda") * 0.25).half()
    gate_up = (torch.randn((256, 2048), device="cuda") * 0.01).half()
    gate = (torch.randn((1, 2048), device="cuda") * 0.01).half()
    down = (torch.randn((2048, 128), device="cuda") * 0.05).half()
    packed = torch.nn.functional.pad(torch.cat((gate_up, gate)), (0, 0, 0, 7))
    actual = _hc_prefill_shared_expert(x, packed, down)
    a, b = torch.nn.functional.linear(x, gate_up).chunk(2, dim=-1)
    shared = torch.nn.functional.linear(torch.nn.functional.silu(a) * b, down)
    expected = shared * torch.nn.functional.linear(x, gate).sigmoid()
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=2e-3)


def test_hc_prefill_async_ag_loopback():
    assert has_sm70_hc_prefill_peer_ops()
    torch.manual_seed(0)
    rank, rows, width = 2, 512, 2048
    x = (torch.randn((rows, 4 * width), device="cuda") * 0.25).half()
    lora = (torch.randn((rows, 256), device="cuda") * 0.25).half()
    up = (torch.randn((4 * width, 256), device="cuda") * 0.02).half()
    banks = [x.new_empty((2, 4 * rows, width)) for _ in range(4)]
    sync = [torch.zeros(64, device="cuda", dtype=torch.int32) for _ in range(4)]
    owner = HcPrefillPeerRuntime.__new__(HcPrefillPeerRuntime)
    owner.device = x.device
    owner.rank = rank
    owner.padded_max_rows = 4 * rows
    owner.ag_bank_bytes = 4 * rows * width * 2
    owner.ag_ptrs = [buf.data_ptr() for buf in banks]
    owner.ag_sync = [buf.data_ptr() for buf in sync]
    owner.ag_ep = torch.zeros(2, device="cuda", dtype=torch.int32)
    owner._ag_ep_host = 0
    owner._ag_pending = None
    owner._ag_pull_stream = torch.cuda.Stream(device=x.device, priority=-1)
    owner._ag_mix_event = torch.cuda.Event()
    owner._ag_pull_done_event = torch.cuda.Event()

    for p in range(4):
        if p != rank:
            banks[p][0, p * rows : (p + 1) * rows].fill_(p + 1)
            sync[rank][p] = 1

    gathered = owner.up_gate_mix_h2048_allgather(x, lora, up)
    weight = (torch.randn((16, width), device="cuda") * 0.02).half()
    with hc_prefill_peer_context(owner):
        projected = _linear_with_ag_overlap(gathered, weight)
    gates = torch.nn.functional.linear(lora, up).float().sigmoid().view(rows, 4, width)
    expected = ((gates * x.float().view(rows, 4, width)).sum(1) * 0.25).half()
    for p, chunk in enumerate(gathered.split(rows)):
        reference = expected if p == rank else torch.full_like(chunk, p + 1)
        torch.testing.assert_close(chunk, reference, atol=1e-3, rtol=2e-3)
        assert sync[p][rank].item() == 1
    assert owner.ag_ep[0].item() == 1
    # The local and remote row blocks are separate GEMMs, which may pick other
    # tilings than one full-height GEMM; compare both with the FP32 product at
    # FP16 output resolution (values reach about 4, where one step is 2e-3).
    reference = torch.nn.functional.linear(gathered.float(), weight.float())
    torch.testing.assert_close(projected.float(), reference, atol=4e-3, rtol=2e-3)
