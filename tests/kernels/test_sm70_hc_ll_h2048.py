# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-GPU loopback check of the Qwen4 H2048 TP4 HC LL projection.

One rank's real kernels run; the three peers' tagged LL words are written
into its mailboxes beforehand, so no peer GPU is needed. Peer pointers point
at local buffers, which also record what this rank pushes.
"""

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.models.qwen4_exp.nvidia.sm70_fp16_hc import _pack_qwen4_hc_ll_weight

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
    reason="SM70 CUDA only",
)

_H, _R, _LW, _ROWS = 2048, 256, 272, 64


def _reference(x, down, up):
    d = torch.mm(x.float(), down.float().T).half().float()
    xx = d[:, :_R] / 4
    lora = (xx * torch.sigmoid(xx)).half()
    gate = torch.mm(lora.float(), up.float().T).half().float()
    streams = x.float().view(-1, 4, _H)
    block = (torch.sigmoid(gate.view(-1, 4, _H)) * streams).sum(1) / 4
    return lora, d[:, _R : _R + 4].half(), block.half()


def _words(values, tag):
    bits = values.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    return (bits | (tag << 16)).to(torch.int32)


class _Loopback:
    def __init__(self, rank, down, up):
        dev = "cuda"
        self.rank = rank
        self.ref_weights = (down, up)
        self.down = [
            torch.zeros(2 * _ROWS * _LW, dtype=torch.int32, device=dev)
            for _ in range(4)
        ]
        self.up = [
            torch.zeros(2 * _ROWS * _H, dtype=torch.int32, device=dev) for _ in range(4)
        ]
        self.part = torch.empty(16 * _ROWS * 96, dtype=torch.float32, device=dev)
        self.down_cnt = torch.zeros(16, dtype=torch.int32, device=dev)
        self.down_cnt[4:6] = _ROWS
        self.up_cnt = torch.zeros(3, dtype=torch.int32, device=dev)
        self.up_cnt[1:3] = _ROWS
        self.down_seq = torch.zeros(1, dtype=torch.int32, device=dev)
        self.up_seq = torch.zeros(1, dtype=torch.int32, device=dev)
        self.wd = _pack_qwen4_hc_ll_weight(down, "down", rank)
        self.wu = _pack_qwen4_hc_ll_weight(up, "up", rank)
        # Index r holds the buffer of logical rank r; ours is the mailbox.
        order = [rank ^ i for i in range(4)]
        self.down_ptrs = [0] * 4
        self.up_ptrs = [0] * 4
        for i, r in enumerate(order):
            self.down_ptrs[r] = self.down[i].data_ptr()
            self.up_ptrs[r] = self.up[i].data_ptr()

    def seed(self, call, lora, injection, block):
        """Write the peers' words for the call-th launch (1-based)."""
        page, tag = call & 1, call % 65535 + 1
        rows = lora.shape[0]
        down = self.down[0].view(2, _ROWS, _LW)[page, :rows]
        up = self.up[0].view(2, _ROWS, _H)[page, :rows]
        for peer in range(4):
            if peer == self.rank:
                continue
            cols = slice(peer * 64, peer * 64 + 64)
            down[:, cols] = _words(lora[:, cols], tag)
            out = slice(peer * 512, peer * 512 + 512)
            up[:, out] = _words(block[:, out], tag)
        if self.rank != 3:
            down[:, _R : _R + 4] = _words(injection, tag)

    def run(self, x, out, lora_out, injection):
        ops.sm70_hc_ll_fused_down_up_out(
            x,
            self.wd,
            self.wu,
            self.part,
            self.down_cnt,
            self.up_cnt,
            self.down_ptrs,
            self.up_ptrs,
            self.down_seq,
            self.up_seq,
            self.rank,
            out,
            lora_out,
            injection,
        )


def _weights():
    torch.manual_seed(0)
    down = (torch.randn((272, 4 * _H), device="cuda") * 0.02).half()
    up = (torch.randn((4 * _H, _R), device="cuda") * 0.05).half()
    return down, up


def _check(loop, x, out, lora_out, injection, call):
    lora, ref_injection, block = _reference(x, *loop.ref_weights)
    own = slice(loop.rank * 512, loop.rank * 512 + 512)
    torch.testing.assert_close(out[:, own], block[:, own], rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(lora_out, lora, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(injection, ref_injection, rtol=2e-3, atol=2e-3)
    # What this rank pushed to its first peer: its lora slice and block shard.
    page, tag = call & 1, call % 65535 + 1
    rows = x.shape[0]
    pushed = loop.down[1].view(2, _ROWS, _LW)[page, :rows]
    cols = slice(loop.rank * 64, loop.rank * 64 + 64)
    assert torch.all((pushed[:, cols] >> 16) == tag)
    torch.testing.assert_close(
        (pushed[:, cols] & 0xFFFF).to(torch.int16).view(torch.float16),
        lora[:, cols],
        rtol=2e-3,
        atol=2e-3,
    )
    up = loop.up[1].view(2, _ROWS, _H)[page, :rows, own]
    assert torch.all((up >> 16) == tag)
    assert torch.equal((up & 0xFFFF).to(torch.int16).view(torch.float16), out[:, own])


@pytest.mark.parametrize("rank", [0, 3])
def test_h2048_ll_projection_matches_reference(rank):
    down, up = _weights()
    loop = _Loopback(rank, down, up)
    for call, rows in enumerate((1, 2, 8, 9, 16, 17, 32, 40, 41, 64, 8), start=1):
        x = torch.randn((rows, 4 * _H), device="cuda").half()
        loop.seed(call, *_reference(x, down, up))
        out = torch.empty((rows, _H), dtype=torch.float16, device="cuda")
        lora_out = torch.empty((rows, _R), dtype=torch.float16, device="cuda")
        injection = torch.empty((rows, 4), dtype=torch.float16, device="cuda")
        loop.run(x, out, lora_out, injection)
        torch.cuda.synchronize()
        _check(loop, x, out, lora_out, injection, call)


@pytest.mark.parametrize("rows", [8, 40])
def test_h2048_ll_projection_cuda_graph_replay(rows):
    down, up = _weights()
    loop = _Loopback(1, down, up)
    x = torch.randn((rows, 4 * _H), device="cuda").half()
    out = torch.empty((rows, _H), dtype=torch.float16, device="cuda")
    lora_out = torch.empty((rows, _R), dtype=torch.float16, device="cuda")
    injection = torch.empty((rows, 4), dtype=torch.float16, device="cuda")
    loop.seed(1, *_reference(x, down, up))
    loop.run(x, out, lora_out, injection)
    torch.cuda.synchronize()
    _check(loop, x, out, lora_out, injection, 1)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loop.run(x, out, lora_out, injection)
    for call in (2, 3):
        x.copy_(torch.randn_like(x))
        loop.seed(call, *_reference(x, down, up))
        torch.cuda.synchronize()
        graph.replay()
        torch.cuda.synchronize()
        _check(loop, x, out, lora_out, injection, call)
