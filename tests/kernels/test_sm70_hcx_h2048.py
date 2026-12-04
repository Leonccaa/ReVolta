# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-GPU loopback check of the Qwen4 H2048 TP4 HCX kernel.

One rank's real kernel runs; the three peers' tagged words (block partials,
low-rank columns and output slices) are written into its mailboxes
beforehand, so no peer GPU is needed. Peer pointers point at local buffers,
which also record what this rank pushes.
"""

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.models.qwen4_exp.nvidia.sm70_hcx import pack_down, pack_up

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
    reason="SM70 CUDA only",
)

_H, _R, _LW, _NC, _EPS = 2048, 256, 272, 64, 1e-6


def _reference(partials, res, inj, nw, down, up):
    """Per-rank partials [4, M, H] -> hidden, xn, lora (+injection), block."""
    p = partials.float()
    v = (p[0] + p[1]) + (p[2] + p[3])
    b = v.half().float()
    g = 2 * torch.sigmoid(inj.float() / 4)
    rows = res.shape[0]
    o = (res.float().view(rows, 4, _H) + b[:, None] * g[:, :, None]).half().float()
    w = nw.float().view(4, _H)
    rrms = torch.rsqrt((o * o).sum(-1) / _H + _EPS)
    y = o * rrms[:, :, None]
    xn = (y + y * w).half()
    xs = (o + o * w).half().float()
    d = (
        torch.einsum("mbk,nbk->mbn", xs, down.float().view(-1, 4, _H))
        * rrms[:, :, None]
    ).sum(1)
    hv = d.half().float()
    xx = hv[:, :_R] / 4
    lora = (xx * torch.sigmoid(xx)).half()
    gate = torch.mm(lora.float(), up.float().T).half().float()
    block = (torch.sigmoid(gate.view(rows, 4, _H)) * xn.float().view(rows, 4, _H)).sum(
        1
    ) / 4
    return o.half().view(rows, 4 * _H), lora, hv[:, _R : _R + 4].half(), block.half()


def _bits(values):
    return values.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF


class _Loopback:
    def __init__(self, rank, down, up):
        dev = "cuda"
        self.rank = rank
        self.ar = [
            torch.zeros((4, _NC, 256, 2), dtype=torch.int32, device=dev)
            for _ in range(4)
        ]
        self.lora = [
            torch.zeros((8, _LW, 2), dtype=torch.int32, device=dev) for _ in range(4)
        ]
        self.hb = [
            torch.zeros((8, _H // 2, 2), dtype=torch.int32, device=dev)
            for _ in range(4)
        ]
        self.xn = torch.empty((8, 4 * _H), dtype=torch.float16, device=dev)
        self.sq = torch.empty(_NC * 8 * 4, dtype=torch.float32, device=dev)
        self.dpart = torch.empty(_NC * 8 * 96 * 4, dtype=torch.float32, device=dev)
        self.bar = torch.zeros(4, dtype=torch.int32, device=dev)
        self.seq = torch.zeros(1, dtype=torch.int32, device=dev)
        self.wd = pack_down(down, rank)
        self.wu = pack_up(up, rank)
        # Index r holds the buffer of logical rank r; ours is the mailbox.
        order = [rank ^ i for i in range(4)]
        self.ptrs = {"ar": [0] * 4, "lora": [0] * 4, "hb": [0] * 4}
        for i, r in enumerate(order):
            for key in self.ptrs:
                self.ptrs[key][r] = getattr(self, key)[i].data_ptr()

    def seed(self, tag, partials, lora, injection, block):
        """Write the peers' words carrying the given epoch tag."""
        rows = lora.shape[0]
        for peer in range(4):
            if peer == self.rank:
                continue
            words = partials[peer].float().view(torch.int32).view(rows, _NC, 32)
            ar = self.ar[0][peer].view(_NC, 8, 32, 2)
            ar[:, :rows, :, 0] = words.permute(1, 0, 2)
            ar[:, :rows, :, 1] = tag
            cols = slice(peer * 64, peer * 64 + 64)
            self.lora[0][:rows, cols, 0] = _bits(lora[:, cols])
            self.lora[0][:rows, cols, 1] = tag
            out = slice(peer * 256, peer * 256 + 256)
            self.hb[0][:rows, out, 0] = block.contiguous().view(torch.int32)[:, out]
            self.hb[0][:rows, out, 1] = tag
        if self.rank != 3:
            self.lora[0][:rows, _R : _R + 4, 0] = _bits(injection)
            self.lora[0][:rows, _R : _R + 4, 1] = tag

    def run(self, partial, res, inj, nw, hidden, block, injection, local_schedule):
        ops.sm70_hcx_out(
            partial,
            None,
            res,
            inj,
            nw,
            _EPS,
            self.wd,
            self.wu,
            hidden,
            block,
            injection,
            self.xn,
            self.sq,
            self.dpart,
            self.bar,
            self.seq,
            self.ptrs["ar"],
            self.ptrs["lora"],
            self.ptrs["hb"],
            self.rank,
            None,
            1,
            local_schedule,
        )


def _weights():
    torch.manual_seed(0)
    down = (torch.randn((_LW, 4 * _H), device="cuda") * 0.02).half()
    down[_R + 4 :] = 0
    up = (torch.randn((4 * _H, _R), device="cuda") * 0.05).half()
    nw = (torch.randn(4 * _H, device="cuda") * 0.1).half()
    return down, up, nw


def _inputs(rows):
    partials = (torch.randn((4, rows, _H), device="cuda") * 0.1).half()
    res = (torch.randn((rows, 4 * _H), device="cuda") * 0.5).half()
    inj = torch.randn((rows, 4), device="cuda").half()
    return partials, res, inj


def _check(loop, ref, partials, hidden, block, injection, tag):
    ref_hidden, lora, ref_injection, ref_block = ref
    rows = hidden.shape[0]
    torch.testing.assert_close(hidden, ref_hidden, rtol=4e-3, atol=4e-3)
    torch.testing.assert_close(block, ref_block, rtol=4e-3, atol=4e-3)
    torch.testing.assert_close(injection, ref_injection, rtol=4e-3, atol=4e-3)
    # What this rank pushed to its first peer: its partial, lora slice and
    # block shard, all tagged with this launch's epoch.
    ar = loop.ar[1][loop.rank].view(_NC, 8, 32, 2)[:, :rows]
    assert torch.all(ar[..., 1] == tag)
    own = partials[loop.rank].float().view(torch.int32).view(rows, _NC, 32)
    assert torch.equal(ar[..., 0], own.permute(1, 0, 2))
    cols = slice(loop.rank * 64, loop.rank * 64 + 64)
    pushed = loop.lora[1][:rows, cols]
    assert torch.all(pushed[..., 1] == tag)
    torch.testing.assert_close(
        pushed[..., 0].to(torch.int16).view(torch.float16),
        lora[:, cols],
        rtol=4e-3,
        atol=4e-3,
    )
    out = slice(loop.rank * 256, loop.rank * 256 + 256)
    hb = loop.hb[1][:rows, out]
    assert torch.all(hb[..., 1] == tag)
    assert torch.equal(hb[..., 0], block.contiguous().view(torch.int32)[:, out])


@pytest.mark.parametrize("local_schedule", [True, False])
@pytest.mark.parametrize("rank", [0, 3])
def test_h2048_hcx_matches_reference(rank, local_schedule):
    down, up, nw = _weights()
    loop = _Loopback(rank, down, up)
    for tag, rows in enumerate((1, 2, 4, 8, 1), start=1):
        partials, res, inj = _inputs(rows)
        ref = _reference(partials, res, inj, nw, down, up)
        loop.seed(tag, partials, *ref[1:])
        hidden = torch.empty_like(res)
        block = torch.empty((rows, _H), dtype=torch.float16, device="cuda")
        injection = torch.empty_like(inj)
        loop.run(partials[rank], res, inj, nw, hidden, block, injection, local_schedule)
        torch.cuda.synchronize()
        _check(loop, ref, partials, hidden, block, injection, tag)


@pytest.mark.parametrize("rows", [1, 8])
def test_h2048_hcx_cuda_graph_replay(rows):
    down, up, nw = _weights()
    loop = _Loopback(1, down, up)
    partials, res, inj = _inputs(rows)
    hidden = torch.empty_like(res)
    block = torch.empty((rows, _H), dtype=torch.float16, device="cuda")
    injection = torch.empty_like(inj)
    p0 = partials[1].clone()
    ref = _reference(partials, res, inj, nw, down, up)
    loop.seed(1, partials, *ref[1:])
    loop.run(p0, res, inj, nw, hidden, block, injection, True)
    torch.cuda.synchronize()
    _check(loop, ref, partials, hidden, block, injection, 1)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loop.run(p0, res, inj, nw, hidden, block, injection, True)
    for tag in (2, 3):
        new_partials, new_res, new_inj = _inputs(rows)
        partials.copy_(new_partials)
        res.copy_(new_res)
        inj.copy_(new_inj)
        p0.copy_(partials[1])
        ref = _reference(partials, res, inj, nw, down, up)
        loop.seed(tag, partials, *ref[1:])
        torch.cuda.synchronize()
        graph.replay()
        torch.cuda.synchronize()
        _check(loop, ref, partials, hidden, block, injection, tag)
