# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small-M, separate-projection HCX (1CatAI/1Cat-vLLM#1007).

The existing HC LL communicator has already admitted a direct TP4 NVLink
mesh. HCX uses its own mailboxes and epochs, not the HC LL or PEX buffers.
"""

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm import _custom_ops as ops

HD, KD, LORA, INJ = 2560, 10240, 320, 4
MAX_ROWS = 8
# Only group 0 is used by the native full-mesh local schedule for M <= 8.
# Sized for hidden 2560; the hidden-2048 (Qwen4-35B-A3B) kernel uses less.
_AR_BYTES = 4 * 80 * 256 * 8
_LORA_BYTES = 8 * 336 * 8
_HB_BYTES = 8 * HD * 4
TOP1_ROWS = 64
_TOP1_BYTES = 2 * 2 * TOP1_ROWS * 16
_LANE_R = [(L & 3) + (4 if L & 16 else 0) for L in range(32)]
_LANE_Q = [(L >> 2) & 3 for L in range(32)]


def pack_down(w: torch.Tensor, rank: int) -> torch.Tensor:
    """[336, 10240] or [272, 8192] FP16 -> [NC cta, 6 warp, 4 kstep, 2, 32 lane, 8]."""
    assert w.dtype == torch.float16 and w.shape in ((336, 10240), (272, 8192))
    lw, kd = w.shape
    hd = kd // 4
    nc = hd // 32
    lora = hd // 8
    local_lora = lora // 4
    dev = w.device
    lane_r = torch.tensor(_LANE_R, device=dev)
    lane_q = torch.tensor(_LANE_Q, device=dev)
    n = torch.arange(96, device=dev)
    g = torch.where(n < local_lora, rank * local_lora + n, lora + n - local_lora)
    ok = (n < local_lora) | ((rank == 3) & (n < local_lora + 4))
    cols = torch.where(
        ok[:, None], w[g.clamp(max=lw - 1)], torch.zeros((), dtype=w.dtype, device=dev)
    )
    i = torch.arange(nc, device=dev).view(nc, 1, 1, 1, 1, 1)
    wp = torch.arange(6, device=dev).view(1, 6, 1, 1, 1, 1)
    s = torch.arange(4, device=dev).view(1, 1, 4, 1, 1, 1)
    hl = torch.arange(2, device=dev).view(1, 1, 1, 2, 1, 1)
    lane = torch.arange(32, device=dev).view(1, 1, 1, 1, 32, 1)
    j = torch.arange(8, device=dev).view(1, 1, 1, 1, 1, 8)
    tile, kh = wp >> 1, wp & 1
    nn = tile * 32 + (lane_q[lane] * 8 + lane_r[lane])
    kl = (kh * 4 + s) * 16 + hl * 8 + j
    k = (kl // 32) * hd + 32 * i + kl % 32
    return cols[nn, k].contiguous()


def pack_up(w: torch.Tensor, rank: int) -> torch.Tensor:
    """Pack [10240, 320] or [8192, 256] FP16 into [NC, UP_WARPS, 4, 2, 32, 8]."""
    assert w.dtype == torch.float16 and w.shape in ((10240, 320), (8192, 256))
    kd, lora = w.shape
    hd = kd // 4
    nc = hd // 32
    up_warps = lora // 64
    slice_w = hd // 4
    dev = w.device
    lane_r = torch.tensor(_LANE_R, device=dev)
    lane_q = torch.tensor(_LANE_Q, device=dev)
    i = torch.arange(nc, device=dev).view(nc, 1, 1, 1, 1, 1)
    uw = torch.arange(up_warps, device=dev).view(1, up_warps, 1, 1, 1, 1)
    s = torch.arange(4, device=dev).view(1, 1, 4, 1, 1, 1)
    hl = torch.arange(2, device=dev).view(1, 1, 1, 2, 1, 1)
    lane = torch.arange(32, device=dev).view(1, 1, 1, 1, 32, 1)
    j = torch.arange(8, device=dev).view(1, 1, 1, 1, 1, 8)
    row = lane_q[lane] * hd + slice_w * rank + 8 * i + lane_r[lane]
    k = (uw * 4 + s) * 16 + hl * 8 + j
    return w[row, k].contiguous()


class Sm70HcxRuntime:
    """Graph-stable scratch for the admitted HC LL owner's single stream."""

    top1_enabled = False

    def __init__(self, group: ProcessGroup, device: torch.device, rank: int) -> None:
        from vllm.distributed.device_communicators.custom_all_reduce import (
            CustomAllreduce,
        )

        self.device, self.rank = device, rank
        with torch.accelerator.device_index(device.index):
            self.pointers = CustomAllreduce.create_shared_buffer(
                _AR_BYTES + _LORA_BYTES + _HB_BYTES + _TOP1_BYTES, group=group
            )
            self.ar = self.pointers
            self.lora = [p + _AR_BYTES for p in self.pointers]
            self.hb = [p + _AR_BYTES + _LORA_BYTES for p in self.pointers]
            self.top1_buffers = [
                p + _AR_BYTES + _LORA_BYTES + _HB_BYTES for p in self.pointers
            ]
            self.top1_seq = torch.zeros(1, dtype=torch.int32, device=device)
            self.xn = torch.empty((MAX_ROWS, KD), dtype=torch.float16, device=device)
            self.sq = torch.empty(80 * 8 * 4, dtype=torch.float32, device=device)
            self.dpart = torch.empty(
                80 * 8 * 96 * 4, dtype=torch.float32, device=device
            )
            self.bar = torch.zeros(4, dtype=torch.int32, device=device)
            self.seq = torch.zeros(1, dtype=torch.int32, device=device)
            torch.accelerator.synchronize()
        dist.barrier(group=group)

    def run(
        self,
        partial: torch.Tensor,
        residual: torch.Tensor,
        injection: torch.Tensor,
        norm: torch.Tensor,
        eps: float,
        down: torch.Tensor,
        up: torch.Tensor,
        secondary: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = partial.shape[0]
        assert 1 <= rows <= MAX_ROWS
        hidden = residual.new_empty((rows, residual.shape[1]))
        block = partial.new_empty((rows, partial.shape[1]))
        inject = injection.new_empty((rows, INJ))
        # Use ReVolta's shipped ABI: no deferred projection or gated GDN args.
        ops.sm70_hcx_out(
            partial.contiguous(),
            None if secondary is None else secondary.contiguous(),
            residual.contiguous(),
            injection.contiguous(),
            norm.contiguous(),
            eps,
            down,
            up,
            hidden,
            block,
            inject,
            self.xn,
            self.sq,
            self.dpart,
            self.bar,
            self.seq,
            self.ar,
            self.lora,
            self.hb,
            self.rank,
            None,
            1,
            True,
        )
        return hidden, block, inject

    def top1(self, pairs: torch.Tensor) -> torch.Tensor:
        """Global argmax ids from TP-local FP32 (value, id) pairs.

        HC LL admits only a full NVLink mesh, so the logical rank order is the
        TP rank order, as in 1CatAI v1.5.4.
        """
        out = torch.empty(pairs.shape[0], dtype=torch.int64, device=pairs.device)
        ops.sm70_top1x_out(
            out, pairs.contiguous(), self.top1_buffers, self.top1_seq, self.rank
        )
        return out

    def unmap_peers(self) -> None:
        with torch.accelerator.device_index(self.device.index):
            for rank, pointer in enumerate(self.pointers):
                if rank != self.rank:
                    ops.sm70_ring_close_mem_handle(pointer)

    def free_own(self) -> None:
        from vllm.distributed.device_communicators.custom_all_reduce import (
            CustomAllreduce,
        )

        with torch.accelerator.device_index(self.device.index):
            CustomAllreduce.free_shared_buffer(self.pointers, rank=self.rank)
