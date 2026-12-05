# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Flash-Next QSA DCP2 peer exchange adapted from 1Cat #1570."""

from typing import TYPE_CHECKING, cast

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm import _custom_ops as ops
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
    from vllm.distributed.parallel_state import GroupCoordinator

logger = init_logger(__name__)
MAX_ROWS = 64
MAX_LOCAL_HEADS = 6
HEAD_DIM = 256

# Two epochs of 8-byte (payload, tag) entries. Q packs two FP16 values
# per entry. Combine sends one FP32 value per entry, plus one entry for LSE.
Q_BYTES_PER_HEAD = 2 * MAX_ROWS * (HEAD_DIM // 2) * 8
O_BYTES_PER_HEAD = 2 * MAX_ROWS * (HEAD_DIM + 1) * 8

# One destination's packed FP32 attention output and LSE, per row. Q is
# smaller and uses the same mailbox, with one tile per row.
PEX_SLOT_BYTES = 320 * 1024
PACKED_HEAD_BYTES = (HEAD_DIM + 1) * torch.float32.itemsize


class Sm70Dcp2Runtime:
    """One mailbox per DCP pair, shared by serial QSA calls and graph replay."""

    @classmethod
    def create(
        cls,
        tp: "GroupCoordinator",
        group: ProcessGroup,
        ranks: list[int],
        device: torch.device,
        rank: int,
    ) -> "Sm70Dcp2Runtime | None":
        # DCP pairs are TP subgroups; reuse the TP-wide physical mesh decision.
        if getattr(tp.device_communicator, "sm70_hc_ll", None) is None:
            return None
        from vllm.distributed.device_communicators.custom_all_reduce import (
            CustomAllreduce,
        )

        with torch.accelerator.device_index(device.index):
            pointers = CustomAllreduce.create_shared_buffer(
                MAX_LOCAL_HEADS * (Q_BYTES_PER_HEAD + O_BYTES_PER_HEAD), group=group
            )
            runtime = cls(device, rank, pointers)
            torch.accelerator.synchronize()
        dist.barrier(group=group)
        logger.info(
            "SM70 NVLink QSA DCP2 Q exchange and LSE combine enabled (pair=%s).",
            ranks,
        )
        return runtime

    def __init__(self, device: torch.device, rank: int, pointers: list[int]) -> None:
        self.rank = rank
        self.device = device
        self.pointers = pointers
        self.q_seq = torch.zeros(2, dtype=torch.int32, device=device)
        self.o_seq = torch.zeros_like(self.q_seq)
        # A flat buffer gives both head geometries contiguous capture-time views.
        self.gathered = torch.empty(
            MAX_ROWS * 2 * MAX_LOCAL_HEADS * HEAD_DIM,
            dtype=torch.float16,
            device=device,
        )
        # The imported Q kernel also remaps metadata for 1Cat Host KV.
        # ReVolta already localizes its selections. These operands are
        # independent of the query exchange and their outputs are unused.
        self.positions = torch.zeros(MAX_ROWS, dtype=torch.int64, device=device)
        self.lengths = torch.zeros(1, dtype=torch.int32, device=device)
        self.local_positions = torch.empty_like(self.positions)
        self.local_lengths = torch.empty_like(self.lengths)

    def gather_query(self, query: torch.Tensor) -> torch.Tensor:
        query = query.contiguous()
        if query.storage_offset() % 2:
            query = query.clone()  # The native kernel loads pairs of half values.
        rows, heads, dim = query.shape
        gathered = self.gathered[: 2 * query.numel()].view(rows, 2 * heads, dim)
        ops.sm70_qsa_device_dcp2_q_prep(
            query,
            gathered,
            self.positions,
            self.lengths,
            self.local_positions,
            self.local_lengths,
            self.pointers[self.rank],
            self.pointers[1 - self.rank],
            self.q_seq,
            self.rank,
            1,
        )
        return gathered

    def combine_gate(
        self,
        partial: torch.Tensor,
        lse: torch.Tensor,
        gate: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        q_bytes = gate.shape[1] * Q_BYTES_PER_HEAD
        ops.sm70_qsa_device_dcp2_combine_gate(
            partial,
            lse,
            gate,
            output,
            self.pointers[self.rank] + q_bytes,
            self.pointers[1 - self.rank] + q_bytes,
            self.o_seq,
            self.rank,
        )

    def unmap_peers(self) -> None:
        with torch.accelerator.device_index(self.device.index):
            ops.sm70_ring_close_mem_handle(self.pointers[1 - self.rank])

    def free_own(self) -> None:
        from vllm.distributed.device_communicators.custom_all_reduce import (
            CustomAllreduce,
        )

        with torch.accelerator.device_index(self.device.index):
            CustomAllreduce.free_shared_buffer(self.pointers, rank=self.rank)


class Sm70Dcp2Pex:
    """Use the TP push IPC buffers with one writer per DCP peer."""

    @classmethod
    def create(
        cls, tp: "GroupCoordinator", ranks: list[int], rank: int
    ) -> "Sm70Dcp2Pex | None":
        communicator = cast("CudaCommunicator", tp.device_communicator).ca_comm
        if communicator is None or not communicator.sm70_dcp2_pex_enabled:
            return None
        # DCP ranks index tensor slices, while the IPC pointers use TP ranks.
        peer = tp.ranks.index(ranks[1 - rank])
        return cls(communicator._ptr, peer, rank)

    def __init__(self, handle: int, peer: int, rank: int) -> None:
        self.handle = handle
        self.peer = peer
        self.rank = rank

    def gather_query(self, query: torch.Tensor) -> torch.Tensor:
        query = query.contiguous()
        rows, heads, dim = query.shape
        gathered = query.new_empty((rows, 2 * heads, dim))
        slices = gathered.view(rows, 2, heads, dim)
        ops.sm70_dcp2_p2p(
            self.handle,
            self.peer,
            query,
            query,
            slices[:, self.rank],
            slices[:, 1 - self.rank],
        )
        return gathered

    def exchange_packed(self, send: torch.Tensor, recv: torch.Tensor) -> None:
        rank, peer = self.rank, 1 - self.rank
        ops.sm70_dcp2_p2p(
            self.handle, self.peer, send[rank], send[peer], recv[rank], recv[peer]
        )

    def combine_gate(
        self,
        partial: torch.Tensor,
        lse: torch.Tensor,
        gate: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        from vllm.distributed import get_dcp_group
        from vllm.v1.attention.ops.dcp_alltoall import dcp_a2a_lse_reduce

        from .qsa import _qsa_output_gate

        merged = cast(
            torch.Tensor,
            dcp_a2a_lse_reduce(
                partial,
                lse,
                get_dcp_group(),
                is_lse_base_on_e=False,
                exchange=self.exchange_packed,
            ),
        )
        _qsa_output_gate(output, gate, merged=merged)


def get_sm70_dcp2_for_batch(
    group: "GroupCoordinator",
    query: torch.Tensor,
    partial: torch.Tensor,
    lse: torch.Tensor,
    gate: torch.Tensor,
    output: torch.Tensor,
) -> Sm70Dcp2Runtime | Sm70Dcp2Pex | None:
    runtime = cast(
        Sm70Dcp2Runtime | None, getattr(group.device_communicator, "sm70_dcp2", None)
    )
    pex = cast(
        Sm70Dcp2Pex | None, getattr(group.device_communicator, "sm70_dcp2_pex", None)
    )
    if (runtime is None and pex is None) or query.ndim != 3:
        return None
    rows, heads, _ = query.shape
    local_shape = (rows, heads, HEAD_DIM)
    if (
        rows > 0
        and heads in (4, 6)
        and query.shape == gate.shape == output.shape == local_shape
        and query.dtype == gate.dtype == output.dtype == torch.float16
        and gate.stride(-1) == output.stride(-1) == 1
        and partial.shape == (rows, 2 * heads, HEAD_DIM)
        and lse.shape == (rows, 2 * heads)
        and partial.dtype == lse.dtype == torch.float32
        and partial.is_contiguous()
        and lse.is_contiguous()
    ):
        if runtime is not None and rows <= MAX_ROWS:
            return runtime
        if pex is not None and rows * heads * PACKED_HEAD_BYTES <= PEX_SLOT_BYTES:
            # The MTP drafter can mark a PIECEWISE batch as uniform decode,
            # but its shared graph can also replay prefill.
            ctx = get_forward_context()
            if (
                ctx.is_uniform_decode
                and ctx.cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
            ):
                return pex
    return None
