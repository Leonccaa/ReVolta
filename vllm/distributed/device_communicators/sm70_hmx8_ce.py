# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.distributed.device_communicators.custom_all_reduce import (
    CustomAllreduce,
    CustomAllreducePeerBanks,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)


def _pair_same_switch(physical_device_ids: list[int]) -> list[int]:
    """Order four ranks so that ranks 2k and 2k+1 share a PCIe switch (PIX).

    Uses the pair levels the platform recorded while it selected the
    interconnect. Without one unambiguous partner per rank the ranks keep
    their order.
    """
    from vllm.platforms.cuda import _usage_topology_cache, pynvml

    def level(a: int, b: int) -> int | bool | None:
        return _usage_topology_cache.get((min(a, b), max(a, b)), {}).get("level")

    ranks = range(len(physical_device_ids))
    pairs = [(i, j) for i in ranks for j in ranks if i < j]
    ids = physical_device_ids
    if any(level(ids[i], ids[j]) is None for i, j in pairs):
        # Records the level of every pair it visits.
        current_platform.is_pcie_switch_connected(ids)
    partners: dict[int, list[int]] = {i: [] for i in ranks}
    for i, j in pairs:
        if level(ids[i], ids[j]) == pynvml.NVML_TOPOLOGY_SINGLE:
            partners[i].append(j)
            partners[j].append(i)
    if any(len(found) != 1 for found in partners.values()):
        return list(ranks)
    order: list[int] = []
    for i in ranks:
        if i not in order:
            order += [i, partners[i][0]]
    return order


def _pix_order(
    group: ProcessGroup, rank: int, world_size: int, device: torch.device
) -> list[int]:
    """Rank order of the group, decided by its first rank and broadcast."""
    physical = [0] * world_size
    dist.all_gather_object(
        physical,
        current_platform.device_id_to_physical_device_id(device.index),
        group=group,
    )
    box = [list(range(world_size))]
    if rank == 0 and world_size == 4:
        box[0] = _pair_same_switch(physical)
    # The source is a rank of this group; `src` would name a global rank.
    dist.broadcast_object_list(box, group=group, group_src=0)
    return box[0]


class Sm70Hmx8CeCommunicator:
    """PCIe prefill collective: Block-64 Walsh-Hadamard MXINT8 over
    Copy-Engine P2P DMA with PIX-first 2x2 Hypercube scheduling (TP2 / TP4).
    """

    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device,
        rank: int,
        pix_order: list[int],
        min_bytes: int,
    ) -> None:
        self.device = device
        self.pix_order = pix_order
        self.min_bytes = min_bytes
        self.world_size = len(pix_order)
        self.bits = envs.VLLM_SM70_HMX8_CE_BITS
        self.disabled = True
        self._handle = 0
        # Sequence-parallel prefill reduces with reduce-scatter and all-gather
        # instead of all-reduce; an older extension has no kernels for them.
        self.scatter_enabled = (
            envs.VLLM_SM70_HMX8_CE_SCATTER and ops.supports_sm70_hmx8_ce_scatter()
        )

        buf_size = ops.sm70_hmx8_ce_buffer_size()
        with torch.accelerator.device_index(device.index):
            ipc_ptrs = CustomAllreduce.create_shared_buffer(buf_size, group=group)
            self._banks = CustomAllreducePeerBanks([ipc_ptrs], rank, device)
            self._handle = ops.init_sm70_hmx8_ce(ipc_ptrs, rank, pix_order, self.bits)
        self.disabled = False
        logger.info(
            "SM70 H-MX8-CE Copy-Engine all-reduce enabled "
            "(%d bits, TP%d, pix_order=%s, min_bytes=%d, "
            "reduce_scatter/all_gather=%s, workspace=%.2f MiB/GPU).",
            self.bits,
            self.world_size,
            pix_order,
            min_bytes,
            "on" if self.scatter_enabled else "off",
            buf_size / (1024 * 1024),
        )

    @classmethod
    def maybe_create(
        cls,
        group: ProcessGroup,
        device: torch.device,
        rank: int,
        world_size: int,
        ca_comm: CustomAllreduce | None,
    ) -> "Sm70Hmx8CeCommunicator | None":
        if not envs.VLLM_SM70_HMX8_CE_ALLREDUCE:
            return None
        if not current_platform.is_cuda():
            return None
        if world_size not in (2, 4):
            return None
        if not ops.supports_sm70_hmx8_ce():
            logger.warning_once(
                "VLLM_SM70_HMX8_CE_ALLREDUCE=1 requested, but _C_custom_ar "
                "was not built with sm70_hmx8_ce ops."
            )
            return None
        if ca_comm is None or ca_comm.disabled or not ca_comm.fully_connected:
            logger.warning_once(
                "VLLM_SM70_HMX8_CE_ALLREDUCE=1 skipped because full P2P "
                "custom all-reduce interconnect was not confirmed."
            )
            return None
        mode = ca_comm.interconnect_mode
        if mode not in ("pex_p2p", "tp2_pex_p2p"):
            logger.info_once("SM70 H-MX8-CE skipped for interconnect=%s.", mode)
            return None

        pix_order = _pix_order(group, rank, world_size, device)
        return cls(group, device, rank, pix_order, envs.VLLM_SM70_HMX8_CE_MIN_BYTES)

    def should_use(self, inp: torch.Tensor) -> bool:
        """Route one eager all-reduce payload.

        The decision is per payload, not per phase: any FP16 tensor of at
        least ``min_bytes`` qualifies, including decode payloads when the
        model runs eagerly. Payloads issued during CUDA graph capture keep
        the other backends.
        """
        if self.disabled or inp.dtype != torch.float16:
            return False
        numel = inp.numel()
        if numel * 2 < self.min_bytes or numel < 256 or numel % 64:
            return False
        if inp.data_ptr() % 4:
            return False
        return not torch.cuda.is_current_stream_capturing()

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        inp = inp.contiguous()
        out = torch.empty_like(inp)
        ops.sm70_hmx8_ce_all_reduce(self._handle, inp, out)
        return out

    def _should_use_parts(self, part_numel: int, inp: torch.Tensor, dim: int) -> bool:
        """Common gate of reduce-scatter and all-gather along ``dim``: eager
        float16 hidden states, one 64-aligned part per rank along dim 0."""
        if self.disabled or not self.scatter_enabled:
            return False
        if inp.dtype != torch.float16 or not inp.is_cuda or inp.dim() != 2:
            return False
        if dim not in (0, -2):
            return False
        if torch.cuda.is_current_stream_capturing():
            return False
        # The threshold applies to the full tensor, as for all-reduce.
        if part_numel * self.world_size * inp.element_size() < self.min_bytes:
            return False
        return part_numel > 0 and part_numel % 64 == 0

    def should_use_reduce_scatter(self, inp: torch.Tensor, dim: int) -> bool:
        if inp.dim() != 2 or inp.shape[0] % self.world_size != 0:
            return False
        return self._should_use_parts(inp.numel() // self.world_size, inp, dim)

    def should_use_all_gather(self, inp: torch.Tensor, dim: int) -> bool:
        return self._should_use_parts(inp.numel(), inp, dim)

    @staticmethod
    def _aligned(inp: torch.Tensor) -> torch.Tensor:
        """Contiguous and 4-byte aligned, as the kernels read FP16 pairs."""
        inp = inp.contiguous()
        return inp.clone() if inp.data_ptr() % 4 else inp

    def reduce_scatter(self, inp: torch.Tensor) -> torch.Tensor:
        """Rows ``[r * n, (r + 1) * n)`` of ``inp`` are meant for rank ``r``;
        returns the sum over ranks of this rank's rows."""
        inp = self._aligned(inp)
        out = inp.new_empty((inp.shape[0] // self.world_size, inp.shape[1]))
        ops.sm70_hmx8_ce_reduce_scatter(self._handle, inp, out)
        return out

    def all_gather(self, inp: torch.Tensor) -> torch.Tensor:
        """The ranks' inputs one after another along dim 0, bitwise the same
        on every rank (this rank's own rows are the decoded packet too)."""
        inp = self._aligned(inp)
        out = inp.new_empty((inp.shape[0] * self.world_size, inp.shape[1]))
        ops.sm70_hmx8_ce_all_gather(self._handle, inp, out)
        return out

    def unmap_peers(self) -> None:
        self.disabled = True
        with torch.accelerator.device_index(self.device.index):
            if self._handle:
                ops.dispose_sm70_hmx8_ce(self._handle)
                self._handle = 0
        self._banks.unmap_peers()

    def free_own(self) -> None:
        self._banks.free_own()
