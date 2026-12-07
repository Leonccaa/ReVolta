# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.distributed.device_communicators.custom_all_reduce import (
    CustomAllreduce,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int | None = None) -> int | None:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return int(raw.strip())


def _detect_topology(
    group: ProcessGroup,
    rank: int,
    world_size: int,
    device: torch.device,
) -> tuple[list[int], int]:
    """Detect (pix_order, min_pcie_link_width) via NVML on rank 0 and
    broadcast consensus to all ranks.
    """
    override = envs.VLLM_SM70_HMX8_CE_PIX_ORDER or ""
    override_order: list[int] | None = None
    if override:
        parsed = [int(x) for x in override.split(",")]
        if sorted(parsed) != list(range(world_size)):
            raise ValueError(
                f"Invalid VLLM_SM70_HMX8_CE_PIX_ORDER={override!r}; "
                f"expected permutation of 0..{world_size - 1}"
            )
        override_order = parsed

    cuda_visible = os.getenv("CUDA_VISIBLE_DEVICES", "").strip()
    if cuda_visible:
        visible_ids = [
            current_platform.device_id_to_physical_device_id(i)
            for i in range(len(cuda_visible.split(",")))
        ]
    else:
        visible_ids = list(range(current_platform.device_count()))

    phys_id = visible_ids[device.index]
    gathered: list[int] = [0] * world_size
    dist.all_gather_object(gathered, phys_id, group=group)

    order: list[int] = (
        override_order if override_order is not None else list(range(world_size))
    )
    link_width = 16

    if rank == 0:
        try:
            import pynvml

            pynvml.nvmlInit()
            try:
                handles = [pynvml.nvmlDeviceGetHandleByIndex(pid) for pid in gathered]
                widths = [
                    int(pynvml.nvmlDeviceGetCurrPcieLinkWidth(h)) for h in handles
                ]
                if widths:
                    link_width = min(widths)

                if override_order is None and world_size == 4:
                    pix_level = getattr(pynvml, "NVML_TOPOLOGY_SINGLE", 10)
                    pix_adj: dict[int, list[int]] = {i: [] for i in range(4)}
                    for i in range(4):
                        for j in range(i + 1, 4):
                            ancestor = pynvml.nvmlDeviceGetTopologyCommonAncestor(
                                handles[i], handles[j]
                            )
                            if ancestor == pix_level:
                                pix_adj[i].append(j)
                                pix_adj[j].append(i)
                    if all(len(n) == 1 for n in pix_adj.values()):
                        used: set[int] = set()
                        paired: list[int] = []
                        for i in range(4):
                            if i in used:
                                continue
                            partner = pix_adj[i][0]
                            paired.extend((i, partner))
                            used.add(i)
                            used.add(partner)
                        if len(paired) == 4:
                            order = paired
            finally:
                pynvml.nvmlShutdown()
        except Exception as exc:
            logger.debug(
                "SM70 H-MX8-CE NVML topology query skipped (%s); "
                "using order=%s link_width=x%d.",
                exc,
                order,
                link_width,
            )

    box = [(order, link_width)]
    dist.broadcast_object_list(box, src=0, group=group)
    return box[0]


def _detect_pix_order(
    group: ProcessGroup,
    rank: int,
    world_size: int,
    device: torch.device,
) -> list[int]:
    order, _ = _detect_topology(group, rank, world_size, device)
    return order


def _default_min_bytes(world_size: int, link_width: int) -> int:
    # Tuned from PCIe Gen3 x8 measurements and projected x16 crossover.
    if link_width <= 8:
        return 256 * 1024 if world_size == 2 else 512 * 1024
    return 512 * 1024 if world_size == 2 else 1024 * 1024


class Sm70Hmx8CeCommunicator:
    """PCIe prefill collective: Block-64 Walsh-Hadamard MXINT8 over
    Copy-Engine P2P DMA with PIX-first 2x2 Hypercube scheduling (TP2 / TP4).
    """

    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device,
        rank: int,
        world_size: int,
        pix_order: list[int],
        min_bytes: int,
        link_width: int = 16,
    ) -> None:
        self.group = group
        self.device = device
        self.rank = rank
        self.world_size = world_size
        self.pix_order = pix_order
        self.min_bytes = min_bytes
        self.link_width = link_width
        self.disabled = True
        self._handle = 0
        self.ipc_ptrs: list[int] | None = None

        buf_size = ops.sm70_hmx8_ce_buffer_size()
        with torch.accelerator.device_index(device.index):
            self.ipc_ptrs = CustomAllreduce.create_shared_buffer(buf_size, group=group)
            self._handle = ops.init_sm70_hmx8_ce(self.ipc_ptrs, rank, pix_order)
        self.disabled = False
        logger.info(
            "SM70 H-MX8-CE Copy-Engine all-reduce enabled "
            "(TP%d, pix_order=%s, pcie=x%d, min_bytes=%d, workspace=%.2f MiB/GPU).",
            world_size,
            pix_order,
            link_width,
            min_bytes,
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

        allow_nvlink = envs.VLLM_SM70_HMX8_CE_ALLOW_NVLINK
        mode = ca_comm.interconnect_mode
        if mode not in ("pex_p2p", "tp2_pex_p2p") and not (
            allow_nvlink and mode == "nvlink"
        ):
            logger.info_once(
                "SM70 H-MX8-CE skipped for interconnect=%s "
                "(set VLLM_SM70_HMX8_CE_ALLOW_NVLINK=1 to force on NVLink).",
                mode,
            )
            return None

        pix_order, link_width = _detect_topology(group, rank, world_size, device)
        env_min = envs.VLLM_SM70_HMX8_CE_MIN_BYTES
        min_bytes = (
            env_min
            if env_min is not None
            else _default_min_bytes(world_size, link_width)
        )

        sig = (min_bytes, tuple(pix_order), link_width)
        all_sigs = [None] * world_size
        dist.all_gather_object(all_sigs, sig, group=group)
        if len(set(all_sigs)) != 1:
            raise RuntimeError(
                f"SM70 H-MX8-CE config mismatch across ranks: {all_sigs}"
            )

        return cls(group, device, rank, world_size, pix_order, min_bytes, link_width)

    def should_use(self, inp: torch.Tensor) -> bool:
        if self.disabled or self._handle == 0:
            return False
        if inp.dtype != torch.float16 or not inp.is_cuda:
            return False
        if torch.cuda.is_current_stream_capturing():
            return False
        nbytes = inp.numel() * inp.element_size()
        if nbytes < self.min_bytes:
            return False
        return inp.numel() >= 256 and (inp.numel() % 64) == 0

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        if not inp.is_contiguous() or (inp.data_ptr() % 4) != 0:
            inp = inp.contiguous()
        out = torch.empty_like(inp)
        ops.sm70_hmx8_ce_all_reduce(self._handle, inp, out)
        return out

    def unmap_peers(self) -> None:
        self.disabled = True
        with torch.accelerator.device_index(self.device.index):
            if self._handle:
                ops.dispose_sm70_hmx8_ce(self._handle)
                self._handle = 0
            if self.ipc_ptrs is not None:
                for peer, ptr in enumerate(self.ipc_ptrs):
                    if peer != self.rank and ptr:
                        ops.close_mem_handle(ptr)

    def free_own(self) -> None:
        with torch.accelerator.device_index(self.device.index):
            if self.ipc_ptrs is not None:
                CustomAllreduce.free_shared_buffer(self.ipc_ptrs, rank=self.rank)
                self.ipc_ptrs = None
