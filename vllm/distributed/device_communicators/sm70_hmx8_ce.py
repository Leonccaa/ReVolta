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


class Hmx8AsyncHandle:
    """Async completion handle for overlapped H-MX8-CE on high-priority stream."""

    __slots__ = ("out", "_done_event", "_device", "_inp_ref")

    def __init__(
        self,
        out: torch.Tensor,
        done_event: torch.cuda.Event,
        device: torch.device,
        inp_ref: torch.Tensor,
    ) -> None:
        self.out = out
        self._done_event = done_event
        self._device = device
        self._inp_ref = inp_ref

    def wait(self) -> torch.Tensor:
        torch.cuda.current_stream(self._device).wait_event(self._done_event)
        self._inp_ref = None  # type: ignore[assignment]
        return self.out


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
        self._comm_stream: torch.cuda.Stream | None = None
        # Sequence-parallel prefill reduces with reduce-scatter and all-gather
        # instead of all-reduce; an older extension has no kernels for them.
        self.scatter_enabled = (
            envs.VLLM_SM70_HMX8_CE_SCATTER and ops.supports_sm70_hmx8_ce_scatter()
        )

        buf_size = ops.sm70_hmx8_ce_buffer_size()
        with torch.accelerator.device_index(device.index):
            self.ipc_ptrs = CustomAllreduce.create_shared_buffer(buf_size, group=group)
            self._handle = ops.init_sm70_hmx8_ce(self.ipc_ptrs, rank, pix_order)
            torch.accelerator.synchronize(device)
        dist.barrier(group=group)
        self.disabled = False
        logger.info(
            "SM70 H-MX8-CE Copy-Engine all-reduce enabled "
            "(%d bits, TP%d, pix_order=%s, pcie=x%d, min_bytes=%d, "
            "reduce_scatter/all_gather=%s, workspace=%.2f MiB/GPU).",
            envs.VLLM_SM70_HMX8_CE_BITS,
            world_size,
            pix_order,
            link_width,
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

    def _should_use_parts(self, part_numel: int, inp: torch.Tensor, dim: int) -> bool:
        """Common gate of reduce-scatter and all-gather along ``dim``: eager
        float16 hidden states, one 64-aligned part per rank along dim 0."""
        if self.disabled or self._handle == 0 or not self.scatter_enabled:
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

    def reduce_scatter(self, inp: torch.Tensor) -> torch.Tensor:
        """Rows ``[r * n, (r + 1) * n)`` of ``inp`` are meant for rank ``r``;
        returns the sum over ranks of this rank's rows."""
        if not inp.is_contiguous() or (inp.data_ptr() % 4) != 0:
            inp = inp.contiguous()
        out = inp.new_empty((inp.shape[0] // self.world_size, inp.shape[1]))
        ops.sm70_hmx8_ce_reduce_scatter(self._handle, inp, out)
        return out

    def all_gather(self, inp: torch.Tensor) -> torch.Tensor:
        """The ranks' inputs one after another along dim 0, bitwise the same
        on every rank (this rank's own rows are the decoded packet too)."""
        if not inp.is_contiguous() or (inp.data_ptr() % 4) != 0:
            inp = inp.contiguous()
        out = inp.new_empty((inp.shape[0] * self.world_size, inp.shape[1]))
        ops.sm70_hmx8_ce_all_gather(self._handle, inp, out)
        return out

    def get_comm_stream(self) -> torch.cuda.Stream:
        if self._comm_stream is None:
            with torch.accelerator.device_index(self.device.index):
                _, high_prio = torch.cuda.Stream.priority_range()
                self._comm_stream = torch.cuda.Stream(
                    device=self.device, priority=high_prio
                )
        return self._comm_stream

    def all_reduce_async(
        self, inp: torch.Tensor, out: torch.Tensor | None = None
    ) -> Hmx8AsyncHandle:
        if not inp.is_contiguous() or (inp.data_ptr() % 4) != 0:
            inp = inp.contiguous()
        caller_stream = torch.cuda.current_stream(self.device)
        comm_stream = self.get_comm_stream()
        ready_ev = torch.cuda.Event()
        ready_ev.record(caller_stream)
        comm_stream.wait_event(ready_ev)
        with torch.cuda.stream(comm_stream):
            if out is None:
                out = torch.empty_like(inp)
            ops.sm70_hmx8_ce_all_reduce(self._handle, inp, out)
            inp.record_stream(comm_stream)
            out.record_stream(caller_stream)
            done_ev = torch.cuda.Event()
            done_ev.record(comm_stream)
        return Hmx8AsyncHandle(out, done_ev, self.device, inp)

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
