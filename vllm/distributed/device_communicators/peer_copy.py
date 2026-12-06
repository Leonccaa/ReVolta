# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Collectives in which no GPU kernel ever waits for a peer.

NCCL and the custom all-reduce kernels synchronise ranks on the GPU: a kernel
spins until its peers arrive. That is the fastest way to run one collective at
a time, but two independent sequences of collectives on the same devices (for
example a second runner on its own stream) can then block each other on every
device at once.

Here the ranks meet on the CPU instead. Every collective is built from one
primitive:

1. publish: copy the payload into this rank's staging buffer, which every
   peer has mapped;
2. confirm: once that copy has finished on this device, store the round
   number in a host shared-memory page and wait, on the CPU and without the
   GIL, until every rank has stored it;
3. pull: read the slices this rank needs straight out of the peers' buffers.

All GPU work is ordinary copies and element-wise kernels that depend on the
local stream only, so the collective cannot take part in a cross-device wait
cycle. Each staging buffer has two slots used by alternating rounds: a rank
confirms round ``k + 1`` only after its pulls of round ``k`` have finished, so
the slot of round ``k`` is free again by the time round ``k + 2`` writes it.

The CPU round trip makes this unsuitable for code that is captured into CUDA
graphs. One communicator must be driven by one thread at a time.
"""

import mmap
import os
import tempfile
import time
from collections.abc import Callable

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.logger import init_logger

from .base_device_communicator import DeviceCommunicatorBase

logger = init_logger(__name__)

_HEADER_BYTES = 4096
# Waits shorter than this many polls stay on the CPU core; longer ones sleep.
_SPIN_POLLS = 1000


class PeerCopyError(RuntimeError):
    """The group timed out or was aborted and cannot be used any more."""


class _CudaBytes:
    """Lets ``torch.as_tensor`` wrap raw CUDA memory without copying it."""

    def __init__(self, pointer: int, nbytes: int) -> None:
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (pointer, False),
            "version": 2,
        }


class PeerCopyCommunicator(DeviceCommunicatorBase):
    """All-reduce, all-gather and all-to-all through peer-visible buffers.

    ``transport="device"`` stages payloads in CUDA memory shared between the
    ranks over CUDA IPC, so peers read it directly across the interconnect.
    ``transport="host"`` stages them in host shared memory; it works for CPU
    tensors and on machines without peer-to-peer access.

    Collectives that are not listed above raise ``NotImplementedError``; the
    group has no other backend to fall back to.
    """

    def __init__(
        self,
        cpu_group: ProcessGroup,
        device: torch.device | None = None,
        device_group: ProcessGroup | None = None,
        unique_name: str = "",
        *,
        capacity_bytes: int,
        transport: str | None = None,
        timeout_s: float = 60.0,
        one_step_bytes: int = 64 << 10,
    ) -> None:
        super().__init__(cpu_group, device, device_group, unique_name)
        if self.world_size < 2:
            raise ValueError("peer-copy collectives need at least two ranks")
        if transport is None:
            transport = "device" if self.device.type == "cuda" else "host"
        if transport not in ("device", "host"):
            raise ValueError(f"unknown peer-copy transport {transport!r}")
        self.transport = transport
        # Slot offsets must stay aligned for every element size.
        self.capacity = -(-capacity_bytes // 64) * 64
        self.timeout_s = timeout_s
        self.one_step_bytes = one_step_bytes
        self._round = 0
        self._pending: list[torch.cuda.Event] = []
        self._device_pointers: list[int] = []

        host_bytes = _HEADER_BYTES
        if transport == "host":
            host_bytes += self.world_size * 2 * self.capacity
        self._shm = self._map_shared_file(host_bytes)
        # One round counter per rank, then the abort flag.
        self._seq = np.frombuffer(self._shm, dtype=np.int64, count=self.world_size + 1)

        if transport == "host":
            self._staging = [
                torch.frombuffer(
                    self._shm,
                    dtype=torch.uint8,
                    count=2 * self.capacity,
                    offset=_HEADER_BYTES + rank * 2 * self.capacity,
                )
                for rank in range(self.world_size)
            ]
        else:
            from .custom_all_reduce import CustomAllreduce

            with torch.accelerator.device_index(self.device.index):
                self._device_pointers = CustomAllreduce.create_shared_buffer(
                    2 * self.capacity, group=cpu_group
                )
                self._staging = [
                    torch.as_tensor(
                        _CudaBytes(pointer, 2 * self.capacity), device=self.device
                    )
                    for pointer in self._device_pointers
                ]
        logger.info(
            "Peer-copy collectives enabled for %s (%s transport, %d ranks, "
            "2 x %d MiB staging per rank).",
            unique_name or "group",
            transport,
            self.world_size,
            self.capacity >> 20,
        )

    def _map_shared_file(self, nbytes: int) -> mmap.mmap:
        """Map one zero-filled file in every rank, then drop its name."""
        path = [""]
        fd = -1
        if self.rank == 0:
            fd, path[0] = tempfile.mkstemp(prefix="vllm-peer-copy-", dir="/dev/shm")
            os.ftruncate(fd, nbytes)
        dist.broadcast_object_list(path, src=self.ranks[0], group=self.cpu_group)
        if self.rank != 0:
            fd = os.open(path[0], os.O_RDWR)
        try:
            shared = mmap.mmap(fd, nbytes)
        finally:
            os.close(fd)
        dist.barrier(group=self.cpu_group)
        if self.rank == 0:
            os.unlink(path[0])
        return shared

    # ------------------------------------------------------------------
    # The primitive.

    def abort(self) -> None:
        """Make every rank's current and future collectives raise.

        Safe to call from any thread, for example from a watchdog.
        """
        self._seq[self.world_size] = 1

    def _wait(self, done: Callable[[], bool], what: str) -> None:
        deadline = time.monotonic() + self.timeout_s
        polls = 0
        while not done():
            if self._seq[self.world_size]:
                raise PeerCopyError(f"peer-copy group {self.unique_name!r} was aborted")
            if time.monotonic() > deadline:
                self.abort()
                raise PeerCopyError(
                    f"peer-copy group {self.unique_name!r} timed out after "
                    f"{self.timeout_s:.0f}s waiting for {what} in round "
                    f"{self._round}"
                )
            polls += 1
            # Both forms release the GIL.
            time.sleep(0 if polls < _SPIN_POLLS else 1e-4)

    def _mark(self, tensor: torch.Tensor) -> None:
        """Remember that work touching the staging buffers was just queued."""
        if tensor.is_cuda:
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(tensor.device))
            self._pending.append(event)

    def _slot(
        self, rank: int, offset: int, numel: int, dtype: torch.dtype
    ) -> torch.Tensor:
        staging = self._staging[rank]
        return staging[offset : offset + numel * dtype.itemsize].view(dtype)

    def _exchange(self, payload: torch.Tensor) -> int:
        """Publish ``payload`` and return the slot offset of this round.

        On return every rank's payload of this round is readable in its
        staging buffer at that offset.
        """
        if self._seq[self.world_size]:
            raise PeerCopyError(f"peer-copy group {self.unique_name!r} was aborted")
        nbytes = payload.numel() * payload.element_size()
        if nbytes > self.capacity:
            raise ValueError(
                f"peer-copy payload of {nbytes} bytes exceeds the staging "
                f"capacity of {self.capacity} bytes for {self.unique_name!r}"
            )
        self._round += 1
        offset = (self._round % 2) * self.capacity
        self._slot(self.rank, offset, payload.numel(), payload.dtype).copy_(payload)
        self._mark(payload)
        # Covers this publish and the pulls of the previous round.
        pending, self._pending = self._pending, []
        self._wait(lambda: all(event.query() for event in pending), "local copies")
        self._seq[self.rank] = self._round
        self._wait(lambda: self._seq[: self.world_size].min() >= self._round, "peers")
        return offset

    def _peer(
        self, rank: int, offset: int, numel: int, like: torch.Tensor
    ) -> torch.Tensor:
        """Elements of ``rank``'s staging buffer, usable on ``like``'s device."""
        view = self._slot(rank, offset, numel, like.dtype)
        return view if view.device == like.device else view.to(like.device)

    # ------------------------------------------------------------------
    # Collectives.

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        flat = input_.reshape(-1)
        n = flat.numel()
        itemsize = flat.element_size()
        out = torch.empty_like(flat)

        def reduce_range(lo: int, hi: int, offset: int) -> None:
            # Rank order on every rank keeps the result bitwise identical.
            parts = [
                flat[lo:hi]
                if rank == self.rank
                else self._peer(rank, offset + lo * itemsize, hi - lo, flat)
                for rank in range(self.world_size)
            ]
            torch.add(parts[0], parts[1], out=out[lo:hi])
            for part in parts[2:]:
                out[lo:hi].add_(part)

        if n * itemsize <= self.one_step_bytes:
            reduce_range(0, n, self._exchange(flat))
        else:
            # Each rank reduces one share of the elements, then the shares
            # are gathered: the same traffic as a ring all-reduce.
            bounds = [
                n * rank // self.world_size for rank in range(self.world_size + 1)
            ]
            lo, hi = bounds[self.rank], bounds[self.rank + 1]
            reduce_range(lo, hi, self._exchange(flat))
            offset = self._exchange(out[lo:hi])
            for rank in range(self.world_size):
                if rank != self.rank:
                    share = slice(bounds[rank], bounds[rank + 1])
                    out[share].copy_(
                        self._slot(rank, offset, share.stop - share.start, out.dtype)
                    )
        self._mark(out)
        return out.view(input_.shape)

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        if dim < 0:
            dim += input_.dim()
        size = input_.size()
        flat = input_.reshape(-1)
        offset = self._exchange(flat)
        out = torch.empty(
            (self.world_size, flat.numel()), dtype=input_.dtype, device=input_.device
        )
        for rank in range(self.world_size):
            out[rank].copy_(
                flat
                if rank == self.rank
                else self._slot(rank, offset, flat.numel(), flat.dtype)
            )
        self._mark(out)
        out = out.reshape((self.world_size,) + size).movedim(0, dim)
        return out.reshape(
            size[:dim] + (self.world_size * size[dim],) + size[dim + 1 :]
        )

    def all_to_all(self, output: torch.Tensor, input_: torch.Tensor) -> None:
        """Equal-split all-to-all over contiguous tensors, taken flat.

        Rank ``r`` sends the ``p``-th of ``world_size`` equal parts of
        ``input_`` to rank ``p``, and receives into the ``p``-th part of
        ``output`` what rank ``p`` sent to it.
        """
        if output.dtype != input_.dtype:
            raise ValueError("all_to_all needs tensors of one dtype")
        output, input_ = output.view(-1), input_.view(-1)
        if input_.numel() % self.world_size or output.numel() != input_.numel():
            raise ValueError(
                "all_to_all needs equal splits: input and output must have the "
                f"same length, divisible by {self.world_size}"
            )
        part = input_.numel() // self.world_size
        mine = self.rank * part * input_.element_size()
        offset = self._exchange(input_)
        for rank in range(self.world_size):
            output[rank * part : (rank + 1) * part].copy_(
                input_[self.rank * part : (self.rank + 1) * part]
                if rank == self.rank
                else self._slot(rank, offset + mine, part, input_.dtype)
            )
        self._mark(output)

    def _unsupported(self, *args, **kwargs):
        raise NotImplementedError(
            f"peer-copy group {self.unique_name!r} only provides all_reduce, "
            "all_gather and all_to_all"
        )

    reduce_scatter = _unsupported  # type: ignore[assignment]
    gather = _unsupported  # type: ignore[assignment]
    send = _unsupported  # type: ignore[assignment]
    recv = _unsupported  # type: ignore[assignment]
    broadcast = _unsupported  # type: ignore[assignment]

    def destroy(self) -> None:
        """Release this rank's staging memory.

        Every rank must have stopped issuing collectives on the group.
        """
        if self._device_pointers:
            from vllm import _custom_ops as ops

            torch.accelerator.synchronize(self.device)
            self._staging = []
            for rank, pointer in enumerate(self._device_pointers):
                if rank == self.rank:
                    ops.free_shared_buffer(pointer)
                else:
                    ops.sm70_ring_close_mem_handle(pointer)
            self._device_pointers = []
