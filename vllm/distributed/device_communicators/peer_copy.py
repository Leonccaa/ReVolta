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

1. publish: write the payload into this rank's staging buffer, which every
   peer has mapped;
2. confirm: once that write has finished on this device, store the round
   number in a host shared-memory page and sleep, on the CPU and without the
   GIL, until every rank has stored it;
3. pull: read the slices this rank needs straight out of the peers' buffers.

All GPU work is ordinary copies and element-wise kernels that depend on the
local stream only, so the collective cannot take part in a cross-device wait
cycle. Each staging buffer has two slots used by alternating rounds: a rank
confirms round ``k + 1`` only after its pulls of round ``k`` have finished, so
the slot of round ``k`` is free again by the time round ``k + 2`` writes it.

A payload larger than the staging slot is sent in several rounds.

The CPU round trip makes this unsuitable for code that is captured into CUDA
graphs. One communicator must be driven by one thread at a time.
"""

import ctypes
import functools
import math
import mmap
import os
import tempfile
import time
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.logger import init_logger
from vllm.utils.host_memory import register_host_range, unregister_host_range
from vllm.v1.lane import pipeline as lane_pipeline

from .base_device_communicator import DeviceCommunicatorBase

logger = init_logger(__name__)

_HEADER_BYTES = 4096
# Each rank sleeps on a process-shared semaphore of its own in the header.
_SEMAPHORES_AT = 2048
# 1024 up to the counters: private state of the native path (csrc/peer_copy.cu).
# Per rank, cumulative counters of the native path.
_NATIVE_STATS_AT = 1280
_NATIVE_STATS = ("calls", "call_ns", "rounds", "local_ns", "peer_ns")
# The per-rank records in the header leave room for this many ranks.
_MAX_RANKS = 16
_SEMAPHORE_BYTES = 64
# A sleeping rank looks at the abort flag and the clock this often at least.
_WAIT_SLICE_S = 0.05
# Giving up the GIL can cost a whole switch interval when another thread is
# busy, so a wait is one blocking call, not a polling loop: only that call
# releases the GIL, the other semaphore calls keep it.
# Peers that run in step arrive within tens of microseconds: look for them
# this long, keeping the GIL, before going to sleep.
_SPIN_S = 5e-5
_libc_blocking = ctypes.CDLL(None)
_libc = ctypes.PyDLL(None)
# mbind(2), to put each rank's host staging slots on its GPU's NUMA node: a
# GPU writing to memory of the other socket can be several times slower.
_SYS_MBIND = 237  # x86_64
_MPOL_PREFERRED = 1


def _gpu_numa_node(device: torch.device) -> int:
    """The NUMA node of the GPU's PCI device; -1 where the system does not
    say."""
    from cuda.bindings import runtime

    _, bus_id = runtime.cudaDeviceGetPCIBusId(32, device.index)
    name = bus_id.split(b"\0")[0].decode().lower()
    try:
        with open(f"/sys/bus/pci/devices/{name}/numa_node") as node:
            return int(node.read())
    except (OSError, ValueError):
        return -1


def _prefer_nodes(fd: int, nbytes: int, regions: list[tuple[int, int, int]]) -> None:
    """Set the file's page placement: each (offset, length, node) region
    prefers that node. Set through a mapping, it holds for the file, so it
    applies to the pages allocated next. Only a hint: a failure leaves the
    placement to the kernel."""
    if os.uname().machine != "x86_64":
        return
    page = mmap.PAGESIZE
    mapping = mmap.mmap(fd, nbytes)
    base = np.frombuffer(mapping, dtype=np.uint8)
    try:
        for offset, length, node in regions:
            lo = -(-offset // page) * page
            hi = (offset + length) // page * page
            if node < 0 or hi <= lo:
                continue
            mask = (ctypes.c_ulong * (node // 64 + 1))()
            mask[node // 64] = 1 << (node % 64)
            _libc_blocking.syscall(
                _SYS_MBIND,
                ctypes.c_void_p(base.ctypes.data + lo),
                ctypes.c_ulong(hi - lo),
                _MPOL_PREFERRED,
                mask,
                ctypes.c_ulong(64 * len(mask) + 1),
                0,
            )
    finally:
        del base
        mapping.close()


class _Timespec(ctypes.Structure):
    _fields_ = [("tv_sec", ctypes.c_long), ("tv_nsec", ctypes.c_long)]


class PeerCopyError(RuntimeError):
    """The group timed out or was aborted and cannot be used any more."""


def _not_capturing() -> None:
    # Each step waits on the CPU for the peers; a captured graph would replay
    # the copies without that wait.
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "peer-copy collectives cannot run inside a CUDA graph; make the op "
            "that calls them a splitting op (parallel_state.COLLECTIVE_OPS)"
        )


def _all_reduce_into_new(
    comm: "PeerCopyCommunicator", input_: torch.Tensor
) -> torch.Tensor:
    input_ = input_.contiguous()
    out = torch.empty_like(input_, memory_format=torch.contiguous_format)
    PeerCopyCommunicator.all_reduce_out(comm, input_, out)
    return out


def _all_gather_into_new(
    comm: "PeerCopyCommunicator", input_: torch.Tensor, dim: int = -1
) -> torch.Tensor:
    if dim < 0:
        dim += input_.dim()
    input_ = input_.contiguous()
    world, shape = comm.world_size, list(input_.shape)
    size = shape[:dim] + [world * shape[dim]] + shape[dim + 1 :]
    out = input_.new_empty(size)
    if math.prod(shape[:dim]) == 1:
        PeerCopyCommunicator.all_gather_out(comm, input_, out, dim)
        return out
    # Not in place along ``dim``: gather along dim 0, where the ranks' parts
    # lie one after another, and reorder into ``out`` here.
    rows = input_.new_empty([world * shape[0]] + shape[1:])
    PeerCopyCommunicator.all_gather_out(comm, input_, rows, 0)
    out.view(shape[:dim] + [world] + shape[dim:]).copy_(
        rows.view([world] + shape).movedim(0, dim)
    )
    return out


def _reduce_scatter_into_new(
    comm: "PeerCopyCommunicator", input_: torch.Tensor, dim: int = -1
) -> torch.Tensor:
    if dim < 0:
        dim += input_.dim()
    PeerCopyCommunicator._check_scatter(comm, input_, dim)
    world, shape = comm.world_size, list(input_.shape)
    out = input_.new_empty(shape[:dim] + [shape[dim] // world] + shape[dim + 1 :])
    in_place = math.prod(shape[:dim]) == 1
    # Not in place along ``dim``: scatter along dim 0 and reorder into
    # ``out`` here.
    parts = (input_ if in_place else input_.movedim(dim, 0)).contiguous()
    work = None
    # Four device ranks keep the partial sums in the second round's slot.
    if (
        world > 2
        and not (world == 4 and comm._device_staging)
        and PeerCopyCommunicator._pairwise(comm, parts.numel() * parts.element_size())
    ):
        work = torch.empty_like(parts, memory_format=torch.contiguous_format)
    if in_place:
        PeerCopyCommunicator.reduce_scatter_out(comm, parts, out, dim, work=work)
        return out
    rows = parts.new_empty([parts.shape[0] // world] + list(parts.shape[1:]))
    PeerCopyCommunicator.reduce_scatter_out(comm, parts, rows, 0, work=work)
    out.copy_(rows.movedim(0, dim))
    return out


# In a pipelined lane job, a collective that returns a new tensor writes into
# one allocated first on the compute stream (the caller's), through its out
# variant; so do its contiguous copies and scratch. Allocated on the comm
# stream, they would return to a caching-allocator pool of that stream's own
# when freed, which nothing else could reuse (262 MiB a GPU at 4896-token
# forwards).
_INTO_NEW: dict[str, Callable[..., torch.Tensor]] = {
    "all_reduce": _all_reduce_into_new,
    "all_gather": _all_gather_into_new,
    "reduce_scatter": _reduce_scatter_into_new,
}


def _collective(outputs: int = 0) -> Callable[[Any], Any]:
    """For a collective method whose first ``1 + outputs`` arguments are its
    tensors: in a pipelined lane job (vllm.v1.lane.pipeline), the run on the
    comm stream in ticket order."""

    def wrap(method: Any) -> Any:
        into_new = _INTO_NEW.get(method.__name__)

        @functools.wraps(method)
        def run(self: "PeerCopyCommunicator", *args: Any, **kwargs: Any) -> Any:
            _not_capturing()
            if not lane_pipeline.active:
                return method(self, *args, **kwargs)
            baton = lane_pipeline.current_baton(self)
            if baton is None:
                return method(self, *args, **kwargs)
            if into_new is not None and not baton.in_collective():
                return into_new(self, *args, **kwargs)
            with baton.collective(*args[: 1 + outputs], kwargs.get("work")):
                result = method(self, *args, **kwargs)
            if isinstance(result, torch.Tensor) and result.is_cuda:
                result.record_stream(baton.compute)
            return result

        return run

    return wrap


def _own_streams(device: torch.device, count: int) -> list[torch.cuda.Stream]:
    """``count`` new non-blocking streams on ``device`` that nothing else uses.

    Streams from PyTorch's pool are handed out round-robin to the whole
    process, so a pull on one could queue behind unrelated work of the
    process, which this module must never wait for."""
    from cuda.bindings import runtime

    streams: list[torch.cuda.Stream] = []
    with torch.accelerator.device_index(device.index):
        for _ in range(count):
            err, handle = runtime.cudaStreamCreateWithFlags(
                runtime.cudaStreamNonBlocking
            )
            if err != runtime.cudaError_t.cudaSuccess:
                raise RuntimeError(f"cudaStreamCreateWithFlags failed: {err}")
            streams.append(torch.cuda.ExternalStream(int(handle), device=device))
    return streams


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
    """All-reduce, all-gather, reduce-scatter and all-to-all through
    peer-visible buffers.

    On a CUDA device the payloads are staged in CUDA memory shared between the
    ranks over CUDA IPC, so peers read it directly across the interconnect. On
    the CPU they are staged in host shared memory.

    ``device_group`` should be an object ``torch.distributed`` rejects: the
    collectives not provided here then fail instead of reaching another group.
    """

    def __init__(
        self,
        cpu_group: ProcessGroup,
        device: torch.device | None = None,
        device_group: ProcessGroup | None = None,
        unique_name: str = "",
        *,
        capacity_bytes: int,
        timeout_s: float = 60.0,
        one_step_bytes: int = 64 << 10,
        pairwise_min_bytes: int | None = None,
        concurrent_min_bytes: int | None = None,
        staging: str = "device",
    ) -> None:
        super().__init__(cpu_group, device, device_group, unique_name)
        world = self.world_size
        # Host staging: the slots live in the shared file, registered with
        # CUDA by every rank. No rank reads another GPU's memory; every pull
        # is a host-to-device copy, and sums read local copies only.
        self.host_staging = staging == "host"
        # Slot offsets must stay aligned for every element size.
        self.capacity = -(-capacity_bytes // 64) * 64
        # Per round: how long a rank waits for its peers to arrive.
        self.timeout_s = timeout_s
        self.one_step_bytes = one_step_bytes
        # From this size on, with a power-of-two group, all-reduce, all-gather
        # and reduce-scatter pair ranks up instead: more rounds, but in each
        # every rank talks to one peer only. On PCIe that moves data much
        # faster than every rank reading from all others at once. Negative:
        # never.
        self.pairwise_min_bytes = (
            -1 if pairwise_min_bytes is None else pairwise_min_bytes
        )
        # From this many bytes per peer on, the peers are read at the same
        # time, one copy stream each: over links that join every pair of
        # devices that takes several links at once. Negative: never.
        self.concurrent_min_bytes = (
            -1 if concurrent_min_bytes is None else concurrent_min_bytes
        )
        # world - 2 copy streams for reading the peers at the same time; the
        # native path gets their handles. They only ever carry copies.
        self._side_streams = (
            _own_streams(self.device, world - 2)
            if self.device.type == "cuda" and self.concurrent_min_bytes >= 0
            else []
        )
        self._side_stream_handles = [s.cuda_stream for s in self._side_streams]
        # All of them: set_concurrent(False) takes them out of use, not away.
        self._copy_streams = self._side_streams
        self._round = 0
        self._pending: list[torch.cuda.Event] = []
        self._device_pointers: list[int] = []
        self._registered = 0

        on_cuda = self.device.type == "cuda"
        # Mapped host slots also appear as CUDA tensors to the native ops.
        self._device_staging = on_cuda and not self.host_staging
        host_bytes = _HEADER_BYTES + (
            0 if self._device_staging else world * 2 * self.capacity
        )
        self._shm = self._map_shared_file(host_bytes)
        # Per rank: its round counter, then its two agree_max() values. Last:
        # the abort flag.
        self._seq = np.frombuffer(self._shm, dtype=np.int64, count=3 * world + 1)
        if world > _MAX_RANKS:
            raise ValueError(f"peer-copy supports at most {_MAX_RANKS} ranks")
        base = np.frombuffer(self._shm, dtype=np.uint8).ctypes.data
        self._header = base
        # One call per collective where the extension provides it: the calling
        # thread then gives up the GIL once, not once per copy and per wait.
        # What follows in Python is the same protocol, and the reference.
        self.native = hasattr(torch.ops._C, "peer_copy_all_reduce")
        self._semaphores = [
            ctypes.c_void_p(base + _SEMAPHORES_AT + rank * _SEMAPHORE_BYTES)
            for rank in range(world)
        ]
        _libc.sem_init(self._semaphores[self.rank], 1, 0)
        dist.barrier(group=cpu_group)

        if self.host_staging:
            self._staging = self._register_host_staging()
        elif on_cuda:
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
        else:
            self._staging = [
                torch.frombuffer(
                    self._shm,
                    dtype=torch.uint8,
                    count=2 * self.capacity,
                    offset=_HEADER_BYTES + rank * 2 * self.capacity,
                )
                for rank in range(world)
            ]
        logger.info(
            "Peer-copy collectives enabled for %s (%d ranks, 2 x %d MiB %s staging "
            "per rank, %s path).",
            unique_name or "group",
            world,
            self.capacity >> 20,
            "host" if self.host_staging else "device",
            "native" if self.native else "Python",
        )

    def _register_host_staging(self) -> list[torch.Tensor]:
        """``_map_host_staging()`` on every rank, one rank at a time: ranks
        that pin the same pages at once can fail where one after another
        does not (the CPU KV offload file is registered the same way). Every
        rank fails if one does: a rank left out would only show as a timeout
        at the first collective, so a failing rank still takes its turns at
        the barriers and reports below."""
        failure = ""
        staging: list[torch.Tensor] = []
        for turn in range(self.world_size):
            if turn == self.rank:
                try:
                    staging = self._map_host_staging()
                except Exception as error:  # reported by every rank below
                    failure = str(error)
            dist.barrier(group=self.cpu_group)
        reasons = self._failures_on_any_rank(failure)
        if reasons:
            raise RuntimeError(f"peer-copy host staging failed ({reasons})")
        return staging

    def _failures_on_any_rank(self, failure: str) -> str:
        """Every rank's ``failure`` as one message, empty if no rank has one
        (collective over the group)."""
        failures: list[str] = [""] * self.world_size
        dist.all_gather_object(failures, failure, group=self.cpu_group)
        return "; ".join(
            f"rank {rank}: {reason}" for rank, reason in enumerate(failures) if reason
        )

    def _map_host_staging(self) -> list[torch.Tensor]:
        """Register the shared file's staging part with CUDA (in this rank's
        device context) and wrap each rank's two slots as tensors of this
        rank's device, through the mapped pointer."""
        from cuda.bindings import runtime

        host = np.frombuffer(self._shm, dtype=np.uint8).ctypes.data + _HEADER_BYTES
        slot_bytes = 2 * self.capacity
        with torch.accelerator.device_index(self.device.index):
            err = register_host_range(
                host,
                self.world_size * slot_bytes,
                int(runtime.cudaHostRegisterPortable | runtime.cudaHostRegisterMapped),
            )
            if err != 0:
                raise RuntimeError(f"peer-copy host staging: cudaHostRegister: {err}")
            self._registered = host
            err, pointer = runtime.cudaHostGetDevicePointer(host, 0)
            if err != runtime.cudaError_t.cudaSuccess:
                raise RuntimeError(
                    f"peer-copy host staging: cudaHostGetDevicePointer: {err}"
                )
            return [
                torch.as_tensor(
                    _CudaBytes(int(pointer) + rank * slot_bytes, slot_bytes),
                    device=self.device,
                )
                for rank in range(self.world_size)
            ]

    def _map_shared_file(self, nbytes: int) -> mmap.mmap:
        """Map one zero-filled file in every rank, then drop its name."""
        # The file's path, or why rank 0 could not make it: every rank
        # waits for this broadcast, so rank 0 sends it on failure too.
        path, error = [""], ""
        fd = -1
        # With host staging, each rank's slots go to its GPU's NUMA node.
        nodes: list[int] = [-1] * self.world_size
        if self.host_staging:
            dist.all_gather_object(
                nodes, _gpu_numa_node(self.device), group=self.cpu_group
            )
        if self.rank == 0:
            try:
                fd, path[0] = tempfile.mkstemp(prefix="vllm-peer-copy-", dir="/dev/shm")
                os.ftruncate(fd, nbytes)
                if self.host_staging:
                    slot_bytes = 2 * self.capacity
                    _prefer_nodes(
                        fd,
                        nbytes,
                        [
                            (_HEADER_BYTES + rank * slot_bytes, slot_bytes, node)
                            for rank, node in enumerate(nodes)
                        ],
                    )
                # tmpfs allocates lazily: a short /dev/shm would only show as
                # a SIGBUS at the first write, so take the pages now.
                os.posix_fallocate(fd, 0, nbytes)
            except OSError as create_failure:
                if fd >= 0:
                    os.close(fd)
                if path[0]:
                    os.unlink(path[0])
                path[0], error = "", str(create_failure)
        message = [path[0], error]
        dist.broadcast_object_list(message, src=self.ranks[0], group=self.cpu_group)
        path[0], error = message
        if error:
            raise RuntimeError(
                f"peer-copy collectives need {nbytes >> 20} MiB of /dev/shm "
                f"per group and could not get it ({error}). In a container, "
                "run with --ipc=host or a larger --shm-size."
            )
        # Every rank maps the file, then every rank learns whether all did:
        # one that could not would otherwise leave the others waiting.
        shared, map_failure = None, ""
        try:
            if self.rank != 0:
                fd = os.open(path[0], os.O_RDWR)
            shared = mmap.mmap(fd, nbytes)
        except OSError as mapping_failure:
            map_failure = str(mapping_failure)
        finally:
            if fd >= 0:
                os.close(fd)
        reasons = self._failures_on_any_rank(map_failure)
        if self.rank == 0:
            os.unlink(path[0])
        if reasons:
            raise RuntimeError(f"peer-copy shared file could not be mapped ({reasons})")
        assert shared is not None
        return shared

    # ------------------------------------------------------------------
    # The primitive.

    @property
    def aborted(self) -> bool:
        return bool(self._seq[-1])

    def abort(self) -> None:
        """Make every rank's current and future collectives raise.

        Safe to call from any thread, for example from a watchdog.
        """
        self._seq[-1] = 1
        for semaphore in self._semaphores:
            _libc.sem_post(semaphore)

    def _check_round(self) -> None:
        """A round of a pipelined lane job's group runs only in a ticketed
        collective: the two lane threads' rounds would otherwise interleave
        differently on each rank (and the ranks wait for each other)."""
        if not lane_pipeline.active:
            return
        baton = lane_pipeline.current_baton(self)
        if baton is not None and not baton.in_collective():
            raise RuntimeError("a peer-copy round outside a pipelined lane collective")

    def _confirm(self) -> None:
        """Announce this rank's round and sleep until every rank has."""
        self._check_round()
        world = self.world_size
        mine = self._semaphores[self.rank]
        # Wake-ups left over from rounds this rank did not have to sleep in.
        while _libc.sem_trywait(mine) == 0:
            pass
        self._seq[self.rank] = self._round
        for rank in range(world):
            if rank != self.rank:
                _libc.sem_post(self._semaphores[rank])
        start = time.monotonic()
        while True:
            finished = self._seq[:world].min() >= self._round
            # Checked after the round: a rank must not carry on with a round
            # that a peer has already given up on.
            if self.aborted:
                raise PeerCopyError(f"peer-copy group {self.unique_name!r} was aborted")
            if finished:
                return
            waited = time.monotonic() - start
            if waited < _SPIN_S:
                continue
            left = self.timeout_s - waited
            if left <= 0:
                self.abort()
                raise PeerCopyError(
                    f"peer-copy group {self.unique_name!r} timed out after "
                    f"{self.timeout_s:.0f}s waiting for its peers in round "
                    f"{self._round}"
                )
            until = time.time() + min(left, _WAIT_SLICE_S)
            _libc_blocking.sem_timedwait(
                mine,
                ctypes.byref(_Timespec(int(until), int(until % 1 * 1e9))),
            )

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
        """Publish ``payload`` (at most one slot) and return the slot offset.

        On return every rank's payload of this round is readable in its
        staging buffer at that offset.
        """
        self._round = int(self._seq[self.rank]) + 1
        offset = (self._round % 2) * self.capacity
        slot = self._slot(self.rank, offset, payload.numel(), payload.dtype)
        slot.view(payload.shape).copy_(payload)
        self._finish_exchange(payload)
        return offset

    def _finish_exchange(self, payload: torch.Tensor) -> None:
        self._mark(payload)
        # Covers this publish and the pulls of the previous round.
        # They depend on this device only, so the wait needs no timeout.
        for event in self._pending:
            if not event.query():
                event.synchronize()
        self._pending.clear()
        self._confirm()

    def _pieces(self, numel: int, element_bytes: int) -> list[tuple[int, int]]:
        """Split ``numel`` elements into ranges that fit one slot."""
        step = max(1, self.capacity // element_bytes)
        return [(lo, min(numel, lo + step)) for lo in range(0, numel, step)]

    def agree_max(self, value: int) -> int:
        """The largest ``value`` any rank passed to this call. CPU only."""
        world = self.world_size
        self._round = int(self._seq[self.rank]) + 1
        mine = world * (1 + self._round % 2)
        self._seq[mine + self.rank] = value
        self._confirm()
        return int(self._seq[mine : mine + world].max())

    def sync(self) -> None:
        """A round with no payload. On return, the work every rank queued on
        its current stream before the call has finished.

        For a caller that peers read from memory of its own: write, then
        ``sync``, then read the peers. Not for use in a CUDA graph.
        """
        _not_capturing()
        if self.native:
            self._call_native(torch.ops._C.peer_copy_sync, self._staging)
        else:
            self._exchange(self._staging[self.rank][:0])

    # ------------------------------------------------------------------
    # Collectives.

    def stats(self) -> dict[str, int]:
        """What the native path has spent so far on this rank: collectives
        and the time in them, rounds, and the time waiting for this device's
        own queued work and for the peers. All zero on the Python path."""
        mine = np.frombuffer(
            self._shm,
            dtype=np.int64,
            count=len(_NATIVE_STATS),
            offset=_NATIVE_STATS_AT + self.rank * 8 * len(_NATIVE_STATS),
        )
        return dict(zip(_NATIVE_STATS, mine.tolist()))

    def _call_native(self, op: Callable[..., Any], *args: Any) -> Any:
        self._check_round()
        try:
            return op(self._header, self.rank, self.timeout_s, self.capacity, *args)
        except RuntimeError as error:
            if not self.aborted:
                raise
            reason = str(error).splitlines()[0]
            raise PeerCopyError(f"{self.unique_name!r}: {reason}") from None

    @staticmethod
    def _sum(out: torch.Tensor, parts: list[torch.Tensor]) -> None:
        # Rank order on every rank keeps the result bitwise identical.
        torch.add(parts[0], parts[1], out=out)
        for part in parts[2:]:
            out.add_(part)

    def set_concurrent(self, on: bool) -> None:
        """From the next collective on, read the peers at the same time (from
        ``concurrent_min_bytes`` on, as constructed) or one after another."""
        self._side_streams = self._copy_streams if on else []
        self._side_stream_handles = [s.cuda_stream for s in self._side_streams]

    def _concurrent(self, nbytes: int) -> bool:
        return bool(self._side_streams) and nbytes >= self.concurrent_min_bytes

    def _pull(self, copies: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        """``dst.copy_(src)`` for every pair: the peers' data, read one after
        another on the current stream, or at the same time: the first copy on
        the current stream, each other one on a copy stream of its own. Either
        way, work queued next on the current stream comes after all of them.
        The copy streams only wait for the current stream, never for a peer."""
        first = copies[0][1]
        if not self._concurrent(first.numel() * first.element_size()):
            for dst, src in copies:
                dst.copy_(src)
            return
        current = torch.cuda.current_stream(self.device)
        start = current.record_event()
        for (dst, src), stream in zip(copies[1:], self._side_streams):
            stream.wait_event(start)
            with torch.cuda.stream(stream):
                dst.copy_(src)
        copies[0][0].copy_(copies[0][1])
        for stream in self._side_streams:
            current.wait_stream(stream)

    def _sum_peers(self, out: torch.Tensor, parts: list[torch.Tensor]) -> None:
        """``_sum(out, parts)``, where the parts of the other ranks are peer
        memory. Read concurrently, they are first copied here: reading three
        peers at once from a kernel is slower than the copy engines."""
        if not self.host_staging and not self._concurrent(
            out.numel() * out.element_size()
        ):
            self._sum(out, parts)
            return
        peers = [rank for rank in range(self.world_size) if rank != self.rank]
        scratch = torch.empty(
            (len(peers), out.numel()), dtype=out.dtype, device=out.device
        )
        parts = list(parts)
        copies = []
        for dst, rank in zip(scratch, peers):
            copies.append((dst, parts[rank]))
            parts[rank] = dst
        self._pull(copies)
        self._sum(out, parts)

    def _local(self, theirs: torch.Tensor) -> torch.Tensor:
        """``theirs`` (a peer's slot) where a sum kernel may read it: with
        host staging a copy in this GPU's memory, else the slot itself."""
        if not self.host_staging:
            return theirs
        local = torch.empty_like(theirs)
        local.copy_(theirs)
        return local

    def _reduce(self, flat: torch.Tensor, out: torch.Tensor) -> None:
        world = self.world_size
        n = flat.numel()
        itemsize = flat.element_size()

        def reduce_range(lo: int, hi: int, offset: int) -> None:
            self._sum_peers(
                out[lo:hi],
                [
                    flat[lo:hi]
                    if rank == self.rank
                    else self._slot(rank, offset + lo * itemsize, hi - lo, flat.dtype)
                    for rank in range(world)
                ],
            )

        if n * itemsize <= self.one_step_bytes:
            reduce_range(0, n, self._exchange(flat))
            return
        if self._pairwise(n * itemsize):
            self._reduce_pairwise(flat, out)
            return
        # Each rank reduces one share of the elements, then the shares are
        # gathered: the same traffic as a ring all-reduce.
        bounds = [n * rank // world for rank in range(world + 1)]
        lo, hi = bounds[self.rank], bounds[self.rank + 1]
        reduce_range(lo, hi, self._exchange(flat))
        offset = self._exchange(out[lo:hi])
        self._pull(
            [
                (
                    out[bounds[rank] : bounds[rank + 1]],
                    self._slot(
                        rank, offset, bounds[rank + 1] - bounds[rank], out.dtype
                    ),
                )
                for rank in range(world)
                if rank != self.rank
            ]
        )

    def _pairwise(self, nbytes: int) -> bool:
        world = self.world_size
        return 0 <= self.pairwise_min_bytes <= nbytes and world & (world - 1) == 0

    def _reduce_pairwise(self, flat: torch.Tensor, out: torch.Tensor) -> None:
        """Recursive halving, then doubling: in round ``d`` rank ``r`` trades
        half of its range with rank ``r ^ d``. Partial sums always put the
        lower ranks first, so every rank ends with ((x0 + x1) + (x2 + x3)).
        """
        lo, hi = 0, flat.numel()
        source = flat
        parents = []
        distance = 1
        while distance < self.world_size:
            parents.append((lo, hi))
            mid = lo + (hi - lo) // 2
            upper = bool(self.rank & distance)
            keep, send = ((mid, hi), (lo, mid)) if upper else ((lo, mid), (mid, hi))
            offset = self._exchange(source[send[0] : send[1]])
            theirs = self._local(
                self._slot(self.rank ^ distance, offset, keep[1] - keep[0], flat.dtype)
            )
            mine = source[keep[0] : keep[1]]
            self._sum(
                out[keep[0] : keep[1]], [theirs, mine] if upper else [mine, theirs]
            )
            source = out
            lo, hi = keep
            distance <<= 1
        while parents:
            distance >>= 1
            offset = self._exchange(out[lo:hi])
            parent_lo, parent_hi = parents.pop()
            mid = parent_lo + (parent_hi - parent_lo) // 2
            other = (parent_lo, mid) if self.rank & distance else (mid, parent_hi)
            out[other[0] : other[1]].copy_(
                self._slot(self.rank ^ distance, offset, other[1] - other[0], out.dtype)
            )
            lo, hi = parent_lo, parent_hi

    def _reduce_scatter_pairwise(
        self,
        parts: torch.Tensor,
        out: torch.Tensor,
        work: torch.Tensor | None = None,
    ) -> None:
        """Recursive halving over the rows of ``parts`` (row ``p`` is meant
        for rank ``p``): in round ``d`` rank ``r`` keeps the rows that agree
        with ``r`` in bit ``d`` and sends the others to rank ``r ^ d``. The
        rounds and sums are those of ``_reduce_pairwise``, so the result is
        bitwise this rank's share of the pairwise all-reduce."""
        world = self.world_size
        # A round carries up to world / 2 rows of a piece.
        for lo, hi in self._pieces(parts.shape[1], parts.element_size() * world // 2):
            source = parts
            distance = 1
            while distance < world:
                step = 2 * distance
                keep = self.rank & (step - 1)
                send = keep ^ distance
                offset = self._exchange(source[send::step, lo:hi])
                count = world // step
                theirs = self._local(
                    self._slot(
                        self.rank ^ distance, offset, count * (hi - lo), parts.dtype
                    ).view(count, hi - lo)
                )
                mine = source[keep::step, lo:hi]
                if world == 4 and self._device_staging:
                    # The first confirmation frees the opposite slot for both
                    # rows of this parity. Publish their sums on the same stream.
                    next_offset = self.capacity - offset
                    n = hi - lo
                    partial = self._slot(
                        self.rank, next_offset, 2 * n, parts.dtype
                    ).view(2, n)
                    self._sum(
                        partial, [theirs, mine] if self.rank & 1 else [mine, theirs]
                    )
                    self._round += 1
                    self._finish_exchange(partial)

                    row = self.rank >> 1
                    mine = partial[row]
                    theirs = self._slot(
                        self.rank ^ 2,
                        next_offset + row * n * parts.element_size(),
                        n,
                        parts.dtype,
                    )
                    self._sum(out[lo:hi], [theirs, mine] if row else [mine, theirs])
                    break
                if step >= world:
                    target = out[lo:hi].view(1, -1)
                else:
                    if work is None:
                        work = torch.empty_like(parts)
                    target = work[keep::step, lo:hi]
                    source = work
                upper = bool(self.rank & distance)
                self._sum(target, [theirs, mine] if upper else [mine, theirs])
                distance = step

    def _gather_pairwise(self, out: torch.Tensor) -> None:
        """Recursive doubling: in round ``d`` rank ``r`` trades the ``d`` rows
        it has with rank ``r ^ d``. This rank's row of ``out`` holds its
        input."""
        world = self.world_size
        flat = out[self.rank]
        # A round carries up to world / 2 rows of a piece.
        for lo, hi in self._pieces(flat.numel(), flat.element_size() * world // 2):
            distance = 1
            while distance < world:
                mine = self.rank & ~(distance - 1)
                theirs = mine ^ distance
                offset = self._exchange(out[mine : mine + distance, lo:hi])
                out[theirs : theirs + distance, lo:hi].copy_(
                    self._slot(
                        self.rank ^ distance, offset, distance * (hi - lo), out.dtype
                    ).view(distance, hi - lo)
                )
                distance <<= 1

    @staticmethod
    def _writes_in_place(input_: torch.Tensor, out: torch.Tensor, dim: int) -> bool:
        """Whether ``out`` holds the per-rank rows of a gather or scatter
        along ``dim`` one after another: only sizes 1 come before ``dim``."""
        return out.is_contiguous() and math.prod(input_.shape[:dim]) == 1

    def _all_reduce_into(self, input_: torch.Tensor, out: torch.Tensor) -> None:
        flat, out = input_.reshape(-1), out.view(-1)
        for lo, hi in self._pieces(flat.numel(), flat.element_size()):
            self._reduce(flat[lo:hi], out[lo:hi])
        self._mark(out)

    @_collective()
    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        if self.native:
            return self._call_native(
                torch.ops._C.peer_copy_all_reduce,
                self.one_step_bytes,
                self.pairwise_min_bytes,
                self.concurrent_min_bytes,
                self._staging,
                self._side_stream_handles,
                input_,
            )
        out = torch.empty_like(input_, memory_format=torch.contiguous_format)
        self._all_reduce_into(input_, out)
        return out

    @_collective(1)
    def all_reduce_out(self, input_: torch.Tensor, out: torch.Tensor) -> None:
        """``all_reduce`` written into ``out`` (contiguous, of the input's
        shape and dtype, sharing no memory with it)."""
        if self.native:
            self._call_native(
                torch.ops._C.peer_copy_all_reduce_out,
                self.one_step_bytes,
                self.pairwise_min_bytes,
                self.concurrent_min_bytes,
                self._staging,
                self._side_stream_handles,
                input_,
                out,
            )
            return
        self._all_reduce_into(input_, out)

    def _gather_rows(self, input_: torch.Tensor | None, out: torch.Tensor) -> None:
        """Row ``r`` of ``out`` (contiguous) gets the input of rank ``r``.
        ``input_`` None: this rank's row of ``out`` already holds its input."""
        world = self.world_size
        out = out.view(world, -1)
        flat = out[self.rank] if input_ is None else input_.reshape(-1)
        if self._pairwise(out.numel() * out.element_size()):
            if input_ is not None:
                out[self.rank].copy_(flat)
            self._gather_pairwise(out)
        else:
            for lo, hi in self._pieces(flat.numel(), flat.element_size()):
                offset = self._exchange(flat[lo:hi])
                if input_ is not None:
                    out[self.rank, lo:hi].copy_(flat[lo:hi])
                self._pull(
                    [
                        (
                            out[rank, lo:hi],
                            self._slot(rank, offset, hi - lo, flat.dtype),
                        )
                        for rank in range(world)
                        if rank != self.rank
                    ]
                )
        self._mark(out)

    @_collective()
    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        if dim < 0:
            dim += input_.dim()
        if self.native:
            return self._call_native(
                torch.ops._C.peer_copy_all_gather,
                self.pairwise_min_bytes,
                self.concurrent_min_bytes,
                self._staging,
                self._side_stream_handles,
                input_,
                dim,
            )
        size = input_.size()
        out = input_.new_empty((self.world_size,) + size)
        self._gather_rows(input_, out)
        return out.movedim(0, dim).reshape(
            size[:dim] + (self.world_size * size[dim],) + size[dim + 1 :]
        )

    @_collective(1)
    def all_gather_out(self, input_: torch.Tensor, out: torch.Tensor, dim: int) -> None:
        """``all_gather`` along ``dim`` (not negative) written into ``out``,
        of the result's shape and the input's dtype, sharing no memory with
        the input."""
        if not self._writes_in_place(input_, out, dim):
            out.copy_(self.all_gather(input_, dim))
            return
        if self.native:
            self._call_native(
                torch.ops._C.peer_copy_all_gather_out,
                self.pairwise_min_bytes,
                self.concurrent_min_bytes,
                self._staging,
                self._side_stream_handles,
                input_,
                out,
            )
            return
        self._gather_rows(input_, out)

    def fills_in_place(self, nbytes: int) -> bool:
        """Whether a caller that can write its own row of an all-gather's
        output (``nbytes`` in all) should, and gather with
        ``all_gather_filled``: only with device staging and the pairwise
        exchange, the one case measured to gain steadily over gathering a
        separate input in a pipelined lane job."""
        return not self.host_staging and self._pairwise(nbytes)

    @_collective()
    def all_gather_filled(self, out: torch.Tensor) -> None:
        """All-gather in place: ``out`` (contiguous) is viewed as one row per
        rank, and this rank's row already holds its input; the other rows get
        the peers' inputs. Saves the copy of the input into ``out``."""
        if self.native:
            self._call_native(
                torch.ops._C.peer_copy_all_gather_filled,
                self.pairwise_min_bytes,
                self.concurrent_min_bytes,
                self._staging,
                self._side_stream_handles,
                out,
            )
            return
        self._gather_rows(None, out)

    def _exchange_parts(
        self, parts: torch.Tensor
    ) -> Iterator[tuple[int, int, list[torch.Tensor]]]:
        """For ``parts`` of shape (world, n), where row ``p`` is meant for
        rank ``p``: yield, piece by piece, the rows meant for this rank, one
        per source rank."""
        world = self.world_size
        itemsize = parts.element_size()
        for lo, hi in self._pieces(parts.shape[1], world * itemsize):
            offset = self._exchange(parts[:, lo:hi])
            mine = offset + self.rank * (hi - lo) * itemsize
            yield (
                lo,
                hi,
                [
                    parts[self.rank, lo:hi]
                    if rank == self.rank
                    else self._slot(rank, mine, hi - lo, parts.dtype)
                    for rank in range(world)
                ],
            )

    @_collective(1)
    def all_to_all(self, output: torch.Tensor, input_: torch.Tensor) -> None:
        """Equal-split all-to-all over contiguous tensors, taken flat.

        Rank ``r`` sends the ``p``-th of ``world_size`` equal parts of
        ``input_`` to rank ``p``, and receives into the ``p``-th part of
        ``output`` what rank ``p`` sent to it.
        """
        world = self.world_size
        if (
            output.dtype != input_.dtype
            or output.numel() != input_.numel()
            or input_.numel() % world
        ):
            raise ValueError(
                "all_to_all needs input and output of one dtype and length, "
                f"divisible by {world}"
            )
        if self.native:
            self._call_native(
                torch.ops._C.peer_copy_all_to_all,
                self.concurrent_min_bytes,
                self._staging,
                self._side_stream_handles,
                output,
                input_,
            )
            return
        received = output.view(world, -1)
        for lo, hi, rows in self._exchange_parts(input_.view(world, -1)):
            received[self.rank, lo:hi].copy_(rows[self.rank])
            self._pull(
                [
                    (received[rank, lo:hi], row)
                    for rank, row in enumerate(rows)
                    if rank != self.rank
                ]
            )
        self._mark(output)

    def _reduce_scatter_rows(
        self,
        parts: torch.Tensor,
        out: torch.Tensor,
        work: torch.Tensor | None = None,
    ) -> None:
        """Row ``p`` of ``parts`` (contiguous) is meant for rank ``p``; ``out``
        (contiguous) gets the sum over ranks of this rank's row."""
        out = out.view(-1)
        if self._pairwise(parts.numel() * parts.element_size()):
            self._reduce_scatter_pairwise(parts, out, work)
        else:
            for lo, hi, rows in self._exchange_parts(parts):
                self._sum_peers(out[lo:hi], rows)
        self._mark(out)

    def _check_scatter(self, input_: torch.Tensor, dim: int) -> None:
        if input_.shape[dim] % self.world_size:
            raise ValueError(
                f"reduce_scatter needs dim {dim} divisible by {self.world_size}"
            )

    @_collective()
    def reduce_scatter(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        world = self.world_size
        if dim < 0:
            dim += input_.dim()
        self._check_scatter(input_, dim)
        if self.native:
            return self._call_native(
                torch.ops._C.peer_copy_reduce_scatter,
                self.pairwise_min_bytes,
                self.concurrent_min_bytes,
                self._staging,
                self._side_stream_handles,
                input_,
                dim,
                self._device_staging,
            )
        moved = input_.movedim(dim, 0).contiguous()
        out = moved.new_empty((moved.shape[0] // world,) + moved.shape[1:])
        self._reduce_scatter_rows(moved.view(world, -1), out)
        return out.movedim(0, dim).contiguous()

    @_collective(1)
    def reduce_scatter_out(
        self,
        input_: torch.Tensor,
        out: torch.Tensor,
        dim: int,
        *,
        work: torch.Tensor | None = None,
    ) -> None:
        """``reduce_scatter`` along ``dim`` (not negative) written into
        ``out``, of the result's shape and the input's dtype, sharing no
        memory with the input. Optional pairwise scratch ``work`` is contiguous
        with the input's dtype and length. Four ranks with device staging
        use a slot instead."""
        if not self._writes_in_place(input_, out, dim):
            out.copy_(self.reduce_scatter(input_, dim))
            return
        self._check_scatter(input_, dim)
        if self.native:
            self._call_native(
                torch.ops._C.peer_copy_reduce_scatter_out,
                self.pairwise_min_bytes,
                self.concurrent_min_bytes,
                self._staging,
                self._side_stream_handles,
                input_,
                out,
                work,
                self._device_staging,
            )
            return
        self._reduce_scatter_rows(
            input_.contiguous().view(self.world_size, -1),
            out,
            None if work is None else work.view(self.world_size, -1),
        )

    def destroy(self) -> None:
        """Release this rank's staging memory. Collective over the group.

        Every rank must have stopped issuing collectives on the group. If the
        others do not all arrive (wait_for_peer_release), CUDA staging this
        rank exported stays allocated until exit, and a later call does not
        try again.
        """
        if not (self._registered or self._device_pointers):
            return
        from cuda.bindings import runtime

        torch.accelerator.synchronize(self.device)
        if self.native:
            torch.ops._C.peer_copy_close(self._header, self.rank)
        self._staging = []
        for stream in self._copy_streams:
            runtime.cudaStreamDestroy(stream.cuda_stream)
        self._copy_streams = self._side_streams = []
        self._side_stream_handles = []
        if self._registered:
            unregister_host_range(self._registered)
            self._registered = 0
        if self._device_pointers:
            from vllm import _custom_ops as ops
            from vllm.distributed.shutdown import wait_for_peer_release

            pointers, self._device_pointers = self._device_pointers, []
            # CUDA IPC: every importer unmaps before the exporter frees.
            for rank, pointer in enumerate(pointers):
                if rank != self.rank:
                    ops.sm70_ring_close_mem_handle(pointer)
            wait_for_peer_release(self.cpu_group, self.unique_name, self.ranks)
            ops.free_shared_buffer(pointers[self.rank])
