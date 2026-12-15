# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM partitions for execution lanes (CUDA green contexts).

A restricted lane stream is created inside a green context that owns a subset
of the GPU's SMs, so the lane's kernels, including its NCCL kernels when they
are launched on that stream, stay on those SMs. The lane's full tier leaves a
few SMs to the main path as well (a stream of the lane's own on the whole GPU
when it leaves none). The main runner is not confined.

Green contexts need a driver with CUDA 12.5 or later (cuGreenCtxStreamCreate).
Partition sizes follow the per-architecture granularity of
cuDevSmResourceSplitByCount (CUDA 12.4 driver API docs). Only architectures
listed in VERIFIED_CAPABILITIES are enabled; the module itself does not
depend on V100.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# cuGreenCtxStreamCreate first appears in the CUDA 12.5 driver API.
MIN_DRIVER_VERSION = 12050
# Measured on V100 (driver 580): exact confinement, 2-SM granularity.
VERIFIED_CAPABILITIES: frozenset[tuple[int, int]] = frozenset({(7, 0)})


@dataclass(frozen=True)
class SmGranularity:
    min_count: int
    step: int

    def round_up(self, sms: int) -> int:
        sms = max(sms, self.min_count)
        return -(-sms // self.step) * self.step

    def round_down(self, sms: int) -> int:
        """Largest valid partition size not above ``sms`` (0 if none)."""
        sms = sms // self.step * self.step
        return sms if sms >= self.min_count else 0


def sm_granularity(major: int) -> SmGranularity:
    """Partition granularity per compute capability (driver API docs)."""
    if major == 7:
        return SmGranularity(2, 2)
    if major == 8:
        return SmGranularity(4, 2)
    return SmGranularity(8, 8)


def partition_status(
    capability: tuple[int, int], driver_version: int
) -> tuple[bool, str]:
    """Whether a lane partition may be created, and why not."""
    if driver_version < MIN_DRIVER_VERSION:
        return False, (
            f"driver API {driver_version} < {MIN_DRIVER_VERSION} "
            "(green context streams need CUDA 12.5+)"
        )
    if capability not in VERIFIED_CAPABILITIES:
        return False, (
            f"compute capability {capability[0]}.{capability[1]} is not verified "
            "for lane partitions"
        )
    return True, "ok"


@dataclass(eq=False)
class SmPartition:
    """A green context with ``sms`` SMs and one non-blocking stream in it, or
    (``sms == total_sms``) a non-blocking stream of its own on the whole GPU."""

    sms: int
    total_sms: int
    stream: torch.cuda.Stream
    # Driver handles, kept alive for the lifetime of the stream.
    _handles: tuple[Any, ...] = field(default=(), repr=False)
    # The handles of the streams new_stream created.
    _more: list[Any] = field(default_factory=list, repr=False)

    def new_stream(self) -> torch.cuda.Stream:
        """Another non-blocking stream on the same SMs: in the green context,
        if any, else on the whole GPU."""
        green, _ = self._handles
        index = self.stream.device.index
        if green is None:
            from cuda.bindings import runtime as cudart

            with torch.accelerator.device_index(index):
                err, cu_stream = cudart.cudaStreamCreateWithFlags(
                    cudart.cudaStreamNonBlocking
                )
            if err != cudart.cudaError_t.cudaSuccess:
                raise RuntimeError(f"CUDA runtime error {err}")
        else:
            from cuda.bindings import driver as drv

            cu_stream = _check(
                drv.cuGreenCtxStreamCreate(
                    green, drv.CUstream_flags.CU_STREAM_NON_BLOCKING, 0
                )
            )
        self._more.append(cu_stream)
        return torch.cuda.ExternalStream(
            int(cu_stream), device=torch.device("cuda", index)
        )

    def release(self) -> None:
        """Destroy the streams and the green context, if any. Only for a
        partition whose streams never ran: the caching allocator keeps
        synchronizing the streams it allocated on."""
        if not self._handles:
            return
        from cuda.bindings import driver as drv

        green, cu_stream = self._handles
        self._handles = ()
        for more in self._more:
            _check(drv.cuStreamDestroy(more))
        self._more.clear()
        _check(drv.cuStreamDestroy(cu_stream))
        if green is not None:
            _check(drv.cuGreenCtxDestroy(green))


def _check(result: tuple) -> Any:
    from cuda.bindings import driver as drv

    err = result[0]
    if err != drv.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver error {err}")
    rest = result[1:]
    return rest[0] if len(rest) == 1 else rest


def driver_version() -> int:
    from cuda.bindings import driver as drv

    _check(drv.cuInit(0))
    return int(_check(drv.cuDriverGetVersion()))


def full_partition(device: torch.device, main_reserved_sms: int) -> SmPartition:
    """The lane's full tier: every SM but at least ``main_reserved_sms``, or
    (``main_reserved_sms == 0``) a non-blocking stream on the whole GPU, not
    confined."""
    props = torch.cuda.get_device_properties(device)
    total = props.multi_processor_count
    if main_reserved_sms == 0:
        return _whole_gpu_partition(device, total)
    sms = sm_granularity(props.major).round_down(total - main_reserved_sms)
    if sms == 0:
        raise RuntimeError(
            f"main_reserved_sms {main_reserved_sms} leaves no lane partition "
            f"on a {total}-SM GPU"
        )
    return create_partition(device, sms)


def _device_index(device: torch.device) -> int:
    if device.index is not None:
        return device.index
    return torch.accelerator.current_device_index()


def _whole_gpu_partition(device: torch.device, total: int) -> SmPartition:
    """A non-blocking stream of the lane's own on the whole GPU.

    Not a torch.cuda.Stream: those come round-robin from a small per-device
    pool shared by the whole process (the main path's compute stream is one
    of them), so the lane could get a stream the main path also queues work
    on."""
    from cuda.bindings import runtime as cudart

    index = _device_index(device)
    with torch.accelerator.device_index(index):
        err, cu_stream = cudart.cudaStreamCreateWithFlags(cudart.cudaStreamNonBlocking)
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"CUDA runtime error {err}")
    stream = torch.cuda.ExternalStream(
        int(cu_stream), device=torch.device("cuda", index)
    )
    return SmPartition(
        sms=total, total_sms=total, stream=stream, _handles=(None, cu_stream)
    )


def create_partition(device: torch.device, sms: int) -> SmPartition:
    """Create a lane partition of at least ``sms`` SMs on ``device``.

    Raises RuntimeError when the platform does not support it; callers turn
    that into "lane disabled" with the message in the log.
    """
    from cuda.bindings import driver as drv

    index = _device_index(device)
    props = torch.cuda.get_device_properties(index)
    capability = (props.major, props.minor)
    ok, reason = partition_status(capability, driver_version())
    if not ok:
        raise RuntimeError(f"lane SM partition unavailable: {reason}")
    total = props.multi_processor_count
    want = sm_granularity(props.major).round_up(sms)
    if not 0 < want < total:
        raise RuntimeError(
            f"lane SM partition of {sms} SMs out of range (1..{total - 1})"
        )

    cu_device = _check(drv.cuDeviceGet(index))
    full = _check(
        drv.cuDeviceGetDevResource(
            cu_device, drv.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
        )
    )
    groups, _nb, _rest = _check(drv.cuDevSmResourceSplitByCount(1, full, 0, want))
    group = groups[0]
    desc = _check(drv.cuDevResourceGenerateDesc([group], 1))
    green = _check(
        drv.cuGreenCtxCreate(
            desc, cu_device, drv.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM
        )
    )
    try:
        cu_stream = _check(
            drv.cuGreenCtxStreamCreate(
                green, drv.CUstream_flags.CU_STREAM_NON_BLOCKING, 0
            )
        )
    except RuntimeError:
        drv.cuGreenCtxDestroy(green)
        raise
    stream = torch.cuda.ExternalStream(
        int(cu_stream), device=torch.device("cuda", index)
    )
    got = int(group.sm.smCount)
    logger.info(
        "Lane SM partition on cuda:%d: %d of %d SMs (requested %d, cc %d.%d).",
        index,
        got,
        total,
        sms,
        *capability,
    )
    return SmPartition(
        sms=got,
        total_sms=total,
        stream=stream,
        _handles=(green, cu_stream),
    )
