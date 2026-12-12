# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from contextlib import contextmanager
from dataclasses import replace
from typing import Literal, cast

import regex as re
import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.config.kernel import Sm70Tp4PushPolicy
from vllm.distributed.device_communicators.all_reduce_utils import (
    CUSTOM_ALL_REDUCE_MAX_SIZES,
    gpu_p2p_access_check,
    gpu_p2p_access_check_fresh,
)
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.platforms.sm70_interconnect import (
    _InterconnectDecision,
    _select_interconnect,
    _tp4_nvml_ids,
)

try:
    ops.meta_size()
    custom_ar = True
except Exception:
    # For CPUs
    custom_ar = False

logger = init_logger(__name__)

_SM70_TP8_HIERARCHICAL_ELEMENTS = frozenset((4096, 8 * 4096))
_SM70_TP8_HIERARCHICAL_SCRATCH_BYTES = 4 * 8 * 4096 * torch.float16.itemsize
# Each source rank has a 320 KiB payload slot in each of the two IPC epochs.
# Match kSm70Tp4PushAllreduceMaxBytes in custom_all_reduce.cuh.
_SM70_TP4_PUSH_SLOT_BYTES = 320 * 1024
_SM70_TP4_PUSH_SMALL_BYTES = 80 * 1024
# The legacy PCIe generic AR path excludes this band outside FP16 capture.
_SM70_PEX_GENERIC_AR_MID_MAX_BYTES = 200 * 1024
# Small TP4 all-gathers admitted to the push mailbox: the Qwen4-35B-A3B MTP
# fc shard [rows, 4 HC streams, 512] FP16, and float32 (value, id) top-1
# pairs [rows, 2] from the vocab-parallel heads.
_SM70_TP4_PUSH_ALLGATHER_BYTES = frozenset(
    {rows * 4 * 512 * torch.float16.itemsize for rows in range(1, 33)}
    | {rows * 2 * torch.float32.itemsize for rows in range(1, 65)}
)


# Mirror kSm70Tp2PushAllreduceMaxBytes in custom_all_reduce.cuh. A kernel
# limit, not a batch policy: the 1-stage push moves one 16-byte vector per
# thread in at most 80 blocks of 512 threads (one signal slot per block), and
# larger messages take NCCL.
_SM70_TP2_PUSH_MAX_BYTES = 80 * 512 * 16


class CustomAllreducePeerBanks:
    """Custom all-reduce IPC banks in the communicator's release order.

    Every rank unmaps its peer's banks, the group meets once, and only then
    does each rank free its own (CudaCommunicator._release_peer_banks). Each
    bank is one list of per-rank pointers. A zero marks an unmapped rank in
    the hierarchical TP8 topology.
    """

    def __init__(self, banks: list[list[int]], rank: int, device: torch.device):
        self.banks = banks
        self.rank = rank
        self.device = device

    def unmap_peers(self) -> None:
        with torch.accelerator.device_index(self.device.index):
            for pointers in self.banks:
                for rank, pointer in enumerate(pointers):
                    if rank != self.rank and pointer:
                        ops.sm70_ring_close_mem_handle(pointer)

    def free_own(self) -> None:
        with torch.accelerator.device_index(self.device.index):
            for pointers in self.banks:
                CustomAllreduce.free_shared_buffer(pointers, rank=self.rank)


_EXPANDABLE_SEGMENTS_TRUE_PATTERN = re.compile(
    r"((?:^|,)\s*expandable_segments\s*:\s*)True(?=\s*(?:,|$))"
)


def _get_effective_allocator_conf() -> str:
    """Return the allocator config selected by PyTorch on CUDA.

    PyTorch 2.10 prefers the legacy CUDA-specific variable whenever it is
    present, even when its value is empty, and otherwise falls back to the
    unified accelerator variable.
    """
    if "PYTORCH_CUDA_ALLOC_CONF" in os.environ:
        return os.environ["PYTORCH_CUDA_ALLOC_CONF"]
    return os.environ.get("PYTORCH_ALLOC_CONF", "")


@contextmanager
def _disable_expandable_segments_for_cuda_ipc(active: bool, purpose: str | None = None):
    """Keep CUDA-IPC graph buffers on cudaMalloc-backed allocations.

    ``cudaIpcGetMemHandle`` cannot export CUDA VMM allocations created when
    ``expandable_segments:True`` is active through either supported allocator
    environment variable. Custom all-reduce exports graph buffers through that
    legacy IPC API, so disable expandable segments for the complete capture
    and registration window while preserving every other allocator option.

    While disabled, PyTorch's caching allocator also skips free blocks of
    existing expandable segments, so every allocation made inside this window
    is cudaMalloc-backed. Allocations made *before* the window are not.
    """
    allocator_conf = _get_effective_allocator_conf()
    disabled_conf, replacements = _EXPANDABLE_SEGMENTS_TRUE_PATTERN.subn(
        r"\1False", allocator_conf
    )
    should_disable = active and current_platform.is_cuda() and replacements > 0
    if should_disable:
        if purpose is None:
            logger.info_once(
                "Temporarily disabling expandable_segments during custom "
                "allreduce CUDA graph capture for CUDA IPC compatibility."
            )
        else:
            logger.info_once(
                "Temporarily disabling expandable_segments during %s for CUDA "
                "IPC compatibility.",
                purpose,
            )
        torch.cuda.memory._set_allocator_settings(disabled_conf)
    try:
        yield
    finally:
        if should_disable:
            torch.cuda.memory._set_allocator_settings(allocator_conf)


# CUDA driver enums (cuda.h): CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE
# and CU_STREAM_CAPTURE_MODE_RELAXED.
_CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE = 10
_CU_STREAM_CAPTURE_MODE_RELAXED = 2


class _LegacyCudaIpcProbe:
    """ctypes binding of ``cuPointerGetAttribute`` for the IPC capability bit.

    Answers whether ``cudaIpcGetMemHandle`` can export the allocation behind a
    device pointer (False for CUDA VMM / expandable-segment memory). The query
    is a host-side metadata lookup; it is still bracketed by a relaxed
    thread capture mode, as PyTorch does for its own calls during capture.
    """

    def __init__(self, library: str = "libcuda.so.1") -> None:
        import ctypes

        self._ctypes = ctypes
        lib = ctypes.CDLL(library)
        self._get_attribute = lib.cuPointerGetAttribute
        self._get_attribute.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_ulonglong,
        ]
        self._get_attribute.restype = ctypes.c_int
        self._exchange_mode = lib.cuThreadExchangeStreamCaptureMode
        self._exchange_mode.argtypes = [ctypes.POINTER(ctypes.c_int)]
        self._exchange_mode.restype = ctypes.c_int

    def is_capable(self, ptr: int) -> bool | None:
        """True/False from the driver, None when the query itself failed."""
        ctypes = self._ctypes
        # Zero-filled 8 bytes: correct whether the driver writes a 1-byte
        # bool or a 4-byte int for this boolean attribute.
        value = ctypes.c_ulonglong(0)
        mode = ctypes.c_int(_CU_STREAM_CAPTURE_MODE_RELAXED)
        if self._exchange_mode(ctypes.byref(mode)) != 0:
            return None
        try:
            status = self._get_attribute(
                ctypes.byref(value),
                _CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE,
                ptr,
            )
        finally:
            self._exchange_mode(ctypes.byref(mode))
        if status != 0:
            return None
        return value.value != 0


_LEGACY_CUDA_IPC_PROBE: _LegacyCudaIpcProbe | None = None
_LEGACY_CUDA_IPC_PROBE_FAILED = False


def _is_legacy_cuda_ipc_capable(ptr: int) -> bool | None:
    """Whether ``cudaIpcGetMemHandle`` can export ``ptr``; None if unknown."""
    global _LEGACY_CUDA_IPC_PROBE, _LEGACY_CUDA_IPC_PROBE_FAILED
    if _LEGACY_CUDA_IPC_PROBE is None and not _LEGACY_CUDA_IPC_PROBE_FAILED:
        try:
            _LEGACY_CUDA_IPC_PROBE = _LegacyCudaIpcProbe()
        except (OSError, AttributeError) as exc:
            _LEGACY_CUDA_IPC_PROBE_FAILED = True
            logger.warning(
                "SM70 VMM-safe custom all-reduce cannot query CUDA IPC "
                "capability (%s); every captured custom all-reduce input "
                "will be copied or staged.",
                exc,
            )
    if _LEGACY_CUDA_IPC_PROBE is None:
        return None
    return _LEGACY_CUDA_IPC_PROBE.is_capable(ptr)


def _sm70_car_vmm_safe_enabled() -> bool:
    return bool(envs.VLLM_SM70_CAR_VMM_SAFE) and current_platform.is_cuda()


@contextmanager
def sm70_custom_ar_ipc_safe_allocation():
    """Opt-in: allocate persistent custom all-reduce inputs outside VMM memory.

    Some layers keep resident output buffers, allocated at load time, that are
    later passed unchanged to a captured custom all-reduce (for example the
    SM70 MoE ``all_reduce_sum2`` routed output). Under
    ``expandable_segments:True`` those buffers live in CUDA VMM memory, which
    the graph-buffer registration cannot export. With
    ``VLLM_SM70_CAR_VMM_SAFE=1`` (and ``VLLM_SM70_CAR_VMM_SAFE_PREALLOC``
    left at 1) allocations made in this context use cudaMalloc segments, so
    capture needs no per-call copy. Otherwise this is a no-op.
    """
    active = (
        _sm70_car_vmm_safe_enabled()
        and bool(envs.VLLM_SM70_CAR_VMM_SAFE_PREALLOC)
        # A capture window already holds the allocator toggle; nesting would
        # restore expandable segments before that window ends.
        and not torch.cuda.is_current_stream_capturing()
    )
    with _disable_expandable_segments_for_cuda_ipc(
        active, purpose="persistent custom all-reduce input allocation"
    ):
        yield


def _sm70_tp8_hierarchical_peer_ranks(rank: int) -> tuple[int, ...]:
    """Return the four-rank clique and its direct cross-clique peer."""
    if not 0 <= rank < 8:
        raise ValueError(f"SM70 TP8 hierarchical rank must be in [0, 8), got {rank}")
    clique_base = 0 if rank < 4 else 4
    pair_rank = rank + 4 if rank < 4 else rank - 4
    return (*range(clique_base, clique_base + 4), pair_rank)


def _can_p2p(
    rank: int,
    world_size: int,
    device_indices: list[int] | None = None,
    *,
    driver_only: bool = False,
) -> bool:
    # TP rank is not necessarily the CUDA ordinal (subgroups/reordered devices).
    indices = list(range(world_size)) if device_indices is None else device_indices
    results = []
    for peer in range(world_size):
        if peer == rank:
            continue
        if driver_only or envs.VLLM_SKIP_P2P_CHECK:
            results.append(
                torch.cuda.can_device_access_peer(indices[rank], indices[peer])
            )
        else:
            results.append(gpu_p2p_access_check(indices[rank], indices[peer]))
    return all(results)


def _sm70_hc_ll_requested() -> bool:
    if (
        not envs.VLLM_SM70_NVLINK_HC
        or envs.VLLM_BATCH_INVARIANT
        or envs.VLLM_SM70_QWEN4_EXP_ONLINE_QPN8
    ):
        return False
    from vllm.config import get_current_vllm_config_or_none
    from vllm.model_executor.models.config import sm70_flash_next_batch_qualified
    from vllm.revolta_profiles.qwen_qsa import _is_sm70_qwen38_decode_compile_contract

    config = get_current_vllm_config_or_none()
    if config is None:
        return False
    parallel = config.parallel_config
    return (
        config.use_v2_model_runner
        and (
            not config.scheduler_config.async_scheduling
            or config.kernel_config.sm70_hc_ll_async is True
        )
        and parallel.pipeline_parallel_size == 1
        and _is_sm70_qwen38_decode_compile_contract(
            config.model_config, config.speculative_config, parallel
        )
        and sm70_flash_next_batch_qualified(config)
    )


def _resolve_interconnect(
    group: ProcessGroup,
    rank: int,
    world_size: int,
    capability: DeviceCapability | None,
    physical_device_ids: list[int],
    device_ids: list[int],
    disable_custom_all_reduce: bool = False,
) -> _InterconnectDecision:
    """Confirm topology and P2P on the CPU group, before any native/IPC init.

    All ranks enter the same collectives even when their local NVML/driver
    checks disagree or fail. No PEX probe reads or writes the persistent cache.
    """
    try:
        # Map only the NVML query. P2P admission below needs CUDA ordinals.
        topology_ids = physical_device_ids
        if (
            world_size == 4
            and capability == DeviceCapability(7, 0)
            and not disable_custom_all_reduce
            and envs.VLLM_SM70_INTERCONNECT == "auto"
        ):
            topology_ids = _tp4_nvml_ids(physical_device_ids, visible_ids=device_ids)
        candidate = _select_interconnect(
            world_size, capability, topology_ids, disable_custom_all_reduce
        )
    except ValueError as error:
        # Join the policy collective before reporting a typo. One rank with
        # bad configuration must not leave its peers waiting in a collective.
        candidate = _InterconnectDecision("invalid", source="env", reason=str(error))
    except Exception as error:
        candidate = _InterconnectDecision(
            "no_p2p", reason=f"topology query failed: {type(error).__name__}"
        )
    pex = candidate.mode in ("pex_p2p", "tp2_pex_p2p")
    if not pex and candidate.mode not in ("no_p2p", "tp8_hierarchical"):
        candidate = replace(
            candidate,
            p2p="driver" if envs.VLLM_SKIP_P2P_CHECK else "cached IPC",
        )
    candidates = [candidate] * world_size
    dist.all_gather_object(candidates, candidate, group=group)
    # Compare dispatch limits as well as mode: different graph/size admission
    # can hang a collective just as a different enabled/disabled decision can.
    signatures = {
        (
            value.mode,
            value.fully_connected,
            value.max_bytes,
            value.graph_only,
            value.p2p,
        )
        for value in candidates
    }
    if len(signatures) != 1:
        return _InterconnectDecision(
            "no_p2p",
            source="group consensus",
            nvml="per-rank disagreement",
            reason="rank policy mismatch; entire group uses NCCL",
        )
    if candidate.mode == "invalid":
        raise ValueError(candidates[0].reason)
    if candidate.mode == "no_p2p":
        return candidate
    try:
        indices = [device_ids.index(physical_id) for physical_id in physical_device_ids]
        if candidate.mode == "tp8_hierarchical":
            peers = _sm70_tp8_hierarchical_peer_ranks(rank)
            local_ok = all(
                torch.cuda.can_device_access_peer(indices[rank], indices[peer])
                for peer in peers
                if peer != rank
            )
        else:
            local_ok = current_platform.is_rocm() or _can_p2p(
                rank,
                world_size,
                indices,
                driver_only=pex,
            )
    except Exception as error:
        local_ok = False
        logger.warning("GPU P2P check failed: %s", type(error).__name__)
    statuses = [None] * world_size
    dist.all_gather_object(statuses, local_ok, group=group)
    p2p = "driver all peers" if envs.VLLM_SKIP_P2P_CHECK else "cached IPC all peers"
    if pex or candidate.mode == "tp8_hierarchical":
        p2p = "driver all required peers"
    if not all(value is True for value in statuses):
        return replace(
            candidate,
            mode="no_p2p",
            fully_connected=False,
            p2p=p2p + "=failed",
            reason="P2P unavailable on at least one rank; entire group uses NCCL",
        )
    if pex:
        fresh_ok = None
        if rank == 0:
            from vllm.distributed.utils import get_cpu_distributed_timeout_or_none

            # The other ranks wait in the CPU group meanwhile, which was
            # created with this timeout: the probe gives up well within it.
            cpu_timeout = get_cpu_distributed_timeout_or_none()
            probe_s = 60.0
            if cpu_timeout is not None:
                probe_s = min(probe_s, cpu_timeout.total_seconds() / 2)
            try:
                fresh_ok = gpu_p2p_access_check_fresh(indices, timeout_s=probe_s)
            except Exception as error:
                fresh_ok = False
                logger.warning("Fresh PEX P2P check failed: %s", type(error).__name__)
        fresh_results = [None] * world_size
        dist.all_gather_object(fresh_results, fresh_ok, group=group)
        p2p = "driver all peers=passed; fresh IPC all directed peers"
        if fresh_results[0] is not True:
            return replace(
                candidate,
                mode="no_p2p",
                fully_connected=False,
                p2p=p2p + "=failed",
                reason="fresh IPC failed; entire group uses NCCL",
            )
    return replace(
        candidate,
        p2p=p2p + "=passed",
        hc_ll_requested=(
            candidate.mode == "nvlink"
            and world_size == 4
            and capability == DeviceCapability(7, 0)
            and current_platform.is_cuda()
            and _sm70_hc_ll_requested()
        ),
    )


def get_sm70_interconnect_mode(
    communicator: "CustomAllreduce | None",
) -> Literal["pex_p2p", "nvlink", "no_p2p"]:
    """W9 profile hook: query only after the TP communicator was initialized.

    Before init (None), after a group fallback, or when custom AR is disabled,
    return no_p2p. Only pex_p2p/nvlink permit custom-AR-dependent defaults.
    This function never probes CUDA or consults an unconfirmed topology guess.
    """
    if communicator is not None and not communicator.disabled:
        if communicator.interconnect_mode == "pex_p2p":
            return "pex_p2p"
        if communicator.interconnect_mode == "nvlink":
            return "nvlink"
    return "no_p2p"


def is_weak_contiguous(inp: torch.Tensor):
    return inp.is_contiguous() or (
        inp.storage().nbytes() - inp.storage_offset() * inp.element_size()
        == inp.numel() * inp.element_size()
    )


class CustomAllreduce:
    _SUPPORTED_WORLD_SIZES = [2, 4, 6, 8]
    # Opt-in VLLM_SM70_CAR_VMM_SAFE state; class defaults keep instances made
    # without __init__ (tests) on the unchanged path.
    _vmm_safe = False
    _vmm_safe_copies = 0
    _vmm_safe_fallbacks = 0
    # SM70 PCIe-switch TP4 mode; class defaults keep instances made without
    # __init__ (tests) on the upstream path.
    interconnect_mode = "no_p2p"
    sm70_pcie_switch = False
    sm70_pcie_switch_max_bytes = 0
    sm70_pcie_switch_graph_only = False
    sm70_nvlink_tp4 = False
    sm70_tp4_push_policy: Sm70Tp4PushPolicy | None = None
    # TP2 push buffers; None keeps instances made without __init__ (tests) on
    # the ordinary route.
    tp2_push_buffer_ptrs: list[int] | None = None
    sm70_hc_ll_requested = False
    _peer_banks: CustomAllreducePeerBanks | None = None

    # max_size: max supported allreduce size
    def __init__(
        self,
        group: ProcessGroup,
        device: int | str | torch.device,
        max_size=8192 * 1024,
        symm_mem_enabled=False,
        long_prefill_fusion_enabled=False,
        disable_custom_all_reduce=False,
    ) -> None:
        """
        Args:
            group: the process group to work on. If None, it will use the
                default process group.
            device: the device to bind the CustomAllreduce to. If None,
                it will be bound to f"cuda:{local_rank}".
        It is the caller's responsibility to make sure each communicator
        is bind to a unique device, and all communicators in this group
        are in the same node.
        """
        self._IS_CAPTURING = False
        self.disabled = True
        self._vmm_safe = _sm70_car_vmm_safe_enabled()
        self.long_prefill_output_ptrs: list[int] | None = None
        self.tp2_push_buffer_ptrs: list[int] | None = None
        self.sm70_tp4_push_buffer_ptrs: list[int] | None = None
        self.sm70_dcp2_pex_enabled = False
        self.sm70_tp8_hierarchical_push_buffer_ptrs: list[int] | None = None

        if not custom_ar:
            # disable because of missing custom allreduce library
            # e.g. in a non-GPU environment
            logger.info(
                "Custom allreduce is disabled because "
                "of missing custom allreduce library"
            )
            return

        self.group = group

        assert dist.get_backend(group) != dist.Backend.NCCL, (
            "CustomAllreduce should be attached to a non-NCCL group."
        )

        if not all(in_the_same_node_as(group, source_rank=0)):
            # No need to initialize custom allreduce for multi-node case.
            logger.warning(
                "Custom allreduce is disabled because this process group"
                " spans across nodes."
            )
            return

        rank = dist.get_rank(group=self.group)
        self.rank = rank
        world_size = dist.get_world_size(group=self.group)
        if world_size == 1:
            # No need to initialize custom allreduce for single GPU case.
            return

        if world_size not in CustomAllreduce._SUPPORTED_WORLD_SIZES:
            logger.warning(
                "Custom allreduce is disabled due to an unsupported world"
                " size: %d. Supported world sizes: %s. To silence this "
                "warning, specify disable_custom_all_reduce=True explicitly.",
                world_size,
                str(CustomAllreduce._SUPPORTED_WORLD_SIZES),
            )
            return

        if isinstance(device, int):
            device = torch.device(f"cuda:{device}")
        elif isinstance(device, str):
            device = torch.device(device)
        # now `device` is a `torch.device` object
        assert isinstance(device, torch.device)
        self.device = device
        device_capability = current_platform.get_device_capability()
        if (
            current_platform.is_cuda()
            and symm_mem_enabled
            and not long_prefill_fusion_enabled
            and device_capability is not None
        ):
            device_capability_str = device_capability.as_version_str()
            if device_capability_str in CUSTOM_ALL_REDUCE_MAX_SIZES:
                max_size = min(
                    CUSTOM_ALL_REDUCE_MAX_SIZES[device_capability_str][world_size],
                    max_size,
                )
        cuda_visible_devices = envs.CUDA_VISIBLE_DEVICES
        if cuda_visible_devices:
            device_ids = [
                current_platform.device_id_to_physical_device_id(index)
                for index in range(len(cuda_visible_devices.split(",")))
            ]
        else:
            device_ids = list(range(current_platform.device_count()))

        physical_device_id = device_ids[device.index]
        tensor = torch.tensor([physical_device_id], dtype=torch.int, device="cpu")
        gather_list = [
            torch.tensor([0], dtype=torch.int, device="cpu") for _ in range(world_size)
        ]
        dist.all_gather(gather_list, tensor, group=self.group)
        physical_device_ids = [t.item() for t in gather_list]

        assert current_platform.is_cuda_alike()
        decision = _resolve_interconnect(
            self.group,
            rank,
            world_size,
            device_capability,
            physical_device_ids,
            device_ids,
            disable_custom_all_reduce,
        )
        self.interconnect_mode = decision.mode
        self.sm70_hc_ll_requested = decision.hc_ll_requested
        logger.info(
            "SM70 interconnect=%s source=%s; NVML: %s; P2P: %s; %s",
            decision.mode,
            decision.source,
            decision.nvml,
            decision.p2p,
            decision.reason or "group consensus passed",
        )
        if decision.mode == "no_p2p":
            return
        fully_connected = decision.fully_connected
        self.sm70_pcie_switch = decision.mode == "pex_p2p"
        tp2_pex = decision.mode == "tp2_pex_p2p"
        if self.sm70_pcie_switch or tp2_pex:
            self.sm70_pcie_switch_max_bytes = decision.max_bytes
            self.sm70_pcie_switch_graph_only = decision.graph_only
            logger.info(
                "SM70 PCIe-switch custom allreduce enabled for TP%d "
                "(payload <= %d bytes, graph capture only: %s).",
                world_size,
                self.sm70_pcie_switch_max_bytes,
                self.sm70_pcie_switch_graph_only,
            )
        # The same condition that allocates and registers the SM70 TP4 push
        # buffers below, so the sum2 push sizes really have a push kernel.
        self.sm70_nvlink_tp4 = (
            decision.mode == "nvlink"
            and world_size == 4
            and device_capability is not None
            and device_capability.major == 7
            and device_capability.minor == 0
        )
        tp8_hierarchical = decision.mode == "tp8_hierarchical"
        hierarchical_peer_ranks = (
            _sm70_tp8_hierarchical_peer_ranks(rank) if tp8_hierarchical else None
        )

        self.disabled = False
        # Buffers memory are owned by this Python class and passed to C++.
        # Metadata composes of two parts: metadata for synchronization and a
        # temporary buffer for storing intermediate allreduce results.
        meta_scratch_size = max(
            max_size,
            _SM70_TP8_HIERARCHICAL_SCRATCH_BYTES if tp8_hierarchical else 0,
        )
        self.meta_ptrs = self.create_shared_buffer(
            ops.meta_size() + meta_scratch_size,
            group=group,
            uncached=True,
            peer_ranks=set(hierarchical_peer_ranks)
            if hierarchical_peer_ranks is not None
            else None,
        )
        # This is a pre-registered IPC buffer. In eager mode, input tensors
        # are first copied into this buffer before allreduce is performed
        self.buffer_ptrs = self.create_shared_buffer(
            max_size,
            group=group,
            peer_ranks=set(hierarchical_peer_ranks)
            if hierarchical_peer_ranks is not None
            else None,
        )
        # This is a buffer for storing the tuples of pointers pointing to
        # IPC buffers from all ranks. Each registered tuple has size of
        # 8*world_size bytes where world_size is at most 8. Allocating 8MB
        # is enough for 131072 such tuples. The largest model I've seen only
        # needs less than 10000 of registered tuples.
        self.rank_data = torch.empty(
            8 * 1024 * 1024, dtype=torch.uint8, device=self.device
        )
        self.max_size = max_size
        # Provisioning the long-prefill fusion buffers must not widen ordinary
        # custom-AR dispatch beyond its established 8-MiB policy. The fused
        # predicate below uses the full allocation capacity explicitly.
        self.dispatch_max_size = (
            min(max_size, 8192 * 1024) if long_prefill_fusion_enabled else max_size
        )
        self.rank = rank
        self.world_size = world_size
        self.fully_connected = fully_connected
        self.tp8_hierarchical = tp8_hierarchical
        # The native PCIe mode supplies the fully-connected peer pointers.
        # The TP2 push-only dispatch policy lives in Python.
        native_mode = "pex_p2p" if tp2_pex else decision.mode
        self._ptr = ops.init_custom_ar(
            self.meta_ptrs, self.rank_data, rank, native_mode
        )
        ops.register_buffer(self._ptr, self.buffer_ptrs)
        if long_prefill_fusion_enabled:
            self.long_prefill_output_ptrs = self.create_shared_buffer(
                max_size,
                group=group,
            )
            ops.register_buffer(self._ptr, self.long_prefill_output_ptrs)
        if (
            envs.VLLM_SM70_TP4_PUSH_ALLREDUCE
            and not disable_custom_all_reduce
            and world_size == 2
            and fully_connected
            and current_platform.is_cuda()
            and device_capability is not None
            and device_capability.major == 7
            and device_capability.minor == 0
        ):
            self.tp2_push_buffer_ptrs = self.create_shared_buffer(
                ops.sm70_tp2_push_allreduce_buffer_size(),
                group=group,
            )
            ops.register_sm70_tp2_push_allreduce_buffer(
                self._ptr, self.tp2_push_buffer_ptrs
            )
            logger.info(
                "SM70 TP2 1-stage push all-reduce enabled for captured FP16 "
                "payloads through %d KiB.",
                _SM70_TP2_PUSH_MAX_BYTES // 1024,
            )
        sm70_tp4_group = (
            world_size == 4
            and fully_connected
            and current_platform.is_cuda()
            and device_capability is not None
            and device_capability.major == 7
            and device_capability.minor == 0
        )
        policy = None
        if sm70_tp4_group:
            from vllm.config import get_current_vllm_config_or_none

            config = get_current_vllm_config_or_none()
            if envs.VLLM_SM70_TP4_PUSH_ALLREDUCE:
                model = None if config is None else config.model_config
                policy = Sm70Tp4PushPolicy.resolve(
                    None if config is None else config.kernel_config,
                    decision.mode,
                    None if model is None else model.get_hidden_size(),
                )
            # Every rank must route each captured payload the same way, or the
            # collective hangs; the interconnect consensus above does not see
            # the push switch and limits. Every rank of the group takes part,
            # including a rank with push turned off.
            policies: list[Sm70Tp4PushPolicy | None] = [None] * world_size
            dist.all_gather_object(policies, policy, group=group)
            if any(other != policy for other in policies):
                raise RuntimeError(
                    "SM70 TP4 push all-reduce settings differ across ranks: "
                    f"{policies}. Give every rank the same kernel config and "
                    "VLLM_SM70_* environment."
                )
        if policy is not None:
            self.sm70_tp4_push_policy = policy
            push_buffer_size = ops.sm70_tp4_push_allreduce_buffer_size()
            if (
                self.sm70_pcie_switch
                and envs.VLLM_SM70_DCP2_P2P
                and config is not None
                and config.parallel_config.dcp_comm_backend == "a2a"
            ):
                push_buffer_size += ops.sm70_dcp2_p2p_buffer_size()
                self.sm70_dcp2_pex_enabled = True
            self.sm70_tp4_push_buffer_ptrs = self.create_shared_buffer(
                push_buffer_size,
                group=group,
            )
            ops.register_sm70_tp4_push_allreduce_buffer(
                self._ptr, self.sm70_tp4_push_buffer_ptrs
            )
            logger.info(
                "SM70 TP4 push all-reduce enabled for captured FP16 payloads "
                "(ordinary cap: %d bytes, sum2 cap: %d bytes).",
                policy.max_bytes,
                policy.sum2_max_bytes,
            )
        if tp8_hierarchical and envs.VLLM_SM70_TP8_HIERARCHICAL_PUSH_AR:
            assert hierarchical_peer_ranks is not None
            push_buffer_size = ops.sm70_tp8_hierarchical_push_allreduce_buffer_size()
            self.sm70_tp8_hierarchical_push_buffer_ptrs = self.create_shared_buffer(
                push_buffer_size,
                group=group,
                peer_ranks=set(hierarchical_peer_ranks),
            )
            ops.register_sm70_tp8_hierarchical_push_allreduce_buffer(
                self._ptr, self.sm70_tp8_hierarchical_push_buffer_ptrs
            )
            logger.info(
                "SM70 TP8 hierarchical push all-reduce enabled for exact "
                "FP16 8-KiB and 64-KiB CUDA-Graph payloads."
            )

    @contextmanager
    def capture(self):
        """
        The main responsibility of this context manager is the
        `register_graph_buffers` call at the end of the context.
        It records all the buffer addresses used in the CUDA graph.
        """
        export_inputs = self.interconnect_mode != "tp2_pex_p2p"
        with _disable_expandable_segments_for_cuda_ipc(
            export_inputs and not self.disabled
        ):
            self._IS_CAPTURING = True
            try:
                yield
            finally:
                self._IS_CAPTURING = False
            # Register only after successful capture. On failure a peer can
            # still be inside CUDA work: a CPU collective here hides the error
            # and prevents the executor from terminating the failed worker.
            if export_inputs and not self.disabled:
                self.register_graph_buffers()

    def register_graph_buffers(self):
        if self._vmm_safe:
            # Logged before the IPC export so the counts survive its failure.
            logger.info(
                "SM70 VMM-safe custom all-reduce: %d captured input(s) were "
                "not legacy-CUDA-IPC exportable and were copied; %d used the "
                "staging/NCCL fallback.",
                self._vmm_safe_copies,
                self._vmm_safe_fallbacks,
            )
            self._vmm_safe_copies = 0
            self._vmm_safe_fallbacks = 0
        handle, offset = ops.get_graph_buffer_ipc_meta(self._ptr)
        logger.info("Registering %d cuda graph addresses", len(offset))
        # We cannot directly use `dist.all_gather_object` here
        # because it is incompatible with `gloo` backend under inference mode.
        # see https://github.com/pytorch/pytorch/issues/126032 for details.
        all_data: list[list[list[int] | None]]
        all_data = [[None, None] for _ in range(dist.get_world_size(group=self.group))]
        all_data[self.rank] = [handle, offset]
        ranks = sorted(dist.get_process_group_ranks(group=self.group))
        for i, rank in enumerate(ranks):
            dist.broadcast_object_list(
                all_data[i], src=rank, group=self.group, device="cpu"
            )
        # Unpack list of tuples to tuple of lists.
        handles = cast(list[list[int]], [d[0] for d in all_data])
        offsets = cast(list[list[int]], [d[1] for d in all_data])
        ops.register_graph_buffers(self._ptr, handles, offsets)

    def _vmm_safe_graph_input(self, inp: torch.Tensor) -> torch.Tensor | None:
        """Return a tensor with ``inp``'s values that the graph-buffer
        registration can export through ``cudaIpcGetMemHandle``.

        Used only for ``VLLM_SM70_CAR_VMM_SAFE`` while a CUDA graph is being
        captured. The native op records every captured input pointer for
        ``get_graph_buffer_ipc_meta`` (even when the push kernel never reads a
        peer's copy), so a VMM-backed input such as a resident buffer
        allocated before capture would fail there. Inside ``capture()`` the
        allocator toggle is active, so a fresh copy is cudaMalloc-backed; it
        keeps the original strides, hence the native op's flat element order.
        ``None`` means no exportable copy was produced and the caller must use
        its exportable fallback.
        """
        if _is_legacy_cuda_ipc_capable(inp.data_ptr()):
            return inp
        copy = torch.empty_like(inp)
        copy.copy_(inp)
        self._vmm_safe_copies += 1
        if _is_legacy_cuda_ipc_capable(copy.data_ptr()):
            return copy
        self._vmm_safe_copies -= 1
        self._vmm_safe_fallbacks += 1
        return None

    def _tp2_push_ar_active(self, inp: torch.Tensor) -> bool:
        """Whether the captured TP2 push kernel handles ``inp``.

        Mirrors the dispatch condition in CustomAllreduce::allreduce; the push
        kernel never reads a registered peer pointer, so no staging copy is
        needed.
        """
        nbytes = inp.numel() * inp.element_size()
        return bool(
            self.tp2_push_buffer_ptrs is not None
            and envs.VLLM_CUSTOM_ALLREDUCE_ALGO is None
            and inp.dtype == torch.float16
            and 0 < nbytes <= _SM70_TP2_PUSH_MAX_BYTES
            and nbytes % 16 == 0
        )

    def _sm70_tp4_push_min_blocks(
        self, inp: torch.Tensor, *, sum2: bool = False
    ) -> int:
        """Return zero for pull/NCCL, or the minimum grid requested of CUDA."""
        policy = self.sm70_tp4_push_policy
        if (
            policy is None
            or not (self.sm70_pcie_switch or self.sm70_nvlink_tp4)
            or self.world_size != 4
            or not self.fully_connected
            or self.sm70_tp4_push_buffer_ptrs is None
            or inp.dtype != torch.float16
            or not self._IS_CAPTURING
            or not torch.cuda.is_current_stream_capturing()
        ):
            return 0
        nbytes = inp.nbytes
        cap = policy.sum2_max_bytes if sum2 else policy.max_bytes
        if (
            not 0 < nbytes <= _SM70_TP4_PUSH_SLOT_BYTES
            or (cap and nbytes > cap)
            or nbytes % 16
            or inp.data_ptr() % 16
            or not is_weak_contiguous(inp)
        ):
            return 0

        small = nbytes <= _SM70_TP4_PUSH_SMALL_BYTES
        if not sum2:
            if small and policy.small_messages:
                return 1
            if not small:
                return int(policy.concurrency)

        # The legacy switches address model rows, so a different model's
        # tensor with the same byte count does not inherit the override.
        hidden = policy.hidden_size
        rows = (
            inp.shape[0]
            if inp.ndim >= 2 and inp.numel() == inp.shape[0] * (hidden or 0)
            else 0
        )
        qfn = hidden == 2560
        qwen4 = hidden == 2048
        if sum2 and rows == 1 and (qfn or qwen4):
            return int(policy.sum2_m1)
        if qfn and rows == 5:
            return int(policy.mtp5)
        if not sum2 and (
            nbytes == _SM70_TP4_PUSH_SMALL_BYTES
            or (qfn and rows == 1)
            or (qwen4 and rows in (1, 2))
        ):
            return 1
        qfn_batch = qfn and rows in (2, 4, 8, 16)
        qwen4_batch = qwen4 and rows > 1 and small
        if qfn_batch or qwen4_batch:
            if not policy.batch or (qfn and rows == 2 and not policy.batch_fastpath):
                return 0
            if qfn_batch and rows != 16:
                return max(1, policy.batch_blocks)
            return 1
        return int(sum2)

    def should_custom_ar(self, inp: torch.Tensor):
        if self.disabled:
            return False
        inp_size = inp.numel() * inp.element_size()
        if self.interconnect_mode == "tp2_pex_p2p":
            return (
                self._IS_CAPTURING
                and torch.cuda.is_current_stream_capturing()
                and (
                    not self.sm70_pcie_switch_max_bytes
                    or inp_size <= self.sm70_pcie_switch_max_bytes
                )
                and self._tp2_push_ar_active(inp)
                and is_weak_contiguous(inp)
            )
        if self.sm70_pcie_switch:
            if (
                self.sm70_pcie_switch_max_bytes
                and inp_size > self.sm70_pcie_switch_max_bytes
            ):
                return False
            captured = torch.cuda.is_current_stream_capturing()
            if self.sm70_pcie_switch_graph_only and not captured:
                return False
            policy = self.sm70_tp4_push_policy
            if captured and inp.dtype == torch.float16:
                if (
                    policy is not None
                    and policy.max_bytes
                    and inp_size > policy.max_bytes
                ):
                    return False
                if (
                    policy is not None
                    and _SM70_TP4_PUSH_SMALL_BYTES
                    < inp_size
                    <= _SM70_TP4_PUSH_SLOT_BYTES
                ):
                    return bool(self._sm70_tp4_push_min_blocks(inp))
            if (
                _SM70_TP4_PUSH_SMALL_BYTES
                < inp_size
                <= _SM70_PEX_GENERIC_AR_MID_MAX_BYTES
            ):
                return False
        if inp.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            return False
        # custom allreduce requires input byte size to be multiples of 16
        if inp_size % 16 != 0:
            return False
        if not is_weak_contiguous(inp):
            return False
        if self.tp8_hierarchical:
            return (
                inp.dtype == torch.float16
                and inp.numel() in _SM70_TP8_HIERARCHICAL_ELEMENTS
            )
        # for 4 or more non NVLink-capable GPUs, custom allreduce provides
        # little performance improvement over NCCL.
        if self.world_size == 2 or self.fully_connected:
            return inp_size < self.dispatch_max_size
        return False

    def all_reduce(
        self, inp: torch.Tensor, *, out: torch.Tensor = None, registered: bool = False
    ):
        """Performs an out-of-place all reduce.

        If registered is True, this assumes inp's pointer is already
        IPC-registered. Otherwise, inp is first copied into a pre-registered
        buffer.
        """
        if out is None:
            out = torch.empty_like(inp)
        push_min_blocks = self._sm70_tp4_push_min_blocks(inp)
        if registered:
            ops.all_reduce(self._ptr, inp, out, 0, 0, push_min_blocks)
        else:
            ops.all_reduce(
                self._ptr,
                inp,
                out,
                self.buffer_ptrs[self.rank],
                self.max_size,
                push_min_blocks,
            )
        return out

    def all_reduce_sum2(
        self,
        inp_a: torch.Tensor,
        inp_b: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if out is None:
            out = torch.empty_like(inp_a)
        push_min_blocks = self._sm70_tp4_push_min_blocks(inp_a, sum2=True)
        ops.all_reduce_sum2(self._ptr, inp_a, inp_b, out, push_min_blocks)
        return out

    def _can_sm70_tp4_push_allgather(self, inp: torch.Tensor) -> bool:
        return (
            not self.disabled
            and self.world_size == 4
            and self.sm70_tp4_push_buffer_ptrs is not None
            and 0 < inp.nbytes <= 320 * 1024
            and torch.cuda.is_current_stream_capturing()
        )

    def can_sm70_tp4_small_push_allgather(self, inp: torch.Tensor) -> bool:
        return (
            (
                inp.nbytes in _SM70_TP4_PUSH_ALLGATHER_BYTES
                or inp.ndim == 3
                and inp.shape[1:] == (4, 512)
                and 33 <= inp.shape[0] <= 64
                and inp.dtype == torch.float16
                # Flash-Next MTP fc shard; 64 rows fill the 320 KiB mailbox.
                or inp.ndim == 3
                and inp.shape[1:] == (4, 640)
                and 1 <= inp.shape[0] <= 64
                and inp.dtype == torch.float16
            )
            and inp.dtype in (torch.float16, torch.float32)
            and self._can_sm70_tp4_push_allgather(inp)
        )

    def try_sm70_tp4_push_allgather(self, inp: torch.Tensor) -> torch.Tensor | None:
        if not self._can_sm70_tp4_push_allgather(inp):
            return None
        return self._sm70_tp4_push_allgather(inp)

    def try_sm70_dflash2_context_gather(self, inp: torch.Tensor) -> torch.Tensor | None:
        """Gather Qwen4 draft FC columns before context graph replay."""
        if (
            self.disabled
            or not self.sm70_nvlink_tp4
            or self.sm70_tp4_push_buffer_ptrs is None
            or inp.ndim != 2
            or inp.shape[1] != 512
            or not 1 <= inp.shape[0] <= 256
            or inp.dtype != torch.float16
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        shards = self._sm70_tp4_push_allgather(inp.contiguous())
        return shards.transpose(0, 1).reshape(inp.shape[0], 2048)

    def _sm70_tp4_push_allgather(self, inp: torch.Tensor) -> torch.Tensor:
        out = torch.empty((4, *inp.shape), dtype=inp.dtype, device=inp.device)
        ops.sm70_tp4_push_allgather(
            self._ptr, inp.view(torch.uint8), out.view(torch.uint8)
        )
        return out

    def try_sm70_qsa_shard_merge(self, packed: torch.Tensor, out: torch.Tensor) -> bool:
        if not self._can_sm70_tp4_push_allgather(packed):
            return False
        ops.sm70_qsa_shard_merge(packed, out, self._ptr)
        return True

    def try_sm70_push_allreduce_hc_combine_norm(
        self,
        partial: torch.Tensor,
        secondary: torch.Tensor | None,
        residual: torch.Tensor,
        injection: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Reduce a Qwen4-35B-A3B block partial and apply the HC combine+norm.

        Uses the captured TP4 push protocol, one CTA per 2048-wide row.
        Returns None when the shape or context is not admitted.
        """
        rows = partial.shape[0]
        if not (
            not self.disabled
            and self.world_size == 4
            and self.fully_connected
            and self.sm70_tp4_push_buffer_ptrs is not None
            and torch.cuda.is_current_stream_capturing()
            and partial.dtype == torch.float16
            and partial.ndim == 2
            and 1 <= rows <= 64
            and partial.shape[1] == 2048
            and residual.shape == (rows, 4 * 2048)
            and residual.dtype == torch.float16
            and injection.shape == (rows, 4)
            and injection.dtype == torch.float16
            and weight.dtype == torch.float16
            and weight.is_contiguous()
            and weight.numel() in (2048, 4 * 2048)
            and ops.supports_sm70_push_allreduce_hc_combine_norm()
        ):
            return None
        residual = residual.contiguous()
        hidden = torch.empty_like(residual)
        norm = torch.empty_like(residual)
        ops.sm70_push_allreduce_hc_combine_norm(
            self._ptr,
            partial.contiguous(),
            None if secondary is None else secondary.contiguous(),
            residual,
            injection.contiguous(),
            weight,
            eps,
            hidden,
            norm,
        )
        return hidden, norm

    def can_sm70_qwen38_hc_batch(self, branches: torch.Tensor) -> bool:
        return bool(
            not self.disabled
            and self.world_size == 4
            and self.fully_connected
            and self.sm70_tp4_push_buffer_ptrs is not None
            and branches.is_cuda
            and branches.dtype == torch.float16
            and branches.ndim == 2
            and 2 <= branches.shape[0] <= 64
            and branches.shape[1] == 10240
            and branches.is_contiguous()
            and ops.supports_sm70_qwen38_hc_batch()
        )

    def sm70_qwen38_hc_batch(
        self,
        branches,
        packed_down,
        packed_up,
        partials,
        lora,
        local_output,
        output,
        injection,
        round_down_partials: bool = False,
        cooperative: bool = False,
        full_unroll: bool = False,
        fused_chain: bool = False,
    ) -> None:
        ops.sm70_qwen38_hc_batch(
            self._ptr,
            branches,
            packed_down,
            packed_up,
            partials,
            lora,
            local_output,
            output,
            injection,
            round_down_partials,
            cooperative,
            full_unroll,
            fused_chain,
        )

    def can_sm70_qwen38_hc_shard(self, branches: torch.Tensor) -> bool:
        return bool(
            not self.disabled
            and self.world_size == 4
            and self.fully_connected
            and self.sm70_tp4_push_buffer_ptrs is not None
            and branches.is_cuda
            and branches.dtype == torch.float16
            and branches.shape == (1, 10240)
            and branches.is_contiguous()
            and ops.supports_sm70_qwen38_hc_shard()
        )

    def sm70_qwen38_hc_down_allgather(
        self, local_down: torch.Tensor, gathered_down: torch.Tensor
    ) -> None:
        ops.sm70_qwen38_hc_down_allgather(self._ptr, local_down, gathered_down)

    def sm70_qwen38_hc_gate_mix(
        self,
        local_gate: torch.Tensor,
        branches: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        ops.sm70_qwen38_hc_gate_mix(self._ptr, local_gate, branches, output)

    def supports_sm70_qwen38_hc_output_allgather(self) -> bool:
        return ops.supports_sm70_qwen38_hc_output_allgather()

    def sm70_qwen38_hc_output_allgather(
        self, local_block: torch.Tensor, output: torch.Tensor
    ) -> None:
        ops.sm70_qwen38_hc_output_allgather(self._ptr, local_block, output)

    def supports_sm70_qwen38_hc_up_mix_allgather(self) -> bool:
        return ops.supports_sm70_qwen38_hc_up_mix_allgather()

    def sm70_qwen38_hc_up_mix_allgather(
        self,
        lora: torch.Tensor,
        weight: torch.Tensor,
        branches: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        ops.sm70_qwen38_hc_up_mix_allgather(self._ptr, lora, weight, branches, output)

    def sm70_tp2_all_reduce_gemma_rms_norm(
        self,
        inp: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        epsilon: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.can_sm70_tp2_all_reduce_gemma_rms_norm(inp, residual, weight):
            raise RuntimeError("SM70 TP2 fused all-reduce RMSNorm is unavailable")
        normalized_out = torch.empty_like(inp)
        residual_out = torch.empty_like(residual, dtype=torch.float32)
        registered = self._IS_CAPTURING and torch.cuda.is_current_stream_capturing()
        if registered and self._vmm_safe:
            safe_inp = self._vmm_safe_graph_input(inp)
            registered = safe_inp is not None
            if safe_inp is not None:
                inp = safe_inp
        reg_buffer = 0 if registered else self.buffer_ptrs[self.rank]
        reg_buffer_size = 0 if registered else self.max_size
        ops.sm70_tp2_all_reduce_gemma_rms_norm(
            self._ptr,
            inp,
            residual,
            weight,
            normalized_out,
            residual_out,
            reg_buffer,
            reg_buffer_size,
            epsilon,
        )
        return normalized_out, residual_out

    def can_sm70_tp2_all_reduce_gemma_rms_norm(
        self,
        inp: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
    ) -> bool:
        return (
            not self.disabled
            and self.world_size == 2
            and self.interconnect_mode != "tp2_pex_p2p"
            and self.should_custom_ar(inp)
            and inp.is_cuda
            and inp.dtype == torch.float16
            and inp.ndim == 2
            and 1 <= inp.shape[0] <= 64
            and inp.shape[1] == 5120
            and residual.shape == inp.shape
            and residual.dtype in (torch.float16, torch.float32)
            and weight.ndim == 1
            and weight.numel() == 5120
            and weight.dtype in (torch.float16, torch.float32)
            and inp.is_contiguous()
            and residual.is_contiguous()
            and weight.is_contiguous()
            and inp.device == residual.device == weight.device
        )

    def sm70_tp4_all_reduce_gemma_rms_norm(
        self,
        inp: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        epsilon: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Explicit benchmark-only TP4 path; no automatic runtime dispatch."""
        if not self.can_sm70_tp4_all_reduce_gemma_rms_norm(inp, residual, weight):
            raise RuntimeError("SM70 TP4 fused all-reduce RMSNorm is unavailable")
        normalized_out = torch.empty_like(inp)
        residual_out = torch.empty_like(residual, dtype=torch.float32)
        registered = self._IS_CAPTURING and torch.cuda.is_current_stream_capturing()
        if registered and self._vmm_safe:
            safe_inp = self._vmm_safe_graph_input(inp)
            registered = safe_inp is not None
            if safe_inp is not None:
                inp = safe_inp
        reg_buffer = 0 if registered else self.buffer_ptrs[self.rank]
        reg_buffer_size = 0 if registered else self.max_size
        ops.sm70_tp4_all_reduce_gemma_rms_norm(
            self._ptr,
            inp,
            residual,
            weight,
            normalized_out,
            residual_out,
            reg_buffer,
            reg_buffer_size,
            epsilon,
        )
        return normalized_out, residual_out

    def can_sm70_tp4_all_reduce_gemma_rms_norm(
        self,
        inp: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
    ) -> bool:
        return (
            not self.disabled
            and self.world_size == 4
            and self.fully_connected
            and self.should_custom_ar(inp)
            and inp.is_cuda
            and inp.dtype == torch.float16
            and inp.ndim == 2
            and 1 <= inp.shape[0] <= 64
            and inp.shape[1] == 5120
            and residual.shape == inp.shape
            and residual.dtype == torch.float32
            and weight.ndim == 1
            and weight.numel() == 5120
            and weight.dtype in (torch.float16, torch.float32)
            and inp.is_contiguous()
            and residual.is_contiguous()
            and weight.is_contiguous()
            and inp.device == residual.device == weight.device
        )

    def sm70_tp4_reduce_scatter_gemma_rms_norm_all_gather(
        self,
        inp: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        epsilon: float,
        *,
        normalized_out: torch.Tensor | None = None,
        residual_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Benchmark-only long-prefill fused RS + Gemma RMSNorm + AG."""
        if not self.can_sm70_tp4_reduce_scatter_gemma_rms_norm_all_gather(
            inp, residual, weight
        ):
            raise RuntimeError("SM70 TP4 long-prefill fused norm is unavailable")
        assert self.long_prefill_output_ptrs is not None
        if normalized_out is None:
            normalized_out = torch.empty_like(inp)
        if residual_out is None:
            residual_out = torch.empty_like(residual, dtype=torch.float32)
        graph_registered = (
            self._IS_CAPTURING and torch.cuda.is_current_stream_capturing()
        )
        if graph_registered and self._vmm_safe:
            # Peers also write the shared output in place, so a copy of it
            # would not work; stage both buffers instead when either one is
            # not exportable.
            safe_inp = self._vmm_safe_graph_input(inp)
            if safe_inp is None:
                graph_registered = False
            elif not _is_legacy_cuda_ipc_capable(normalized_out.data_ptr()):
                graph_registered = False
                self._vmm_safe_fallbacks += 1
            else:
                inp = safe_inp
        ops.sm70_tp4_reduce_scatter_gemma_rms_norm_all_gather(
            self._ptr,
            inp,
            residual,
            weight,
            normalized_out,
            residual_out,
            0 if graph_registered else self.buffer_ptrs[self.rank],
            0 if graph_registered else self.long_prefill_output_ptrs[self.rank],
            self.max_size,
            epsilon,
        )
        return normalized_out, residual_out

    def can_sm70_tp4_reduce_scatter_gemma_rms_norm_all_gather(
        self,
        inp: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
    ) -> bool:
        return (
            not self.disabled
            and self.long_prefill_output_ptrs is not None
            and self.world_size == 4
            and self.fully_connected
            and inp.is_cuda
            and inp.dtype == torch.float16
            and inp.ndim == 2
            and inp.shape[0] % self.world_size == 0
            and 1 <= inp.shape[0] // self.world_size <= 2048
            and inp.shape[1] == 5120
            and inp.numel() * inp.element_size() <= self.max_size
            and residual.shape == inp.shape
            and residual.dtype == torch.float32
            and weight.ndim == 1
            and weight.numel() == 5120
            and weight.dtype in (torch.float16, torch.float32)
            and inp.is_contiguous()
            and residual.is_contiguous()
            and weight.is_contiguous()
            and inp.device == residual.device == weight.device
        )

    def top1_argmax(
        self,
        input_pair: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        registered: bool = False,
    ) -> torch.Tensor:
        if out is None:
            out = torch.empty((1,), dtype=torch.int64, device=input_pair.device)
        if registered:
            ops.top1_argmax(self._ptr, input_pair, out, 0, 0)
        else:
            ops.top1_argmax(
                self._ptr,
                input_pair,
                out,
                self.buffer_ptrs[self.rank],
                self.max_size,
            )
        return out

    def tile_runtime_all_reduce(
        self,
        inp: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        tile_numel: int = 512,
        engine_blocks: int = 0,
        compute_iters: int = 0,
    ) -> torch.Tensor:
        if self.disabled:
            raise RuntimeError("custom allreduce is disabled")
        if out is None:
            out = torch.empty_like(inp)
        ops.tile_runtime_all_reduce(
            self._ptr,
            inp,
            out,
            self.buffer_ptrs[self.rank],
            self.max_size,
            tile_numel,
            engine_blocks,
            compute_iters,
        )
        return out

    def tile_runtime_all_reduce_engine(
        self,
        inp: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        tile_numel: int = 512,
        producer_blocks: int = 0,
        reducer_blocks: int = 0,
        compute_iters: int = 0,
    ) -> torch.Tensor:
        if self.disabled:
            raise RuntimeError("custom allreduce is disabled")
        if out is None:
            out = torch.empty_like(inp)
        ops.tile_runtime_all_reduce_engine(
            self._ptr,
            inp,
            out,
            self.buffer_ptrs[self.rank],
            self.max_size,
            tile_numel,
            producer_blocks,
            reducer_blocks,
            compute_iters,
        )
        return out

    def tile_runtime_wait_reduce(
        self,
        staging: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        tile_numel: int = 128,
        reducer_blocks: int = 0,
    ) -> torch.Tensor:
        if self.disabled:
            raise RuntimeError("custom allreduce is disabled")
        if out is None:
            out = torch.empty_like(staging)
        ops.tile_runtime_wait_reduce(
            self._ptr,
            staging,
            out,
            tile_numel,
            reducer_blocks,
        )
        return out

    def custom_tile_runtime_all_reduce(
        self, input: torch.Tensor
    ) -> torch.Tensor | None:
        """Graph-compatible TileRT-style TP2 all-reduce experiment.

        This intentionally stays narrower than the normal custom all-reduce
        dispatcher. It is used only by SM70 AWQ MLP down_proj experiments so
        we can compare the tile-runtime substrate against the production AR
        path without changing global dispatch behavior.
        """
        if (
            self.disabled
            or self.interconnect_mode == "tp2_pex_p2p"
            or not self.should_custom_ar(input)
        ):
            return None
        if self.world_size != 2:
            return None
        if input.dtype not in (torch.float16, torch.float32):
            return None

        tile_numel = envs.VLLM_SM70_AWQ_MLP_DOWN_TILE_AR_TILE_NUMEL
        if tile_numel <= 0 or input.numel() != tile_numel:
            return None

        mode = envs.VLLM_SM70_AWQ_MLP_DOWN_TILE_AR_MODE
        if mode == "inline":
            return self.tile_runtime_all_reduce(
                input,
                tile_numel=tile_numel,
                engine_blocks=envs.VLLM_SM70_AWQ_MLP_DOWN_TILE_AR_ENGINE_BLOCKS,
            )
        if mode == "engine":
            return self.tile_runtime_all_reduce_engine(
                input,
                tile_numel=tile_numel,
                producer_blocks=envs.VLLM_SM70_AWQ_MLP_DOWN_TILE_AR_PRODUCER_BLOCKS,
                reducer_blocks=envs.VLLM_SM70_AWQ_MLP_DOWN_TILE_AR_REDUCER_BLOCKS,
            )

        logger.warning_once(
            "Ignoring invalid VLLM_SM70_AWQ_MLP_DOWN_TILE_AR_MODE=%s; "
            "expected 'inline' or 'engine'.",
            mode,
            scope="global",
        )
        return None

    def awq_mlp_down_tile_gemm_reduce(
        self,
        input: torch.Tensor,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        group_size: int,
        k_ld: int,
        q_ld: int,
        *,
        tile_numel: int,
        reducer_blocks: int,
        kernel_reducer_blocks: int,
        overlap: bool,
    ) -> torch.Tensor | None:
        if self.disabled or self.interconnect_mode == "tp2_pex_p2p":
            return None
        if self.world_size != 2:
            return None
        if input.dtype != torch.float16 or input.dim() != 2 or input.size(0) != 1:
            return None
        out_features = qweight.shape[-1] * 8
        if out_features <= 0:
            return None
        if tile_numel <= 0 or out_features % tile_numel != 0:
            return None
        if out_features // tile_numel > 64:
            return None
        if input.stride(-1) != 1:
            input = input.contiguous()

        from vllm import _sm70_ops as sm70_ops

        staging = torch.empty(
            (input.size(0), out_features), dtype=input.dtype, device=input.device
        )
        if self._IS_CAPTURING and torch.cuda.is_current_stream_capturing():
            out = torch.empty_like(staging)
            sm70_ops.awq_gemm_sm70_out_tile_reduce(
                out,
                staging,
                input,
                qweight,
                scales,
                group_size,
                k_ld,
                q_ld,
                self._ptr,
                tile_numel,
                reducer_blocks,
                kernel_reducer_blocks,
                overlap,
            )
            return out

        sm70_ops.awq_gemm_sm70_out(
            staging,
            input,
            qweight,
            scales,
            group_size,
            k_ld,
            q_ld,
            False,
        )
        return self.all_reduce(staging, registered=False)

    def custom_top1_argmax(self, input_pair: torch.Tensor) -> torch.Tensor | None:
        if self.disabled or self.interconnect_mode == "tp2_pex_p2p":
            return None
        if input_pair.dtype != torch.float32 or input_pair.numel() != 2:
            return None
        if not is_weak_contiguous(input_pair):
            return None
        if self.world_size != 2 and not self.fully_connected:
            return None
        if self._IS_CAPTURING:
            if torch.cuda.is_current_stream_capturing():
                if self._vmm_safe:
                    safe_pair = self._vmm_safe_graph_input(input_pair)
                    if safe_pair is None:
                        return self.top1_argmax(input_pair, registered=False)
                    return self.top1_argmax(safe_pair, registered=True)
                return self.top1_argmax(input_pair, registered=True)
            # Graph warmup still consumes the sampled token. Returning an
            # uninitialized placeholder here can change the dummy decode
            # sequence or even produce an invalid token id, so use the exact
            # all-gather fallback until the real CUDA graph capture starts.
            return None
        return self.top1_argmax(input_pair, registered=False)

    def custom_all_reduce(self, input: torch.Tensor) -> torch.Tensor | None:
        """The main allreduce API that provides support for cuda graph."""
        # When custom allreduce is disabled, this will be None.
        if self.disabled or not self.should_custom_ar(input):
            return None
        if self._IS_CAPTURING:
            if torch.cuda.is_current_stream_capturing():
                if self._tp2_push_ar_active(input):
                    return self.all_reduce(input, registered=True)
                if self._vmm_safe:
                    safe_input = self._vmm_safe_graph_input(input)
                    if safe_input is None:
                        # The pre-registered staging buffer is cudaMalloc-
                        # backed, so its graph registration is exportable.
                        return self.all_reduce(input, registered=False)
                    return self.all_reduce(safe_input, registered=True)
                return self.all_reduce(input, registered=True)
            # Graph warmup can still feed persistent model state (KV, SSM, or
            # CUDA graph metadata buffers). Returning an uninitialized tensor
            # here can poison the state captured immediately afterwards. Keep
            # the same out-of-place allocation pattern, but compute the real
            # reduction through the eager registered-buffer path.
            return self.all_reduce(input, registered=False)
        else:
            # Note: outside of cuda graph context, custom allreduce incurs a
            # cost of cudaMemcpy, which should be small (<=1% of overall
            # latency) compared to the performance gain of using custom kernels
            return self.all_reduce(input, registered=False)

    def can_sm70_tp4_push_sum2(self, inp: torch.Tensor) -> bool:
        return bool(
            not self.disabled and self._sm70_tp4_push_min_blocks(inp, sum2=True)
        )

    def custom_all_reduce_sum2(
        self, input_a: torch.Tensor, input_b: torch.Tensor
    ) -> torch.Tensor | None:
        if self.disabled:
            return None
        if input_a.shape != input_b.shape or input_a.dtype != input_b.dtype:
            return None
        if not is_weak_contiguous(input_b):
            return None
        if (
            self.sm70_pcie_switch or self.sm70_nvlink_tp4
        ) and input_a.dtype == torch.float16:
            if not self.can_sm70_tp4_push_sum2(input_a) or input_b.data_ptr() % 16:
                return None
        elif not self.should_custom_ar(input_a):
            return None
        if self._IS_CAPTURING:
            if torch.cuda.is_current_stream_capturing():
                if self._tp2_push_ar_active(input_a):
                    return self.all_reduce_sum2(input_a, input_b)
                if self._vmm_safe:
                    safe_a = self._vmm_safe_graph_input(input_a)
                    safe_b = (
                        None if safe_a is None else self._vmm_safe_graph_input(input_b)
                    )
                    if safe_a is None or safe_b is None:
                        # Caller falls back to all_reduce(input_a + input_b).
                        return None
                    return self.all_reduce_sum2(safe_a, safe_b)
                return self.all_reduce_sum2(input_a, input_b)
            return self.all_reduce(input_a + input_b, registered=False)
        return None

    def peer_bank_owner(self) -> "CustomAllreduce | None":
        # This op wraps cudaIpcCloseMemHandle, but only SM70 builds export it.
        if self.disabled or not hasattr(torch.ops._C, "sm70_ring_close_mem_handle"):
            return None
        banks = [self.meta_ptrs, self.buffer_ptrs]
        for pointers in (
            self.tp2_push_buffer_ptrs,
            self.sm70_tp4_push_buffer_ptrs,
            self.sm70_tp8_hierarchical_push_buffer_ptrs,
            self.long_prefill_output_ptrs,
        ):
            if pointers is not None:
                banks.append(pointers)
        self._peer_banks = CustomAllreducePeerBanks(banks, self.rank, self.device)
        return self

    def unmap_peers(self) -> None:
        assert self._peer_banks is not None
        # Graph registration can also import a pre-registered staging bank.
        # Dispose those imports before the communicator reaches the barrier.
        with torch.accelerator.device_index(self.device.index):
            self.close()
        self._peer_banks.unmap_peers()

    def free_own(self) -> None:
        assert self._peer_banks is not None
        self._peer_banks.free_own()

    def close(self):
        if not self.disabled and self._ptr:
            ptr = self._ptr
            self._ptr = 0
            if ops is not None:
                ops.dispose(ptr)
            if self._peer_banks is not None:
                return  # The communicator owns the remaining IPC teardown.
            self.free_shared_buffer(self.meta_ptrs, rank=self.rank)
            self.free_shared_buffer(self.buffer_ptrs, rank=self.rank)
            if self.long_prefill_output_ptrs is not None:
                self.free_shared_buffer(
                    self.long_prefill_output_ptrs,
                    rank=self.rank,
                )
                self.long_prefill_output_ptrs = None
            self.tp2_push_buffer_ptrs = None
            if self.sm70_tp4_push_buffer_ptrs is not None:
                self.free_shared_buffer(self.sm70_tp4_push_buffer_ptrs, rank=self.rank)
                self.sm70_tp4_push_buffer_ptrs = None
            if self.sm70_tp8_hierarchical_push_buffer_ptrs is not None:
                self.free_shared_buffer(
                    self.sm70_tp8_hierarchical_push_buffer_ptrs,
                    rank=self.rank,
                )
                self.sm70_tp8_hierarchical_push_buffer_ptrs = None

    def __del__(self):
        self.close()

    @staticmethod
    def create_shared_buffer(
        size_in_bytes: int,
        group: ProcessGroup | None = None,
        uncached: bool | None = False,
        peer_ranks: set[int] | None = None,
    ) -> list[int]:
        pointer, handle = ops.allocate_shared_buffer_and_handle(size_in_bytes)

        world_size = dist.get_world_size(group=group)
        rank = dist.get_rank(group=group)
        handles = [None] * world_size
        dist.all_gather_object(handles, handle, group=group)

        pointers: list[int] = []
        for i, h in enumerate(handles):
            if i == rank:
                pointers.append(pointer)  # type: ignore
            elif peer_ranks is not None and i not in peer_ranks:
                pointers.append(0)
            else:
                assert h is not None
                pointers.append(ops.open_mem_handle(h))
        return pointers

    @staticmethod
    def free_shared_buffer(
        pointers: list[int],
        group: ProcessGroup | None = None,
        rank: int | None = None,
    ) -> None:
        if rank is None:
            rank = dist.get_rank(group=group)
        if ops is not None:
            ops.free_shared_buffer(pointers[rank])
