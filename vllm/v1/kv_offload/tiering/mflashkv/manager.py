# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MFlashKV raw-NVMe secondary KV cache tier (``type: "mflashkv"``).

Stores evicted KV-cache (and Mamba/GDN recurrent state) pages directly on a
raw NVMe namespace or LBA slice driven by ``mflashkv_target.ko`` and
``libmflashkv_bridge.so`` (GPU-initiated sliding-window PRP-list multi-page
slabs via https://github.com/inscora-oss/MFlashKV-PLE-sm70, forked from
MiniMax-AI/MFlashKV).

Architecture:
  - One process-wide ``_MFlashKVDevicePool`` owns the NVMe queue handles and
    carves the configured ``max_size_bytes`` budget into fixed-slot, zero-
    fragmentation contiguous LBA arenas (one per KV group in grouped mode,
    sized proportionally to ReVolta's CPU group budgets).
  - Each ``MFlashKVTierManager`` serves one KV group via ``DualQueueThreadPool``
    (load-priority + store-priority worker threads), pinned in-flight slots,
    exact LRU eviction, optional CRC32C integrity verification, and non-blocking
    store backpressure so decode never stalls on SSD writes.
"""

from __future__ import annotations

import ctypes
import functools
import os
import queue
import threading
import time
import zlib
from collections import OrderedDict
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import OffloadKey, ReqContext, RequestOffloadingContext
from vllm.v1.kv_offload.tiering.base import (
    JobMetadata,
    JobResult,
    SecondaryTierManager,
)
from vllm.v1.kv_offload.tiering.fs.thread_pool import DualQueueThreadPool

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import OffloadingSpec

logger = init_logger(__name__)

BLOCK_BYTES = 4096
DEFAULT_BASE_LBA = 0
_STATS_LOG_INTERVAL_S = 60.0


def _make_crc32_fn() -> Callable[[memoryview], int]:
    try:
        from vllm.v1.kv_offload.tiering.fs.revolta import crc32c

        return crc32c
    except Exception:
        return lambda buf: zlib.crc32(buf) & 0xFFFFFFFF


_crc32_fn: Callable[[memoryview], int] = _make_crc32_fn()


def _require_int(name: str, value: Any, *, min_value: int) -> int:
    if type(value) is not int or value < min_value:
        raise ValueError(
            f"mflashkv tier requires integer {name} >= {min_value}, got {value!r}"
        )
    return value


def _require_bool(name: str, value: Any) -> bool:
    if type(value) is not bool:
        raise ValueError(f"mflashkv tier requires boolean {name}, got {value!r}")
    return value


class _MFlashKVStats(ctypes.Structure):
    _fields_ = [
        ("blocks_read", ctypes.c_uint64),
        ("blocks_written", ctypes.c_uint64),
        ("bytes_read", ctypes.c_uint64),
        ("bytes_written", ctypes.c_uint64),
        ("batches_submitted", ctypes.c_uint64),
        ("total_read_ns", ctypes.c_uint64),
        ("total_write_ns", ctypes.c_uint64),
        ("block_count", ctypes.c_uint64),
        ("depth", ctypes.c_uint32),
        ("chunk_blocks", ctypes.c_uint32),
    ]


def _load_bridge_lib(bridge_lib: str | None = None) -> Any:
    candidates: list[str] = []
    if bridge_lib:
        candidates.append(bridge_lib)
    repo_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..")
    )
    candidates.extend(
        [
            "/usr/local/lib/libmflashkv_bridge.so",
            os.path.join(repo_root, "csrc", "mflashkv", "libmflashkv_bridge.so"),
            "libmflashkv_bridge.so",
        ]
    )
    last_err: Exception | None = None
    for path in candidates:
        try:
            lib = ctypes.CDLL(path)
            lib.mflashkv_bridge_open.argtypes = [
                ctypes.c_int,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_char_p,
                ctypes.c_uint32,
            ]
            lib.mflashkv_bridge_open.restype = ctypes.c_void_p
            lib.mflashkv_bridge_close.argtypes = [ctypes.c_void_p]
            lib.mflashkv_bridge_close.restype = ctypes.c_int
            lib.mflashkv_bridge_read_host.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.c_uint32,
                ctypes.c_void_p,
            ]
            lib.mflashkv_bridge_read_host.restype = ctypes.c_int
            lib.mflashkv_bridge_write_host.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_int,
            ]
            lib.mflashkv_bridge_write_host.restype = ctypes.c_int
            lib.mflashkv_bridge_get_stats.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_MFlashKVStats),
            ]
            lib.mflashkv_bridge_get_stats.restype = ctypes.c_int
            return lib
        except OSError as exc:
            last_err = exc
    raise RuntimeError(
        f"Failed to load libmflashkv_bridge.so from {candidates}: {last_err}"
    )


def _group_block_size(gpu_block_sizes: Any, group_id: int) -> int:
    if isinstance(gpu_block_sizes, dict):
        return int(gpu_block_sizes.get(group_id, 16))
    if isinstance(gpu_block_sizes, (tuple, list)):
        if 0 <= group_id < len(gpu_block_sizes):
            return int(gpu_block_sizes[group_id])
        return int(gpu_block_sizes[0]) if gpu_block_sizes else 16
    if isinstance(gpu_block_sizes, int):
        return gpu_block_sizes
    return 16


@dataclass
class _ArenaSpec:
    group_id: int
    is_state: bool
    page_bytes: int
    slot_blocks: int
    base_lba: int
    num_slots: int
    tokens_per_block: int


class _MFlashKVDevicePool:
    """Process-wide shared raw-NVMe queue pool + per-group arena allocator.

    Exposes ``_bytes`` and ``max_size_bytes`` so ReVolta's ``ssd_snapshot()``
    and ``TieringGroupedOffloadingManager.tier_snapshot()`` automatically
    report live MFlashKV cold KV usage and budget.
    """

    _registry_lock = threading.Lock()
    _registry: dict[tuple[str, int, int, int], _MFlashKVDevicePool] = {}

    @classmethod
    def acquire(
        cls,
        *,
        device: str,
        target_index: int,
        gpu: int,
        base_qid: int,
        num_queues: int,
        base_lba: int,
        max_size_bytes: int,
        chunk_blocks: int,
        bridge_lib: str | None,
        offloading_spec: OffloadingSpec,
        first_block_bytes: int,
    ) -> _MFlashKVDevicePool:
        key = (device, target_index, base_qid, base_lba)
        with cls._registry_lock:
            pool = cls._registry.get(key)
            if pool is not None:
                pool._refcount += 1
                return pool
            pool = cls(
                registry_key=key,
                device=device,
                target_index=target_index,
                gpu=gpu,
                base_qid=base_qid,
                num_queues=num_queues,
                base_lba=base_lba,
                max_size_bytes=max_size_bytes,
                chunk_blocks=chunk_blocks,
                bridge_lib=bridge_lib,
                offloading_spec=offloading_spec,
                first_block_bytes=first_block_bytes,
            )
            cls._registry[key] = pool
            return pool

    def __init__(
        self,
        *,
        registry_key: tuple[str, int, int, int],
        device: str,
        target_index: int,
        gpu: int,
        base_qid: int,
        num_queues: int,
        base_lba: int,
        max_size_bytes: int,
        chunk_blocks: int,
        bridge_lib: str | None,
        offloading_spec: OffloadingSpec,
        first_block_bytes: int,
    ) -> None:
        self._registry_key = registry_key
        self._refcount = 1
        self._closed = False
        self.device = device
        self.gpu = gpu
        self.target_index = target_index
        self.base_lba = base_lba
        self.qids = [base_qid + i for i in range(num_queues)]
        self._lib = _load_bridge_lib(bridge_lib)
        self._handles: list[int] = []
        self._handle_pool: queue.LifoQueue[int] = queue.LifoQueue()

        try:
            dev_bytes = device.encode("utf-8")
            for qid in self.qids:
                h = self._lib.mflashkv_bridge_open(
                    gpu, target_index, qid, dev_bytes, chunk_blocks
                )
                if not h:
                    raise RuntimeError(
                        f"mflashkv_bridge_open failed (dev={device}, gpu={gpu}, "
                        f"target={target_index}, qid={qid})"
                    )
                self._handles.append(h)
                self._handle_pool.put(h)

            st = _MFlashKVStats()
            rc = self._lib.mflashkv_bridge_get_stats(self._handles[0], ctypes.byref(st))
            if rc != 0:
                raise RuntimeError(f"mflashkv_bridge_get_stats failed: rc={rc}")
            self.device_blocks = int(st.block_count)
            if base_lba >= self.device_blocks:
                raise ValueError(
                    f"MFlashKV base_lba={base_lba} >= "
                    f"device blocks={self.device_blocks}"
                )
            avail_blocks = self.device_blocks - base_lba
            avail_bytes = avail_blocks * BLOCK_BYTES
            req_blocks = max_size_bytes // BLOCK_BYTES
            if req_blocks > avail_blocks:
                logger.warning(
                    "MFlashKV KV budget %.2f GiB exceeds available raw space %.2f GiB "
                    "at base_lba=%d on %s; clamping to %.2f GiB",
                    max_size_bytes / (1 << 30),
                    avail_bytes / (1 << 30),
                    base_lba,
                    device,
                    avail_bytes / (1 << 30),
                )
                req_blocks = avail_blocks

            self.avail_bytes = avail_bytes
            self.arenas: list[_ArenaSpec] = self._plan_arenas(
                offloading_spec, first_block_bytes, base_lba, req_blocks
            )
            self._next_arena_idx = 0
            self._arena_lock = threading.Lock()

            allocated_blocks = sum(a.num_slots * a.slot_blocks for a in self.arenas)
            self.max_size_bytes: int = allocated_blocks * BLOCK_BYTES
            self._bytes: int = 0
            self._bytes_lock = threading.Lock()
            self._offloading_spec = offloading_spec
            self._logged_summary = False
            self._last_stats_log_s = time.monotonic()
            self._last_logged_io = (0, 0)
            self._stats_log_lock = threading.Lock()
        except BaseException:
            self._close_handles()
            raise

    def _plan_arenas(
        self,
        offloading_spec: OffloadingSpec,
        first_block_bytes: int,
        base_lba: int,
        budget_blocks: int,
    ) -> list[_ArenaSpec]:
        arenas: list[_ArenaSpec] = []
        cursor = base_lba

        if getattr(offloading_spec, "partition_by_group", False):
            world_size = offloading_spec.vllm_config.parallel_config.world_size
            group_pages: dict[int, int] = offloading_spec.cpu_group_page_sizes  # type: ignore[attr-defined]
            group_cpu_blocks: dict[int, int] = offloading_spec.cpu_group_num_blocks  # type: ignore[attr-defined]
            state_groups: set[int] = set(
                getattr(offloading_spec, "cpu_state_groups", ())
            )
            gpu_block_sizes = getattr(offloading_spec, "gpu_block_size", {})
            factor = getattr(offloading_spec, "block_size_factor", 1)

            weights = {
                g: max(1, group_pages[g] * max(1, group_cpu_blocks.get(g, 1)))
                for g in group_pages
            }
            total_weight = sum(weights.values())

            group_ids = list(group_pages.keys())
            remaining_blocks = budget_blocks
            for idx, g in enumerate(group_ids):
                global_page_bytes = group_pages[g] * world_size
                slot_blocks = (global_page_bytes + BLOCK_BYTES - 1) // BLOCK_BYTES
                if idx == len(group_ids) - 1:
                    alloc_blocks = remaining_blocks
                else:
                    alloc_blocks = int(budget_blocks * (weights[g] / total_weight))
                num_slots = alloc_blocks // slot_blocks
                if num_slots <= 0:
                    raise ValueError(
                        f"MFlashKV KV budget too small for group {g}: "
                        f"alloc_blocks={alloc_blocks}, slot_blocks={slot_blocks}"
                    )
                used = num_slots * slot_blocks
                remaining_blocks -= used
                tok_per_blk = _group_block_size(gpu_block_sizes, g) * int(factor)
                arenas.append(
                    _ArenaSpec(
                        group_id=g,
                        is_state=(g in state_groups),
                        page_bytes=global_page_bytes,
                        slot_blocks=slot_blocks,
                        base_lba=cursor,
                        num_slots=num_slots,
                        tokens_per_block=tok_per_blk,
                    )
                )
                cursor += used
        else:
            slot_blocks = (first_block_bytes + BLOCK_BYTES - 1) // BLOCK_BYTES
            num_slots = budget_blocks // slot_blocks
            if num_slots <= 0:
                raise ValueError(
                    f"MFlashKV KV budget too small: budget_blocks={budget_blocks}, "
                    f"slot_blocks={slot_blocks}"
                )
            gpu_block_sizes = getattr(offloading_spec, "gpu_block_size", {})
            factor = getattr(offloading_spec, "block_size_factor", 1)
            tok_per_blk = _group_block_size(gpu_block_sizes, 0) * int(factor)
            arenas.append(
                _ArenaSpec(
                    group_id=0,
                    is_state=False,
                    page_bytes=first_block_bytes,
                    slot_blocks=slot_blocks,
                    base_lba=cursor,
                    num_slots=num_slots,
                    tokens_per_block=tok_per_blk,
                )
            )

        return arenas

    def claim_arena(self, block_bytes: int) -> _ArenaSpec:
        with self._arena_lock:
            if self._next_arena_idx >= len(self.arenas):
                raise RuntimeError(
                    f"More MFlashKVTierManager instances than planned arenas "
                    f"({len(self.arenas)})"
                )
            arena = self.arenas[self._next_arena_idx]
            self._next_arena_idx += 1
            if arena.page_bytes != block_bytes:
                raise ValueError(
                    f"MFlashKV arena group {arena.group_id} page_bytes mismatch: "
                    f"planned {arena.page_bytes}, got {block_bytes}"
                )
            if self._next_arena_idx == len(self.arenas) and not self._logged_summary:
                self._logged_summary = True
                self._log_ready_summary()
            return arena

    def _log_ready_summary(self) -> None:
        token_arenas = [a for a in self.arenas if not a.is_state]
        state_arenas = [a for a in self.arenas if a.is_state]
        nvme_token_blocks = (
            min(a.num_slots for a in token_arenas) if token_arenas else 0
        )
        nvme_tokens = (
            min(a.num_slots * a.tokens_per_block for a in token_arenas)
            if token_arenas
            else 0
        )
        nvme_state_blocks = (
            min(a.num_slots for a in state_arenas) if state_arenas else 0
        )
        cpu_token_blocks = int(getattr(self._offloading_spec, "num_blocks", 0))
        tok_per_blk = token_arenas[0].tokens_per_block if token_arenas else 16
        cpu_tokens = cpu_token_blocks * tok_per_blk

        arena_desc = ", ".join(
            f"g{a.group_id}({('state' if a.is_state else 'attn')}: "
            f"{a.num_slots:,} slots x {a.page_bytes // 1024} KiB = "
            f"{a.num_slots * a.slot_blocks * BLOCK_BYTES / (1 << 30):.2f} GiB, "
            f"lba={a.base_lba})"
            for a in self.arenas
        )
        logger.info(
            "MFlashKV NVMe cold KV tier ready: device=%s gpu=%d qids=%s "
            "base_lba=%d allocated=%.2f GiB / %.2f GiB free | "
            "NVMe KV cache size: %s tokens (%s token blocks, %s state blocks) | "
            "CPU+NVMe offloaded KV: %s tokens | arenas=[%s]",
            self.device,
            self.gpu,
            self.qids,
            self.base_lba,
            self.max_size_bytes / (1 << 30),
            self.avail_bytes / (1 << 30),
            f"{nvme_tokens:,}",
            f"{nvme_token_blocks:,}",
            f"{nvme_state_blocks:,}",
            f"{cpu_tokens + nvme_tokens:,}",
            arena_desc,
        )

    def add_bytes(self, delta: int) -> None:
        with self._bytes_lock:
            self._bytes = max(0, self._bytes + delta)

    def read_host(self, first_lba: int, block_count: int, dst_ptr: int) -> None:
        h = self._handle_pool.get()
        try:
            rc = self._lib.mflashkv_bridge_read_host(
                h, first_lba, block_count, ctypes.c_void_p(dst_ptr)
            )
            if rc != 0:
                raise OSError(
                    f"mflashkv_bridge_read_host failed (lba={first_lba}, "
                    f"blocks={block_count}, rc={rc})"
                )
        finally:
            self._handle_pool.put(h)

    def write_host(
        self, first_lba: int, block_count: int, src_ptr: int, fua: int = 0
    ) -> None:
        h = self._handle_pool.get()
        try:
            rc = self._lib.mflashkv_bridge_write_host(
                h, first_lba, block_count, ctypes.c_void_p(src_ptr), fua
            )
            if rc != 0:
                raise OSError(
                    f"mflashkv_bridge_write_host failed (lba={first_lba}, "
                    f"blocks={block_count}, rc={rc})"
                )
        finally:
            self._handle_pool.put(h)

    def get_aggregate_stats(self) -> dict[str, Any]:
        blocks_r = blocks_w = bytes_r = bytes_w = batches = ns_r = ns_w = 0
        for h in self._handles:
            st = _MFlashKVStats()
            if self._lib.mflashkv_bridge_get_stats(h, ctypes.byref(st)) == 0:
                blocks_r += st.blocks_read
                blocks_w += st.blocks_written
                bytes_r += st.bytes_read
                bytes_w += st.bytes_written
                batches += st.batches_submitted
                ns_r += st.total_read_ns
                ns_w += st.total_write_ns
        return {
            "read_gib": round(bytes_r / (1 << 30), 3),
            "write_gib": round(bytes_w / (1 << 30), 3),
            "read_gbps": round(bytes_r / ns_r, 3) if ns_r > 0 else 0.0,
            "write_gbps": round(bytes_w / ns_w, 3) if ns_w > 0 else 0.0,
            "blocks_read": blocks_r,
            "blocks_written": blocks_w,
            "batches": batches,
            "used_gib": round(self._bytes / (1 << 30), 3),
            "budget_gib": round(self.max_size_bytes / (1 << 30), 3),
        }

    def maybe_log_periodic_stats(self) -> None:
        now = time.monotonic()
        if now - self._last_stats_log_s < _STATS_LOG_INTERVAL_S:
            return
        with self._stats_log_lock:
            if now - self._last_stats_log_s < _STATS_LOG_INTERVAL_S:
                return
            stats = self.get_aggregate_stats()
            cur_io = (int(stats["blocks_read"]), int(stats["blocks_written"]))
            self._last_stats_log_s = now
            if cur_io == self._last_logged_io:
                return
            self._last_logged_io = cur_io
        logger.info("SSD tier stats (mflashkv): %s", stats)

    def _close_handles(self) -> None:
        for h in self._handles:
            try:
                self._lib.mflashkv_bridge_close(h)
            except Exception:
                logger.warning("mflashkv_bridge_close failed", exc_info=True)
        self._handles.clear()

    def release(self) -> None:
        with self._registry_lock:
            self._refcount -= 1
            if self._refcount > 0 or self._closed:
                return
            self._closed = True
            self._registry.pop(self._registry_key, None)
        logger.info("MFlashKV NVMe KV tier stats: %s", self.get_aggregate_stats())
        self._close_handles()


class MFlashKVTierManager(SecondaryTierManager):
    """Raw-NVMe secondary KV cache tier backed by MFlashKV."""

    def __init__(
        self,
        offloading_spec: OffloadingSpec,
        primary_kv_view: memoryview,
        tier_type: str,
        max_size_bytes: int,
        device: str = "/dev/mflashkv_target",
        gpu: int = 0,
        target_index: int = 0,
        base_qid: int = 1,
        num_queues: int = 2,
        base_lba: int = DEFAULT_BASE_LBA,
        chunk_blocks: int = 32,
        n_read_threads: int = 4,
        n_write_threads: int = 4,
        verify_crc: bool = True,
        max_inflight_stores: int = 256,
        fua: bool = False,
        bridge_lib: str | None = None,
    ) -> None:
        max_size_bytes = _require_int("max_size_bytes", max_size_bytes, min_value=1)
        gpu = _require_int("gpu", gpu, min_value=0)
        target_index = _require_int("target_index", target_index, min_value=0)
        base_qid = _require_int("base_qid", base_qid, min_value=1)
        num_queues = _require_int("num_queues", num_queues, min_value=1)
        base_lba = _require_int("base_lba", base_lba, min_value=0)
        chunk_blocks = _require_int("chunk_blocks", chunk_blocks, min_value=1)
        n_read_threads = _require_int("n_read_threads", n_read_threads, min_value=0)
        n_write_threads = _require_int("n_write_threads", n_write_threads, min_value=0)
        if n_read_threads + n_write_threads < 1:
            raise ValueError(
                "mflashkv tier requires n_read_threads + n_write_threads >= 1"
            )
        max_inflight_stores = _require_int(
            "max_inflight_stores", max_inflight_stores, min_value=1
        )
        verify_crc = _require_bool("verify_crc", verify_crc)
        fua = _require_bool("fua", fua)
        if not isinstance(device, str) or not device:
            raise ValueError("mflashkv tier requires non-empty string device path")
        if bridge_lib is not None and (
            not isinstance(bridge_lib, str) or not bridge_lib
        ):
            raise ValueError("mflashkv tier bridge_lib must be a non-empty string")

        super().__init__(offloading_spec, primary_kv_view, tier_type)

        assert primary_kv_view.strides is not None
        self._block_size: int = int(primary_kv_view.strides[0])
        self._kv_arr = np.frombuffer(primary_kv_view, dtype=np.uint8).reshape(
            -1, self._block_size
        )
        self._kv_base_ptr = int(self._kv_arr.ctypes.data)
        self._verify_crc = verify_crc
        self._fua = 1 if fua else 0
        self._max_inflight_stores = max_inflight_stores

        self._dev_pool = _MFlashKVDevicePool.acquire(
            device=device,
            target_index=target_index,
            gpu=gpu,
            base_qid=base_qid,
            num_queues=num_queues,
            base_lba=base_lba,
            max_size_bytes=max_size_bytes,
            chunk_blocks=chunk_blocks,
            bridge_lib=bridge_lib,
            offloading_spec=offloading_spec,
            first_block_bytes=self._block_size,
        )
        # ReVolta's TieringOffloadingManager.ssd_caches() inspects ``_cache``
        # for ``_bytes`` and ``max_size_bytes``.
        self._cache = self._dev_pool

        try:
            self._arena = self._dev_pool.claim_arena(self._block_size)
            self._slot_blocks = self._arena.slot_blocks
            self._aligned_bytes = self._slot_blocks * BLOCK_BYTES
            self._is_4k_aligned = (self._block_size % BLOCK_BYTES) == 0

            self._index_lock = threading.Lock()
            # key -> (slot_idx, crc32)
            self._entries: OrderedDict[OffloadKey, tuple[int, int]] = OrderedDict()
            self._free_slots: list[int] = list(range(self._arena.num_slots - 1, -1, -1))
            self._pinned_slots: dict[int, int] = {}
            self._retired_slots: set[int] = set()
            self._inflight_stores: set[OffloadKey] = set()

            self._stats_lock = threading.Lock()
            self._inflight_store_blocks = 0
            self._inflight_store_jobs: dict[int, int] = {}
            self._skipped_finished: list[int] = []
            self._stores_ok = 0
            self._loads_ok = 0
            self._evictions = 0
            self._crc_errors = 0
            self._backpressure_skips = 0

            self._tls = threading.local()
            self._closed = False
            self._pool = DualQueueThreadPool(
                n_read_threads=n_read_threads,
                n_write_threads=n_write_threads,
                thread_name_prefix=f"vllm_kv_mflash_g{self._arena.group_id}",
            )
        except BaseException:
            self._dev_pool.release()
            raise

    def _get_stage_buf(self) -> np.ndarray:
        buf = getattr(self._tls, "stage", None)
        if buf is None:
            buf = np.zeros(self._aligned_bytes, dtype=np.uint8)
            self._tls.stage = buf
        return buf

    def _pin_slot_locked(self, slot: int) -> None:
        self._pinned_slots[slot] = self._pinned_slots.get(slot, 0) + 1

    def _unpin_slot_locked(self, slot: int) -> None:
        cnt = self._pinned_slots.get(slot, 0)
        if cnt <= 1:
            self._pinned_slots.pop(slot, None)
            if slot in self._retired_slots:
                self._retired_slots.discard(slot)
                self._free_slots.append(slot)
        else:
            self._pinned_slots[slot] = cnt - 1

    def _alloc_slot_locked(self) -> int:
        if self._free_slots:
            slot = self._free_slots.pop()
            self._pin_slot_locked(slot)
            return slot
        for victim_key, (victim_slot, _) in self._entries.items():
            if victim_slot not in self._pinned_slots:
                del self._entries[victim_key]
                self._dev_pool.add_bytes(-self._aligned_bytes)
                self._evictions += 1
                self._pin_slot_locked(victim_slot)
                return victim_slot
        raise RuntimeError(
            f"All {self._arena.num_slots} MFlashKV slots in group "
            f"{self._arena.group_id} are pinned by in-flight transfers"
        )

    def _slot_lba(self, slot: int) -> int:
        return self._arena.base_lba + slot * self._slot_blocks

    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        return RequestOffloadingContext()

    def lookup(
        self, key: OffloadKey, req_context: ReqContext | None = None
    ) -> bool | None:
        with self._index_lock:
            if key in self._entries:
                return True
            if key in self._inflight_stores:
                return None
            return False

    def touch(self, keys: Collection[OffloadKey], req_context: ReqContext) -> None:
        with self._index_lock:
            for key in keys:
                if key in self._entries:
                    self._entries.move_to_end(key)

    def _store_one(self, key: OffloadKey, block_id: int) -> None:
        slot: int | None = None
        try:
            with self._index_lock:
                if key in self._entries:
                    self._entries.move_to_end(key)
                    self._inflight_stores.discard(key)
                    return
                slot = self._alloc_slot_locked()

            row = self._kv_arr[block_id]
            crc = int(_crc32_fn(memoryview(row))) if self._verify_crc else 0
            if self._is_4k_aligned:
                src_ptr = self._kv_base_ptr + block_id * self._block_size
            else:
                stage = self._get_stage_buf()
                stage[: self._block_size] = row
                stage[self._block_size :] = 0
                src_ptr = int(stage.ctypes.data)

            self._dev_pool.write_host(
                self._slot_lba(slot), self._slot_blocks, src_ptr, self._fua
            )

            with self._index_lock:
                self._inflight_stores.discard(key)
                if key in self._entries:
                    # Another store raced and won; return our extra slot on unpin.
                    self._retired_slots.add(slot)
                else:
                    self._entries[key] = (slot, crc)
                    self._dev_pool.add_bytes(self._aligned_bytes)
                    self._stores_ok += 1
                self._unpin_slot_locked(slot)
                slot = None
        except BaseException:
            with self._index_lock:
                self._inflight_stores.discard(key)
                if slot is not None:
                    self._retired_slots.add(slot)
                    self._unpin_slot_locked(slot)
            raise

    def _load_one(self, key: OffloadKey, block_id: int) -> None:
        with self._index_lock:
            entry = self._entries.get(key)
            if entry is None:
                raise KeyError(f"MFlashKV block evicted before load: {key!r}")
            slot, expected_crc = entry
            self._entries.move_to_end(key)
            self._pin_slot_locked(slot)

        try:
            if self._is_4k_aligned:
                dst_ptr = self._kv_base_ptr + block_id * self._block_size
                self._dev_pool.read_host(
                    self._slot_lba(slot), self._slot_blocks, dst_ptr
                )
            else:
                stage = self._get_stage_buf()
                self._dev_pool.read_host(
                    self._slot_lba(slot), self._slot_blocks, int(stage.ctypes.data)
                )
                self._kv_arr[block_id] = stage[: self._block_size]

            if self._verify_crc:
                actual_crc = int(_crc32_fn(memoryview(self._kv_arr[block_id])))
                if actual_crc != expected_crc:
                    with self._index_lock:
                        cur = self._entries.get(key)
                        if cur is not None and cur[0] == slot:
                            del self._entries[key]
                            self._dev_pool.add_bytes(-self._aligned_bytes)
                            self._retired_slots.add(slot)
                        self._crc_errors += 1
                    raise OSError(
                        f"MFlashKV CRC32 mismatch on group {self._arena.group_id} "
                        f"slot {slot}: expected={expected_crc:#x} "
                        f"actual={actual_crc:#x}"
                    )
            with self._index_lock:
                self._loads_ok += 1
        finally:
            with self._index_lock:
                self._unpin_slot_locked(slot)

    def submit_store(self, job_metadata: JobMetadata) -> None:
        n = len(job_metadata.keys)
        if n == 0:
            with self._stats_lock:
                self._skipped_finished.append(job_metadata.job_id)
            return
        with self._stats_lock:
            if (
                self._inflight_store_blocks > 0
                and self._inflight_store_blocks + n > self._max_inflight_stores
            ):
                self._backpressure_skips += 1
                self._skipped_finished.append(job_metadata.job_id)
                return
            self._inflight_store_blocks += n
            self._inflight_store_jobs[job_metadata.job_id] = n

        with self._index_lock:
            for key in job_metadata.keys:
                if key not in self._entries:
                    self._inflight_stores.add(key)

        tasks = [
            functools.partial(self._store_one, key, int(bid))
            for key, bid in zip(job_metadata.keys, job_metadata.block_ids)
        ]
        self._pool.enqueue_store(job_metadata.job_id, len(tasks), tasks)

    def submit_load(self, job_metadata: JobMetadata) -> None:
        n = len(job_metadata.keys)
        if n == 0:
            with self._stats_lock:
                self._skipped_finished.append(job_metadata.job_id)
            return
        tasks = [
            functools.partial(self._load_one, key, int(bid))
            for key, bid in zip(job_metadata.keys, job_metadata.block_ids)
        ]
        self._pool.enqueue_load(job_metadata.job_id, len(tasks), tasks)

    def get_finished_jobs(self) -> Iterable[JobResult]:
        results: list[JobResult] = []
        with self._stats_lock:
            if self._skipped_finished:
                skipped, self._skipped_finished = self._skipped_finished, []
            else:
                skipped = []
        if skipped:
            results.extend(JobResult(job_id=jid, success=True) for jid in skipped)

        for job_id, success in self._pool.get_finished():
            with self._stats_lock:
                n = self._inflight_store_jobs.pop(job_id, 0)
                if n:
                    self._inflight_store_blocks = max(
                        0, self._inflight_store_blocks - n
                    )
            results.append(JobResult(job_id=job_id, success=success))
        if results:
            self._dev_pool.maybe_log_periodic_stats()
        return results

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        deadline = getattr(self, "_shutdown_deadline", None)
        if deadline is None:
            self._pool.shutdown(wait=True)
        else:
            self._pool.shutdown(wait=True, deadline=deadline)
        logger.info(
            "MFlashKV group %d shutdown: entries=%d/%d stores=%d loads=%d "
            "evictions=%d crc_errors=%d backpressure_skips=%d",
            self._arena.group_id,
            len(self._entries),
            self._arena.num_slots,
            self._stores_ok,
            self._loads_ok,
            self._evictions,
            self._crc_errors,
            self._backpressure_skips,
        )
        self._dev_pool.release()
