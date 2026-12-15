# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for MFlashKVTierManager using an in-memory mock bridge."""

from __future__ import annotations

import ctypes
import threading
import time
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from vllm.v1.kv_offload.base import OffloadKey, ReqContext, make_offload_key
from vllm.v1.kv_offload.tiering.base import JobMetadata, JobResult
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
from vllm.v1.kv_offload.tiering.mflashkv import manager as mflash_mod
from vllm.v1.kv_offload.tiering.mflashkv.manager import (
    BLOCK_BYTES,
    MFlashKVTierManager,
    _MFlashKVDevicePool,
)

_CTX = ReqContext(req_id="test")


class _MockMFlashBridge:
    """Thread-safe in-memory raw-NVMe block device emulating libmflashkv_bridge."""

    def __init__(self, device_blocks: int = 4096) -> None:
        self.device_blocks = device_blocks
        self.storage = bytearray(device_blocks * BLOCK_BYTES)
        self._lock = threading.Lock()
        self._next_handle = 1
        self.open_handles: dict[int, dict[str, Any]] = {}
        self.closed_handles: list[int] = []
        self.read_hook: Any = None
        self.write_hook: Any = None

    def mflashkv_bridge_open(
        self,
        gpu: int,
        target_index: int,
        qid: int,
        device_path: bytes,
        chunk_blocks: int,
    ) -> int:
        with self._lock:
            h = self._next_handle
            self._next_handle += 1
            self.open_handles[h] = {
                "gpu": gpu,
                "target_index": target_index,
                "qid": qid,
                "device_path": device_path,
                "chunk_blocks": chunk_blocks,
                "blocks_read": 0,
                "blocks_written": 0,
                "bytes_read": 0,
                "bytes_written": 0,
                "batches_submitted": 0,
                "total_read_ns": 0,
                "total_write_ns": 0,
            }
            return h

    def mflashkv_bridge_close(self, handle: int) -> int:
        with self._lock:
            self.open_handles.pop(handle, None)
            self.closed_handles.append(handle)
            return 0

    def mflashkv_bridge_read_host(
        self,
        handle: int,
        first_block: int,
        block_count: int,
        host_dst: ctypes.c_void_p,
    ) -> int:
        if self.read_hook is not None:
            self.read_hook(first_block, block_count)
        start = first_block * BLOCK_BYTES
        nbytes = block_count * BLOCK_BYTES
        if first_block < 0 or first_block + block_count > self.device_blocks:
            return -22
        with self._lock:
            data = bytes(self.storage[start : start + nbytes])
            st = self.open_handles[handle]
            st["blocks_read"] += block_count
            st["bytes_read"] += nbytes
            st["batches_submitted"] += 1
            st["total_read_ns"] += 1000
        assert host_dst.value is not None
        ctypes.memmove(host_dst.value, data, nbytes)
        return 0

    def mflashkv_bridge_write_host(
        self,
        handle: int,
        first_block: int,
        block_count: int,
        host_src: ctypes.c_void_p,
        fua: int,
    ) -> int:
        if self.write_hook is not None:
            self.write_hook(first_block, block_count, fua)
        start = first_block * BLOCK_BYTES
        nbytes = block_count * BLOCK_BYTES
        if first_block < 0 or first_block + block_count > self.device_blocks:
            return -22
        assert host_src.value is not None
        buf = ctypes.string_at(host_src.value, nbytes)
        with self._lock:
            self.storage[start : start + nbytes] = buf
            st = self.open_handles[handle]
            st["blocks_written"] += block_count
            st["bytes_written"] += nbytes
            st["batches_submitted"] += 1
            st["total_write_ns"] += 1000
        return 0

    def mflashkv_bridge_get_stats(self, handle: int, out_ptr: Any) -> int:
        with self._lock:
            st = self.open_handles[handle]
            out = out_ptr._obj
            out.blocks_read = st["blocks_read"]
            out.blocks_written = st["blocks_written"]
            out.bytes_read = st["bytes_read"]
            out.bytes_written = st["bytes_written"]
            out.batches_submitted = st["batches_submitted"]
            out.total_read_ns = st["total_read_ns"]
            out.total_write_ns = st["total_write_ns"]
            out.block_count = self.device_blocks
            out.depth = 256
            out.chunk_blocks = st["chunk_blocks"]
        return 0


def _make_key(n: int) -> OffloadKey:
    return make_offload_key(n.to_bytes(8, "big"), 0)


def _make_job(
    job_id: int,
    keys: list[OffloadKey],
    block_ids: list[int],
    *,
    is_promotion: bool = False,
) -> JobMetadata:
    return JobMetadata(
        job_id=job_id,
        keys=keys,
        block_ids=np.array(block_ids, dtype=np.int64),
        is_promotion=is_promotion,
        req_context=_CTX,
    )


def _drain(
    tier: MFlashKVTierManager, expected: int, timeout_s: float = 5.0
) -> list[JobResult]:
    results: list[JobResult] = []
    deadline = time.monotonic() + timeout_s
    while len(results) < expected and time.monotonic() < deadline:
        results.extend(tier.get_finished_jobs())
        if len(results) < expected:
            time.sleep(0.005)
    assert len(results) == expected, f"Expected {expected} jobs, got {results}"
    return results


def _make_spec(*, grouped: bool = False) -> MagicMock:
    spec = MagicMock()
    spec.vllm_config.parallel_config.world_size = 4 if grouped else 1
    spec.block_size_factor = 1
    spec.num_blocks = 16
    if grouped:
        spec.partition_by_group = True
        spec.cpu_group_page_sizes = {0: 4096, 1: 2048}
        spec.cpu_group_num_blocks = {0: 16, 1: 8}
        spec.cpu_state_groups = {1}
        spec.gpu_block_size = {0: 16, 1: 16}
    else:
        spec.partition_by_group = False
        spec.gpu_block_size = 16
    return spec


@pytest.fixture(autouse=True)
def _clean_registry():
    _MFlashKVDevicePool._registry.clear()
    yield
    _MFlashKVDevicePool._registry.clear()


@pytest.mark.parametrize("block_bytes", [8192, 6000])
def test_store_load_roundtrip_and_factory(
    monkeypatch: pytest.MonkeyPatch, block_bytes: int
) -> None:
    bridge = _MockMFlashBridge(device_blocks=1024)
    monkeypatch.setattr(mflash_mod, "_load_bridge_lib", lambda _path=None: bridge)

    cpu_pool: np.ndarray = np.zeros((4, block_bytes), dtype=np.uint8)
    rng = np.random.default_rng(42)
    expected0 = rng.integers(0, 256, size=block_bytes, dtype=np.uint8)
    expected1 = rng.integers(0, 256, size=block_bytes, dtype=np.uint8)
    cpu_pool[0] = expected0
    cpu_pool[1] = expected1

    tier = SecondaryTierFactory.create_secondary_tier(
        tier_config={
            "type": "mflashkv",
            "max_size_bytes": 256 * BLOCK_BYTES,
            "device": "/dev/mflashkv_mock",
            "num_queues": 2,
            "n_read_threads": 2,
            "n_write_threads": 2,
        },
        primary_kv_view=memoryview(cpu_pool),
        offloading_spec=_make_spec(grouped=False),
    )
    assert isinstance(tier, MFlashKVTierManager)
    try:
        k0, k1 = _make_key(10), _make_key(11)
        assert tier.lookup(k0, _CTX) is False
        tier.submit_store(_make_job(1, [k0, k1], [0, 1]))
        res = _drain(tier, 1)
        assert res == [JobResult(job_id=1, success=True)]
        assert tier.lookup(k0, _CTX) is True
        assert tier.lookup(k1, _CTX) is True

        # Wipe primary slots and promote back into slots 2 and 3.
        cpu_pool[2] = 0
        cpu_pool[3] = 0
        tier.submit_load(_make_job(2, [k0, k1], [2, 3], is_promotion=True))
        res = _drain(tier, 1)
        assert res == [JobResult(job_id=2, success=True)]
        np.testing.assert_array_equal(cpu_pool[2], expected0)
        np.testing.assert_array_equal(cpu_pool[3], expected1)

        stats = tier._dev_pool.get_aggregate_stats()
        assert stats["blocks_written"] > 0
        assert stats["blocks_read"] > 0
        assert tier._cache._bytes == 2 * tier._aligned_bytes
    finally:
        tier.shutdown()
    assert len(bridge.open_handles) == 0
    assert len(bridge.closed_handles) == 2


def test_crc_corruption_evicts_slot_and_fails_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = _MockMFlashBridge(device_blocks=256)
    monkeypatch.setattr(mflash_mod, "_load_bridge_lib", lambda _path=None: bridge)

    cpu_pool: np.ndarray = np.zeros((2, 8192), dtype=np.uint8)
    cpu_pool[0] = np.arange(8192, dtype=np.uint8)
    tier = MFlashKVTierManager(
        offloading_spec=_make_spec(grouped=False),
        primary_kv_view=memoryview(cpu_pool),
        tier_type="mflashkv",
        max_size_bytes=16 * BLOCK_BYTES,
        n_read_threads=1,
        n_write_threads=1,
        verify_crc=True,
    )
    try:
        k0 = _make_key(1)
        tier.submit_store(_make_job(1, [k0], [0]))
        assert _drain(tier, 1) == [JobResult(job_id=1, success=True)]

        # Flip a byte directly in the mock NVMe backing store.
        slot, _ = tier._entries[k0]
        corrupt_off = tier._slot_lba(slot) * BLOCK_BYTES + 123
        bridge.storage[corrupt_off] ^= 0xFF

        tier.submit_load(_make_job(2, [k0], [1], is_promotion=True))
        res = _drain(tier, 1)
        assert res == [JobResult(job_id=2, success=False)]
        assert tier._crc_errors == 1
        assert tier.lookup(k0, _CTX) is False
        assert tier._cache._bytes == 0
        # Retired slot must be returned to free list once unpinned.
        assert slot in tier._free_slots
        assert slot not in tier._pinned_slots
    finally:
        tier.shutdown()


def test_lru_eviction_and_pinned_slot_protection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = _MockMFlashBridge(device_blocks=256)
    monkeypatch.setattr(mflash_mod, "_load_bridge_lib", lambda _path=None: bridge)

    # Exactly 2 slots of 4096 bytes each.
    cpu_pool: np.ndarray = np.zeros((4, BLOCK_BYTES), dtype=np.uint8)
    for i in range(4):
        cpu_pool[i] = i + 1

    tier = MFlashKVTierManager(
        offloading_spec=_make_spec(grouped=False),
        primary_kv_view=memoryview(cpu_pool),
        tier_type="mflashkv",
        max_size_bytes=2 * BLOCK_BYTES,
        n_read_threads=1,
        n_write_threads=1,
    )
    try:
        k0, k1, k2 = _make_key(1), _make_key(2), _make_key(3)
        tier.submit_store(_make_job(1, [k0], [0]))
        _drain(tier, 1)
        tier.submit_store(_make_job(2, [k1], [1]))
        _drain(tier, 1)

        # Touch k0 so k1 becomes the LRU victim.
        tier.touch([k0], _CTX)
        tier.submit_store(_make_job(3, [k2], [2]))
        _drain(tier, 1)
        assert tier.lookup(k0, _CTX) is True
        assert tier.lookup(k1, _CTX) is False
        assert tier.lookup(k2, _CTX) is True
        assert tier._evictions == 1

        # Block a load on k0 (which is now LRU) and store k3; k2 must be evicted
        # instead of the pinned k0 slot.
        load_entered = threading.Event()
        release_load = threading.Event()

        def _pause_read(_lba: int, _cnt: int) -> None:
            load_entered.set()
            release_load.wait(timeout=5.0)

        bridge.read_hook = _pause_read
        tier.submit_load(_make_job(4, [k0], [3], is_promotion=True))
        assert load_entered.wait(timeout=5.0)

        k3 = _make_key(4)
        tier.submit_store(_make_job(5, [k3], [2]))
        res_store = _drain(tier, 1)
        assert res_store == [JobResult(job_id=5, success=True)]

        release_load.set()
        res_load = _drain(tier, 1)
        assert res_load == [JobResult(job_id=4, success=True)]
        assert tier.lookup(k0, _CTX) is True
        assert tier.lookup(k2, _CTX) is False
        assert tier.lookup(k3, _CTX) is True
    finally:
        tier.shutdown()


def test_grouped_multi_arena_disjoint_lba_and_clamping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Device has 128 blocks total; start at base_lba=32 -> 96 blocks free.
    bridge = _MockMFlashBridge(device_blocks=128)
    monkeypatch.setattr(mflash_mod, "_load_bridge_lib", lambda _path=None: bridge)

    spec = _make_spec(grouped=True)
    # world_size=4: group 0 page=16384B (4 blocks), group 1 page=8192B (2 blocks).
    pool0: np.ndarray = np.zeros((2, 16384), dtype=np.uint8)
    pool1: np.ndarray = np.zeros((2, 8192), dtype=np.uint8)
    pool0[0] = 0xAA
    pool1[0] = 0x55

    # Request 1000 blocks (far above 96 free) -> clamps to 96 blocks.
    t0 = MFlashKVTierManager(
        offloading_spec=spec,
        primary_kv_view=memoryview(pool0),
        tier_type="mflashkv",
        max_size_bytes=1000 * BLOCK_BYTES,
        base_lba=32,
        n_read_threads=1,
        n_write_threads=1,
    )
    t1 = MFlashKVTierManager(
        offloading_spec=spec,
        primary_kv_view=memoryview(pool1),
        tier_type="mflashkv",
        max_size_bytes=1000 * BLOCK_BYTES,
        base_lba=32,
        n_read_threads=1,
        n_write_threads=1,
    )
    try:
        assert t0._dev_pool is t1._dev_pool
        assert t0._cache is t1._cache
        a0, a1 = t0._arena, t1._arena
        assert a0.base_lba == 32
        assert a0.base_lba + a0.num_slots * a0.slot_blocks <= a1.base_lba
        assert a1.base_lba + a1.num_slots * a1.slot_blocks <= 128
        assert a0.is_state is False
        assert a1.is_state is True

        k0, k1 = _make_key(100), _make_key(200)
        t0.submit_store(_make_job(1, [k0], [0]))
        t1.submit_store(_make_job(2, [k1], [0]))
        assert _drain(t0, 1) == [JobResult(job_id=1, success=True)]
        assert _drain(t1, 1) == [JobResult(job_id=2, success=True)]

        t0.submit_load(_make_job(3, [k0], [1], is_promotion=True))
        t1.submit_load(_make_job(4, [k1], [1], is_promotion=True))
        assert _drain(t0, 1) == [JobResult(job_id=3, success=True)]
        assert _drain(t1, 1) == [JobResult(job_id=4, success=True)]
        assert np.all(pool0[1] == 0xAA)
        assert np.all(pool1[1] == 0x55)
        assert t0._cache._bytes == (a0.slot_blocks + a1.slot_blocks) * BLOCK_BYTES
    finally:
        t0.shutdown()
        # Shared pool stays open until second group releases.
        assert len(bridge.open_handles) == 2
        t1.shutdown()
        assert len(bridge.open_handles) == 0


def test_store_backpressure_skips_excess_jobs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = _MockMFlashBridge(device_blocks=128)
    monkeypatch.setattr(mflash_mod, "_load_bridge_lib", lambda _path=None: bridge)

    write_started = threading.Event()
    release_write = threading.Event()

    def _slow_write(_lba: int, _cnt: int, _fua: int) -> None:
        write_started.set()
        release_write.wait(timeout=5.0)

    bridge.write_hook = _slow_write

    cpu_pool: np.ndarray = np.zeros((4, BLOCK_BYTES), dtype=np.uint8)
    tier = MFlashKVTierManager(
        offloading_spec=_make_spec(grouped=False),
        primary_kv_view=memoryview(cpu_pool),
        tier_type="mflashkv",
        max_size_bytes=32 * BLOCK_BYTES,
        n_read_threads=1,
        n_write_threads=1,
        max_inflight_stores=2,
    )
    try:
        tier.submit_store(_make_job(1, [_make_key(1), _make_key(2)], [0, 1]))
        assert write_started.wait(timeout=5.0)

        # Exceeds max_inflight_stores=2 while job 1 is still in flight -> skipped
        # immediately so decode never blocks.
        tier.submit_store(_make_job(2, [_make_key(3)], [2]))
        res_skip = _drain(tier, 1)
        assert res_skip == [JobResult(job_id=2, success=True)]
        assert tier._backpressure_skips == 1
        assert tier.lookup(_make_key(3), _CTX) is False

        release_write.set()
        res_ok = _drain(tier, 1)
        assert res_ok == [JobResult(job_id=1, success=True)]
        assert tier.lookup(_make_key(1), _CTX) is True
    finally:
        tier.shutdown()


def test_config_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    bridge = _MockMFlashBridge(device_blocks=64)
    monkeypatch.setattr(mflash_mod, "_load_bridge_lib", lambda _path=None: bridge)

    cpu_pool: np.ndarray = np.zeros((2, BLOCK_BYTES), dtype=np.uint8)
    spec = _make_spec(grouped=False)

    bad_configs: list[dict[str, Any]] = [
        {"max_size_bytes": 0},
        {"max_size_bytes": True},
        {"max_size_bytes": 16 * BLOCK_BYTES, "num_queues": 0},
        {"max_size_bytes": 16 * BLOCK_BYTES, "base_qid": 0},
        {"max_size_bytes": 16 * BLOCK_BYTES, "base_lba": -1},
        {"max_size_bytes": 16 * BLOCK_BYTES, "base_lba": 64},
        {"max_size_bytes": 16 * BLOCK_BYTES, "n_read_threads": 0, "n_write_threads": 0},
        {"max_size_bytes": 16 * BLOCK_BYTES, "verify_crc": 1},
        {"max_size_bytes": 16 * BLOCK_BYTES, "fua": "yes"},
        {"max_size_bytes": 16 * BLOCK_BYTES, "device": ""},
    ]
    for cfg in bad_configs:
        with pytest.raises(ValueError):
            MFlashKVTierManager(
                offloading_spec=spec,
                primary_kv_view=memoryview(cpu_pool),
                tier_type="mflashkv",
                **cfg,
            )

    with pytest.raises(TypeError):
        SecondaryTierFactory.create_secondary_tier(
            tier_config={
                "type": "mflashkv",
                "max_size_bytes": 16 * BLOCK_BYTES,
                "unknown_key": 123,
            },
            primary_kv_view=memoryview(cpu_pool),
            offloading_spec=spec,
        )
