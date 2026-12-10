# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""get_manager removes the CPU offload region name right after mapping (#51)."""

import logging
import multiprocessing
import os
import signal
from types import SimpleNamespace

import pytest

from vllm.v1.kv_offload.cpu import shared_offload_region as shared
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion

pytestmark = pytest.mark.cpu_test
WORLD = 2
BLOCKS = 4
CPU_PAGE = 4096


@pytest.fixture
def shm_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(shared, "_SHM_DIR", tmp_path)
    return tmp_path


def _region(instance_id: str, rank: int) -> SharedOffloadRegion:
    # Same constructor the spec uses on workers (create_handlers).
    return SharedOffloadRegion(
        instance_id=instance_id,
        total_size_bytes=CPU_PAGE * WORLD * BLOCKS,
        num_blocks=BLOCKS,
        rank=rank,
        num_workers=WORLD,
        cpu_page_size=CPU_PAGE,
    )


def _spec(instance_id: str, partition_by_group: bool):
    from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

    spec = object.__new__(TieringOffloadingSpec)
    spec.partition_by_group = partition_by_group
    spec.unified_host = False
    spec._manager = None
    spec._scheduler_mmap = None
    spec.vllm_config = SimpleNamespace(
        instance_id=instance_id,
        parallel_config=SimpleNamespace(world_size=WORLD, rank=0),
        kv_events_config=None,
    )
    spec.cpu_page_size_per_worker = CPU_PAGE
    spec.num_blocks = BLOCKS
    spec.block_size_factor = 1
    spec.eviction_policy = "lru"
    spec.secondary_tier_configs = []
    spec.extra_config = {}
    if partition_by_group:
        spec.cpu_group_page_sizes = {0: CPU_PAGE, 1: CPU_PAGE // 2}
        spec.cpu_group_num_blocks = {g: BLOCKS for g in (0, 1)}
        spec.cpu_state_groups = set()
    return spec


@pytest.mark.parametrize("partition_by_group", [False, True])
def test_get_manager_unlinks_regions_immediately(shm_dir, partition_by_group):
    """After get_manager the backing names are gone and the worker-side
    mappings still read data the scheduler side wrote."""
    instance_id = "unlink-mgr"
    spec = _spec(instance_id, partition_by_group)
    if partition_by_group:
        workers = [spec._create_group_regions(rank) for rank in range(WORLD)]
        paths = [
            shm_dir / f"vllm_offload_{instance_id}_g{group}.mmap" for group in (0, 1)
        ]
    else:
        workers = [
            {0: _region(instance_id, rank)}
            for rank in range(WORLD)  # type: ignore[dict-item]
        ]
        paths = [shm_dir / f"vllm_offload_{instance_id}.mmap"]
    try:
        assert all(path.exists() for path in paths)
        manager = spec.get_manager()
        try:
            for path in paths:
                assert not path.exists()
            for group in (0, 1) if partition_by_group else (0,):
                page = (
                    spec.cpu_group_page_sizes[group] if partition_by_group else CPU_PAGE
                )
                row_stride = page * WORLD
                tier = (
                    manager.managers[group].primary_tier
                    if partition_by_group
                    else manager.primary_tier
                )
                view = tier.get_kv_memoryview().cast("B")
                # Scheduler -> worker, one direction, block 1.
                start = row_stride
                view[start : start + page] = bytes([group + 1]) * page
                for rank in range(WORLD):
                    raw = bytes(workers[rank][group].mmap_obj[start : start + page])
                    assert raw == bytes([group + 1]) * page
        finally:
            manager.shutdown()
    finally:
        for regions in workers:
            for region in regions.values():
                region.cleanup()
        for path in paths:
            path.unlink(missing_ok=True)


def _kill_with_open_regions():
    interrupted = _region("interrupted", 0)
    workers = [_region("fully-mapped", rank) for rank in range(WORLD)]
    manager = _spec("fully-mapped", False).get_manager()
    assert interrupted.mmap_obj is not None
    assert all(worker.mmap_obj is not None for worker in workers)
    assert manager.primary_tier.get_kv_memoryview().nbytes > 0
    os.kill(os.getpid(), signal.SIGKILL)


def test_startup_warns_and_keeps_existing_backings(shm_dir, monkeypatch, caplog):
    from vllm.v1.kv_offload.tiering import spec as tiering

    child = multiprocessing.get_context("fork").Process(target=_kill_with_open_regions)
    child.start()
    child.join()
    assert child.exitcode == -signal.SIGKILL
    assert not (shm_dir / "vllm_offload_fully-mapped.mmap").exists()
    stale_path = shm_dir / "vllm_offload_interrupted.mmap"
    live_path = shm_dir / "vllm_offload_other.mmap"
    live = _region("other", 0)
    # A peer can map the current engine's region before rank 0 starts.
    peer = _region("current", 1)
    monkeypatch.setattr(shared.logger, "propagate", True)
    caplog.set_level(logging.WARNING, logger=shared.logger.name)
    caplog.clear()
    monkeypatch.setattr(tiering.torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(
        tiering, "CpuGpuOffloadingHandlers", lambda **kw: kw["mmap_region"]
    )
    try:
        used_bytes = (stale_path.stat().st_blocks + live_path.stat().st_blocks) * 512
        assert used_bytes > 0
        worker = _spec("current", False).create_handlers(None)
        try:
            assert stale_path.exists()
            assert live_path.exists()
            assert len(caplog.records) == 1
            message = caplog.messages[0]
            assert str(shm_dir) in message
            assert f"{used_bytes:,} bytes" in message
            assert "rm --" in message
        finally:
            worker.cleanup()
    finally:
        peer.cleanup()
        live.cleanup()
