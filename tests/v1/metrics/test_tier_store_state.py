# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU-KV tiering reports CPU pool and SSD tier bytes in store state."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from vllm.v1.kv_offload.base import make_offload_key
from vllm.v1.kv_offload.cpu.manager import GroupedCPUOffloadingManager
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)
from vllm.v1.metrics.store import StoreMetrics

ROW = 4096


def tiering(num_blocks, group, cache=None):
    region = MagicMock()
    region._row_stride = ROW
    primary = CPUPrimaryTierOffloadingManager(num_blocks, region)
    tier = SimpleNamespace(_cache=cache) if cache is not None else None
    manager = TieringOffloadingManager(primary, [])
    if tier is not None:
        manager.secondary_tiers = [tier]
    primary._allocate_blocks([make_offload_key(b"k%d" % i, group) for i in range(3)])
    return manager


def export(manager):
    return StoreMetrics().export(1e9, manager=manager)["gauges"]


def test_grouped_tiering_reports_kinds_and_shared_ssd_once():
    cache = SimpleNamespace(_bytes=7000, max_size_bytes=50000)
    manager = GroupedCPUOffloadingManager(
        {0: tiering(10, 0, cache), 1: tiering(4, 1, cache)}, state_groups={1}
    )
    gauges = export(manager)
    assert gauges["unified_region_bytes"] == 14 * ROW
    assert gauges["unified_allocated_main_bytes"] == 3 * ROW
    assert gauges["unified_allocated_state_bytes"] == 3 * ROW
    assert gauges["unified_ssd_bytes"] == 7000
    assert gauges["unified_ssd_capacity_bytes"] == 50000


def test_ungrouped_tiering_reports_total_and_no_ssd_without_tier():
    gauges = export(tiering(10, 0))
    assert gauges["unified_region_bytes"] == 10 * ROW
    assert gauges["unified_allocated_main_bytes"] == 3 * ROW
    assert "unified_ssd_bytes" not in gauges


def test_host_kv_snapshot_exports_ssd_capacity(tmp_path):
    from tests.v1.kv_offload.test_unified_ssd_transactions import UnitEnv

    env = UnitEnv(tmp_path)
    try:
        snapshot = env.store.snapshot()
        assert snapshot["ssd_capacity_bytes"] == env.store.cache.max_size_bytes
        assert snapshot["ssd_bytes"] == env.store.cache._bytes
    finally:
        env.ssd.close(io_grace_s=2)
