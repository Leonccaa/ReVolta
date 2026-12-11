# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU-KV tiering reports CPU pool and SSD tier bytes in store state."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm.v1.kv_offload.base import make_offload_key
from vllm.v1.kv_offload.cpu.manager import (
    CPUOffloadingManager,
    GroupedCPUOffloadingManager,
)
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringGroupedOffloadingManager,
    TieringOffloadingManager,
)
from vllm.v1.metrics.store import StoreMetrics

ROW = 4096


def tiering(num_blocks, group, cache=None):
    region = MagicMock()
    region._row_stride = ROW
    primary = CPUPrimaryTierOffloadingManager(num_blocks, region)
    tier = SimpleNamespace(_cache=cache, tier_type="fs") if cache else None
    manager = TieringOffloadingManager(primary, [])
    if tier is not None:
        manager.secondary_tiers = [tier]
    primary._allocate_blocks([make_offload_key(b"k%d" % i, group) for i in range(3)])
    return manager


def export(manager):
    return StoreMetrics().export(1e9, manager=manager)["gauges"]


def test_grouped_tiering_reports_kinds_and_shared_ssd_once():
    cache = SimpleNamespace(_bytes=7000, max_size_bytes=50000)
    manager = TieringGroupedOffloadingManager(
        {0: tiering(10, 0, cache), 1: tiering(4, 1, cache)}, state_groups={1}
    )
    gauges = export(manager)
    assert gauges["unified_region_bytes"] == 14 * ROW
    assert gauges["unified_allocated_main_bytes"] == 3 * ROW
    assert gauges["unified_allocated_state_bytes"] == 3 * ROW
    assert gauges["unified_allocated_draft_bytes"] == 0
    assert gauges["unified_ssd_bytes"] == 7000
    assert gauges["unified_ssd_capacity_bytes"] == 50000


def test_ungrouped_tiering_reports_total_and_no_ssd_without_tier():
    gauges = export(tiering(10, 0))
    assert gauges["unified_region_bytes"] == 10 * ROW
    assert gauges["unified_allocated_main_bytes"] == 3 * ROW
    assert gauges["unified_allocated_state_bytes"] == 0
    assert gauges["unified_allocated_draft_bytes"] == 0
    assert "unified_ssd_bytes" not in gauges
    assert not any("revolta_fs_enabled" in k for k in gauges)


def test_host_kv_snapshot_exports_ssd_capacity(tmp_path):
    from tests.v1.kv_offload.test_unified_ssd_transactions import UnitEnv

    env = UnitEnv(tmp_path)
    try:
        snapshot = env.store.snapshot()
        assert snapshot["ssd_capacity_bytes"] == env.store.cache.max_size_bytes
        assert snapshot["ssd_bytes"] == env.store.cache._bytes
    finally:
        env.ssd.close(io_grace_s=2)


def test_host_kv_revolta_fs_enabled_per_tier(tmp_path):
    from tests.v1.kv_offload.test_unified_ssd_transactions import UnitEnv

    env = UnitEnv(tmp_path)
    try:
        out = StoreMetrics().export(1e9, manager=env.manager)
        assert out["gauges"]["unified_revolta_fs_enabled_main"] == 1
        assert out["gauges"]["unified_revolta_fs_enabled_component"] == 1
        assert out["revolta_fs_disabled"] == {}
    finally:
        env.ssd.close(io_grace_s=2)


@pytest.mark.parametrize("change", ["none", "mtime", "moved"])
def test_host_kv_startup_reports_disabled_ssd(tmp_path, change):
    """Startup path: create_host_page_ssd, then EngineCore's attach condition."""
    import os
    import shutil
    from pathlib import Path
    from uuid import uuid4

    from tests.v1.kv_offload.test_host_page_ssd import options
    from tests.v1.kv_offload.test_unified_units import manager
    from vllm.v1.kv_offload.host import persist
    from vllm.v1.kv_offload.host.page_table import HostPageTable
    from vllm.v1.kv_offload.host.region import HostRegionLayout, HostRegionOwner

    spec, _ = options(tmp_path / "kv")
    model = Path(spec.vllm_config.model_config.model)
    if change == "mtime":
        stat = (model / "model.safetensors").stat()
        os.utime(
            model / "model.safetensors",
            ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9),
        )
    elif change == "moved":
        moved = tmp_path / "remounted"
        shutil.copytree(model, moved, copy_function=shutil.copy2)
        spec.vllm_config.model_config.model = str(moved)
    unified = manager(pages=6, workers=4)
    unified.spec.vllm_config = spec.vllm_config
    layout = HostRegionLayout(uuid4().hex, 6, 4, 256, (64, 64))
    HostRegionOwner(layout)
    region = layout.open(None)
    try:
        table = HostPageTable(layout.num_pages, num_workers=4)
        ssd = persist.create_host_page_ssd(
            spec.vllm_config, spec.kv_cache_config, table, region, layout
        )
        if ssd is not None:
            unified.attach_ssd(ssd)
        try:
            out = StoreMetrics().export(1e9, manager=unified)
        finally:
            if ssd is not None:
                ssd.close(io_grace_s=2)
    finally:
        region.cleanup()
    gauges, reasons = out["gauges"], out["revolta_fs_disabled"]
    if change == "none":
        assert ssd is not None
        assert gauges["unified_revolta_fs_enabled_main"] == 1
        assert gauges["unified_revolta_fs_enabled_component"] == 1
        assert reasons == {}
        return
    assert ssd is None
    assert gauges["unified_revolta_fs_enabled_main"] == 0
    assert gauges["unified_revolta_fs_enabled_component"] == 0
    assert set(reasons) == {"main", "component"}
    assert reasons["main"] == reasons["component"]
    expected = {
        "mtime": "model.safetensors: mtime_ns changed",
        "moved": "target: manifest root",
    }[change]
    assert expected in reasons["main"]


def test_plain_grouped_cpu_export_has_no_tier_bytes():
    manager = GroupedCPUOffloadingManager(
        {0: CPUOffloadingManager(4), 1: CPUOffloadingManager(4)}
    )
    assert "unified_region_bytes" not in export(manager)


def test_tiering_ram_used_sums_in_dashboard_panel():
    import json
    import shutil
    import subprocess
    from pathlib import Path

    import pytest

    if shutil.which("node") is None:
        pytest.skip("node not available")
    static = Path(__file__).parents[3] / "vllm/entrypoints/serve/dashboard/static"
    cache = SimpleNamespace(_bytes=1, max_size_bytes=2)
    grouped = TieringGroupedOffloadingManager(
        {0: tiering(10, 0, cache), 1: tiering(4, 1, cache)}, state_groups={1}
    )
    for manager, expected in ((grouped, 6 * ROW), (tiering(10, 0), 3 * ROW)):
        text = "".join(
            f'vllm:store_state{{metric="{k}"}} {v}\n'
            for k, v in export(manager).items()
        )
        script = (
            f"import {{makeSnapshot}} from '{(static / 'metrics.mjs').as_uri()}';"
            "console.log(JSON.stringify("
            f"makeSnapshot({json.dumps(text)}, 1).v.ramUsed));"
        )
        out = subprocess.run(
            ["node", "--input-type=module", "-e", script],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert json.loads(out) == expected
