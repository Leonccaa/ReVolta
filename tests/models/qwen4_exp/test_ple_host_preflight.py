# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
from functools import partial
from types import SimpleNamespace as NS

import pytest
import torch

import vllm.models.qwen4_exp.common.ple as ple
from tests.utils import set_lazy_env
from vllm.config.kernel import LongContextKVConfig
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpPinnedHostEmbedding
from vllm.revolta_profiles.qwen_qsa import _apply_sm70_qwen38_hybrid_ple_defaults

GIB = 1 << 30


@pytest.fixture
def numa_paths(monkeypatch, tmp_path):
    root = tmp_path / "cgroup"
    child = root / "worker"
    child.mkdir(parents=True)
    (root / "memory.max").write_text(str(320 * GIB))
    (root / "memory.current").write_text(str(32 * GIB))
    (child / "cpuset.mems.effective").write_text("0\n")
    membership = tmp_path / "cgroup-membership"
    membership.write_text("0::/worker\n")
    status = tmp_path / "status"
    status.write_text("Mems_allowed_list:\t0-1,3\n")
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemTotal: {512 << 20} kB\nMemAvailable: {300 << 20} kB\n")
    sysfs = tmp_path / "node"
    node0 = sysfs / "node0"
    node0.mkdir(parents=True)
    (sysfs / "has_memory").write_text("0-1,3\n")
    (node0 / "meminfo").write_text(
        "Node 0 MemTotal: 263947260 kB\n"
        f"Node 0 MemFree: {96 << 20} kB\n"
        f"Node 0 Active(file): {8 << 20} kB\n"
        f"Node 0 Inactive(file): {4 << 20} kB\n"
        f"Node 0 KReclaimable: {2 << 20} kB\n"
        f"Node 0 SReclaimable: {1 << 20} kB\n"
        f"Node 0 Shmem: {4 << 20} kB\n"
    )
    # Native by default: sysinfo() reports what /proc/meminfo totals.
    monkeypatch.setattr(ple, "physical_host_bytes", lambda: 512 * GIB)
    zoneinfo = tmp_path / "zoneinfo"
    quarter_gib_pages = GIB // (4 * os.sysconf("SC_PAGE_SIZE"))
    zoneinfo.write_text(
        f"Node 0, zone DMA32\n        low {2 * quarter_gib_pages}\n"
        f"        high {3 * quarter_gib_pages}\n"
        f"        managed {3 * quarter_gib_pages}\n"
        f"        protection: (0, {4 * quarter_gib_pages}, 0)\n"
        f"Node 0, zone Normal\n        low {2 * quarter_gib_pages}\n"
        f"        high {3 * quarter_gib_pages}\n"
        f"        managed {992 * quarter_gib_pages}\n"
        f"        protection: (0, 0, {2 * quarter_gib_pages})\n"
        f"Node 1, zone Normal\n        low {2 * quarter_gib_pages}\n"
        f"        high {3 * quarter_gib_pages}\n"
        f"        managed {400 * quarter_gib_pages}\n"
        "        protection: (0, 0, 0)\n"
    )
    return dict(
        root=root,
        membership=membership,
        status=status,
        sysfs=sysfs,
        zoneinfo=zoneinfo,
        meminfo=meminfo,
    )


def test_all_numa_nodes_keep_existing_preflight(numa_paths):
    child = numa_paths["root"] / "worker"
    (child / "cpuset.mems.effective").write_text("0-1,3\n")
    assert ple.preflight_host_memory(**numa_paths) == (
        320 * GIB,
        288 * GIB,
        "cgroup v2 memory.max/memory.current",
    )


@pytest.mark.parametrize("nodes", ["0", "0-1,3"])
@pytest.mark.parametrize("visible", ["max", str(320 * GIB)])
def test_outer_limit_caps_visible_headroom(monkeypatch, numa_paths, nodes, visible):
    root = numa_paths["root"]
    (root / "worker" / "cpuset.mems.effective").write_text(nodes)
    (root / "worker" / "memory.current").write_text(str(32 * GIB))
    (root / "memory.max").write_text(visible)
    set_lazy_env(monkeypatch, "VLLM_HOST_MEMORY_LIMIT_GIB", "96")
    assert ple.preflight_host_memory(**numa_paths)[:2] == (96 * GIB, 64 * GIB)
    (root / "memory.max").write_text(str(80 * GIB))
    assert ple.preflight_host_memory(**numa_paths)[:2] == (80 * GIB, 48 * GIB)


@pytest.mark.parametrize("nodes", ["0", "0-1,3"])
def test_outer_limit_at_system_root(monkeypatch, numa_paths, nodes):
    root = numa_paths["root"]
    numa_paths["membership"].write_text("0::/\n")
    (root / "cpuset.mems.effective").write_text(nodes)
    (root / "memory.max").unlink()
    (root / "memory.current").unlink()
    numa_paths["meminfo"].write_text(
        f"MemTotal: {96 << 20} kB\nMemAvailable: {80 << 20} kB\n"
    )
    set_lazy_env(monkeypatch, "VLLM_HOST_MEMORY_LIMIT_GIB", "60")
    # Without a service counter this is the remaining allowance.
    assert ple.preflight_host_memory(**numa_paths)[:2] == (60 * GIB, 60 * GIB)
    if nodes != "0":
        set_lazy_env(monkeypatch, "VLLM_HOST_MEMORY_LIMIT_GIB", "128")
        assert ple.preflight_host_memory(**numa_paths)[:2] == (96 * GIB, 80 * GIB)


def test_outer_limit_uses_service_cgroup(monkeypatch, numa_paths):
    root = numa_paths["root"]
    (root / "memory.max").unlink()
    (root / "memory.current").unlink()
    (root / "worker" / "memory.max").write_text("max")
    (root / "worker" / "memory.current").write_text(str(8 * GIB))
    (root / "worker" / "cpuset.mems.effective").write_text("0-1,3")
    set_lazy_env(monkeypatch, "VLLM_HOST_MEMORY_LIMIT_GIB", "144")
    assert ple.preflight_host_memory(**numa_paths)[:2] == (144 * GIB, 136 * GIB)


def test_nonbinding_outer_limit_keeps_numa_availability(monkeypatch, numa_paths):
    root = numa_paths["root"]
    numa_paths["membership"].write_text("0::/\n")
    (root / "cpuset.mems.effective").write_text("0")
    (root / "memory.max").unlink()
    (root / "memory.current").unlink()
    monkeypatch.setattr(ple, "physical_host_bytes", lambda: 512 * GIB)
    numa_paths["meminfo"].write_text(
        f"MemTotal: {512 << 20} kB\nMemAvailable: {105 << 20} kB\n"
    )
    set_lazy_env(monkeypatch, "VLLM_HOST_MEMORY_LIMIT_GIB", "512")
    assert ple.preflight_host_memory(**numa_paths)[1] == 106 * GIB


def test_outer_limit_excludes_shared_parent_usage(monkeypatch, numa_paths):
    root = numa_paths["root"]
    (root / "memory.max").write_text(str(256 * GIB))
    (root / "memory.current").write_text(str(120 * GIB))
    set_lazy_env(monkeypatch, "VLLM_HOST_MEMORY_LIMIT_GIB", "96")
    assert ple.preflight_host_memory(**numa_paths)[:2] == (96 * GIB, 96 * GIB)
    (root / "memory.current").write_text(str(200 * GIB))
    assert ple.preflight_host_memory(**numa_paths)[:2] == (96 * GIB, 56 * GIB)


def test_restricted_numa_node_caps_preflight(numa_paths):
    assert ple.preflight_host_memory(**numa_paths) == (
        263947260 * 1024,
        (96 - 2 + 12 - 1 + 2 - 1) * GIB,
        "NUMA nodes 0 (cpuset.mems)",
    )
    root = numa_paths["root"]
    (root / "memory.max").write_text(str(220 * GIB))
    (root / "memory.current").write_text(str(210 * GIB))
    (root / "memory.stat").write_text(f"inactive_file {90 * GIB}\n")
    assert ple.preflight_host_memory(**numa_paths) == (
        220 * GIB,
        100 * GIB,
        "NUMA nodes 0 (cpuset.mems), availability limited by cgroup v2 "
        "memory.max/memory.current",
    )


@pytest.mark.parametrize("limit", [None, "max", str(320 * GIB)])
def test_restricted_numa_uses_lxcfs_bounds(monkeypatch, numa_paths, limit):
    # An LXC container: LXCFS shows 224 GiB; sysinfo() still reports the host's memory.
    monkeypatch.setattr(ple, "physical_host_bytes", lambda: 528144624 * 1024)
    memory_max = numa_paths["root"] / "memory.max"
    if limit is not None:
        memory_max.write_text(limit)
    else:
        memory_max.unlink()
        (numa_paths["root"] / "worker" / "cpuset.mems.effective").unlink()
        numa_paths["membership"].write_text("1:cpuset:/worker\n")
        numa_paths["status"].write_text("Mems_allowed_list:\t0\n")
    numa_paths["meminfo"].write_text(
        f"MemTotal: 234881024 kB\nMemAvailable: {145 << 20} kB\n"
    )
    node_meminfo = numa_paths["sysfs"] / "node0" / "meminfo"
    node_meminfo.write_text(
        node_meminfo.read_text().replace(
            f"MemFree: {96 << 20}", f"MemFree: {160 << 20}"
        )
    )

    assert ple.preflight_host_memory(**numa_paths) == (
        224 * GIB,
        145 * GIB,
        "NUMA nodes 0 (cpuset.mems), availability limited by /proc/meminfo",
    )


def test_lxcfs_limit_close_to_host_memory_is_a_bound(monkeypatch, numa_paths):
    monkeypatch.setattr(ple, "physical_host_bytes", lambda: 2048 * GIB)
    numa_paths["meminfo"].write_text(
        f"MemTotal: {2032 << 20} kB\nMemAvailable: {50 << 20} kB\n"
    )
    assert ple.preflight_host_memory(**numa_paths) == (
        263947260 * 1024,
        50 * GIB,
        "NUMA nodes 0 (cpuset.mems), availability limited by /proc/meminfo",
    )


def test_native_meminfo_does_not_bound_a_restricted_node(monkeypatch, numa_paths):
    # A native /proc/meminfo covers every node; its MemAvailable deducts the
    # reserves of nodes this cpuset cannot use and is no bound for node 0.
    monkeypatch.setattr(ple, "physical_host_bytes", lambda: 2 * 263947260 * 1024)
    node1 = numa_paths["sysfs"] / "node1"
    node1.mkdir()
    (node1 / "meminfo").write_text(
        "Node 1 MemTotal: 263947260 kB\n"
        "Node 1 MemFree: 0 kB\n"
        "Node 1 Active(file): 0 kB\n"
        "Node 1 Inactive(file): 0 kB\n"
    )
    numa_paths["sysfs"].joinpath("has_memory").write_text("0-1\n")
    numa_paths["meminfo"].write_text(
        f"MemTotal: {2 * 263947260} kB\nMemAvailable: {105 << 20} kB\n"
    )
    assert ple.preflight_host_memory(**numa_paths) == (
        263947260 * 1024,
        106 * GIB,
        "NUMA nodes 0 (cpuset.mems)",
    )


def test_restricted_numa_ignores_memoryless_nodes(numa_paths):
    (numa_paths["root"] / "worker" / "cpuset.mems.effective").write_text("0,2\n")
    assert ple.preflight_host_memory(**numa_paths) == (
        263947260 * 1024,
        106 * GIB,
        "NUMA nodes 0 (cpuset.mems)",
    )


def test_cpuset_uses_parent_then_proc_status(numa_paths):
    root = numa_paths["root"]
    (root / "worker" / "cpuset.mems.effective").write_text("\n")
    (root / "cpuset.mems.effective").write_text("0\n")
    assert ple.preflight_host_memory(**numa_paths)[2] == "NUMA nodes 0 (cpuset.mems)"

    (root / "cpuset.mems.effective").unlink()
    numa_paths["status"].write_text("Mems_allowed_list:\t0,3\n")
    sysfs = numa_paths["sysfs"]
    node3 = sysfs / "node3"
    node3.mkdir()
    (node3 / "meminfo").write_text(
        f"Node 3 MemTotal: {64 << 20} kB\n"
        f"Node 3 MemFree: {23 << 20} kB\n"
        f"Node 3 Active(file): {2 << 20} kB\n"
        "Node 3 Inactive(file): 0 kB\n"
        f"Node 3 SReclaimable: {1 << 20} kB\n"
    )
    numa_paths["zoneinfo"].unlink()
    assert ple.preflight_host_memory(**numa_paths) == (
        263947260 * 1024 + 64 * GIB,
        (96 + 12 + 2 + 23 + 2 + 1) * GIB,
        "NUMA nodes 0,3 (cpuset.mems)",
    )


def test_missing_has_memory_keeps_existing_preflight(numa_paths):
    sysfs = numa_paths["sysfs"]
    (sysfs / "has_memory").rename(sysfs / "online")
    assert ple.preflight_host_memory(**numa_paths) == (
        320 * GIB,
        288 * GIB,
        "cgroup v2 memory.max/memory.current",
    )


def test_derived_ple_budget_uses_the_restricted_node(monkeypatch, numa_paths):
    from vllm.models.qwen4_exp.nvidia import ple_layer

    monkeypatch.setattr(
        ple_layer, "numa_host_memory", partial(ple.numa_host_memory, **numa_paths)
    )
    parallel = NS(
        tensor_parallel_size=4, local_world_size=4, data_parallel_size_local=1
    )
    monkeypatch.setattr(
        ple_layer, "get_current_vllm_config", lambda: NS(parallel_config=parallel)
    )
    set_lazy_env(monkeypatch, "VLLM_QWEN4EXP_PLE_HOST_RESERVE_GIB", None)
    layer = Qwen4ExpPinnedHostEmbedding.__new__(Qwen4ExpPinnedHostEmbedding)
    assert layer._cap_derived_host_budget(32 * GIB) == (106 - 8) * GIB // 4


@pytest.mark.parametrize("mode", [None, "warn", "off"])
def test_numa_shortage_without_ple(monkeypatch, caplog, numa_paths, mode):
    set_lazy_env(monkeypatch, "VLLM_HOST_MEMORY_PREFLIGHT", mode)
    set_lazy_env(monkeypatch, "VLLM_HOST_MEMORY_WORKER_RESERVE_GIB", "2")
    set_lazy_env(monkeypatch, "VLLM_QWEN4EXP_PLE_HOST_RESERVE_GIB", None)
    monkeypatch.setattr(
        ple, "preflight_host_memory", partial(ple.preflight_host_memory, **numa_paths)
    )
    config = NS(
        kernel_config=NS(
            long_context_kv=LongContextKVConfig(enabled=True, host_store_gib=107)
        )
    )

    def check():
        ple.check_ple_host_share(
            NS(), 2, cpu_kv_bytes=ple.cpu_kv_offload_bytes(config), local_worker_count=4
        )

    if mode is None:
        with pytest.raises(RuntimeError) as excinfo:
            check()
        message = str(excinfo.value)
    else:
        check()
        if mode == "off":
            assert "Host memory preflight" not in caplog.text
            return
        assert caplog.records[-1].levelname == "WARNING"
        message = caplog.records[-1].getMessage()
    for detail in (
        "NUMA nodes 0 (cpuset.mems)",
        "106.0 GiB available, 123.0 GiB required",
        "PLE configured upper bound 0.0 GiB",
        "CPU KV pool 107.0 GiB total",
        "reserve 8.0 GiB",
        "worker reserve 8.0 GiB (2.0 GiB x 4 local workers)",
        "host_store_gib",
        "VLLM_HOST_MEMORY_WORKER_RESERVE_GIB=2.0",
        "VLLM_QWEN4EXP_PLE_HOST_RESERVE_GIB=None",
        "/dev/shm/vllm_offload_host_v2_*",
        "VLLM_HOST_MEMORY_PREFLIGHT=warn or off",
    ):
        assert detail in message
    assert "VLLM_QWEN4EXP_PLE_HOST_GIB" not in message


def test_cgroup_limit_and_current_include_tighter_parent(tmp_path):
    root = tmp_path / "cgroup"
    child = root / "worker"
    child.mkdir(parents=True)
    membership = tmp_path / "membership"
    membership.write_text("0::/worker\n")
    for directory, limit, current in [(root, 128, 32), (child, 200, 10)]:
        (directory / "memory.max").write_text(str(limit * GIB))
        (directory / "memory.current").write_text(str(current * GIB))
    assert ple.cgroup_host_memory(root, membership) == (128 * GIB, 96 * GIB)


@pytest.mark.parametrize("limit", ["max", None])
def test_unavailable_cgroup_limit_falls_back_to_meminfo(monkeypatch, tmp_path, limit):
    if limit is not None:
        (tmp_path / "memory.max").write_text(limit)
    membership = tmp_path / "membership"
    membership.write_text("0::/\n")
    assert ple.cgroup_host_memory(tmp_path, membership) == (None, None)
    monkeypatch.setattr(ple, "cgroup_host_memory", lambda **_: (None, None))
    monkeypatch.setattr(ple, "numa_host_memory", lambda **_: None)
    monkeypatch.setattr(ple, "total_host_bytes", lambda *_: 256 * GIB)
    monkeypatch.setattr(ple, "available_host_bytes", lambda *_: 200 * GIB)
    assert ple.preflight_host_memory() == (256 * GIB, 200 * GIB, "/proc/meminfo")


def test_cgroup_shortage_counts_cpu_kv_pool_once(monkeypatch):
    set_lazy_env(monkeypatch, "VLLM_QWEN4EXP_PLE_HOST_GIB", "12")
    set_lazy_env(monkeypatch, "VLLM_QWEN4EXP_PLE_HOST_RESERVE_GIB", "8")
    set_lazy_env(monkeypatch, "VLLM_HOST_MEMORY_WORKER_RESERVE_GIB", "0")
    monkeypatch.setattr(ple, "cgroup_host_memory", lambda **_: (128 * GIB, 100 * GIB))
    monkeypatch.setattr(ple, "numa_host_memory", lambda **_: None)
    monkeypatch.setattr(ple, "available_host_bytes", lambda *_: 400 * GIB)
    config = _fp8_ple_config()
    with pytest.raises(RuntimeError) as excinfo:
        ple.check_ple_host_share(
            config.model_config.hf_text_config, 4, cpu_kv_bytes=48 * GIB, config=config
        )
    message = str(excinfo.value)
    assert "cgroup" in message and "CPU KV pool 48.0 GiB total" in message
    assert "100.0 GiB available, 103.68 GiB required" in message
    assert "Reduce VLLM_QWEN4EXP_PLE_HOST_GIB" in message
    assert "VLLM_QWEN4EXP_PLE_HOST_RESERVE_GIB=8.0" in message


@pytest.mark.parametrize(
    ("cap", "cascade", "available", "file_gib", "cpu_kv_gib", "fails"),
    [
        (None, False, 55, (0, 0), 98, True),
        (None, False, 56, (0, 0), 0, False),
        ("11", False, 55, (0, 0), 0, False),
        (None, True, 55, (0, 0), 32, False),
        pytest.param(None, False, 52, (50, 20), 98, False, id="warm-cgroup"),
    ],
)
def test_full_fp8_host_preflight(
    monkeypatch, tmp_path, caplog, cap, cascade, available, file_gib, cpu_kv_gib, fails
):
    set_lazy_env(monkeypatch, "VLLM_QWEN4EXP_PLE_HOST_GIB", cap)
    set_lazy_env(monkeypatch, "VLLM_QWEN4EXP_PLE_HOST_RESERVE_GIB", None)
    set_lazy_env(monkeypatch, "VLLM_HOST_MEMORY_PREFLIGHT", "off" if fails else None)
    (tmp_path / "memory.max").write_text(str(128 * GIB))
    (tmp_path / "memory.current").write_text(str((128 - available) * GIB))
    active_file, inactive_file = file_gib
    (tmp_path / "memory.stat").write_text(
        f"active_file {active_file * GIB}\ninactive_file {inactive_file * GIB}\n"
        f"shmem {6 * GIB}\n"
    )
    membership = tmp_path / "membership"
    membership.write_text("0::/\n")
    monkeypatch.setattr(
        ple,
        "preflight_host_memory",
        partial(
            ple.preflight_host_memory,
            root=tmp_path,
            membership=membership,
            sysfs=tmp_path / "missing",
        ),
    )
    monkeypatch.setattr(ple, "available_host_bytes", lambda *_: 200 * GIB)
    config = _fp8_ple_config(cascade)
    text = config.model_config.hf_text_config
    if fails:
        with pytest.raises(
            RuntimeError, match=r"55\.68 GiB.*55\.0 GiB.*PLE_HOST_GIB"
        ) as excinfo:
            ple.check_ple_host_share(
                text, 4, cpu_kv_bytes=cpu_kv_gib * GIB, config=config
            )
        assert "VLLM_HOST_MEMORY_WORKER_RESERVE_GIB" not in str(excinfo.value)
    else:
        caplog.set_level("INFO", logger=ple.logger.name)
        ple.check_ple_host_share(text, 4, cpu_kv_bytes=cpu_kv_gib * GIB, config=config)
        if active_file:
            assert "122.0 GiB available, 106.0 GiB required" in caplog.text


def _fp8_ple_config(cascade=False):
    text = NS(
        ple_layer_ids=[1],
        ple_offload_embedding=True,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=20_000_000,
        make_ngram_vocab_size_divisible_by=128,
        ple_embed_dim=2560,
        ple_embedding_dtype="float8_e4m3fn",
    )
    return NS(
        model_config=NS(hf_text_config=text, dtype=torch.float16),
        parallel_config=NS(tensor_parallel_size=4),
        kernel_config=NS(ple_disk_cascade_active=cascade),
        quant_config=None,
    )


def test_existing_preflight_cannot_pass_on_host_ram_above_container_limit(monkeypatch):
    set_lazy_env(monkeypatch, "VLLM_QWEN4EXP_PLE_HOST_GIB", "32")
    set_lazy_env(monkeypatch, "VLLM_QWEN4EXP_PLE_HOST_RESERVE_GIB", None)
    monkeypatch.setattr(ple, "numa_host_memory", lambda **_: None)
    monkeypatch.setattr(ple, "total_host_bytes", lambda *_: 512 * GIB)
    monkeypatch.setattr(ple, "available_host_bytes", lambda *_: 400 * GIB)
    monkeypatch.setattr(
        ple, "cgroup_host_memory", lambda **_: (128 * GIB, 50 * GIB), raising=False
    )
    config = _fp8_ple_config()
    with pytest.raises(RuntimeError, match=r"cgroup.*limit 128\.0 GiB"):
        ple.check_ple_host_share(config.model_config.hf_text_config, 4, config=config)


@pytest.mark.parametrize(
    "connector,extra",
    [
        ("OffloadingConnector", {"cpu_bytes_to_use": 48 * GIB}),
        (
            "OffloadingConnector",
            {"spec_name": "TieringOffloadingSpec", "cpu_bytes_to_use": 48 * GIB},
        ),
    ],
)
def test_resolved_cpu_pool_is_a_total_not_per_rank(connector, extra):
    config = NS(
        kv_transfer_config=NS(kv_connector=connector, kv_connector_extra_config=extra),
        cache_config=NS(kv_offloading_size=48),
    )
    assert ple.cpu_kv_offload_bytes(config) == 48 * GIB


@pytest.mark.parametrize(
    ("extra", "prefix_caching", "expected"),
    [
        ({}, True, 8),
        ({"cpu_bytes_to_use": 48 * GIB, "cpu_bytes_to_use_per_rank": 2 * GIB}, True, 8),
        ({"cpu_bytes_to_use": 48 * GIB}, False, 0),
    ],
)
def test_simple_cpu_offload_pool_follows_connector(extra, prefix_caching, expected):
    config = NS(
        kv_transfer_config=NS(
            kv_connector="SimpleCPUOffloadConnector", kv_connector_extra_config=extra
        ),
        cache_config=NS(enable_prefix_caching=prefix_caching),
        parallel_config=NS(world_size=4, local_world_size=4),
    )
    assert ple.cpu_kv_offload_bytes(config) == expected * GIB


@pytest.mark.parametrize("total,expected", [(16, 4), (30, 7.5), (32, 8), (196, 8)])
def test_default_host_reserve_is_capped(monkeypatch, total, expected):
    set_lazy_env(monkeypatch, "VLLM_QWEN4EXP_PLE_HOST_RESERVE_GIB", None)
    assert ple.ple_host_reserve_bytes(total * GIB) == int(expected * GIB)
    set_lazy_env(monkeypatch, "VLLM_QWEN4EXP_PLE_HOST_RESERVE_GIB", "49")
    assert ple.ple_host_reserve_bytes(total * GIB) == 49 * GIB


@pytest.mark.parametrize("placement,expected", [("host", 98), ("gpu", 0)])
def test_unified_host_store_is_counted_only_for_host_placement(placement, expected):
    config = NS(
        kernel_config=NS(
            long_context_kv=LongContextKVConfig(
                enabled=True, main_kv_placement=placement, host_store_gib=98
            )
        )
    )
    assert ple.cpu_kv_offload_bytes(config) == expected * GIB


@pytest.mark.parametrize("placement,expected", [("host", 80), ("gpu", 48)])
def test_legacy_pool_is_counted_only_for_host_placement(placement, expected):
    long_context = LongContextKVConfig(
        enabled=True, main_kv_placement=placement, host_pool_gib=32
    )
    config = NS(
        kernel_config=NS(long_context_kv=long_context),
        kv_transfer_config=NS(
            kv_connector="OffloadingConnector",
            kv_connector_extra_config={"cpu_bytes_to_use": 48 * GIB},
        ),
        cache_config=NS(kv_offloading_size=48),
    )
    assert ple.cpu_kv_offload_bytes(config) == expected * GIB


def test_production_sized_budget_logs_shared_98_gib_and_8_gib_reserve(monkeypatch):
    set_lazy_env(monkeypatch, "VLLM_QWEN4EXP_PLE_HOST_GIB", "12")
    set_lazy_env(monkeypatch, "VLLM_QWEN4EXP_PLE_HOST_RESERVE_GIB", None)
    monkeypatch.setattr(
        ple, "preflight_host_memory", lambda **_: (196 * GIB, 188 * GIB, "cgroup")
    )
    messages = []
    monkeypatch.setattr(
        ple.logger, "info", lambda msg, *args: messages.append(msg % args)
    )
    config = _fp8_ple_config()
    ple.check_ple_host_share(
        config.model_config.hf_text_config, 4, cpu_kv_bytes=98 * GIB, config=config
    )
    assert len(messages) == 1
    assert "upper bound 47.68" in messages[0]
    assert "CPU KV pool 98.0 GiB total, reserve 8.0" in messages[0]


def test_explicit_partial_host_placement_warns_and_keeps_existing_split(monkeypatch):
    set_lazy_env(monkeypatch, "VLLM_QWEN4EXP_PLE_HOST_GIB", "0.00000001")
    set_lazy_env(monkeypatch, "VLLM_SM70_QWEN38_HYBRID_PLE", "0")
    monkeypatch.setattr(
        "vllm.models.qwen4_exp.nvidia.ple_layer.ple_cascade_configured", lambda: False
    )
    layer = Qwen4ExpPinnedHostEmbedding.__new__(Qwen4ExpPinnedHostEmbedding)
    layer.embedding_dim = 2
    layer._row_bytes = 2
    layer._meta_weight_shape = (16, 2)
    warnings = []
    from vllm.models.qwen4_exp.nvidia import ple_layer

    monkeypatch.setattr(
        ple_layer.logger, "warning", lambda msg, *args: warnings.append(msg % args)
    )
    placement = layer._plan_placement(None)
    assert (placement.vram_rows, placement.host_rows, placement.disk_rows) == (11, 5, 0)
    assert any("11" in msg and "device memory" in msg for msg in warnings)


def test_increasing_cap_does_not_increase_actual_resident_table():
    plans = [
        ple.plan_ple_placement(
            total_rows=80_000_384,
            row_bytes=160,
            host_budget_bytes=gib * GIB,
            vram_budget_bytes=None,
        )
        for gib in (12, 16)
    ]
    assert plans[0] == plans[1]


@pytest.mark.parametrize("hybrid", [False, True], ids=["pinned", "hybrid"])
def test_increasing_cap_past_full_table_keeps_preflight_result(monkeypatch, hybrid):
    set_lazy_env(monkeypatch, "VLLM_HOST_MEMORY_PREFLIGHT", None)
    set_lazy_env(monkeypatch, "VLLM_QWEN4EXP_PLE_HOST_RESERVE_GIB", None)
    set_lazy_env(monkeypatch, "VLLM_HOST_MEMORY_WORKER_RESERVE_GIB", None)
    monkeypatch.setattr(
        ple, "preflight_host_memory", lambda **_: (196 * GIB, 160 * GIB, "cgroup")
    )
    config = _fp8_ple_config()
    if hybrid:
        for name in (
            "VLLM_SM70_QWEN38_HYBRID_PLE",
            "VLLM_PLE_CPU_OFFLOAD",
            "VLLM_PLE_DISK_OFFLOAD",
        ):
            set_lazy_env(monkeypatch, name, None)
        _apply_sm70_qwen38_hybrid_ple_defaults(
            NS(ensure_ple_offload_ipc_path=lambda: None)
        )
    messages = []
    monkeypatch.setattr(
        ple.logger, "info", lambda msg, *args: messages.append(msg % args)
    )
    for cap in ("12", "16"):
        set_lazy_env(monkeypatch, "VLLM_QWEN4EXP_PLE_HOST_GIB", cap)
        ple.check_ple_host_share(
            config.model_config.hf_text_config, 4, cpu_kv_bytes=98 * GIB, config=config
        )
    assert messages[0] == messages[1]
    assert "153.68 GiB required" in messages[0]


def test_hybrid_automatic_table_is_checked(monkeypatch):
    # Without cascade, hybrid decode pins the whole local table.
    set_lazy_env(monkeypatch, "VLLM_HOST_MEMORY_PREFLIGHT", None)
    set_lazy_env(monkeypatch, "VLLM_QWEN4EXP_PLE_HOST_GIB", None)
    set_lazy_env(monkeypatch, "VLLM_QWEN4EXP_PLE_HOST_RESERVE_GIB", None)
    set_lazy_env(monkeypatch, "VLLM_HOST_MEMORY_WORKER_RESERVE_GIB", None)
    for name in (
        "VLLM_SM70_QWEN38_HYBRID_PLE",
        "VLLM_PLE_CPU_OFFLOAD",
        "VLLM_PLE_DISK_OFFLOAD",
    ):
        set_lazy_env(monkeypatch, name, None)
    _apply_sm70_qwen38_hybrid_ple_defaults(NS(ensure_ple_offload_ipc_path=lambda: None))
    config = _fp8_ple_config()
    monkeypatch.setattr(
        ple, "preflight_host_memory", lambda **_: (196 * GIB, 50 * GIB, "cgroup")
    )
    with pytest.raises(RuntimeError, match="55.68 GiB"):
        ple.check_ple_host_share(
            config.model_config.hf_text_config, 4, cpu_kv_bytes=0, config=config
        )


@pytest.mark.parametrize(
    ("placement", "bound"),
    [("disk", "47.68"), ("fp4", "95.37"), ("cascade", "47.68"), ("mixed", "64.0")],
)
def test_unresolved_pinned_placement_is_warning_only(
    monkeypatch, caplog, placement, bound
):
    set_lazy_env(monkeypatch, "VLLM_HOST_MEMORY_PREFLIGHT", None)
    set_lazy_env(monkeypatch, "VLLM_QWEN4EXP_PLE_HOST_GIB", "16")
    set_lazy_env(monkeypatch, "VLLM_QWEN4EXP_PLE_HOST_RESERVE_GIB", None)
    set_lazy_env(monkeypatch, "VLLM_HOST_MEMORY_WORKER_RESERVE_GIB", None)
    config = _fp8_ple_config(cascade=placement == "cascade")
    text = config.model_config.hf_text_config
    if placement == "disk":
        set_lazy_env(monkeypatch, "VLLM_PLE_CPU_OFFLOAD", "1")
        set_lazy_env(monkeypatch, "VLLM_PLE_DISK_OFFLOAD", "1")
    elif placement == "fp4":
        text.ple_embedding_dtype = "nvfp4"
    elif placement == "mixed":
        del text.ple_embedding_dtype
        config.quant_config = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            ignored_layers=["model.layers.0.ple.ple_embedding.ngram_embedding"],
        )
    monkeypatch.setattr(
        ple, "preflight_host_memory", lambda: (196 * GIB, 120 * GIB, "cgroup")
    )
    caplog.set_level("INFO", logger=ple.logger.name)
    ple.check_ple_host_share(text, 4, cpu_kv_bytes=98 * GIB, config=config)
    assert f"PLE table upper bound of {bound} GiB" in caplog.records[0].getMessage()
    assert caplog.records[0].levelname == "WARNING"
    assert "120.0 GiB available, 106.0 GiB required" in caplog.text


def test_unquantized_table_needs_two_bytes_per_value():
    from vllm.models.qwen4_exp.nvidia.ple_layer import ple_host_table_bytes_per_rank

    config = _fp8_ple_config()
    fp8, upper = ple_host_table_bytes_per_rank(config, None)
    assert fp8 > 0
    assert upper == 0
    del config.model_config.hf_text_config.ple_embedding_dtype
    assert ple_host_table_bytes_per_rank(config, None) == (2 * fp8, 0)
