# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace as NS

import pytest

import vllm.models.qwen4_exp.common.ple as ple
from tests.utils import set_lazy_env
from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpPinnedHostEmbedding

GIB = 1 << 30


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


@pytest.mark.parametrize("limit", ["max", "invalid", None])
def test_unavailable_cgroup_limit_falls_back_to_meminfo(monkeypatch, tmp_path, limit):
    if limit is not None:
        (tmp_path / "memory.max").write_text(limit)
    membership = tmp_path / "membership"
    membership.write_text("0::/\n")
    assert ple.cgroup_host_memory(tmp_path, membership) == (None, None)
    monkeypatch.setattr(ple, "cgroup_host_memory", lambda **_: (None, None))
    monkeypatch.setattr(ple, "total_host_bytes", lambda: 256 * GIB)
    monkeypatch.setattr(ple, "available_host_bytes", lambda: 200 * GIB)
    assert ple.preflight_host_memory() == (256 * GIB, 200 * GIB, "/proc/meminfo")


def test_cgroup_shortage_counts_cpu_kv_pool_once(monkeypatch):
    set_lazy_env(monkeypatch, "VLLM_QWEN4EXP_PLE_HOST_GIB", "12")
    set_lazy_env(monkeypatch, "VLLM_QWEN4EXP_PLE_HOST_RESERVE_GIB", None)
    monkeypatch.setattr(ple, "cgroup_host_memory", lambda **_: (128 * GIB, 100 * GIB))
    monkeypatch.setattr(ple, "available_host_bytes", lambda: 400 * GIB)
    warnings = []
    monkeypatch.setattr(
        ple.logger, "warning", lambda msg, *args: warnings.append(msg % args)
    )
    ple.check_ple_host_share(NS(ple_layer_ids=[1]), 4, cpu_kv_bytes=48 * GIB)
    assert len(warnings) == 1
    message = warnings[0]
    assert "cgroup" in message and "48.0" in message and "CPU KV" in message
    assert "100.0" in message and "reserve 8.0" in message


@pytest.mark.parametrize(
    ("cap", "cascade", "available", "inactive_file", "fails"),
    [
        (None, False, 55, 0, True),
        (None, False, 56, 0, False),
        ("12", False, 55, 0, False),
        (None, True, 55, 0, False),
        pytest.param(None, False, 52, 70, False, id="warm-cgroup"),
    ],
)
def test_full_fp8_host_preflight(
    monkeypatch, tmp_path, caplog, cap, cascade, available, inactive_file, fails
):
    set_lazy_env(monkeypatch, "VLLM_QWEN4EXP_PLE_HOST_GIB", cap)
    set_lazy_env(monkeypatch, "VLLM_QWEN4EXP_PLE_HOST_RESERVE_GIB", None)
    (tmp_path / "memory.max").write_text(str(128 * GIB))
    (tmp_path / "memory.current").write_text(str((128 - available) * GIB))
    (tmp_path / "memory.stat").write_text(f"inactive_file {inactive_file * GIB}\n")
    membership = tmp_path / "membership"
    membership.write_text("0::/\n")
    read_cgroup = ple.cgroup_host_memory
    monkeypatch.setattr(
        ple,
        "cgroup_host_memory",
        lambda **kwargs: read_cgroup(tmp_path, membership, **kwargs),
    )
    monkeypatch.setattr(ple, "available_host_bytes", lambda: 200 * GIB)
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
    config = NS(
        model_config=NS(hf_text_config=text),
        parallel_config=NS(tensor_parallel_size=4),
        kernel_config=NS(ple_disk_cascade_active=cascade),
    )
    if fails:
        with pytest.raises(RuntimeError, match=r"55\.68 GiB.*55\.0 GiB.*PLE_HOST_GIB"):
            ple.check_ple_host_share(text, 4, cpu_kv_bytes=98 * GIB, config=config)
    else:
        ple.check_ple_host_share(text, 4, cpu_kv_bytes=98 * GIB, config=config)
        assert "CPU KV pool 98.0 GiB" in caplog.text


def test_existing_preflight_cannot_pass_on_host_ram_above_container_limit(monkeypatch):
    set_lazy_env(monkeypatch, "VLLM_QWEN4EXP_PLE_HOST_GIB", "32")
    set_lazy_env(monkeypatch, "VLLM_QWEN4EXP_PLE_HOST_RESERVE_GIB", None)
    monkeypatch.setattr(ple, "total_host_bytes", lambda: 512 * GIB)
    monkeypatch.setattr(ple, "available_host_bytes", lambda: 400 * GIB)
    monkeypatch.setattr(
        ple, "cgroup_host_memory", lambda **_: (128 * GIB, 120 * GIB), raising=False
    )
    warnings = []
    monkeypatch.setattr(
        ple.logger, "warning", lambda msg, *args: warnings.append(msg % args)
    )
    # Exercise the existing public call without any new keyword arguments.
    ple.check_ple_host_share(NS(ple_layer_ids=[1]), 4)
    assert len(warnings) == 1
    assert "cgroup" in warnings[0] and "128.0" in warnings[0]


@pytest.mark.parametrize(
    "connector,extra",
    [
        ("OffloadingConnector", {"cpu_bytes_to_use": 48 * GIB}),
        (
            "OffloadingConnector",
            {"spec_name": "TieringOffloadingSpec", "cpu_bytes_to_use": 48 * GIB},
        ),
        ("SimpleCPUOffloadConnector", {"cpu_bytes_to_use": 48 * GIB}),
    ],
)
def test_resolved_cpu_pool_is_a_total_not_per_rank(connector, extra):
    config = NS(
        kv_transfer_config=NS(kv_connector=connector, kv_connector_extra_config=extra),
        cache_config=NS(kv_offloading_size=48),
    )
    assert ple.cpu_kv_offload_bytes(config) == 48 * GIB


@pytest.mark.parametrize("total,expected", [(16, 4), (30, 7.5), (32, 8), (196, 8)])
def test_default_host_reserve_is_capped(monkeypatch, total, expected):
    set_lazy_env(monkeypatch, "VLLM_QWEN4EXP_PLE_HOST_RESERVE_GIB", None)
    assert ple.ple_host_reserve_bytes(total * GIB) == int(expected * GIB)
    set_lazy_env(monkeypatch, "VLLM_QWEN4EXP_PLE_HOST_RESERVE_GIB", "49")
    assert ple.ple_host_reserve_bytes(total * GIB) == 49 * GIB


@pytest.mark.parametrize("enabled,expected", [(True, 98), (False, 48)])
def test_unified_host_store_replaces_legacy_pool_once(enabled, expected):
    config = NS(
        kernel_config=NS(long_context_kv=NS(enabled=enabled, host_store_gib=98)),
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
        ple, "preflight_host_memory", lambda: (196 * GIB, 188 * GIB, "cgroup")
    )
    messages = []
    monkeypatch.setattr(
        ple.logger, "info", lambda msg, *args: messages.append(msg % args)
    )
    ple.check_ple_host_share(NS(ple_layer_ids=[1]), 4, cpu_kv_bytes=98 * GIB)
    assert len(messages) == 1
    assert "upper bound 48.0" in messages[0]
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


def test_unquantized_table_needs_two_bytes_per_value():
    import torch

    from vllm.models.qwen4_exp.nvidia.ple_layer import full_ple_bytes_per_rank

    def config(**dtype):
        text = NS(
            ple_layer_ids=[1],
            ple_offload_embedding=True,
            ngram_size=3,
            heads_per_ngram=8,
            ngram_vocab_size_base=20_000_000,
            make_ngram_vocab_size_divisible_by=128,
            ple_embed_dim=2560,
            **dtype,
        )
        return NS(
            model_config=NS(hf_text_config=text, dtype=torch.float16),
            parallel_config=NS(tensor_parallel_size=4),
            kernel_config=NS(ple_disk_cascade_active=False),
            quant_config=None,
        )

    fp8 = full_ple_bytes_per_rank(config(ple_embedding_dtype="float8_e4m3fn"))
    assert fp8 > 0
    assert full_ple_bytes_per_rank(config()) == 2 * fp8
