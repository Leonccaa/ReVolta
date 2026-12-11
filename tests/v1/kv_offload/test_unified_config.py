# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""legacy-budget conversion conversion is planning-only and cannot compound across
workers."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tests.v1.core.long_context_kv_utils import production_config, production_specs
from vllm.config.kernel import LongContextKVConfig
from vllm.models.qwen4_exp.common.qsa_index_codec import QSA_INDEX_INT8_ROW_BYTES
from vllm.v1.core.kv_cache_utils import get_kv_cache_configs
from vllm.v1.kv_offload.host.region import host_region_layout

pytestmark = pytest.mark.cpu_test


def plan(settings, extra=None, *, index_int8=False, shard_index=True):
    c = production_config(max_model_len=524288, long_context=settings, max_num_seqs=8)
    c.kv_transfer_config = SimpleNamespace(
        kv_connector="OffloadingConnector", kv_connector_extra_config=extra or {}
    )
    c.model_config.original_max_model_len = 524288
    c.kernel_config.qsa_dcp_index_shard = shard_index
    specs = production_specs()
    for name, spec in list(specs.items()):
        if name.endswith(".compressed"):
            specs[name] = replace(
                spec,
                block_size=spec.block_size // 2 if shard_index else spec.block_size,
                dcp_sharded=shard_index,
                dtype=torch.int8 if index_int8 else spec.dtype,
                head_size=QSA_INDEX_INT8_ROW_BYTES if index_int8 else spec.head_size,
            )
    workers = get_kv_cache_configs(c, [specs] * 4, [12 << 30] * 4)
    return c, workers


def test_budget_frame_width_zero_page_and_legacy_conversion():
    settings = LongContextKVConfig(enabled=True, host_store_gib=98, hot_pool_gib=2)
    c, workers = plan(settings)
    layout = host_region_layout(workers[0], "test")
    assert layout.worker_bytes == 5_750_784
    assert layout.num_workers * layout.worker_bytes == 23_003_136
    assert layout.num_pages == 4574  # Includes ZERO_PAGE, 4573 data frames.
    legacy = LongContextKVConfig(enabled=True, host_pool_gib=90, hot_pool_gib=2)
    _, old = plan(legacy, {"cpu_bytes_to_use": 8 << 30})
    assert all(
        w.long_context_plan.host_pool_bytes
        == workers[0].long_context_plan.host_pool_bytes
        for w in old
    )
    assert legacy.host_pool_gib == 90 and legacy.host_store_gib is None
    _, again = plan(legacy, {"cpu_bytes_to_use": 8 << 30})
    assert again[0].long_context_plan == old[0].long_context_plan


def test_int8_index_reduces_logical_host_page_bytes():
    settings = LongContextKVConfig(enabled=True, host_store_gib=98, hot_pool_gib=2)
    _, fp16 = plan(settings)
    _, int8 = plan(settings, index_int8=True)
    old = host_region_layout(fp16[0], "fp16")
    new = host_region_layout(int8[0], "int8")
    assert old.index_bytes == (208 * 256,) * 12
    assert new.index_bytes == (208 * 132,) * 12
    assert new.main_bytes == old.main_bytes
    assert new.component_bytes == old.component_bytes
    assert old.worker_bytes - new.worker_bytes == 12 * 208 * (256 - 132)
    assert new.num_pages == (98 << 30) // (new.num_workers * new.worker_bytes)
    assert new.num_pages > old.num_pages


@pytest.mark.parametrize("placement", ["host", "gpu"])
def test_dflash_replicated_int8_index_and_ring_binding(placement):
    from vllm.models.qwen4_exp.common.qsa_cache import QSAStateBackend
    from vllm.v1.worker.gpu.attn_utils import _reshape_kv_cache
    from vllm.v1.worker.utils import AttentionGroup

    settings = LongContextKVConfig(
        enabled=True, host_store_gib=98, hot_pool_gib=2, main_kv_placement=placement
    )
    _, (cfg, *_) = plan(settings, index_int8=True, shard_index=False)
    desc = next(
        t for t in cfg.kv_cache_tensors if t.shared_by[0].endswith(".compressed")
    )
    groups = [
        AttentionGroup(
            QSAStateBackend, [name], group.kv_cache_spec.kv_cache_specs[name], i
        )
        for i, group in enumerate(cfg.kv_cache_groups)
        for name in desc.shared_by
        if name in group.layer_names
    ]
    logical_bytes = 416 * QSA_INDEX_INT8_ROW_BYTES
    stride = desc.page_stride_bytes or logical_bytes
    desc = replace(desc, size=2 * stride, num_blocks=2)
    raw = torch.empty(desc.size, dtype=torch.int8)
    index, ring = desc.shared_by
    views = _reshape_kv_cache(
        groups,
        dict.fromkeys(desc.shared_by, raw),
        "auto",
        [group.kv_cache_spec.block_size for group in cfg.kv_cache_groups],
        {},
        tensor_descriptions=dict.fromkeys(desc.shared_by, desc),
    )
    assert views[index].shape == (2, 416, 1, QSA_INDEX_INT8_ROW_BYTES)
    assert views[index].stride(0) == views[ring].stride(0) * 2 == stride
    assert views[index].data_ptr() == views[ring].data_ptr() == raw.data_ptr()
    if placement == "host":
        layout = host_region_layout(cfg, "dflash-replicated")
        assert layout.index_bytes == (logical_bytes,) * 12
        assert layout.worker_bytes * layout.num_workers == (
            cfg.long_context_plan.geometry.host_bytes_per_block
        )
    else:
        assert not cfg.host_kv_layers and stride == logical_bytes


@pytest.mark.parametrize("other", ["host_pool_gib", "host_pool_tokens"])
def test_new_and_old_host_fields_conflict(other):
    cfg = LongContextKVConfig(enabled=True, host_store_gib=98, **{other: 90})
    with pytest.raises(ValueError, match="exactly one"):
        cfg.validate_settings()


def test_new_budget_rejects_connector_cpu_even_if_equal():
    with pytest.raises(ValueError, match="conflicts"):
        plan(
            LongContextKVConfig(enabled=True, host_store_gib=98, hot_pool_gib=2),
            {"cpu_bytes_to_use": 98 << 30},
        )


def test_disabled_configuration_is_inert():
    LongContextKVConfig(
        enabled=False, host_store_gib=98, host_pool_gib=90
    ).validate_settings()


def test_retention_defaults_and_compile_identity():
    from vllm.config import KernelConfig

    settings = LongContextKVConfig(enabled=True, host_store_gib=4)
    assert settings.latest_only and not settings.superseded_keep_ssd
    config = KernelConfig(long_context_kv=settings)
    original = config.compute_hash()
    settings.latest_only = False
    settings.superseded_keep_ssd = True
    assert config.compute_hash() == original
