# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The active directory and its loans must fit beside the main store."""

from dataclasses import replace

import pytest
import torch

from tests.v1.core.long_context_kv_utils import production_config, production_specs
from tests.v1.core.test_long_context_admission import settings
from vllm.v1.core.kv_cache_utils import get_kv_cache_configs
from vllm.v1.core.long_context_kv import (
    GiB,
    compact_lane_plan,
    lane_twin_scratch_bytes,
    plan_long_context_capacity,
    validate_long_context_plan,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


def _dense(budget):
    lc = settings(main_kv_placement="host", host_pool_tokens=40 * 1664)
    config = production_config(long_context=lc, max_num_seqs=4, max_model_len=10 * 1664)
    config.model_config.original_max_model_len = config.model_config.max_model_len
    configs = get_kv_cache_configs(config, [production_specs()] * 4, [6 * GiB] * 4)
    old = configs[0].long_context_plan
    assert old is not None
    return plan_long_context_capacity(
        lc,
        replace(old.geometry, hot_staged_writethrough=True),
        budget,
        4,
        lane_chunk_tokens=4896,
    )


def test_directory_covers_cached_history_and_charges_each_buffer_once():
    old = _dense(6 * GiB)
    short = compact_lane_plan(old, 1)
    new = compact_lane_plan(old, 8)
    validate_long_context_plan(new)
    assert old.lane_active_rows is None
    assert new.lane_active_jobs == new.max_num_seqs == 4
    # Ten pages plus the null row, even though a chunk covers only three.
    assert new.lane_active_rows == short.lane_active_rows == 11
    assert replace(new.geometry, max_model_len=16641).lane_directory_rows == 12
    assert new.host_history_blocks == old.host_history_blocks
    assert new.gpu_state_bytes == old.gpu_state_bytes
    assert new.staging_bytes == old.staging_bytes
    assert new.gpu_history_blocks > old.gpu_history_blocks
    assert new.hot_pool_groups == new.gpu_history_blocks * old.hot_slots_per_block
    assert 0 <= new.gpu_remaining_bytes < new.history_bytes_per_block

    # One dense map row per ID gives way to a locator, mask, loan list plus
    # handover. The post-KV reserve already covers the twin view.
    row = 12 * 832  # 12 layers, 832 local tokens, four tokens per int32
    extra = 4 + 1 + 8
    assert new.history_bytes_per_block == old.history_bytes_per_block - row + extra
    assert lane_twin_scratch_bytes(new) - lane_twin_scratch_bytes(old) == (
        12 * (new.gpu_history_blocks - old.gpu_history_blocks) * old.hot_slots_per_block
    )
    # Extra jobs keep history IDs, a clock and a hand per layer, never a map.
    assert new.hot_pool_bytes - short.hot_pool_bytes == 3 * (10 * 4 + 12 * 12)


def test_keep_dense_when_compaction_cannot_grow_the_pool():
    old = _dense(6 * GiB)
    small = _dense(
        old.gpu_budget_bytes
        - old.gpu_history_budget_bytes
        + 11 * old.history_bytes_per_block
    )
    assert small.gpu_history_blocks == 10
    for plan in (
        small,
        replace(old, host_hot_mode="shared"),
        replace(old, lane_view_rows=0),
        replace(old, geometry=replace(old.geometry, hot_staged_writethrough=False)),
    ):
        assert compact_lane_plan(plan, 4) is plan


@pytest.mark.parametrize(
    ("dtype", "limit"),
    [("int8", 4896), ("float16", 4160), ("float16", 4992), ("auto", 4992)],
)
def test_compact_lane_requires_matching_eager_tiers(dtype, limit):
    from tests.v1.core.long_context_kv_utils import mtp_config
    from vllm.config.lane import PrefillLaneConfig
    from vllm.revolta_profiles import Qwen38FlashNextProfile, RevoltaProfileContext
    from vllm.v1.lane import compact_lane_buffers

    cfg = mtp_config(
        long_context=settings(main_kv_placement="host", host_pool_tokens=40 * 1664)
    )
    lane = cfg.prefill_lane_config = PrefillLaneConfig(
        enabled=True, twin_pipeline=True, chunk_tokens=limit, chunk_tokens_full=limit
    )
    cfg.cache_config.cache_dtype = dtype
    cfg.model_config.dtype = torch.float16
    cfg.model_config.architectures = ["Qwen4ExpForConditionalGeneration"]
    cfg.model_config.quantization = "modelopt_fp4"
    cfg.parallel_config.dcp_comm_backend = "a2a"
    cfg.parallel_config.sm70_tp4_topology = "pex_p2p"
    ctx = RevoltaProfileContext(True, True, "pex_p2p", True, 4)
    defaults = Qwen38FlashNextProfile.prefill_lane_defaults(ctx)
    lane.resolve(defaults)
    assert compact_lane_buffers(cfg)
    if dtype == "auto":
        cfg.model_config.dtype = torch.bfloat16
        assert not compact_lane_buffers(cfg)
        cfg.model_config.dtype = torch.float16
    lane.compact_buffers = False
    lane.resolve(defaults)
    assert not compact_lane_buffers(cfg)
    lane.compact_buffers = True
    for obj, field, value in (
        (lane, "enabled", False),
        (lane, "twin_pipeline", False),
        (lane, "main_reserved_sms", 2),
        (lane, "cuda_graphs", True),
        (lane, "chunk_tokens_full", 8192),
        (cfg.cache_config, "kv_cache_memory_bytes", GiB),
        (cfg.cache_config, "cache_dtype", "float16" if dtype == "int8" else "int8"),
        (cfg.parallel_config, "decode_context_parallel_size", 1),
        (cfg.parallel_config, "sm70_tp4_topology", None),
        (cfg.parallel_config, "sm70_tp4_topology", "nvlink"),
        (cfg.kernel_config.long_context_kv, "host_hot_mode", "shared"),
    ):
        original = getattr(obj, field)
        setattr(obj, field, value)
        assert not compact_lane_buffers(cfg), field
        setattr(obj, field, original)
    assert compact_lane_buffers(cfg)
