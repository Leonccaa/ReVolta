# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Active Nano K/V on the host. A history ID owns both halves of each row."""

from dataclasses import replace

import torch

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.long_context_kv import HISTORY_SEGMENT, SEGMENT_NAMES, STATE_SEGMENT
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVBlockSegments,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    MambaSpec,
)

logger = init_logger(__name__)


def nano_host_kv(config) -> bool:
    lc = getattr(getattr(config, "kernel_config", None), "long_context_kv", None)
    return bool(
        lc
        and lc.enabled
        and {
            "Mistral5NanoForCausalLM",
            "Mistral5NanoForConditionalGeneration",
        }.intersection(getattr(config.model_config, "architectures", ()))
    )


def nano_hot_shape(pages, block, layers, requests):
    from vllm.v1.kv_offload.host.device.history import HostHistoryShape

    # The paged kernel handles up to four query rows per request, including
    # short prefill tails even with MTP disabled. Each can select 2048 tokens.
    rows = requests * 4
    return HostHistoryShape(
        num_blocks=pages,
        kernel_blocks_per_block=1,
        kernel_block_tokens=block,
        num_layers=layers,
        kv_heads=1,
        head_dim=512,
        dtype=torch.int8,
        hot_slots=requests * 8192,
        max_requests=requests,
        selection_width=2048,
        max_write_rows=rows,
        row_groups=2048,
        tail_groups=0,
        read_rows=rows,
        decode_rows=4,
        group_tokens=1,
        planes=1,
    )


def plan_nano_kv(config, specs, available_memory):
    """One state pool for GDP, one history pool for the target and MTP.

    The device stores the 128 index bytes and all four FP16 scale slots.
    K/V use the same (page, offset) in a rank-local, pinned 512-byte row.
    """
    lc = config.kernel_config.long_context_kv
    if (
        lc.main_kv_placement != "host"
        or lc.draft_main_placement != "host"
        or lc.host_store_gib is not None
        or config.kv_transfer_config is not None
        or lc.hot_pool_gib not in (None, "auto")
        or lc.hot_pool_ratio is not None
        or config.parallel_config.data_parallel_size != 1
        or not config.use_v2_model_runner
    ):
        raise ValueError(
            "Nano active Host KV uses V2, host_pool_tokens or host_pool_gib, "
            "host target and draft, optional hot_pool_gib=auto, DP1, no connector"
        )
    layers = specs[0]
    attn = [k for k, spec in layers.items() if isinstance(spec, FullAttentionSpec)]
    gdp = [k for k, spec in layers.items() if isinstance(spec, MambaSpec)]
    full, state = layers[attn[0]], layers[gdp[0]]
    if full.dtype != torch.int8 or full.page_size_bytes != full.block_size * 648:
        raise ValueError("Nano Host KV requires 648-byte INT8 rows")
    index = replace(full, head_size=68, head_size_v=68)
    page = full.block_size
    ranks = config.parallel_config.tensor_parallel_size
    host_page = page * 512 * len(attn) * ranks
    # Both segments include a null page. A byte budget pays for that page too.
    if lc.host_pool_tokens is not None:
        history = 1 + lc.host_pool_tokens // page
    else:
        history = int(lc.host_pool_gib * (1 << 30)) // host_page
    limit = config.model_config.max_model_len
    if limit <= 0 or history <= cdiv(limit, page):
        raise ValueError(
            "Nano host pool must fit one explicit max_model_len in whole pages"
        )
    # Align keeps the previous checkpoint while advancing the running state.
    # As in the shared planner, one async frame can still own its source.
    slots = state.max_memory_usage_bytes(config) // state.page_size_bytes
    scheduler = config.scheduler_config
    minimum = slots + int(
        state.mamba_cache_mode == "align" and scheduler.async_scheduling
    )
    states = 1 + (lc.state_blocks or max(scheduler.max_num_seqs * slots, minimum))
    if states <= minimum:
        raise ValueError(f"Nano state_blocks must fit at least {minimum} GDP slots")
    gpu = history * index.page_size_bytes * len(attn)
    gpu += states * state.page_size_bytes * len(gdp)
    if lc.hot_pool_gib == "auto":
        from vllm.v1.kv_offload.host.device.budget import history_metadata_bytes

        shape = nano_hot_shape(history, page, len(attn), scheduler.max_num_seqs)
        shape.validate()
        metadata = history_metadata_bytes(page, len(attn), shape.group_tokens)
        hot_bytes = sum(shape.fixed_device_memory_bytes().values()) + history * sum(
            metadata.values()
        )
        gpu += hot_bytes
        logger.info(
            "Nano hot pool: %d slots per layer, %d GPU bytes per rank incl. metadata",
            shape.hot_slots,
            hot_bytes,
        )
    if gpu > min(available_memory):
        raise ValueError(
            f"Nano Host KV needs {gpu} GPU bytes per rank including indices and GDP"
        )
    logger.info(
        "Nano Host KV: %d history pages of %d tokens, %d GDP slots, "
        "%d pinned bytes across TP, %d GPU bytes per rank (including null pages)",
        history - 1,
        page,
        states - 1,
        history * host_page,
        gpu,
    )
    return [
        KVCacheConfig(
            num_blocks=history,
            kv_cache_groups=[
                KVCacheGroupSpec(attn, index),
                KVCacheGroupSpec(gdp, state),
            ],
            kv_cache_tensors=[
                KVCacheTensor(
                    size=count * spec.page_size_bytes,
                    shared_by=[name],
                    num_blocks=count,
                )
                for names, spec, count in ((attn, index, history), (gdp, state, states))
                for name in names
            ],
            block_segments=KVBlockSegments(
                names=SEGMENT_NAMES,
                num_blocks=(states, history),
                group_segments=(HISTORY_SEGMENT, STATE_SEGMENT),
                primary=HISTORY_SEGMENT,
            ),
        )
        for _ in specs
    ]
