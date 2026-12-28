# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Logical device bytes of the block-addressed host history store.

The hot-pool budget covers fixed tensors, including shared scratch and write
staging. Per-history-ID tensors are charged to the history segment instead.
Counts exclude allocator rounding, transient tensors and attention workspaces
outside the store.
Reader-specific workspace sizes stay with the attention kernels.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from .layout import DEFAULT_QSA

if TYPE_CHECKING:
    from vllm.v1.attention.kv_cache_view import KVPageLayout

READ_ROWS = 256
HISTORY_METADATA = frozenset(
    {"ready", "generation", "group_to_slot", "wanted", "page_of"}
)
# Shared slots alias index pages. Their metadata is billed per history ID.
SHARED_PER_SLOT = frozenset(
    {
        "hot",
        "slot_owner",
        "age",
        "wanted_groups",
        "miss_groups",
        "miss_slots",
        "victim_slots",
        "hot_block_table",
    }
)


def history_metadata_bytes(
    local_tokens: int, num_layers: int, group_tokens: int = DEFAULT_QSA.group_tokens
) -> dict[str, int]:
    """Device bytes per history block ID, including the null block."""
    return {
        "ready": local_tokens,
        "generation": 4,
        "page_of": 4,
        "group_to_slot": 4 * num_layers * local_tokens // group_tokens,
        "wanted": 4 * local_tokens // group_tokens,
    }


def victim_count_bytes(slots: int | None = None) -> int:
    """Three int32 counters per tile. Admission reserves the maximum before
    the shared pool's physical slot count is known."""
    tiles = 256 if slots is None else min((slots + 511) // 512, 256)
    return 12 * tiles


def history_fixed_memory_bytes(
    *,
    slots: int,
    num_layers: int,
    slot_bytes: int,
    max_requests: int,
    selection_width: int,
    max_write_rows: int,
    row_groups: int = DEFAULT_QSA.row_groups,
    tail_groups: int = DEFAULT_QSA.tail_groups,
    read_rows: int | None = READ_ROWS,
    staged_writethrough: bool = False,
    page_layout: KVPageLayout | None = None,
    group_tokens: int = DEFAULT_QSA.group_tokens,
) -> dict[str, int]:
    """Exact bytes by tensor name; ``slot_bytes`` includes every layer.

    Also accepts zero slots / less than one pass for capacity inversion;
    HostHistoryShape.validate rejects those before allocation.
    """
    rows = (
        max((slots - max_requests * tail_groups) // row_groups, 0)
        if read_rows is None
        else read_rows
    )
    parts = {
        "hot": slots * slot_bytes,
        "slot_owner": 4 * num_layers * slots,
        "age": 8 * num_layers * slots,
        "clock": 8 * num_layers,
        "eviction_hand": 4 * num_layers,
        "wanted_groups": 4 * slots,
        "wanted_count": 4,
        "miss_groups": 4 * slots,
        "miss_slots": 4 * slots,
        "miss_count": 4,
        "victim_slots": 4 * slots,
        "victim_counts": victim_count_bytes(slots),
        "indices": 4 * rows * selection_width,
        "hot_block_table": 4 * max_requests * slots,
        "staging": max_write_rows * (slot_bytes // (group_tokens * num_layers)),
        "staging_slots": 8 * max_write_rows,
    }

    if page_layout is not None:
        parts["staging"] = (
            max_write_rows * replace(page_layout, block_size=1).page_size_bytes
        )

    if staged_writethrough:
        parts["write_stage"] = parts["staging"]
        if page_layout is not None:
            from vllm.v1.attention.kv_cache_view import align_up

            rows = 2 * max_write_rows * page_layout.num_heads
            parts["write_stage"] = align_up(
                rows * page_layout.head_size * page_layout.element_bytes
            ) + align_up(rows * 4)
        parts["write_targets"] = 16 * max_write_rows
    return parts
