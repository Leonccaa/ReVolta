# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Fixed-shape SM70 decode kernels for Hy4 Flash."""

import torch

from vllm.models.qwen4_exp.nvidia.ops.qsa_index_codec import store_index_int8_row
from vllm.triton_utils import tl, triton


@triton.jit
def gather_decode_group(
    Keys,
    Lengths,
    Slots,
    RingTable,
    Ring,
    Raw,
    GroupPositions,
    ring_table_stride,
    ring_page_stride,
    ring_row_stride,
    group_axis_stride,
    RATIO: tl.constexpr,
    DIM: tl.constexpr,
    RING: tl.constexpr,
    WRITE_GROUP_POSITIONS: tl.constexpr,
):
    row = tl.program_id(0)
    length = tl.load(Lengths + row)
    active = tl.load(Slots + row) >= 0
    close = active & (length % RATIO == 0)
    member = tl.arange(0, RATIO)
    d = tl.arange(0, DIM)
    ring_id = tl.load(RingTable + row * ring_table_stride, close, other=0)
    base = Ring + ring_id.to(tl.int64) * ring_page_stride
    # The ring is addressed by absolute position; whole groups stay contiguous.
    first = (length - RATIO) % RING
    current = tl.load(Keys + row * DIM + d, close, other=0).to(tl.float32)
    saved = tl.load(
        base + (first + member[:, None]) * ring_row_stride + d[None, :],
        close & (member[:, None] < RATIO - 1),
        other=0,
    )
    raw = tl.where(member[:, None] == RATIO - 1, current[None, :], saved)
    tl.store(Raw + (row * RATIO + member[:, None]) * DIM + d[None, :], raw)
    if WRITE_GROUP_POSITIONS:
        for axis in tl.static_range(3):
            first_position = tl.load(
                base + first * ring_row_stride + DIM + axis, close, other=0
            ).to(tl.int64)
            tl.store(GroupPositions + axis * group_axis_stride + row, first_position)


@triton.jit
def store_decode_group(
    Pooled,
    Lengths,
    Slots,
    PoolTable,
    Pool,
    pool_table_stride,
    pool_page_stride,
    pool_row_stride,
    RATIO: tl.constexpr,
    DIM: tl.constexpr,
    PAGE: tl.constexpr,
    PAGES_PER_BLOCK: tl.constexpr,
    WORLD: tl.constexpr = 1,
    RANK: tl.constexpr = 0,
    INT8: tl.constexpr = False,
):
    row = tl.program_id(0)
    if tl.load(Slots + row) >= 0:
        logical = tl.load(Lengths + row) - 1
        member = logical % RATIO
        d = tl.arange(0, DIM)
        group = logical // RATIO
        if (member == RATIO - 1) & (group % WORLD == RANK):
            group = group // WORLD
            page = group // PAGE
            block = tl.load(
                PoolTable + row * pool_table_stride + page // PAGES_PER_BLOCK
            )
            physical = block * PAGES_PER_BLOCK + page % PAGES_PER_BLOCK
            pool_dst = Pool + physical.to(tl.int64) * pool_page_stride
            pool_dst += (group % PAGE) * pool_row_stride
            key = tl.load(Pooled + row * DIM + d)
            if INT8:
                store_index_int8_row(pool_dst, d, key)
            else:
                tl.store(pool_dst + d, key)


@triton.jit
def store_ring_keys(
    Keys,
    RopePositions,
    Lengths,
    Slots,
    RingTable,
    Ring,
    ring_table_stride,
    ring_page_stride,
    ring_row_stride,
    rope_axis_stride,
    DIM: tl.constexpr,
    RING: tl.constexpr,
):
    """Every key enters the position-addressed ring, closing members included:
    a rejected verify tail can reopen a group closed in the same block."""
    row = tl.program_id(0)
    if tl.load(Slots + row) >= 0:
        logical = tl.load(Lengths + row) - 1
        d = tl.arange(0, DIM)
        ring_id = tl.load(RingTable + row * ring_table_stride)
        ring_dst = Ring + ring_id.to(tl.int64) * ring_page_stride
        ring_dst += (logical % RING) * ring_row_stride
        tl.store(ring_dst + d, tl.load(Keys + row * DIM + d).to(tl.float32))
        for axis in tl.static_range(3):
            position = tl.load(RopePositions + axis * rope_axis_stride + row)
            tl.store(ring_dst + DIM + axis, position.to(tl.float32))


@triton.jit
def _decode_slots(
    Lengths,
    Slots,
    Table,
    Groups,
    Indices,
    Counts,
    table_stride,
    indices_stride,
    PAGE: tl.constexpr,
    WIDTH: tl.constexpr,
    RATIO: tl.constexpr,
    BLOCK: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
):
    row = tl.program_id(0)
    length = tl.load(Lengths + row)
    active = tl.load(Slots + row) >= 0
    columns = tl.arange(0, BLOCK)
    # Complete groups start at a multiple of WORLD, including the causal tail.
    global_columns = columns * WORLD + RANK
    global_width = WIDTH * WORLD
    count = tl.minimum(length, global_width)
    if RATIO > 1:
        logical = global_columns
        if active & (length > global_width):
            history = global_width // RATIO - 1
            group = tl.load(
                Groups + row * history + global_columns // RATIO,
                global_columns < history * RATIO,
                other=0,
            )
            current = (length - 1) // RATIO
            group = tl.where(global_columns < history * RATIO, group, current)
            logical = group.to(tl.int32) * RATIO + global_columns % RATIO
            count = history * RATIO + (length - 1) % RATIO + 1
    else:
        logical = tl.maximum(length - global_width, 0) + global_columns
    live = active & (global_columns < count)
    logical = logical // WORLD
    page = tl.load(Table + row * table_stride + logical // PAGE, live, other=0)
    physical = page * PAGE + logical % PAGE
    tl.store(
        Indices + row * indices_stride + columns,
        tl.where(live, physical, -1),
        columns < WIDTH,
    )
    tl.store(Counts + row, tl.where(active, (count + WORLD - 1 - RANK) // WORLD, 0))


def decode_slots(
    lengths: torch.Tensor,
    slots: torch.Tensor,
    table: torch.Tensor,
    groups: torch.Tensor | None,
    indices: torch.Tensor,
    counts: torch.Tensor,
    page: int,
    ratio: int,
    world: int = 1,
    rank: int = 0,
) -> None:
    rows, width = indices.shape
    _decode_slots[(rows,)](
        lengths,
        slots,
        table,
        groups,
        indices,
        counts,
        table.stride(0),
        indices.stride(0),
        page,
        width,
        ratio if groups is not None else 1,
        triton.next_power_of_2(width),
        world,
        rank,
        num_warps=4,
    )
