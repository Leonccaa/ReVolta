# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Volta IndexPool decode scorer (16 heads, 128 dimensions)."""

# Adapted from https://github.com/philbert440/hy4-flash-v100 (Apache-2.0),
# f3d86c42e9:csrc/sm70_turbomind/ops/hy4_idx_tc_sm70.cu (idx_tc_scores_kernel).
# Use Triton/Gluon for lane layout, add INT8 codes with FP32 scales,
# and leave candidate selection to the existing local and DCP paths.

from importlib import import_module

import torch

from vllm.triton_utils import tl, triton

# Imported only by the Volta route. The portable Triton shim has no Gluon API.
g = import_module("triton.experimental.gluon")
gl = g.language

_LANES = gl.constexpr(gl.BlockedLayout([1], [32], [4], [0]))
_WORDS = gl.constexpr(gl.BlockedLayout([1, 4], [32, 1], [4, 1], [1, 0]))
_TILE = gl.constexpr(128)
_TILES_PER_CHUNK = gl.constexpr(16)


@g.jit
def _upper(
    Lengths,
    Slots,
    row,
    RATIO: tl.constexpr,
    K: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
):
    length = gl.load(Lengths + row)
    live = (gl.load(Slots + row) >= 0) & (length > K * RATIO)
    return (gl.where(live, (length - 1) // RATIO, 0) + WORLD - 1 - RANK) // WORLD


@g.jit
def _word(words, i: tl.constexpr):
    index = gl.full((_TILE, 1), i, gl.int32, gl.constexpr(_WORDS))
    return gl.convert_layout(
        gl.gather(words, index, 1).reshape((_TILE,)), gl.constexpr(_LANES)
    )


@g.jit
def _half2(x, y):
    lo = x.to(gl.int8).to(gl.float16).to(gl.uint16, bitcast=True)
    hi = y.to(gl.int8).to(gl.float16).to(gl.uint16, bitcast=True)
    return lo.to(gl.uint32) | (hi.to(gl.uint32) << 16)


@g.jit
def _mma(a0, a1, b0, b1, acc):
    return gl.inline_asm_elementwise(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{$0,$1,$2,$3,$4,$5,$6,$7}, {$8,$9}, {$10,$11}, "
        "{$12,$13,$14,$15,$16,$17,$18,$19};",
        constraints="=f,=f,=f,=f,=f,=f,=f,=f,r,r,r,r,f,f,f,f,f,f,f,f",
        args=(a0, a1, b0, b1) + acc,
        dtype=(gl.float32,) * 8,
        is_pure=True,
        pack=1,
    )


@g.jit
def _headsum(x):
    return gl.inline_asm_elementwise(
        "{ .reg .f32 t; shfl.sync.bfly.b32 t, $1, 1, 31, -1; "
        "add.f32 t, t, $1; shfl.sync.bfly.b32 $0, t, 16, 31, -1; "
        "add.f32 $0, $0, t; }",
        constraints="=f,f",
        args=[x],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )


@g.jit
def _index_scores_tc(
    Q,
    W,
    Pool,
    Table,
    Logits,
    Lengths,
    Slots,
    stride_qt,
    stride_qh,
    stride_pool_p,
    stride_pool_g,
    stride_table,
    GROUPS,
    WIDTH: tl.constexpr,
    PAGE: tl.constexpr,
    PAGES_PER_BLOCK: tl.constexpr,
    RATIO: tl.constexpr,
    K: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    INT8: tl.constexpr,
):
    # Metadata repeats the same block table for each row of a uniform request.
    row0 = gl.program_id(1) * WIDTH
    start = (gl.program_id(2) * _TILES_PER_CHUNK + gl.program_id(0)) * _TILE
    lane = gl.arange(0, _TILE, layout=gl.constexpr(_LANES))
    # The Volta instruction computes one 8x8 tile per quadpair. Fragment
    # loads own one key per lane; outputs use a different lane mapping.
    tile = start + (lane // 32) * 32 + (lane // 4 % 4) * 8
    frag = (lane & 3) + (lane & 16) // 4
    key = tile + frag
    max_upper = 0
    for j in gl.static_range(WIDTH):
        max_upper = gl.maximum(
            max_upper, _upper(Lengths, Slots, row0 + j, RATIO, K, WORLD, RANK)
        )
    if start < max_upper:
        live = (key < max_upper) & (key < GROUPS)
        page = key // PAGE
        block = gl.load(
            Table + row0 * stride_table + page // PAGES_PER_BLOCK, live, other=0
        )
        phys = block.to(gl.int64) * PAGES_PER_BLOCK + page % PAGES_PER_BLOCK
        ptr = Pool + phys * stride_pool_p + (key % PAGE) * stride_pool_g
        # Read a whole key once. Keeping packed words in registers allows all
        # verify rows of this request to use the same keys without a gather buffer.
        WORDS: tl.constexpr = 32 if INT8 else 64
        word = gl.arange(0, WORDS, layout=gl.SliceLayout(0, gl.constexpr(_WORDS)))
        key_ptr = gl.convert_layout(ptr, gl.SliceLayout(1, gl.constexpr(_WORDS)))
        key_live = gl.convert_layout(live, gl.SliceLayout(1, gl.constexpr(_WORDS)))
        words = gl.load(
            key_ptr[:, None].to(gl.pointer_type(gl.uint32)) + word[None, :],
            key_live[:, None],
            other=0,
        )
        if INT8:
            scale = gl.load((ptr + 128).to(gl.pointer_type(gl.float32)), live, other=0)
        acc_head = (lane & 1) + (lane & 16) // 4
        for r in range(WIDTH):
            row = row0 + r
            upper = _upper(Lengths, Slots, row, RATIO, K, WORLD, RANK)
            h = Q + row * stride_qt + frag * stride_qh
            q0 = h.to(gl.pointer_type(gl.uint32))
            q1 = (h + 8 * stride_qh).to(gl.pointer_type(gl.uint32))
            zero = gl.full((_TILE,), 0.0, gl.float32, gl.constexpr(_LANES))
            a = (zero,) * 8
            b = (zero,) * 8
            for d in gl.static_range(0, 128, 4):
                if INT8:
                    w = _word(words, d // 4)
                    k0 = _half2(w, w >> 8)
                    k1 = _half2(w >> 16, w >> 24)
                else:
                    k0 = _word(words, d // 2)
                    k1 = _word(words, d // 2 + 1)
                a = _mma(gl.load(q0 + d // 2), gl.load(q0 + d // 2 + 1), k0, k1, a)
                b = _mma(gl.load(q1 + d // 2), gl.load(q1 + d // 2 + 1), k0, k1, b)
            wbase = W + row * 16 + acc_head
            w0 = gl.load(wbase)
            w2 = gl.load(wbase + 2)
            w8 = gl.load(wbase + 8)
            w10 = gl.load(wbase + 10)
            for c in gl.static_range(4):
                summed = _headsum(
                    gl.maximum(a[(0, 1, 4, 5)[c]], 0.0) * w0
                    + gl.maximum(a[(2, 3, 6, 7)[c]], 0.0) * w2
                    + gl.maximum(b[(0, 1, 4, 5)[c]], 0.0) * w8
                    + gl.maximum(b[(2, 3, 6, 7)[c]], 0.0) * w10
                )
                col_in_tile = (lane & 2) + (0, 1, 4, 5)[c]
                col = tile + col_in_tile
                store = ((lane & 17) == 0) & (col < GROUPS)
                if INT8:
                    owner = (lane & 12) | (col_in_tile & 3) | ((col_in_tile & 4) << 2)
                    summed *= gl.inline_asm_elementwise(
                        "shfl.sync.idx.b32 $0, $1, $2, 31, -1;",
                        constraints="=f,f,r",
                        args=[scale, owner],
                        dtype=gl.float32,
                        is_pure=True,
                        pack=1,
                    )
                if WORLD == 1:
                    gl.store(
                        Logits + row * GROUPS + col,
                        gl.where(col < upper, summed, -float("inf")),
                        store,
                    )
                else:
                    gl.store(Logits + row * GROUPS + col, summed, store & (col < upper))
    elif WORLD == 1:
        for r in range(WIDTH):
            col = start + lane
            gl.store(Logits + (row0 + r) * GROUPS + col, -float("inf"), col < GROUPS)


def index_scores_tc(
    q: torch.Tensor,
    weights: torch.Tensor,
    pool: torch.Tensor,
    table: torch.Tensor,
    logits: torch.Tensor,
    lengths: torch.Tensor,
    slots: torch.Tensor,
    ratio: int,
    pages_per_block: int,
    group_topk: int,
    world: int,
    rank: int,
    query_len: int,
) -> torch.Tensor:
    groups = logits.shape[1]
    tiles = triton.cdiv(groups, _TILE.value)
    # Visit a 2048-key region across requests before the next region, so
    # requests sharing physical prefix pages may hit the same L2 lines.
    grid = (
        min(tiles, _TILES_PER_CHUNK.value),
        q.shape[0] // query_len,
        triton.cdiv(tiles, _TILES_PER_CHUNK.value),
    )
    _index_scores_tc[grid](
        q,
        weights,
        pool,
        table,
        logits,
        lengths,
        slots,
        q.stride(0),
        q.stride(1),
        pool.stride(0),
        pool.stride(1),
        table.stride(0),
        groups,
        query_len,
        pool.shape[1],
        pages_per_block,
        ratio,
        group_topk,
        world,
        rank,
        pool.dtype == torch.int8,
        num_warps=4,
    )
    return logits
