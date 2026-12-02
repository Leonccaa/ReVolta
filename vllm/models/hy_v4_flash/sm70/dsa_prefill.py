# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Hy4 sparse prefill: one paged KV tile shared by adjacent queries."""

# The inline MMA helper comes from hy4/d3-idx (58926b4be2), whose scorer
# was adapted from https://github.com/philbert440/hy4-flash-v100 (Apache-2.0).

from importlib import import_module

import torch

from vllm.triton_utils import tl, triton

# Imported only by the SM70 CUDA route.
g = import_module("triton.experimental.gluon")
gl = g.language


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
def _pack(x, y):
    return x.to(gl.uint16, bitcast=True).to(gl.uint32) | (
        y.to(gl.uint16, bitcast=True).to(gl.uint32) << 16
    )


@g.jit
def _operands(x, T: tl.constexpr):
    even, odd = gl.split(x.reshape((T, 8, 2, 2)))
    x0, x2 = gl.split(even)
    x1, x3 = gl.split(odd)
    return _pack(x0, x1), _pack(x2, x3)


@g.jit
def _dot4(a, b, acc, M: tl.constexpr, N: tl.constexpr, F: tl.constexpr):
    a0, a1 = _operands(a, M // 8)
    b0, b1 = _operands(b, N // 8)
    a0 = gl.convert_layout(a0, gl.SliceLayout(1, F))
    a1 = gl.convert_layout(a1, gl.SliceLayout(1, F))
    b0 = gl.convert_layout(b0, gl.SliceLayout(0, F))
    b1 = gl.convert_layout(b1, gl.SliceLayout(0, F))
    return _mma(a0[:, None, :], a1[:, None, :], b0[None, :, :], b1[None, :, :], acc)


@g.jit
def _matrix(acc, M: tl.constexpr, N: tl.constexpr):
    # Each quadpair computes an 8x8 tile. The lane supplies row bits 0/2
    # and column bit 1; the eight registers supply the other three bits.
    lo = gl.join(gl.join(acc[0], acc[1]), gl.join(acc[2], acc[3]))
    hi = gl.join(gl.join(acc[4], acc[5]), gl.join(acc[6], acc[7]))
    return (
        gl.join(lo, hi)
        .reshape((M // 8, N // 8, 2, 2, 2, 2, 2, 2))
        .permute((0, 2, 6, 4, 1, 7, 3, 5))
        .reshape((M, N))
    )


@g.jit
def _fragments(x, M: tl.constexpr, N: tl.constexpr):
    lo, hi = gl.split(
        x.reshape((M // 8, 2, 2, 2, N // 8, 2, 2, 2))
        .permute((0, 4, 1, 6, 3, 7, 2, 5))
        .reshape((M // 8, N // 8, 8, 2, 2, 2))
    )
    lo0, lo1 = gl.split(lo)
    hi0, hi1 = gl.split(hi)
    a, b = gl.split(lo0)
    c, d = gl.split(lo1)
    e, f = gl.split(hi0)
    h, i = gl.split(hi1)
    return a, b, c, d, e, f, h, i


@triton.constexpr_function
def _layouts(n):
    # Put the N quadpair bit next to the N fragment lane bit. Triton 3.6
    # lowers the softmax reductions using contiguous lane bits 1 and 2.
    # Warps vary along M (bits 4/5) and V (bit 4); QK replicates the V bit.
    cols = [1 << bit for bit in range(5, n.bit_length() - 1)]
    nb = 16 if n > 16 else 0
    linear = gl.DistributedLinearLayout
    frag = linear(
        [[0, d // 8, 0] for d in cols],
        [[0, 0, 1], [0, 0, 2], [0, 1, 0], [1, 0, 0], [0, 0, 4]],
        [[2, 0, 0], [4, 0, 0], [0, nb // 8, 0]],
        [],
        [8, n // 8, 8],
    )
    a = linear(
        [[0, 1], [0, 2]],
        [[1, 0], [2, 0], [0, 0], [8, 0], [4, 0]],
        [[16, 0], [32, 0], [0, 0]],
        [],
        [64, 4],
    )
    b = linear(
        [[0, 1], [0, 2]] + [[d, 0] for d in cols],
        [[1, 0], [2, 0], [8, 0], [0, 0], [4, 0]],
        [[0, 0], [0, 0], [nb, 0]],
        [],
        [n, 4],
    )
    c = linear(
        [[0, 4], [2, 0], [0, 1]] + [[0, d] for d in cols],
        [[1, 0], [0, 2], [0, 8], [8, 0], [4, 0]],
        [[16, 0], [32, 0], [0, nb]],
        [],
        [64, n],
    )
    return a, b, c, frag


@triton.constexpr_function
def _value_layout():
    # View B(D,4) as (D/4,4,4) to read one four-key slice of staged K.
    b = _layouts(512)[1]

    def lift(bases):
        return [[d // 4, k, d % 4] for d, k in bases]

    return gl.DistributedLinearLayout(
        lift(b.reg_bases),
        lift(b.lane_bases),
        lift(b.warp_bases),
        [],
        [128, 4, 4],
    )


@g.jit
def _stage(x, X: tl.constexpr, D: tl.constexpr):
    return gl.allocate_shared_memory(
        gl.float16,
        (D // 4, X, 4),
        gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0]),
        x.reshape((X, D // 4, 4)).permute((1, 0, 2)),
    )


@g.jit
def _fragments_by_k(x):
    # The leading K/4 dimension is an array of contiguous (X, 4) tiles.
    return x._reinterpret(gl.float16, x.shape, gl.SwizzledSharedLayout(1, 1, 1, [1, 0]))


@g.jit
def _scores(q, k, D: tl.constexpr):
    A: tl.constexpr = _layouts(16)[0]
    B: tl.constexpr = _layouts(16)[1]
    F: tl.constexpr = _layouts(16)[3]
    q = _fragments_by_k(q)
    k = _fragments_by_k(k)
    acc = (gl.full((8, 2, 8), 0, gl.float32, F),) * 8
    for i in range(D // 4):
        acc = _dot4(q.index(i).load(A), k.index(i).load(B), acc, 64, 16, F)
    return _matrix(acc, 64, 16)


@g.jit
def _values(p, k, acc):
    A: tl.constexpr = _layouts(512)[0]
    B: tl.constexpr = _layouts(512)[1]
    F: tl.constexpr = _layouts(512)[3]
    pieces = _fragments(acc, 64, 512)
    frag = ()  # type: tuple
    for i in gl.static_range(8):
        frag += (gl.convert_layout(pieces[i], F),)
    p = _fragments_by_k(p)
    for i in gl.static_range(4):
        v = k.slice(i * 4, 4, dim=1).load(_value_layout())
        value = v.permute((0, 2, 1)).reshape((512, 4))
        frag = _dot4(p.index(i).load(A), gl.convert_layout(value, B), frag, 64, 512, F)
    return _matrix(frag, 64, 512)


@g.jit
def _fp8_to_float(bits):
    # Same exact E4M3FN software decoding as the paged reader.
    b = bits.to(gl.int32)
    exponent = (b >> 3) & 15
    mantissa = b & 7
    sign = (b & 128) << 24
    normal = sign | ((exponent + 120) << 23) | (mantissa << 20)
    subnormal = mantissa.to(gl.float32) * (2.0**-9)
    sub = (subnormal.to(gl.int32, bitcast=True) | sign).to(gl.float32, bitcast=True)
    value = gl.where(exponent == 0, sub, normal.to(gl.float32, bitcast=True))
    return gl.where((b & 127) == 127, float("nan"), value)


@g.jit
def _prefill(
    Q,
    KV,
    Slots,
    Masks,
    Sizes,
    Blocks,
    Sinks,
    Out,
    LSE,
    stride_qt,
    stride_qh,
    stride_kvp,
    stride_kvr,
    stride_out,
    HEADS: tl.constexpr,
    CAP: tl.constexpr,
    PAGE: tl.constexpr,
    SCALE: tl.constexpr,
):
    block = gl.program_id(0)
    start = gl.load(Blocks + 2 * block)
    end = gl.load(Blocks + 2 * block + 1)
    QL: tl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [8, 1], [1, 0])
    KL: tl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [4, 2], [1, 0])
    CL: tl.constexpr = _layouts(16)[2]
    VL: tl.constexpr = _layouts(512)[2]
    H: tl.constexpr = 32 if HEADS > 16 else 16
    m = gl.arange(0, 64, layout=gl.SliceLayout(1, QL))
    row = start + m // H
    h = m % H
    qb = Q + row * stride_qt + h * stride_qh
    d = gl.arange(0, 512, layout=gl.SliceLayout(0, QL))
    r = gl.arange(0, 64, layout=gl.SliceLayout(0, QL))
    live_q = (row < end) & (h < HEADS)
    q = _stage(gl.load(qb[:, None] + d[None, :], live_q[:, None], other=0), 64, 512)
    qr = _stage(
        gl.load(qb[:, None] + 512 + r[None, :], live_q[:, None], other=0), 64, 64
    )
    mi = gl.arange(0, 64, layout=gl.SliceLayout(1, CL))
    if LSE is None:
        mx = gl.load(Sinks + mi % H, mi % H < HEADS, other=0)
        z = gl.full((64,), 1, gl.float32, gl.SliceLayout(1, CL))
    else:
        mx = gl.full((64,), -float("inf"), gl.float32, gl.SliceLayout(1, CL))
        z = gl.full((64,), 0, gl.float32, gl.SliceLayout(1, CL))
    acc = gl.full((64, 512), 0, gl.float32, VL)
    size = gl.load(Sizes + block)
    n = gl.arange(0, 16, layout=gl.SliceLayout(1, KL))
    kd = gl.arange(0, 512, layout=gl.SliceLayout(0, KL))
    kr = gl.arange(0, 64, layout=gl.SliceLayout(0, KL))
    for pos in range(0, size, 16):
        live_k = pos + n < size
        slot = gl.load(Slots + block * CAP + pos + n, live_k, other=0)
        mask = gl.load(Masks + block * CAP + pos + n, live_k, other=0)
        ptr = KV + (slot // PAGE).to(gl.int64) * stride_kvp + (slot % PAGE) * stride_kvr
        k = gl.load(ptr[:, None] + kd[None, :], live_k[:, None], other=0)
        if KV.dtype.element_ty == gl.int8 or KV.dtype.element_ty == gl.uint8:
            scales = (ptr + 512).to(gl.pointer_type(gl.float32))
            scale = gl.load(
                scales[:, None] + kd[None, :] // 128, live_k[:, None], other=0
            )
            decoded = (
                _fp8_to_float(k)
                if KV.dtype.element_ty == gl.uint8
                else k.to(gl.float32)
            )
            k = (decoded * scale).to(gl.float16)
            rope = (ptr + 528).to(gl.pointer_type(gl.float16))
        else:
            rope = ptr + 512
        k_shared = _stage(k, 16, 512)
        rope_shared = _stage(
            gl.load(rope[:, None] + kr[None, :], live_k[:, None], other=0), 16, 64
        )
        logits = (_scores(q, k_shared, 512) + _scores(qr, rope_shared, 64)) * SCALE
        mask = gl.convert_layout(mask, gl.SliceLayout(0, CL))
        active = ((mask[None, :] >> (mi[:, None] // H)) & 1) != 0
        logits = gl.where(active, logits, -float("inf"))
        new_mx = gl.maximum(mx, gl.max(logits, 1))
        # A DCP row may have no selected key in this tile (or in any tile).
        base = gl.where(new_mx == -float("inf"), 0.0, new_mx)
        alpha = gl.exp(mx - base)
        p = gl.exp(logits - base[:, None])
        z = z * alpha + gl.sum(p, 1)
        mx = new_mx
        acc *= gl.convert_layout(alpha, gl.SliceLayout(1, VL))[:, None]
        acc = _values(_stage(p.to(gl.float16), 64, 16), k_shared, acc)

    if LSE is not None:
        gl.store(
            LSE + (start + mi // H) * HEADS + mi % H,
            mx + gl.log(z),
            (start + mi // H < end) & (mi % H < HEADS),
        )
    z = gl.convert_layout(gl.where(z == 0, 1.0, z), gl.SliceLayout(1, VL))
    oi = gl.arange(0, 64, layout=gl.SliceLayout(1, VL))
    od = gl.arange(0, 512, layout=gl.SliceLayout(0, VL))
    out = Out + (start + oi // H) * stride_out + (oi % H) * 512
    gl.store(
        out[:, None] + od[None, :],
        acc / z[:, None],
        ((start + oi // H < end) & (oi % H < HEADS))[:, None],
    )


def _block_union(
    slots: torch.Tensor, counts: torch.Tensor, blocks: torch.Tensor, rows: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compact each block's physical slots and row membership on the device."""
    width = slots.shape[1]
    capacity = rows * width
    offset = torch.arange(rows, device=slots.device)
    pos = blocks[:, :1] + offset
    safe = torch.minimum(pos, blocks[:, 1:] - 1)
    col = torch.arange(width, device=slots.device)
    live = (pos < blocks[:, 1:])[:, :, None] & (col < counts[safe, None])
    # Sorting encoded (slot, row) makes repeated (slot, row) pairs adjacent.
    missing = torch.iinfo(torch.int64).max
    key = slots[safe].to(torch.int64) * rows + offset[:, None]
    key = key.masked_fill(~live, missing).flatten(1).sort().values
    physical = key // rows
    valid = key != missing
    first = valid & torch.cat(
        (
            torch.ones_like(physical[:, :1], dtype=torch.bool),
            physical[:, 1:] != physical[:, :-1],
        ),
        dim=1,
    )
    unique_pair = valid & torch.cat(
        (torch.ones_like(key[:, :1], dtype=torch.bool), key[:, 1:] != key[:, :-1]),
        dim=1,
    )
    prefix = first.cumsum(dim=1, dtype=torch.int64)
    size = prefix[:, -1].to(torch.int32)
    index = prefix - 1
    # Scatter neutral zeros to the original columns for non-contributors.
    # One contribution per (slot, row) makes addition equivalent to bitwise OR.
    column = torch.arange(capacity, device=slots.device)
    union = torch.zeros((len(blocks), capacity), device=slots.device, dtype=torch.int32)
    masks = torch.zeros_like(union)
    union.scatter_reduce_(
        1,
        torch.where(first, index, column),
        physical.masked_fill(~first, 0).to(torch.int32),
        reduce="amax",
    )
    contribution = (1 << (key % rows)).masked_fill(~unique_pair, 0).to(torch.int32)
    masks.scatter_add_(1, torch.where(unique_pair, index, column), contribution)
    return union, masks, size


def _launch_prefill(q, cache, blocks, union, masks, sizes, sinks, scale, lse):
    tokens, heads, _ = q.shape
    out = q.new_empty(
        (tokens, heads, 512), dtype=q.dtype if lse is None else torch.float32
    )
    _prefill[(len(blocks),)](
        q,
        cache,
        union,
        masks,
        sizes,
        blocks,
        sinks,
        out,
        lse,
        q.stride(0),
        q.stride(1),
        cache.stride(0),
        cache.stride(1),
        out.stride(0),
        heads,
        union.shape[1],
        cache.shape[1],
        scale,
        num_warps=8,
    )
    return out


def sparse_prefill(
    q: torch.Tensor,
    cache: torch.Tensor,
    slots: torch.Tensor,
    counts: torch.Tensor,
    sinks: torch.Tensor | None,
    scale: float,
    spans: list[tuple[int, int]],
    lse: torch.Tensor | None = None,
) -> torch.Tensor:
    """Attend to the local selection, without sharing KV across requests."""
    rows = 2 if q.shape[1] > 16 else 4
    blocks = torch.tensor(
        [
            (i, min(i + rows, end))
            for start, end in spans
            for i in range(start, end, rows)
        ],
        dtype=torch.int32,
        device="cpu",
    ).to(q.device, non_blocking=True)
    union, masks, sizes = _block_union(slots, counts, blocks, rows)
    return _launch_prefill(q, cache, blocks, union, masks, sizes, sinks, scale, lse)
