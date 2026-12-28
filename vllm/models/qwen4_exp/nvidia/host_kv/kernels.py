# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-layer QSA prototype metadata and UVA transfers.

All launches use one stream. Debug assertions are deliberately enabled by the
caller: invalid metadata must fail before a payload or residency mutation.
Host loads use ordinary vector tl.load, without a cache modifier.
"""

from vllm.triton_utils import tl, triton


@triton.jit
def host_offsets(
    page,
    plane,
    token,
    head,
    dim,
    HS0: tl.constexpr,
    HS1: tl.constexpr,
    HS2: tl.constexpr,
    HS3: tl.constexpr,
    P: tl.constexpr,
):
    # Each independent product must be wide before addition to the page term.
    return (
        tl.cast(page, tl.int64) * HS0
        + tl.cast(plane, tl.int64) * HS1
        + (tl.cast(token, tl.int64) % P) * HS2
        + tl.cast(head, tl.int64) * HS3
        + dim
    )


@triton.jit
def claim_writes(
    Req, Pos, Claims, N: tl.constexpr, R: tl.constexpr, T: tl.constexpr, B: tl.constexpr
):
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    req = tl.load(Req + i, i < N, 0)
    pos = tl.load(Pos + i, i < N, -1)
    active = (i < N) & (pos != -1)
    valid = (req >= 0) & (req < R) & (pos >= 0) & (pos < T)
    tl.device_assert((~active) | valid, "invalid host KV write coordinate")
    old = tl.atomic_xchg(
        Claims + req * T + pos, i + 1, sem="relaxed", mask=active & valid
    )
    tl.device_assert((~active) | (old == 0), "duplicate host KV write coordinate")


@triton.jit
def write_rows(
    K,
    V,
    Req,
    Pos,
    Table,
    Host,
    Hot,
    Map,
    KS0: tl.constexpr,
    KS1: tl.constexpr,
    VS0: tl.constexpr,
    VS1: tl.constexpr,
    HS0: tl.constexpr,
    HS1: tl.constexpr,
    HS2: tl.constexpr,
    HS3: tl.constexpr,
    P: tl.constexpr,
    C: tl.constexpr,
    G: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    x = tl.arange(0, B).to(tl.int64)
    req = tl.load(Req + row).to(tl.int64)
    pos = tl.load(Pos + row).to(tl.int64)
    valid = pos >= 0
    page = tl.load(Table + req * C + tl.maximum(pos, 0) // P, valid, 0).to(tl.int64)
    host_offset = host_offsets(page, 0, pos, x // D, x % D, HS0, HS1, HS2, HS3, P)
    key = tl.load(K + row * KS0 + (x // D) * KS1 + x % D, valid & (x < H * D), 0)
    value = tl.load(V + row * VS0 + (x // D) * VS1 + x % D, valid & (x < H * D), 0)
    tl.store(Host + host_offset, key, valid & (x < H * D))
    tl.store(Host + host_offset + HS1, value, valid & (x < H * D))
    slot = tl.load(Map + req * G + tl.maximum(pos, 0) // 4, valid, -1)
    hot_offset = slot.to(tl.int64) * (8 * H * D) + (pos % 4) * H * D + x
    tl.store(Hot + hot_offset, key, valid & (slot >= 0) & (x < H * D))
    tl.store(Hot + hot_offset + 4 * H * D, value, valid & (slot >= 0) & (x < H * D))


@triton.jit
def commit_writes(
    Req, Pos, Ready, Claims, N: tl.constexpr, T: tl.constexpr, B: tl.constexpr
):
    x = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    req = tl.load(Req + x, x < N, 0)
    pos = tl.load(Pos + x, x < N, -1)
    tl.store(Ready + req * T + pos, 1, (x < N) & (pos >= 0))
    # Only addresses claimed by this batch need clearing for the next write.
    tl.store(Claims + req * T + pos, 0, (x < N) & (pos >= 0))


@triton.jit
def append_wanted(gid, valid, Wanted, Touched, Count, M: tl.constexpr):
    old = tl.atomic_xchg(Wanted + gid, 1, mask=valid, sem="relaxed")
    first = valid & (old == 0)
    rank = tl.cumsum(first.to(tl.int32)) - 1
    count = tl.sum(first.to(tl.int32), 0)
    if count > 0:
        start = tl.atomic_add(Count, count, sem="relaxed")
        tl.device_assert(start + count <= M, "host KV wanted bound exceeded")
        tl.store(Touched + start + rank, gid, first & (start + rank < M))


@triton.jit
def mark_selection(
    Indices,
    Req,
    Length,
    QueryPos,
    Ready,
    Wanted,
    Touched,
    Count,
    R: tl.constexpr,
    T: tl.constexpr,
    G: tl.constexpr,
    W: tl.constexpr,
    M: tl.constexpr,
    B: tl.constexpr,
    QSA_COLUMNS: tl.constexpr,
    QSA_WIDTH: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1).to(tl.int64) * B + tl.arange(0, B)
    req = tl.load(Req + row)
    tl.device_assert((req >= 0) & (req < R), "invalid host KV request")
    safe_req = tl.minimum(tl.maximum(req, 0), R - 1)
    length = tl.load(Length + safe_req)
    qpos = tl.load(QueryPos + row)
    token = tl.load(Indices + row * W + col, col < W, -1)
    tl.device_assert((token >= -1) & (token < T), "invalid host KV selection")
    # Causal and padding masks are applied in logical coordinates, before
    # remapping. Attention still receives every original selection column.
    valid = (col < W) & (token >= 0) & (token < T) & (token < length) & (token <= qpos)
    ready = tl.load(Ready + safe_req * T + tl.maximum(token, 0), valid, 1)
    tl.device_assert((~valid) | (ready == 1), "selected KV is not committed")
    if QSA_COLUMNS:
        # QSA emits quartets (pairs after DCP2 interleave 1/2 localization),
        # followed by one open-group suffix and padding. Verify the contract
        # before using the tighter capacity bound.
        first_col = col // QSA_COLUMNS * QSA_COLUMNS
        first = tl.load(Indices + row * W + first_col, col < W, -1)
        tl.device_assert(
            (col >= W) | (token < 0) | ((first >= 0) & (token // 4 == first // 4)),
            "host KV QSA group layout exceeded",
        )
        tl.device_assert(
            (col >= W) | (col < QSA_WIDTH) | (token < 0),
            "host KV QSA group layout exceeded",
        )
        # Claim once per group while checking ready/causality for every
        # column. Remapping still preserves every original attention column.
        groups = tl.reshape(
            tl.where(valid, token // 4, -1), (B // QSA_COLUMNS, QSA_COLUMNS)
        )
        group = tl.max(groups, 1)
        append_wanted(
            safe_req * G + tl.maximum(group, 0), group >= 0, Wanted, Touched, Count, M
        )
    else:
        append_wanted(
            safe_req * G + tl.maximum(token, 0) // 4, valid, Wanted, Touched, Count, M
        )


@triton.jit
def mark_tail(
    Length,
    Ready,
    Wanted,
    Touched,
    Count,
    R: tl.constexpr,
    T: tl.constexpr,
    G: tl.constexpr,
    M: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    length = tl.load(Length + req)
    tl.device_assert((length >= 0) & (length <= T), "invalid host KV length")
    # A sliding 32-token suffix intersects nine groups when unaligned.
    x = tl.arange(0, 32)
    token = length - 32 + x
    valid = (token >= 0) & (token < T)
    ready = tl.load(Ready + req * T + token, valid, 1)
    tl.device_assert((~valid) | (ready == 1), "tail KV is not committed")
    group = tl.maximum(token, 0) // 4
    append_wanted(req * G + group, valid, Wanted, Touched, Count, M)


@triton.jit
def prepare_slot_priorities(
    Wanted,
    Owner,
    Age,
    Clock,
    Priority,
    S: tl.constexpr,
    B: tl.constexpr,
):
    x = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    owner = tl.load(Owner + x, x < S, -1)
    age = tl.load(Age + x, x < S, 0)
    needed = tl.load(Wanted + tl.maximum(owner, 0), (x < S) & (owner >= 0), 0)
    clock = tl.load(Clock)
    priority = tl.where(needed == 0, age, 0x7FFFFFFFFFFFFFFF)
    tl.store(Priority + x, priority, x < S)
    tl.store(Age + x, clock, (x < S) & (needed != 0))


@triton.jit
def gather_groups(
    Host,
    Hot,
    Table,
    Ready,
    Misses,
    MissSlots,
    Count,
    HS0: tl.constexpr,
    HS1: tl.constexpr,
    HS2: tl.constexpr,
    HS3: tl.constexpr,
    P: tl.constexpr,
    C: tl.constexpr,
    T: tl.constexpr,
    G: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
):
    x = tl.arange(0, B).to(tl.int64)
    plane = x // (4 * H * D)
    within = x // (H * D) % 4
    head, dim = x // D % H, x % D
    # Fixed worker grid, with no per-capacity empty CTA. Count stays on device.
    for i in range(tl.program_id(0), tl.load(Count), tl.num_programs(0)):
        gid = tl.load(Misses + i).to(tl.int64)
        slot = tl.load(MissSlots + i).to(tl.int64)
        req, group = gid // G, gid % G
        token = group * 4 + within
        page = tl.load(Table + req * C + token // P).to(tl.int64)
        ready = tl.load(Ready + req * T + token, token < T, 0)
        offset = host_offsets(page, plane, token, head, dim, HS0, HS1, HS2, HS3, P)
        # Copy every committed row, independently of current visibility.
        payload = tl.load(
            Host + offset, (x < 8 * H * D) & (token < T) & (ready != 0), 0
        )
        tl.store(Hot + slot * (8 * H * D) + x, payload, x < 8 * H * D)


@triton.jit
def remap_selection(
    Indices,
    Req,
    Length,
    QueryPos,
    Map,
    Out,
    T: tl.constexpr,
    G: tl.constexpr,
    W: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1).to(tl.int64) * B + tl.arange(0, B)
    req = tl.load(Req + row)
    length = tl.load(Length + req)
    qpos = tl.load(QueryPos + row)
    token = tl.load(Indices + row * W + col, col < W, -1)
    valid = (col < W) & (token >= 0) & (token < length) & (token <= qpos)
    slot = tl.load(Map + req * G + tl.maximum(token, 0) // 4, valid, -1)
    tl.device_assert((~valid) | (slot >= 0), "selected KV has no hot slot")
    tl.store(Out + row * W + col, tl.where(valid, slot * 4 + token % 4, -1), col < W)


@triton.jit
def retire_slots(
    Length, Map, Owner, Age, G: tl.constexpr, S: tl.constexpr, B: tl.constexpr
):
    x = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    gid = tl.load(Owner + x, x < S, -1)
    length = tl.load(Length + tl.maximum(gid, 0) // G, (x < S) & (gid >= 0), 0)
    retire = (x < S) & (gid >= 0) & ((gid.to(tl.int64) % G + 1) * 4 > length)
    tl.store(Map + gid, -1, retire)
    tl.store(Owner + x, -1, retire)
    tl.store(Age + x, 0, retire)


@triton.jit
def truncate_ready(Length, Ready, R: tl.constexpr, T: tl.constexpr, B: tl.constexpr):
    x = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    req, pos = x // T, x % T
    length = tl.load(Length + req, req < R, 0)
    tl.device_assert((length >= 0) & (length <= T), "invalid truncate length")
    tl.store(Ready + x, 0, (req < R) & (pos >= length))
