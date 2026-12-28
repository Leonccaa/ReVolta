# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixed-grid hot slot allocation, victim selection and miss tracking."""

from vllm.triton_utils import tl, triton


@triton.jit
def clear_wanted(Wanted, Touched, Count, B: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    active = i < tl.load(Count)
    gid = tl.load(Touched + i, active, 0)
    tl.store(Wanted + gid, 0, active)


@triton.jit
def begin_gather(WantedCount, MissCount, Clock):
    tl.store(WantedCount, 0)
    tl.store(MissCount, 0)
    tl.store(Clock, tl.load(Clock) + 1)


@triton.jit
def map_key(gid, Loc, GPB: tl.constexpr):
    if Loc is None:
        return gid
    else:
        safe = tl.maximum(gid, 0)
        return tl.load(Loc + safe // GPB) * GPB + safe % GPB


@triton.jit
def collect_misses(
    Touched,
    WantedCount,
    Map,
    Age,
    Clock,
    Misses,
    Count,
    M: tl.constexpr,
    B: tl.constexpr,
    Loc=None,
    GPB: tl.constexpr = 1,
):
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    active = i < tl.load(WantedCount)
    gid = tl.load(Touched + i, active, 0)
    slot = tl.load(Map + map_key(gid, Loc, GPB), active, -1)
    missing = active & (slot < 0)
    tl.store(Age + tl.maximum(slot, 0), tl.load(Clock), active & (slot >= 0))
    rank = tl.cumsum(missing.to(tl.int32)) - 1
    count = tl.sum(missing.to(tl.int32), 0)
    if count > 0:
        start = tl.atomic_add(Count, count, sem="relaxed")
        tl.device_assert(start + count <= M, "host KV miss bound exceeded")
        tl.store(Misses + start + rank, gid, missing & (start + rank < M))


@triton.jit
def victim_bucket(
    x, Wanted, Owner, Age, Clock, S: tl.constexpr, Part=None, KPB: tl.constexpr = 1
):
    owner = tl.load(Owner + x, x < S, -1)
    age = tl.load(Age + x, x < S, 0)
    needed = tl.load(Wanted + tl.maximum(owner, 0), (x < S) & (owner >= 0), 0)
    # Free, older than eight calls, recently touched resident. Wanted
    # always wins over age, including current hits whose age was just updated.
    # Owner -2 is a reserved shared-region slot (an in-use ID page): never.
    bucket = tl.where(owner < 0, 0, tl.where(age < tl.load(Clock) - 8, 1, 2))
    eligible = (x < S) & (needed == 0) & (owner != -2)
    if Part is not None:
        eligible = eligible & (tl.load(Part + x // KPB, x < S, 0) != 0)
    return tl.where(eligible, bucket, 3)


@triton.jit
def shared_victim_bucket(
    x,
    Wanted,
    Owner,
    Age,
    Clock,
    Resolved,
    Part,
    S: tl.constexpr,
    KPB: tl.constexpr,
    MINE: tl.constexpr,
):
    """``victim_bucket`` over the caller's partition of a shared hot map
    (``host_hot_mode=shared``): the other partition's slots are never
    victims. A wanted group protects only the slot this fill resolved it to
    (``Resolved``, private to the stream); a wanted group's orphan here
    (it missed, its copy is elsewhere) is a victim like any other slot.
    Every input is the stream's own, so count and select agree."""
    valid = x < S
    owner = tl.load(Owner + x, valid, -1)
    age = tl.load(Age + x, valid, 0)
    resident = valid & (owner >= 0)
    needed = tl.load(Wanted + tl.maximum(owner, 0), resident, 0)
    resolved = tl.load(Resolved + tl.maximum(owner, 0), resident & (needed != 0), -1)
    part = tl.load(Part + x // KPB, valid, 1 - MINE).to(tl.int32)
    bucket = tl.where(owner < 0, 0, tl.where(age < tl.load(Clock) - 8, 1, 2))
    protected = (needed != 0) & (resolved == x)
    mine = valid & ~protected & (owner != -2) & (part == MINE)
    return tl.where(mine, bucket, 3)


@triton.jit
def count_victim_buckets(
    Wanted,
    Owner,
    Age,
    Clock,
    Count,
    Counts,
    Hand,
    S: tl.constexpr,
    C: tl.constexpr,
    B: tl.constexpr,
    SHARED: tl.constexpr = False,
    Resolved=None,
    Part=None,
    KPB: tl.constexpr = 1,
    MINE: tl.constexpr = 0,
):
    if tl.load(Count) > 0:
        tile = tl.program_id(0)
        chunk: tl.constexpr = triton.cdiv(S, C * B) * B
        free, old, recent = 0, 0, 0
        for base in range(
            tile.to(tl.int64) * chunk, (tile + 1).to(tl.int64) * chunk, B
        ):
            offset = base + tl.arange(0, B)
            x = offset + tl.load(Hand)
            x = tl.where(x >= S, x - S, x)
            if SHARED:
                bucket = shared_victim_bucket(
                    x, Wanted, Owner, Age, Clock, Resolved, Part, S, KPB, MINE
                )
            else:
                bucket = victim_bucket(x, Wanted, Owner, Age, Clock, S, Part, KPB)
            bucket = tl.where(offset < S, bucket, 3)
            free += tl.sum((bucket == 0).to(tl.int32), 0)
            old += tl.sum((bucket == 1).to(tl.int32), 0)
            recent += tl.sum((bucket == 2).to(tl.int32), 0)
        tl.store(Counts + tile, free)
        tl.store(Counts + C + tile, old)
        tl.store(Counts + 2 * C + tile, recent)


@triton.jit
def select_bucket_victims(
    Wanted,
    Owner,
    Age,
    Clock,
    Count,
    Counts,
    Victims,
    Hand,
    S: tl.constexpr,
    C: tl.constexpr,
    B: tl.constexpr,
    CB: tl.constexpr,
    SHARED: tl.constexpr = False,
    Resolved=None,
    Part=None,
    KPB: tl.constexpr = 1,
    MINE: tl.constexpr = 0,
):
    count = tl.load(Count)
    if count > 0:
        tile = tl.program_id(0)
        tiles = tl.arange(0, CB)
        free = tl.load(Counts + tiles, tiles < C, 0)
        old = tl.load(Counts + C + tiles, tiles < C, 0)
        recent = tl.load(Counts + 2 * C + tiles, tiles < C, 0)
        free_start = tl.sum(tl.where(tiles < tile, free, 0), 0)
        old_start = tl.sum(free, 0) + tl.sum(tl.where(tiles < tile, old, 0), 0)
        recent_start = tl.sum(free + old, 0) + tl.sum(
            tl.where(tiles < tile, recent, 0), 0
        )
        if tl.sum(free + old + recent, 0) < count:
            # No CTA writes victims in this case. Clear the downstream count
            # even when assertions are disabled, so stale scratch is unusable.
            if tile == 0:
                tl.store(Count, 0)
            tl.device_assert(False, "host KV capacity exceeded")
        else:
            chunk: tl.constexpr = triton.cdiv(S, C * B) * B
            for base in range(
                tile.to(tl.int64) * chunk, (tile + 1).to(tl.int64) * chunk, B
            ):
                offset = base + tl.arange(0, B)
                x = offset + tl.load(Hand)
                x = tl.where(x >= S, x - S, x)
                if SHARED:
                    bucket = shared_victim_bucket(
                        x, Wanted, Owner, Age, Clock, Resolved, Part, S, KPB, MINE
                    )
                else:
                    bucket = victim_bucket(x, Wanted, Owner, Age, Clock, S, Part, KPB)
                bucket = tl.where(offset < S, bucket, 3)
                for b in tl.static_range(3):
                    start = tl.where(
                        b == 0, free_start, tl.where(b == 1, old_start, recent_start)
                    )
                    eligible = bucket == b
                    rank = start + tl.cumsum(eligible.to(tl.int32)) - 1
                    tl.store(Victims + rank, x.to(tl.int32), eligible & (rank < count))
                free_start += tl.sum((bucket == 0).to(tl.int32), 0)
                old_start += tl.sum((bucket == 1).to(tl.int32), 0)
                recent_start += tl.sum((bucket == 2).to(tl.int32), 0)


@triton.jit
def allocate_slots(
    Map,
    Owner,
    Age,
    Clock,
    Misses,
    MissSlots,
    Count,
    Victims,
    SortedPriority,
    Hand,
    M: tl.constexpr,
    S: tl.constexpr,
    B: tl.constexpr,
    EXACT: tl.constexpr,
    Loc=None,
    GPB: tl.constexpr = 1,
):
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    count = tl.load(Count)
    tl.device_assert((count >= 0) & (count <= M), "host KV miss bound exceeded")
    active = i < count
    slot = tl.load(Victims + i, active, 0)
    if EXACT:
        priority = tl.load(SortedPriority + i, active, 0)
        tl.device_assert(
            (~active) | (priority != 0x7FFFFFFFFFFFFFFF), "host KV capacity exceeded"
        )
    old = tl.load(Owner + slot, active, -1)
    gid = tl.load(Misses + i, active, 0)
    tl.store(Map + map_key(old, Loc, GPB), -1, active & (old >= 0))
    tl.store(Map + map_key(gid, Loc, GPB), slot.to(tl.int32), active)
    tl.store(Owner + slot, gid, active)
    tl.store(MissSlots + i, slot.to(tl.int32), active)
    tl.store(Age + slot, tl.load(Clock), active)
    # Advance only after every selector has consumed the old hand.
    if not EXACT and ((tl.program_id(0) == 0) & (count > 0)):
        last = tl.load(Victims + count - 1)
        tl.store(Hand, tl.where(last + 1 == S, 0, last + 1))
