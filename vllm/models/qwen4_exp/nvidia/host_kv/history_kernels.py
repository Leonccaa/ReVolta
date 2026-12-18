# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Block-ID-keyed kernels for the engine's host history store.

These mirror the host KV pool single-layer kernels in ``kernels.py`` but address the
host pages and the hot groups by the scheduler's history block IDs instead of
a request slot. A hot group ID is ``slot // group_tokens`` in the rank-local
physical token space (four tokens per QSA group), so shared prefix pages are one
identity and a batch reorder never moves residency. Victim selection and the
mapping update are identity-agnostic and reuse ``kernels.py``.

All grids are fixed by host-side shapes; counts stay on the device.
"""

import os

from vllm.triton_utils import tl, triton

from .kernels import map_key


@triton.jit
def local_length(length, WORLD: tl.constexpr, RANK: tl.constexpr, IL: tl.constexpr):
    """Positions in [0, length) this DCP rank owns (interleave IL)."""
    span: tl.constexpr = WORLD * IL
    rem = length % span
    return length // span * IL + tl.minimum(tl.maximum(rem - RANK * IL, 0), IL)


@triton.jit
def store_offsets(
    kernel_block,
    PageOf,
    plane,
    offset,
    head,
    dim,
    HS0: tl.constexpr,
    HSS: tl.constexpr,
    HS1: tl.constexpr,
    HS2: tl.constexpr,
    HS3: tl.constexpr,
    RATIO: tl.constexpr,
):
    # Widen every independent product before adding it to the block term.
    return (
        tl.load(PageOf + kernel_block // RATIO).to(tl.int64) * HS0
        + (kernel_block % RATIO).to(tl.int64) * HSS
        + tl.cast(plane, tl.int64) * HS1
        + tl.cast(offset, tl.int64) * HS2
        + tl.cast(head, tl.int64) * HS3
        + dim
    )


# ----- shared hot map (``host_hot_mode=shared``) ---------------------------
#
# Main and lane share one group_to_slot/slot_owner/age/slot_version per layer.
# A slot belongs to a partition by its history ID: ``Part[slot // K] == MINE``
# is the calling stream's own partition (main passes lane_part and MINE=0;
# the lane its job mask and MINE=1). A stream reads, evicts and installs only
# its own slots; a hit in the other partition is copied device to device
# under the source's seqlock (``slot_version``, even = stable). Attention
# reads the stream's private ``Resolved`` map, never the live shared one.
# Stats (layer 0, int64): [0] migrate_ok, [1] migrate_fail, [2]
# cross_invalidate, [3] orphan_reclaimed. ``atomic_cas`` has no mask: lanes
# that must not swap compare against -2, which no map entry holds.
#
# Seqlock ordering (PTX memory model, GPU scope). Writer: the thread that
# makes the version odd uses the atomic's value (``atom``, not the
# fire-and-forget ``red``) and then runs ``fence.acq_rel.gpu``; a CTA
# barrier follows before any thread stores payload (inside ``_migrate``
# for the fused install, a kernel boundary for the split install and the
# shared-region claim). Reader: every thread fences after its payload loads,
# then a CTA barrier, then one thread reads the version again. Release:
# CTA barrier, fence, then the even increment with release semantics.


@triton.jit
def _fence_gpu_asm(x):
    """``fence.acq_rel.gpu`` on every thread that holds ``x``."""
    return tl.inline_asm_elementwise(
        "fence.acq_rel.gpu;\n\tmov.b32 $0, $1;",
        "=r,r,~{memory}",
        [x.to(tl.int32)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _fence_gpu_interp(x):
    # The interpreter runs a CTA sequentially and has no inline asm.
    return x.to(tl.int32)


_fence_gpu = (
    _fence_gpu_interp if os.environ.get("TRITON_INTERPRET") == "1" else _fence_gpu_asm
)


@triton.jit
def _own(slot, Part, mask, K: tl.constexpr, MINE: tl.constexpr):
    """Whether resident ``slot`` (>= 0 where ``mask``) is the caller's."""
    part = tl.load(Part + tl.maximum(slot, 0) // K, mask & (slot >= 0), 1 - MINE)
    return mask & (slot >= 0) & (part.to(tl.int32) == MINE)


@triton.jit
def _invalidate_foreign(
    Map,
    gidx,
    hot_slot,
    valid,
    Part,
    Stats,
    K: tl.constexpr,
    MINE: tl.constexpr,
    STATS: tl.constexpr,
):
    """Write path: a copy in the other partition is unmapped, not written.
    Returns the slot to refresh (-1 when none is the caller's)."""
    foreign = valid & (hot_slot >= 0) & ~_own(hot_slot, Part, valid, K, MINE)
    slot32 = hot_slot.to(tl.int32)
    cur = tl.atomic_cas(
        Map + tl.where(foreign, gidx, 0),
        tl.where(foreign, slot32, -2),
        slot32 * 0 - 1,
        sem="relaxed",
    )
    if STATS:
        won = foreign & (cur == slot32)
        lanes = tl.zeros_like(won.to(tl.int32))
        tl.atomic_add(Stats + 2 + lanes, won.to(tl.int64), mask=won, sem="relaxed")
    return tl.where(foreign, -1, hot_slot)


@triton.jit
def _claim_slot(slot, gid, active, Map, Owner, Age, Clock, Version, Stats,
                STATS: tl.constexpr):  # fmt: skip
    """Install step a, on own victims: odd version, unmap the old owner (by
    CAS: it may already map elsewhere, an orphan), take the slot."""
    slot = slot.to(tl.int64)
    # One value per lane: the interpreter does not broadcast atomic values.
    one = 1 + tl.zeros_like(slot).to(tl.int32)
    odd = tl.atomic_add(Version + slot, one, mask=active, sem="acq_rel")
    # Odd visible at GPU scope before the CAS below and, after the caller's
    # CTA barrier, before any payload store.
    _fence_gpu(odd)
    old = tl.load(Owner + slot, active, -1)
    mapped = active & (old >= 0)
    slot32 = slot.to(tl.int32)
    cur = tl.atomic_cas(
        Map + tl.where(mapped, old, 0),
        tl.where(mapped, slot32, -2),
        slot32 * 0 - 1,
        sem="acq_rel",
    )
    if STATS:
        orphan = mapped & (cur != slot32)
        lanes = tl.zeros_like(orphan.to(tl.int32))
        tl.atomic_add(
            Stats + 3 + lanes, orphan.to(tl.int64), mask=orphan, sem="relaxed"
        )
    tl.store(Owner + slot, gid.to(tl.int32), active)
    tl.store(Age + slot, tl.load(Clock) + tl.zeros_like(slot), active)


@triton.jit
def _migrate(Hot, slot, src, gid, Version, Owner, x, ELEMS: tl.constexpr,
             B: tl.constexpr, Stats, STATS: tl.constexpr):  # fmt: skip
    """Install step b: copy the other partition's copy of ``gid`` from
    ``src`` (payload and scales) under its seqlock. True when the copy is
    valid: the version was even and unchanged and ``src`` still held
    ``gid``. Every CTA thread agrees (``src`` is one value per CTA);
    otherwise the caller copies from the host. A copy torn by a concurrent
    reuse of ``src`` is discarded: the reuser made the version odd and
    changed the owner first, so the check below fails."""
    ok = (src * 0).to(tl.int32)
    if src >= 0:
        safe = src.to(tl.int64)
        v1 = tl.atomic_add(Version + safe, 0, sem="acquire")
        tl.debug_barrier()
        for c in tl.static_range((ELEMS + B - 1) // B):
            off = c * B + x
            lane = off < ELEMS
            data = tl.load(Hot + safe * ELEMS + off, lane, cache_modifier=".cg")
            tl.store(Hot + slot * ELEMS + off, data, lane)
        # Every loading thread fences, so its payload loads are ordered before
        # the second version read the barrier hands to one thread.
        _fence_gpu(v1)
        tl.debug_barrier()
        owner = tl.load(Owner + safe, volatile=True)
        v2 = tl.atomic_add(Version + safe, 0, sem="acq_rel")
        good = (v1 % 2 == 0) & (v1 == v2) & (owner == gid)
        ok = tl.min(good.to(tl.int32) + tl.zeros_like(x).to(tl.int32), 0)
        if STATS:
            tl.atomic_add(Stats, 1, mask=ok > 0, sem="relaxed")
            tl.atomic_add(Stats + 1, 1, mask=ok == 0, sem="relaxed")
    return ok > 0


@triton.jit
def _publish(slot, gid, src, Map, Version, Resolved):
    """Install steps c-e: even version (release, after every thread's
    payload), then point the shared map at the slot. Publishing may lose to
    the other stream (the slot is then an orphan); this fill reads
    ``Resolved``, so correctness never depends on it."""
    tl.debug_barrier()
    slot32 = slot.to(tl.int32)
    _fence_gpu(slot32)
    tl.atomic_add(Version + slot, 1, sem="release")
    # One try, against the mapping collect saw (``src``, -1 for none).
    tl.atomic_cas(Map + gid, src.to(tl.int32), slot32, sem="acq_rel")
    tl.store(Resolved + gid, slot32)


@triton.jit
def write_slots(
    K,
    V,
    Slot,
    Host,
    Hot,
    Map,
    PageOf,
    KS0: tl.constexpr,
    KS1: tl.constexpr,
    VS0: tl.constexpr,
    VS1: tl.constexpr,
    HS0: tl.constexpr,
    HSS: tl.constexpr,
    HS1: tl.constexpr,
    HS2: tl.constexpr,
    HS3: tl.constexpr,
    RATIO: tl.constexpr,
    KBS: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
    Ready=None,
    COMMIT: tl.constexpr = False,
    KScale=None,
    VScale=None,
    KSS0: tl.constexpr = 0,
    KSS1: tl.constexpr = 0,
    VSS0: tl.constexpr = 0,
    VSS1: tl.constexpr = 0,
    PLANAR: tl.constexpr = False,
    HOT_STRIDE: tl.constexpr = 0,
    HOST_K_SCALE: tl.constexpr = 0,
    HOST_V_SCALE: tl.constexpr = 0,
    HOT_K_SCALE: tl.constexpr = 0,
    HOT_V_SCALE: tl.constexpr = 0,
    SHARED: tl.constexpr = False,
    Part=None,
    Stats=None,
    KPB: tl.constexpr = 1,
    MINE: tl.constexpr = 0,
    STATS: tl.constexpr = False,
    Loc=None,
    GPB: tl.constexpr = 1,
):
    """Copy one encoded row to its host page and, if resident, its hot group."""
    row = tl.program_id(0).to(tl.int64)
    x = tl.arange(0, B).to(tl.int64)
    slot = tl.load(Slot + row).to(tl.int64)
    valid = slot >= 0
    safe = tl.maximum(slot, 0)
    kernel_block, offset = safe // KBS, safe % KBS
    page = tl.load(PageOf + kernel_block // RATIO)
    valid = valid & (page > 0)
    lane = valid & (x < H * D)
    key = tl.load(K + row * KS0 + (x // D) * KS1 + x % D, lane, 0)
    value = tl.load(V + row * VS0 + (x // D) * VS1 + x % D, lane, 0)
    host = store_offsets(
        kernel_block, PageOf, 0, offset, x // D, x % D, HS0, HSS, HS1, HS2, HS3, RATIO
    )
    tl.store(Host + host, key, lane)
    tl.store(Host + host + HS1, value, lane)
    hot_slot = tl.load(
        Map + map_key(kernel_block * (KBS // 4) + offset // 4, Loc, GPB), valid, -1
    )
    if SHARED:
        hot_slot = _invalidate_foreign(
            Map, kernel_block * (KBS // 4) + offset // 4, hot_slot, valid, Part,
            Stats, KPB, MINE, STATS,
        )  # fmt: skip
    hot_stride: tl.constexpr = HOT_STRIDE if PLANAR else 8 * H * D
    hot = hot_slot.to(tl.int64) * hot_stride + (offset % 4) * H * D + x
    tl.store(Hot + hot, key, lane & (hot_slot >= 0))
    tl.store(Hot + hot + 4 * H * D, value, lane & (hot_slot >= 0))
    if PLANAR:
        head = x
        scale_lane = valid & (head < H)
        ks = tl.load(KScale + row * KSS0 + head * KSS1, scale_lane, 0)
        vs = tl.load(VScale + row * VSS0 + head * VSS1, scale_lane, 0)
        host_scale = (
            page.to(tl.int64) * (HS0 // 4)
            + (kernel_block % RATIO) * (HSS // 4)
            + offset * H
            + head
        )
        host_fp32 = Host.to(tl.pointer_type(tl.float32))
        tl.store(host_fp32 + host_scale + HOST_K_SCALE // 4, ks, scale_lane)
        tl.store(host_fp32 + host_scale + HOST_V_SCALE // 4, vs, scale_lane)
        hot_scale = hot_slot.to(tl.int64) * (HOT_STRIDE // 4) + (offset % 4) * H + head
        hot_fp32 = Hot.to(tl.pointer_type(tl.float32))
        hot_lane = scale_lane & (hot_slot >= 0)
        tl.store(hot_fp32 + hot_scale + HOT_K_SCALE // 4, ks, hot_lane)
        tl.store(hot_fp32 + hot_scale + HOT_V_SCALE // 4, vs, hot_lane)
    if COMMIT:
        # Every consumer is on the same stream, after this kernel boundary.
        # The connector's retirement event still fences all host writes.
        tl.store(Ready + safe, 1, valid)


@triton.jit
def stage_slots(
    K,
    V,
    Slot,
    Host,
    Hot,
    Stage,
    Targets,
    Map,
    PageOf,
    KS0: tl.constexpr,
    KS1: tl.constexpr,
    VS0: tl.constexpr,
    VS1: tl.constexpr,
    HS0: tl.constexpr,
    HSS: tl.constexpr,
    HS1: tl.constexpr,
    HS2: tl.constexpr,
    HS3: tl.constexpr,
    RATIO: tl.constexpr,
    KBS: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
    KScale=None,
    VScale=None,
    KSS0: tl.constexpr = 0,
    KSS1: tl.constexpr = 0,
    VSS0: tl.constexpr = 0,
    VSS1: tl.constexpr = 0,
    PLANAR: tl.constexpr = False,
    HOT_STRIDE: tl.constexpr = 0,
    HOST_K_SCALE: tl.constexpr = 0,
    HOST_V_SCALE: tl.constexpr = 0,
    HOT_K_SCALE: tl.constexpr = 0,
    HOT_V_SCALE: tl.constexpr = 0,
    # A plain int: the scale region's offset grows with the staging rows,
    # which differ between the main store and the lane view.
    STAGE_SCALE=0,
    SHARED: tl.constexpr = False,
    Part=None,
    Stats=None,
    KPB: tl.constexpr = 1,
    MINE: tl.constexpr = 0,
    STATS: tl.constexpr = False,
    Loc=None,
    GPB: tl.constexpr = 1,
):
    """Write planned rows to compact GPU storage, refresh hot, retain decode UVA."""
    row = tl.program_id(0).to(tl.int64)
    x = tl.arange(0, B).to(tl.int64)
    slot = tl.load(Slot + row).to(tl.int64)
    valid = slot >= 0
    safe = tl.maximum(slot, 0)
    kernel_block, offset = safe // KBS, safe % KBS
    page = tl.load(PageOf + kernel_block // RATIO)
    valid = valid & (page > 0)
    lane = valid & (x < H * D)
    key = tl.load(K + row * KS0 + (x // D) * KS1 + x % D, lane, 0)
    value = tl.load(V + row * VS0 + (x // D) * VS1 + x % D, lane, 0)
    host = store_offsets(
        kernel_block, PageOf, 0, offset, x // D, x % D, HS0, HSS, HS1, HS2, HS3, RATIO
    )
    k_target = tl.load(Targets + row * 2).to(tl.int64)
    v_target = tl.load(Targets + row * 2 + 1).to(tl.int64)
    staged = k_target >= 0
    tl.store(Stage + k_target * (H * D) + x, key, lane & staged)
    tl.store(Stage + v_target * (H * D) + x, value, lane & staged)
    tl.store(Host + host, key, lane & ~staged)
    tl.store(Host + host + HS1, value, lane & ~staged)
    hot_slot = tl.load(
        Map + map_key(kernel_block * (KBS // 4) + offset // 4, Loc, GPB), valid, -1
    )
    if SHARED:
        hot_slot = _invalidate_foreign(
            Map, kernel_block * (KBS // 4) + offset // 4, hot_slot, valid, Part,
            Stats, KPB, MINE, STATS,
        )  # fmt: skip
    hot_stride: tl.constexpr = HOT_STRIDE if PLANAR else 8 * H * D
    hot = hot_slot.to(tl.int64) * hot_stride + (offset % 4) * H * D + x
    tl.store(Hot + hot, key, lane & (hot_slot >= 0))
    tl.store(Hot + hot + 4 * H * D, value, lane & (hot_slot >= 0))

    if PLANAR:
        head = x
        scale_lane = valid & (head < H)
        ks = tl.load(KScale + row * KSS0 + head * KSS1, scale_lane, 0)
        vs = tl.load(VScale + row * VSS0 + head * VSS1, scale_lane, 0)
        stage_fp32 = Stage.to(tl.pointer_type(tl.float32)) + STAGE_SCALE // 4
        tl.store(stage_fp32 + k_target * H + head, ks, scale_lane & staged)
        tl.store(stage_fp32 + v_target * H + head, vs, scale_lane & staged)
        host_scale = (
            page.to(tl.int64) * (HS0 // 4)
            + (kernel_block % RATIO) * (HSS // 4)
            + offset * H
            + head
        )
        host_fp32 = Host.to(tl.pointer_type(tl.float32))
        tl.store(host_fp32 + host_scale + HOST_K_SCALE // 4, ks, scale_lane & ~staged)
        tl.store(host_fp32 + host_scale + HOST_V_SCALE // 4, vs, scale_lane & ~staged)
        hot_scale = hot_slot.to(tl.int64) * (HOT_STRIDE // 4) + (offset % 4) * H + head
        hot_fp32 = Hot.to(tl.pointer_type(tl.float32))
        hot_lane = scale_lane & (hot_slot >= 0)
        tl.store(hot_fp32 + hot_scale + HOT_K_SCALE // 4, ks, hot_lane)
        tl.store(hot_fp32 + hot_scale + HOT_V_SCALE // 4, vs, hot_lane)


@triton.jit
def write_slots_vector(
    K,
    V,
    Slot,
    Host,
    Hot,
    Stage,
    Targets,
    Map,
    PageOf,
    N,
    KS0: tl.constexpr,
    VS0: tl.constexpr,
    HS0: tl.constexpr,
    HSS: tl.constexpr,
    HS1: tl.constexpr,
    HS2: tl.constexpr,
    RATIO: tl.constexpr,
    KBS: tl.constexpr,
    W: tl.constexpr,
    WB: tl.constexpr,
    ROWS: tl.constexpr,
    STAGED: tl.constexpr,
    H: tl.constexpr = 1,
    KScale=None,
    VScale=None,
    KSS0: tl.constexpr = 0,
    KSS1: tl.constexpr = 0,
    VSS0: tl.constexpr = 0,
    VSS1: tl.constexpr = 0,
    PLANAR: tl.constexpr = False,
    HOT_STRIDE: tl.constexpr = 0,
    HOST_K_SCALE: tl.constexpr = 0,
    HOST_V_SCALE: tl.constexpr = 0,
    HOT_K_SCALE: tl.constexpr = 0,
    HOT_V_SCALE: tl.constexpr = 0,
    # A plain int: the scale region's offset grows with the staging rows,
    # which differ between the main store and the lane view.
    STAGE_SCALE=0,
    SHARED: tl.constexpr = False,
    Part=None,
    Stats=None,
    KPB: tl.constexpr = 1,
    MINE: tl.constexpr = 0,
    STATS: tl.constexpr = False,
    Loc=None,
    GPB: tl.constexpr = 1,
):
    """All strides and W are in 8-byte words. One program = ROWS rows."""
    r = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)
    rmask = r < N
    x = tl.max_contiguous(tl.arange(0, WB), WB).to(tl.int64)
    slot = tl.load(Slot + r, rmask, -1).to(tl.int64)
    valid = slot >= 0
    safe = tl.maximum(slot, 0)
    kb, off = safe // KBS, safe % KBS
    page = tl.load(PageOf + kb // RATIO, valid, 0).to(tl.int64)
    valid = valid & (page > 0)
    lane = valid[:, None] & (x < W)[None, :]
    src_k = tl.multiple_of(r * KS0, 2)
    src_v = tl.multiple_of(r * VS0, 2)
    key = tl.load(K + src_k[:, None] + x[None, :], lane, 0)
    value = tl.load(V + src_v[:, None] + x[None, :], lane, 0)
    base = page * HS0 + (kb % RATIO) * HSS + off * HS2
    base = tl.multiple_of(base, 2)
    host_lane = lane
    if STAGED:
        k_target = tl.load(Targets + r * 2, rmask, -1).to(tl.int64)
        v_target = tl.load(Targets + r * 2 + 1, rmask, -1).to(tl.int64)
        staged = k_target >= 0
        stage_k = tl.multiple_of(k_target * W, 2)
        stage_v = tl.multiple_of(v_target * W, 2)
        tl.store(Stage + stage_k[:, None] + x[None, :], key, lane & staged[:, None])
        tl.store(Stage + stage_v[:, None] + x[None, :], value, lane & staged[:, None])
        host_lane = lane & ~staged[:, None]
    tl.store(Host + base[:, None] + x[None, :], key, host_lane)
    tl.store(Host + (base + HS1)[:, None] + x[None, :], value, host_lane)
    hot_slot = tl.load(
        Map + map_key(kb * (KBS // 4) + off // 4, Loc, GPB), valid, -1
    ).to(tl.int64)
    if SHARED:
        hot_slot = _invalidate_foreign(
            Map, kb * (KBS // 4) + off // 4, hot_slot, valid, Part, Stats, KPB, MINE,
            STATS,
        )  # fmt: skip
    hot_stride: tl.constexpr = HOT_STRIDE // 8 if PLANAR else 8 * W
    hot = tl.multiple_of(hot_slot * hot_stride + (off % 4) * W, 2)
    hmask = lane & (hot_slot >= 0)[:, None]
    tl.store(Hot + hot[:, None] + x[None, :], key, hmask)
    tl.store(Hot + (hot + 4 * W)[:, None] + x[None, :], value, hmask)

    if PLANAR:
        head = tl.arange(0, triton.next_power_of_2(H)).to(tl.int64)
        scale_lane = valid[:, None] & (head < H)[None, :]
        ks = tl.load(KScale + r[:, None] * KSS0 + head[None, :] * KSS1, scale_lane, 0)
        vs = tl.load(VScale + r[:, None] * VSS0 + head[None, :] * VSS1, scale_lane, 0)
        host_scale_lane = scale_lane
        if STAGED:
            stage_fp32 = Stage.to(tl.pointer_type(tl.float32)) + STAGE_SCALE // 4
            tl.store(
                stage_fp32 + k_target[:, None] * H + head[None, :],
                ks,
                scale_lane & staged[:, None],
            )
            tl.store(
                stage_fp32 + v_target[:, None] * H + head[None, :],
                vs,
                scale_lane & staged[:, None],
            )
            host_scale_lane = scale_lane & ~staged[:, None]
        host_scale = (page * (HS0 * 2) + (kb % RATIO) * (HSS * 2) + off * H)[
            :, None
        ] + head[None, :]
        host_fp32 = Host.to(tl.pointer_type(tl.float32))
        tl.store(host_fp32 + host_scale + HOST_K_SCALE // 4, ks, host_scale_lane)
        tl.store(host_fp32 + host_scale + HOST_V_SCALE // 4, vs, host_scale_lane)
        hot_scale = (hot_slot * (HOT_STRIDE // 4) + (off % 4) * H)[:, None] + head[
            None, :
        ]
        hot_fp32 = Hot.to(tl.pointer_type(tl.float32))
        hot_lane = scale_lane & (hot_slot >= 0)[:, None]
        tl.store(hot_fp32 + hot_scale + HOT_K_SCALE // 4, ks, hot_lane)
        tl.store(hot_fp32 + hot_scale + HOT_V_SCALE // 4, vs, hot_lane)


@triton.jit(do_not_specialize=["N"])
def commit_slots(Slot, Ready, PageOf, SPAN: tl.constexpr, N, B: tl.constexpr):
    """Publish rows after a kernel boundary that follows both copies."""
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    slot = tl.load(Slot + i, i < N, -1).to(tl.int64)
    page = tl.load(PageOf + tl.maximum(slot, 0) // SPAN)
    tl.store(Ready + tl.maximum(slot, 0), 1, (i < N) & (slot >= 0) & (page > 0))


@triton.jit
def set_block_ready(
    Blocks,
    Ready,
    Generation,
    RATIO: tl.constexpr,
    KBS: tl.constexpr,
    B: tl.constexpr,
    VALUE: tl.constexpr,
    BUMP: tl.constexpr,
):
    """Set every token's readiness of the listed blocks; optionally bump
    their generation (a new allocation)."""
    i = tl.program_id(0)
    chunk = tl.program_id(1)
    block = tl.load(Blocks + i).to(tl.int64)
    x = chunk.to(tl.int64) * B + tl.arange(0, B)
    tl.store(Ready + block * (RATIO * KBS) + x, VALUE, x < RATIO * KBS)
    if BUMP and chunk == 0:
        tl.store(Generation + block, tl.load(Generation + block) + 1)


@triton.jit
def retire_blocks(
    Blocks,
    Map,
    Owner,
    Age,
    G: tl.constexpr,
    S: tl.constexpr,
    GPB: tl.constexpr,
    B: tl.constexpr,
    SHARED: tl.constexpr = False,
    Part=None,
    KPB: tl.constexpr = 1,
):
    """Drop every layer's hot residency of newly allocated blocks.

    Shared map (main stream): unmap by CAS; reset only main-partition slots.
    A lane-partition slot stays an orphan that the lane reclaims."""
    i = tl.program_id(0)
    chunk = tl.program_id(1)
    layer = tl.program_id(2).to(tl.int64)
    block = tl.load(Blocks + i).to(tl.int64)
    g = chunk.to(tl.int64) * B + tl.arange(0, B)
    gid = block * GPB + g
    active = g < GPB
    slot = tl.load(Map + layer * G + gid, active, -1)
    resident = active & (slot >= 0)
    if SHARED:
        slot32 = slot.to(tl.int32)
        tl.atomic_cas(
            Map + layer * G + tl.where(resident, gid, 0),
            tl.where(resident, slot32, -2),
            slot32 * 0 - 1,
            sem="relaxed",
        )
        resident = _own(slot, Part, resident, KPB, 0)
    # Owner guard: a slot another group or a reserved ID page owns is kept.
    owner = tl.load(Owner + layer * S + tl.maximum(slot, 0), resident, -3)
    resident = resident & (owner == gid)
    tl.store(Owner + layer * S + tl.maximum(slot, 0), -1, resident)
    tl.store(Age + layer * S + tl.maximum(slot, 0), 0, resident)
    if not SHARED:
        tl.store(Map + layer * G + gid, -1, active)


@triton.jit
def set_block_slots(
    Blocks,
    Map,
    Owner,
    Age,
    G: tl.constexpr,
    S: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    CLAIM: tl.constexpr,
    SHARED: tl.constexpr = False,
    Version=None,
    Part=None,
):
    """Shared region roles of whole ID pages, every layer (grid: ids, layers).

    Claim: unmap any group resident in the page's k slots, then reserve them
    (owner -2, age 0). Donate: the caller first retired the ID's own groups;
    the reserved slots become free hot slots (owner -1).

    Shared map: a claimed slot keeps an odd version until donated, so a
    lane copy from it fails its seqlock; residents are unmapped by CAS.
    Only main-partition IDs are claimed."""
    i = tl.program_id(0)
    layer = tl.program_id(1).to(tl.int64)
    block = tl.load(Blocks + i).to(tl.int64)
    x = tl.arange(0, KP)
    valid = x < K
    slot = block * K + x
    owner = tl.load(Owner + layer * S + slot, valid, -2)
    if CLAIM:
        if SHARED:
            tl.device_assert(tl.load(Part + block) == 0, "claim of a lent history ID")
            one = 1 + tl.zeros_like(x)
            odd = tl.atomic_add(
                Version + layer * S + slot, one, mask=valid, sem="acq_rel"
            )
            _fence_gpu(odd)
            mapped = valid & (owner >= 0)
            slot32 = slot.to(tl.int32)
            tl.atomic_cas(
                Map + layer * G + tl.where(mapped, owner, 0),
                tl.where(mapped, slot32, -2),
                slot32 * 0 - 1,
                sem="acq_rel",
            )
        else:
            tl.store(Map + layer * G + tl.maximum(owner, 0), -1, valid & (owner >= 0))
        tl.store(Owner + layer * S + slot, -2, valid)
        tl.store(Age + layer * S + slot, 0, valid)
    else:
        tl.store(Owner + layer * S + slot, -1, valid & (owner == -2))
        tl.store(Age + layer * S + slot, 0, valid & (owner == -2))
        if SHARED:
            # No map points at a reserved slot, so no copy can read it.
            tl.atomic_add(
                Version + layer * S + slot,
                1 + tl.zeros_like(x),
                mask=valid & (owner == -2),
                sem="release",
            )


@triton.jit
def set_block_part(
    Blocks,
    Part,
    Age,
    Clock,
    S: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    LEND: tl.constexpr,
):
    """Shared map: move whole IDs between partitions (grid: ids, layers).
    Residents, owners and versions stay. Lend ages the slots oldest for the
    lane's clock (0); unlend makes them recent for the main clock, so the
    main path adopts what the lane left there. Runs on the main stream and
    writes Age the lane also writes; safe because the lane writes Age only for
    slots of its own (lent) IDs and this writes only the IDs being lent, which
    the lane does not touch before lend, or unlent, which it no longer touches
    after its last chunk synced."""
    i = tl.program_id(0)
    layer = tl.program_id(1).to(tl.int64)
    block = tl.load(Blocks + i).to(tl.int64)
    x = tl.arange(0, KP)
    if LEND:
        age = tl.zeros([KP], dtype=tl.int64)
    else:
        age = tl.load(Clock + layer) + tl.zeros([KP], dtype=tl.int64)
    tl.store(Age + layer * S + block * K + x, age, x < K)
    value = tl.full([], 1 if LEND else 0, tl.int8)
    tl.store(Part + block, value, mask=layer == 0)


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


# ``ROW_OFFSET`` arrives from ``mark_decode``'s runtime row count, so it cannot
# be a constant; the standalone launch keeps the default of zero.
@triton.jit(do_not_specialize=["ROW_OFFSET"])
def mark_tail(
    Table,
    SeqLens,
    Ready,
    Wanted,
    Touched,
    Count,
    TS0,
    KBS: tl.constexpr,
    M: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    IL: tl.constexpr,
    ROW_OFFSET=0,
):
    """Keep each request's newest 32 local tokens resident (nine groups)."""
    req = tl.program_id(0).to(tl.int64) - ROW_OFFSET
    length = local_length(tl.load(SeqLens + req), WORLD, RANK, IL)
    token = length - 32 + tl.arange(0, 32)
    valid = token >= 0
    safe = tl.maximum(token, 0)
    kernel_block = tl.load(Table + req * TS0 + safe // KBS, valid, 0).to(tl.int64)
    ready = tl.load(Ready + kernel_block * KBS + safe % KBS, valid, 1)
    tl.device_assert((~valid) | (ready != 0), "tail KV is not committed")
    gid = kernel_block * (KBS // 4) + (safe % KBS) // 4
    append_wanted(gid, valid, Wanted, Touched, Count, M)


@triton.jit
def mark_selection(
    Indices,
    Req,
    Table,
    SeqLens,
    Ready,
    Wanted,
    Touched,
    Count,
    IS0,
    TS0,
    W: tl.constexpr,
    KBS: tl.constexpr,
    M: tl.constexpr,
    B: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    IL: tl.constexpr,
    QSA_COLUMNS: tl.constexpr,
):
    """Claim each selected group once; attention keeps every column."""
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1).to(tl.int64) * B + tl.arange(0, B)
    req = tl.load(Req + row).to(tl.int64)
    length = local_length(tl.load(SeqLens + req), WORLD, RANK, IL)
    token = tl.load(Indices + row * IS0 + col, col < W, -1)
    tl.device_assert((token < 0) | (token < length), "host KV selection past length")
    valid = (col < W) & (token >= 0) & (token < length)
    safe = tl.maximum(token, 0)
    kernel_block = tl.load(Table + req * TS0 + safe // KBS, valid, 0).to(tl.int64)
    ready = tl.load(Ready + kernel_block * KBS + safe % KBS, valid, 1)
    tl.device_assert((~valid) | (ready != 0), "selected KV is not committed")
    gid = tl.where(valid, kernel_block * (KBS // 4) + (safe % KBS) // 4, -1)
    if QSA_COLUMNS:
        # QSA emits whole groups (pairs after DCP2 localization): one claim
        # per chunk, after checking every column falls in the same group.
        first = tl.load(
            Indices + row * IS0 + col // QSA_COLUMNS * QSA_COLUMNS, col < W, -1
        )
        tl.device_assert(
            (~valid) | ((first >= 0) & (first // 4 == token // 4)),
            "host KV QSA group layout exceeded",
        )
        group = tl.max(tl.reshape(gid, (B // QSA_COLUMNS, QSA_COLUMNS)), 1)
        append_wanted(tl.maximum(group, 0), group >= 0, Wanted, Touched, Count, M)
    else:
        append_wanted(tl.maximum(gid, 0), valid, Wanted, Touched, Count, M)


# ``ROWS`` is a runtime count and is relayed to ``mark_tail`` as its row offset.
# As a constexpr it made every padded decode batch size compile a new kernel.
@triton.jit(do_not_specialize=["ROWS"])
def mark_decode(
    Indices,
    Req,
    Table,
    SeqLens,
    Ready,
    Wanted,
    Touched,
    Count,
    IS0,
    TS0,
    W: tl.constexpr,
    KBS: tl.constexpr,
    M: tl.constexpr,
    B: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    IL: tl.constexpr,
    QSA_COLUMNS: tl.constexpr,
    ROWS,
):
    """Independent tail and selection claims in one grid, then collect.

    The two phases stay fully parallel and share one Touched list; the
    collect pass and refill pairing are the same as the two-kernel path.
    """
    if tl.program_id(0) < ROWS:
        mark_selection(
            Indices,
            Req,
            Table,
            SeqLens,
            Ready,
            Wanted,
            Touched,
            Count,
            IS0,
            TS0,
            W,
            KBS,
            M,
            B,
            WORLD,
            RANK,
            IL,
            QSA_COLUMNS,
        )
    elif tl.program_id(1) == 0:
        mark_tail(
            Table,
            SeqLens,
            Ready,
            Wanted,
            Touched,
            Count,
            TS0,
            KBS,
            M,
            WORLD,
            RANK,
            IL,
            ROW_OFFSET=ROWS,
        )


@triton.jit
def gather_groups(
    Host,
    Hot,
    Ready,
    Misses,
    MissSlots,
    Count,
    PageOf,
    HS0: tl.constexpr,
    HSS: tl.constexpr,
    HS1: tl.constexpr,
    HS2: tl.constexpr,
    HS3: tl.constexpr,
    RATIO: tl.constexpr,
    KBS: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
    Map=None,
    Owner=None,
    Age=None,
    Clock=None,
    Victims=None,
    Hand=None,
    S: tl.constexpr = 0,
    M: tl.constexpr = 0,
    ALLOCATE: tl.constexpr = False,
    PLANAR: tl.constexpr = False,
    HOT_STRIDE: tl.constexpr = 0,
    HOST_K_SCALE: tl.constexpr = 0,
    HOST_V_SCALE: tl.constexpr = 0,
    HOT_K_SCALE: tl.constexpr = 0,
    HOT_V_SCALE: tl.constexpr = 0,
    SHARED: tl.constexpr = False,
    Version=None,
    MissSrc=None,
    Resolved=None,
    Stats=None,
    STATS: tl.constexpr = False,
    Loc=None,
    GPB: tl.constexpr = 1,
):
    """Copy every committed row of each missed group (unready rows read 0).

    Shared map: a miss the other partition holds is first copied from its
    slot (``_migrate``); the host is read only when that copy fails."""
    x = tl.arange(0, B).to(tl.int64)
    plane = x // (4 * H * D)
    within = x // (H * D) % 4
    head, dim = x // D % H, x % D
    count = tl.load(Count)
    if ALLOCATE:
        tl.device_assert((count >= 0) & (count <= M), "host KV miss bound exceeded")
    for i in range(tl.program_id(0), count, tl.num_programs(0)):
        gid = tl.load(Misses + i).to(tl.int64)
        if ALLOCATE:
            # Victims are unique and not wanted (shared: possibly a wanted
            # group's orphan, whose claim CAS cannot match that group's
            # mapping); missed gids are unique and wanted. Each CTA therefore
            # owns both mapping writes and its payload destination. Remap
            # waits for this whole kernel.
            slot = tl.load(Victims + i).to(tl.int64)
            if SHARED:
                # The CTA barrier after the odd version is the first one
                # in ``_migrate``, before any payload store below.
                _claim_slot(
                    slot, gid, i < count, Map, Owner, Age, Clock, Version, Stats,
                    STATS,
                )  # fmt: skip
                tl.store(MissSlots + i, slot.to(tl.int32))
            else:
                old = tl.load(Owner + slot)
                tl.store(Map + map_key(tl.maximum(old, 0), Loc, GPB), -1, old >= 0)
                tl.store(Map + map_key(gid, Loc, GPB), slot.to(tl.int32))
                tl.store(Owner + slot, gid.to(tl.int32))
                tl.store(MissSlots + i, slot.to(tl.int32))
                tl.store(Age + slot, tl.load(Clock))
        else:
            slot = tl.load(MissSlots + i).to(tl.int64)
        kernel_block = gid // (KBS // 4)
        offset = gid % (KBS // 4) * 4 + within
        ready = tl.load(Ready + kernel_block * KBS + offset)
        page = tl.load(PageOf + kernel_block // RATIO)
        tl.device_assert(page >= 0, "unbound host page read")
        host = store_offsets(
            kernel_block,
            PageOf,
            plane,
            offset,
            head,
            dim,
            HS0,
            HSS,
            HS1,
            HS2,
            HS3,
            RATIO,
        )
        hot_stride: tl.constexpr = HOT_STRIDE if PLANAR else 8 * H * D
        rows = x < 8 * H * D
        if SHARED:
            src = tl.load(MissSrc + i)
            ok = _migrate(
                Hot, slot, src, gid, Version, Owner, x, hot_stride, B, Stats, STATS
            )
            rows = rows & ~ok
        payload = tl.load(Host + host, rows & (ready != 0) & (page >= 0), 0)
        tl.store(Hot + slot * hot_stride + x, payload, rows)
        if PLANAR:
            scale_token, scale_head = x // H, x % H
            scale_offset = gid % (KBS // 4) * 4 + scale_token
            scale_ready = tl.load(
                Ready + kernel_block * KBS + scale_offset, x < 4 * H, 0
            )
            host_scale = (
                page.to(tl.int64) * (HS0 // 4)
                + (kernel_block % RATIO) * (HSS // 4)
                + scale_offset * H
                + scale_head
            )
            host_fp32 = Host.to(tl.pointer_type(tl.float32))
            scales = x < 4 * H
            if SHARED:
                scales = scales & ~ok
            scale_lane = scales & (scale_ready != 0) & (page >= 0)
            ks = tl.load(host_fp32 + host_scale + HOST_K_SCALE // 4, scale_lane, 0)
            vs = tl.load(host_fp32 + host_scale + HOST_V_SCALE // 4, scale_lane, 0)
            hot_scale = slot * (HOT_STRIDE // 4) + x
            hot_fp32 = Hot.to(tl.pointer_type(tl.float32))
            tl.store(hot_fp32 + hot_scale + HOT_K_SCALE // 4, ks, scales)
            tl.store(hot_fp32 + hot_scale + HOT_V_SCALE // 4, vs, scales)
        if SHARED:
            _publish(slot, gid, src, Map, Version, Resolved)
    # All selectors finished in the preceding kernel. Other gather CTAs
    # never read Hand, so advancing it here requires no grid barrier.
    if ALLOCATE and ((tl.program_id(0) == 0) & (count > 0)):
        last = tl.load(Victims + count - 1)
        tl.store(Hand, tl.where(last + 1 == S, 0, last + 1))


@triton.jit
def remap_selection(
    Indices,
    Req,
    Table,
    SeqLens,
    Map,
    Out,
    IS0,
    TS0,
    OS0,
    W: tl.constexpr,
    KBS: tl.constexpr,
    B: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    IL: tl.constexpr,
    Loc=None,
    GPB: tl.constexpr = 1,
):
    """Rewrite local token IDs to hot-pool token IDs, column for column."""
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1).to(tl.int64) * B + tl.arange(0, B)
    req = tl.load(Req + row).to(tl.int64)
    length = local_length(tl.load(SeqLens + req), WORLD, RANK, IL)
    token = tl.load(Indices + row * IS0 + col, col < W, -1)
    valid = (col < W) & (token >= 0) & (token < length)
    safe = tl.maximum(token, 0)
    kernel_block = tl.load(Table + req * TS0 + safe // KBS, valid, 0).to(tl.int64)
    slot = tl.load(
        Map + map_key(kernel_block * (KBS // 4) + (safe % KBS) // 4, Loc, GPB),
        valid,
        -1,
    )
    tl.device_assert((~valid) | (slot >= 0), "selected KV has no hot slot")
    out = tl.where(valid & (slot >= 0), slot * 4 + safe % 4, -1)
    tl.store(Out + row * OS0 + col, out, col < W)


# ----- selection-union gather: union gather of a mixed step (selection-union gather)
# ------------------------------
#
# One scan kernel per input kind (request tails, selection rows) runs in four
# modes over the same gid computation:
#   MARK   (0): atomic_or the class bits; count each first claim and append it
#               to Touched only while it fits M. The count saturates nothing,
#               so a caller can compare it with any capacity; Touched is
#               complete exactly when the count is at most M.
#   FIRST  (1): atomic_max a first-reference code (larger = earlier row group,
#               the tail code exceeds every row group's code).
#   COUNT  (2): compare-and-swap the code of the row group that references a
#               gid first with a sentinel, so each gid is counted once, in
#               ``Hist[0]`` (tail) or ``Hist[1 + row_group]``.
#   RESET  (3): store zero at every gid the same inputs reference.
# RESET after MARK or COUNT restores the all-zero state for these gids
# without relying on a bounded Touched list.

UNION_MARK = 0
UNION_FIRST = 1
UNION_COUNT = 2
UNION_RESET = 3


@triton.jit
def _union_update(
    gid,
    valid,
    code,
    Wanted,
    Touched,
    Count,
    Hist,
    hist_slot,
    sentinel,
    M: tl.constexpr,
    MODE: tl.constexpr,
):
    # One code per lane (the interpreter does not broadcast atomic values).
    code = code + tl.zeros_like(valid.to(tl.int32))
    if MODE == 0:
        old = tl.atomic_or(Wanted + gid, code, mask=valid, sem="relaxed")
        first = valid & (old == 0)
        rank = tl.cumsum(first.to(tl.int32)) - 1
        count = tl.sum(first.to(tl.int32), 0)
        if count > 0:
            start = tl.atomic_add(Count, count, sem="relaxed")
            tl.store(Touched + start + rank, gid, first & (start + rank < M))
    elif MODE == 1:
        tl.atomic_max(Wanted + gid, code, mask=valid, sem="relaxed")
    elif MODE == 2:
        # Invalid lanes compare against -1, which no code equals.
        expected = tl.where(valid, code, -1)
        new = sentinel + tl.zeros_like(code)
        old = tl.atomic_cas(Wanted + gid, expected, new, sem="relaxed")
        won = valid & (old == expected)
        count = tl.sum(won.to(tl.int32), 0)
        if count > 0:
            tl.atomic_add(Hist + hist_slot, count, sem="relaxed")
    else:
        tl.store(Wanted + gid, 0, valid)


# The codes are only stored and compared, so specializing on their value
# (1, a multiple of 16, other) would only add variants that warmup misses.
@triton.jit(do_not_specialize=["tail_code", "sentinel"])
def union_tail(
    Table,
    SeqLens,
    Ready,
    Class,
    Wanted,
    Touched,
    Count,
    Hist,
    tail_code,
    sentinel,
    TS0,
    KBS: tl.constexpr,
    M: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    IL: tl.constexpr,
    MODE: tl.constexpr,
):
    """Every request's newest 32 local tokens (nine groups), as mark_tail."""
    req = tl.program_id(0).to(tl.int64)
    length = local_length(tl.load(SeqLens + req), WORLD, RANK, IL)
    token = length - 32 + tl.arange(0, 32)
    valid = token >= 0
    safe = tl.maximum(token, 0)
    kernel_block = tl.load(Table + req * TS0 + safe // KBS, valid, 0).to(tl.int64)
    if MODE == 0:
        ready = tl.load(Ready + kernel_block * KBS + safe % KBS, valid, 1)
        tl.device_assert((~valid) | (ready != 0), "tail KV is not committed")
        code = tl.load(Class + req)
    else:
        code = tail_code
    gid = kernel_block * (KBS // 4) + (safe % KBS) // 4
    _union_update(gid, valid, code, Wanted, Touched, Count, Hist, 0, sentinel, M, MODE)


@triton.jit(do_not_specialize=["num_row_groups", "sentinel"])
def union_selection(
    Indices,
    Req,
    Table,
    SeqLens,
    Ready,
    Class,
    Wanted,
    Touched,
    Count,
    Hist,
    num_row_groups,
    sentinel,
    IS0,
    TS0,
    W: tl.constexpr,
    KBS: tl.constexpr,
    M: tl.constexpr,
    B: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    IL: tl.constexpr,
    MODE: tl.constexpr,
    ROW_GROUP: tl.constexpr = 8,
):
    """Selected groups of rows given relative to an eight-row-aligned start.

    Every column claims its own group, so no selection layout is assumed."""
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1).to(tl.int64) * B + tl.arange(0, B)
    req = tl.load(Req + row).to(tl.int64)
    length = local_length(tl.load(SeqLens + req), WORLD, RANK, IL)
    token = tl.load(Indices + row * IS0 + col, col < W, -1)
    valid = (col < W) & (token >= 0) & (token < length)
    safe = tl.maximum(token, 0)
    kernel_block = tl.load(Table + req * TS0 + safe // KBS, valid, 0).to(tl.int64)
    row_group = (row // ROW_GROUP).to(tl.int32)
    if MODE == 0:
        tl.device_assert(
            (token < 0) | (token < length), "host KV selection past length"
        )
        ready = tl.load(Ready + kernel_block * KBS + safe % KBS, valid, 1)
        tl.device_assert((~valid) | (ready != 0), "selected KV is not committed")
        code = tl.load(Class + req)
    else:
        code = num_row_groups - row_group
    gid = kernel_block * (KBS // 4) + (safe % KBS) // 4
    _union_update(
        gid, valid, code, Wanted, Touched, Count, Hist, 1 + row_group, sentinel,
        M, MODE,
    )  # fmt: skip


@triton.jit
def begin_fill(MissCount, Clock):
    """Start filling marked groups: the clock moves only when a fill runs."""
    tl.store(MissCount, 0)
    tl.store(Clock, tl.load(Clock) + 1)


@triton.jit
def collect_misses_shared(
    Touched,
    WantedCount,
    Wanted,
    Map,
    Age,
    Clock,
    Misses,
    MissSrc,
    Count,
    Resolved,
    Part,
    M: tl.constexpr,
    B: tl.constexpr,
    KPB: tl.constexpr,
    MINE: tl.constexpr,
    CLASSED: tl.constexpr,
):
    """``collect_misses`` (``_classed``) over a shared map: a hit is a slot
    of the caller's partition (resolved here, a miss resolves to -1); a
    group the other partition holds is a miss with that slot as its copy
    source, else source -1."""
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    active = i < tl.load(WantedCount)
    gid = tl.load(Touched + i, active, 0)
    slot = tl.load(Map + gid, active, -1, volatile=True)
    hit = _own(slot, Part, active, KPB, MINE)
    missing = active & ~hit
    clock = tl.load(Clock)
    if CLASSED:
        bits = tl.load(Wanted + gid, active, 0)
        age = tl.load(Age + tl.maximum(slot, 0), hit, 0)
        hit_age = tl.where(bits == 1, tl.maximum(age, clock - 9), clock)
    else:
        hit_age = clock + tl.zeros_like(i)
    tl.store(Age + tl.maximum(slot, 0), hit_age, hit)
    # A miss resolves to -1 until its install publishes the new slot; the
    # victim selector protects only slots a wanted group resolved to.
    tl.store(Resolved + gid, tl.where(hit, slot, -1), active)
    rank = tl.cumsum(missing.to(tl.int32)) - 1
    count = tl.sum(missing.to(tl.int32), 0)
    if count > 0:
        start = tl.atomic_add(Count, count, sem="relaxed")
        tl.device_assert(start + count <= M, "host KV miss bound exceeded")
        keep = missing & (start + rank < M)
        tl.store(Misses + start + rank, gid, keep)
        tl.store(MissSrc + start + rank, tl.maximum(slot, -1), keep)


@triton.jit
def allocate_slots_shared(
    Map,
    Owner,
    Age,
    Clock,
    Version,
    Misses,
    MissSlots,
    Count,
    Victims,
    Hand,
    Stats,
    M: tl.constexpr,
    S: tl.constexpr,
    B: tl.constexpr,
    STATS: tl.constexpr,
):
    """``kernels.allocate_slots`` over a shared map: install step a only;
    the gather kernel copies, releases the version and publishes."""
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    count = tl.load(Count)
    tl.device_assert((count >= 0) & (count <= M), "host KV miss bound exceeded")
    active = i < count
    slot = tl.load(Victims + i, active, 0)
    gid = tl.load(Misses + i, active, 0)
    _claim_slot(slot, gid, active, Map, Owner, Age, Clock, Version, Stats, STATS)
    tl.store(MissSlots + i, slot.to(tl.int32), active)
    if (tl.program_id(0) == 0) & (count > 0):
        last = tl.load(Victims + count - 1)
        tl.store(Hand, tl.where(last + 1 == S, 0, last + 1))


@triton.jit
def collect_misses_classed(
    Touched,
    WantedCount,
    Wanted,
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
    """``collect_misses``, except a hit only prefill rows want (class bits 1)
    keeps ``max(age, clock - 9)``: older ages drop to the old bucket, a page a
    recent decode row touched keeps that age."""
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    active = i < tl.load(WantedCount)
    gid = tl.load(Touched + i, active, 0)
    slot = tl.load(Map + map_key(gid, Loc, GPB), active, -1)
    missing = active & (slot < 0)
    clock = tl.load(Clock)
    bits = tl.load(Wanted + gid, active, 0)
    age = tl.load(Age + tl.maximum(slot, 0), active & (slot >= 0), 0)
    hit_age = tl.where(bits == 1, tl.maximum(age, clock - 9), clock)
    tl.store(Age + tl.maximum(slot, 0), hit_age, active & (slot >= 0))
    rank = tl.cumsum(missing.to(tl.int32)) - 1
    count = tl.sum(missing.to(tl.int32), 0)
    if count > 0:
        start = tl.atomic_add(Count, count, sem="relaxed")
        tl.device_assert(start + count <= M, "host KV miss bound exceeded")
        tl.store(Misses + start + rank, gid, missing & (start + rank < M))


@triton.jit
def age_prefill_misses(
    Misses,
    MissSlots,
    Count,
    Wanted,
    Age,
    Clock,
    Counters,
    B: tl.constexpr,
):
    """Insert groups only prefill rows want as old (``clock - 9``)."""
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    active = i < tl.load(Count)
    gid = tl.load(Misses + i, active, 0)
    slot = tl.load(MissSlots + i, active, 0)
    prefill = active & (tl.load(Wanted + gid, active, 0) == 1)
    tl.store(Age + slot, tl.load(Clock) - 9, prefill)
    count = tl.sum(prefill.to(tl.int64), 0)
    if count > 0:
        tl.atomic_add(Counters + 2, count, sem="relaxed")


@triton.jit
def accumulate_union(WantedCount, MissCount, Counters):
    """Device counters: union groups and missed groups of every fill."""
    tl.store(Counters, tl.load(Counters) + tl.load(WantedCount).to(tl.int64))
    tl.store(Counters + 1, tl.load(Counters + 1) + tl.load(MissCount).to(tl.int64))


@triton.jit
def build_microblock_table(
    Table,
    SeqLens,
    Map,
    Out,
    requests,
    TS0,
    WMB: tl.constexpr,
    KBS: tl.constexpr,
    B: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    IL: tl.constexpr,
    Loc=None,
    GPB: tl.constexpr = 1,
):
    """Page-size-4 table: ``Out[q, m]`` is the hot slot of the group that
    holds local tokens ``[4m, 4m + 4)`` of request q, the same lookup
    ``remap_selection`` applies per column. Groups past a request's length,
    rows past ``requests`` and non-resident groups read -1."""
    req = tl.program_id(0).to(tl.int64)
    m = tl.program_id(1).to(tl.int64) * B + tl.arange(0, B)
    seq = tl.load(SeqLens + tl.minimum(req, requests - 1))
    length = tl.where(req < requests, local_length(seq, WORLD, RANK, IL), 0)
    valid = (m < WMB) & (m * 4 < length)
    gpk: tl.constexpr = KBS // 4
    kernel_block = tl.load(Table + req * TS0 + m // gpk, valid, 0).to(tl.int64)
    slot = tl.load(Map + map_key(kernel_block * gpk + m % gpk, Loc, GPB), valid, -1)
    tl.store(Out + req * WMB + m, tl.where(valid, slot, -1), m < WMB)


@triton.jit
def _mla_page_offset(
    slot,
    page,
    HS0: tl.constexpr,
    HSS: tl.constexpr,
    KBS: tl.constexpr,
    RATIO: tl.constexpr,
    D: tl.constexpr,
):
    return page.to(tl.int64) * HS0 + (slot // KBS % RATIO) * HSS + slot % KBS * D


@triton.jit
def write_mla_rows(
    Rows,
    Slots,
    Host,
    Hot,
    Map,
    PageOf,
    RS0: tl.constexpr,
    HS0: tl.constexpr,
    HSS: tl.constexpr,
    KBS: tl.constexpr,
    RATIO: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
    SHARED: tl.constexpr = False,
    Part=None,
    Stats=None,
    KPB: tl.constexpr = 1,
    MINE: tl.constexpr = 0,
    STATS: tl.constexpr = False,
):
    """Copy an encoded MLA row to its host page and its resident hot slot."""
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(Slots + row).to(tl.int64)
    if slot >= 0:
        page = tl.load(PageOf + slot // (KBS * RATIO))
        if page > 0:
            x = tl.arange(0, B)
            payload = tl.load(Rows + row * RS0 + x, x < D, 0)
            host = _mla_page_offset(slot, page, HS0, HSS, KBS, RATIO, D)
            tl.store(Host + host + x, payload, x < D)
            hot = tl.load(Map + slot // G).to(tl.int64)
            if SHARED:
                hot = _invalidate_foreign(
                    Map, slot // G, hot, hot >= 0, Part, Stats, KPB, MINE, STATS
                )
            if hot >= 0:
                tl.store(Hot + (hot * G + slot % G) * D + x, payload, x < D)


@triton.jit
def mark_slots(
    Slots,
    Wanted,
    Touched,
    Count,
    SS0: tl.constexpr,
    SS1: tl.constexpr,
    W: tl.constexpr,
    G: tl.constexpr,
    M: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * B + tl.arange(0, B)
    slot = tl.load(Slots + row * SS0 + col * SS1, col < W, -1)
    append_wanted(tl.maximum(slot, 0) // G, slot >= 0, Wanted, Touched, Count, M)


@triton.jit
def gather_rows(
    Host,
    Out,
    PageOf,
    Slots,
    Dest,
    Count,
    Ready,
    HS0: tl.constexpr,
    HSS: tl.constexpr,
    KBS: tl.constexpr,
    RATIO: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
    DIRECT: tl.constexpr = False,
    SHARED: tl.constexpr = False,
    Map=None,
    Owner=None,
    Version=None,
    MissSrc=None,
    Resolved=None,
    Stats=None,
    STATS: tl.constexpr = False,
):
    """Fill the missed hot groups, or read individual rows directly via UVA.

    Shared map: as ``gather_groups`` (copy from the other partition first)."""
    pid = tl.program_id(0)
    x = tl.arange(0, B)
    if DIRECT:
        slot = tl.maximum(tl.load(Slots + pid), 0)
        page = tl.load(PageOf + slot // (KBS * RATIO))
        src = _mla_page_offset(slot, page, HS0, HSS, KBS, RATIO, D)
        payload = tl.load(Host + src + x, x < D, 0)
        tl.store(Out + pid.to(tl.int64) * D + x, payload, x < D)
    else:
        count = tl.load(Count)
        for i in range(pid, count, tl.num_programs(0)):
            slot = tl.load(Slots + i).to(tl.int64) * G
            dest = tl.load(Dest + i).to(tl.int64)
            page = tl.load(PageOf + slot // (KBS * RATIO))
            src = _mla_page_offset(slot, page, HS0, HSS, KBS, RATIO, D)
            lane = x < G * D
            if SHARED:
                gid = tl.load(Slots + i).to(tl.int64)
                other = tl.load(MissSrc + i)
                ok = _migrate(
                    Out, dest, other, gid, Version, Owner, x, G * D, B, Stats, STATS
                )
                lane = lane & ~ok
            ready = tl.load(Ready + slot + x // D, lane, 0)
            payload = tl.load(Host + src + x, lane & (ready != 0), 0)
            tl.store(Out + dest * (G * D) + x, payload, lane)
            if SHARED:
                _publish(dest, gid, other, Map, Version, Resolved)


@triton.jit
def remap_slots(
    Slots,
    Map,
    Out,
    SS0: tl.constexpr,
    SS1: tl.constexpr,
    OS: tl.constexpr,
    W: tl.constexpr,
    G: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * B + tl.arange(0, B)
    slot = tl.load(Slots + row * SS0 + col * SS1, col < W, -1)
    hot = tl.load(Map + tl.maximum(slot, 0) // G, slot >= 0, -1)
    tl.store(Out + row * OS + col, tl.where(slot >= 0, hot * G + slot % G, -1), col < W)
