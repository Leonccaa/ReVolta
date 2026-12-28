# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixed-shape Nano decode/verify for interleaved INT8 [K,V,index,maxima]."""

import torch

from vllm.triton_utils import tl, triton

from .mistral5_sm70 import project


@triton.jit
def _store(
    Rows,
    Slots,
    Cache,
    Starts,
    SeqLens,
    Owners,
    Lengths,
    stride,
    PAGE: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    Host=None,
    Writes=None,
):
    t = tl.program_id(0)
    slot = tl.load(Slots + t)
    # First-step MTP retains target slots but only copies accepted positions.
    # Reconstruct every causal limit from the current target batch, including
    # rejected rows. Never use stale positions from a previous draft batch.
    r = tl.arange(0, BLOCK)
    ends = tl.load(Starts + r + 1, r < N, 2147483647)
    owner = tl.sum((ends <= t).to(tl.int32), 0)
    valid = (slot >= 0) & (owner < N)
    end = tl.load(Starts + owner + 1, valid, 0)
    length = tl.load(SeqLens + owner, valid, 0)
    tl.store(Owners + t, owner)
    tl.store(Lengths + t, tl.where(valid, length - end + t + 1, 0))
    if Writes is not None:
        tl.store(Writes + t, tl.where(valid, slot, -1))
    if valid:
        if Host is None:
            i = tl.arange(0, 1024)
            row = slot // PAGE * stride + slot % PAGE * 648
            tl.store(Cache + row + i, tl.load(Rows + t * 648 + i, i < 648, 0), i < 648)
        else:
            if Writes is None:
                d = tl.arange(0, 512)
                tl.store(
                    Host + slot.to(tl.int64) * 512 + d, tl.load(Rows + t * 648 + d)
                )
            i = tl.arange(0, 256)
            tl.store(
                Cache + slot.to(tl.int64) * 136 + i,
                tl.load(Rows + t * 648 + 512 + i, i < 136, 0),
                i < 136,
            )


@triton.jit
def _offsets(
    Table, row, ids, valid, table_stride, PAGE: tl.constexpr, stride, ROW: tl.constexpr
):
    pages = tl.load(Table + row * table_stride + ids // PAGE, valid, 0)
    return pages.to(tl.int64) * stride + ids % PAGE * ROW


@triton.jit
def _index(
    Q,
    Weights,
    Cache,
    Maxima,
    Table,
    Owners,
    Lengths,
    Scores,
    table_stride,
    stride,
    PAGE: tl.constexpr,
    LIMIT: tl.constexpr,
    ROW: tl.constexpr = 648,
):
    t = tl.program_id(1)
    ids = tl.program_id(0) * 16 + tl.arange(0, 16)
    length = tl.load(Lengths + t)
    scores = tl.full((16,), -float("inf"), tl.float32)
    if (length > 2048) & (tl.program_id(0) * 16 < length):
        row = tl.load(Owners + t)
        valid = ids < length
        offset = _offsets(Table, row, ids, valid, table_stride, PAGE, stride, ROW) + (
            ROW - 136
        )
        scale = tl.load(Maxima + offset // 2 + 66, valid, 0.0).to(tl.float32) / 127.0
        d = tl.arange(0, 128)
        data = tl.load(Cache + offset[:, None] + d[None, :], valid[:, None], 0)
        keys = (data.to(tl.float32) * scale[:, None]).to(tl.float16).to(tl.float32)
        acc = tl.full((16,), 0.0, tl.float32)
        for h in tl.static_range(4):
            q = tl.load(Q + (t * 4 + h) * 128 + d).to(tl.float32)
            hit = tl.sum(keys * q[None, :], 1)
            acc += tl.maximum(hit, 0.0) * tl.load(Weights + t * 4 + h).to(tl.float32)
        scores = tl.where(valid, acc, -float("inf"))
    tl.store(Scores + t * LIMIT + ids, scores, ids < LIMIT)


@triton.jit
def _history_slots(
    Table,
    Owners,
    Lengths,
    Selected,
    Slots,
    table_stride,
    PAGE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Resolve once per row, before the four heads share the hot payload.
    t = tl.program_id(1)
    row = tl.load(Owners + t)
    length = tl.load(Lengths + t)
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ids = col
    if Selected is not None:  # noqa: SIM102 - compile-time specialization
        if length > 2048:
            ids = tl.load(Selected + t * 2048 + col).to(tl.int32)
    valid = ids < length
    slot = _offsets(Table, row, ids, valid, table_stride, PAGE, PAGE, 1)
    tl.store(Slots + t * 2048 + col, tl.where(valid, slot, -1))


@triton.jit
def _accumulate(q, k, v, valid, mx, total, acc):
    logits = tl.where(valid, tl.sum(k * q[None, :], 1) / 16.0, -float("inf"))
    new_mx = tl.maximum(mx, tl.max(logits, 0))
    old = tl.exp(mx - new_mx)
    prob = tl.exp(logits - new_mx)
    acc = acc * old + tl.sum(v * prob[:, None], 0)
    return new_mx, total * old + tl.sum(prob, 0), acc


@triton.jit
def _partial(
    Q,
    Cache,
    Maxima,
    Table,
    Owners,
    Lengths,
    Selected,
    Out,
    Lse,
    q_stride,
    table_stride,
    stride,
    PAGE: tl.constexpr,
    SPLITS: tl.constexpr,
    Host=None,
    HotIDs=None,
):
    split = tl.program_id(0)
    # Two adjacent query heads share a single mapped K/V read. Keep their
    # online softmax states separate and preserve the per-head output layout.
    head = tl.program_id(1) * (1 if Host is None else 2)
    t = head // 4
    length = tl.load(Lengths + t)
    start = split * (2048 // SPLITS)
    d = tl.arange(0, 256)
    out = Out + (head * SPLITS + split) * 256 + d
    lse = Lse + head * SPLITS + split
    if start >= length:
        tl.store(out, 0.0)
        tl.store(lse, -float("inf"))
        if Host is not None:
            tl.store(out + SPLITS * 256, 0.0)
            tl.store(lse + SPLITS, -float("inf"))
        return
    row = tl.load(Owners + t)
    query = Q + t * q_stride + head % 4 * 256 + d
    q = tl.load(query).to(tl.float32)
    mx = -float("inf")
    total = 0.0
    acc = tl.full((256,), 0.0, tl.float32)
    if Host is not None:
        q2 = tl.load(query + 256).to(tl.float32)
        mx2, total2, acc2 = mx, total, acc
    for base in range(start, tl.minimum(start + 2048 // SPLITS, length), 16):
        ids = base + tl.arange(0, 16)
        if HotIDs is None and Selected is not None:  # noqa: SIM102
            if length > 2048:
                ids = tl.load(Selected + t * 2048 + ids).to(tl.int32)
        valid = ids < length
        if Host is None:
            offset = _offsets(Table, row, ids, valid, table_stride, PAGE, stride, 648)
            scales = Maxima + offset // 2 + 320
            ptr = Cache + offset[:, None] + d[None, :]
        else:
            if HotIDs is None:
                slot = _offsets(Table, row, ids, valid, table_stride, PAGE, PAGE, 1)
                payload = slot
            else:
                # Scales stay at the history address even after a hot eviction.
                slot = tl.load(Selected + t * 2048 + ids).to(tl.int64)
                payload = tl.load(HotIDs + t * 2048 + ids).to(tl.int64)
            scales = Maxima + slot * 68 + 64
            ptr = Host + payload[:, None] * 512 + d[None, :]
        sk = tl.load(scales, valid, 0.0).to(tl.float32) / 127.0
        sv = tl.load(scales + 1, valid, 0.0).to(tl.float32) / 127.0
        k = tl.load(ptr, valid[:, None], 0).to(tl.float32)
        v = tl.load(ptr + 256, valid[:, None], 0).to(tl.float32)
        k = (k * sk[:, None]).to(tl.float16).to(tl.float32)
        v = (v * sv[:, None]).to(tl.float16).to(tl.float32)
        mx, total, acc = _accumulate(q, k, v, valid, mx, total, acc)
        if Host is not None:
            mx2, total2, acc2 = _accumulate(q2, k, v, valid, mx2, total2, acc2)
    tl.store(out, acc / total)
    tl.store(lse, mx + tl.log(total))
    if Host is not None:
        tl.store(out + SPLITS * 256, acc2 / total2)
        tl.store(lse + SPLITS, mx2 + tl.log(total2))


def paged_decode(layer, x, m):
    from .mistral5_attention import pack_int8

    q, k, v, index = project(x, layer.packed).split([1024, 256, 256, 128], -1)
    cache = layer.kv_cache
    rows = pack_int8((k, v, layer.indexer.k_norm(index)))
    slots = m.slot_mapping
    n = x.shape[0]
    page = cache.shape[1]
    stride = cache.stride(0)
    owners = m.query_start_loc.new_empty(n)
    lengths = torch.empty_like(owners)
    requests = m.seq_lens.numel()
    hot = layer.host_hot
    if hot is not None and n > hot.rows_per_pass:
        raise ValueError("Nano hot pool cannot fit this decode batch")
    writes = slots.new_empty(n) if hot is not None else None
    _store[(n,)](
        rows,
        slots,
        cache,
        m.query_start_loc,
        m.seq_lens,
        owners,
        lengths,
        stride,
        page,
        requests,
        triton.next_power_of_2(requests),
        layer.host_history,
        writes,
    )
    if hot is not None:
        hot.write_rows(rows[:, :512], writes)
    table = m.block_table_tensor
    args = (cache, cache.view(torch.float16), table, owners, lengths)
    selected = None
    limit = m.max_seq_len
    if limit > 2048:
        idx = layer.indexer
        query = idx.wq_b(idx.q_input_norm(x))
        weights = idx.weights_proj(x)
        scores = x.new_empty((n, limit), dtype=torch.float32)
        _index[(triton.cdiv(limit, 16), n)](
            query,
            weights,
            *args,
            scores,
            table.stride(0),
            stride,
            page,
            limit,
            cache.shape[2],
        )
        selected = idx.select_indices(scores, 2048)
    payload = layer.host_history
    hot_ids = None
    if hot is not None:
        physical = owners.new_empty((n, 2048))
        _history_slots[(16, n)](
            table, owners, lengths, selected, physical, table.stride(0), page, 128
        )
        hot_ids = hot.gather_slots(physical)
        selected = physical
        payload = hot.hot_rows
    splits = 32
    out = x.new_empty((n, 4, splits, 256), dtype=torch.float32)
    lse = x.new_empty((n, 4, splits), dtype=torch.float32)
    groups = 4 if layer.host_history is None else 2
    _partial[(splits, n * groups)](
        q,
        *args,
        selected,
        out,
        lse,
        q.stride(0),
        table.stride(0),
        stride,
        page,
        splits,
        payload,
        hot_ids,
    )
    w = torch.softmax(lse, -1).nan_to_num()
    return (w.unsqueeze(-1) * out).sum(2).flatten(1).to(x.dtype)


def bind_hot_pool(layers, max_requests, decode_rows, hot_slots):
    """Attach a fixed, single-stream pool to Nano layers with GPU index pages.

    The caller owns the store and retires reused history IDs with begin_blocks.
    One hot slot holds exactly one token's signed K/V bytes, without its scales.
    """
    from vllm.v1.kv_offload.host.device.history import (
        HostHistoryShape,
        HostHistoryStore,
    )

    cache = next(iter(layers.values())).kv_cache
    pages, block, _ = cache.shape
    # Decode addresses each GPU index row as slot * 136. A slice out of
    # a full 648-byte row has the right width but the wrong token stride.
    for layer in layers.values():
        index = layer.kv_cache
        if (
            index.shape != (pages, block, 136)
            or index.dtype != torch.int8
            or index.device != cache.device
            or not index.is_contiguous()
        ):
            raise ValueError(
                "Nano hot pool requires matching contiguous INT8 index pages"
            )
    rows = max_requests * decode_rows
    if hot_slots < rows * 2048:
        raise ValueError("Nano hot pool needs 2048 slots per decode row")
    shape = HostHistoryShape(
        num_blocks=pages,
        kernel_blocks_per_block=1,
        kernel_block_tokens=block,
        num_layers=len(layers),
        kv_heads=1,
        head_dim=512,
        dtype=torch.int8,
        hot_slots=hot_slots,
        max_requests=max_requests,
        selection_width=2048,
        max_write_rows=rows,
        row_groups=2048,
        tail_groups=0,
        read_rows=rows,
        decode_rows=decode_rows,
        group_tokens=1,
        planes=1,
    )
    store = HostHistoryStore(shape, list(layers), device=cache.device)
    for name, layer in layers.items():
        layer.host_hot = store.layer(name)
        # Identity page bindings let prefill read the original host pages.
        layer.host_history = layer.host_hot.host_device[:, 0]
    return store
