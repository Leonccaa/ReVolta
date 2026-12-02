# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-GPU micro-benchmarks for Hy4 host-placed main KV (not a pytest file).

    python tests/kernels/bench_hy4_host_kv.py [m4] [m6] [m7]

M4: one layer's split-K decode, GPU cache vs the hot pool, same selection.
M6: DFly2 ``gather_context``, GPU cache read vs host read over UVA.
M7: a 2048-row prefill chunk over a 128K context as hot-pool passes, adjacent
    rows sharing about 90% of their selected groups, vs GPU placement.
"""

import sys
from statistics import median

import numpy as np
import torch

from vllm.models.hy_v4_flash.nvidia.dfly2 import DraftContext, gather_context
from vllm.models.hy_v4_flash.sm70.kernels import pack_ds_mla_torch, paged_attention
from vllm.models.hy_v4_flash.sm70.splitk import (
    decode_workspace_specs,
    paged_attention_splitk,
)
from vllm.models.qwen4_exp.nvidia.host_kv import history

KBS, WIDTH, HEADS, LATENT = 64, 2048, 16, 512
CONTEXT = 131072
RATIO = 4  # tokens per selected group


def time_ms(fn, prepare=lambda: None, n=20):
    prepare()
    fn()
    torch.accelerator.synchronize()
    start, stop = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    samples = []
    for _ in range(n):
        prepare()
        torch.accelerator.synchronize()
        start.record()
        fn()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop))
    return median(samples)


def make_store(num_blocks, row_bytes, g, hot_slots, read_rows):
    shape = history.HostHistoryShape(
        num_blocks=num_blocks,
        kernel_blocks_per_block=1,
        kernel_block_tokens=KBS,
        num_layers=1,
        kv_heads=1,
        head_dim=row_bytes,
        dtype=torch.uint8,
        hot_slots=hot_slots,
        max_requests=1,
        selection_width=WIDTH,
        max_write_rows=64,
        row_groups=WIDTH // g,
        tail_groups=0,
        read_rows=read_rows,
        prefill_gather="passes",
        group_tokens=g,
        planes=1,
    )
    return history.HostHistoryStore(shape, ["main"], device="cuda")


def load(store, cache):
    """Copy ``cache`` ([blocks, KBS, row]) into host pages, all ready."""
    data = cache.contiguous().view(torch.uint8).cpu()
    blocks = cache.shape[0]
    store.host[:, 0, 0].copy_(data)
    store.begin_blocks(list(range(1, blocks)))
    store.mark_ready(list(range(1, blocks)))
    torch.accelerator.synchronize()


def selection_slots(rows, rng):
    """Random WIDTH-token selections of whole RATIO-token groups."""
    groups = CONTEXT // RATIO
    picked = np.stack(
        [rng.choice(groups - 1, WIDTH // RATIO, replace=False) + 1 for _ in range(rows)]
    )
    slots = picked[:, :, None] * RATIO + np.arange(RATIO)
    return torch.from_numpy(slots.reshape(rows, WIDTH).astype(np.int32)).cuda()


def m4_case(cache, g, rows):
    slots = selection_slots(rows, np.random.default_rng(1))
    counts = torch.full((rows,), WIDTH, dtype=torch.int32, device="cuda")
    q = torch.randn(rows, HEADS, 576, dtype=torch.half, device="cuda")
    sinks = torch.zeros(HEADS, device="cuda")
    work = [
        torch.empty(s, dtype=d, device="cuda")
        for s, d in decode_workspace_specs(rows, HEADS, WIDTH, LATENT)
    ]
    store = make_store(cache.shape[0], 1152, g, rows * WIDTH // g, rows)
    try:
        load(store, cache)
        layer = store.layer("main")
        hot = layer.hot_rows.view(torch.half)

        def split(kv, ids):
            return paged_attention_splitk(q, kv, ids, counts, sinks, 0.1, *work)

        def cold():
            store.reset_hot_state()
            store.mark_ready(list(range(1, cache.shape[0])))

        ids = layer.gather_slots(slots).clone()
        assert torch.equal(split(hot, ids), split(cache, slots))
        gpu = time_ms(lambda: split(cache, slots))
        pool = time_ms(lambda: split(hot, ids))
        hit = time_ms(lambda: split(hot, layer.gather_slots(slots)))
        miss = time_ms(lambda: split(hot, layer.gather_slots(slots)), cold)
        print(
            f"M4 G={g} rows={rows}: gpu {gpu:.3f} ms, hot-pool kernel only "
            f"{pool:.3f} ms, gather+kernel hit {hit:.3f} ms, "
            f"gather+kernel cold {miss:.3f} ms"
        )
    finally:
        store.close()


def m4():
    cache = torch.randn(CONTEXT // KBS + 1, KBS, 576, dtype=torch.half, device="cuda")
    for g in (1, 4):
        for rows in (1, 6):
            m4_case(cache, g, rows)


def m6():
    blocks, rows = CONTEXT // KBS + 1, 8
    kv_c = torch.randn(blocks * KBS, LATENT, dtype=torch.half)
    k_pe = torch.randn(blocks * KBS, 64, dtype=torch.half)
    cache = pack_ds_mla_torch(kv_c, k_pe, torch.uint8).view(blocks, KBS, 656).cuda()
    proxy = torch.empty(0, dtype=torch.uint8, device="cuda")
    slots = selection_slots(rows, np.random.default_rng(2))
    counts = torch.full((rows,), WIDTH, dtype=torch.int32, device="cuda")
    store = make_store(blocks, 656, RATIO, 4096, 1)
    try:
        load(store, cache)
        layer = store.layer("main")
        gpu_ctx = DraftContext(cache, slots, counts)
        host_ctx = DraftContext(proxy, slots, counts, host=layer)
        assert torch.equal(
            gather_context(gpu_ctx, LATENT)[0], gather_context(host_ctx, LATENT)[0]
        )
        for name, ctx in (("gpu", gpu_ctx), ("host UVA", host_ctx)):
            ms = time_ms(lambda ctx=ctx: gather_context(ctx, LATENT))
            print(f"M6 {name}: {ms:.3f} ms for {rows} x {WIDTH} rows")
    finally:
        store.close()


def m7():
    rows, hot, read_rows = 2048, 24800, 48
    rng = np.random.default_rng(3)
    groups = CONTEXT // RATIO
    per_row = WIDTH // RATIO
    # Each row replaces about 10% of the previous row's groups.
    current = rng.choice(groups - 1, per_row, replace=False) + 1
    picks = []
    for _ in range(rows):
        swap = rng.choice(per_row, per_row // 10, replace=False)
        fresh = rng.choice(groups - 1, swap.size, replace=False) + 1
        current = current.copy()
        current[swap] = fresh
        picks.append(current)
    slots = np.stack(picks)[:, :, None] * RATIO + np.arange(RATIO)
    slots = torch.from_numpy(slots.reshape(rows, WIDTH).astype(np.int32)).cuda()
    counts = torch.full((rows,), WIDTH, dtype=torch.int32, device="cuda")
    q = torch.randn(rows, HEADS, 576, dtype=torch.half, device="cuda")
    # The model's per-head learnable sink (float32); lse=None as without DCP.
    sinks = torch.randn(HEADS, dtype=torch.float32, device="cuda")
    cache = torch.randn(CONTEXT // KBS + 1, KBS, 576, dtype=torch.half, device="cuda")
    store = make_store(cache.shape[0], 1152, RATIO, hot, read_rows)
    try:
        load(store, cache)
        layer = store.layer("main")
        hot_rows = layer.hot_rows.view(torch.half)

        def cold():
            store.reset_hot_state()
            store.mark_ready(list(range(1, cache.shape[0])))

        def gather_only():
            history.for_each_slot_pass(
                layer, slots, lambda start, end, ids: None, single_pass=False
            )

        def attend(start, end, ids):
            paged_attention(
                q[start:end], hot_rows, ids, counts[start:end], sinks, 0.1, LATENT
            )

        def passes():
            history.for_each_slot_pass(layer, slots, attend, single_pass=False)

        def gpu():
            for start in range(0, rows, read_rows):
                end = min(start + read_rows, rows)
                paged_attention(
                    q[start:end], cache, slots[start:end], counts[start:end],
                    sinks, 0.1, LATENT,
                )  # fmt: skip

        print(f"M7 rows per pass {store.shape.rows_per_pass}")
        print(f"M7 gpu placement: {time_ms(gpu, n=5):.2f} ms")
        print(f"M7 passes, gather only: {time_ms(gather_only, cold, n=5):.2f} ms")
        print(f"M7 passes, gather + attention: {time_ms(passes, cold, n=5):.2f} ms")
    finally:
        store.close()


if __name__ == "__main__":
    wanted = sys.argv[1:] or ["m4", "m6", "m7"]
    for name, fn in (("m4", m4), ("m6", m6), ("m7", m7)):
        if name in wanted:
            fn()
