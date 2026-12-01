# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""SM70: python -m tests.kernels.bench_hy4_flash_dsa_prefill."""

from contextlib import nullcontext
from statistics import median
from types import SimpleNamespace

import torch

from tests.kernels.test_hy4_flash_dsa_prefill import SCALE, make_cache
from tests.kernels.test_hy4_flash_host_kv_cuda import FORMATS, host_store
from vllm.models.hy_v4_flash.sm70.dsa_prefill import sparse_prefill
from vllm.models.hy_v4_flash.sm70.kernels import paged_attention


def simulate(rows, group_tokens):
    # Simulated 32K history: 384 shared groups + 128 independently sampled
    # groups per row. It is not a trace-derived overlap estimate.
    rng = torch.Generator().manual_seed(21)
    groups = torch.stack(
        [
            torch.cat(
                (torch.arange(384), 384 + torch.randperm(7808, generator=rng)[:128])
            )
            for _ in range(rows)
        ]
    )
    membership = torch.zeros((rows, 8192), dtype=torch.bool).scatter_(1, groups, True)
    adjacent = (membership[:-1] & membership[1:]).sum(dim=1) / 512
    slots = groups.sort().values[:, :, None] * group_tokens + torch.arange(group_tokens)
    # Page 0 is reserved in the real host pool.
    return (slots.flatten(1) + 32).cuda(), membership, adjacent.median().item()


def measure(old, new):
    for f in (old, new):
        f()
    torch.accelerator.synchronize()
    times: tuple[list[float], list[float]] = ([], [])
    peaks = [0, 0]
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for i in range(5):
        for j in (i % 2, 1 - i % 2):
            f = (old, new)[j]
            torch.accelerator.reset_peak_memory_stats()
            before = torch.accelerator.memory_allocated()
            events[0].record()
            f()
            events[1].record()
            events[1].synchronize()
            times[j].append(events[0].elapsed_time(events[1]))
            peaks[j] = max(peaks[j], torch.accelerator.max_memory_allocated() - before)
    return median(times[0]), median(times[1]), *(x / 2**20 for x in peaks)


def bench_case(cache, ids, heads, partial):
    rows, width = ids.shape
    counts = torch.full((rows,), width, dtype=torch.int32, device="cuda")
    q = torch.randn(rows, heads, 576, device="cuda", dtype=torch.float16)
    lse = q.new_empty(q.shape[:2], dtype=torch.float32) if partial else None
    sink = None if partial else torch.zeros(heads, device="cuda")

    def old():
        return paged_attention(q, cache, ids, counts, sink, SCALE, 512, lse=lse)

    def new():
        return sparse_prefill(q, cache, ids, counts, sink, SCALE, [(0, rows)], lse)

    return measure(old, new)


@torch.inference_mode()
def main():
    print("SM70 simulated 32K selections; milliseconds and peak extra MiB")
    print(
        "Host times start after the same real hot-pool gather (no host copies timed)."
    )
    torch.manual_seed(21)
    for rows, placement in ((2048, "gpu"), (256, "hot")):
        for group_tokens in (4, 1):
            slots, membership, overlap = simulate(rows, group_tokens)
            width = slots.shape[1]
            for fmt in FORMATS:
                cache = make_cache(fmt, 8192 * group_tokens // 32 + 1, 32)
                rig = SimpleNamespace(
                    gpu_cache=cache, initial=[cache], width=width, prefix="main"
                )
                context = (
                    host_store(rig, group_tokens, 8192 + 32, read_rows=rows)
                    if placement == "hot"
                    else nullcontext()
                )
                with context as store_and_layer:
                    ids = slots
                    if store_and_layer is not None:
                        _, host = store_and_layer
                        cache = host.hot_rows.view(cache.dtype)
                        ids = host.gather_slots(slots)
                    for heads in (16, 32) if group_tokens == 4 else (32,):
                        block = 2 if heads == 32 else 4
                        unique = membership.view(-1, block, 8192).any(1).sum(1)
                        stats = torch.quantile(
                            unique.float() * group_tokens,
                            torch.tensor([0.25, 0.5, 0.75]),
                        )
                        a, b, ma, mb = bench_case(cache, ids, heads, group_tokens == 1)
                        print(
                            f"{placement} {rows}x{heads} W={width} {fmt} "
                            f"overlap={overlap:.1%} U[p25,p50,p75]={stats.tolist()} "
                            f"old={a:.3f} new={b:.3f} speedup={a / b:.2f}x "
                            f"MiB old={ma:.1f} new={mb:.1f}",
                            flush=True,
                        )


if __name__ == "__main__":
    main()
