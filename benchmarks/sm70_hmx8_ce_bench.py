#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone multi-GPU correctness, rank-parity, SQNR, and PCIe bandwidth
benchmark for SM70 H-MX8-CE vs PyTorch NCCL all-reduce, and for its
reduce-scatter and all-gather (sequence-parallel prefill) vs NCCL's.

Run on 4x V100:
    torchrun --nproc_per_node=4 benchmarks/sm70_hmx8_ce_bench.py
Run on 2x V100:
    CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 \
        benchmarks/sm70_hmx8_ce_bench.py
"""

import os

import torch
import torch.distributed as dist

from vllm import _custom_ops as ops
from vllm.distributed.device_communicators.sm70_hmx8_ce import (
    Sm70Hmx8CeCommunicator,
    _detect_pix_order,
)


def compute_sqnr_db(ref: torch.Tensor, approx: torch.Tensor) -> float:
    ref_f = ref.float()
    err_f = ref_f - approx.float()
    sig_pow = float(torch.sum(ref_f * ref_f).item())
    err_pow = float(torch.sum(err_f * err_f).item())
    if err_pow == 0.0:
        return float("inf")
    if sig_pow == 0.0:
        return 0.0
    return 10.0 * float(torch.log10(torch.tensor(sig_pow / err_pow)).item())


def verify_case(
    name: str,
    x: torch.Tensor,
    hmx8: Sm70Hmx8CeCommunicator,
    nccl_group,
    rank: int,
    world_size: int,
) -> None:
    ref = x.float().clone()
    dist.all_reduce(ref, op=dist.ReduceOp.SUM, group=nccl_group)
    ref_fp16 = ref.half()

    out = hmx8.all_reduce(x)
    torch.accelerator.synchronize()

    gathered = [torch.empty_like(out) for _ in range(world_size)]
    dist.all_gather(gathered, out, group=nccl_group)
    rank_max_diff = max(
        float((gathered[r] - gathered[0]).abs().max().item())
        for r in range(1, world_size)
    )

    sqnr = compute_sqnr_db(ref_fp16, out)
    rel_l2 = float(
        (ref_fp16.float() - out.float()).norm().item()
        / (ref_fp16.float().norm().item() + 1e-12)
    )
    max_abs = float((ref_fp16.float() - out.float()).abs().max().item())

    if rank == 0:
        status = "PASS" if rank_max_diff == 0.0 else "FAIL(RANK_DRIFT)"
        print(
            f"[VERIFY] {name:28s} shape={str(tuple(x.shape)):14s} "
            f"SQNR={sqnr:6.2f} dB  relL2={rel_l2:.5f}  maxAbs={max_abs:.4f}  "
            f"rankDiff={rank_max_diff:.1e}  {status}"
        )


def verify_scatter_gather(
    name: str,
    x: torch.Tensor,
    hmx8: Sm70Hmx8CeCommunicator,
    nccl_group,
    rank: int,
    world_size: int,
) -> None:
    """Reduce-scatter ``x`` (rows, hidden) against NCCL in FP32, then
    all-gather the result: every rank must hold the same gathered tensor."""
    rows = x.shape[0] // world_size
    ref = torch.empty((rows, x.shape[1]), dtype=torch.float32, device=x.device)
    dist.reduce_scatter_tensor(ref, x.float(), group=nccl_group)
    ref_fp16 = ref.half()

    scattered = hmx8.reduce_scatter(x)
    gathered = hmx8.all_gather(scattered)
    torch.accelerator.synchronize()

    rs_sqnr = compute_sqnr_db(ref_fp16, scattered)
    # The owner's rows of the all-gather are the decoded packet, not its input.
    ag_ref = torch.empty_like(gathered)
    dist.all_gather_into_tensor(ag_ref, scattered, group=nccl_group)
    ag_sqnr = compute_sqnr_db(ag_ref, gathered)

    copies = [torch.empty_like(gathered) for _ in range(world_size)]
    dist.all_gather(copies, gathered, group=nccl_group)
    rank_max_diff = max(
        float((copies[r].float() - copies[0].float()).abs().max().item())
        for r in range(1, world_size)
    )
    # Both must be far above what a wrong row order or a missing rank gives.
    ok = rank_max_diff == 0.0 and (
        float(ref_fp16.abs().max().item()) == 0.0 or min(rs_sqnr, ag_sqnr) > 30.0
    )
    if rank == 0:
        print(
            f"[VERIFY] RS+AG {name:22s} shape={str(tuple(x.shape)):14s} "
            f"RS SQNR={rs_sqnr:6.2f} dB  AG SQNR={ag_sqnr:6.2f} dB  "
            f"rankDiff={rank_max_diff:.1e}  {'PASS' if ok else 'FAIL'}"
        )


def bench_scatter_gather(
    tokens: int,
    hidden: int,
    hmx8: Sm70Hmx8CeCommunicator,
    nccl_group,
    rank: int,
    world_size: int,
    warmup: int = 10,
    iters: int = 50,
) -> None:
    """One sequence-parallel reduction: reduce-scatter of (tokens, hidden)
    followed by the all-gather of the result."""
    x = torch.randn((tokens, hidden), dtype=torch.float16, device=f"cuda:{rank}")
    part = torch.empty((tokens // world_size, hidden), dtype=x.dtype, device=x.device)
    full = torch.empty_like(x)
    nbytes = x.numel() * x.element_size()

    def nccl_pair() -> None:
        dist.reduce_scatter_tensor(part, x, group=nccl_group)
        dist.all_gather_into_tensor(full, part, group=nccl_group)

    def hmx8_pair() -> None:
        ops.sm70_hmx8_ce_reduce_scatter(hmx8._handle, x, part)
        ops.sm70_hmx8_ce_all_gather(hmx8._handle, part, full)

    for _ in range(warmup):
        nccl_pair()
        hmx8_pair()
    torch.accelerator.synchronize()
    dist.barrier(group=nccl_group)

    times = []
    for pair in (nccl_pair, hmx8_pair):
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        for _ in range(iters):
            pair()
        end_ev.record()
        torch.accelerator.synchronize()
        times.append(start_ev.elapsed_time(end_ev) / iters)
        dist.barrier(group=nccl_group)
    nccl_ms, hmx8_ms = times

    if rank == 0:
        print(
            f"[BENCH]  RS+AG M={tokens:5d} H={hidden:4d} "
            f"({nbytes / 1048576:6.2f} MiB) | NCCL={nccl_ms * 1000:8.1f} us | "
            f"HMX8-CE={hmx8_ms * 1000:8.1f} us | speedup={nccl_ms / hmx8_ms:5.2f}x"
        )


def bench_size(
    tokens: int,
    hidden: int,
    hmx8: Sm70Hmx8CeCommunicator,
    nccl_group,
    rank: int,
    world_size: int,
    warmup: int = 10,
    iters: int = 50,
) -> None:
    x = torch.randn((tokens, hidden), dtype=torch.float16, device=f"cuda:{rank}")
    nbytes = x.numel() * x.element_size()

    for _ in range(warmup):
        y = x.clone()
        dist.all_reduce(y, group=nccl_group)
        _ = hmx8.all_reduce(x)
    torch.accelerator.synchronize()
    dist.barrier(group=nccl_group)

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    nccl_buf = x.clone()
    start_ev.record()
    for _ in range(iters):
        dist.all_reduce(nccl_buf, group=nccl_group)
    end_ev.record()
    torch.accelerator.synchronize()
    nccl_ms = start_ev.elapsed_time(end_ev) / iters

    dist.barrier(group=nccl_group)

    out = torch.empty_like(x)
    start_ev.record()
    for _ in range(iters):
        ops.sm70_hmx8_ce_all_reduce(hmx8._handle, x, out)
    end_ev.record()
    torch.accelerator.synchronize()
    hmx8_ms = start_ev.elapsed_time(end_ev) / iters

    bus_factor = 2.0 * (world_size - 1) / world_size
    nccl_bus_gbs = (nbytes * bus_factor) / (nccl_ms * 1e6)
    hmx8_bus_gbs = (nbytes * bus_factor) / (hmx8_ms * 1e6)
    speedup = nccl_ms / hmx8_ms

    if rank == 0:
        print(
            f"[BENCH]  M={tokens:5d} H={hidden:4d} ({nbytes / 1048576:6.2f} MiB) | "
            f"NCCL={nccl_ms * 1000:8.1f} us ({nccl_bus_gbs:5.2f} GB/s bus) | "
            f"HMX8-CE={hmx8_ms * 1000:8.1f} us ({hmx8_bus_gbs:5.2f} GB/s eq) | "
            f"speedup={speedup:5.2f}x"
        )


def main() -> None:
    rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.accelerator.set_device_index(rank)
    device = torch.device(f"cuda:{rank}")

    dist.init_process_group(backend="nccl")
    gloo_group = dist.new_group(backend="gloo")

    pix_order = _detect_pix_order(gloo_group, rank, world_size, device)
    hmx8 = Sm70Hmx8CeCommunicator(
        group=gloo_group,
        device=device,
        rank=rank,
        world_size=world_size,
        pix_order=pix_order,
        min_bytes=0,
    )

    if rank == 0:
        print(
            f"=== SM70 H-MX8-CE Verification & Benchmark "
            f"(TP{world_size}, pix_order={pix_order}) ==="
        )

    torch.manual_seed(1234 + rank)

    verify_case(
        "gaussian_8192x2560",
        torch.randn((8192, 2560), dtype=torch.float16, device=device),
        hmx8,
        dist.group.WORLD,
        rank,
        world_size,
    )

    spiky = torch.randn((2048, 2560), dtype=torch.float16, device=device)
    spiky[:, ::47] *= 50.0
    verify_case(
        "outlier_50x_2048x2560", spiky, hmx8, dist.group.WORLD, rank, world_size
    )

    verify_case(
        "odd_rows_129x2560",
        torch.randn((129, 2560), dtype=torch.float16, device=device),
        hmx8,
        dist.group.WORLD,
        rank,
        world_size,
    )

    verify_case(
        "all_zeros_256x2560",
        torch.zeros((256, 2560), dtype=torch.float16, device=device),
        hmx8,
        dist.group.WORLD,
        rank,
        world_size,
    )
    verify_case(
        "subnormal_256x2560",
        torch.randn((256, 2560), dtype=torch.float16, device=device) * 1e-4,
        hmx8,
        dist.group.WORLD,
        rank,
        world_size,
    )
    verify_case(
        "multichunk_8192x5120",
        torch.randn((8192, 5120), dtype=torch.float16, device=device),
        hmx8,
        dist.group.WORLD,
        rank,
        world_size,
    )

    scatter_cases = {
        "gaussian_8192x2560": torch.randn((8192, 2560), dtype=torch.float16),
        "outlier_50x_2048x2560": spiky.cpu(),
        "small_132x2560": torch.randn((132, 2560), dtype=torch.float16),
        "all_zeros_256x2560": torch.zeros((256, 2560), dtype=torch.float16),
        "multichunk_16384x2560": torch.randn((16384, 2560), dtype=torch.float16),
        "h2048_8192x2048": torch.randn((8192, 2048), dtype=torch.float16),
    }
    for name, case in scatter_cases.items():
        verify_scatter_gather(
            name, case.to(device), hmx8, dist.group.WORLD, rank, world_size
        )

    if rank == 0:
        print()

    for tokens, hidden in [
        (256, 2560),
        (1024, 2560),
        (4096, 2560),
        (8192, 2560),
        (8192, 2048),
    ]:
        bench_scatter_gather(tokens, hidden, hmx8, dist.group.WORLD, rank, world_size)

    if rank == 0:
        print()

    for tokens, hidden in [
        (32, 2560),  # 160 KiB
        (64, 2560),  # 320 KiB
        (256, 2560),  # 1.25 MiB
        (1024, 2560),  # 5 MiB
        (4096, 2560),  # 20 MiB
        (8192, 2560),  # 40 MiB
        (8192, 5120),  # 80 MiB
    ]:
        bench_size(tokens, hidden, hmx8, dist.group.WORLD, rank, world_size)

    hmx8.unmap_peers()
    dist.barrier(group=gloo_group)
    hmx8.free_own()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
