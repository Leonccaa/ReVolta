#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone multi-GPU correctness, rank-parity, SQNR, and PCIe bandwidth
benchmark for SM70 H-MX8-CE vs PyTorch NCCL AllReduce.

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
