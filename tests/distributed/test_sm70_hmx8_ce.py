# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

# One block per rank, a ragged block count, a 10 MiB prefill chunk, and a
# payload one ragged piece longer than the 16 MiB kernel chunk.
_NUMELS = (256, 64 * 1001, 1024 * 5120, 64 * (131072 + 37))
# Gaussian payloads measure about 41 dB after the two quantizations of a TP4
# all-reduce, and about 12 dB less with 6 bits per element (H-MX6); an indexing
# or scaling error falls far below these floors.
_MIN_SQNR_DB = {8: 36.0, 6: 24.0}
# A 6-bit result above this was not quantized to 6 bits.
_MAX_SQNR_DB = {8: math.inf, 6: 36.0}


def _init_gloo(rank: int, world_size: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        init_method=rendezvous,
        timeout=timedelta(seconds=180),
    )


def _sqnr_db(actual: torch.Tensor, exact: torch.Tensor) -> float:
    noise = (actual.double() - exact).pow(2).sum().item()
    return 10 * math.log10(exact.pow(2).sum().item() / noise)


def _all_reduce_worker(rank: int, world_size: int, rendezvous: str) -> None:
    from vllm.distributed.device_communicators.sm70_hmx8_ce import (
        Sm70Hmx8CeCommunicator,
    )

    torch.accelerator.set_device_index(rank)
    _init_gloo(rank, world_size, rendezvous)
    device = torch.device("cuda", rank)
    comm = Sm70Hmx8CeCommunicator(
        dist.group.WORLD, device, rank, list(range(world_size)), min_bytes=0
    )
    floor, ceiling = _MIN_SQNR_DB[comm.bits], _MAX_SQNR_DB[comm.bits]
    try:
        for case, numel in enumerate(_NUMELS):
            torch.manual_seed(1000 * case + rank)
            x = torch.randn(numel, device=device).mul_(0.05 * (case + 1)).half()
            assert comm.should_use(x)
            inputs = [
                torch.empty(numel, dtype=torch.float16) for _ in range(world_size)
            ]
            dist.all_gather(inputs, x.cpu())
            exact = torch.stack(inputs).double().sum(0)

            out = comm.all_reduce(x)
            torch.accelerator.synchronize()
            outputs = [torch.empty_like(inputs[0]) for _ in range(world_size)]
            dist.all_gather(outputs, out.cpu())
            for other in outputs[1:]:
                assert torch.equal(
                    other.view(torch.int16), outputs[0].view(torch.int16)
                ), f"ranks disagree on {numel} elements"
            sqnr = _sqnr_db(outputs[0], exact)
            assert floor <= sqnr < ceiling, f"{sqnr:.1f} dB on {numel} elements"

        # Sequence-parallel prefill: reduce-scatter, then all-gather of the
        # result. The last shape is a full 8192-token chunk, which takes more
        # than one round.
        for rows in (32, 1024, 2048):
            torch.manual_seed(7000 + rows + rank)
            x = torch.randn(world_size * rows, 2560, device=device).mul_(0.1).half()
            assert comm.should_use_reduce_scatter(x, 0)
            inputs = [
                torch.empty(x.shape, dtype=torch.float16) for _ in range(world_size)
            ]
            dist.all_gather(inputs, x.cpu())
            exact = torch.stack(inputs).double().sum(0)

            reduced = comm.reduce_scatter(x)
            assert comm.should_use_all_gather(reduced, 0)
            gathered = comm.all_gather(reduced)
            torch.accelerator.synchronize()
            own = exact[rank * rows : (rank + 1) * rows]
            assert floor <= _sqnr_db(reduced.cpu(), own) < ceiling
            outputs = [torch.empty_like(inputs[0]) for _ in range(world_size)]
            dist.all_gather(outputs, gathered.cpu())
            for other in outputs[1:]:
                assert torch.equal(
                    other.view(torch.int16), outputs[0].view(torch.int16)
                ), f"ranks disagree on {rows} gathered rows"
            assert _sqnr_db(outputs[0], exact) >= floor

        flat = x.flatten()
        assert not comm.should_use(flat.float())
        assert not comm.should_use(flat[:-32])
        comm.min_bytes = 2 * flat.numel() + 1
        assert not comm.should_use(flat)
        dist.barrier()
    finally:
        comm.unmap_peers()
        dist.barrier()
        comm.free_own()
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("bits", [8, 6])
def test_all_reduce_is_bitwise_equal_across_ranks(
    tmp_path, monkeypatch, world_size, bits
):
    # The ranks' processes read it when they create the communicator.
    monkeypatch.setenv("VLLM_SM70_HMX8_CE_BITS", str(bits))
    if (
        torch.accelerator.device_count() < world_size
        or torch.cuda.get_device_capability() != (7, 0)
    ):
        pytest.skip(f"requires {world_size} V100 GPUs")
    if not all(
        torch.cuda.can_device_access_peer(i, j)
        for i in range(world_size)
        for j in range(world_size)
        if i != j
    ):
        pytest.skip("requires peer access between the GPUs")
    rendezvous = (tmp_path / "hmx8-ce-rendezvous").as_uri()
    mp.spawn(
        _all_reduce_worker, args=(world_size, rendezvous), nprocs=world_size, join=True
    )


def _second_group_worker(rank: int, rendezvous: str) -> None:
    from vllm.distributed.device_communicators import sm70_hmx8_ce

    _init_gloo(rank, 4, rendezvous)
    groups = [dist.new_group(ranks, backend="gloo") for ranks in ([0, 1], [2, 3])]
    sm70_hmx8_ce.current_platform = SimpleNamespace(
        device_id_to_physical_device_id=lambda index: index
    )
    order = sm70_hmx8_ce._pix_order(
        groups[rank // 2], rank % 2, 2, torch.device("cuda", rank)
    )
    assert order == [0, 1]
    dist.barrier()
    dist.destroy_process_group()


def test_rank_order_reaches_a_group_without_global_rank_zero(tmp_path):
    # The second TP group of a TP2 x PP2 run holds global ranks 2 and 3.
    rendezvous = (tmp_path / "hmx8-ce-groups").as_uri()
    mp.spawn(_second_group_worker, args=(rendezvous,), nprocs=4, join=True)


def test_rank_order_pairs_gpus_below_the_same_switch(monkeypatch):
    cuda = pytest.importorskip("vllm.platforms.cuda")
    from vllm.distributed.device_communicators import sm70_hmx8_ce

    pix = cuda.pynvml.NVML_TOPOLOGY_SINGLE
    pxb = cuda.pynvml.NVML_TOPOLOGY_MULTIPLE
    ids = [4, 5, 6, 7]

    def record(same_switch: set[tuple[int, int]]) -> None:
        monkeypatch.setattr(
            cuda,
            "_usage_topology_cache",
            {
                (a, b): {"level": pix if (a, b) in same_switch else pxb}
                for a in ids
                for b in ids
                if a < b
            },
        )

    record({(4, 6), (5, 7)})
    assert sm70_hmx8_ce._pair_same_switch(ids) == [0, 2, 1, 3]
    record({(4, 5), (6, 7)})
    assert sm70_hmx8_ce._pair_same_switch(ids) == [0, 1, 2, 3]
    # One switch for all four cards leaves no unambiguous partner.
    record({(a, b) for a in ids for b in ids if a < b})
    assert sm70_hmx8_ce._pair_same_switch(ids) == [0, 1, 2, 3]
