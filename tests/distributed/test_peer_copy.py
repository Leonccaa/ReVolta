# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the peer-copy collectives: host transport on the CPU, and CUDA
IPC transport when a GPU is present (every rank may share one GPU)."""

import functools
import mmap
import multiprocessing
import os
import tempfile
import time
from typing import Any

import numpy as np
import pytest
import torch
import torch.distributed as dist

from vllm.distributed.device_communicators.peer_copy import (
    PeerCopyCommunicator,
    PeerCopyError,
)
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port

mp = multiprocessing.get_context("spawn")
pytestmark = pytest.mark.skip_global_cleanup


def _payload(rank: int, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """What ``rank`` contributes; every rank can recompute every other's."""
    generator = torch.Generator().manual_seed(1000 + rank)
    if dtype.is_floating_point:
        return torch.randn(shape, generator=generator).to(dtype)
    return torch.randint(-1000, 1000, shape, generator=generator, dtype=dtype)


def _run(worker, world_size: int, **kwargs) -> None:
    port = get_open_port()
    processes = [
        mp.Process(target=_entry, args=(worker, rank, world_size, port, kwargs))
        for rank in range(world_size)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(120)
    assert [process.exitcode for process in processes] == [0] * world_size


def _entry(worker, rank: int, world_size: int, port: int, kwargs: dict) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    options = {"capacity_bytes": 1 << 20, "timeout_s": 30.0}
    options.update(kwargs)
    if options.pop("cuda", False):
        device = torch.device("cuda", rank % torch.accelerator.device_count())
        torch.accelerator.set_device_index(device.index)
        options["device"] = device
    python_path = options.pop("python_path", False)
    comm = PeerCopyCommunicator(dist.group.WORLD, unique_name="test", **options)
    if python_path:
        comm.native = False
    worker(comm)


def _expected_sum(
    comm: PeerCopyCommunicator, inputs: list[torch.Tensor]
) -> torch.Tensor:
    """The sum in the order the collective adds: in pairs with four ranks
    when the inputs reach the pairwise threshold, else in rank order."""
    pairwise = 0 <= comm.pairwise_min_bytes <= inputs[0].nbytes
    if pairwise and comm.world_size == 4:
        return (inputs[0] + inputs[1]) + (inputs[2] + inputs[3])
    total = inputs[0].clone()
    for other in inputs[1:]:
        total += other
    return total


def _collectives_worker(comm: PeerCopyCommunicator) -> None:
    world = comm.world_size
    device = comm.device
    if comm._side_streams:
        # The copy streams are the communicator's own, never one of the
        # pool streams the rest of the process gets.
        pool = {torch.cuda.Stream(device).cuda_stream for _ in range(64)}
        assert pool.isdisjoint(comm._side_stream_handles)
        assert len(set(comm._side_stream_handles)) == world - 2

    def run(op, *args, **kwargs) -> torch.Tensor:
        moved = [
            arg.to(device) if isinstance(arg, torch.Tensor) else arg for arg in args
        ]
        return op(*moved, **kwargs).cpu()

    for dtype in (torch.float16, torch.float32, torch.int32):
        # 7 elements leaves some ranks an uneven share. With the small
        # capacity (64, 33) takes several rounds.
        for shape in ((7,), (3, 5), (64, 33)):
            inputs = [_payload(rank, shape, dtype) for rank in range(world)]
            expected = _expected_sum(comm, inputs)
            got = run(comm.all_reduce, inputs[comm.rank].clone())
            assert got.shape == expected.shape
            assert torch.equal(got, expected)

        for dim in (0, 1, -1):
            inputs = [_payload(rank, (40, 6), dtype) for rank in range(world)]
            got = run(comm.all_gather, inputs[comm.rank], dim=dim)
            assert torch.equal(got, torch.cat(inputs, dim=dim))

        part = 150
        sends = [_payload(rank, (world * part,), dtype) for rank in range(world)]
        recv = torch.empty_like(sends[comm.rank], device=device)
        comm.all_to_all(recv, sends[comm.rank].to(device))
        recv = recv.cpu()
        mine = slice(comm.rank * part, (comm.rank + 1) * part)
        assert torch.equal(recv, torch.cat([send[mine] for send in sends]))

        for dim in (0, 1, 2):
            inputs = [
                _payload(rank, (world * 3, world * 5, world * 2), dtype)
                for rank in range(world)
            ]
            total = _expected_sum(comm, inputs)
            got = run(comm.reduce_scatter, inputs[comm.rank], dim=dim)
            assert torch.equal(got, total.chunk(world, dim=dim)[comm.rank])

        _out_versions(comm, dtype)

    a = _payload(comm.rank, (9, 9), torch.float32)
    b = _payload(comm.rank + 50, (9, 9), torch.float32)
    expected = sum(
        _payload(rank, (9, 9), torch.float32)
        + _payload(rank + 50, (9, 9), torch.float32)
        for rank in range(world)
    )
    assert torch.allclose(run(comm.all_reduce_sum2, a, b), expected)

    # Turned off and on again between collectives: the same results, and the
    # same copy streams afterwards.
    handles = list(comm._side_stream_handles)
    inputs = [_payload(rank, (64, 33), torch.float16) for rank in range(world)]
    expected = _expected_sum(comm, inputs)
    for on in (False, True):
        comm.set_concurrent(on)
        assert comm._side_stream_handles == (handles if on else [])
        assert torch.equal(run(comm.all_reduce, inputs[comm.rank].clone()), expected)
        got = run(comm.all_gather, inputs[comm.rank], dim=0)
        assert torch.equal(got, torch.cat(inputs, dim=0))

    for value in (3, 0, 7):
        assert comm.agree_max(value + comm.rank) == value + world - 1
    comm.destroy()


def _out_versions(comm: PeerCopyCommunicator, dtype: torch.dtype) -> None:
    """Each ``*_out`` writes the functional result bitwise into the given
    tensor: in place when only sizes 1 come before ``dim``, else by copy."""
    world, rank, device = comm.world_size, comm.rank, comm.device

    def check(write, x: torch.Tensor, expected: torch.Tensor, *dim: int) -> None:
        out = torch.empty_like(expected)
        write(x, out, *dim)
        assert torch.equal(out, expected)

    x = _payload(rank, (64, 33), dtype).to(device)
    check(comm.all_reduce_out, x, comm.all_reduce(x))
    for shape, dim in (((40, 6), 0), ((1, 40, 6), 1), ((40, 6), 1)):
        x = _payload(rank, shape, dtype).to(device)
        check(comm.all_gather_out, x, comm.all_gather(x, dim), dim)
    for shape, dim in (
        ((world * 3, world * 5), 0),
        ((1, world * 3, 5), 1),
        ((3, world * 5, 2), 1),
    ):
        x = _payload(rank, shape, dtype).to(device)
        check(comm.reduce_scatter_out, x, comm.reduce_scatter(x, dim), dim)
        # With the pairwise exchange's scratch given (used where in place).
        work = torch.empty(x.shape, dtype=dtype, device=device)
        check(
            functools.partial(comm.reduce_scatter_out, work=work),
            x,
            comm.reduce_scatter(x, dim),
            dim,
        )


@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize(
    ("one_step_bytes", "pairwise_min_bytes"), [(0, None), (1 << 30, None), (0, 0)]
)
@pytest.mark.parametrize("capacity_bytes", [256, 1 << 20])
def test_collectives_match_direct_computation(
    world_size, one_step_bytes, pairwise_min_bytes, capacity_bytes
):
    _run(
        _collectives_worker,
        world_size,
        one_step_bytes=one_step_bytes,
        pairwise_min_bytes=pairwise_min_bytes,
        capacity_bytes=capacity_bytes,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize(
    ("one_step_bytes", "pairwise_min_bytes", "concurrent_min_bytes"),
    [(0, None, None), (0, None, 0), (1 << 30, None, 0), (0, 0, 0)],
)
def test_collectives_on_cuda(one_step_bytes, pairwise_min_bytes, concurrent_min_bytes):
    _run(
        _collectives_worker,
        4,
        cuda=True,
        one_step_bytes=one_step_bytes,
        pairwise_min_bytes=pairwise_min_bytes,
        concurrent_min_bytes=concurrent_min_bytes,
        capacity_bytes=256,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("python_path", [False, True])
@pytest.mark.parametrize(
    ("one_step_bytes", "pairwise_min_bytes"), [(0, None), (1 << 30, None), (0, 0)]
)
def test_collectives_on_cuda_host_staging(
    world_size, python_path, one_step_bytes, pairwise_min_bytes
):
    # Slots in registered host memory: no rank maps another GPU's memory.
    _run(
        _host_staging_worker,
        world_size,
        cuda=True,
        staging="host",
        python_path=python_path,
        one_step_bytes=one_step_bytes,
        pairwise_min_bytes=pairwise_min_bytes,
        capacity_bytes=256,
    )


def _host_staging_worker(comm: PeerCopyCommunicator) -> None:
    assert comm.host_staging and not comm._device_pointers
    assert all(t.device == comm.device for t in comm._staging)
    _collectives_worker(comm)
    comm.destroy()
    assert not comm._registered


def _snr_db(got: torch.Tensor, exact: torch.Tensor) -> float:
    exact = exact.double()
    noise = (got.double() - exact).pow(2).sum().clamp_min(1e-30)
    return float(10 * torch.log10(exact.pow(2).sum() / noise))


def _same_on_every_rank(comm: PeerCopyCommunicator, tensor: torch.Tensor) -> bool:
    """Whether every rank holds the bits of ``tensor`` (float16)."""
    bits = tensor.cpu().contiguous().view(-1).view(torch.int16).to(torch.int64)
    weights = torch.arange(bits.numel(), dtype=torch.int64) % 8191 + 1
    digest = int((bits * weights).sum())
    return comm.agree_max(digest) == digest == -comm.agree_max(-digest)


def _hmx8_worker(comm: PeerCopyCommunicator) -> None:
    """float16 parts of whole 64-element blocks cross the link as H-MX8
    packets: close to the exact result, not equal to it, and the gathered
    and reduced tensors are the same bits on every rank."""
    world, rank, device = comm.world_size, comm.rank, comm.device
    assert comm.native and comm.hmx8_min_bytes == 0
    # 6 bits an element (H-MX6) is about 12 dB noisier than 8.
    close, reduced_close = (23, 20) if comm.hmx8_bits == 6 else (35, 30)
    # 6 bits are about 12 dB noisier than 8: a 6-bit result that stays above
    # this did not take the 6-bit kernels.
    too_close = 38 if comm.hmx8_bits == 6 else float("inf")
    # With the small capacity the second shape takes several rounds a row.
    for rows, width in ((4, 256), (52, 320)):
        shape = (world * rows, width)
        inputs = [_payload(r, shape, torch.float16) for r in range(world)]
        exact = sum(x.double() for x in inputs)
        x = inputs[rank].to(device)

        share = exact.chunk(world, dim=0)[rank]
        got = comm.reduce_scatter(x, dim=0)
        assert got.shape == share.shape and got.dtype == torch.float16
        assert not torch.equal(got.cpu().double(), share)
        assert close < _snr_db(got.cpu(), share) < too_close
        out = torch.empty_like(got)
        comm.reduce_scatter_out(x, out, 0)
        assert torch.equal(out, got)
        # Along another dim: the same parts, moved.
        moved = comm.reduce_scatter(x.t().contiguous(), dim=1)
        assert torch.equal(moved, got.t())

        gathered = comm.all_gather(x, dim=0)
        every = torch.cat(inputs, dim=0)
        assert gathered.shape == every.shape
        assert not torch.equal(gathered.cpu(), every)
        assert close < _snr_db(gathered.cpu(), every) < too_close
        assert _same_on_every_rank(comm, gathered)
        out = torch.empty_like(gathered)
        comm.all_gather_out(x, out, 0)
        assert torch.equal(out, gathered)

        reduced = comm.all_reduce(x)
        assert reduced.shape == x.shape
        assert not torch.equal(reduced.cpu().double(), exact)
        assert _snr_db(reduced.cpu(), exact) > reduced_close
        assert _same_on_every_rank(comm, reduced)
        out = torch.empty_like(reduced)
        comm.all_reduce_out(x, out)
        assert torch.equal(out, reduced)

    # A strided view is packed from a contiguous copy of it, not from the
    # memory it spans.
    wide = [_payload(r, (world * 4, 512), torch.float16) for r in range(world)]
    strided = wide[rank].to(device)[:, ::2]
    assert not strided.is_contiguous()
    exact = sum(x[:, ::2].double() for x in wide)
    reduced = comm.all_reduce(strided)
    assert torch.equal(reduced, comm.all_reduce(strided.contiguous()))
    assert not torch.equal(reduced.cpu().double(), exact)
    assert _snr_db(reduced.cpu(), exact) > reduced_close
    gathered = comm.all_gather(strided, dim=0)
    assert torch.equal(gathered, comm.all_gather(strided.contiguous(), dim=0))
    assert _snr_db(gathered.cpu(), torch.cat([x[:, ::2] for x in wide])) > close

    # Everything else stays exact: other dtypes, and parts that are not
    # whole blocks.
    for dtype, shape in (
        (torch.float32, (world * 4, 256)),
        (torch.int32, (world * 4, 256)),
        (torch.float16, (world * 4, 33)),
    ):
        inputs = [_payload(r, shape, dtype) for r in range(world)]
        total = _expected_sum(comm, inputs)
        x = inputs[rank].to(device)
        assert torch.equal(comm.all_reduce(x.clone()).cpu(), total)
        got = comm.reduce_scatter(x, dim=0).cpu()
        assert torch.equal(got, total.chunk(world, dim=0)[rank])
        assert torch.equal(comm.all_gather(x, dim=0).cpu(), torch.cat(inputs, dim=0))
    comm.destroy()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("capacity_bytes", [8192, 1 << 20])
@pytest.mark.parametrize("bits", [8, 6])
def test_hmx8_packets_on_cuda(world_size, capacity_bytes, bits):
    _run(
        _hmx8_worker,
        world_size,
        cuda=True,
        one_step_bytes=0,
        pairwise_min_bytes=0,
        hmx8_min_bytes=0,
        hmx8_bits=bits,
        capacity_bytes=capacity_bytes,
    )


def _hmx8_threshold_worker(comm: PeerCopyCommunicator) -> None:
    """Below ``hmx8_min_bytes`` (the whole tensor) the result is exact."""
    world, rank, device = comm.world_size, comm.rank, comm.device
    for rows, packed in ((world * 32, False), (world * 64, True)):
        # 2 KiB a row: 256 KiB and 512 KiB with four ranks.
        inputs = [_payload(r, (rows, 1024), torch.float16) for r in range(world)]
        total = _expected_sum(comm, inputs)
        x = inputs[rank].to(device)
        got = comm.reduce_scatter(x, dim=0).cpu()
        assert torch.equal(got, total.chunk(world, dim=0)[rank]) != packed
        part = x[: rows // world]
        gathered = comm.all_gather(part, dim=0).cpu()
        exact = torch.cat([i[: rows // world] for i in inputs], dim=0)
        assert torch.equal(gathered, exact) != packed
        assert torch.equal(comm.all_reduce(x.clone()).cpu(), total) != packed
    comm.destroy()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_hmx8_packets_start_at_the_threshold():
    _run(
        _hmx8_threshold_worker,
        4,
        cuda=True,
        one_step_bytes=0,
        pairwise_min_bytes=0,
        hmx8_min_bytes=512 << 10,
    )


def _hmx8_host_worker(comm: PeerCopyCommunicator) -> None:
    assert comm.hmx8_min_bytes == -1
    world = comm.world_size
    inputs = [_payload(r, (world * 4, 256), torch.float16) for r in range(world)]
    got = comm.all_reduce(inputs[comm.rank].to(comm.device))
    assert torch.equal(got.cpu(), _expected_sum(comm, inputs))


def test_hmx8_packets_need_cuda():
    # Host transport has no packets: the option is dropped, results are exact.
    _run(_hmx8_host_worker, 2, hmx8_min_bytes=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("world_size", [2, 4])
def test_hmx8_packets_leave_host_staging_exact(world_size):
    # Host-mapped slots keep the exact copies, also above the threshold.
    _run(
        _hmx8_host_worker,
        world_size,
        cuda=True,
        staging="host",
        one_step_bytes=0,
        pairwise_min_bytes=0,
        hmx8_min_bytes=0,
        capacity_bytes=8192,
    )


def _timeout_worker(comm: PeerCopyCommunicator) -> None:
    assert torch.equal(comm.all_reduce(torch.ones(4)), torch.full((4,), 2.0))
    if comm.rank == 0:
        # Rank 1 never joins this round.
        with pytest.raises(PeerCopyError, match="timed out"):
            comm.all_reduce(torch.ones(4))
    else:
        # Rank 0's timeout aborts the group for everyone.
        deadline = time.monotonic() + 30.0
        while not comm.aborted and time.monotonic() < deadline:
            time.sleep(0.01)
    with pytest.raises(PeerCopyError, match="aborted"):
        comm.all_reduce(torch.ones(4))


def test_timeout_aborts_every_rank():
    _run(_timeout_worker, 2, timeout_s=1.0)


def _abort_worker(comm: PeerCopyCommunicator) -> None:
    if comm.rank == 1:
        time.sleep(0.5)  # rank 0 is asleep in the round by then
        comm.abort()
        return
    # Rank 1 aborts instead of joining; the long timeout must not be reached.
    with pytest.raises(PeerCopyError, match="aborted"):
        comm.all_gather(torch.ones(4))


def test_abort_releases_waiting_peers():
    _run(_abort_worker, 2, timeout_s=100.0)


@pytest.mark.skipif(os.uname().machine != "x86_64", reason="mbind number is x86_64")
def test_prefer_nodes_sets_the_file_placement() -> None:
    # Set through a temporary mapping, the placement stays with the file. It
    # covers the region's whole pages only.
    from vllm.distributed.device_communicators.peer_copy import _prefer_nodes

    page = mmap.PAGESIZE
    fd, path = tempfile.mkstemp(dir="/dev/shm")
    try:
        os.ftruncate(fd, 3 * page)
        _prefer_nodes(fd, 3 * page, [(page - 1, 2 * page + 1, 0)])
        maps = [mmap.mmap(fd, page, offset=i * page) for i in range(3)]
    finally:
        os.close(fd)
        os.unlink(path)
    starts = [np.frombuffer(m, dtype=np.uint8).ctypes.data for m in maps]
    with open("/proc/self/numa_maps") as numa_maps:
        policy = {int(line.split()[0], 16): line.split()[1] for line in numa_maps}
    for mapping in maps:
        mapping.close()
    assert [policy[start] for start in starts] == ["default", "prefer:0", "prefer:0"]


def _setup_fault_entry(rank: int, world_size: int, port: int, fault: str) -> None:
    """One rank cannot set up the shared file: every rank must fail at once
    with the reason, not wait for that rank in a collective."""
    import errno

    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise OSError(errno.ENOSPC, "No space left on device")

    if fault == "fallocate" and rank == 0:
        os.posix_fallocate = fail
    elif fault == "mkstemp" and rank == 0:
        tempfile.mkstemp = fail
    elif fault == "open" and rank == 1:
        os.open = fail
    expected = "could not be mapped" if fault == "open" else "--shm-size"
    try:
        PeerCopyCommunicator(dist.group.WORLD, capacity_bytes=1 << 20)
    except RuntimeError as error:
        assert expected in str(error) and "No space left" in str(error), error
    else:
        raise AssertionError(f"a failed {fault} went unnoticed")


@pytest.mark.parametrize("fault", ["fallocate", "mkstemp", "open"])
def test_setup_failure_fails_every_rank(fault):
    port = get_open_port()
    processes = [
        mp.Process(target=_setup_fault_entry, args=(rank, 2, port, fault))
        for rank in range(2)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(60)
    assert [process.exitcode for process in processes] == [0, 0]


def _group_coordinator_worker(rank: int, world_size: int, port: int) -> None:
    from vllm.distributed.parallel_state import GroupCoordinator

    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    group = GroupCoordinator(
        group_ranks=[list(range(world_size))],
        local_rank=rank,
        torch_distributed_backend="gloo",
        use_device_communicator=True,
        group_name="lane_test",
        peer_copy={"capacity_bytes": 1 << 20},
    )
    assert isinstance(group.device_communicator, PeerCopyCommunicator)

    ones = torch.ones(3, 4)
    assert torch.equal(group.all_reduce(ones), ones * world_size)
    assert torch.equal(group.all_reduce_sum2(ones, ones), ones * 2 * world_size)
    assert group.all_gather(ones, dim=0).shape == (3 * world_size, 4)
    send = torch.arange(world_size * 2, dtype=torch.int32) + 100 * rank
    recv = torch.empty_like(send).view(world_size, 2)
    group.all_to_all(recv, send.view(world_size, 2))
    expected = torch.arange(rank * 2, rank * 2 + 2, dtype=torch.int32)
    for source in range(world_size):
        assert torch.equal(recv[source], expected + 100 * source)

    # No torch device group exists, so nothing can fall back to the world
    # group: neither the coordinator's own calls nor the communicator's.
    with pytest.raises(ValueError, match="_NoDeviceGroup"):
        group.broadcast(ones)
    with pytest.raises(ValueError, match="_NoDeviceGroup"):
        group.device_communicator.broadcast(ones)
    group.destroy()


@pytest.mark.skipif(
    current_platform.is_cuda_alike() and current_platform.device_count() < 2,
    reason="rank 1 needs a second GPU on a CUDA platform",
)
def test_group_coordinator_uses_peer_copy_only():
    port = get_open_port()
    processes = [
        mp.Process(target=_group_coordinator_worker, args=(rank, 2, port))
        for rank in range(2)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(120)
    assert [process.exitcode for process in processes] == [0, 0]


def test_refuses_graph_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    # The check comes first: no group is needed to reach it.
    group: Any = None
    x = torch.ones(4)
    calls = [
        lambda: PeerCopyCommunicator.all_reduce(group, x),
        lambda: PeerCopyCommunicator.all_gather(group, x),
        lambda: PeerCopyCommunicator.reduce_scatter(group, x),
        lambda: PeerCopyCommunicator.all_to_all(group, x, x),
        lambda: PeerCopyCommunicator.all_reduce_out(group, x, x),
        lambda: PeerCopyCommunicator.all_gather_out(group, x, x, 0),
        lambda: PeerCopyCommunicator.reduce_scatter_out(group, x, x, 0),
    ]
    for call in calls:
        with pytest.raises(RuntimeError, match="splitting op"):
            call()


def test_collective_ops_are_registered() -> None:
    from vllm.distributed.parallel_state import COLLECTIVE_OPS

    for name in COLLECTIVE_OPS:
        namespace, op = name.split("::")
        assert hasattr(getattr(torch.ops, namespace), op), name
