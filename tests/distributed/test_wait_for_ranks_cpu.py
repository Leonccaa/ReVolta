# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded rank waits: real Gloo groups in spawned CPU processes."""

import multiprocessing
import queue
import time

import pytest

from vllm.utils.network_utils import get_open_port

WORLD = 3
TIMEOUT_S = 1.0


def _rank(rank, port, absent, results, release):
    import torch.distributed as dist

    from vllm.distributed.utils import wait_for_ranks

    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=WORLD,
    )
    group = dist.new_group(list(range(WORLD)), backend="gloo")
    first = wait_for_ranks(group, "test", 30.0)
    if rank == absent:
        # Alive but elsewhere, like a rank stuck in its own teardown. Rank 0
        # also hosts the store, which must outlive the others' waits.
        results.put((rank, first, None, None))
        release.wait(30)
        return
    start = time.monotonic()
    missing = wait_for_ranks(group, "test", TIMEOUT_S)
    results.put((rank, first, missing, time.monotonic() - start))


@pytest.mark.parametrize("absent", [0, 2])
def test_every_rank_names_the_absent_one_within_the_timeout(absent):
    context = multiprocessing.get_context("spawn")
    results = context.Queue()
    release = context.Event()
    port = get_open_port()
    procs = [
        context.Process(target=_rank, args=(r, port, absent, results, release))
        for r in range(WORLD)
    ]
    for proc in procs:
        proc.start()
    try:
        reports = {}
        for _ in range(WORLD):
            rank, first, missing, elapsed = results.get(timeout=60)
            reports[rank] = (first, missing, elapsed)
    except queue.Empty:
        pytest.fail(f"ranks reported: {sorted(reports)}")
    finally:
        release.set()
        for proc in procs:
            proc.join(30)
            if proc.is_alive():
                proc.kill()
    assert all(first == [] for first, _, _ in reports.values())
    for rank, (_, missing, elapsed) in reports.items():
        if rank != absent:
            assert missing == [absent]
            assert elapsed < TIMEOUT_S + 2.0


def test_stateless_group_falls_back():
    from vllm.distributed.utils import wait_for_ranks

    assert wait_for_ranks("not.registered", "test", TIMEOUT_S) is None


def test_peer_banks_barrier_names_missing_ranks(monkeypatch):
    from vllm.distributed.device_communicators import cuda_communicator as cc

    calls = []

    def wait(group, name, timeout):
        calls.append((group, name, timeout))
        return [0]

    monkeypatch.setattr(cc, "wait_for_ranks", wait)
    monkeypatch.setenv("VLLM_SHUTDOWN_BARRIER_TIMEOUT_S", "7")
    comm = cc.CudaCommunicator.__new__(cc.CudaCommunicator)
    comm.cpu_group = "tp.gloo"
    comm.unique_name = "tp:0"
    comm.ranks = [4, 5, 6, 7]
    with pytest.raises(RuntimeError, match=r"tp:0 ranks \[0\] \(global \[4\]\)"):
        comm._peer_banks_barrier()
    assert calls == [("tp.gloo", "peer_banks", 7.0)]


def test_lane_setup_fails_on_missing_ranks(monkeypatch):
    from vllm.distributed import utils
    from vllm.v1.lane import prefill

    monkeypatch.setattr(utils, "wait_for_ranks", lambda group, name, timeout: [3])
    group = type("Group", (), {"cpu_group": "world.gloo"})()
    with pytest.raises(RuntimeError, match=r"ranks \[3\] did not reach it"):
        prefill._wait_for_ranks(group)
