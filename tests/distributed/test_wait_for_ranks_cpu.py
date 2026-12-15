# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded rank meetings: real Gloo groups in spawned CPU processes."""

import multiprocessing
import queue
import time

import pytest

from vllm.utils.network_utils import get_open_port

TIMEOUT_S = 1.0


def _init(rank, world, port):
    import torch.distributed as dist

    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world
    )
    return dist.new_group(list(range(world)), backend="gloo")


def _absent_rank(rank, port, absent, results, release):
    from vllm.distributed.utils import wait_for_ranks

    group = _init(rank, 3, port)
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


def _late_rank(rank, port, results, release):
    import torch.distributed as dist

    from vllm.distributed import parallel_state
    from vllm.v1.lane import prefill

    group = _init(rank, 2, port)
    calls = []
    parallel_state.get_world_group = lambda: type(
        "World", (), {"cpu_group": group, "world_size": 2}
    )()
    dist.all_reduce = lambda *args, **kwargs: calls.append("all_reduce")
    prefill.LANE_SETUP_WAIT_S = TIMEOUT_S
    if rank == 0:
        # Arrives only after rank 1 gave up.
        release.wait(30)
    try:
        prefill._max_rank(1)
        error = None
    except RuntimeError as e:
        error = str(e)
    results.put((rank, error, calls))
    if rank == 0:
        return
    release.wait(30)


def _peer_release_rank(rank, port, results, release):
    from vllm.distributed import shutdown

    group_a = _init(rank, 2, port)
    import torch.distributed as dist

    group_b = dist.new_group([0, 1], backend="gloo")
    if rank == 1:
        # Stuck elsewhere; keeps its store client alive.
        release.wait(30)
        return
    shutdown.PEER_RELEASE_WAIT_S = TIMEOUT_S
    times = []
    for group in (group_a, group_b):
        start = time.monotonic()
        with pytest.raises(RuntimeError, match=r"ranks \[1\]"):
            shutdown.wait_for_peer_release(group, "tp:0", [4, 5])
        times.append(time.monotonic() - start)
    results.put((rank, times))


def _run(target, world, extra, collect, release_after=None):
    context = multiprocessing.get_context("spawn")
    results = context.Queue()
    release = context.Event()
    port = get_open_port()
    procs = [
        context.Process(target=target, args=(r, port, *extra, results, release))
        for r in range(world)
    ]
    for proc in procs:
        proc.start()
    reports = {}
    try:
        for _ in range(collect):
            report = results.get(timeout=60)
            reports[report[0]] = report[1:]
            if release_after is not None and report[0] == release_after:
                release.set()
    except queue.Empty:
        pytest.fail(f"ranks reported: {sorted(reports)}")
    finally:
        release.set()
        for proc in procs:
            proc.join(30)
            if proc.is_alive():
                proc.kill()
    return reports


@pytest.mark.parametrize("absent", [0, 2])
def test_every_rank_names_the_absent_one_within_the_timeout(absent):
    reports = _run(_absent_rank, 3, (absent,), 3)
    assert all(first == [] for first, _, _ in reports.values())
    present = {r: report for r, report in reports.items() if r != absent}
    # One shared decision: a present rank that was slow to arrive on a loaded
    # host may be named too, but every rank reports the same list.
    decisions = {tuple(missing) for _, missing, _ in present.values()}
    assert len(decisions) == 1
    assert absent in decisions.pop()
    assert all(elapsed < TIMEOUT_S + 2.0 for _, _, elapsed in present.values())


def test_a_rank_arriving_after_the_timeout_fails_too():
    # Rank 1 gives up on rank 0; rank 0 then arrives and sees every arrival
    # key, but must take the recorded failure instead of entering the
    # all-reduce alone.
    reports = _run(_late_rank, 2, (), 2, release_after=1)
    for rank in (0, 1):
        error, calls = reports[rank]
        assert error is not None and "ranks [0] did not reach it" in error
        assert calls == []


def test_later_peer_releases_only_check_after_a_timeout():
    (times,) = _run(_peer_release_rank, 2, (), 1)[0]
    assert TIMEOUT_S <= times[0] < TIMEOUT_S + 2.0
    assert times[1] < 0.5


def test_peer_release_names_missing_ranks(monkeypatch):
    from vllm.distributed import shutdown, utils

    calls = []

    def wait(group, name, timeout):
        calls.append((group, name, timeout))
        return [0]

    monkeypatch.setattr(utils, "wait_for_ranks", wait)
    monkeypatch.setattr(shutdown, "_peer_release_timed_out", False)
    with pytest.raises(
        RuntimeError, match=r"tp:0 ranks \[0\] \(global \[4\]\).*this rank keeps"
    ):
        shutdown.wait_for_peer_release("tp.gloo", "tp:0", [4, 5, 6, 7])
    with pytest.raises(RuntimeError):
        shutdown.wait_for_peer_release("dcp.gloo", "dcp:0", [4, 6])
    assert calls == [
        ("tp.gloo", "peer_release", shutdown.PEER_RELEASE_WAIT_S),
        ("dcp.gloo", "peer_release", 0.001),
    ]


def test_lane_setup_waits_for_the_cpu_timeout_or_its_default(monkeypatch):
    from datetime import timedelta

    from vllm.distributed import utils
    from vllm.v1.lane import prefill

    timeouts = []

    def wait(group, name, timeout):
        timeouts.append(timeout)
        return [3]

    monkeypatch.setattr(utils, "wait_for_ranks", wait)
    group = type("Group", (), {"cpu_group": "world.gloo"})()
    for configured in (None, timedelta(seconds=90)):
        monkeypatch.setattr(
            utils, "get_cpu_distributed_timeout_or_none", lambda c=configured: c
        )
        with pytest.raises(RuntimeError, match=r"ranks \[3\] did not reach it"):
            prefill._wait_for_ranks(group)
    assert timeouts == [prefill.LANE_SETUP_WAIT_S, 90.0]
