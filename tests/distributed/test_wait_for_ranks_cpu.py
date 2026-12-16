# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded rank meetings: real Gloo groups in spawned CPU processes."""

import multiprocessing
import queue
import time
from types import SimpleNamespace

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
    if rank == 0:
        # Arrives only after rank 1 gave up.
        release.wait(30)
    try:
        prefill._max_rank(
            1,
            SimpleNamespace(
                parallel_config=SimpleNamespace(
                    cpu_distributed_timeout_seconds=TIMEOUT_S
                )
            ),
        )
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
    for group, waited in ((group_a, "did not finish"), (group_b, "not waited for")):
        start = time.monotonic()
        with pytest.raises(
            RuntimeError, match=rf"tp:0 ranks \[1\] \(global \[5\]\) {waited}"
        ):
            shutdown.wait_for_peer_release(group, "tp:0", [4, 5])
        times.append(time.monotonic() - start)
    results.put((rank, times))


def _store_rank(rank, port, stuck, teardown_s, results, release):
    import torch.distributed as dist
    from torch.distributed import DistNetworkError
    from torch.distributed.distributed_c10d import _world

    from vllm.distributed import shutdown

    _init(rank, 4, port)
    pairs = [
        dist.new_group([0, 1], backend="gloo"),
        dist.new_group([2, 3], backend="gloo"),
    ]
    shutdown.PEER_RELEASE_WAIT_S = (
        5.0 if stuck is None and not teardown_s else TIMEOUT_S
    )
    if rank == stuck:
        # Stuck elsewhere until rank 0 gave up and exited: wait until the
        # store it hosted is gone.
        release.wait(30)
        store = _world.pg_map[dist.group.WORLD][1]
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            try:
                store.check(["peer_release_done/0"])
            except DistNetworkError:
                break
            time.sleep(0.05)
    elif rank >= 2 and stuck is None and not teardown_s:
        # The second pair releases after rank 0 is done with its own pair.
        time.sleep(0.5)
    errors = []
    for action in (
        lambda: shutdown.wait_for_peer_release(
            pairs[rank // 2], "dcp", [[0, 1], [2, 3]][rank // 2]
        ),
        shutdown.mark_peer_release_done,
        # The rest of a rank's teardown (torch groups), slow on ranks 1-3.
        lambda: time.sleep(teardown_s if rank else 0),
        shutdown.release_peer_store,
    ):
        try:
            action()
        except Exception as e:
            cause = e.__cause__
            errors.append(
                f"{type(e).__name__}: {e}"
                + (f" <- {type(cause).__name__}" if cause is not None else "")
            )
    results.put((rank, errors, shutdown._peer_release_used))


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


def test_rank_0_keeps_the_store_until_every_pair_released():
    # Rank 0 hosts the store; ranks 2 and 3 still meet after rank 0 finished
    # its own pair.
    reports = _run(_store_rank, 4, (None, 0), 4)
    assert reports == {rank: ([], False) for rank in range(4)}


def test_rank_0_does_not_wait_for_teardown_after_the_last_meeting():
    # Every meeting succeeds; the other ranks' later teardown outlasts the
    # wait. They told rank 0 after their last meeting, so it reports nothing.
    reports = _run(_store_rank, 4, (None, 2 * TIMEOUT_S), 4)
    assert reports == {rank: ([], False) for rank in range(4)}


def test_a_rank_released_after_rank_0_exited_keeps_its_memory():
    reports = _run(_store_rank, 4, (2, 0), 4, release_after=0)
    errors, _ = reports[0]
    assert len(errors) == 1 and errors[0].startswith("RuntimeError: Global ranks [")
    assert "2" in errors[0].split("[")[1].split("]")[0]
    assert reports[1] == ([], False)
    errors, _ = reports[3]
    assert errors == [
        "RuntimeError: dcp ranks [0] (global [2]) did not finish unmapping within "
        "1 s; this rank keeps its peer-mapped memory until exit"
    ]
    # Rank 2 meets only after rank 0 exited: the store is gone.
    errors, _ = reports[2]
    assert errors == [
        "RuntimeError: dcp: lost the store hosted by global rank 0 (rank 0 may "
        "have exited); this rank keeps its peer-mapped memory until exit "
        "<- DistNetworkError"
    ]


def test_lane_setup_waits_for_the_timeout_of_the_config_given_to_create(
    monkeypatch,
):
    # Workers create the lane outside the global config context, so the wait
    # must come from the config passed in.
    import torch

    from vllm.distributed import parallel_state, utils
    from vllm.v1.lane import prefill

    timeouts = []

    def wait(group, name, timeout):
        timeouts.append(timeout)
        return []

    monkeypatch.setattr(utils, "wait_for_ranks", wait)
    monkeypatch.setattr(
        parallel_state,
        "get_world_group",
        lambda: SimpleNamespace(cpu_group="world.gloo", world_size=1),
    )
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **k: None)
    monkeypatch.setattr(prefill, "lane_unsupported_reason", lambda config: "test")
    main = SimpleNamespace(speculator=None, model=None, device="cpu")
    for configured in (None, 90):
        vllm_config = SimpleNamespace(
            prefill_lane_config=SimpleNamespace(
                enabled=True,
                enabled_by_default=True,
                comm_backend="nccl",
                peer_copy_staging="device",
            ),
            parallel_config=SimpleNamespace(cpu_distributed_timeout_seconds=configured),
            kernel_config=SimpleNamespace(sm70_hcx_active=False),
        )
        assert prefill.PrefillLane.create(main, vllm_config) is None
    assert timeouts == [prefill.LANE_SETUP_WAIT_S, 90.0]


def test_peer_copy_destroy_does_not_close_twice_after_a_failed_wait(monkeypatch):
    import sys
    import types

    import torch

    from vllm import _custom_ops as ops
    from vllm.distributed import shutdown
    from vllm.distributed.device_communicators.peer_copy import PeerCopyCommunicator

    bindings = types.ModuleType("cuda.bindings")
    bindings.runtime = types.SimpleNamespace(cudaStreamDestroy=lambda stream: None)  # type: ignore[attr-defined]
    cuda = types.ModuleType("cuda")
    cuda.bindings = bindings  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cuda", cuda)
    monkeypatch.setitem(sys.modules, "cuda.bindings", bindings)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda device=None: None)
    calls = []
    monkeypatch.setattr(
        ops, "sm70_ring_close_mem_handle", lambda p: calls.append(("close", p))
    )
    monkeypatch.setattr(ops, "free_shared_buffer", lambda p: calls.append(("free", p)))

    def wait(group, label, ranks):
        calls.append(("wait", label))
        raise RuntimeError("rank 1 missing")

    monkeypatch.setattr(shutdown, "wait_for_peer_release", wait)
    comm = object.__new__(PeerCopyCommunicator)
    comm.__dict__.update(
        device="cpu",
        native=False,
        rank=0,
        ranks=[0, 1],
        cpu_group="tp_lane.gloo",
        unique_name="tp_lane:0",
        _registered=0,
        _device_pointers=[100, 200],
        _staging=[],
        _copy_streams=[],
        _side_streams=[],
        _side_stream_handles=[],
    )
    with pytest.raises(RuntimeError, match="rank 1 missing"):
        comm.destroy()
    # The retry from destroy_model_parallel: nothing left to close or free.
    comm.destroy()
    assert calls == [("close", 200), ("wait", "tp_lane:0")]
