# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU receipts and kernel-exit doubles; no CUDA or NCCL runtime claims."""

import asyncio
import ctypes
import multiprocessing
import os
import platform
import signal
import threading
import time
import weakref
from contextlib import ExitStack, nullcontext, suppress
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest

from vllm.distributed import parallel_state as ps
from vllm.distributed import shutdown as teardown
from vllm.distributed.device_communicators import pynccl
from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
from vllm.utils import process_reaping as reaping
from vllm.v1 import utils as engine_utils
from vllm.v1.executor import multiproc_executor as mp

from .shutdown_utils import FakeProcessGroup


class Clock:
    def __init__(self):
        self.now = 100.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class Process:
    """Leader has exited; is_alive remains true until its last thread exits."""

    pid = 123
    name = "EngineCore"

    def __init__(self, clock, exits_at=float("inf")):
        self.clock = clock
        self.exits_at = exits_at
        self.signals = []
        self.joins = []

    def is_alive(self):
        return self.clock.now < self.exits_at

    def join(self, timeout):
        self.joins.append(timeout)
        if self.is_alive():
            self.clock.now = min(self.exits_at, self.clock.now + timeout)

    def terminate(self):
        self.signals.append(("term", self.clock.now))

    def kill(self):
        self.signals.append(("kill", self.clock.now))


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(reaping, "time", clock)
    monkeypatch.setattr(mp, "time", clock)
    return clock


def receipt(clock, *, isolated=False):
    reader, writer = multiprocessing.Pipe(duplex=False)
    reaping.notify_process_retired(writer, isolated=isolated)
    writer.close()
    result = reaping.ProcessRetirement(reader)
    assert result.observe()
    assert result.isolated is isolated
    return result


@pytest.mark.parametrize("isolated", [False, True])
def test_retired_leader_waits_for_thread_group_without_signals(clock, isolated):
    process = Process(clock, exits_at=114)
    retired = receipt(clock, isolated=isolated)
    reaping.reap_processes([process], {process: retired}, reap_timeout=30)
    assert process.signals == []
    assert process.joins == []
    assert not process.is_alive()
    assert 114 <= clock.now < 114.1


def test_unreported_process_keeps_original_four_plus_four(clock):
    process = Process(clock)
    reaping.reap_processes([process])
    assert [s for s, _ in process.signals] == ["term", "kill"]
    assert 104 <= process.signals[0][1] < 104.1
    assert 108 <= process.signals[1][1] < 108.2


def test_reap_waits_for_real_child_after_direct_kill():
    proc = multiprocessing.get_context("spawn").Process(target=time.sleep, args=(30,))
    proc.start()
    try:
        assert (
            reaping.reap_processes(
                [proc], graceful_timeout=0, terminate_timeout=None, kill=type(proc).kill
            )
            == []
        )
        assert proc.exitcode == -signal.SIGKILL
    finally:
        if proc.is_alive():
            proc.kill()
        proc.join(5)
        proc.close()


def test_reap_shares_post_kill_budget(clock):
    exits_after_kill = Process(clock, exits_at=100.25)
    stuck = [Process(clock), Process(clock)]
    procs = [exits_after_kill, *stuck]

    assert (
        reaping.reap_processes(procs, graceful_timeout=0, terminate_timeout=0) == stuck
    )

    killed_at = exits_after_kill.signals[-1][1]
    assert all(proc.signals[-1] == ("kill", killed_at) for proc in procs)
    assert 1 <= clock.now - killed_at < 1.25


def test_late_batch_kill_still_gets_post_kill_wait(clock):
    # A has no receipt: killed at about 108, exits at 108.3. B has an isolated
    # receipt protecting it to 112: TERM then, killed at about 116, exits at
    # 116.2. B's kill must still be followed by the post-kill wait.
    a = Process(clock, exits_at=108.3)
    b = Process(clock, exits_at=116.2)
    retired = receipt(clock, isolated=True)

    assert reaping.reap_processes([a, b], {b: retired}, reap_timeout=12) == []
    assert [name for name, _ in a.signals] == ["term", "kill"]
    assert [name for name, _ in b.signals] == ["term", "kill"]
    assert 116 <= b.signals[-1][1] < 116.2
    assert 116.2 <= clock.now < 116.3


def test_early_unreaped_process_is_rechecked_before_return(clock):
    # A has no receipt and is killed at 108, but exits only at 110, after the
    # one-second post-kill wait. B is protected by its receipt until it exits
    # at 114. By the time the call returns, A is gone and must not be reported.
    a = Process(clock, exits_at=110)
    b = Process(clock, exits_at=114)
    retired = receipt(clock)

    assert reaping.reap_processes([a, b], {b: retired}, reap_timeout=30) == []
    assert [name for name, _ in a.signals] == ["term", "kill"]
    assert b.signals == []
    assert 114 <= clock.now < 114.1


def test_engine_monitor_observes_exit_without_reaping(monkeypatch):
    from vllm.v1.engine.utils import CoreEngineProcManager

    proc = multiprocessing.get_context("spawn").Process(target=os._exit, args=(3,))
    proc.start()
    manager = CoreEngineProcManager.__new__(CoreEngineProcManager)
    manager.processes = [proc]
    manager.manager_stopped = threading.Event()
    manager.failed_procs = {}
    shutdown = Mock()
    monkeypatch.setattr(manager, "shutdown", shutdown)

    try:
        assert proc.pid is not None
        # No pre-wait: the monitor sees the real sentinel, which can be ready
        # before the exit status is waitable.
        manager.monitor_engine_liveness()
        assert manager.failed_procs == {proc.name: 3}
        shutdown.assert_called_once_with()

        # Process.exitcode alone could return a status cached by an earlier reap.
        info = os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        assert info is not None and info.si_status == 3
        proc.join(5)
        assert proc.exitcode == 3
    finally:
        proc.join(5)
        proc.close()


def test_retired_budget_expires_then_escalates(clock):
    process = Process(clock)
    reaping.reap_processes([process], {process: receipt(clock)}, reap_timeout=20)
    assert [s for s, _ in process.signals] == ["term", "kill"]
    assert 120 <= process.signals[0][1] < 120.1
    assert 124 <= process.signals[1][1] < 124.2


def test_unreported_peer_does_not_consume_retired_budget(clock):
    retired, stuck = Process(clock, 114), Process(clock)
    reaping.reap_processes([retired, stuck], {retired: receipt(clock)}, reap_timeout=20)
    assert retired.signals == []
    assert [s for s, _ in stuck.signals] == ["term", "kill"]
    assert clock.now < 114.1


def test_deferred_reap_preserves_absolute_receipt_deadline(clock):
    process = Process(clock)
    state = {process: receipt(clock)}
    reaping.reap_processes([process], state, reap_timeout=10, defer_retired=True)
    assert clock.now == 100
    # Persistence and resource teardown consume time, never reset the receipt.
    clock.now = 108
    reaping.reap_processes([process], state, reap_timeout=10, graceful_timeout=0)
    assert 110 <= process.signals[0][1] < 110.1


@pytest.mark.parametrize("payload", [b"", b"bad", reaping._RECEIPT.pack(9, 100)])
def test_eof_and_invalid_receipts_are_not_retirement(clock, payload):
    reader, writer = multiprocessing.Pipe(duplex=False)
    if payload:
        os.write(writer.fileno(), payload)
    writer.close()
    state = reaping.ProcessRetirement(reader)
    assert not state.observe()
    process = Process(clock)
    reaping.reap_processes([process], {process: state}, reap_timeout=30)
    assert process.signals[0][1] < 104.1
    assert state.closed


def test_full_retirement_pipe_never_blocks_or_changes_flags_on_stderr():
    reader, writer = multiprocessing.Pipe(duplex=False)
    try:
        os.set_blocking(writer.fileno(), False)
        with pytest.raises(BlockingIOError):
            while True:
                os.write(writer.fileno(), b"x" * 4096)
        started = time.monotonic()
        reaping.notify_process_retired(writer, isolated=True)
        assert time.monotonic() - started < 0.1
    finally:
        reader.close()
        writer.close()


@pytest.mark.parametrize(
    "requested,limit,expected",
    [(None, 30, 30), (60, 30, 30), (10, 30, 10), (0, 30, 0), (None, 0, 0)],
)
def test_reap_configuration_is_capped(requested, limit, expected):
    config = SimpleNamespace(shutdown_timeout=limit, shutdown_reap_timeout=requested)
    assert reaping.process_reap_timeout(config) == expected


@pytest.mark.parametrize(
    "retired,exits_at,forced",
    [(True, 114, False), (False, 114, True), (True, 150, True)],
)
def test_engine_parent_honors_receipt_and_bounded_tree_kill(
    clock, monkeypatch, retired, exits_at, forced
):
    process = Process(clock, exits_at)
    states = {process: receipt(clock)} if retired else {}
    kills = []
    warning = Mock()
    monkeypatch.setattr(engine_utils.logger, "warning", warning)
    monkeypatch.setattr(
        engine_utils, "kill_process_tree", lambda pid: kills.append((pid, clock.now))
    )
    engine_utils.shutdown([process], timeout=5, retirements=states, reap_timeout=20)
    assert bool(kills) is forced
    assert process.signals == ([] if retired else [("term", 100.0)])
    if kills:
        assert (120 if retired else 105) <= kills[0][1] < (120.1 if retired else 105.1)
        warning.assert_called_once()
    else:
        warning.assert_not_called()


def test_explicit_engine_shutdown_claims_cleanup_before_waking_monitor(monkeypatch):
    from vllm.v1.engine import utils

    manager = utils.CoreEngineProcManager.__new__(utils.CoreEngineProcManager)
    manager.processes = []
    manager.retirements = {}
    manager._reap_timeout = 0
    manager.manager_stopped = threading.Event()
    manager.failed_procs = {}
    manager._parent_death_writer = MagicMock()
    manager._finalizer = weakref.finalize(manager, lambda: None)
    set_stopped = manager.manager_stopped.set

    def set_stopped_and_run_monitor():
        if not manager.manager_stopped.is_set():
            set_stopped()
            manager.monitor_engine_liveness()

    monkeypatch.setattr(manager.manager_stopped, "set", set_stopped_and_run_monitor)
    reap = Mock()
    monkeypatch.setattr(utils, "shutdown", reap)

    manager.shutdown(timeout=35)

    reap.assert_called_once_with([], timeout=35, retirements={}, reap_timeout=0)


def _retiring_engine_core(ready, *, retirement_pipe, **_):
    def on_term(*_):
        time.sleep(0.2)
        reaping.notify_process_retired(retirement_pipe)
        time.sleep(0.3)
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, on_term)
    ready.send(True)
    while True:
        signal.pause()


@pytest.mark.parametrize("grace,exitcode", [(5.0, 0), (0.0, -signal.SIGKILL)])
def test_engine_manager_can_wait_for_real_retirement(monkeypatch, grace, exitcode):
    from vllm.config import DeviceConfig, VllmConfig
    from vllm.entrypoints.openai.api_server import (
        build_async_engine_client_from_engine_args,
    )
    from vllm.v1.engine import utils
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.core import EngineCoreProc

    config = VllmConfig(
        device_config=DeviceConfig(device="cpu"), shutdown_engine_grace=grace
    )
    context = multiprocessing.get_context("fork")
    reader, writer = context.Pipe(duplex=False)
    monkeypatch.setattr(utils, "get_mp_context", lambda: context)
    monkeypatch.setattr(
        EngineCoreProc, "run_engine_core", partial(_retiring_engine_core, writer)
    )
    manager = utils.CoreEngineProcManager(
        1,
        0,
        0,
        config,
        local_client=True,
        handshake_address="",
        executor_class=mp.MultiprocExecutor,
        log_stats=False,
    )
    (proc,) = manager.processes
    writer.close()
    try:
        assert reader.poll(5) and reader.recv()
        client = Mock(
            errored=False, reset_mm_cache=AsyncMock(), shutdown=manager.shutdown
        )
        monkeypatch.setattr(AsyncLLM, "from_vllm_config", Mock(return_value=client))
        engine_args = SimpleNamespace(
            create_engine_config=Mock(return_value=config),
            enable_log_requests=False,
            aggregate_engine_logging=False,
            disable_log_stats=True,
        )

        async def close_client():
            async with build_async_engine_client_from_engine_args(engine_args):
                pass

        started = time.monotonic()
        asyncio.run(close_client())
        assert proc.exitcode == exitcode
        assert (manager.retirements[proc].retired_at is not None) == (grace > 0)
        assert time.monotonic() - started < 2.0
    finally:
        manager.shutdown(timeout=0)
        reader.close()
        proc.close()


def test_six_half_second_aborts_run_in_parallel(monkeypatch):
    order: list[FakeProcessGroup] = []
    comms = []
    release = threading.Event()
    monkeypatch.setattr(
        pynccl.torch.accelerator, "device_index", lambda *a: nullcontext()
    )
    monkeypatch.setattr(ps, "context_isolated", lambda: False)
    monkeypatch.setattr(ps.torch.distributed, "destroy_process_group", order.append)
    names = ("_TP", "_DCP", "_PCP", "_PP", "_DP", "_EP", "_EPLB")
    for index, name in enumerate(names):
        monkeypatch.setattr(ps, name, None)
        if index == 6:
            continue
        comm = pynccl.PyNcclCommunicator.__new__(pynccl.PyNcclCommunicator)
        comm.available, comm.disabled = True, False
        comm.device = SimpleNamespace(index=0)
        comm.comm = object()
        comm.nccl = SimpleNamespace(ncclCommAbort=lambda *a: release.wait(0.5))
        comms.append(comm)
        custom = CudaCommunicator.__new__(CudaCommunicator)
        custom.pynccl_comm = comm
        custom.ca_comm = custom.fi_ar_comm = custom.all2all_manager = None
        group = ps.GroupCoordinator.__new__(ps.GroupCoordinator)
        group.device_communicator = custom
        group.device_group = FakeProcessGroup(name + ".nccl")
        group.cpu_group = FakeProcessGroup(name + ".gloo")
        group.mq_broadcaster = None
        monkeypatch.setattr(ps, name, group)
    started = time.monotonic()
    try:
        ps.destroy_model_parallel()
        assert 0.45 <= time.monotonic() - started < 1.1
        assert len(order) == 12
        assert all(not comm.available for comm in comms)
    finally:
        release.set()
        for comm in comms:
            comm._abort_thread.join(1)
            assert not comm._abort_thread.is_alive()


def _leader_exits_before_thread(writer, isolated):
    def finish():
        time.sleep(0.7)
        os._exit(1 if isolated else 0)

    threading.Thread(target=finish, daemon=True).start()
    reaping.notify_process_retired(writer, isolated=isolated)
    # Linux x86_64 exit(2) terminates this thread, not the thread group.
    ctypes.CDLL(None).syscall(60, 0)


@pytest.mark.skipif(
    platform.system() != "Linux" or platform.machine() != "x86_64",
    reason="Linux x86_64 thread-exit syscall",
)
@pytest.mark.parametrize("isolated", [False, True])
def test_real_unreapable_leader_waits_without_parent_signals(isolated, tmp_path):
    context = multiprocessing.get_context("spawn")
    reader, writer = context.Pipe(duplex=False)
    proc = context.Process(target=_leader_exits_before_thread, args=(writer, isolated))
    proc.start()
    (tmp_path / "pid.txt").write_text(str(proc.pid))
    writer.close()
    state = reaping.ProcessRetirement(reader)
    try:
        assert reader.poll(120)
        assert state.observe()
        assert proc.is_alive()
        assert proc.exitcode is None
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                proc, "terminate", Mock(side_effect=AssertionError("unexpected TERM"))
            )
            patch.setattr(
                proc, "kill", Mock(side_effect=AssertionError("unexpected KILL"))
            )
            reaping.reap_processes([proc], {proc: state}, reap_timeout=3)
        assert proc.exitcode == (1 if isolated else 0)
    finally:
        if proc.is_alive():
            proc.kill()
        proc.join(5)
        state.close()


def _slow_worker_entry(ready, death, retirement, events, release):
    entry = mp.WorkerProc.worker_main
    real_shutdown = mp.WorkerProc.shutdown
    order = []

    class Worker:
        READY_STR = "READY"

        def __init__(self, **kwargs):
            self.rpc_broadcast_mq = None
            self.worker_response_mq = SimpleNamespace(
                export_handle=lambda: None,
                wait_until_ready=lambda should_abort=None: None,
                shutdown=lambda: order.append("response"),
            )
            self.peer_response_handles = []
            self.worker = SimpleNamespace(shutdown=self.slow_runner)

        def slow_runner(self):
            time.sleep(5)
            order.append("runner")

        def monitor_death_pipe(self, pipe, requested):
            pass

        def worker_busy_loop(self):
            with suppress(EOFError):
                death.recv()

        def shutdown(self):
            real_shutdown(self)
            events.send(order)

    def group(name):
        result = ps.GroupCoordinator.__new__(ps.GroupCoordinator)
        result.device_communicator = SimpleNamespace(
            destroy=lambda: order.append(name + ".custom")
        )
        result.device_group = FakeProcessGroup(name + ".device")
        result.cpu_group = FakeProcessGroup(name + ".cpu")
        result.mq_broadcaster = None
        return result

    names = ("TP", "DCP", "PCP", "PP", "DP", "EP", "EPLB", "WORLD")
    patches = [patch.object(ps, "_" + name, group(name)) for name in names]

    with ExitStack() as stack:
        for item in patches:
            stack.enter_context(item)
        stack.enter_context(patch.object(ps, "context_isolated", lambda: False))
        stack.enter_context(
            patch.object(ps.torch.distributed, "is_initialized", lambda: True)
        )
        stack.enter_context(
            patch.object(
                ps.torch.distributed,
                "destroy_process_group",
                lambda pg=None: order.append(pg.label if pg is not None else "default"),
            )
        )
        stack.enter_context(patch.object(mp, "WorkerProc", Worker))
        stack.enter_context(patch.object(mp, "set_worker_net_device", lambda *a: None))
        stack.enter_context(patch.object(mp, "start_watch_dog", lambda *a: None))
        stack.enter_context(
            patch.object(
                mp, "get_watch_dog", lambda: SimpleNamespace(stop=lambda: None)
            )
        )
        stack.enter_context(
            patch.object(mp, "destroy_model_parallel", ps.destroy_model_parallel)
        )
        stack.enter_context(
            patch.object(
                mp,
                "destroy_distributed_environment",
                ps.destroy_distributed_environment,
            )
        )
        entry(
            ready_pipe=ready,
            death_pipe=death,
            retirement_pipe=retirement,
            vllm_config=SimpleNamespace(
                parallel_config=SimpleNamespace(numa_bind=False), watchdog_config=None
            ),
        )
    release.wait()


def test_worker_five_second_cleanup_retires_without_term():
    context = multiprocessing.get_context("spawn")
    ready, ready_writer = context.Pipe(duplex=False)
    death_reader, death_writer = context.Pipe(duplex=False)
    retirement_reader, retirement_writer = context.Pipe(duplex=False)
    events, events_writer = context.Pipe(duplex=False)
    release = context.Event()
    proc = context.Process(
        target=_slow_worker_entry,
        args=(ready_writer, death_reader, retirement_writer, events_writer, release),
    )
    proc.start()
    ready_writer.close()
    death_reader.close()
    retirement_writer.close()
    events_writer.close()
    state = reaping.ProcessRetirement(retirement_reader)
    terminate_patch = patch.object(proc, "terminate", wraps=proc.terminate)
    kill_patch = patch.object(proc, "kill", wraps=proc.kill)
    terminate = terminate_patch.start()
    kill = kill_patch.start()
    try:
        assert ready.poll(120)
        assert ready.recv()["status"] == "READY"
        executor = mp.MultiprocExecutor.__new__(mp.MultiprocExecutor)
        executor.vllm_config = SimpleNamespace(shutdown_timeout=10)
        executor._worker_shutdown_requested_at = time.monotonic() - 2
        executor._defer_worker_reap = True
        executor.workers = [
            SimpleNamespace(
                proc=proc,
                retirement=state,
                death_writer=death_writer,
                worker_response_mq=None,
            )
        ]
        executor.shutdown()
        assert state.observe() and not state.isolated
        assert events.poll(1)
        names = ("TP", "DCP", "PCP", "PP", "DP", "EP", "EPLB", "WORLD")
        assert events.recv() == ["response", "runner"] + [
            name + ".custom" for name in names[:-1]
        ] + [name + suffix for name in names[:-1] for suffix in (".device", ".cpu")] + [
            "WORLD.custom",
            "WORLD.device",
            "WORLD.cpu",
            "default",
        ]
        release.set()
        proc.join(3)
        assert proc.exitcode == 0
        terminate.assert_not_called()
        kill.assert_not_called()
    finally:
        release.set()
        terminate_patch.stop()
        kill_patch.stop()
        if proc.is_alive():
            proc.kill()
        proc.join(3)
        ready.close()
        death_writer.close()
        state.close()
        events.close()


def test_worker_escalation_uses_remaining_shutdown_budget(clock):
    process = Process(clock)
    executor = mp.MultiprocExecutor.__new__(mp.MultiprocExecutor)
    executor.vllm_config = SimpleNamespace(shutdown_timeout=10)
    executor._worker_shutdown_requested_at = 100
    executor.workers = [
        SimpleNamespace(
            proc=process, retirement=None, death_writer=None, worker_response_mq=None
        )
    ]
    clock.now = 106
    with pytest.raises(teardown.ShutdownIncompleteError, match="exit unconfirmed"):
        executor.shutdown()
    assert [name for name, _ in process.signals] == ["term", "kill"]
    assert 110 <= process.signals[0][1] < 110.1
    assert 114 <= process.signals[1][1] < 114.2


def _receipt_worker_entry(ready, writer, mode):
    # Imports are done once the child runs this; the parent times the
    # receipt from here.
    ready.send("started")
    entry = mp.WorkerProc.worker_main

    class Worker:
        READY_STR = "READY"

        def __init__(self, **kwargs):
            if mode == "constructor":
                raise RuntimeError("partial initialization")
            self.rpc_broadcast_mq = None
            self.worker_response_mq = SimpleNamespace(
                export_handle=lambda: None,
                wait_until_ready=lambda should_abort=None: None,
            )
            self.peer_response_handles = []

        def monitor_death_pipe(self, pipe, requested):
            pass

        def worker_busy_loop(self):
            pass

        def shutdown(self):
            if mode == "failed":
                raise RuntimeError("release incomplete")

    with (
        patch.object(mp, "WorkerProc", Worker),
        patch.object(mp, "set_worker_net_device", lambda *a: None),
        patch.object(mp, "start_watch_dog", lambda *a: None),
        patch.object(mp, "get_watch_dog", lambda: SimpleNamespace(stop=lambda: None)),
    ):
        entry(
            ready_pipe=ready,
            retirement_pipe=writer,
            vllm_config=SimpleNamespace(
                parallel_config=SimpleNamespace(numa_bind=False), watchdog_config=None
            ),
        )


@pytest.mark.parametrize("mode", ["success", "failed", "constructor"])
def test_real_worker_entry_reports_success_or_isolation(mode, tmp_path):
    context = multiprocessing.get_context("spawn")
    reader, writer = context.Pipe(duplex=False)
    ready, ready_writer = context.Pipe(duplex=False)
    proc = context.Process(
        target=_receipt_worker_entry, args=(ready_writer, writer, mode)
    )
    proc.start()
    (tmp_path / "pid.txt").write_text(str(proc.pid))
    writer.close()
    ready_writer.close()
    state = reaping.ProcessRetirement(reader)
    try:
        assert ready.poll(120)
        assert ready.recv() == "started"
        assert reader.poll(20)
        assert state.observe()
        assert state.isolated is (mode != "success")
        proc.join(3)
        assert proc.exitcode == (0 if mode == "success" else 1)
    finally:
        if proc.is_alive():
            proc.kill()
        proc.join(3)
        state.close()
        ready.close()


@pytest.mark.parametrize("complete", [True, False])
def test_engine_terminal_flush_precedes_deferred_reaping(clock, monkeypatch, complete):
    from vllm.v1.engine.core import EngineCoreProc

    process = Process(clock, exits_at=114)
    worker_retirement = receipt(clock)
    executor = mp.MultiprocExecutor.__new__(mp.MultiprocExecutor)
    executor.vllm_config = SimpleNamespace(shutdown_timeout=30)
    executor.workers = [
        SimpleNamespace(
            proc=process,
            retirement=worker_retirement,
            death_writer=None,
            worker_response_mq=None,
        )
    ]
    core = EngineCoreProc.__new__(EngineCoreProc)
    core.model_executor = executor
    core.scheduler = SimpleNamespace(host_region=None)
    order = []

    def shutdown():
        executor.shutdown()
        assert process.is_alive()
        assert executor._defer_worker_reap
        order.append("flush")
        clock.now += 2
        core._resources_shutdown_complete = complete

    core.shutdown = shutdown
    reader, writer = multiprocessing.Pipe(duplex=False)
    state = reaping.ProcessRetirement(reader)
    real_reap = executor.reap_workers

    def reap():
        assert order == ["flush"]
        assert state.observe() is complete
        order.append("reap")
        real_reap()

    monkeypatch.setattr(executor, "reap_workers", reap)
    try:
        core._shutdown_for_process_exit(writer)
        assert order == ["flush", "reap"]
        assert not process.signals
        assert clock.now < 114.1
    finally:
        reader.close()
        writer.close()


@pytest.mark.parametrize("value", [None, 0, 10, 60])
def test_cli_exposes_reap_budget_without_changing_shutdown_default(value, tmp_path):
    from vllm.engine.arg_utils import EngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    parser.set_defaults(model=str(tmp_path))  # Avoid resolving a Hub snapshot offline.
    argv = [] if value is None else ["--shutdown-reap-timeout", str(value)]
    args = EngineArgs.from_cli_args(parser.parse_args(argv))
    assert args.shutdown_timeout == 0
    assert args.shutdown_reap_timeout == value
    # Capped by the default shutdown_timeout of 0.
    assert reaping.process_reap_timeout(args) == 0
    args = EngineArgs.from_cli_args(
        parser.parse_args([*argv, "--shutdown-timeout", "30"])
    )
    assert reaping.process_reap_timeout(args) == (
        30 if value is None else min(30, value)
    )


def test_isolation_receipt_grants_time_but_cannot_defer_io_quiescence(clock):
    process = Process(clock, exits_at=114)
    reaping.reap_processes(
        [process],
        {process: receipt(clock, isolated=True)},
        reap_timeout=30,
        defer_retired=True,
    )
    assert not process.is_alive()
    assert clock.now >= 114
    assert process.signals == []


@pytest.mark.parametrize("reported", [False, True])
@pytest.mark.parametrize("budget", [0, 10])
def test_unreaped_after_kill_blocks_executor_success(clock, reported, budget):
    process = Process(clock)
    retirement = receipt(clock, isolated=True) if reported else None
    executor = mp.MultiprocExecutor.__new__(mp.MultiprocExecutor)
    executor.vllm_config = SimpleNamespace(
        shutdown_timeout=30, shutdown_reap_timeout=budget
    )
    executor._defer_worker_reap = True
    executor.workers = [
        SimpleNamespace(
            proc=process,
            retirement=retirement,
            death_writer=None,
            worker_response_mq=None,
        )
    ]
    with pytest.raises(teardown.ShutdownIncompleteError, match="exit unconfirmed"):
        executor.shutdown()
    assert process.is_alive()
    assert [name for name, _ in process.signals] == ["term", "kill"]
    # The original kill deadline plus at most the one-second post-kill wait;
    # the tolerance covers the 0.05 s polling of the TERM and KILL steps.
    kill_deadline = 114 if reported and budget else 108
    assert kill_deadline + 1 <= clock.now <= kill_deadline + 1 + 0.15
    with pytest.raises(teardown.ShutdownIncompleteError, match="remains unconfirmed"):
        executor.shutdown()


def test_concurrent_executor_shutdown_cannot_return_before_retirement(monkeypatch):
    executor = mp.MultiprocExecutor.__new__(mp.MultiprocExecutor)
    executor._shutdown_lock = threading.Lock()
    entered, release, second_done = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    calls = []

    def shutdown():
        calls.append("begin")
        entered.set()
        assert release.wait(2)
        executor._worker_shutdown_incomplete = True
        raise teardown.ShutdownIncompleteError("retirement unknown")

    monkeypatch.setattr(executor, "_shutdown_workers_and_queues", shutdown)
    errors = []

    def run(done=None):
        try:
            executor.shutdown()
        except teardown.ShutdownIncompleteError:
            errors.append("failed")
        finally:
            if done:
                done.set()

    first = threading.Thread(target=run)
    second = threading.Thread(target=run, args=(second_done,))
    first.start()
    assert entered.wait(1)
    second.start()
    try:
        assert not second_done.wait(0.1)
    finally:
        release.set()
        first.join(2)
        second.join(2)
    assert not first.is_alive() and not second.is_alive()
    assert errors == ["failed", "failed"]
    assert len(calls) == 2


def test_worker_monitor_notifies_engine_even_when_reaping_fails(monkeypatch):
    executor = mp.MultiprocExecutor.__new__(mp.MultiprocExecutor)
    executor.workers = [
        SimpleNamespace(
            proc=SimpleNamespace(sentinel=12, name="worker"), worker_response_mq=None
        )
    ]
    events = []
    executor.failure_callback = lambda: events.append("failure-notified")
    monkeypatch.setattr(mp.multiprocessing.connection, "wait", lambda *a: [12])
    monkeypatch.setattr(mp.logger, "error", lambda *a: events.append("diagnostic"))

    def fail():
        raise teardown.ShutdownIncompleteError("exit unconfirmed")

    monkeypatch.setattr(executor, "shutdown", fail)
    with pytest.raises(teardown.ShutdownIncompleteError):
        executor.start_worker_monitor(inline=True)
    assert events == ["failure-notified", "diagnostic"]
    assert executor.failure_callback is None


def test_zero_extra_budget_keeps_original_grace_across_deferred_reap(
    clock, monkeypatch
):
    from vllm.v1.engine import core as core_module

    clock.now = 120
    process = Process(clock, exits_at=126)
    state = receipt(clock)
    executor = mp.MultiprocExecutor.__new__(mp.MultiprocExecutor)
    executor.vllm_config = SimpleNamespace(shutdown_timeout=30, shutdown_reap_timeout=0)
    executor._defer_worker_reap = True
    executor.workers = [
        SimpleNamespace(
            proc=process,
            retirement=state,
            death_writer=None,
            worker_response_mq=None,
        )
    ]
    core = core_module.EngineCoreProc.__new__(core_module.EngineCoreProc)
    core.model_executor = executor
    core.scheduler = SimpleNamespace(shutdown=lambda: None)
    core.structured_output_manager = SimpleNamespace(clear_backend=lambda: None)
    core._shutdown_requested_at = 100
    monkeypatch.setattr(core_module, "cleanup_dist_env_and_memory", lambda: None)
    core.shutdown()
    assert clock.now == 120
    assert executor._worker_reap_started_at == 120
    clock.now += 2  # Scheduler persistence does not reset the original grace.
    executor.reap_workers()
    assert [name for name, _ in process.signals] == ["term"]
    assert 124 <= process.signals[0][1] < 124.1
    assert not process.is_alive()


def test_inproc_retired_worker_keeps_pipe_close_grace(clock, monkeypatch):
    from vllm.v1.engine import core as core_module
    from vllm.v1.engine.core_client import InprocClient

    class Retirement:
        retired_at = None
        isolated = False

        def observe(self):
            if clock.now >= 102:
                self.retired_at = 102
            return self.retired_at is not None

        def close(self):
            pass

    process = Process(clock, exits_at=107.5)
    executor = mp.MultiprocExecutor.__new__(mp.MultiprocExecutor)
    executor.vllm_config = SimpleNamespace(shutdown_timeout=3, shutdown_reap_timeout=0)
    executor.workers = [
        SimpleNamespace(
            proc=process,
            retirement=Retirement(),
            death_writer=SimpleNamespace(close=lambda: None),
            worker_response_mq=None,
        )
    ]
    core = core_module.EngineCore.__new__(core_module.EngineCore)
    core.model_executor = executor
    core.scheduler = SimpleNamespace(shutdown=lambda: None)
    core.structured_output_manager = SimpleNamespace(clear_backend=lambda: None)
    core._shutdown_requested_at = 100
    monkeypatch.setattr(core_module, "cleanup_dist_env_and_memory", lambda: None)
    client = InprocClient.__new__(InprocClient)
    client.engine_core = core

    client.shutdown()
    assert 107.5 <= clock.now < 107.6
    assert [name for name, _ in process.signals] == ["term"]
    assert 104 <= process.signals[0][1] < 104.1


@pytest.mark.parametrize(
    "entry",
    [
        "signal_term",
        "signal_int",
        "process_exit",
        "process_error",
        "inproc",
        "direct",
        "actor",
        "host",
        "lookup",
    ],
)
def test_ordered_shutdown_entries_share_worker_budget(clock, monkeypatch, entry):
    from vllm.v1.engine import core as core_module
    from vllm.v1.engine.core_client import InprocClient

    monkeypatch.setattr(core_module, "time", clock)
    monkeypatch.setattr(core_module, "cleanup_dist_env_and_memory", lambda: None)

    class Retirement:
        isolated = False
        retired_at = None

        def __init__(self, at):
            self.at = at

        def observe(self):
            if clock.now >= self.at:
                self.retired_at = self.at
            return self.retired_at is not None

        def close(self):
            pass

    slow, retired = Process(clock, 109.5), Process(clock, 107.5)
    executor = mp.MultiprocExecutor.__new__(mp.MultiprocExecutor)
    executor.vllm_config = SimpleNamespace(shutdown_timeout=10, shutdown_reap_timeout=0)
    executor.workers = [
        SimpleNamespace(
            proc=proc,
            retirement=Retirement(at),
            death_writer=SimpleNamespace(close=lambda: None),
            worker_response_mq=None,
        )
        for proc, at in ((slow, 109), (retired, 102))
    ]
    core = core_module.EngineCoreProc.__new__(core_module.EngineCoreProc)
    core.vllm_config = executor.vllm_config
    core.model_executor = executor
    core.scheduler = SimpleNamespace(shutdown=lambda **kwargs: None)
    core.structured_output_manager = SimpleNamespace(clear_backend=lambda: None)
    core._shutdown_requested_at = None
    if entry == "host":
        core.scheduler.host_history_pool = object()
        core._host_kv_drained = True
    if entry == "lookup":
        core.lookup_stats_shutdown = SimpleNamespace(
            lock=threading.Lock(),
            started=False,
            protect_uniproc=lambda: None,
            drain_batches=lambda deadline: None,
            finish=lambda: SimpleNamespace(isolated=False),
        )

    if entry.startswith("signal_") or entry.startswith("process_"):
        run = core_module.EngineCoreProc.run_engine_core
        handlers: dict[int, Mock] = {}
        monkeypatch.setattr(core_module, "EngineCoreProc", lambda *a, **k: core)
        monkeypatch.setattr(core_module.signal, "signal", handlers.__setitem__)
        monkeypatch.setattr(
            core_module,
            "SignalCallback",
            lambda cb: SimpleNamespace(trigger=lambda: None, stop=lambda: None),
        )
        for name in (
            "maybe_register_config_serialize_by_value",
            "set_process_title",
            "maybe_init_worker_tracer",
            "decorate_logs",
            "start_watch_dog",
        ):
            monkeypatch.setattr(core_module, name, lambda *a, **k: None)
        monkeypatch.setattr(
            core_module,
            "get_watch_dog",
            lambda: SimpleNamespace(
                stop=lambda: None, handle_failure=lambda reason: None
            ),
        )
        monkeypatch.setattr(core_module.envs, "VLLM_SM70_IDLE_CLOCK_SECONDS", 0)
        core.vllm_config.parallel_config = SimpleNamespace(
            data_parallel_size=1, numa_bind=False
        )
        core.vllm_config.watchdog_config = None
        core._send_engine_dead = lambda: None

        def busy_loop():
            if entry.startswith("signal_"):
                sig = (
                    core_module.signal.SIGTERM
                    if entry == "signal_term"
                    else core_module.signal.SIGINT
                )
                handlers[sig](sig, None)
                clock.now = 101
            elif entry == "process_error":
                raise RuntimeError("engine failure")

        core.run_busy_loop = busy_loop
        if entry == "process_error":
            with pytest.raises(RuntimeError, match="engine failure"):
                run(vllm_config=core.vllm_config)
        else:
            run(vllm_config=core.vllm_config)
    elif entry == "inproc":
        client = InprocClient.__new__(InprocClient)
        client.engine_core = core
        client.shutdown()
    elif entry == "actor":
        core.run_busy_loop = lambda: None
        core_module.EngineCoreActorMixin.run(core)
    else:
        core.shutdown()

    assert core._shutdown_requested_at == 100
    assert executor._worker_shutdown_requested_at == 100
    assert 109.5 <= clock.now < 109.6
    assert executor.workers[0].retirement.retired_at == 109
    assert all(name == "term" and at >= 109 for name, at in slow.signals)
    assert all(name != "kill" for name, _ in retired.signals)
    if not (entry.startswith("signal_") or entry.startswith("process_")):
        assert retired.signals and 104 <= retired.signals[0][1] < 104.1


def test_monitor_failure_reaping_keeps_four_second_baseline(clock, monkeypatch):
    class MonitoredProcess(Process):
        sentinel, name = 12, "worker"

    process = MonitoredProcess(clock)
    executor = mp.MultiprocExecutor.__new__(mp.MultiprocExecutor)
    executor.vllm_config = SimpleNamespace(shutdown_timeout=30, shutdown_reap_timeout=0)
    executor.workers = [
        SimpleNamespace(
            proc=process, retirement=None, death_writer=None, worker_response_mq=None
        )
    ]
    executor.failure_callback = None
    monkeypatch.setattr(mp.multiprocessing.connection, "wait", lambda *a: [12])
    with pytest.raises(teardown.ShutdownIncompleteError):
        executor.start_worker_monitor(inline=True)
    assert [name for name, _ in process.signals] == ["term", "kill"]
    assert 104 <= process.signals[0][1] < 104.1
    assert 108 <= process.signals[1][1] < 108.2


def test_worker_reap_grace_starts_after_death_pipe_close(clock, monkeypatch):
    from vllm.v1.engine import core as core_module

    class Retirement:
        retired_at = None
        isolated = False

        def observe(self):
            if clock.now >= 122:
                self.retired_at = 122
            return self.retired_at is not None

        def close(self):
            pass

    clock.now = 120
    process = Process(clock, exits_at=127)
    executor = mp.MultiprocExecutor.__new__(mp.MultiprocExecutor)
    executor.vllm_config = SimpleNamespace(shutdown_timeout=30, shutdown_reap_timeout=0)
    executor.workers = [
        SimpleNamespace(
            proc=process,
            retirement=Retirement(),
            death_writer=SimpleNamespace(close=lambda: None),
            worker_response_mq=None,
        )
    ]
    core = core_module.EngineCoreProc.__new__(core_module.EngineCoreProc)
    core.model_executor = executor
    core.scheduler = SimpleNamespace(shutdown=lambda: None)
    core.structured_output_manager = SimpleNamespace(clear_backend=lambda: None)
    core._shutdown_requested_at = 100
    monkeypatch.setattr(core_module, "cleanup_dist_env_and_memory", lambda: None)
    core._shutdown_for_process_exit(None)
    assert 127 <= clock.now < 127.1
    assert [name for name, _ in process.signals] == ["term"]
    assert 124 <= process.signals[0][1] < 124.1
