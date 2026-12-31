# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real terminal entrypoints without CUDA resources."""

import json
import logging
import multiprocessing
import os
import signal
import time
from threading import Event, Thread, Timer
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import zmq

from vllm.distributed.device_communicators import shm_broadcast
from vllm.distributed.device_communicators.shm_broadcast import (
    MessageQueue,
    SpinCondition,
)
from vllm.utils.network_utils import get_open_zmq_ipc_path
from vllm.utils.process_reaping import ProcessRetirement
from vllm.v1.executor import multiproc_executor as mp


def _io_child(ready, retirement, mode, events):
    entry = mp.WorkerProc.worker_main
    real_shutdown = mp.WorkerProc.shutdown
    real_monitor = mp.WorkerProc.monitor_death_pipe
    death = Event()

    def record(event):
        with open(events, "a") as stream:
            stream.write(event + "\n")

    handler = logging.StreamHandler()
    handler.setLevel(logging.DEBUG)
    for logger in (mp.logger, shm_broadcast.logger):
        logger.handlers = [handler]
        logger.propagate = False
        logger.setLevel(logging.DEBUG)
        logger.disabled = False

    # Mark the attempted log before the real handler can block in write/flush.
    emit = handler.emit

    def observed_emit(log_record):
        record("log:" + log_record.getMessage())
        emit(log_record)

    def failure(reason):
        record("watchdog:" + reason)

    class DeathPipe:
        def recv(self):
            death.wait()
            raise EOFError

        def close(self):
            record("death.close")

    class Worker:
        READY_STR = "READY"
        _death_pipe_monitor: Thread

        def __init__(self, *args, **kwargs):
            if mode == "constructor":
                ready.send({"status": "CONSTRUCTING"})
                raise RuntimeError("partial construction")
            self.rpc_broadcast_mq = None
            if mode.startswith("death"):
                self.context = zmq.Context()
                condition = SpinCondition(
                    True, self.context, get_open_zmq_ipc_path(), busy_loop_s=0
                )
                self.rpc_broadcast_mq = MessageQueue.__new__(MessageQueue)
                self.rpc_broadcast_mq._spin_condition = condition
                self.rpc_broadcast_mq.shutting_down = False
                self.rpc_broadcast_mq.wait_until_ready = lambda **kwargs: None
            response_calls = 0

            def response_shutdown():
                nonlocal response_calls
                response_calls += 1
                if mode == "death_late_error" and response_calls == 1:
                    time.sleep(0.2)
                    record("response.failed")
                    raise RuntimeError("late response cancellation failed")
                record("response.close")

            self.worker_response_mq = SimpleNamespace(
                export_handle=lambda: None,
                wait_until_ready=lambda **kwargs: None,
                shutdown=response_shutdown,
            )
            self.peer_response_handles = []
            self.worker = SimpleNamespace(shutdown=lambda: record("runner.retired"))

        def monitor_death_pipe(self, pipe, requested):
            self.requested = requested
            if mode.startswith("death") or mode == "signal_term":
                real_monitor(self, pipe, requested)
            elif mode in ("cancelled", "inherited"):
                requested.set()

        def worker_busy_loop(self):
            record("serving")
            if mode == "signal_term":
                self._death_pipe_monitor.join(timeout=2)
                assert self.requested.is_set()
                with zmq.Context() as ctx, ctx.socket(zmq.SUB) as subscriber:
                    subscriber.bind("inproc://idle-remote")
                    terminate = Timer(0.1, os.kill, args=(os.getpid(), signal.SIGTERM))
                    terminate.start()
                    try:
                        MessageQueue.recv(subscriber, None)
                    finally:
                        terminate.cancel()
            if mode == "signal_int":
                signal.raise_signal(signal.SIGINT)
            if mode.startswith("death"):
                assert self.rpc_broadcast_mq is not None
                self.rpc_broadcast_mq._spin_condition.wait()
                assert self.rpc_broadcast_mq.shutting_down
                assert self.requested.is_set()
            raise RuntimeError(
                "peer lost" if mode in ("runtime", "death_runtime") else "cancelled"
            )

        shutdown = real_shutdown

    with (
        patch.object(handler, "emit", observed_emit),
        patch.object(mp, "WorkerProc", Worker),
        patch.object(mp, "set_worker_net_device", lambda *a: None),
        patch.object(mp, "maybe_init_worker_tracer", lambda **kw: None),
        patch.object(mp, "start_watch_dog", lambda *a: death.set()),
        patch.object(
            mp,
            "get_watch_dog",
            lambda: SimpleNamespace(
                stop=lambda: record("watchdog.stop"), handle_failure=failure
            ),
        ),
        patch.object(mp, "destroy_model_parallel", lambda: record("groups.destroy")),
        patch.object(mp, "destroy_distributed_environment", lambda: None),
    ):
        entry(
            ready_pipe=ready,
            retirement_pipe=retirement,
            death_pipe=DeathPipe(),
            input_shm_handle=None if mode.startswith("signal") else object(),
            inherited_fds=[-1] if mode == "inherited" else [],
            vllm_config=SimpleNamespace(
                parallel_config=SimpleNamespace(numa_bind=False), watchdog_config=None
            ),
        )
    record("entry.returned")
    os._exit(0)


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("cancelled", 0),
        ("death", 0),
        ("death_runtime", 1),
        ("runtime", 1),
        ("constructor", 1),
        ("signal_int", 0),
        ("signal_term", 0),
        ("inherited", 0),
        ("death_late_error", 1),
    ],
)
def test_terminal_io(mode, expected, tmp_path):
    context = multiprocessing.get_context("spawn")
    reader, writer = context.Pipe(duplex=False)
    retirement_reader, retirement_writer = context.Pipe(duplex=False)
    retirement = ProcessRetirement(retirement_reader)
    events = tmp_path / "terminal.events"
    child = context.Process(
        target=_io_child, args=(writer, retirement_writer, mode, str(events))
    )
    child.start()
    (tmp_path / "child.pid").write_text(str(child.pid))
    writer.close()
    retirement_writer.close()
    signals = []

    def signal_child(name, action):
        signals.append(name)
        action()

    observed = SimpleNamespace(
        is_alive=child.is_alive,
        terminate=lambda: signal_child("TERM", child.terminate),
        kill=lambda: signal_child("KILL", child.kill),
    )
    try:
        assert reader.poll(120), "CPU child did not finish imports"
        assert reader.recv()["status"] in ("READY", "CONSTRUCTING")
        started = time.monotonic()
        mp.MultiprocExecutor._ensure_worker_termination([observed])
        child.join(1)
        order = events.read_text().splitlines()
        (tmp_path / "terminal.json").write_text(
            json.dumps(
                dict(
                    mode=mode,
                    pid=child.pid,
                    signals=signals,
                    exitcode=child.exitcode,
                    elapsed_s=time.monotonic() - started,
                    events=order,
                ),
                indent=2,
            )
        )
        assert not signals
        assert child.exitcode == expected
        assert time.monotonic() - started < 4
        if mode.startswith("death"):
            assert "serving" in order
        if mode == "signal_term":
            assert retirement.observe() and not retirement.isolated
            assert "runner.retired" in order
        if mode == "death_runtime":
            assert "log:WorkerProc failed." in order
    finally:
        if child.is_alive():
            child.kill()
            child.join(2)
        reader.close()
        retirement.close()
        child.close()


def test_cancel_wakeup_is_nonblocking_and_survives_full_queue(monkeypatch):
    def unexpected_log(*args, **kwargs):
        pytest.fail("cancellation must not log before waking the worker")

    monkeypatch.setattr(shm_broadcast.logger, "debug", unexpected_log)
    context = zmq.Context()
    # libzmq 4.3.5 can abort in term() when a CONFLATE socket is connected to an
    # inproc address that nobody bound, so use an ipc address as MessageQueue does.
    condition = SpinCondition(True, context, get_open_zmq_ipc_path(), busy_loop_s=0)
    try:
        # Exercise the real in-process socket, including saturation. A pending
        # cancellation remains readable when later NOBLOCK sends report EAGAIN.
        for _ in range(5000):
            condition.cancel()
        assert condition.read_cancel_socket.poll(1000)
        condition.wait(timeout_ms=1000)
    finally:
        condition.local_notify_socket.close(linger=0)
        condition.write_cancel_socket.close(linger=0)
        condition.read_cancel_socket.close(linger=0)
        context.term()


def test_parent_shutdown_notifications_do_not_log(monkeypatch):
    def unexpected_log(*args, **kwargs):
        pytest.fail("parent shutdown control path must not wait on logging")

    monkeypatch.setattr(mp.logger, "debug", unexpected_log)
    actions = []
    worker = SimpleNamespace(
        death_writer=SimpleNamespace(close=lambda: actions.append("notify")),
        proc=SimpleNamespace(is_alive=lambda: False),
        worker_response_mq=None,
    )
    executor = mp.MultiprocExecutor.__new__(mp.MultiprocExecutor)
    executor.workers = [worker]
    executor.shutdown()
    assert actions == ["notify"]


def test_queue_shutdown_cancels_only_once_across_threads():
    entered, released = Event(), Event()

    def cancel():
        entered.set()
        assert released.wait(1)

    queue = MessageQueue.__new__(MessageQueue)
    queue.shutting_down = False
    queue._spin_condition = SimpleNamespace(cancel=cancel)
    thread = Thread(target=queue.shutdown)
    thread.start()
    try:
        assert entered.wait(1)
        # A main-thread cleanup must not touch the monitor's send socket while
        # the first cancellation is still in progress in that monitor thread.
        queue.shutdown()
    finally:
        released.set()
        thread.join(1)
    assert not thread.is_alive()
