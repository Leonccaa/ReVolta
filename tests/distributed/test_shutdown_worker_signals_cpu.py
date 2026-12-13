# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import multiprocessing
import os
import queue
import signal
from threading import Event
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest

from vllm.utils.process_reaping import ProcessRetirement
from vllm.v1.engine import EngineCoreRequestType, core
from vllm.v1.executor import multiproc_executor as mp


def _worker_child(ready, death, retirement):
    os.setsid()
    entry = mp.WorkerProc.worker_main
    cancelled = Event()

    class Worker(mp.WorkerProc):
        def __init__(self, **kwargs):
            self.rpc_broadcast_mq = None
            self.worker_response_mq = SimpleNamespace(
                export_handle=lambda: None,
                wait_until_ready=lambda **kwargs: None,
                shutdown=cancelled.set,
            )
            self.peer_response_handles = []
            self.worker = SimpleNamespace(shutdown=lambda: None)

        def worker_busy_loop(self):
            cancelled.wait()
            raise RuntimeError("cancelled")

    with (
        patch.object(mp, "WorkerProc", Worker),
        patch.object(mp, "set_worker_net_device"),
        patch.object(mp, "maybe_init_worker_tracer"),
        patch.object(mp, "start_watch_dog"),
        patch.object(mp, "get_watch_dog"),
        patch.object(mp, "destroy_model_parallel"),
        patch.object(mp, "destroy_distributed_environment"),
    ):
        entry(
            ready_pipe=ready,
            input_shm_handle=object(),
            death_pipe=death,
            retirement_pipe=retirement,
            vllm_config=SimpleNamespace(
                parallel_config=SimpleNamespace(numa_bind=False), watchdog_config=None
            ),
        )


def test_worker_waits_for_death_pipe_after_group_sigterm():
    ctx = multiprocessing.get_context("spawn")
    ready, ready_writer = ctx.Pipe(duplex=False)
    death_reader, death_writer = ctx.Pipe(duplex=False)
    retirement_reader, retirement_writer = ctx.Pipe(duplex=False)
    proc = ctx.Process(
        target=_worker_child, args=(ready_writer, death_reader, retirement_writer)
    )
    proc.start()
    ready_writer.close()
    death_reader.close()
    retirement_writer.close()
    retirement = ProcessRetirement(retirement_reader)
    try:
        # The spawned child imports vLLM before it reports READY; on a slow
        # host with a GPU visible that alone can take 20 to 30 s.
        assert ready.poll(120)
        assert ready.recv()["status"] == "READY"
        pid = proc.pid
        assert pid is not None
        assert os.getpgid(pid) == pid
        os.killpg(pid, signal.SIGTERM)
        assert not retirement_reader.poll(0.5), "worker retired before death-pipe EOF"
        assert proc.is_alive()

        death_writer.close()
        proc.join(5)
        assert proc.exitcode == 0
        assert retirement.observe() and not retirement.isolated
    finally:
        if proc.is_alive():
            proc.kill()
        proc.join()
        proc.close()
        death_writer.close()
        ready.close()
        retirement.close()


@pytest.mark.parametrize(
    ("fault", "queued_failure"),
    [
        ("Executor failed.", True),
        ("cancelled", False),
        ("CUDA out of memory", False),
        (None, False),
    ],
)
def test_engine_shutdown_keeps_inflight_worker_failures(
    monkeypatch, fault, queued_failure
):
    entry = core.EngineCoreProc.run_engine_core
    engine = core.EngineCoreProc.__new__(core.EngineCoreProc)
    engine.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=1, numa_bind=False),
        shutdown_timeout=10,
        watchdog_config=None,
    )
    engine.shutdown_state = core.EngineShutdownState.RUNNING
    engine.input_queue = queue.Queue()
    engine.engines_running = False
    engine.batch_queue = None
    engine.scheduler = Mock()
    engine.scheduler.host_history_pool = None
    engine.scheduler.has_requests.return_value = fault is not None
    engine.scheduler.get_num_unfinished_requests.return_value = 1
    engine.post_step = Mock()
    engine._send_engine_dead = Mock()
    engine._shutdown_for_process_exit = Mock()
    log_exception = Mock()
    monkeypatch.setattr(core.logger, "exception", log_exception)
    handlers: dict[int, Any] = {}
    monkeypatch.setattr(core.signal, "signal", handlers.__setitem__)
    monkeypatch.setattr(core, "EngineCoreProc", Mock(return_value=engine))
    monkeypatch.setattr(core, "SignalCallback", Mock())
    monkeypatch.setattr(core.envs, "VLLM_SM70_IDLE_CLOCK_SECONDS", 0)
    for name in (
        "maybe_register_config_serialize_by_value",
        "set_process_title",
        "maybe_init_worker_tracer",
        "decorate_logs",
        "start_watch_dog",
        "get_watch_dog",
    ):
        monkeypatch.setattr(core, name, Mock())

    if queued_failure:
        engine.input_queue.put_nowait((EngineCoreRequestType.EXECUTOR_FAILED, b""))

    def step():
        assert not queued_failure, (
            "Core stepped an executor after its failure notification"
        )
        raise RuntimeError(fault)

    busy_loop = engine.run_busy_loop

    def run():
        handlers[signal.SIGTERM](signal.SIGTERM, None)
        busy_loop()

    def cleanup(retirement_pipe):
        assert handlers[signal.SIGTERM] == signal.SIG_IGN

    engine.step_fn = step
    engine.run_busy_loop = run
    engine._shutdown_for_process_exit.side_effect = cleanup

    if fault is None:
        with pytest.raises(SystemExit) as exc:
            entry(vllm_config=engine.vllm_config)
        assert exc.value.code is None
        engine._send_engine_dead.assert_not_called()
        log_exception.assert_not_called()
    else:
        with pytest.raises(RuntimeError) as exc:
            entry(vllm_config=engine.vllm_config)
        assert str(exc.value) == fault
        engine._send_engine_dead.assert_called_once_with()
        log_exception.assert_called_once_with("EngineCore encountered a fatal error.")
    engine._shutdown_for_process_exit.assert_called_once_with(None)
