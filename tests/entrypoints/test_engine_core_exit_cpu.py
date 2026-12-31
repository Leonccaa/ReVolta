# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import logging
import multiprocessing
import os
import signal
import threading
import weakref
from contextlib import contextmanager
from multiprocessing import connection
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import uvicorn
import uvloop
import zmq
from fastapi import FastAPI

from vllm.entrypoints.launcher import serve_http, terminate_if_errored
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.core import EngineCoreProc
from vllm.v1.engine.core_client import AsyncMPClient, BackgroundResources
from vllm.v1.engine.exceptions import EngineDeadError
from vllm.v1.engine.output_processor import OutputProcessor
from vllm.v1.engine.utils import CoreEngineProcManager
from vllm.v1.utils import wait_for_completion_or_failure


def _wait_to_exit(reader):
    os._exit(reader.recv())


@contextmanager
def _local_cores(*names):
    context = multiprocessing.get_context("fork")
    manager = CoreEngineProcManager.__new__(CoreEngineProcManager)
    manager.processes = []
    manager.retirements = {}
    manager._reap_timeout = 0
    manager.manager_stopped = threading.Event()
    manager.failed_procs = {}
    manager._parent_death_writer = MagicMock()
    manager._finalizer = weakref.finalize(manager, lambda: None)
    writers = []
    try:
        for name in names:
            reader, writer = context.Pipe(duplex=False)
            proc = context.Process(name=name, target=_wait_to_exit, args=(reader,))
            proc.start()
            reader.close()
            writers.append(writer)
            manager.processes.append(proc)
        yield manager, writers
    finally:
        manager.shutdown(timeout=0)
        for writer, proc in zip(writers, manager.processes):
            writer.close()
            proc.join(5)
            proc.close()


@pytest.mark.parametrize(
    "code, clean",
    [
        (0, True),
        (-signal.SIGTERM, True),
        (143, True),
        (7, False),
        (-signal.SIGKILL, False),
    ],
)
def test_rust_supervisor_checks_shutdown_status(code, clean):
    from vllm.entrypoints.cli.serve import _check_shutdown_status

    with _local_cores("core") as (manager, writers):
        proc = manager.processes[0]
        if code < 0:
            os.kill(proc.pid, -code)
        else:
            writers[0].send(code)
        proc.join(5)
        assert proc.exitcode == code

        if clean:
            _check_shutdown_status(manager)
        else:
            with pytest.raises(RuntimeError, match=f"core .*exit code {code}"):
                _check_shutdown_status(manager)


def test_multi_api_reports_only_observed_core_exit_codes():
    with _local_cores("exit", "signal", "clean", "peer") as (manager, writers):
        exited, killed, clean, peer = manager.processes
        writers[0].send(7)
        killed.kill()
        writers[2].send(0)
        # All three exits must be ready before the monitor's first wait.
        for proc in (exited, killed, clean):
            assert connection.wait([proc.sentinel], timeout=10)

        with pytest.raises(RuntimeError) as exc:
            wait_for_completion_or_failure(SimpleNamespace(processes=[]), manager)

        assert "exit (exit code 7)" in str(exc.value)
        assert f"signal (exit code {-signal.SIGKILL})" in str(exc.value)
        assert "clean" not in str(exc.value)
        assert "peer" not in str(exc.value)
        assert manager.failed_procs == {"exit": 7, "signal": -signal.SIGKILL}
        assert peer.exitcode == -signal.SIGTERM


@pytest.mark.parametrize(
    "outcome",
    [
        "observed",
        "message",
        "sigterm",
        "sigterm_with_failure",
        "sigterm_after_core_exit",
        "clean",
        "keep_alive",
        "multi_worker",
    ],
)
def test_http_engine_core_exit(monkeypatch, caplog, outcome):
    monkeypatch.setenv(
        "VLLM_KEEP_ALIVE_ON_ENGINE_DEATH", str(int(outcome == "keep_alive"))
    )
    monkeypatch.setattr(logging.getLogger("vllm"), "propagate", True)
    caplog.set_level(logging.ERROR, logger="vllm.entrypoints.launcher")

    async def run(manager, writer):
        core = AsyncMPClient.__new__(AsyncMPClient)
        core.resources = BackgroundResources(
            ctx=zmq.Context(),
            engine_manager=None if outcome == "multi_worker" else manager,
        )
        core._finalizer = weakref.finalize(core, core.resources)
        client = AsyncLLM.__new__(AsyncLLM)
        client.engine_core = core
        client._client_count = 2 if outcome == "multi_worker" else 1
        client.vllm_config = SimpleNamespace(
            shutdown_timeout=0, shutdown_engine_grace=5
        )
        client.output_processor = OutputProcessor(None, log_stats=False)
        client.output_handler = None
        if outcome not in ("sigterm", "clean"):
            client.output_handler = asyncio.create_task(asyncio.sleep(0))
            await client.output_handler

        async def wait_for_engine_death():
            while not core.resources.engine_dead:
                await asyncio.sleep(0.01)

        async def serve(server, sockets=None):
            server.started = True
            if outcome.startswith("sigterm"):
                if outcome == "sigterm_with_failure":
                    frame = zmq.Frame(EngineCoreProc.ENGINE_CORE_DEAD)
                    with pytest.raises(EngineDeadError):
                        core.resources.validate_alive([frame])
                elif outcome == "sigterm_after_core_exit":
                    writer.send(7)
                    proc = manager.processes[0]
                    assert connection.wait([proc.sentinel], timeout=10)
                    assert proc.pid is not None
                    os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT)
                signal.raise_signal(signal.SIGTERM)
                await asyncio.Future()
            elif outcome == "observed":
                core.start_engine_core_monitor()
                writer.send(7)
                await asyncio.wait_for(wait_for_engine_death(), timeout=15)
            elif outcome in ("message", "keep_alive", "multi_worker"):
                frame = zmq.Frame(EngineCoreProc.ENGINE_CORE_DEAD)
                with pytest.raises(EngineDeadError):
                    core.resources.validate_alive([frame])
            terminate_if_errored(server, client)
            assert server.should_exit is (outcome not in ("clean", "keep_alive"))

        async def shutdown_http(server):
            pass

        monkeypatch.setattr(uvicorn.Server, "serve", serve)
        monkeypatch.setattr(uvicorn.Server, "shutdown", shutdown_http)
        app = FastAPI()
        app.state.engine_client = client
        try:
            shutdown = await asyncio.wait_for(serve_http(app, sock=None, port=0), 20)
        finally:
            # Match run_server_worker: clean up the engine before awaiting shutdown.
            client.shutdown(timeout=0)
            core.resources.ctx.term()
        assert core.resources.engine_dead
        await shutdown

    with _local_cores("EngineCore") as (manager, (writer,)):
        if outcome in (
            "observed",
            "message",
            "sigterm_with_failure",
            "sigterm_after_core_exit",
        ):
            with pytest.raises(SystemExit) as exc:
                uvloop.run(run(manager, writer))
            assert exc.value.code == 1
            if outcome in ("observed", "sigterm_after_core_exit"):
                assert "EngineCore (exit code 7)" in caplog.text
            else:
                assert "EngineCore reported a fatal error" in caplog.text
                assert "exit code" not in caplog.text
                assert manager.processes[0].exitcode < 0
                assert not manager.failed_procs
        else:
            uvloop.run(run(manager, writer))
            assert not manager.failed_procs
