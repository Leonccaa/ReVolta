# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""An engine core process that fails after its executor started still exits.

A ready worker ignores SIGTERM and leaves only when the death pipe closes. When
the engine core's startup raises after the executor is built (for example the
KV cache plan does not fit), the multiprocessing child exits through
``util._exit_function``, which joins its children without a timeout and does
not run atexit. Without a shutdown there, the engine and its workers wait on
each other and the API server waits on the engine forever.
"""

import multiprocessing
import os
import signal
import threading
from contextlib import suppress
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm.v1.executor import multiproc_executor as mp


def _ready_worker(death_reader, ready):
    # What a ready WorkerProc does: ignore SIGTERM, leave on death-pipe EOF.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    ready.send("ready")
    with suppress(EOFError):
        death_reader.recv()


def _engine_core_that_fails_to_start(report):
    context = multiprocessing.get_context("fork")
    death_reader, death_writer = context.Pipe(duplex=False)
    ready_reader, ready_writer = context.Pipe(duplex=False)
    worker = context.Process(
        target=_ready_worker, args=(death_reader, ready_writer), daemon=True
    )
    worker.start()
    death_reader.close()
    ready_writer.close()
    assert ready_reader.recv() == "ready"

    executor = mp.MultiprocExecutor.__new__(mp.MultiprocExecutor)
    executor._shutdown_lock = threading.Lock()
    executor.vllm_config = SimpleNamespace(shutdown_timeout=5)
    # Run the real _init_executor up to its exit hook; stop before workers start.
    with (
        patch.object(mp.MultiprocExecutor, "_get_parallel_sizes", side_effect=KeyError),
        suppress(KeyError),
    ):
        executor._init_executor()
    executor.workers = [
        mp.WorkerProcHandle(
            proc=worker,
            rank=0,
            worker_response_mq=None,
            peer_worker_response_mqs=[],
            death_writer=death_writer,
        )
    ]
    report.send(worker.pid)
    report.close()
    # The engine core's startup error after the executor is built.
    raise RuntimeError("KV cache planning failed")


@pytest.mark.skip_global_cleanup
def test_failed_engine_core_startup_exits_and_reaps_ready_workers():
    context = multiprocessing.get_context("spawn")
    reader, writer = context.Pipe(duplex=False)
    engine = context.Process(target=_engine_core_that_fails_to_start, args=(writer,))
    engine.start()
    writer.close()
    worker_pid = None
    try:
        assert reader.poll(60), "engine child did not start its worker"
        worker_pid = reader.recv()
        engine.join(20)
        assert engine.exitcode == 1, "engine core did not exit after startup failed"
        try:
            os.kill(worker_pid, 0)
        except ProcessLookupError:
            pass
        else:
            raise AssertionError("ready worker outlived the engine core")
    finally:
        # Only this test's own processes are eligible for cleanup.
        if engine.is_alive():
            engine.kill()
            engine.join(5)
        if worker_pid is not None:
            with suppress(ProcessLookupError):
                os.kill(worker_pid, signal.SIGKILL)
        reader.close()
        engine.close()
