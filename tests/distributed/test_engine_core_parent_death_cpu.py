# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import multiprocessing
import queue
import signal
import time
from contextlib import nullcontext, suppress
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import psutil
import pytest

from vllm.utils.process_reaping import notify_process_retired
from vllm.v1.engine import EngineCoreRequestType, core, utils

_RUN_CORE = core.EngineCoreProc.run_engine_core


class _CPUCore(core.EngineCoreProc):
    def __init__(self, *, vllm_config, **kwargs):
        self.path = Path(vllm_config.test_path)
        self.rank = vllm_config.parallel_config.data_parallel_index
        self.input_queue: queue.Queue[tuple[EngineCoreRequestType, Any]]
        self.input_queue = queue.Queue()
        self.shutdown_state = core.EngineShutdownState.RUNNING
        self._shutdown_requested_at = None
        self.vllm_config = vllm_config
        self.mode = vllm_config.test_mode
        self.engines_running = False
        self.batch_queue = None
        self.scheduler = Mock(host_history_pool=None)
        self.scheduler.has_requests.return_value = self.mode in ("active", "draining")
        self.scheduler.get_num_unfinished_requests.return_value = int(
            self.scheduler.has_requests.return_value
        )
        self.scheduler.finish_requests.side_effect = self.finish_requests
        if self.mode == "startup":
            try:
                (self.path / f"ready-{self.rank}").touch()
                while True:
                    signal.pause()
            finally:
                (self.path / f"rollback-{self.rank}").touch()

    def finish_requests(self, request_ids, status):
        assert request_ids is None
        assert status is core.RequestStatus.FINISHED_ABORTED
        self.scheduler.has_requests.return_value = False
        (self.path / f"aborted-{self.rank}").touch()
        return []

    def run_busy_loop(self):
        if self.mode == "draining":
            signal.raise_signal(signal.SIGTERM)
            assert self.input_queue.get() == (EngineCoreRequestType.WAKEUP, None)
            assert self._handle_shutdown()
            self.scheduler.finish_requests.assert_not_called()
        (self.path / f"ready-{self.rank}").touch()
        if self.mode == "draining":
            # The first TERM already woke the actual loop. A later owner
            # death must also abort requests when there is no second wakeup.
            while self._handle_shutdown():
                time.sleep(0.01)
        else:
            assert self.input_queue.get() == (EngineCoreRequestType.WAKEUP, None)
            assert not self._handle_shutdown()
        raise SystemExit

    def _shutdown_for_process_exit(self, retirement_pipe):
        (self.path / f"retired-{self.rank}").touch()
        notify_process_retired(retirement_pipe)


def _run_core(**kwargs):
    with (
        patch.object(core, "EngineCoreProc", _CPUCore),
        patch.object(core, "DPEngineCoreProc", _CPUCore),
        patch.object(core, "maybe_register_config_serialize_by_value"),
        patch.object(core, "set_process_title"),
        patch.object(core, "maybe_init_worker_tracer"),
        patch.object(core, "decorate_logs"),
        patch.object(core, "start_watch_dog"),
    ):
        _RUN_CORE(**kwargs)


def _api_owner(info, method, path, mode):
    ctx = multiprocessing.get_context(method)
    config = SimpleNamespace(
        test_path=path,
        test_mode=mode,
        parallel_config=SimpleNamespace(
            data_parallel_size=2 if mode == "moe" else 1,
            numa_bind=False,
            use_ray=False,
        ),
        model_config=SimpleNamespace(is_moe=mode == "moe"),
        kv_transfer_config=None,
        shutdown_timeout=10,
        shutdown_reap_timeout=0,
        watchdog_config=None,
    )
    with (
        patch.object(core.EngineCoreProc, "run_engine_core", _run_core),
        patch.object(utils, "get_mp_context", return_value=ctx),
        patch.object(utils, "set_device_control_env_var", return_value=nullcontext()),
        patch.object(
            utils.numa_utils, "configure_subprocess", return_value=nullcontext()
        ),
    ):
        manager = utils.CoreEngineProcManager(2, 0, 0, config, True, "", None, False)
    info.send([proc.pid for proc in manager.processes])
    info.close()
    while True:
        signal.pause()


def _wait_for(predicate, timeout=10):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(0.02)


def _terminated(proc):
    try:
        return not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


@pytest.mark.parametrize(
    ("method", "mode"),
    [
        ("fork", "idle"),
        ("spawn", "idle"),
        ("fork", "startup"),
        ("fork", "active"),
        ("fork", "draining"),
        ("fork", "moe"),
    ],
)
def test_local_core_owner_sigkill(method, mode, tmp_path):
    ctx = multiprocessing.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    owner = ctx.Process(target=_api_owner, args=(writer, method, str(tmp_path), mode))
    cores = []
    owner.start()
    writer.close()
    try:
        assert reader.poll(120), "API owner did not report its Core processes"
        cores = [psutil.Process(pid) for pid in reader.recv()]
        _wait_for(
            lambda: all((tmp_path / f"ready-{rank}").exists() for rank in (0, 1)),
            timeout=120,
        )
        owner.kill()
        owner.join(5)
        assert owner.exitcode == -signal.SIGKILL
        if mode == "moe":
            # Without a group coordinator we leave the live ranks to their
            # supervisor, which can request shutdown for both ranks together.
            time.sleep(0.5)
            assert not any(_terminated(proc) for proc in cores)
            for proc in cores:
                proc.send_signal(signal.SIGTERM)
        completed = "rollback" if mode == "startup" else "retired"
        if mode in ("active", "draining"):
            _wait_for(
                lambda: all((tmp_path / f"aborted-{rank}").exists() for rank in (0, 1)),
                timeout=5,
            )
        _wait_for(
            lambda: all((tmp_path / f"{completed}-{rank}").exists() for rank in (0, 1)),
            timeout=5,
        )
        _wait_for(lambda: all(_terminated(proc) for proc in cores))
    finally:
        if owner.is_alive():
            owner.kill()
            owner.join(5)
        for proc in cores:
            if not _terminated(proc):
                with suppress(psutil.NoSuchProcess):
                    proc.kill()
        reader.close()
        owner.close()
