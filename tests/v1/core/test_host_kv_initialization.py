# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""An active Host KV backing is removed even when worker shutdown fails."""

import multiprocessing
import os
from pathlib import Path
from threading import Lock, Thread
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm.distributed.shutdown import ShutdownIncompleteError


@pytest.fixture
def startup(monkeypatch, tmp_path):
    from vllm.v1.engine import core
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor
    from vllm.v1.kv_offload.cpu import shared_offload_region
    from vllm.v1.kv_offload.host.region import HostRegionLayout

    layout = HostRegionLayout("startup", 4, 2, 128, (32,))
    monkeypatch.setattr(shared_offload_region, "SHARED_OFFLOAD_DIR", tmp_path)
    path = tmp_path / "vllm_offload_host_v2_startup.mmap"
    config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=16),
        cache_config=SimpleNamespace(),
        compilation_config=SimpleNamespace(
            compilation_time=0, encoder_compilation_time=0
        ),
        parallel_config=SimpleNamespace(data_parallel_rank_local=1),
        prefill_lane_config=SimpleNamespace(enabled=False),
        instance_id=layout.instance_id,
        validate_block_size=lambda: None,
    )
    kv = SimpleNamespace(num_blocks=4, kv_cache_groups=[], host_kv_layers=["layer"])
    monkeypatch.setattr(core, "initialize_owner", lambda *_: None)
    monkeypatch.setattr(core, "measure_encoder_output_widths", lambda *_: None)
    monkeypatch.setattr(core, "get_kv_cache_configs", lambda *_: [kv])
    monkeypatch.setattr(core, "generate_scheduler_kv_cache_config", lambda _: kv)
    monkeypatch.setattr(
        "vllm.v1.kv_offload.host.region.host_region_layout", lambda *_: layout
    )

    executor = MultiprocExecutor.__new__(MultiprocExecutor)
    executor._shutdown_lock = Lock()
    executor.failure_callback = None
    executor.get_kv_cache_specs = lambda: [{"layer": object()}]
    executor.determine_available_memory = lambda: [1024]
    return (
        layout,
        path,
        executor,
        lambda: core.EngineCore(config, lambda _: executor, log_stats=False),
    )


def _worker_exit(layout, open_region):
    if open_region:
        region = layout.open(0)
        region.mmap_obj[0] = 37
    os._exit(1)


@pytest.mark.parametrize(
    "open_region", [False, True], ids=["before-open", "after-open"]
)
def test_startup_worker_dies(startup, open_region):
    layout, path, executor, start = startup

    def initialize(_):
        assert path.stat().st_size == layout.num_pages * layout.row_bytes
        proc = multiprocessing.get_context("fork").Process(
            target=_worker_exit, args=(layout, open_region)
        )
        proc.start()
        try:
            proc.join(5)
            assert proc.exitcode == 1
            if open_region:
                assert path.read_bytes()[0] == 37
            raise RuntimeError("cancelled")
        finally:
            if proc.is_alive():
                proc.kill()
                proc.join()
            executor.workers = [
                SimpleNamespace(proc=proc, death_writer=None, worker_response_mq=None)
            ]

    executor.initialize_from_config = initialize
    with pytest.raises(RuntimeError, match="cancelled"):
        start()
    assert not list(path.parent.iterdir())


def test_monitor_shutdown_fails_before_startup_rollback(startup, monkeypatch):
    from vllm.v1.executor import multiproc_executor

    layout, path, executor, start = startup
    monitor_errors = []
    response_queue = Mock()

    def monitor():
        try:
            executor.start_worker_monitor(inline=True)
        except ShutdownIncompleteError as exc:
            monitor_errors.append(str(exc))

    def initialize(_):
        proc = multiprocessing.get_context("fork").Process(
            target=_worker_exit, args=(layout, True)
        )
        proc.start()
        try:
            proc.join(5)
            assert proc.exitcode == 1
            executor.workers = [
                SimpleNamespace(
                    proc=proc, death_writer=None, worker_response_mq=response_queue
                )
            ]
            # Inject an unreaped peer at the executor's process reaper boundary.
            thread = Thread(target=monitor)
            thread.start()
            thread.join()
            response_queue.shutdown.assert_called_once()
            assert executor._worker_shutdown_incomplete
            assert monitor_errors == ["Worker exit unconfirmed after signal escalation"]
            raise RuntimeError("cancelled")
        finally:
            if proc.is_alive():
                proc.kill()
                proc.join()

    monkeypatch.setattr(
        multiproc_executor, "reap_processes", lambda procs, *args, **kwargs: procs
    )
    executor.initialize_from_config = initialize
    with pytest.raises(RuntimeError, match="cancelled"):
        start()
    with pytest.raises(FileNotFoundError):
        layout.open(1)
    assert not list(path.parent.iterdir())


def test_startup_rolls_back_after_worker_rpc_succeeds(startup, monkeypatch):
    from vllm.v1.engine import core

    _, path, executor, start = startup
    executor.initialize_from_config = Mock()

    def fail_scheduler_setup(_):
        executor.initialize_from_config.assert_called_once()
        assert path.exists()
        raise RuntimeError("injected scheduler setup failure")

    monkeypatch.setattr(core, "StructuredOutputManager", fail_scheduler_setup)
    with pytest.raises(RuntimeError, match="injected scheduler setup failure"):
        start()
    assert not list(path.parent.iterdir())


def test_startup_unlinks_while_a_worker_remains_mapped(startup):
    layout, path, executor, start = startup
    regions = []
    shutdown_state = []

    def initialize(_):
        region = layout.open(0)
        regions.append(region)
        region.mmap_obj[0] = 42
        raise RuntimeError("cancelled")

    def shutdown():
        shutdown_state.append((path.exists(), regions[0].mmap_obj[0]))
        raise ShutdownIncompleteError("Worker exit remains unconfirmed")

    executor.initialize_from_config = initialize
    executor.shutdown = Mock(side_effect=shutdown)
    try:
        with pytest.raises(RuntimeError, match="cancelled"):
            start()
        executor.shutdown.assert_called_once()
        assert shutdown_state == [(False, 42)]
        with pytest.raises(FileNotFoundError):
            layout.open(1)
        assert not list(path.parent.iterdir())
    finally:
        for region in regions:
            region.cleanup()


def test_startup_reports_unlink_failure_and_preserves_original_error(
    startup, monkeypatch
):
    from vllm.v1.kv_offload.host import region

    layout, path, executor, start = startup

    def fail_unlink(self, *args, **kwargs):
        assert self == path
        raise PermissionError("injected unlink failure")

    log = Mock()
    executor.initialize_from_config = Mock(side_effect=RuntimeError("cancelled"))
    executor.shutdown = Mock()
    with monkeypatch.context() as scoped:
        scoped.setattr(Path, "unlink", fail_unlink)
        scoped.setattr(region.logger, "exception", log)
        with pytest.raises(RuntimeError, match="cancelled"):
            start()
    executor.shutdown.assert_called_once()
    [call] = log.call_args_list
    message = call.args[0] % call.args[1:]
    assert f"{path} (configured size {layout.num_pages * layout.row_bytes} bytes)" in (
        message
    )
    assert "confirming the worker processes have exited" in message
    assert f"rm -f {path}" in message
    path.unlink()
