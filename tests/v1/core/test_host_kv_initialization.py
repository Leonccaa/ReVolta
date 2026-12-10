# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""An active Host KV backing is removed even when worker shutdown fails."""

import multiprocessing
import os
import signal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from vllm.distributed.shutdown import ShutdownIncompleteError
from vllm.v1.engine import core
from vllm.v1.kv_offload.host.region import HostRegionLayout, HostRegionOwner


@pytest.fixture
def startup(monkeypatch, request):
    layout = HostRegionLayout(uuid4().hex, 4, 2, 128, (32,))
    path = Path(f"/dev/shm/vllm_offload_host_v2_{layout.instance_id}.mmap")
    request.addfinalizer(lambda: path.unlink(missing_ok=True))
    config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=16),
        cache_config=SimpleNamespace(),
        compilation_config=SimpleNamespace(
            compilation_time=0, encoder_compilation_time=0
        ),
        parallel_config=SimpleNamespace(
            data_parallel_rank_local=1, data_parallel_size=1, numa_bind=False
        ),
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

    executor = SimpleNamespace(
        get_kv_cache_specs=lambda: [{"layer": object()}],
        determine_available_memory=lambda: [1024],
        initialize_from_config=Mock(),
        shutdown=Mock(),
    )
    return layout, path, executor, config


def test_sigterm_unlinks_before_scheduler_mapping(startup, monkeypatch):
    _, path, executor, config = startup

    def stop_before_scheduler(_):
        assert path.exists()
        os.kill(os.getpid(), signal.SIGTERM)
        pytest.fail("SIGTERM did not stop startup")

    def init_engine(engine, vllm_config, engine_index):
        core.EngineCore.__init__(
            engine, vllm_config, lambda _: executor, log_stats=False
        )

    def run():
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        core.EngineCoreProc.run_engine_core(vllm_config=config)

    monkeypatch.setattr(core.EngineCoreProc, "__init__", init_engine)
    monkeypatch.setattr(core, "StructuredOutputManager", stop_before_scheduler)
    proc = multiprocessing.get_context("fork").Process(target=run)
    proc.start()
    try:
        proc.join(10)
        assert not path.exists()
        assert proc.exitcode == 128 + signal.SIGTERM
    finally:
        if proc.is_alive():
            proc.kill()
            proc.join()


def test_startup_rolls_back_after_worker_rpc_succeeds(startup, monkeypatch):
    _, path, executor, config = startup

    def fail_scheduler_setup(_):
        executor.initialize_from_config.assert_called_once()
        assert path.exists()
        raise RuntimeError("injected scheduler setup failure")

    monkeypatch.setattr(core, "StructuredOutputManager", fail_scheduler_setup)
    with pytest.raises(RuntimeError, match="injected scheduler setup failure"):
        core.EngineCore(config, lambda _: executor, log_stats=False)
    assert not path.exists()


def test_startup_unlinks_while_a_worker_remains_mapped(startup):
    layout, path, executor, config = startup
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
            core.EngineCore(config, lambda _: executor, log_stats=False)
        executor.shutdown.assert_called_once()
        assert shutdown_state == [(False, 42)]
        with pytest.raises(FileNotFoundError):
            layout.open(1)
        assert not path.exists()
    finally:
        for region in regions:
            region.cleanup()


def test_startup_preserves_error_when_cleanup_is_interrupted(startup, monkeypatch):
    _, _, executor, config = startup
    startup_error = RuntimeError("cancelled")
    executor.initialize_from_config.side_effect = startup_error

    cleanup = Mock(side_effect=KeyboardInterrupt)
    monkeypatch.setattr(HostRegionOwner, "cleanup", cleanup)
    log = Mock()
    monkeypatch.setattr(core.logger, "exception", log)
    with pytest.raises(RuntimeError, match="cancelled") as error:
        core.EngineCore(config, lambda _: executor, log_stats=False)

    assert error.value is startup_error
    cleanup.assert_called_once()
    executor.shutdown.assert_called_once()
    log.assert_called_once_with("Host KV cleanup failed during startup")
