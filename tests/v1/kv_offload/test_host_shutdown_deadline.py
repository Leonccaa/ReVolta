# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One monotonic budget across request drain, worker control and tiering IO."""

import os
import time
from contextlib import nullcontext
from pathlib import Path
from queue import Queue
from threading import Event, Thread
from types import SimpleNamespace
from uuid import uuid4

import pytest


@pytest.mark.parametrize("timeout", [0, 3, 30])
def test_request_time_is_shared_and_repeated_signals_do_not_extend_it(
    monkeypatch, timeout
):
    from vllm.v1.engine import core

    now = [100.0]
    monkeypatch.setattr(core.time, "monotonic", lambda: now[0])
    engine = core.EngineCoreProc.__new__(core.EngineCoreProc)
    engine.vllm_config = SimpleNamespace(shutdown_timeout=timeout)
    engine.shutdown_state = core.EngineShutdownState.RUNNING
    assert engine.shutdown_deadline() is None
    engine.request_shutdown()
    assert engine.shutdown_state == core.EngineShutdownState.REQUESTED
    assert engine.shutdown_deadline() == 100 + timeout - 5
    now[0] += 12
    engine.request_shutdown()
    assert engine._shutdown_requested_at == 100
    assert engine.shutdown_deadline() == 100 + timeout - 5


def test_tiering_uses_scheduler_deadline_and_never_unlinks_live_io():
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
        OffloadingConnector,
    )
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.kv_offload.host.region import HostRegionLayout, HostRegionOwner
    from vllm.v1.kv_offload.tiering.fs.manager import FileSystemTierManager
    from vllm.v1.kv_offload.tiering.fs.thread_pool import DualQueueThreadPool
    from vllm.v1.kv_offload.tiering.manager import TieringOffloadingManager

    layout = HostRegionLayout(uuid4().hex, 4, 1, 128, ())
    owner = HostRegionOwner(layout)
    region = layout.open(0)
    gate, entered, finished = Event(), Event(), Event()
    released = []
    errors = []
    tier = FileSystemTierManager.__new__(FileSystemTierManager)
    tier._pool = DualQueueThreadPool(0, 1, drain_timeout_s=30)
    tier._cache = SimpleNamespace(release=lambda: released.append("cache"))
    tier._closed = False
    tier.tier_type = "fs"

    def io():
        entered.set()
        gate.wait()

    tier._pool.enqueue_store(1, 1, [io])
    assert entered.wait(1)
    manager = TieringOffloadingManager.__new__(TieringOffloadingManager)
    manager._delayed = {}
    manager.secondary_tiers = [tier]
    manager.primary_tier = SimpleNamespace(shutdown=lambda: released.append("primary"))
    connector_scheduler = OffloadingConnectorScheduler.__new__(
        OffloadingConnectorScheduler
    )
    connector_scheduler.manager = manager
    connector = OffloadingConnector.__new__(OffloadingConnector)
    connector.connector_worker = None
    connector.connector_scheduler = connector_scheduler
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.kv_event_publisher = scheduler.ec_connector = None
    scheduler.connector = connector
    scheduler.host_region = owner
    deadline = time.monotonic() + 0.1

    def shutdown():
        try:
            scheduler.shutdown(deadline=deadline)
        except Exception as error:
            errors.append(error)
        finally:
            finished.set()

    thread = Thread(target=shutdown, daemon=True)
    thread.start()
    try:
        assert finished.wait(1), "tier drain hung beyond the shared deadline"
        assert errors and isinstance(errors[0], TimeoutError)
        assert manager._shutdown_deadline == tier._shutdown_deadline == deadline
        assert not released and not tier._closed
        assert scheduler.host_region is owner
        assert Path(owner.mmap_path).exists()
        assert region.fd is not None and region.mmap_obj is not None
    finally:
        gate.set()
        thread.join(2)
        tier._pool.shutdown()
        tier.shutdown()
        region.cleanup()
        owner.cleanup()


def _host_engine(monkeypatch, core, timeout, executor, scheduler):
    monkeypatch.setattr(core, "cleanup_dist_env_and_memory", lambda: None)
    engine = core.EngineCoreProc.__new__(core.EngineCoreProc)
    engine.vllm_config = SimpleNamespace(shutdown_timeout=timeout)
    engine.scheduler = scheduler
    engine.model_executor = executor
    engine.structured_output_manager = SimpleNamespace(clear_backend=lambda: None)
    engine.batch_queue = []
    return engine


def _region_engine(monkeypatch, executor, events, timeout=5.1):
    """An engine whose scheduler and one worker map a real unlinked region."""
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine import core
    from vllm.v1.kv_offload.host.page_table import HostPageTable
    from vllm.v1.kv_offload.host.region import HostRegionLayout, HostRegionOwner

    monkeypatch.setattr(
        core.logger, "info", lambda msg, *args: events.append(msg % args)
    )
    layout = HostRegionLayout(uuid4().hex, 4, 1, 128, ())
    owner = HostRegionOwner(layout)
    worker = layout.open(0)
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.kv_event_publisher = scheduler.connector = None
    scheduler.ec_connector = scheduler.host_kv_ssd = None
    scheduler.host_history_pool = SimpleNamespace(host_pages=HostPageTable(2))
    scheduler.host_region = layout.open(None)
    scheduler.host_region.unlink()
    assert not Path(owner.mmap_path).exists()
    engine = _host_engine(monkeypatch, core, timeout, executor, scheduler)
    engine._host_kv_drained = True

    def stop_worker():
        # The worker's release must not be the last: the scheduler still
        # holds the populated backing.
        worker.cleanup()
        backing = os.fstat(scheduler.host_region.fd)
        events.append(f"worker-released(nlink={backing.st_nlink})")
        assert backing.st_blocks > 0

    return engine, scheduler, stop_worker


def _steps(events):
    return [e.split()[1] if e.startswith("Shutdown step=") else e for e in events]


def test_engine_releases_host_region_after_executor_stop(monkeypatch):
    events: list[str] = []
    executor = SimpleNamespace()
    engine, scheduler, stop_worker = _region_engine(monkeypatch, executor, events)
    executor.shutdown = stop_worker
    mapping = scheduler.host_region.mmap_obj

    engine.shutdown()

    assert _steps(events) == [
        "step=scheduler-shutdown",
        "worker-released(nlink=0)",
        "step=model-executor-shutdown",
        "step=host-kv-release",
        "step=dist-env-cleanup",
    ]
    assert scheduler.host_region is None
    assert mapping.closed
    assert engine._resources_shutdown_complete


@pytest.mark.parametrize("multiproc", [True, False])
def test_process_exit_releases_host_region_after_retirement_receipt(
    monkeypatch, multiproc
):
    import multiprocessing

    from vllm.utils.process_reaping import ProcessRetirement
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor
    from vllm.v1.executor.uniproc_executor import UniProcExecutor

    events: list[str] = []
    cls = MultiprocExecutor if multiproc else UniProcExecutor
    executor = cls.__new__(cls)
    engine, scheduler, stop_worker = _region_engine(monkeypatch, executor, events)
    reader, writer = multiprocessing.Pipe(duplex=False)
    receipt = ProcessRetirement(reader)
    mapping = scheduler.host_region.mmap_obj
    release = scheduler.release_host_region

    def stop():
        assert mapping.closed
        if multiproc:
            assert executor._defer_worker_reap
            events.append("executor-stop")
        stop_worker()

    releasing = Event()
    reaped = Event()

    def reap():
        assert releasing.wait(5)
        events.append("reap")
        reaped.set()

    def release_after_receipt():
        assert receipt.observe()
        events.append("release")
        if multiproc:
            releasing.set()
            assert reaped.wait(5)
        release()

    executor.shutdown = stop
    executor.reap_workers = reap
    scheduler.release_host_region = release_after_receipt
    try:
        engine._shutdown_for_process_exit(writer)
        engine.shutdown()
    finally:
        reader.close()
        writer.close()

    if multiproc:
        # The workers unmap before retirement. Reaping proceeds even when
        # the core's last close blocks.
        expected = [
            "step=scheduler-shutdown",
            "executor-stop",
            "worker-released(nlink=0)",
            "step=model-executor-shutdown",
            "step=dist-env-cleanup",
            "release",
            "reap",
            "step=host-kv-release",
        ]
    else:
        # The in-process worker releases its mapping in the executor stop.
        expected = [
            "step=scheduler-shutdown",
            "worker-released(nlink=0)",
            "step=model-executor-shutdown",
            "step=dist-env-cleanup",
            "release",
            "step=host-kv-release",
        ]
    assert _steps(events) == expected
    assert scheduler.host_region is None
    assert mapping.closed


def test_incomplete_process_exit_keeps_host_region(monkeypatch):
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor

    events: list[str] = []
    executor = MultiprocExecutor.__new__(MultiprocExecutor)
    engine, scheduler, stop_worker = _region_engine(
        monkeypatch, executor, events, timeout=0
    )
    region = scheduler.host_region

    def quarantined(**_):
        raise TimeoutError("Host KV SSD shutdown quarantined; retaining region")

    scheduler.shutdown = quarantined
    executor.shutdown = lambda: events.append("executor-stop")
    executor.reap_workers = lambda: events.append("reap")
    try:
        engine._shutdown_for_process_exit(None)
        assert not getattr(engine, "_resources_shutdown_complete", False)
        assert _steps(events)[-1] == "reap"
        assert "step=host-kv-release" not in _steps(events)
        assert scheduler.host_region is region
        assert not region.mmap_obj.closed
    finally:
        stop_worker()
        region.cleanup()


def test_slow_executor_stop_cannot_skip_ssd_final_flush(monkeypatch):
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine import core
    from vllm.v1.kv_offload.host import persist
    from vllm.v1.kv_offload.host.page_table import HostPageTable

    events = []
    logs = []
    monkeypatch.setattr(core.logger, "info", lambda msg, *args: logs.append(msg % args))
    monkeypatch.setattr(
        persist, "run_final_flush", lambda ssd, plan, now: events.append("flush")
    )
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.kv_event_publisher = scheduler.connector = None
    scheduler.ec_connector = scheduler.host_region = None
    scheduler.host_history_pool = SimpleNamespace(host_pages=HostPageTable(2))
    scheduler.host_kv_ssd = SimpleNamespace(
        options={"shutdown_flush_timeout_s": 10.0},
        clock=time.monotonic,
        close=lambda deadline: events.append("ssd-close"),
        quarantined=False,
    )

    def slow_stop():
        # Host-memory release outlives the shared deadline (t0 + 0.1 s).
        time.sleep(0.3)
        events.append("executor-stop")

    executor = SimpleNamespace(shutdown=slow_stop)
    engine = _host_engine(monkeypatch, core, 5.1, executor, scheduler)
    engine._host_kv_drained = True
    engine.shutdown()
    assert events == ["flush", "ssd-close", "executor-stop"]
    assert not any("final write-back skipped" in message for message in logs)
    assert executor._worker_shutdown_requested_at == engine._shutdown_requested_at
    assert not getattr(engine, "_host_kv_quarantined", False)
    assert engine._resources_shutdown_complete


@pytest.mark.parametrize("timeout", [0, 3])
def test_expired_host_drain_stops_multiproc_without_flushing(monkeypatch, timeout):
    from vllm.v1.engine import core
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor
    from vllm.v1.kv_offload.host.page_table import HostPageTable
    from vllm.v1.spec_decode.lookup_shutdown import LookupStatsShutdown
    from vllm.v1.spec_decode.lookup_stats import (
        LookupStatsAccumulator,
        LookupStatsRegistration,
    )

    events = []
    logs = []
    errors = []
    monkeypatch.setattr(core.logger, "info", lambda msg, *args: logs.append(msg % args))
    executor = MultiprocExecutor.__new__(MultiprocExecutor)
    executor.collective_rpc = lambda *a, **k: events.append("drain")
    executor.shutdown = lambda: events.append(
        f"executor-stop(defer={executor._defer_worker_reap})"
    )
    executor.reap_workers = lambda: events.append("reap-retired")
    scheduler = SimpleNamespace(
        host_history_pool=SimpleNamespace(host_pages=HostPageTable(2)),
        shutdown=lambda **_: events.append("flush"),
        get_num_unfinished_requests=lambda: 0,
        finish_requests=lambda *a: [],
        requests={},
    )
    engine = _host_engine(monkeypatch, core, timeout, executor, scheduler)
    engine.lookup_stats = LookupStatsAccumulator(
        LookupStatsRegistration(0, "owner", "generation", 0)
    )
    engine.lookup_stats_shutdown = LookupStatsShutdown(engine)
    engine.shutdown_state = core.EngineShutdownState.REQUESTED
    for level in ("error", "exception"):
        monkeypatch.setattr(core.logger, level, lambda msg, *a: errors.append(msg % a))
    assert engine._handle_shutdown() is False
    expected = (
        pytest.raises(TimeoutError, match="before rank-drain")
        if timeout
        else nullcontext()
    )
    with expected:
        # The real process-exit path, which defers worker reaping and only
        # reaches reap_workers() when shutdown() returns.
        engine._shutdown_for_process_exit(None)
    # Workers are reaped in the stop itself, so a positive timeout that skips
    # reap_workers() leaves no retired worker unreaped.
    assert events == ["executor-stop(defer=False)"] + (
        [] if timeout else ["reap-retired"]
    )
    assert executor._worker_shutdown_requested_at == engine._shutdown_requested_at
    receipt = engine.lookup_stats_shutdown.receipt
    assert receipt is not None and not receipt.isolated and receipt.transport_retired
    skip_log = (
        "Host KV final write-back skipped because --shutdown-timeout is 0; "
        "unwritten pages will miss after restart. To preserve them, set a "
        "positive timeout (recommended: 20 seconds)."
    )
    assert (skip_log in logs) == (timeout == 0)
    assert bool(errors) == (timeout > 0)
    assert engine._host_kv_quarantined
    assert not getattr(engine, "_resources_shutdown_complete", False)


def test_positive_budget_exhaustion_logs_and_aborts_clients(monkeypatch):
    from vllm.v1.engine import FinishReason, core

    logs = []
    monkeypatch.setattr(core.logger, "info", lambda msg, *args: logs.append(msg % args))
    monkeypatch.setattr(
        core.logger, "error", lambda msg, *args: logs.append(msg % args)
    )
    # A positive timeout below the 5 s margin leaves no time to drain. There is
    # no finish_requests() here: the exit must not change the scheduler state.
    requests = {
        name: SimpleNamespace(
            request_id=name, client_index=client, is_finished=lambda done=done: done
        )
        for name, client, done in (("a", 0, False), ("b", 1, False), ("c", 0, True))
    }
    scheduler = SimpleNamespace(
        host_history_pool=object(),
        get_num_unfinished_requests=lambda: 2,
        requests=requests,
    )
    engine = _host_engine(monkeypatch, core, 3, None, scheduler)
    engine.output_queue = Queue()
    engine.shutdown_state = core.EngineShutdownState.REQUESTED

    assert engine._handle_shutdown() is False
    aborts = [engine.output_queue.get_nowait() for _ in range(2)]
    assert engine.output_queue.empty()
    assert [
        (client, out.request_id, out.finish_reason)
        for client, outputs in aborts
        for out in outputs.outputs
    ] == [(0, "a", FinishReason.ABORT), (1, "b", FinishReason.ABORT)]
    assert "Host KV request-drain budget exhausted; entering shutdown" in logs
    assert not any("final write-back skipped" in message for message in logs)


@pytest.mark.parametrize("timeout", [0, 3, 30])
def test_requests_past_the_drain_deadline_are_aborted(monkeypatch, timeout):
    """Without Host KV, requests get the whole --shutdown-timeout, then abort."""
    from tests.v1.core.utils import create_requests, create_scheduler
    from vllm.v1.engine import FinishReason, core

    now = [100.0]
    monkeypatch.setattr(core.time, "monotonic", lambda: now[0])
    scheduler = create_scheduler()
    running, waiting = create_requests(num_requests=2, max_tokens=1000)
    scheduler.add_request(running)
    scheduler.schedule()
    scheduler.add_request(waiting)
    engine = _host_engine(monkeypatch, core, timeout, None, scheduler)
    engine.output_queue = Queue()
    engine.engines_running = False
    engine.shutdown_state = core.EngineShutdownState.RUNNING
    engine.request_shutdown()

    if timeout:
        assert engine._handle_shutdown()
        now[0] += timeout - 0.1
        # A repeated signal does not extend the deadline.
        engine.request_shutdown()
        assert engine._handle_shutdown()
        assert engine.output_queue.empty()
        assert scheduler.get_num_unfinished_requests() == 2
        now[0] += 0.1
    engine._handle_shutdown()

    client, outputs = engine.output_queue.get_nowait()
    assert client == 0
    assert {out.request_id for out in outputs.outputs} == {
        running.request_id,
        waiting.request_id,
    }
    assert all(out.finish_reason == FinishReason.ABORT for out in outputs.outputs)
    assert scheduler.get_num_unfinished_requests() == 0
    # The clients are told once, and the engine then exits.
    scheduler.finished_req_ids.clear()
    assert not engine._handle_shutdown()
    assert engine.output_queue.empty()
