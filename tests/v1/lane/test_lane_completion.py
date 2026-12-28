# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Local lane completion, including the engine's queue and scheduler boundary."""

import multiprocessing
import queue
import threading
from collections import deque
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import zmq

from tests.v1.core.test_long_context_admission import make_requests
from tests.v1.kv_connector.unit.offloading_connector.test_reset_lifecycle import TP4
from tests.v1.kv_connector.unit.offloading_connector.test_unified_lifecycle import (
    advance,
)
from tests.v1.kv_connector.unit.offloading_connector.utils import (
    request_runner,  # noqa: F401
)
from tests.v1.lane.test_lane_host_kv import (
    PROMPT,
    _admit,
    _donated,
    _lane_scheduler,
    _start,
)
from tests.v1.lane.test_lane_host_kv import _step as _host_step
from tests.v1.lane.test_lane_scheduler import (
    HOST_ROWS,
    _encoding_to_host,
    _images,
    _long,
    _output,
    _ready,
    _scheduler,
    _step,
)
from tests.v1.lane.test_prefill_lane import _runtime, _whole, tp_groups  # noqa: F401
from vllm.config import PrefillLaneConfig
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
from vllm.v1.core.sched.lane import LaneReportAggregator, PrefillLaneScheduler
from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.engine.core import EngineCoreProc, EngineShutdownState
from vllm.v1.executor.multiproc_executor import MultiprocExecutor
from vllm.v1.executor.uniproc_executor import UniProcExecutor
from vllm.v1.lane.jobs import LaneReport
from vllm.v1.lane.prefill import PrefillLane
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput
from vllm.v1.request import RequestStatus
from vllm.v1.worker.gpu_worker import Worker


def _engine(scheduler):
    core = object.__new__(EngineCoreProc)
    core.scheduler = scheduler
    core.vllm_config = scheduler.vllm_config
    core._lane_can_wait = scheduler.can_wait_for_lane
    core.engines_running = False
    core.shutdown_state = EngineShutdownState.RUNNING
    core.input_queue = queue.Queue()
    core.aborts_queue = queue.Queue()
    core.output_queue = queue.Queue()
    core.process_input_queue_block = True
    core._idle_state_callbacks = []
    core.batch_queue = None
    return core


def _future(out):
    future: Future[ModelRunnerOutput] = Future()
    future.set_result(_output(out))
    return future


@pytest.mark.parametrize("queued", [False, True])
def test_completion_wakes_main_without_polling(queued):
    scheduler = _scheduler()
    request = _long()
    scheduler.add_request(request)
    core = _engine(scheduler)
    executor = core.model_executor = Mock()
    executor.execute_model.side_effect = lambda out, non_block: _future(out)
    if queued:
        core.batch_queue = deque()
        core.batch_queue_size = 2
        core._sm70_async_cpu_trace_step = 0
        core.is_ec_consumer = True
        core.is_pooling_model = False
        step = core.step_with_batch_queue
    else:
        step = core.step
    assert not step()[1]
    assert scheduler.can_wait_for_lane()
    job_id = scheduler.lane.job_of_request[request.request_id]
    # Nothing in the input queue yet. Only a blocking wait can deliver it.
    get = core.input_queue.get

    def wake(block, timeout):
        assert block
        core._wake_for_lane(LaneReport(finished={job_id}))
        return get(timeout=1)

    core.input_queue.get = wake
    core._process_input_queue()
    assert scheduler.lane.settled(request)
    assert scheduler.current_step == 1
    assert executor.execute_model.call_count == 1
    assert not scheduler.can_wait_for_lane()
    assert request.request_id in scheduler.schedule().num_scheduled_tokens


@pytest.mark.parametrize("mode", ["wait", "keep"])
def test_pause_waits_for_lane_with_queued_requests(mode):
    scheduler = _scheduler()
    scheduler.add_request(_long())
    (job,) = _step(scheduler).lane_jobs
    core = _engine(scheduler)
    paused = core.sleep(0, mode)
    assert paused is not None and not paused.done()
    scheduler.add_request(_long("queued"))
    assert core.has_work() and scheduler.can_wait_for_lane()
    core._wake_for_lane(LaneReport(finished={job.job_id}))
    # Stop at the first idle notification, before waiting for a new add.
    core.process_input_queue_block = False
    core._process_input_queue()
    assert not core.has_work()
    core._process_input_queue()
    assert paused.done()
    core.resume_scheduler()
    assert core.has_work()


@pytest.mark.parametrize("placement", ["gpu", "lend", "shared"])
@pytest.mark.parametrize("mode", ["wait", "keep"])
def test_sleep_reclaims_settled_lane_kv_and_recomputes(placement, mode):
    if placement == "gpu":
        scheduler = _scheduler()
        request = _long()
        scheduler.add_request(request)
        (job,) = _step(scheduler).lane_jobs
    else:
        scheduler = _start(placement, 2000, by_default=False)
        assert scheduler.host_history_pool.hot_mode == placement
        (request,) = make_requests(1, PROMPT, 4)
        scheduler.add_request(request)
        (job,) = _host_step(scheduler).lane_jobs

    core = _engine(scheduler)
    core.mm_receiver_cache = None
    core.model_executor = Mock()
    paused = core.sleep(1, mode)
    assert paused is not None and not paused.done()
    core.model_executor.sleep.assert_not_called()
    core._wake_for_lane(LaneReport(finished={job.job_id}))
    core.process_input_queue_block = False
    core._process_input_queue()
    core._process_input_queue()
    paused.result(timeout=1)
    core.model_executor.sleep.assert_called_once_with(1)
    assert not scheduler.lane.jobs and not request.num_computed_tokens
    core.resume_scheduler()
    out = scheduler.schedule()
    assert request.request_id in out.preempted_req_ids
    assert request.request_id in out.num_scheduled_tokens


@pytest.mark.parametrize("pause_at", ["running", "settled", "promoted"])
def test_pause_releases_encode_only_pins_but_waits_for_save(monkeypatch, pause_at):
    scheduler, _, host = _encoding_to_host(monkeypatch)
    scheduler.ec_connector = host
    host.is_consumer = True
    scheduler.max_num_encoder_input_tokens = 1024
    scheduler.encoder_cache_manager = EncoderCacheManager(cache_size=1024)
    host._cache.alloc("A", 1, (HOST_ROWS, 32))
    _ready(host, "A")
    scheduler.add_request(_images("R", ["A", "B"]))
    (job,) = _step(scheduler).lane_jobs
    assert host._request_pins["R"] == {"A"}
    core = _engine(scheduler)
    report = LaneReport(finished={job.job_id})
    if pause_at != "running":
        core._handle_client_request(EngineCoreRequestType.WAKEUP, report)
    if pause_at == "promoted":
        _step(scheduler)
        assert not scheduler.lane.jobs and host._request_pins["R"] == {"A"}
        _ready(host, "B")
    paused = core.pause_scheduler("wait", clear_cache=False)
    if pause_at == "running":
        core._handle_client_request(EngineCoreRequestType.WAKEUP, report)
    assert not host._request_pins["R"]
    if pause_at == "promoted":
        assert paused is None
    else:
        assert paused is not None and not paused.done()
        assert core.has_work() and not scheduler.can_wait_for_lane()
        _ready(host, "B")
        core.process_input_queue_block = False
        core._process_input_queue()
        assert paused.done()
    core.resume_scheduler()
    assert _step(scheduler).num_scheduled_tokens == {"R": 200}


@pytest.mark.parametrize("placement", ["gpu", "lend", "shared"])
def test_sleep_reclaims_kv_after_lane_promotion(placement, monkeypatch):
    if placement == "gpu":
        s = _scheduler()
        request = _long()
        step = _step
    else:
        s = _start(placement, 2000, by_default=False)
        (request,) = make_requests(1, PROMPT, 4)
        step = _host_step
    s.add_request(request)
    (job,) = step(s).lane_jobs
    s.lane_report_received(LaneReport(finished={job.job_id}), None)
    # The main batch has already used the prefill budget. The request
    # leaves the lane but cannot join the running batch yet.
    with monkeypatch.context() as m:
        m.setattr(s, "_get_prefill_pressure_token_budget", lambda: 0)
        step(s)
    assert not s.lane.jobs and not s.running
    assert request.status == RequestStatus.WAITING and request.num_computed_tokens
    core = _engine(s)
    core.model_executor = Mock()
    core.mm_receiver_cache = None
    paused = core.sleep(1, "wait")
    if placement != "gpu":
        # Promotion started stores. Complete their worker receipts too.
        assert paused is not None and not paused.done()
        advance(s)
        assert not core.has_work()
        core._notify_idle_state_callbacks()
        paused.result(timeout=1)
    core.model_executor.sleep.assert_called_once_with(1)
    core.resume_scheduler()
    assert request.request_id in s.schedule().num_scheduled_tokens


def test_idle_reset_failure_replies_to_utility_caller():
    scheduler = _scheduler()
    scheduler.add_request(_long())
    (job,) = _step(scheduler).lane_jobs
    core = _engine(scheduler)
    core.model_executor = Mock()
    core._reset_caches = Mock(side_effect=RuntimeError("reset failed"))
    core._handle_client_request(
        EngineCoreRequestType.UTILITY, (0, 42, "sleep", (1, "keep"))
    )
    assert core.output_queue.empty()
    core._wake_for_lane(LaneReport(finished={job.job_id}))
    core.process_input_queue_block = False
    core._process_input_queue()
    core._process_input_queue()
    _, outputs = core.output_queue.get_nowait()
    assert outputs.utility_output.call_id == 42
    assert "reset failed" in outputs.utility_output.failure_message
    core.model_executor.sleep.assert_not_called()


@pytest.mark.parametrize("mode", ["wait", "keep"])
@pytest.mark.parametrize("lane_first", [True, False])
def test_pause_drains_lane_and_remote_load(
    request_runner,  # noqa: F811
    monkeypatch,
    mode,
    lane_first,
):
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "support_hybrid_kv_cache", lambda: True)
    h = TP4(request_runner, "single")
    s = h.sched
    config = s.vllm_config.prefill_lane_config = PrefillLaneConfig(
        enabled=True, min_prompt_tokens=257
    )
    config.resolve({})
    s.lane = PrefillLaneScheduler(
        s.vllm_config, mamba_align=False, mamba_state_block_size=4, use_eagle=False
    )
    h.miss()
    long_id = h.add(270, 1)
    (job,) = h.step().lane_jobs
    h.hit(1)
    remote_id = h.add(h.obs * 2, 2)
    h.step(complete=(True, True, True, False))
    assert s.requests[remote_id].status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert h.cs._jobs
    core = _engine(s)
    core.model_executor = Mock()
    core.mm_receiver_cache = None
    future = core.sleep(1, mode)
    assert future is not None and not future.done()
    report = LaneReport(finished={job.job_id})
    if lane_first:
        s.lane_report_received(report, None)
        assert core.has_work() and not s.can_wait_for_lane()
    h.step()
    assert h.recv_count(remote_id) == 1
    if not lane_first:
        assert core.has_work()
        s.lane_report_received(report, None)
    assert not core.has_work()
    core._notify_idle_state_callbacks()
    future.result(timeout=1)
    core.model_executor.sleep.assert_called_once_with(1)
    core.resume_scheduler()
    h.miss()
    assert h.step().num_scheduled_tokens == {long_id: 270, remote_id: 24}


def test_keep_preserves_frozen_image_pins_but_waits_for_load(monkeypatch):
    from vllm.distributed.ec_transfer.ec_connector.cpu.common import ECCPUWorkerMetadata

    scheduler, _, host = _encoding_to_host(monkeypatch)
    scheduler.ec_connector = host
    host.is_consumer = True
    scheduler.max_num_encoder_input_tokens = 1024
    scheduler.encoder_cache_manager = EncoderCacheManager(cache_size=1024)
    for key in ("A", "B"):
        host._cache.alloc(key, 1, (HOST_ROWS, 32))
    _ready(host, "A", "B")
    scheduler.max_num_scheduled_tokens = 64
    request = _images("R", ["A", "B"])
    scheduler.add_request(request)
    assert _step(scheduler).num_scheduled_tokens == {"R": 64}
    # An independent load of the same pinned image still needs its receipt.
    meta = host.build_lane_meta(request, 0, 125)
    transfer_id = meta.loads["A"][0]
    core = _engine(scheduler)
    paused = core.sleep(0, "keep")
    assert paused is not None and not paused.done() and core.has_work()
    host.update_connector_output(
        SimpleNamespace(
            ec_connector_worker_meta=ECCPUWorkerMetadata(completed_loads=[transfer_id])
        )
    )
    assert host._request_pins["R"] == {"A", "B"}
    assert not core.has_work()
    core._notify_idle_state_callbacks()
    assert paused.done()
    core.resume_scheduler()
    assert _step(scheduler).num_scheduled_tokens == {"R": 64}


@pytest.mark.parametrize("mode", ["lend", "shared"])
def test_lane_wait_skips_only_empty_steps_during_pause(mode):
    scheduler = _start(mode, 2000, by_default=False)
    scheduler.lane.max_jobs = 2
    first, second = make_requests(2, PROMPT, 4)
    scheduler.add_request(first)
    (job,) = _host_step(scheduler).lane_jobs
    scheduler.add_request(second)
    assert _host_step(scheduler).lane_jobs
    core = _engine(scheduler)
    assert core.sleep(0, "wait") is not None
    assert scheduler.can_wait_for_lane()

    # One job is still active. The return of the other's hot slots must
    # reach the workers before the engine can go back to waiting.
    scheduler.lane_report_received(LaneReport(finished={job.job_id}), None)
    assert not scheduler.can_wait_for_lane()
    roles = _host_step(scheduler).host_kv
    returned = roles.donate if mode == "lend" else roles.unlend
    assert set(job.host_hot_ids) <= set(returned)
    assert scheduler.can_wait_for_lane()

    # Inspect the actual step the engine would now skip.
    out = scheduler.schedule()
    assert not (out.num_scheduled_tokens or out.lane_jobs)
    assert not (out.finished_req_ids or out.preempted_req_ids)
    kv = out.kv_connector_metadata
    assert not (kv.load_jobs or kv.store_jobs or kv.jobs_to_flush)
    roles = out.host_kv
    assert not (roles.bindings or roles.seals or roles.donate or roles.claim)
    assert not (roles.lend or roles.unlend or roles.requests)


@pytest.mark.parametrize("mode", ["lend", "shared"])
def test_keep_drains_deferred_host_draft_writeback(monkeypatch, mode):
    from tests.v1.core import test_long_context_admission as admission
    from tests.v1.core.long_context_kv_utils import host_step_receipts, mtp_specs
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        OffloadingWorkerMetadata,
    )
    from vllm.v1.outputs import KVConnectorOutput

    make_config = admission.make_config

    def with_lane(**kwargs):
        cfg = make_config(**kwargs)
        cfg.prefill_lane_config = PrefillLaneConfig(
            enabled=True, min_prompt_tokens=5000
        )
        cfg.prefill_lane_config.resolve({})
        return cfg

    monkeypatch.setattr(admission, "make_config", with_lane)
    monkeypatch.setattr(
        admission, "mtp_specs", lambda **kw: mtp_specs(shard_draft=True, **kw)
    )
    s = admission.build(
        admission.settings(
            main_kv_placement="host", host_hot_mode=mode, hot_pool_gib="auto"
        ),
        max_num_seqs=4,
        speculative_tokens=4,
        speculative_method="mtp",
        with_connector=True,
    )
    assert s.kv_cache_config.long_context_plan.draft_main_on_host
    core = _engine(s)
    assert core.sleep(0, "keep") is None
    core.resume_scheduler()
    s.add_request(make_requests(1, 10000, 4, tag="long")[0])
    s.add_request(make_requests(1, 1665, 4, tag="main")[0])
    first = s.schedule()
    (job,) = first.lane_jobs
    (ticket,) = first.host_kv.seals
    assert first.num_scheduled_tokens == {"main0": 1665}
    # V2 reports the step and its post-draft fence on the next worker output.
    delayed = host_step_receipts(s, first)
    output = _output(first)
    output.kv_connector_output = KVConnectorOutput(
        kv_connector_worker_meta=OffloadingWorkerMetadata()
    )
    s.update_from_output(first, output)
    assert not s.connector.has_pending_transfers()

    pause = core.sleep(0, "keep")
    s.lane_report_received(LaneReport(finished={job.job_id}), None)
    pages = s.host_history_pool.host_pages
    assert pages.get(ticket.handle).ticket == ticket
    assert pause is not None and not pause.done() and core.has_work()
    second = s.schedule()
    assert not second.total_num_scheduled_tokens and not second.lane_jobs
    result = _output(second)
    result.kv_connector_output = KVConnectorOutput(
        kv_connector_worker_meta=delayed.aggregate(host_step_receipts(s, second))
    )
    s.update_from_output(second, result)
    assert pages.get(ticket.handle).ticket is None
    assert pages.watermark == second.host_kv.step
    assert not core.has_work()
    core._notify_idle_state_callbacks()
    pause.result(timeout=1)


def test_pending_control_work_prevents_lane_wait():
    scheduler = _start("shared", 2000, by_default=False)
    (request,) = make_requests(1, PROMPT, 4)
    scheduler.add_request(request)
    _host_step(scheduler)
    assert scheduler.can_wait_for_lane()
    lane = scheduler.lane
    lane.main_idle = False
    assert not scheduler.can_wait_for_lane()
    lane.main_idle = True
    # Finish and preemption IDs, EC push/poll, KV receipts (including
    # pre-reset loads), and role changes all still need the worker.
    ec = scheduler.ec_connector = Mock()
    ec.has_pending_push_work.return_value = True
    ec.needs_idle_poll.return_value = False
    assert not scheduler.can_wait_for_lane()
    ec.has_pending_push_work.return_value = False
    ec.needs_idle_poll.return_value = True
    assert not scheduler.can_wait_for_lane()
    scheduler.ec_connector = None
    pool = scheduler.host_history_pool
    offload = scheduler.connector.connector_scheduler
    for pending in (
        scheduler.finished_req_ids,
        scheduler._pending_preempted_req_ids,
        pool._dirty,
        pool.binding_updates,
        offload._jobs,
        offload._stale_load_jobs,
        offload._current_batch_jobs_to_flush,
    ):
        assert not pending
        if isinstance(pending, set):
            pending.add(1)
        else:
            pending[1] = 1
        assert not scheduler.can_wait_for_lane()
        pending.clear()
    assert scheduler.can_wait_for_lane()


def test_shutdown_yields_while_draining_lane(monkeypatch):
    scheduler = _scheduler()
    scheduler.add_request(_long())
    _step(scheduler)
    core = _engine(scheduler)
    core.request_shutdown()
    core.async_scheduling = core.use_spec_decode = False
    core.step_fn = lambda: (None, False)
    sleep = Mock()
    monkeypatch.setattr("vllm.v1.engine.core.time.sleep", sleep)
    core._process_engine_step()
    sleep.assert_called_once_with(0.001)


def test_shutdown_closes_unused_rank_pipes():
    executor = object.__new__(MultiprocExecutor)
    reader, writer = multiprocessing.Pipe(False)
    with reader, writer:
        executor.lane_readers = [reader]
        executor.shutdown()
        assert reader.closed


def test_cancel_waits_for_last_rank_and_publishes_events(monkeypatch):
    scheduler, pool = _lane_scheduler()
    request, job = _admit(scheduler, pool)
    core = _engine(scheduler)
    assert scheduler.can_wait_for_lane()
    core.input_queue.put((EngineCoreRequestType.ABORT, [request.request_id]))
    core._process_input_queue()
    assert not scheduler.can_wait_for_lane()  # finished IDs still need sending
    assert request.request_id in _host_step(scheduler).finished_req_ids
    assert scheduler.can_wait_for_lane()
    merged = LaneReportAggregator(4)
    for _ in range(3):
        merged.add(LaneReport(finished={job.job_id}))
        assert merged.take_ready() is None
        assert not set(job.host_hot_ids).intersection(_donated(pool))
    merged.add(LaneReport(finished={job.job_id}))
    report = merged.take_ready()
    assert report is not None
    publish = Mock()
    monkeypatch.setattr(scheduler.kv_event_publisher, "publish", publish)
    monkeypatch.setattr(scheduler.kv_cache_manager, "take_events", lambda: ["freed"])
    core._handle_client_request(EngineCoreRequestType.WAKEUP, report)
    assert set(job.host_hot_ids) <= _donated(pool)
    assert request.request_id not in scheduler.requests
    publish.assert_called_once()
    assert publish.call_args.args[0].events == ["freed"]


def test_inflight_steps_retire_in_order_before_settlement():
    scheduler = _scheduler()
    request = _long()
    scheduler.add_request(request)
    first = scheduler.schedule()
    (job,) = first.lane_jobs
    last = scheduler.schedule()
    core = _engine(scheduler)
    core.batch_queue = deque([(_future(out), out, None) for out in (last, first)])
    core.batch_queue_size = 3
    core._sm70_async_cpu_trace_step = 0
    core._wake_for_lane(LaneReport(finished={job.job_id}))
    core._process_input_queue()
    assert not scheduler.lane.settled(request)
    core.step_with_batch_queue()
    assert not scheduler.lane.settled(request)
    core.step_with_batch_queue()
    assert scheduler.lane.settled(request)
    assert not core.batch_queue and scheduler.current_step == 2


def test_failure_does_not_wait_for_a_main_batch():
    scheduler = _scheduler()
    scheduler.add_request(_long())
    out = scheduler.schedule()
    (job,) = out.lane_jobs
    core = _engine(scheduler)
    core.batch_queue = deque([(Future(), out, None)])
    core._wake_for_lane(LaneReport(failed={job.job_id}))
    with pytest.raises(RuntimeError, match="Prefill lane job failed"):
        core._process_input_queue()


def test_rank_pipes_wake_core_with_main_result_outstanding(monkeypatch):
    core = _engine(_scheduler())
    core.engine_index = 0
    core.tensor_ipc_receiver = core.frontend_stats_publish_address = None
    core.lookup_stats = None
    executor = core.model_executor = object.__new__(MultiprocExecutor)
    executor.collective_rpc = Mock()
    main: Future[ModelRunnerOutput] = Future()
    core.batch_queue = deque([(main, None, None)])
    first, second = multiprocessing.Pipe(False), multiprocessing.Pipe(False)
    with first[0], first[1], second[0], second[1]:
        executor.lane_readers = [first[0], second[0]]
        core._lane_readers = core._start_lane_reports()
        executor.collective_rpc.assert_called_once_with("enable_lane_reports")
        # Drive the actual input poller for one round. Keep the main future
        # unresolved and check the report came through the input queue.
        first[1].send(LaneReport(finished={1, 2}))
        second[1].send(LaneReport(finished={1}))
        poll = zmq.Poller.poll

        def once(poller):
            if not core.input_queue.empty():
                raise StopIteration
            events = poll(poller, 1000)
            assert events
            return events

        monkeypatch.setattr(zmq.Poller, "poll", once)
        with pytest.raises(StopIteration):
            core.process_input_sockets([], None, b"0", threading.Event())
        kind, report = core.input_queue.get_nowait()
        assert kind == EngineCoreRequestType.WAKEUP
        assert report.finished == {1}
        assert not main.done() and core.input_queue.empty()


def test_local_worker_sends_once_with_replica_hashes():
    core = _engine(_scheduler())
    executor = core.model_executor = object.__new__(UniProcExecutor)
    worker = executor.driver_worker = object.__new__(Worker)
    lane = worker._prefill_lane = object.__new__(PrefillLane)
    lane.runner = SimpleNamespace(host_history=SimpleNamespace(replica_debug=True))
    hashes = {(0, 0): {("x", 1, 2): [7]}}
    lane._replica_hashes = {5: hashes}
    lane._replica_dropped = {5: 2}
    lane.runtime = _runtime()
    try:
        assert core._start_lane_reports() == []
        lane.runtime.submit(5, _whole(lambda: None))
        kind, report = core.input_queue.get(timeout=5)
        assert kind == EngineCoreRequestType.WAKEUP
        assert report.finished == {5}
        assert report.replica_write_hashes == {5: hashes}
        assert report.replica_write_dropped == 2
        output = EMPTY_MODEL_RUNNER_OUTPUT
        assert worker._attach_lane_report(output, idle=True) is output
        assert output.lane_report is None
        assert not lane.runtime.take_report()
    finally:
        lane.runtime.shutdown()
