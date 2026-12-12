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

from tests.v1.lane.test_lane_host_kv import _admit, _donated, _lane_scheduler
from tests.v1.lane.test_lane_host_kv import _step as _host_step
from tests.v1.lane.test_lane_scheduler import _long, _output, _scheduler, _step
from tests.v1.lane.test_prefill_lane import _runtime, _whole, tp_groups  # noqa: F401
from vllm.v1.core.sched.lane import LaneReportAggregator
from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.engine.core import EngineCoreProc, EngineShutdownState
from vllm.v1.executor.multiproc_executor import MultiprocExecutor
from vllm.v1.executor.uniproc_executor import UniProcExecutor
from vllm.v1.lane.jobs import LaneReport
from vllm.v1.lane.prefill import PrefillLane
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput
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


def test_pause_waits_for_lane_even_without_running_requests():
    scheduler = _scheduler()
    scheduler.add_request(_long())
    (job,) = _step(scheduler).lane_jobs
    core = _engine(scheduler)
    paused = core.pause_scheduler(mode="wait", clear_cache=False)
    assert paused is not None and not paused.done()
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
    for rank in (2, 0, 0, 1):
        merged.add(rank, LaneReport(finished={job.job_id}))
        assert merged.take_ready() is None
        assert not set(job.host_hot_ids).intersection(_donated(pool))
    merged.add(3, LaneReport(finished={job.job_id}))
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
