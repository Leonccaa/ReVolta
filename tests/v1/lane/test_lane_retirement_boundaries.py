# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Retirement boundaries of a lane report that arrives on its own.

The engine runs its real busy-loop pieces (input queue, step_with_batch_queue)
over an AsyncScheduler, with a decode beside the lane job so that every batch
runs the main path, and CPU futures the test completes. Batch 1 issues the
job. The report arrives while batch 2 is the newest batch in flight (depth 2:
batch 1 has retired; depth 3: batch 1 is still in flight) and settles when
batch 2 retires, after the next batch was already issued. Before that no
batch donates the job's lent IDs or promotes the request, and the request
keeps its blocks, progress and hot reservation. A finished job then returns
only its lent IDs (``return_lane``); an aborted request also frees its blocks
and reservation (``ledger.release``). The first batch after settlement
donates the IDs and resumes a finished request at the job's end.
"""

from collections import deque
from concurrent.futures import Future
from functools import partial
from unittest.mock import Mock

import pytest
from transformers import OPTConfig

from tests.v1.core import test_long_context_admission as admission
from tests.v1.core import test_scheduler_kv_capacity as capacity
from tests.v1.core.long_context_kv_utils import host_step_receipts
from tests.v1.core.utils import create_requests
from tests.v1.lane.test_lane_completion import _engine
from tests.v1.lane.test_lane_host_kv import PROMPT, _donated, _lane_scheduler
from tests.v1.lane.test_lane_scheduler import _long, _scheduler
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.lane.jobs import LaneReport
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import RequestStatus


class _Workers:
    """CPU workers: a batch's result waits until the test releases it."""

    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.outs = []
        self._results = []

    def execute_model(self, out, non_block):
        assert non_block
        s = self.scheduler
        ids = list(out.num_scheduled_tokens)
        meta = host_step_receipts(s, out)
        kv = None
        if meta is not None:
            kv = KVConnectorOutput(kv_connector_worker_meta=meta)
        output = ModelRunnerOutput(
            req_ids=ids,
            req_id_to_index={rid: i for i, rid in enumerate(ids)},
            sampled_token_ids=[
                [] if s.requests[rid].is_prefill_chunk else [7] for rid in ids
            ],
            kv_connector_output=kv,
        )
        future: Future[ModelRunnerOutput] = Future()
        self.outs.append(out)
        self._results.append((future, output))
        return future

    def sample_tokens(self, grammar_output, non_block):
        return self._results[-1][0]

    def release(self, batch):
        future, output = self._results[batch - 1]
        future.set_result(output)


def _lane(monkeypatch, placement, tmp_path):
    """An AsyncScheduler with the lane, a long prompt and a decode for the
    main path."""
    OPTConfig(architectures=["OPTForCausalLM"]).save_pretrained(tmp_path)
    model = str(tmp_path)
    if placement == "gpu":
        (decode,) = create_requests(1, num_tokens=10, max_tokens=100, req_ids=["d"])
        scheduler = _scheduler(
            async_scheduling=True, model=model, skip_tokenizer_init=True
        )
        return scheduler, None, _long(), decode
    monkeypatch.setattr(
        capacity,
        "create_scheduler",
        partial(capacity.create_scheduler, model=model, skip_tokenizer_init=True),
    )
    build = admission.build
    monkeypatch.setattr(admission, "Scheduler", AsyncScheduler)
    monkeypatch.setattr(
        admission, "build", lambda *a, **kw: build(*a, async_scheduling=True, **kw)
    )
    s, pool = _lane_scheduler()
    (lane,) = admission.make_requests(1, PROMPT, 4, tag="lane")
    (decode,) = admission.make_requests(1, 10, 100, tag="d")
    return s, pool, lane, decode


def _resources(s, request):
    """Progress, blocks and (host KV) hot reservation of the request."""
    ledger = s.kv_cache_manager.admission_ledger
    rid = request.request_id
    hot = None if ledger is None else (ledger.hot_used, ledger._hot.get(rid))
    return request.num_computed_tokens, s.kv_cache_manager.get_block_ids(rid), hot


CASES = [
    (placement, outcome, 2)
    for placement in ("gpu", "host")
    for outcome in ("finished", "abort_before_report", "abort_after_report")
] + [("gpu", "finished", 3), ("host", "finished", 3)]


@pytest.mark.parametrize(("placement", "outcome", "depth"), CASES)
def test_report_settles_when_its_fence_batch_retires(
    monkeypatch, tmp_path, placement, outcome, depth
):
    s, pool, lane, decode = _lane(monkeypatch, placement, tmp_path)
    assert isinstance(s, AsyncScheduler)
    rid = lane.request_id
    aborted = outcome != "finished"
    ledger = s.kv_cache_manager.admission_ledger
    assert (ledger is None) == (pool is None)
    spies = {}
    for owner, name in (
        (s.kv_cache_manager, "free"),
        (pool, "return_lane"),
        (ledger, "release"),
    ):
        if owner is not None:
            spies[name] = Mock(wraps=getattr(owner, name))
            monkeypatch.setattr(owner, name, spies[name])

    s.add_request(lane)
    s.add_request(decode)
    core = _engine(s)
    workers = core.model_executor = _Workers(s)
    core.batch_queue = deque(maxlen=depth)
    core.batch_queue_size = depth
    core._sm70_async_cpu_trace_step = 0
    core.is_ec_consumer = True
    core.is_pooling_model = False
    core.async_scheduling = True
    core.use_spec_decode = False

    def step(retire=None):
        """One busy-loop turn. ``retire``: the batch whose result arrives."""
        if retire is not None:
            workers.release(retire)
        core._process_input_queue()
        num_batches = len(workers.outs)
        core.step_with_batch_queue()
        assert len(workers.outs) == num_batches + 1
        out = workers.outs[-1]
        assert out.num_scheduled_tokens.get(decode.request_id)
        return out

    first = step()
    (job,) = first.lane_jobs
    lent = set(job.host_hot_ids)
    assert bool(lent) == (pool is not None)
    held = _resources(s, lane)
    # Group zero holds full attention in both fixtures. Check the actual
    # blocks handed to the lane as well as the prefix on resumption.
    prefix = held[1][0]
    assert job.new_req.block_ids[0] == prefix
    if pool is not None:
        assert lent <= set(first.host_kv.claim)
        assert held[2][1] == ledger.plan.geometry.hot_reserve_groups(
            ledger.hot_tokens(lane)
        )
    before = [first]  # Batches issued before the report settles.
    aborted_at = None

    def assert_held():
        state = s.lane.jobs[job.job_id]
        assert not state.settled and s.lane.stats.finished == 0
        assert state.aborted == (lane.status == RequestStatus.FINISHED_ABORTED)
        assert rid in s.requests and _resources(s, lane) == held
        spies["free"].assert_not_called()
        if pool is not None:
            assert pool.floor_slots == max(
                pool.min_floor_slots, ledger.plan.hot_floor_groups(held[2][0])
            )
            spies["return_lane"].assert_not_called()
            spies["release"].assert_not_called()
            assert not lent & _donated(pool)

    def abort():
        nonlocal aborted_at
        aborted_at = len(workers.outs)  # The next batch carries the ID.
        core.aborts_queue.put_nowait([rid])
        core.input_queue.put_nowait((EngineCoreRequestType.ABORT, [rid]))
        core._process_input_queue()
        assert lane.status == RequestStatus.FINISHED_ABORTED
        assert rid not in s.lane.job_of_request
        assert s.lane.jobs[job.job_id].aborted
        assert_held()

    assert_held()
    if outcome == "abort_before_report":
        abort()
    # Depth 2: batch 1 retires as batch 2 is issued; depth 3: both in flight.
    before.append(step(retire=1 if depth == 2 else None))
    assert_held()
    assert len(core.batch_queue) == depth - 1
    assert core.batch_queue[0][1] is before[1]
    core._wake_for_lane(LaneReport(finished={job.job_id}))
    core._process_input_queue()
    assert_held()
    if outcome == "abort_after_report":
        abort()
    if depth == 3:
        before.append(step(retire=1))
        assert_held()
    # The engine pops batch 2 before it waits for the worker. It must
    # still hold the job's resources until the result arrives.
    fence, output = workers._results[1]

    def receive():
        assert_held()
        fence.set_result(output)
        return output

    monkeypatch.setattr(fence, "result", receive)
    before.append(step())
    assert fence.done()

    assert core.batch_queue[-1][1] is before[2]
    assert s.lane.stats.finished == 1
    if aborted:
        assert rid not in s.requests and job.job_id not in s.lane.jobs
        assert not s.kv_cache_manager.holds_blocks(rid)
    else:
        assert s.lane.settled(lane)
        assert lane.status == RequestStatus.WAITING_FOR_LANE
        assert _resources(s, lane) == held
    if pool is not None:
        spies["return_lane"].assert_called_once_with(job.job_id)
        assert lent <= _donated(pool)
        hot_used, reserved = held[2]
        assert reserved > 0
        assert ledger.hot_used == hot_used - int(aborted) * reserved
        assert ledger._hot.get(rid) == (None if aborted else reserved)
        floor = ledger.plan.hot_floor_groups(ledger.hot_used)
        assert pool.floor_slots == max(pool.min_floor_slots, floor)
    for out in before:
        assert rid not in out.num_scheduled_tokens
        if pool is not None:
            assert not lent & set(out.host_kv.donate)
    assert not any(out.lane_jobs for out in before[1:])

    after = step(retire=3)
    assert s.lane.stats.finished == 1
    if aborted:
        spies["free"].assert_called_once_with(lane)
    else:
        spies["free"].assert_not_called()
    if pool is not None:
        assert lent <= set(after.host_kv.donate)
        assert set(after.host_kv.donate).isdisjoint(after.host_kv.claim)
        spies["return_lane"].assert_called_once_with(job.job_id)
        if aborted:
            spies["release"].assert_called_once_with(rid)
        else:
            spies["release"].assert_not_called()
    if not aborted:
        (new_req,) = [r for r in after.scheduled_new_reqs if r.req_id == rid]
        assert new_req.block_ids == s.kv_cache_manager.get_block_ids(rid)
        assert new_req.block_ids[0][: len(prefix)] == prefix
        assert new_req.num_computed_tokens == job.end
        assert after.num_scheduled_tokens[rid] == lane.num_prompt_tokens - job.end
        assert not s.lane.jobs and rid not in s.lane.job_of_request
        if ledger is not None:
            assert ledger._hot[rid] == held[2][1]
    finished_in = [
        i for i, out in enumerate(workers.outs) if rid in out.finished_req_ids
    ]
    assert finished_in == ([] if aborted_at is None else [aborted_at])
