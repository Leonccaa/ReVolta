# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler side of the prefill lane: admission, completion, failure,
abort, the per-rank report merge, and an unchanged schedule when off."""

from types import SimpleNamespace

import pytest

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.config import PrefillLaneConfig
from vllm.v1.core.sched.lane import LaneReportAggregator, PrefillLaneScheduler
from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue
from vllm.v1.lane.jobs import MIN_LANE_CHUNK_TOKENS, LaneReport
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus

BLOCK = 16
LONG = 1000
MIN_TOKENS = 300


def _scheduler(lane: bool = True, lane_kwargs=None, **kwargs):
    scheduler = create_scheduler(
        max_num_batched_tokens=8192,
        enable_prefix_caching=True,
        block_size=BLOCK,
        **kwargs,
    )
    if lane:
        config = PrefillLaneConfig(
            enabled=True, min_prompt_tokens=MIN_TOKENS, **(lane_kwargs or {})
        )
        config.resolve({})
        scheduler.vllm_config.prefill_lane_config = config
        scheduler.lane = PrefillLaneScheduler(
            scheduler.vllm_config,
            mamba_align=False,
            mamba_state_block_size=BLOCK,
            use_eagle=False,
        )
    return scheduler


def _output(scheduler_output, report=None):
    req_ids = list(scheduler_output.num_scheduled_tokens)
    return ModelRunnerOutput(
        req_ids=req_ids,
        req_id_to_index={req_id: i for i, req_id in enumerate(req_ids)},
        sampled_token_ids=[[7] for _ in req_ids],
        lane_report=report,
    )


def _step(scheduler, report=None):
    out = scheduler.schedule()
    scheduler.update_from_output(out, _output(out, report))
    return out


def _decoding(scheduler):
    """One short request that has finished its prefill."""
    (decode,) = create_requests(1, num_tokens=10, max_tokens=100, req_ids=["d"])
    scheduler.add_request(decode)
    _step(scheduler)
    assert decode.num_output_tokens == 1
    return decode


def _long(req_id="L", num_tokens=LONG):
    (request,) = create_requests(
        1, num_tokens=num_tokens, max_tokens=100, req_ids=[req_id]
    )
    return request


def _issue(scheduler):
    _decoding(scheduler)
    request = _long()
    scheduler.add_request(request)
    out = _step(scheduler)
    return request, out


def test_admission_issues_job_outside_main_batch():
    scheduler = _scheduler()
    request, out = _issue(scheduler)

    assert request.request_id not in out.num_scheduled_tokens
    assert "d" in out.num_scheduled_tokens
    assert request.status == RequestStatus.WAITING_FOR_LANE
    (job,) = out.lane_jobs
    assert job.end == LONG - 1
    assert job.new_req.req_id == request.request_id
    assert job.new_req.num_computed_tokens == 0
    (block_ids,) = job.new_req.block_ids
    assert len(block_ids) == -(-(LONG - 1) // BLOCK)
    assert request in scheduler._inflight_prefills
    # Still waiting while no rank has reported.
    out = _step(scheduler)
    assert request.request_id not in out.num_scheduled_tokens
    assert not out.lane_jobs


def test_admission_without_decode():
    """A long prompt takes the lane even when the main path is idle."""
    scheduler = _scheduler()
    request = _long()
    scheduler.add_request(request)
    out = _step(scheduler)

    assert not out.num_scheduled_tokens
    assert request.status == RequestStatus.WAITING_FOR_LANE
    (job,) = out.lane_jobs
    assert job.end == LONG - 1


@pytest.mark.parametrize(
    "case",
    ["short", "busy", "prompt_logprobs", "unsplittable", "exact_end"],
)
def test_admission_keeps_normal_path(case):
    # 999 lane tokens cannot be cut into chunks of exactly 257 tokens. The
    # full-GPU tier's larger chunks do not count: the worker plans with 257.
    lane_kwargs = (
        {"chunk_tokens": MIN_LANE_CHUNK_TOKENS} if case == "unsplittable" else None
    )
    scheduler = _scheduler(lane_kwargs=lane_kwargs)
    _decoding(scheduler)
    if case == "exact_end":
        # The prefix hit was extended by an exact end, whose state may still
        # be gathered by the main runner in this step.
        manager = scheduler.kv_cache_manager
        exact_end = manager.coordinator.exact_end
        extend = manager.extend_exact_end

        def extend_with_hit(request, blocks, hit):
            out = extend(request, blocks, hit)
            exact_end.hits[request.request_id] = SimpleNamespace(hit_requests=set())
            return out

        manager.extend_exact_end = extend_with_hit
        exact_end.consume = lambda request: exact_end.hits.pop(request.request_id, None)
    if case == "busy":
        scheduler.add_request(_long("first"))
        assert _step(scheduler).lane_jobs
    if case == "prompt_logprobs":
        (request,) = create_requests(
            1, num_tokens=LONG, prompt_logprobs=1, req_ids=["L"]
        )
    else:
        request = _long(num_tokens=MIN_TOKENS if case == "short" else LONG)
    scheduler.add_request(request)

    out = _step(scheduler)

    assert not out.lane_jobs
    assert out.num_scheduled_tokens[request.request_id] == request.num_prompt_tokens
    assert request.status == RequestStatus.RUNNING


def test_lane_jobs_are_capped_at_max_num_seqs():
    """Turn-taking jobs each hold a lane runner slot until every rank has
    reported, so max_jobs is capped at max_num_seqs; the next long prompt
    takes the main path."""
    config = PrefillLaneConfig(enabled=True)
    config.resolve({})
    assert config.max_jobs == 1
    config = PrefillLaneConfig(enabled=True)
    config.resolve({"max_jobs": 4})
    assert config.max_jobs == 4

    scheduler = _scheduler(lane_kwargs={"max_jobs": 8}, max_num_seqs=2)
    assert scheduler.lane.max_jobs == 2
    requests = [_long(f"L{i}") for i in range(3)]
    for request in requests:
        scheduler.add_request(request)

    out = _step(scheduler)

    assert [job.new_req.req_id for job in out.lane_jobs] == ["L0", "L1"]
    assert requests[2].status != RequestStatus.WAITING_FOR_LANE


def test_settled_jobs_free_their_lane_slot():
    """With priority scheduling a higher-priority prompt can be admitted
    before a settled job's request goes back to the main path; that job no
    longer counts towards max_jobs."""
    scheduler = _scheduler(lane_kwargs={"max_jobs": 2})
    scheduler.policy = SchedulingPolicy.PRIORITY
    scheduler.waiting = create_request_queue(scheduler.policy)
    scheduler.skipped_waiting = create_request_queue(scheduler.policy)
    first, second = _long("A"), _long("B")
    first.priority = second.priority = 1
    scheduler.add_request(first)
    scheduler.add_request(second)
    a, b = _step(scheduler).lane_jobs
    _step(scheduler, LaneReport(finished={a.job_id}))
    third = _long("C")
    third.priority = 0
    scheduler.add_request(third)

    out = _step(scheduler)

    (job,) = out.lane_jobs
    assert job.new_req.req_id == "C"
    assert first.request_id in out.num_scheduled_tokens


def test_unsupported_hook_rejects():
    scheduler = _scheduler()
    scheduler.lane.unsupported_reason = "PLE offload is enabled"
    _decoding(scheduler)
    request = _long()
    scheduler.add_request(request)
    out = _step(scheduler)
    assert not out.lane_jobs
    assert request.status == RequestStatus.RUNNING


def test_finished_job_returns_to_main_path():
    scheduler = _scheduler()
    request, out = _issue(scheduler)
    (job,) = out.lane_jobs

    _step(scheduler, LaneReport(finished={job.job_id}))
    out = _step(scheduler)

    assert out.num_scheduled_tokens[request.request_id] == 1
    (new_req,) = [r for r in out.scheduled_new_reqs if r.req_id == request.request_id]
    assert new_req.num_computed_tokens == LONG - 1
    assert request.num_output_tokens == 1
    assert not scheduler.lane.jobs and not scheduler.lane.job_of_request
    assert scheduler.lane.stats.finished == 1
    # The lane's blocks were cached: the same prompt hits them.
    twin = _long("twin")
    blocks, num_hit = scheduler.kv_cache_manager.get_computed_blocks(twin)
    assert num_hit == (LONG - 1) // BLOCK * BLOCK


def test_failed_job_recomputes_from_prefix_hit():
    scheduler = _scheduler()
    request, out = _issue(scheduler)
    (job,) = out.lane_jobs

    _step(scheduler, LaneReport(failed={job.job_id}))
    # Nothing the lane wrote was cached.
    _, num_hit = scheduler.kv_cache_manager.get_computed_blocks(_long("twin"))
    assert num_hit == 0
    out = _step(scheduler)

    assert out.num_scheduled_tokens[request.request_id] == LONG
    assert request.status == RequestStatus.RUNNING
    assert scheduler.lane.stats.failed == 1
    # The lane takes no more requests after a failure.
    other = _long("other")
    scheduler.add_request(other)
    out = _step(scheduler)
    assert not out.lane_jobs
    assert other.status == RequestStatus.RUNNING


def test_failed_job_keeps_blocks_after_prefix_hit():
    scheduler = _scheduler()
    _decoding(scheduler)
    # A first turn on the normal path caches 600 shared tokens.
    (first,) = create_requests(1, num_tokens=600, max_tokens=1, req_ids=["first"])
    scheduler.lane.unsupported_reason = "off for the first turn"
    scheduler.add_request(first)
    _step(scheduler)
    scheduler.lane.unsupported_reason = None
    request = _long(num_tokens=1400)
    scheduler.add_request(request)

    out = _step(scheduler)

    (job,) = out.lane_jobs
    start = job.new_req.num_computed_tokens
    assert start == 600 // BLOCK * BLOCK
    (blocks_in_lane,) = scheduler.kv_cache_manager.get_block_ids(request.request_id)

    _step(scheduler, LaneReport(failed={job.job_id}))
    out = _step(scheduler)

    assert request.num_computed_tokens == 1400
    assert out.num_scheduled_tokens[request.request_id] == 1400 - start
    (blocks,) = scheduler.kv_cache_manager.get_block_ids(request.request_id)
    assert blocks[: len(blocks_in_lane)] == blocks_in_lane


def test_abort_frees_blocks_after_all_ranks_report():
    scheduler = _scheduler()
    request, out = _issue(scheduler)
    (job,) = out.lane_jobs
    pool = scheduler.kv_cache_manager.block_pool
    free_in_lane = pool.get_num_free_blocks()

    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)

    assert request.request_id in scheduler.requests
    assert pool.get_num_free_blocks() == free_in_lane
    assert scheduler.has_finished_requests()
    _step(scheduler)
    assert request.request_id in scheduler.requests

    _step(scheduler, LaneReport(finished={job.job_id}))

    assert request.request_id not in scheduler.requests
    assert pool.get_num_free_blocks() > free_in_lane
    assert not scheduler.lane.jobs and not scheduler.lane.job_of_request


def test_abort_after_report_frees_at_once():
    scheduler = _scheduler()
    request, out = _issue(scheduler)
    (job,) = out.lane_jobs
    scheduler.lane.update(LaneReport(finished={job.job_id}))

    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)

    assert request.request_id not in scheduler.requests
    assert not scheduler.lane.jobs


def test_lane_off_schedule_unchanged():
    def run(scheduler):
        trace = []
        for i, n in enumerate((10, LONG, 40, LONG)):
            (request,) = create_requests(1, num_tokens=n, req_ids=[f"r{i}"])
            scheduler.add_request(request)
            out = _step(scheduler)
            trace.append((dict(out.num_scheduled_tokens), out.lane_jobs))
        return trace

    assert PrefillLaneConfig().enabled is False
    baseline = _scheduler(lane=False)
    assert baseline.lane is None
    trace = run(baseline)
    assert all(jobs == [] for _, jobs in trace)
    # Lane on, but never admitted (prompts below the threshold): same schedule.
    gated = _scheduler()
    gated.lane.min_prompt_tokens = 10 * LONG
    assert run(gated) == trace


def test_lane_end_mamba_align():
    scheduler = _scheduler()
    lane = scheduler.lane
    lane.mamba_align = True
    lane.mamba_state_block_size = 256
    assert lane.lane_end(_long(num_tokens=1000)) == 768
    assert lane.lane_end(_long(num_tokens=1025)) == 1024
    lane.use_eagle = True
    assert lane.lane_end(_long(num_tokens=1025)) == 768


@pytest.mark.parametrize(
    "interval, admitted",
    # The job ends at 992: a boundary there is the lane's own end state.
    [(None, True), (0, True), (256, False), (992, True), (2048, True)],
)
def test_lane_declines_a_job_across_a_retained_state_boundary(interval, admitted):
    # The main path keeps a state every prefix_cache_retention_interval tokens
    # in align mode; the lane keeps one only at its end (992 here).
    scheduler = _scheduler()
    lane = scheduler.lane
    lane.mamba_align = True
    lane.retention_interval = interval
    request = _long(num_tokens=1000)
    assert (lane.admit(request, 0) is not None) is admitted


def _rank_output(report=None):
    return ModelRunnerOutput(req_ids=[], req_id_to_index={}, lane_report=report)


def test_aggregator_waits_for_every_rank():
    aggregator = LaneReportAggregator(world_size=2)

    out = aggregator.aggregate([_rank_output(LaneReport(finished={1})), _rank_output()])
    assert out.lane_report is None

    out = aggregator.aggregate(
        [_rank_output(LaneReport(failed={2})), _rank_output(LaneReport(finished={1}))]
    )
    assert out.lane_report.finished == {1}
    assert not out.lane_report.failed

    # A job is failed if any rank failed it.
    out = aggregator.aggregate([_rank_output(), _rank_output(LaneReport(finished={2}))])
    assert out.lane_report.failed == {2}
    assert not out.lane_report.finished


def test_aggregator_keeps_reports_without_output():
    aggregator = LaneReportAggregator(world_size=2)
    assert (
        aggregator.aggregate(
            [None, _rank_output(LaneReport(finished={3}))], output_rank=0
        )
        is None
    )
    out = aggregator.aggregate([_rank_output(LaneReport(finished={3})), _rank_output()])
    assert out.lane_report.finished == {3}
    assert aggregator.aggregate([_rank_output(), _rank_output()]).lane_report is None


def test_lane_block_ids_point_null_state_slots_at_the_running_block():
    from vllm.v1.core.sched.lane import lane_block_ids
    from vllm.v1.kv_cache_interface import MambaSpec

    def blk(i, null=False):
        return SimpleNamespace(block_id=i, is_null=null)

    attn = SimpleNamespace(kv_cache_spec=object())
    mamba = SimpleNamespace(kv_cache_spec=MambaSpec.__new__(MambaSpec))
    object.__setattr__(mamba.kv_cache_spec, "block_size", 100)
    attn_blocks = [blk(10), blk(11), blk(12), blk(13)]
    # Hit at 0, end 350: state blocks 0..2 null, the end block (index 3) real.
    state_blocks = [blk(0, True), blk(0, True), blk(0, True), blk(42)]
    blocks = SimpleNamespace(
        blocks=(attn_blocks, state_blocks),
        get_block_ids=lambda: ([10, 11, 12, 13], [0, 0, 0, 42]),
    )
    ids = lane_block_ids(blocks, [attn, mamba], end=350, mamba_align=True)  # type: ignore[arg-type]
    assert ids == ([10, 11, 12, 13], [42, 42, 42, 42])
    assert lane_block_ids(blocks, [attn, mamba], 350, mamba_align=False) == (  # type: ignore[arg-type]
        [10, 11, 12, 13],
        [0, 0, 0, 42],
    )
