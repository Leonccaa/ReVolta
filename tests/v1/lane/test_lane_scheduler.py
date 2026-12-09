# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler side of the prefill lane: admission, completion, failure (stops
the engine), abort, the per-rank report merge, and an unchanged schedule when
off."""

from types import SimpleNamespace

import pytest

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.config import PrefillLaneConfig
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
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
    ["short", "prompt_logprobs", "unsplittable", "exact_end"],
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
    # Long prompts that take the main path are counted by reason.
    reason = {
        "short": None,
        "prompt_logprobs": "prompt logprobs",
        "unsplittable": "no chunk plan",
        "exact_end": None,
    }[case]
    assert scheduler.lane.stats.main_path == ({reason: 1} if reason else {})


def test_lane_jobs_are_capped_at_max_num_seqs():
    """Turn-taking jobs each hold a lane runner slot until every rank has
    reported, so max_jobs is capped at max_num_seqs; the next long prompt
    waits for the lane."""
    # By default no limit of the lane's own: max_num_seqs bounds the jobs.
    config = PrefillLaneConfig(enabled=True)
    config.resolve({})
    assert config.max_jobs is None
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
    assert requests[2].status == RequestStatus.WAITING
    assert requests[2].request_id not in out.num_scheduled_tokens


def test_a_long_prompt_waits_while_the_lane_is_full():
    """Long prompts always take the lane: with max_jobs 1 (one at a time) a
    second long prompt waits for the lane, not on the main path, while a
    short prompt behind it is still scheduled; it goes on once the first job
    settles (here as a prefix hit on the first prompt's blocks, a short
    remainder)."""
    scheduler = _scheduler(lane_kwargs={"max_jobs": 1})
    first, second = _long("A"), _long("B")
    short = _long("S", num_tokens=MIN_TOKENS // 2)
    scheduler.add_request(first)
    (job,) = _step(scheduler).lane_jobs
    scheduler.add_request(second)
    scheduler.add_request(short)

    out = _step(scheduler)

    assert not out.lane_jobs
    assert second.status == RequestStatus.WAITING
    assert second.request_id not in out.num_scheduled_tokens
    assert short.request_id in out.num_scheduled_tokens
    assert scheduler.lane.stats.main_path == {}

    _step(scheduler, LaneReport(finished={job.job_id}))
    out = _step(scheduler)
    assert second.request_id in out.num_scheduled_tokens
    assert scheduler.lane.stats.main_path == {}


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


def test_failed_job_stops_the_engine():
    # No fallback to the main path: the scheduler raises, which ends
    # EngineCore (and with it every worker), with what to report and how to
    # serve without the lane.
    scheduler = _scheduler()
    request, out = _issue(scheduler)
    (job,) = out.lane_jobs

    with pytest.raises(RuntimeError) as e:
        _step(scheduler, LaneReport(failed={job.job_id}))
    message = str(e.value)
    assert message.startswith(
        f"Prefill lane job failed: job {job.job_id} (request "
        f"{request.request_id}, lane tokens [0, {LONG - 1}) of {LONG} prompt "
        "tokens)."
    )
    assert "please report an issue with this log" in message
    assert """--prefill-lane-config '{"enabled": false}'""" in message
    assert message.endswith("1 issued, 0 finished, 1 failed, 0 aborted.")
    assert scheduler.lane.stats.failed == 1
    # Failures still in flight while the engine stops are logged, not raised.
    assert scheduler.lane.update(LaneReport(failed={job.job_id + 1})) == []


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

    assert not PrefillLaneConfig().enabled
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


def test_aggregator_waits_for_every_rank_to_finish():
    aggregator = LaneReportAggregator(world_size=2)

    out = aggregator.aggregate([_rank_output(LaneReport(finished={1})), _rank_output()])
    assert out.lane_report is None

    out = aggregator.aggregate([_rank_output(), _rank_output(LaneReport(finished={1}))])
    assert out.lane_report.finished == {1}
    assert not out.lane_report.failed


def test_aggregator_passes_on_one_ranks_failure_at_once():
    # The failure stops the engine; the other rank may never report the job.
    aggregator = LaneReportAggregator(world_size=2)
    out = aggregator.aggregate([_rank_output(), _rank_output(LaneReport(failed={2}))])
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


def _image(req_id="L", num_tokens=LONG, offset=100):
    from vllm.multimodal.inputs import PlaceholderRange

    (request,) = create_requests(
        1,
        num_tokens=num_tokens,
        max_tokens=100,
        req_ids=[req_id],
        mm_hashes_list=[[f"{req_id}-image"]],
        mm_positions=[[PlaceholderRange(offset=offset, length=20)]],
    )
    return request


@pytest.mark.parametrize("multimodal", [False, True])
def test_multimodal_admission_follows_the_switch(multimodal):
    scheduler = _scheduler(lane_kwargs={"multimodal": multimodal})
    request = _image()
    scheduler.add_request(request)
    out = _step(scheduler)

    if multimodal:
        (job,) = out.lane_jobs
        assert job.new_req.mm_features == request.mm_features
    else:
        assert not out.lane_jobs
        assert request.status == RequestStatus.RUNNING


def test_image_to_encode_takes_the_lane_below_the_threshold():
    """An image left to encode sends a prompt shorter than min_prompt_tokens
    to the lane; one inside the prefix cache hit does not."""
    scheduler = _scheduler(lane_kwargs={"multimodal": True})
    lane = scheduler.lane
    request = _image(num_tokens=MIN_TOKENS)
    assert lane.admit(request, 0) == MIN_TOKENS - 1
    # Hit past the image: text, under the threshold.
    assert lane.admit(request, 128) is None
    assert not lane.deferred
    # The image crosses the hit: it is encoded again, in the lane.
    assert lane.admit(_image(num_tokens=MIN_TOKENS + 400, offset=120), 128) == (
        MIN_TOKENS + 399
    )


@pytest.mark.parametrize("num_tokens", [1, 60, 200])
def test_short_prompt_with_an_image_takes_the_main_path(num_tokens):
    """A prompt with an image too short for one lane chunk takes the main
    path, also when its lane end falls back to its start."""
    scheduler = _scheduler(lane_kwargs={"multimodal": True})
    lane = scheduler.lane
    assert lane.admit(_image(num_tokens=num_tokens, offset=0), 0) is None
    assert not lane.deferred
    lane.mamba_align, lane.mamba_state_block_size, lane.use_eagle = True, 256, True
    assert lane.admit(_image(num_tokens=num_tokens, offset=0), 0) is None


def test_image_whose_lane_end_falls_back_to_its_start_takes_the_main_path():
    """With Mamba align caching, MTP moves the lane end back one state block:
    600 tokens end at 512 without it and at 0 with it. The request then takes
    the main path, which schedules it."""
    scheduler = _scheduler(lane_kwargs={"multimodal": True})
    lane = scheduler.lane
    lane.mamba_align, lane.mamba_state_block_size = True, 512
    assert lane.admit(_image(num_tokens=600), 0) == 512
    lane.use_eagle = True
    request = _image(num_tokens=600)
    scheduler.add_request(request)
    out = _step(scheduler)

    assert not out.lane_jobs
    assert request.status == RequestStatus.RUNNING
    assert request.request_id in out.num_scheduled_tokens


def test_image_waits_for_a_lane_slot_instead_of_the_main_path():
    """With the lane full, a prompt with an image to encode stays waiting
    (its queue time counts on), ahead of later prompts, and takes the slot
    the next finished job frees. A long text prompt waits for the lane too,
    at the head of the queue."""
    scheduler = _scheduler(lane_kwargs={"multimodal": True, "max_jobs": 1})
    first = _long("first")
    scheduler.add_request(first)
    (job,) = _step(scheduler).lane_jobs
    image, text = _image("image"), _long("text")
    scheduler.add_request(image)
    scheduler.add_request(text)

    out = _step(scheduler)
    assert not out.lane_jobs
    assert image.request_id not in out.num_scheduled_tokens
    assert image.status == RequestStatus.WAITING
    assert image in scheduler.skipped_waiting
    assert text.status == RequestStatus.WAITING
    assert text.request_id not in out.num_scheduled_tokens
    assert _step(scheduler).lane_jobs == []

    _step(scheduler, LaneReport(finished={job.job_id}))
    (job,) = _step(scheduler).lane_jobs
    assert job.new_req.req_id == image.request_id
    assert image.status == RequestStatus.WAITING_FOR_LANE


def test_lane_runs_one_job_with_images_at_a_time():
    """While a job with an image to encode runs, the next one waits for the
    lane even with slots free; text prompts still take the free slots."""
    scheduler = _scheduler(lane_kwargs={"multimodal": True, "max_jobs": 4})
    scheduler.add_request(_image("first"))
    (job,) = _step(scheduler).lane_jobs
    image, text = _image("image"), _long("text")
    scheduler.add_request(image)
    scheduler.add_request(text)

    (text_job,) = _step(scheduler).lane_jobs
    assert text_job.new_req.req_id == text.request_id
    assert image in scheduler.skipped_waiting

    _step(scheduler, LaneReport(finished={job.job_id}))
    (job,) = _step(scheduler).lane_jobs
    assert job.new_req.req_id == image.request_id


def test_image_that_recurs_in_the_prompt_takes_the_lane():
    from vllm.multimodal.inputs import PlaceholderRange

    scheduler = _scheduler(lane_kwargs={"multimodal": True})
    (request,) = create_requests(
        1,
        num_tokens=LONG,
        max_tokens=100,
        req_ids=["twice"],
        mm_hashes_list=[["same", "same"]],
        mm_positions=[
            [
                PlaceholderRange(offset=100, length=20),
                PlaceholderRange(offset=900, length=20),
            ]
        ],
    )
    scheduler.add_request(request)

    (job,) = _step(scheduler).lane_jobs
    assert job.new_req.req_id == "twice"


def test_lane_runs_multimodal_max_jobs_jobs_with_images():
    scheduler = _scheduler(
        lane_kwargs={"multimodal": True, "max_jobs": 4, "multimodal_max_jobs": 2}
    )
    for req_id in ("a", "b", "c"):
        scheduler.add_request(_image(req_id))

    jobs = _step(scheduler).lane_jobs
    assert [job.new_req.req_id for job in jobs] == ["a", "b"]


def _handing_over(scheduler):
    """A lane that encodes for the main path, and a request whose image
    crosses the lane's end."""
    scheduler.lane.encoder_cache_manager = scheduler.encoder_cache_manager
    request = _image("tail", offset=LONG - 20)
    scheduler.add_request(request)
    (job,) = _step(scheduler).lane_jobs
    assert job.handover == (0,)
    return request, job


def test_lane_hands_the_tail_image_over_to_the_main_path():
    """The main path takes the job's output of an input it computes past the
    lane's end, and does not encode it."""
    scheduler = _scheduler(lane_kwargs={"multimodal": True})
    request, job = _handing_over(scheduler)
    manager = scheduler.encoder_cache_manager
    assert "tail-image" not in manager.cached

    _step(scheduler, LaneReport(finished={job.job_id}))
    out = _step(scheduler)

    assert request.request_id in out.num_scheduled_tokens
    assert request.request_id not in out.scheduled_encoder_inputs
    # Computed in that step: freeable, as an output the main path encoded.
    assert manager.cached["tail-image"] == set()
    assert "tail-image" in manager.freeable


def test_lane_does_not_hand_over_what_the_main_path_has():
    scheduler = _scheduler(lane_kwargs={"multimodal": True})
    scheduler.lane.encoder_cache_manager = scheduler.encoder_cache_manager
    manager = scheduler.encoder_cache_manager
    manager.cached["tail-image"] = set()
    manager.num_embeds_by_hash["tail-image"] = 20
    manager.freeable["tail-image"] = 20
    scheduler.add_request(_image("tail", offset=LONG - 20))

    (job,) = _step(scheduler).lane_jobs
    assert job.handover == ()
    # The request holds it until the main path reaches it.
    assert manager.cached["tail-image"] == {"tail"}


@pytest.mark.parametrize("report_first", [False, True])
def test_aborted_job_leaves_its_handover_freeable(report_first):
    """Every rank's main runner holds the outputs: the main path registers
    them for eviction, as for any freed request."""
    scheduler = _scheduler(lane_kwargs={"multimodal": True})
    request, job = _handing_over(scheduler)
    manager = scheduler.encoder_cache_manager
    if report_first:
        scheduler.lane.update(LaneReport(finished={job.job_id}))
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    if not report_first:
        _step(scheduler, LaneReport(finished={job.job_id}))

    assert manager.cached["tail-image"] == set()
    assert "tail-image" in manager.freeable


def _encoding_for_main(lane_kwargs=None):
    scheduler = _scheduler(lane_kwargs={"multimodal": True, **(lane_kwargs or {})})
    scheduler.lane.encoder_cache_manager = scheduler.encoder_cache_manager
    return scheduler


@pytest.mark.parametrize(
    "case", ["short", "end_at_start", "prompt_logprobs", "preempted", "exact_end"]
)
def test_lane_encodes_first_for_a_request_it_does_not_prefill(case):
    """A request the lane does not prefill waits, without blocks, for a job
    that only encodes its inputs; once every rank has reported it, the main
    path prefills it and encodes nothing."""
    from vllm.multimodal.inputs import PlaceholderRange

    scheduler = _encoding_for_main()
    if case == "end_at_start":
        # With Mamba align caching and a drafter, a short prompt's lane end
        # falls back to its start.
        lane = scheduler.lane
        lane.mamba_align, lane.mamba_state_block_size, lane.use_eagle = (
            True,
            256,
            True,
        )
    if case == "exact_end":
        manager = scheduler.kv_cache_manager
        exact_end = manager.coordinator.exact_end
        extend = manager.extend_exact_end

        def extend_with_hit(request, blocks, hit):
            out = extend(request, blocks, hit)
            exact_end.hits[request.request_id] = SimpleNamespace(
                hit_requests={request.request_id}
            )
            return out

        manager.extend_exact_end = extend_with_hit
        exact_end.consume = lambda request: exact_end.hits.pop(request.request_id, None)
    if case == "prompt_logprobs":
        (request,) = create_requests(
            1,
            num_tokens=LONG,
            prompt_logprobs=1,
            req_ids=["L"],
            mm_hashes_list=[["L-image"]],
            mm_positions=[[PlaceholderRange(offset=100, length=20)]],
        )
    else:
        # Under one lane chunk: the lane cannot prefill it.
        short = case in ("short", "end_at_start")
        request = _image(num_tokens=200 if short else LONG)
    scheduler.add_request(request)
    if case == "preempted":
        request.status = RequestStatus.PREEMPTED
    status = request.status
    pool = scheduler.kv_cache_manager.block_pool
    free = pool.get_num_free_blocks()

    out = _step(scheduler)

    (job,) = out.lane_jobs
    assert job.end == job.new_req.num_computed_tokens == 0
    assert job.handover == (0,)
    assert request.status == RequestStatus.WAITING_FOR_LANE
    assert request.request_id not in out.num_scheduled_tokens
    assert pool.get_num_free_blocks() == free
    assert request not in scheduler._inflight_prefills
    # Waits while no rank has reported.
    out = _step(scheduler, LaneReport(finished={job.job_id}))
    assert request.request_id not in out.num_scheduled_tokens

    out = _step(scheduler)

    assert not out.lane_jobs
    assert out.num_scheduled_tokens[request.request_id] == request.num_prompt_tokens
    assert request.request_id not in out.scheduled_encoder_inputs
    resumed = [r.req_id for r in out.scheduled_new_reqs]
    assert (request.request_id in resumed) == (status == RequestStatus.WAITING)
    assert not scheduler.lane.jobs and not scheduler.lane.job_of_request


def test_main_path_keeps_what_it_has_for_a_request_the_lane_does_not_prefill():
    """No job when the main path's encoder cache has every input; the request
    keeps them there until it has computed them."""
    scheduler = _encoding_for_main()
    manager = scheduler.encoder_cache_manager
    manager.cached["L-image"] = set()
    manager.num_embeds_by_hash["L-image"] = 20
    manager.freeable["L-image"] = 20
    request = _image(num_tokens=200)
    assert not scheduler.lane.encode_first(request, 0)
    assert manager.cached["L-image"] == {"L"}
    assert "L-image" not in manager.freeable
    scheduler.add_request(request)

    out = _step(scheduler)

    assert not out.lane_jobs
    assert request.request_id in out.num_scheduled_tokens
    assert request.request_id not in out.scheduled_encoder_inputs


def test_request_waits_for_the_lane_to_encode_first():
    """With the lane full, the request waits for the lane; the main path does
    not encode it meanwhile."""
    scheduler = _encoding_for_main({"max_jobs": 1})
    scheduler.add_request(_long("first"))
    (first,) = _step(scheduler).lane_jobs
    request = _image(num_tokens=200)
    scheduler.add_request(request)

    out = _step(scheduler)
    assert not out.lane_jobs
    assert request.status == RequestStatus.WAITING
    assert request in scheduler.skipped_waiting
    assert request.request_id not in out.num_scheduled_tokens

    _step(scheduler, LaneReport(finished={first.job_id}))
    (job,) = _step(scheduler).lane_jobs
    assert job.new_req.req_id == request.request_id
    assert job.end == job.new_req.num_computed_tokens


def test_jobs_that_only_encode_count_against_multimodal_max_jobs():
    scheduler = _encoding_for_main({"max_jobs": 4, "multimodal_max_jobs": 2})
    # Room for every handover in the main path's encoder cache.
    scheduler.lane.encoder_cache_manager = EncoderCacheManager(cache_size=100)
    for req_id in ("a", "b", "c"):
        scheduler.add_request(_image(req_id, num_tokens=200))

    jobs = _step(scheduler).lane_jobs
    assert [job.new_req.req_id for job in jobs] == ["a", "b"]


@pytest.mark.parametrize("report_first", [False, True])
def test_aborted_request_frees_what_its_job_encoded(report_first):
    scheduler = _encoding_for_main()
    request = _image(num_tokens=200)
    scheduler.add_request(request)
    (job,) = _step(scheduler).lane_jobs
    manager = scheduler.encoder_cache_manager
    if report_first:
        scheduler.lane.update(LaneReport(finished={job.job_id}))
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    if not report_first:
        assert request.request_id in scheduler.requests
        _step(scheduler, LaneReport(finished={job.job_id}))

    assert request.request_id not in scheduler.requests
    assert not scheduler.lane.jobs and not scheduler.lane.job_of_request
    assert manager.cached["L-image"] == set()
    assert "L-image" in manager.freeable


def test_recurring_image_keeps_its_handover_until_its_last_place():
    """The main path cannot encode an image the lane handed over: when the
    image recurs, the request keeps it past its first place, across a main
    path chunk, so another handover cannot evict it."""
    from vllm.multimodal.inputs import PlaceholderRange

    scheduler = _scheduler(
        lane_kwargs={"multimodal": True}, long_prefill_token_threshold=500
    )
    manager = scheduler.encoder_cache_manager = EncoderCacheManager(cache_size=20)
    scheduler.lane.encoder_cache_manager = manager
    scheduler.max_num_encoder_input_tokens = 64
    # Another request, so the threshold splits the prompt.
    _decoding(scheduler)
    (request,) = create_requests(
        1,
        num_tokens=LONG,
        max_tokens=100,
        prompt_logprobs=1,
        req_ids=["twice"],
        mm_hashes_list=[["same", "same"]],
        mm_positions=[
            [
                PlaceholderRange(offset=100, length=20),
                PlaceholderRange(offset=900, length=20),
            ]
        ],
    )
    scheduler.add_request(request)
    (job,) = _step(scheduler).lane_jobs
    assert job.handover == (0,)
    _step(scheduler, LaneReport(finished={job.job_id}))

    out = _step(scheduler)
    assert out.num_scheduled_tokens["twice"] == 500
    assert manager.cached["same"] == {"twice"}
    other = _image("other", num_tokens=200)
    manager.take_handover(other, 0)
    assert "same" in manager.cached and "same" not in manager.freed

    out = _step(scheduler)
    assert out.num_scheduled_tokens["twice"] == 500
    assert "twice" not in out.scheduled_encoder_inputs
    assert manager.cached["same"] == set()


def _images(req_id, hashes):
    """A short prompt (the lane only encodes it) with these images."""
    from vllm.multimodal.inputs import PlaceholderRange

    (request,) = create_requests(
        1,
        num_tokens=200,
        max_tokens=100,
        req_ids=[req_id],
        mm_hashes_list=[hashes],
        mm_positions=[
            [
                PlaceholderRange(offset=100 + 30 * i, length=20)
                for i in range(len(hashes))
            ]
        ],
    )
    return request


def _held(manager, hashes, freeable=()):
    """The main path's cache holds these outputs (``freeable``: unreferenced)."""
    for mm_hash in hashes:
        request = _images(f"holder-{mm_hash}", [mm_hash])
        manager.take_handover(request, 0)
        if mm_hash in freeable:
            manager.free(request)


@pytest.mark.parametrize("in_flight", [False, True])
def test_handover_does_not_evict_what_a_job_hands_over(in_flight):
    """An output that a job hands over may already be in a rank's main
    runner, before every rank has reported the job: no handover evicts it,
    neither one of the same job (``in_flight=False``: the job hands over X
    and H) nor another job's (``in_flight=True``: Y's job finishes while H's
    is in flight). H is freeable, from an earlier job of another request."""
    scheduler = _encoding_for_main({"max_jobs": 4, "multimodal_max_jobs": 2})
    lane = scheduler.lane
    manager = lane.encoder_cache_manager = EncoderCacheManager(cache_size=40)
    if in_flight:
        first, second = _images("first", ["Y"]), _images("second", ["H"])
        assert lane.encode_first(first, 0) and lane.encode_first(second, 0)
    else:
        first = _images("first", ["X", "H"])
        assert lane.encode_first(first, 0)
    job_id = lane.job_of_request["first"]
    _held(manager, ["H", "Z"], freeable={"H"})
    assert manager.num_free_slots == 0

    lane.update(LaneReport(finished={job_id}))
    lane.promote(first, scheduler.kv_cache_manager)

    assert "H" in manager.cached and "H" not in manager.freed
    assert manager.cached["H"] == (set() if in_flight else {"first"})


def test_job_holds_the_inputs_the_main_cache_already_has():
    """A job hands over B; A, freeable in the main path's encoder cache, is
    held by its request once the job is issued, so another handover does
    not evict it before the main path reaches it."""
    scheduler = _encoding_for_main()
    lane = scheduler.lane
    manager = lane.encoder_cache_manager = EncoderCacheManager(cache_size=40)
    _held(manager, ["A"], freeable={"A"})
    request = _images("first", ["A", "B"])
    assert lane.encode_first(request, 0)
    (job,) = lane.take_jobs()
    assert job.handover == (1,)
    assert manager.cached["A"] == {"first"} and "A" not in manager.freeable

    _held(manager, ["C", "D"])

    assert "A" in manager.cached and "A" not in manager.freed


def test_request_waits_rather_than_hold_what_a_job_in_flight_counts_on():
    """X's job counted freeable H as room for its handover; a request that
    needs only H waits, holding nothing, until X is registered, instead of
    holding H and leaving X beyond the cache."""
    scheduler = _encoding_for_main()
    lane = scheduler.lane
    manager = lane.encoder_cache_manager = EncoderCacheManager(cache_size=40)
    _held(manager, ["H", "Z"], freeable={"H"})
    first, hit = _images("first", ["X"]), _images("hit", ["H"])
    assert lane.encode_first(first, 0)
    (job,) = lane.take_jobs()

    assert lane.encode_first(hit, 0) and lane.deferred
    assert manager.cached["H"] == set()

    lane.update(LaneReport(finished={job.job_id}))
    lane.promote(first, scheduler.kv_cache_manager)
    assert manager.num_free_slots == 0 and "H" not in manager.cached


def test_input_in_the_prefix_hit_does_not_make_a_request_wait():
    """X's job counted freeable H as room for its handover. A request with H
    inside its prefix cache hit and W after it needs only W, which the cache
    has: it goes ahead holding W, and H stays room for X."""
    scheduler = _encoding_for_main()
    lane = scheduler.lane
    manager = lane.encoder_cache_manager = EncoderCacheManager(cache_size=40)
    _held(manager, ["H", "W"], freeable={"H"})
    first, hit = _images("first", ["X"]), _images("hit", ["H", "W"])
    assert lane.encode_first(first, 0)
    (job,) = lane.take_jobs()

    # H ends at 120, W starts at 130.
    assert not lane.encode_first(hit, 125) and not lane.deferred
    assert manager.cached["H"] == set() and "hit" in manager.cached["W"]

    lane.update(LaneReport(finished={job.job_id}))
    lane.promote(first, scheduler.kv_cache_manager)
    assert "H" not in manager.cached and "first" in manager.cached["X"]


def test_waiting_request_lets_go_of_what_it_holds():
    """A preempted request holds B from a job that only encoded it; its
    prefix hit now misses A too, and A and B together exceed the cache. It
    waits holding nothing, so the next try takes the lane for A."""
    scheduler = _encoding_for_main()
    lane = scheduler.lane
    manager = lane.encoder_cache_manager = EncoderCacheManager(cache_size=30)
    request = _images("R", ["A", "B"])
    manager.take_handover(request, 1)

    assert lane.encode_first(request, 0) and lane.deferred
    assert not lane.take_jobs() and manager.cached["B"] == set()

    assert lane.encode_first(request, 0) and not lane.deferred
    (job,) = lane.take_jobs()
    assert job.handover == (0,)


def test_handover_waits_for_room_in_the_main_encoder_cache():
    """While the main path holds handed-over outputs that fill its encoder
    cache, the next job with a handover waits, as for a lane slot; once the
    main path has computed them, it takes the lane."""
    scheduler = _encoding_for_main()
    manager = scheduler.lane.encoder_cache_manager = EncoderCacheManager(cache_size=20)
    scheduler.encoder_cache_manager = manager
    first, second = _images("first", ["A"]), _images("second", ["B"])
    scheduler.add_request(first)
    scheduler.add_request(second)
    (job,) = _step(scheduler).lane_jobs
    assert job.new_req.req_id == "first"
    _step(scheduler, LaneReport(finished={job.job_id}))

    out = _step(scheduler)
    assert out.num_scheduled_tokens["first"] == first.num_prompt_tokens
    assert not out.lane_jobs
    assert second.status == RequestStatus.WAITING
    assert second in scheduler.skipped_waiting
    assert "A" in manager.freeable

    (job,) = _step(scheduler).lane_jobs
    assert job.new_req.req_id == "second"


def test_image_takes_the_main_path_once_the_lane_is_off():
    """A lane that turned itself off (or never started) leaves no prompt
    waiting for it."""
    scheduler = _scheduler(lane_kwargs={"multimodal": True, "max_jobs": 1})
    scheduler.add_request(_long("first"))
    assert _step(scheduler).lane_jobs
    image = _image("image")
    scheduler.add_request(image)
    _step(scheduler)
    assert image.status == RequestStatus.WAITING

    scheduler.lane.unsupported_reason = "a lane job failed"
    out = _step(scheduler)
    assert image.request_id in out.num_scheduled_tokens
    assert image.status == RequestStatus.RUNNING


@pytest.mark.parametrize("lane_state", ["running", "unsupported", "stopped"])
def test_main_path_encodes_without_the_host_region(lane_state):
    # Without an ECCPUConnector ec_both instance the lane is not the
    # instance's encoder (lane_encodes_for_main): the main path encodes.
    scheduler = _scheduler(lane_kwargs={"multimodal": True})
    assert scheduler.lane is not None
    assert not scheduler.lane.encodes_to_host
    # Give this fixture's text model a budget for the image placeholder.
    scheduler.encoder_cache_manager = EncoderCacheManager(cache_size=64)
    scheduler.max_num_encoder_input_tokens = 64
    if lane_state == "unsupported":
        scheduler.lane.unsupported_reason = "lane unsupported"
    elif lane_state == "stopped":
        scheduler.lane = None
    image = _image("main-image")
    image.sampling_params.prompt_logprobs = 1
    scheduler.add_request(image)
    assert scheduler.schedule().scheduled_encoder_inputs == {"main-image": [0]}


@pytest.mark.parametrize(
    "deepstack, unchunked, ec, ec_role, takes",
    [
        ([], False, None, None, True),
        ([5, 11], False, None, None, False),
        ([], True, None, None, False),
        ([], False, "ECCPUConnector", "ec_both", True),
        ([], False, "ECCPUConnector", "ec_consumer", True),
        ([], False, "ECExampleConnector", "ec_both", True),
        ([], False, "ECExampleConnector", "ec_producer", True),
        ([], False, "ECOtherConnector", "ec_both", False),
    ],
)
def test_lane_takes_multimodal_only_where_it_can_run_the_encoder(
    monkeypatch, deepstack, unchunked, ec, ec_role, takes
):
    import vllm.v1.lane as lane_module
    from vllm.v1.lane import lane_encodes_for_main, lane_takes_multimodal

    reason: str | None = None
    monkeypatch.setattr(lane_module, "lane_unsupported_reason", lambda _: reason)
    config = SimpleNamespace(
        prefill_lane_config=SimpleNamespace(multimodal=True, enabled=True),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                vision_config=SimpleNamespace(deepstack_visual_indexes=deepstack)
            )
        ),
        scheduler_config=SimpleNamespace(disable_chunked_mm_input=unchunked),
        ec_transfer_config=ec and SimpleNamespace(ec_connector=ec, ec_role=ec_role),
    )
    assert lane_takes_multimodal(config) is takes
    # Only an ECCPUConnector ec_both instance has the lane as its encoder.
    assert lane_encodes_for_main(config) is (
        takes and ec == "ECCPUConnector" and ec_role == "ec_both"
    )
    config.prefill_lane_config.multimodal = False
    assert not lane_encodes_for_main(config)
    config.prefill_lane_config.multimodal = True
    reason = "lane unsupported"
    assert not lane_encodes_for_main(config)
    reason = None
    config.prefill_lane_config.enabled = False
    assert not lane_encodes_for_main(config)


# The lane as the instance's encoder (lane_encodes_for_main): an ECCPU
# ec_both host region holds every output; the main path encodes none.

HOST_ROWS = 20  # Rows per image of _images.


def _encoding_to_host(monkeypatch, num_blocks=8, lane_kwargs=None):
    """A lane that writes the outputs to a real ECCPU scheduler's host region,
    one block per image."""
    import uuid

    import vllm.distributed.ec_transfer.ec_connector.cpu.scheduler as sched_mod
    from tests.v1.ec_connector.unit.utils import create_ec_vllm_config
    from vllm.distributed.ec_transfer.ec_connector.cpu.ec_shared_region import (
        ECSharedRegion,
    )
    from vllm.distributed.ec_transfer.ec_connector.cpu.scheduler import (
        ECCPUScheduler,
    )

    ec_config = create_ec_vllm_config(ec_role="ec_both")
    width = ec_config.model_config.get_inputs_embeds_size()
    region = ECSharedRegion(
        engine_id=str(uuid.uuid4()),
        num_blocks=num_blocks,
        block_size_bytes=HOST_ROWS * width * 2,
    )
    monkeypatch.setattr(sched_mod, "create_ec_shared_region", lambda cfg: region)
    host = ECCPUScheduler(ec_config)
    scheduler = _scheduler(lane_kwargs={"multimodal": True, **(lane_kwargs or {})})
    lane = scheduler.lane
    lane.ec_connector = host
    lane.encodes_to_host = True
    return scheduler, lane, host


def _ready(host, *hashes):
    """The saves of these outputs have landed (rank 0's D2H completed)."""
    from vllm.distributed.ec_transfer.ec_connector.cpu.common import (
        ECCPUWorkerMetadata,
    )

    host.update_connector_output(
        SimpleNamespace(
            ec_connector_worker_meta=ECCPUWorkerMetadata(completed_saves=list(hashes))
        )
    )


def _evictable(host, mm_hash):
    return host._cache.get(mm_hash).evictable


def test_admission_miss_encodes_to_the_host_region_then_loads_once_ready(
    monkeypatch,
):
    """A has an output in the host region, B none: the request waits for a
    job that only encodes B and saves it to the region (no handover to the
    main path). Once the job is reported it still waits while B's save has
    not landed; then it goes ahead, its outputs pinned, and the main path
    loads both from the region."""
    scheduler, lane, host = _encoding_to_host(monkeypatch)
    host._cache.alloc("A", 1, (HOST_ROWS, 32))
    _ready(host, "A")
    request = _images("R", ["A", "B"])

    assert lane.encode_first(request, 0) and not lane.deferred
    (job,) = lane.take_jobs()
    assert job.handover == (1,) and job.end == 0
    assert list(job.ec_metadata.saves) == ["B"] and not job.ec_metadata.loads
    # A is pinned before B's blocks are allocated.
    assert not _evictable(host, "A")
    assert not host._cache.get("B").ready

    lane.update(LaneReport(finished={job.job_id}))
    assert lane.promote(request, scheduler.kv_cache_manager) == RequestStatus.WAITING
    # Every rank reported the job; B's D2H runs on another stream.
    assert lane.encode_first(request, 0) and lane.deferred
    assert not lane.take_jobs()

    _ready(host, "B")
    assert not lane.encode_first(request, 0) and not lane.deferred
    assert not lane.take_jobs()
    assert host._request_pins["R"] == {"A", "B"}
    assert host.has_cache_item("A") and host.has_cache_item("B")
    assert not lane._handover(request, 0) and not lane._in_flight()


def test_outputs_stay_pinned_until_the_request_finishes(monkeypatch):
    """A running request's outputs are never evicted: the pins taken at
    admission go only when the request finishes."""
    scheduler, lane, host = _encoding_to_host(monkeypatch, num_blocks=2)
    for mm_hash in ("A", "B"):
        host._cache.alloc(mm_hash, 1, (HOST_ROWS, 32))
    _ready(host, "A", "B")
    request = _images("R", ["A", "B"])
    assert not lane.encode_first(request, 0)
    # Asked again (preempted, resumed): pinned once.
    assert not lane.encode_first(request, 0)

    assert host._cache.alloc("C", 1, (HOST_ROWS, 32)) is None

    host.request_finished(request)
    assert _evictable(host, "A") and _evictable(host, "B")
    assert host._cache.alloc("C", 1, (HOST_ROWS, 32)) is not None


def test_prefix_hit_encodes_nothing(monkeypatch):
    """A lies in the prefix cache hit (it ends at 120): neither encoded nor
    pinned; B, past it and in the region, is pinned."""
    scheduler, lane, host = _encoding_to_host(monkeypatch)
    host._cache.alloc("B", 1, (HOST_ROWS, 32))
    _ready(host, "B")
    request = _images("R", ["A", "B"])

    assert not lane.encode_first(request, 125) and not lane.deferred
    assert not lane.take_jobs()
    assert host._request_pins["R"] == {"B"} and host._cache.get("A") is None


def test_encode_job_waits_for_a_lane_slot(monkeypatch):
    """With the lane's encoding jobs all busy, the request waits beside the
    queue and pins nothing yet."""
    scheduler, lane, host = _encoding_to_host(
        monkeypatch, lane_kwargs={"max_jobs": 1, "multimodal_max_jobs": 1}
    )
    first, second = _images("first", ["X"]), _images("second", ["Y"])
    assert lane.encode_first(first, 0) and not lane.deferred
    assert lane.encode_first(second, 0) and lane.deferred
    assert len(lane.take_jobs()) == 1 and host._cache.get("Y") is None
    assert "second" not in host._request_pins


def test_shared_output_being_written_is_not_encoded_twice(monkeypatch):
    """Another request's job is writing X: the request waits for the save
    rather than issue a second job for it."""
    scheduler, lane, host = _encoding_to_host(monkeypatch)
    first, second = _images("first", ["X"]), _images("second", ["X"])
    assert lane.encode_first(first, 0)
    assert lane.encode_first(second, 0) and lane.deferred
    assert len(lane.take_jobs()) == 1


def test_prefill_waits_for_an_output_another_job_is_writing(monkeypatch):
    """Another request's job is writing X: a request the lane would prefill
    over X waits for that save beside the queue rather than encode X again,
    then takes the lane and loads it."""
    scheduler, lane, host = _encoding_to_host(
        monkeypatch, lane_kwargs={"max_jobs": 2, "multimodal_max_jobs": 2}
    )
    from vllm.multimodal.inputs import PlaceholderRange

    first = _images("first", ["X"])
    (second,) = create_requests(
        1,
        num_tokens=MIN_TOKENS,
        max_tokens=100,
        req_ids=["second"],
        mm_hashes_list=[["X", "Y"]],
        mm_positions=[
            [PlaceholderRange(offset=100, length=20), PlaceholderRange(150, 20)]
        ],
    )
    assert lane.encode_first(first, 0)
    assert lane.admit(second, 0) is None and lane.deferred

    _ready(host, "X")
    assert lane.admit(second, 0) is not None and not lane.deferred


def _whole_request_fits(host):
    """The host region's admission by whole entries (the connector's
    can_admit): what the request still lacks fits in the free blocks and
    those of ready, unpinned entries other than its own."""

    def can_admit(request, num_computed_tokens):
        cache = host._cache
        needed = taken = 0
        seen: set[str] = set()
        for feature in request.mm_features:
            pos = feature.mm_position
            mm_hash = feature.identifier
            if mm_hash in seen or pos.offset + pos.length <= num_computed_tokens:
                continue
            seen.add(mm_hash)
            entry = cache.get(mm_hash)
            if entry is None:
                needed += host._num_blocks(host._producer_shape(feature))
            elif entry.evictable:
                taken += len(entry.block_ids)
        available = len(cache._free_blocks) + cache._evictable_block_count
        return needed <= available - taken

    return can_admit


def test_requests_short_of_room_wait_without_pins(monkeypatch):
    """Four blocks; a running request R pins two. A and B each have one
    ready output and lack one of three blocks, which fits on its own but not
    now. Admitted as the scheduler does (can_admit, then encode_first),
    neither pins its ready output while it waits, so once R finishes A
    takes the room and B waits for it (no request holds part of it)."""
    from vllm.multimodal.inputs import PlaceholderRange

    scheduler, lane, host = _encoding_to_host(
        monkeypatch,
        num_blocks=4,
        lane_kwargs={"max_jobs": 2, "multimodal_max_jobs": 2},
    )
    monkeypatch.setattr(host, "can_admit", _whole_request_fits(host))
    for mm_hash in ("r1", "r2", "a1", "b1"):
        host._cache.alloc(mm_hash, 1, (HOST_ROWS, 32))
    _ready(host, "r1", "r2", "a1", "b1")
    running = _images("R", ["r1", "r2"])
    host.pin_request(running, 0)
    a, b = create_requests(
        2,
        num_tokens=300,
        max_tokens=100,
        req_ids=["A", "B"],
        mm_hashes_list=[["a1", "a2"], ["b1", "b2"]],
        mm_positions=[
            [
                PlaceholderRange(offset=100, length=HOST_ROWS),
                PlaceholderRange(offset=150, length=3 * HOST_ROWS),
            ]
        ]
        * 2,
    )

    def admit(request):
        return host.can_admit(request, 0) and lane.encode_first(request, 0)

    assert not admit(a) and not admit(b)
    assert not host._request_pins.get("A") and not host._request_pins.get("B")
    assert not lane.take_jobs()

    host.request_finished(running)
    assert admit(a) and not lane.deferred
    (job,) = lane.take_jobs()
    assert list(job.ec_metadata.saves) == ["a2"]
    assert host._request_pins["A"] == {"a1"}
    assert not admit(b) and not host._request_pins.get("B")
