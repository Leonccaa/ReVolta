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


def _scheduler(lane: bool = True, lane_kwargs=None, mixed_prefill=False, **kwargs):
    scheduler = create_scheduler(
        max_num_batched_tokens=8192,
        enable_prefix_caching=True,
        block_size=BLOCK,
        **kwargs,
    )
    # Mixed prefill pacing defaults on only on CUDA hosts; most cases expect
    # the token counts of the plain scheduler on every host.
    scheduler.mixed_prefill_enabled = mixed_prefill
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
    assert not scheduler.can_wait_for_lane()
    out = _step(scheduler)
    assert out.aborted_lane_job_ids == (job.job_id,)
    assert request.request_id in scheduler.requests

    _step(scheduler, LaneReport(finished={job.job_id}))
    assert _step(scheduler).aborted_lane_job_ids == ()
    assert scheduler.lane.stats.lane_tokens == 0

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


@pytest.mark.parametrize("mixed_prefill", [False, True])
def test_lane_off_schedule_unchanged(mixed_prefill):
    def run(scheduler):
        trace = []
        for i, n in enumerate((10, LONG, 40, LONG)):
            (request,) = create_requests(1, num_tokens=n, req_ids=[f"r{i}"])
            scheduler.add_request(request)
            out = scheduler.schedule()
            result = _output(out)
            # Like the runner: no sampled token while a prefill is chunked.
            result.sampled_token_ids = [
                [] if scheduler.requests[req_id].is_prefill_chunk else tokens
                for req_id, tokens in zip(result.req_ids, result.sampled_token_ids)
            ]
            scheduler.update_from_output(out, result)
            trace.append((dict(out.num_scheduled_tokens), out.lane_jobs))
        return trace

    assert not PrefillLaneConfig().enabled
    baseline = _scheduler(lane=False, mixed_prefill=mixed_prefill)
    assert baseline.lane is None
    trace = run(baseline)
    assert all(jobs == [] for _, jobs in trace)
    # Lane on, but never admitted (prompts below the threshold): same schedule.
    gated = _scheduler(mixed_prefill=mixed_prefill)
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
    "interval, end",
    # The job ends at 992: a boundary there is the lane's own end state. One
    # before it ends the job there, unless that leaves it below the threshold.
    [(None, 992), (0, 992), (256, None), (512, 512), (992, 992), (2048, 992)],
)
def test_lane_ends_a_job_at_a_retained_state_boundary(interval, end):
    # The main path keeps a state every prefix_cache_retention_interval tokens
    # in align mode; the lane keeps one only at its end.
    scheduler = _scheduler()
    lane = scheduler.lane
    lane.mamba_align = True
    lane.retention_interval = interval
    request = _long(num_tokens=1000)
    assert lane.admit(request, 0) == end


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


@pytest.mark.parametrize("hit", [False, True])
def test_abort_keeps_lane_encoder_transfers_running(monkeypatch, hit):
    # The first chunk can finish before the job reaches its image. Its
    # pending save (miss) or pinned load (hit) still needs a worker report.
    scheduler, _, host = _encoding_to_host(monkeypatch)
    try:
        if hit:
            host._cache.alloc("L-image", 1, (HOST_ROWS, 32))
            _ready(host, "L-image")
        scheduler.add_request(_image(num_tokens=2000, offset=1500))
        (job,) = _step(scheduler).lane_jobs
        meta = job.ec_metadata
        assert meta.loads if hit else meta.saves
        scheduler.finish_requests("L", RequestStatus.FINISHED_ABORTED)
        out = _step(scheduler)
        assert "L" in out.finished_req_ids
        assert not out.aborted_lane_job_ids
    finally:
        host.shutdown()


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
    job that only encodes B and saves it to the region. Once the job is
    reported it still waits while B's save has not landed; then it goes
    ahead, its outputs pinned, and the main path loads both from the
    region."""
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


def test_outputs_stay_pinned_until_the_request_finishes(monkeypatch):
    """A running request's outputs are never evicted before it computes
    them: the pins taken at admission go at the latest when the request
    finishes."""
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


def test_outputs_evictable_once_the_prefill_is_done(monkeypatch):
    """Through the scheduler: a request the main path prefills pins its
    outputs at admission and lets go of them with the step that computes
    them; while it decodes only the main path's resident loads hold them."""
    from vllm.distributed.ec_transfer.ec_connector.cpu.common import (
        ECCPUWorkerMetadata,
    )
    from vllm.v1.core.encoder_cache_manager import EncoderCacheManager

    scheduler, lane, host = _encoding_to_host(monkeypatch)
    monkeypatch.setattr(scheduler, "ec_connector", host)
    # The scheduler reads the connector's role (the host scheduler stands in).
    monkeypatch.setattr(host, "is_consumer", True, raising=False)
    # The text model has no encoder budget of its own.
    scheduler.max_num_encoder_input_tokens = 1024
    scheduler.encoder_cache_manager = EncoderCacheManager(cache_size=1024)
    for mm_hash in ("A", "B"):
        host._cache.alloc(mm_hash, 1, (HOST_ROWS, 32))
    _ready(host, "A", "B")
    request = _images("R", ["A", "B"])
    scheduler.add_request(request)

    out = scheduler.schedule()
    assert out.num_scheduled_tokens["R"] == 200
    assert host._request_pins["R"] == {"A", "B"}
    loads = out.ec_connector_metadata.loads
    scheduler.update_from_output(out, _output(out))
    assert request.num_output_tokens == 1 and not host._request_pins["R"]
    assert not _evictable(host, "A") and not _evictable(host, "B")
    host.update_connector_output(
        SimpleNamespace(
            ec_connector_worker_meta=ECCPUWorkerMetadata(
                completed_loads=[load[0] for load in loads.values()]
            )
        )
    )
    # The request no longer pins them; the main path's loads, read host
    # resident, hold them until its encoder cache lets go of them.
    assert not host._request_pins["R"]


def test_confirmed_tokens_unpin_outputs(monkeypatch):
    """The scheduler unpins by the confirmed tokens, as it frees the GPU
    encoder cache: tokens of a step still in flight do not count. The
    drafter reads one token past a step's tokens, so it is done with B
    before the target is (B ends at 150)."""
    scheduler, lane, host = _encoding_to_host(monkeypatch)
    monkeypatch.setattr(scheduler, "ec_connector", host)
    # The scheduler reads the connector's role (the host scheduler stands in).
    monkeypatch.setattr(host, "is_consumer", True, raising=False)
    for mm_hash in ("A", "B"):
        host._cache.alloc(mm_hash, 1, (HOST_ROWS, 32))
    _ready(host, "A", "B")
    request = _images("R", ["A", "B"])
    assert not lane.encode_first(request, 0)

    request.num_computed_tokens = 160
    request.num_in_flight_tokens = 20
    scheduler._free_encoder_inputs(request)
    assert not _evictable(host, "B")
    request.num_in_flight_tokens = 10
    scheduler._free_encoder_inputs(request)
    assert _evictable(host, "B")


def test_preempted_request_finds_its_unpinned_outputs_again(monkeypatch):
    """Preempted after computing A and B (unpinned), the request starts over:
    B, still in the region, is pinned again; A, evicted since, gets a job
    that encodes it."""
    scheduler, lane, host = _encoding_to_host(monkeypatch, num_blocks=2)
    for mm_hash in ("A", "B"):
        host._cache.alloc(mm_hash, 1, (HOST_ROWS, 32))
    _ready(host, "A", "B")
    request = _images("R", ["A", "B"])
    assert not lane.encode_first(request, 0)
    host.unpin_request(request, 125)
    host.unpin_request(request, 200)
    assert _evictable(host, "A") and _evictable(host, "B")
    # Another request's output evicts A (unpinned first).
    assert host._cache.alloc("C", 1, (HOST_ROWS, 32)) is not None
    assert host._cache.get("A") is None

    assert lane.encode_first(request, 0) and not lane.deferred
    (job,) = lane.take_jobs()
    assert job.handover == (0,)
    assert host._request_pins["R"] == {"B"} and not _evictable(host, "B")
    host.request_finished(request)
    assert _evictable(host, "B")


def test_prefix_hit_outputs_are_not_unpinned(monkeypatch):
    """A lies in the prefix cache hit, so the request never pinned it:
    passing it unpins only B, leaving the pin another request holds on A."""
    scheduler, lane, host = _encoding_to_host(monkeypatch)
    for mm_hash in ("A", "B"):
        host._cache.alloc(mm_hash, 1, (HOST_ROWS, 32))
    _ready(host, "A", "B")
    other = _images("O", ["A"])
    assert not lane.encode_first(other, 0)
    request = _images("R", ["A", "B"])
    assert not lane.encode_first(request, 125)
    assert host._request_pins["R"] == {"B"}

    host.unpin_request(request, 200)
    assert _evictable(host, "B") and not _evictable(host, "A")
    host.request_finished(request)
    assert not _evictable(host, "A")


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


@pytest.mark.parametrize(
    "case", ["short", "end_at_start", "prompt_logprobs", "preempted", "exact_end"]
)
def test_lane_encodes_first_for_a_request_it_does_not_prefill(monkeypatch, case):
    """A request the lane does not prefill waits, without blocks, for a job
    that only encodes its inputs into the host region; once every rank has
    reported it and the save has landed, the main path prefills it and
    encodes nothing."""
    from vllm.multimodal.inputs import PlaceholderRange

    scheduler, lane, host = _encoding_to_host(monkeypatch)
    if case == "end_at_start":
        # With Mamba align caching and a drafter, a short prompt's lane end
        # falls back to its start.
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
    assert list(job.ec_metadata.saves) == ["L-image"]
    assert request.status == RequestStatus.WAITING_FOR_LANE
    assert request.request_id not in out.num_scheduled_tokens
    assert pool.get_num_free_blocks() == free
    assert request not in scheduler._inflight_prefills
    # Every rank reported the job; the save has not landed yet.
    out = _step(scheduler, LaneReport(finished={job.job_id}))
    assert request.request_id not in out.num_scheduled_tokens
    _ready(host, "L-image")

    out = _step(scheduler)

    assert not out.lane_jobs
    assert request.request_id in out.num_scheduled_tokens
    assert request.request_id not in out.scheduled_encoder_inputs
    resumed = [r.req_id for r in out.scheduled_new_reqs]
    assert (request.request_id in resumed) == (status == RequestStatus.WAITING)
    assert not lane.jobs and not lane.job_of_request
    assert host._request_pins[request.request_id] == {"L-image"}


def test_jobs_that_only_encode_count_against_multimodal_max_jobs(monkeypatch):
    scheduler, lane, host = _encoding_to_host(
        monkeypatch, lane_kwargs={"max_jobs": 4, "multimodal_max_jobs": 2}
    )
    for req_id in ("a", "b", "c"):
        scheduler.add_request(_image(req_id, num_tokens=200))

    jobs = _step(scheduler).lane_jobs
    assert [job.new_req.req_id for job in jobs] == ["a", "b"]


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


def test_preempted_requests_give_back_their_pins(monkeypatch):
    """Two blocks. R and S each skipped their first image P (a prefix cache
    hit) and pinned their second, X and Y, which fill the region. Both are
    preempted (reset_prefix_cache with running requests) and start over
    lacking P: they give back their pins, so one is admitted, has P encoded
    in place of the other's output and pins its own again, instead of both
    waiting on pins the other holds."""
    scheduler, lane, host = _encoding_to_host(monkeypatch, num_blocks=2)
    monkeypatch.setattr(scheduler, "ec_connector", host)
    for mm_hash in ("X", "Y"):
        host._cache.alloc(mm_hash, 1, (HOST_ROWS, 32))
    _ready(host, "X", "Y")
    r, s = _images("R", ["P", "X"]), _images("S", ["P", "Y"])
    for request in (r, s):
        assert not lane.encode_first(request, 125)
        request.status = RequestStatus.RUNNING
        scheduler.requests[request.request_id] = request
        scheduler.running.append(request)
    assert host._request_pins == {"R": {"X"}, "S": {"Y"}}

    assert scheduler.reset_prefix_cache(reset_running_requests=True)
    assert not host._request_pins["R"] and not host._request_pins["S"]

    def admit(request):
        return host.can_admit(request, 0) and lane.encode_first(request, 0)

    assert admit(r) and not lane.deferred
    (job,) = lane.take_jobs()
    assert list(job.ec_metadata.saves) == ["P"]
    assert host._request_pins["R"] == {"X"}
    assert host._cache.get("Y") is None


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
    # A new step: the connector's admission starts over.
    from vllm.v1.core.sched.output import SchedulerOutput

    host.build_connector_meta(SchedulerOutput.make_empty())
    assert admit(a) and not lane.deferred
    (job,) = lane.take_jobs()
    assert list(job.ec_metadata.saves) == ["a2"]
    assert host._request_pins["A"] == {"a1"}
    assert not admit(b) and not host._request_pins.get("B")


def _segmented_lane_scheduler(depth, pages):
    """Nano Host KV has separate history and state pools without a hot pool."""
    import torch

    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVBlockSegments,
        KVCacheConfig,
        KVCacheGroupSpec,
        MambaSpec,
    )

    config = create_scheduler(
        block_size=352,
        max_model_len=8192,
        max_num_seqs=8,
        num_speculative_tokens=depth,
    ).vllm_config
    config.model_config.max_model_len = 8192
    config.speculative_config.method = "mtp"
    config.scheduler_config.async_scheduling = True
    config.cache_config.mamba_cache_mode = "none"
    config.cache_config.num_gpu_blocks = pages + 1
    config.prefill_lane_config = PrefillLaneConfig(
        enabled=True, min_prompt_tokens=1024, max_jobs=8
    )
    config.prefill_lane_config.resolve({})
    history = FullAttentionSpec(
        block_size=352, num_kv_heads=1, head_size=68, dtype=torch.int8
    )
    state = MambaSpec(
        block_size=8192,
        shapes=((1,),),
        dtypes=(torch.float32,),
        num_speculative_blocks=depth,
    )
    cache = KVCacheConfig(
        num_blocks=pages + 1,
        kv_cache_groups=[
            KVCacheGroupSpec(["attn"], history),
            KVCacheGroupSpec(["gdp"], state),
        ],
        kv_cache_tensors=[],
        block_segments=KVBlockSegments(
            names=("state", "history"),
            num_blocks=(1 + 8 * (depth + 1), pages + 1),
            group_segments=(1, 0),
            primary=1,
        ),
    )
    structured = SimpleNamespace(should_advance=lambda *args, **kwargs: False)
    return AsyncScheduler(config, cache, structured, block_size=352)


@pytest.mark.parametrize("depth", [1, 3])
@pytest.mark.parametrize(
    "requests,length,pages,admitted",
    [(1, 8186, 24, 1), (8, 8186, 192, 8), (4, 2112, 24, 3)],
)
def test_segmented_lane_reserves_only_missing_pages(
    depth, requests, length, pages, admitted
):
    """At 8186 the next step fits in the last page. At 2112 it needs another."""
    scheduler = _segmented_lane_scheduler(depth, pages)
    for i in range(requests):
        scheduler.add_request(_long(str(i), length))
    assert len(scheduler.schedule().lane_jobs) == admitted


@pytest.mark.parametrize("depth", [1, 3])
@pytest.mark.parametrize("outputs,admitted", [(1, 2), (2, 1)])
def test_segmented_lane_counts_only_executable_steps(depth, outputs, admitted):
    # The longer prompt plus lookahead fills exactly 12 pages. A speculative
    # step needs page 13, but cannot run when prefill samples the only token.
    for lengths in ((4224 - depth, 4200), (4200, 4224 - depth)):
        scheduler = _segmented_lane_scheduler(depth, 24)
        for i, length in enumerate(lengths):
            (req,) = create_requests(
                1, num_tokens=length, max_tokens=outputs, req_ids=[str(i)]
            )
            scheduler.add_request(req)
        assert len(scheduler.schedule().lane_jobs) == admitted


def test_nano_stream_replaces_stop_token_with_decode_in_flight(monkeypatch):
    from vllm.sampling_params import SamplingParams
    from vllm.v1.request import Request

    scheduler = _segmented_lane_scheduler(3, 24)
    monkeypatch.setattr(
        scheduler.vllm_config.model_config.hf_config, "model_type", "mistral5_nano"
    )

    def segment(tokens):
        return Request(
            "stream",
            tokens,
            SamplingParams(max_tokens=8, stop_token_ids=[7]),
            None,
            resumable=True,
        )

    session = segment([1] * 351)
    scheduler.add_request(session)
    scheduler.add_request(segment([3, 4]))
    # A second forward is already queued when prefill samples the stop token.
    prefill = scheduler.schedule()
    discarded = scheduler.schedule()
    assert discarded.num_scheduled_tokens["stream"] > 0
    scheduler.update_from_output(prefill, _output(prefill))
    assert session.num_stale_in_flight_tokens > 0
    assert session.num_computed_tokens == 0
    scheduler.update_from_output(discarded, _output(discarded))
    assert list(session.all_token_ids) == [1] * 351 + [3, 4]
    assert scheduler.schedule().num_scheduled_tokens["stream"] == 353
