# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""With Mamba align caching the lane ends a job at the first state boundary
the main path keeps (a shared prefix's end, a retention interval) and the
rest of the prompt takes the lane again as a further job of the same
request."""

import pytest

from tests.v1.lane.test_lane_scheduler import (
    BLOCK,
    LONG,
    MIN_TOKENS,
    _image,
    _long,
    _scheduler,
    _step,
)
from vllm.v1.core.sched.lane import LANE_WAIT
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.lane.jobs import LaneReport
from vllm.v1.request import RequestStatus

# LONG prompt tokens: the lane's end is the last state block before the last
# token (BLOCK-sized state blocks).
END = (LONG - 1) // BLOCK * BLOCK


def _align(scheduler, interval=None):
    lane = scheduler.lane
    lane.mamba_align = True
    lane.retention_interval = interval
    return lane


@pytest.mark.parametrize(
    "boundary, interval, end, reason",
    [
        # The shared prefix ends inside a block: the job ends at its start.
        (500, None, 496, None),
        # The first boundary of the two.
        (500, 400, 400, None),
        (500, 800, 496, None),
        # Too short up to the boundary: the main path, by that reason.
        (290, None, None, "shared prefix boundary"),
        # No boundary inside the job.
        (END, None, END, None),
    ],
)
def test_admit_ends_the_job_at_the_first_boundary(boundary, interval, end, reason):
    scheduler = _scheduler()
    lane = _align(scheduler, interval)
    request = _long()
    request.shared_prefix_boundary = boundary or 0
    assert lane.admit(request, 0) == end
    assert lane._main_path_reason == ((request.request_id, reason) if reason else None)


def test_drafter_moves_back_only_the_prompts_end():
    """With MTP the lane ends one block before the prompt's last state block;
    a boundary inside the prompt is the job's end itself."""
    scheduler = _scheduler()
    lane = _align(scheduler, 512)
    lane.use_eagle = True
    request = _long()
    assert lane.admit(request, 0) == 512
    assert lane.admit(request, 512) == END - BLOCK


def _two_jobs(scheduler, request, interval=512, boundary=0):
    """Issue the request's first job, ending at ``interval``, and report it
    (the rest is admitted in the next step).
    ``boundary``: the shared prefix end its prefix lookup found."""
    _align(scheduler, interval)
    scheduler.add_request(request)
    (first,) = _step(scheduler).lane_jobs
    request.shared_prefix_boundary = boundary
    assert first.end == interval
    lookups: list[str] = []
    lookup = scheduler.kv_cache_manager.get_computed_blocks

    def counted_lookup(r):
        lookups.append(r.request_id)
        return lookup(r)

    scheduler.kv_cache_manager.get_computed_blocks = counted_lookup
    _step(scheduler, LaneReport(finished={first.job_id}))
    return first, lookups


def test_rest_takes_the_lane_again_from_the_jobs_end():
    scheduler = _scheduler()
    request = _long()
    first, lookups = _two_jobs(scheduler, request)
    out = _step(scheduler)

    (second,) = out.lane_jobs
    assert second.new_req.req_id == request.request_id
    assert second.new_req.num_computed_tokens == first.end
    assert second.end == END
    assert request.status == RequestStatus.WAITING_FOR_LANE
    assert request.request_id not in out.num_scheduled_tokens
    # No new prefix lookup: the request goes on with the blocks it holds.
    assert request.request_id not in lookups
    (ids1,) = first.new_req.block_ids
    (ids2,) = second.new_req.block_ids
    assert ids2[: len(ids1)] == ids1
    assert len(ids2) == -(-END // BLOCK)

    _step(scheduler, LaneReport(finished={second.job_id}))
    out = _step(scheduler)
    assert out.num_scheduled_tokens[request.request_id] == LONG - END
    assert request.status == RequestStatus.RUNNING
    stats = scheduler.lane.stats
    assert (stats.jobs, stats.finished, stats.main_path) == (2, 2, {})
    assert not scheduler.lane.returned


def test_second_job_does_not_reserve_its_own_blocks():
    """The request back from the lane is still an in-flight prefill; the
    reserve its allocation protects is the other prefills' (none here)."""
    scheduler = _scheduler()
    request = _long()
    _two_jobs(scheduler, request)
    manager = scheduler.kv_cache_manager
    allocate = manager.allocate_slots
    reserved = []

    def recorded(r, *args, **kwargs):
        reserved.append(kwargs.get("reserved_blocks"))
        return allocate(r, *args, **kwargs)

    manager.allocate_slots = recorded
    assert request in scheduler._inflight_prefills
    assert scheduler._request_remaining_blocks(request) > 0
    assert len(_step(scheduler).lane_jobs) == 1
    assert reserved == [scheduler._spec_decode_step_blocks]


def test_short_rest_takes_the_main_path():
    scheduler = _scheduler()
    request = _long()
    interval = (END - MIN_TOKENS) // BLOCK * BLOCK + BLOCK
    _two_jobs(scheduler, request, interval)
    out = _step(scheduler)

    assert not out.lane_jobs
    assert out.num_scheduled_tokens[request.request_id] == LONG - interval
    assert request.status == RequestStatus.RUNNING
    assert scheduler.lane.stats.jobs == 1
    assert scheduler.lane.stats.main_path == {}


def test_main_path_reason_counts_once_after_the_lane_jobs():
    """A request whose rest reaches a boundary too close for a job counts
    once, by that reason, when it takes the main path."""
    scheduler = _scheduler()
    request = _long()
    _two_jobs(scheduler, request, boundary=512 + MIN_TOKENS - BLOCK)
    out = _step(scheduler)

    assert not out.lane_jobs
    assert request.status == RequestStatus.RUNNING
    stats = scheduler.lane.stats
    assert (stats.jobs, stats.main_path) == (1, {"shared prefix boundary": 1})
    _step(scheduler)
    assert stats.main_path == {"shared prefix boundary": 1}


def test_only_a_request_back_from_the_lane_takes_it_again():
    """A WAITING request with computed tokens the lane did not send back (as
    after a KV transfer) takes the main path."""
    scheduler = _scheduler()
    request = _long()
    lane = scheduler.lane
    promote = lane.promote

    def promote_unmarked(request, kv_cache_manager):
        # Back to WAITING with its computed tokens, not marked as back from
        # the lane.
        status = promote(request, kv_cache_manager)
        lane.returned.discard(request.request_id)
        return status

    lane.promote = promote_unmarked
    _two_jobs(scheduler, request)
    lane_admit = scheduler.lane.admit
    scheduler.lane.admit = lambda *a: pytest.fail("admitted to the lane")
    out = _step(scheduler)
    scheduler.lane.admit = lane_admit

    assert not out.lane_jobs
    assert out.num_scheduled_tokens[request.request_id] == LONG - 512
    assert request.status == RequestStatus.RUNNING


def test_preempted_request_back_from_the_lane_is_forgotten():
    """A request waiting for its next job may be preempted (idle or hot
    region reclaim): it starts over from token 0, no longer back from the
    lane."""
    scheduler = _scheduler()
    request = _long()
    _two_jobs(scheduler, request)
    scheduler.lane.admit = lambda *a: LANE_WAIT
    _step(scheduler)
    assert request.request_id in scheduler.lane.returned
    scheduler._preempt_request(request, 0.0, enqueue=False)
    assert not scheduler.lane.returned


def test_aborted_request_back_from_the_lane_is_forgotten():
    scheduler = _scheduler()
    request = _long()
    _two_jobs(scheduler, request)
    # The second job waits for the lane (host KV hot region).
    scheduler.lane.admit = lambda *a: LANE_WAIT
    _step(scheduler)
    assert request.status == RequestStatus.WAITING
    assert request.request_id in scheduler.lane.returned
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    assert not scheduler.lane.returned


def test_image_outputs_across_two_jobs():
    """The first job hands over what the main path would compute from its
    end; the second encodes its own range. The request holds the handed-over
    output until the main path passes it, then it is freeable once."""
    scheduler = _scheduler(lane_kwargs={"multimodal": True})
    scheduler.lane.encoder_cache_manager = scheduler.encoder_cache_manager
    manager = scheduler.encoder_cache_manager
    request = _image(offset=600)
    first, _ = _two_jobs(scheduler, request)
    assert first.handover == (0,)
    (second,) = _step(scheduler).lane_jobs
    assert second.new_req.num_computed_tokens == 512
    assert second.handover == ()
    assert manager.cached["L-image"] == {request.request_id}

    _step(scheduler, LaneReport(finished={second.job_id}))
    out = _step(scheduler)
    assert request.request_id in out.num_scheduled_tokens
    assert request.request_id not in out.scheduled_encoder_inputs
    assert manager.cached["L-image"] == set()
    assert manager.freeable["L-image"] == 20
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    assert manager.freeable["L-image"] == 20


def test_job_end_frees_an_output_an_earlier_job_handed_over():
    """The first job hands over an image the second job passes; once the
    second job is back, the request no longer holds that output while the
    third job runs."""
    scheduler = _scheduler(lane_kwargs={"multimodal": True})
    scheduler.lane.encoder_cache_manager = scheduler.encoder_cache_manager
    manager = scheduler.encoder_cache_manager
    request = _image(num_tokens=2 * LONG, offset=600)
    first, _ = _two_jobs(scheduler, request)
    assert first.handover == (0,)
    (second,) = _step(scheduler).lane_jobs
    assert second.end == 1024
    assert manager.cached["L-image"] == {request.request_id}

    _step(scheduler, LaneReport(finished={second.job_id}))
    (third,) = _step(scheduler).lane_jobs
    assert third.new_req.num_computed_tokens == 1024
    assert manager.cached["L-image"] == set()
    assert manager.freeable["L-image"] == 20


def _assert_continues(s, first, second):
    """The second job starts from the state block the first job ended with
    and goes on with the request's blocks."""
    state_block = first.end // s.lane.mamba_state_block_size - 1
    for group, ids1, ids2 in zip(
        s.kv_cache_config.kv_cache_groups,
        first.new_req.block_ids,
        second.new_req.block_ids,
    ):
        if isinstance(group.kv_cache_spec, MambaSpec):
            assert ids2[state_block] == ids1[state_block] != ids2[-1]
        else:
            assert ids2[: len(ids1)] == ids1


def _shared_prefix_at(s, request, boundary):
    """The request's prefix lookup finds another request's shared prefix
    ending at ``boundary``."""
    lookup = s.kv_cache_manager.get_computed_blocks

    def shared_prefix_lookup(r):
        hit = lookup(r)
        if r is request:
            r.shared_prefix_boundary = boundary
        return hit

    s.kv_cache_manager.get_computed_blocks = shared_prefix_lookup
    return lookup


def test_mamba_state_at_the_boundary_is_cached_and_continued():
    """With the Mamba align allocator the first job's end state at the
    boundary is cached at once (the same prompt hits it) and the second job
    goes on from it."""
    from tests.v1.core.test_long_context_admission import build, make_requests
    from tests.v1.lane.test_lane_host_kv import _step as host_step
    from vllm.config import PrefillLaneConfig
    from vllm.v1.core.sched.lane import PrefillLaneScheduler

    s = build(None, max_num_seqs=4)
    config = PrefillLaneConfig(enabled=True, min_prompt_tokens=1000)
    config.resolve({})
    s.vllm_config.prefill_lane_config = config
    s.lane = PrefillLaneScheduler(
        s.vllm_config,
        mamba_align=s.need_mamba_block_aligned_split,
        mamba_state_block_size=s.mamba_state_block_size,
        use_eagle=s.use_eagle,
    )
    assert s.lane.mamba_align and s.lane.unsupported_reason is None
    boundary = 2 * s.mamba_state_block_size
    (request,) = make_requests(1, 6000, 4, tag="a")
    lookup = _shared_prefix_at(s, request, boundary)
    s.add_request(request)
    (first,) = host_step(s).lane_jobs
    assert first.end == boundary
    host_step(s, LaneReport(finished={first.job_id}))
    out = host_step(s)
    (twin,) = make_requests(1, 6000, 4, tag="twin")
    assert lookup(twin)[1] == boundary

    (second,) = out.lane_jobs
    assert second.new_req.num_computed_tokens == boundary
    assert second.end == s.lane.lane_end(request)
    _assert_continues(s, first, second)


def test_host_kv_second_job_waits_for_hot_ids():
    """With host KV (and the Mamba align allocator) the second job borrows
    hot IDs again. While another job holds them the request waits for the
    lane at the head of the queue; once that job returns its IDs the second
    job goes ahead, from the state the first job left at the shared prefix's
    end."""
    from tests.v1.core.test_long_context_admission import make_requests
    from tests.v1.lane.test_lane_host_kv import PROMPT, _donated, _lane_scheduler
    from tests.v1.lane.test_lane_host_kv import _step as host_step

    s, pool = _lane_scheduler(max_jobs=2)
    assert s.lane.mamba_align
    # Another request's shared prefix ends two state blocks in.
    interval = 2 * s.lane.mamba_state_block_size
    (a,) = make_requests(1, PROMPT, 4, tag="a")
    _shared_prefix_at(s, a, interval)
    (b,) = make_requests(1, PROMPT, 4, tag="b")
    s.add_request(a)
    s.add_request(b)
    first, other = host_step(s).lane_jobs
    assert first.new_req.req_id == a.request_id and first.end == interval
    assert other.new_req.req_id == b.request_id
    lent = set(first.host_hot_ids)

    spare = s.lane.host_spare
    s.lane.host_spare = lambda request: 0
    host_step(s, LaneReport(finished={first.job_id}))
    assert lent <= _donated(pool)
    out = host_step(s)
    assert not out.lane_jobs
    assert a.status == RequestStatus.WAITING
    assert a.num_computed_tokens == interval
    assert a.request_id not in out.num_scheduled_tokens
    assert not s.lane.stats.main_path

    host_step(s, LaneReport(finished={other.job_id}))
    s.lane.host_spare = spare
    out = host_step(s)
    jobs = {job.new_req.req_id: job for job in out.lane_jobs}
    second = jobs[a.request_id]
    assert second.new_req.num_computed_tokens == interval
    assert second.host_hot_ids
    _assert_continues(s, first, second)
    assert s.lane.stats.jobs >= 3


def test_host_kv_second_job_counts_its_own_hot_reserve_once():
    """The first job's allocation committed the request's hot reserve. With
    the region left exactly the second job's history above the floor, it
    still goes ahead: its own reserve is not added a second time."""
    from tests.v1.core.test_long_context_admission import make_requests
    from tests.v1.lane.test_lane_host_kv import PROMPT, _lane_scheduler
    from tests.v1.lane.test_lane_host_kv import _step as host_step
    from vllm.models.qwen4_exp.nvidia.host_kv.planning import history_groups

    s, pool = _lane_scheduler()
    lane = s.lane
    boundary = 2 * lane.mamba_state_block_size
    (request,) = make_requests(1, PROMPT, 4, tag="a")
    _shared_prefix_at(s, request, boundary)
    s.add_request(request)
    (first,) = host_step(s).lane_jobs
    host_step(s, LaneReport(finished={first.job_id}))
    ledger = s.kv_cache_manager.admission_ledger
    assert ledger._hot[request.request_id] > 0

    geo, k = lane.host_geometry, pool.slots_per_block
    groups = history_groups(
        lane.lane_end(request),
        geo.dcp_world_size,
        geo.dcp_interleave,
        geo.hot_group_tokens,
    )
    # While another job holds IDs, a job borrows its whole history.
    history = -(-groups // k)
    # The pool's floor already covers the committed reserve. Another job
    # holds every ID above it but the second job's history and the
    # request's blocks.
    coordinator = s.kv_cache_manager.coordinator
    need = sum(
        s._request_remaining_blocks_per_group(request)[g]
        for g in range(len(s.kv_cache_config.kv_cache_groups))
        if coordinator.group_block_pool(g) is pool
    )
    pool.lend_lane(-1, pool.raw_free_blocks() - pool.floor_blocks() - need - history)
    assert s._lane_hot_spare(request) == history

    (second,) = host_step(s).lane_jobs
    assert second.new_req.req_id == request.request_id
    assert second.new_req.num_computed_tokens == boundary
    assert len(second.host_hot_ids) == history
    assert not lane.stats.main_path


def test_host_kv_first_jobs_pages_hit_while_the_second_runs():
    """With host KV the first job's full pages up to the boundary are hit
    locally once every rank reported it, while the second job still runs;
    the main path seals them later."""
    from tests.v1.core.test_long_context_admission import make_requests
    from tests.v1.lane.test_lane_host_kv import PROMPT, _lane_scheduler
    from tests.v1.lane.test_lane_host_kv import _step as host_step

    s, pool = _lane_scheduler()
    boundary = 2 * s.lane.mamba_state_block_size
    (request,) = make_requests(1, PROMPT, 4, tag="a")
    lookup = _shared_prefix_at(s, request, boundary)
    s.add_request(request)
    (first,) = host_step(s).lane_jobs
    host_step(s, LaneReport(finished={first.job_id}))
    out = host_step(s)
    (second,) = out.lane_jobs
    assert not out.host_kv.seals

    (twin,) = make_requests(1, PROMPT, 4, tag="twin")
    assert lookup(twin)[1] == boundary
