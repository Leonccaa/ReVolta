# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill lane with host KV on the scheduler: hot slots lent from the shared
hot region, returned after every rank's report, and the planner's lane bill."""

import logging
from dataclasses import replace

import pytest

from tests.v1.core.long_context_kv_utils import host_step_receipts
from vllm.config import PrefillLaneConfig
from vllm.v1.core.sched.lane import PrefillLaneScheduler
from vllm.v1.lane.jobs import LaneReport
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import RequestStatus

PROMPT = 6000


def _lane_scheduler(max_jobs=1, **kw):
    from tests.v1.core.test_history_shared_region import _host_scheduler

    return _with_lane(_host_scheduler(max_num_seqs=4, **kw), max_jobs)


def _with_lane(s, max_jobs, **options):
    config = PrefillLaneConfig(
        enabled=True, min_prompt_tokens=1000, max_jobs=max_jobs, **options
    )
    config.resolve({})
    s.vllm_config.prefill_lane_config = config
    pool = s.host_history_pool
    s.lane = PrefillLaneScheduler(
        s.vllm_config,
        mamba_align=s.need_mamba_block_aligned_split,
        mamba_state_block_size=s.mamba_state_block_size or 16,
        use_eagle=s.use_eagle,
        host_pool=pool,
        host_geometry=s.kv_cache_manager.admission_ledger.plan.geometry,
        host_spare=s._lane_hot_spare,
        host_need=s._lane_hot_need,
        main_busy=s._lane_main_busy,
    )
    assert s.lane.unsupported_reason is None
    return s, pool


def _step(s, report=None):
    """One engine step; ``report`` is every rank's lane report."""
    out = s.schedule()
    ids = list(out.num_scheduled_tokens)
    meta = host_step_receipts(s, out)
    s.update_from_output(
        out,
        ModelRunnerOutput(
            req_ids=ids,
            req_id_to_index={rid: i for i, rid in enumerate(ids)},
            sampled_token_ids=[
                [1]
                if s.requests[rid].num_computed_tokens
                >= s.requests[rid].num_prompt_tokens
                else []
                for rid in ids
            ],
            kv_connector_output=(
                KVConnectorOutput(kv_connector_worker_meta=meta) if meta else None
            ),
            lane_report=report,
        ),
    )
    return out


def _admit(s, pool):
    from tests.v1.core.test_long_context_admission import make_requests

    (request,) = make_requests(1, PROMPT, 4, tag="lane")
    s.add_request(request)
    out = _step(s)
    assert request.status == RequestStatus.WAITING_FOR_LANE
    (job,) = out.lane_jobs
    lent = job.host_hot_ids
    # The lent IDs leave the region: this step's roles claim them, they are
    # in no queue, and the region keeps its floor.
    assert lent and set(lent) <= set(out.host_kv.claim)
    assert not set(lent) & {
        b.block_id for b in pool.donated_queue.get_all_free_blocks()
    }
    assert not set(lent) & set(job.new_req.block_ids[pool.host_group_id])
    assert pool.num_donated() >= pool.floor_blocks()
    assert out.host_kv.hot_slots == pool.hot_slots()
    return request, job


def _donated(pool):
    return {b.block_id for b in pool.donated_queue.get_all_free_blocks()}


def test_finished_job_returns_its_hot_ids_and_seals_its_pages():
    s, pool = _lane_scheduler()
    request, job = _admit(s, pool)
    lent = set(job.host_hot_ids)
    k = pool.slots_per_block
    # As many IDs as the job's local groups need, at least one row's set.
    geo = s.lane.host_geometry
    from vllm.models.qwen4_exp.nvidia.host_kv.planning import history_groups

    groups = history_groups(
        job.end, geo.dcp_world_size, geo.dcp_interleave, geo.hot_group_tokens
    )
    assert len(lent) == -(-groups // k)
    # Running: the request is outside the main batch, the IDs stay lent.
    out = _step(s)
    assert not out.lane_jobs and request.request_id not in out.num_scheduled_tokens
    assert not lent & set(out.host_kv.donate)
    # Every rank reported: the IDs go back, the next step head donates them.
    _step(s, LaneReport(finished={job.job_id}))
    assert lent <= _donated(pool)
    out = _step(s)
    assert lent <= set(out.host_kv.donate)
    # The request continues on the main path from the lane's end; its full
    # blocks, cached on completion, are sealed as on the normal path.
    assert request.request_id in out.num_scheduled_tokens
    assert request.num_computed_tokens >= job.end
    hids = set(job.new_req.block_ids[pool.host_group_id])
    assert {t.hid for t in out.host_kv.seals} & hids


@pytest.mark.parametrize("outcome", ["aborted_running", "aborted_settled"])
def test_aborted_jobs_return_their_hot_ids(outcome):
    from vllm.v1.request import RequestStatus as Status

    s, pool = _lane_scheduler()
    request, job = _admit(s, pool)
    lent = set(job.host_hot_ids)
    if outcome == "aborted_running":
        s.finish_requests(request.request_id, Status.FINISHED_ABORTED)
        _step(s)
        assert not lent & _donated(pool)  # still lent until the reports
        _step(s, LaneReport(finished={job.job_id}))
    else:
        _step(s, LaneReport(finished={job.job_id}))
        s.finish_requests(request.request_id, Status.FINISHED_ABORTED)
    assert lent <= _donated(pool)
    assert lent <= set(_step(s).host_kv.donate)
    assert not pool._lane_lent


def test_below_one_row_working_set_takes_the_normal_path():
    s, pool = _lane_scheduler()
    # Leave fewer spare IDs than one row's working set needs.
    geo = s.lane.host_geometry
    need = -(-(geo.hot_row_groups + geo.hot_tail_groups) // pool.slots_per_block)
    pool.set_hot_floor((pool.num_donated() - need + 1) * pool.slots_per_block)
    from tests.v1.core.test_long_context_admission import make_requests

    (request,) = make_requests(1, PROMPT, 4, tag="lane")
    s.add_request(request)
    out = _step(s)
    assert not out.lane_jobs and not pool._lane_lent
    assert request.request_id in out.num_scheduled_tokens


def test_failed_allocation_returns_what_admit_lent(monkeypatch):
    s, pool = _lane_scheduler()
    from tests.v1.core.test_long_context_admission import make_requests

    (request,) = make_requests(1, PROMPT, 4, tag="lane")
    s.add_request(request)
    before = _donated(pool)
    lent = []
    admit = s.lane.admit

    def admit_and_record(*args):
        end = admit(*args)
        lent.append(set(s.lane._hot_ids))
        return end

    monkeypatch.setattr(s.lane, "admit", admit_and_record)
    # Another domain is full: the scheduler cannot allocate the request.
    monkeypatch.setattr(s.kv_cache_manager, "allocate_slots", lambda *a, **k: None)
    out = _step(s)
    assert lent and lent[0] and not out.lane_jobs
    # The lent IDs are back as the workers last saw them: no role change.
    assert _donated(pool) == before and not pool._lane_lent
    assert not out.host_kv.claim and not out.host_kv.donate


def test_lane_blocks_are_zeroed_with_the_step(monkeypatch):
    # Two jobs in one step: their new history blocks stay in the step's zero
    # list (zeroed once, at the main step head, before the jobs start). The
    # state segment has its own block IDs, which may equal history IDs.
    s, pool = _lane_scheduler(max_jobs=2)
    from tests.v1.core.test_long_context_admission import make_requests

    zero_lists = []
    take = s.kv_cache_manager.take_new_block_ids

    def take_and_record():
        ids = take()
        zero_lists.append(list(ids))
        return ids

    monkeypatch.setattr(s.kv_cache_manager, "take_new_block_ids", take_and_record)
    for request in make_requests(2, PROMPT, 4, tag="lane"):
        s.add_request(request)
    out = _step(s)
    assert len(out.lane_jobs) == 2
    history = {
        block_id
        for job in out.lane_jobs
        for block_id in job.new_req.block_ids[pool.host_group_id]
    }
    assert history <= set(out.new_block_ids_to_zero)
    assert out.new_block_ids_to_zero == zero_lists[-1]


def test_tight_pool_fails_an_explicit_lane_at_start_up():
    """TP4/DCP2, MTP3: a GPU history pool with room for one max_model_len
    request and its floor. Lending hot slots first would leave the request
    without room for its own IDs and floor every step, so the lane cannot
    run beside such a request: an explicit lane fails at start-up (one the
    profile enabled turns itself off), as long prompts never fall back to the
    main path."""
    from tests.v1.core.long_context_kv_utils import mtp_specs
    from tests.v1.core.test_long_context_admission import (
        build,
        settings,
    )
    from vllm.v1.core.kv_cache_utils import (
        generate_scheduler_kv_cache_config,
        get_kv_cache_configs,
    )
    from vllm.v1.core.long_context_kv import plan_long_context_capacity
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.lane import prefill_lane_chunk_tokens
    from vllm.v1.structured_output import StructuredOutputManager

    params = settings(
        main_kv_placement="host", hot_pool_gib="auto", value_arbitration=False
    )
    base = build(
        params,
        max_num_seqs=1,
        speculative_tokens=3,
        speculative_method="mtp",
        with_connector=True,
    )
    config = base.vllm_config
    config.prefill_lane_config = PrefillLaneConfig(enabled=True)
    config.prefill_lane_config.resolve({})
    plan = base.kv_cache_manager.admission_ledger.plan
    geo = plan.geometry
    assert geo.dcp_world_size == 2
    on = plan_long_context_capacity(
        params,
        geo,
        plan.gpu_budget_bytes,
        1,
        lane_chunk_tokens=prefill_lane_chunk_tokens(config),
    )
    k = on.hot_slots_per_block
    floor = -(-geo.hot_reserve_groups(geo.max_model_len) // k)
    need = geo.history_blocks(geo.max_model_len) + geo.ring_blocks_per_request + floor
    budget = (
        on.gpu_state_bytes
        + on.hot_pool_bytes
        + on.staging_bytes
        + (need + 1) * on.history_bytes_per_block
    )
    (kv,) = get_kv_cache_configs(config, [mtp_specs(replay=False)], [budget])
    # The pool is sized for one request; a second request slot keeps the lane
    # on (it turns itself off under two), and the request still has the pool.
    config.scheduler_config.max_num_seqs = 2
    with pytest.raises(ValueError, match="Prefill lane cannot run"):
        Scheduler(
            vllm_config=config,
            kv_cache_config=generate_scheduler_kv_cache_config([kv]),
            structured_output_manager=StructuredOutputManager(config),
            block_size=16,
            hash_block_size=16,
        )


def test_planner_bills_the_lane_view_only_when_asked():
    from tests.v1.core.test_long_context_admission import build, settings
    from vllm.v1.core.long_context_kv import (
        lane_view_bytes,
        plan_long_context_capacity,
        shared_region_fixed_bytes,
        union_gather_bytes,
        union_reader_resident_bytes,
    )

    s = build(
        settings(main_kv_placement="host", host_pool_tokens=40 * 1664),
        max_num_seqs=4,
    )
    plan = s.kv_cache_manager.admission_ledger.plan
    geo = plan.geometry
    cfg = s.vllm_config.kernel_config.long_context_kv
    budget = plan.gpu_budget_bytes
    off = plan_long_context_capacity(cfg, geo, budget, 4)
    default = plan_long_context_capacity(cfg, geo, budget, 4, lane_chunk_tokens=0)
    on = plan_long_context_capacity(cfg, geo, budget, 4, lane_chunk_tokens=2048)
    # Lane off: the plan the scheduler runs with, unchanged.
    assert off == default == plan and not off.lane_view
    assert off.hot_slots_per_block > 0
    per_block, fixed = lane_view_bytes(geo, 4, 2048)
    assert per_block > 0 and fixed > 0
    # The view's write staging holds one lane chunk, not the main step.
    assert fixed - lane_view_bytes(geo, 4, 1024)[1] > 0
    # At the main step's rows, the view's fixed scratch is the main store's.
    assert lane_view_bytes(geo, 4, geo.hot_max_write_rows)[1] == (
        shared_region_fixed_bytes(geo, 4)
    )
    assert on.lane_view and on.lane_view_rows == 2048
    assert on.history_bytes_per_block == off.history_bytes_per_block + per_block
    assert on.hot_pool_bytes == off.hot_pool_bytes + fixed
    # The lane's union transients run beside the main path's.
    assert on.staging_bytes == off.staging_bytes + union_gather_bytes(geo, 1, 2048)
    # Every lane tier made its reader's plan workspace and scratch before the
    # KV budget: those are not billed again.
    reserved = plan_long_context_capacity(
        cfg, geo, budget, 4, lane_chunk_tokens=2048, lane_reader_streams=0
    )
    lane_union = union_gather_bytes(geo, 1, 2048, reader_reserved=True)
    assert reserved.staging_bytes == off.staging_bytes + lane_union
    assert 0 < lane_union <= union_gather_bytes(geo, 1, 2048)
    # Restricted tiers that first run after the KV budget each cache their
    # reader's plan workspace and scratch on their own stream, for chunks of
    # the restricted limit; the per-call copies are one lane chunk's.
    resident = union_reader_resident_bytes(geo, 1024)
    assert resident > 0
    for streams in (1, 3):
        tiers = plan_long_context_capacity(
            cfg,
            geo,
            budget,
            4,
            lane_chunk_tokens=2048,
            lane_reader_streams=streams,
            lane_tier_chunk_tokens=1024,
        )
        assert tiers.staging_bytes == (reserved.staging_bytes + streams * resident)
    assert on.gpu_history_blocks < off.gpu_history_blocks
    # The static pool (no shared region) has no lane view to bill.
    static = replace(geo, index_page_strides=())
    assert plan_long_context_capacity(
        cfg, static, budget, 4, lane_chunk_tokens=2048
    ) == plan_long_context_capacity(cfg, static, budget, 4)


@pytest.mark.parametrize(
    "case", ["default", "decode", "idle", "busy", "abort", "one_slot", "overlap"]
)
def test_mtp_tail_keeps_the_resend_checkpoint(case):
    from tests.v1.core.test_long_context_admission import build, make_requests, settings

    s, pool = _with_lane(
        build(
            settings(main_kv_placement="host", hot_pool_gib="auto"),
            max_num_seqs=4,
            speculative_tokens=3,
            speculative_method="mtp",
        ),
        max_jobs=1 if case == "one_slot" else 4,
        **({} if case == "default" else {"mtp_tail": True}),
    )
    s.scheduler_config.prefill_pressure_token_budget = 1024
    if case != "idle":
        (decode,) = make_requests(1, 64, 32, tag="decode")
        s.add_request(decode)
        _step(s)

    block = s.mamba_state_block_size
    prompt, again = make_requests(2, 4 * block + 256, 1, same_prompt=True)
    s.add_request(prompt)
    (first,) = _step(s).lane_jobs
    assert first.end == 3 * block
    _step(s, LaneReport(finished={first.job_id}))
    if case == "busy":
        s.lane.host_spare = lambda request: 0
    out = _step(s)
    if case in ("default", "idle", "busy", "one_slot"):
        assert not out.lane_jobs
        if case != "idle":
            assert out.num_scheduled_tokens[prompt.request_id] == 1024
            out = _step(s)
            assert out.num_scheduled_tokens[prompt.request_id] == block + 256 - 1024
        else:
            assert out.num_scheduled_tokens[prompt.request_id] == block + 256
    else:
        (last,) = out.lane_jobs
        assert last.new_req.num_computed_tokens == first.end
        assert last.end == 4 * block
        if case == "abort":
            s.finish_requests(prompt.request_id, RequestStatus.FINISHED_ABORTED)
            assert pool.num_lane_lent() > 0
        if case == "overlap":
            # A fresh request behind the resend must still get a turn.
            (short,) = make_requests(1, 64, 1, tag="other")
            s.add_request(again)
            s.add_request(short)
            step = _step(s)
            assert not step.lane_jobs
            assert again.request_id not in step.num_scheduled_tokens
            assert short.is_finished()
        _step(s, LaneReport(finished={last.job_id}))
        if case in ("decode", "overlap"):
            out = _step(s)
            assert out.num_scheduled_tokens[prompt.request_id] == 256
    if case == "overlap":
        # The normal cache lookup, after settlement, must find the old state.
        assert not out.lane_jobs
        work = out.num_scheduled_tokens.get(again.request_id, 0)
        for _ in range(3):
            if again.is_finished():
                break
            step = _step(s)
            assert not step.lane_jobs
            work += step.num_scheduled_tokens[again.request_id]
        assert again.is_finished()
        assert work == again.num_prompt_tokens - first.end
    assert pool.num_lane_lent() == 0
    assert not s.lane.returned
    if case != "abort":
        assert prompt.is_finished()
        assert s.kv_cache_manager.get_computed_blocks(again)[1] == first.end


def test_lane_blocks_wait_for_pending_stores():
    # A state block the lane job reuses may still be the source of an
    # earlier state store: the step flushes that store before the job starts.
    from tests.v1.core.test_long_context_admission import (
        build,
        make_requests,
        settings,
    )

    s = build(
        settings(main_kv_placement="host", hot_pool_gib="auto"),
        max_num_seqs=4,
        speculative_tokens=3,
        speculative_method="mtp",
        with_connector=True,
    )
    config = PrefillLaneConfig(enabled=True, min_prompt_tokens=1000)
    config.resolve({})
    s.vllm_config.prefill_lane_config = config
    s.lane = PrefillLaneScheduler(
        s.vllm_config,
        mamba_align=s.need_mamba_block_aligned_split,
        mamba_state_block_size=s.mamba_state_block_size or 16,
        use_eagle=s.use_eagle,
        host_pool=s.host_history_pool,
        host_geometry=s.kv_cache_manager.admission_ledger.plan.geometry,
        host_spare=s._lane_hot_spare,
    )
    connector = s.connector.connector_scheduler
    segments = s.kv_cache_config.block_segments
    # A store still pending on every block outside the zeroed history space.
    connector._block_id_to_pending_jobs = {
        (segment, block_id): {999}
        for segment, num_blocks in enumerate(segments.num_blocks)
        if segment != segments.primary
        for block_id in range(1, num_blocks)
    }
    (request,) = make_requests(1, PROMPT, 4, tag="lane")
    s.add_request(request)
    out = s.schedule()
    assert out.lane_jobs
    assert 999 in out.kv_connector_metadata.jobs_to_flush


def test_lent_hot_ids_wait_for_pending_stores():
    # The lane writes the index pages of its lent hot IDs too; a store still
    # pending on one of them (another history-segment group offloads) is
    # flushed before the job starts.
    from tests.v1.core.test_long_context_admission import (
        build,
        make_requests,
        settings,
    )

    s = build(
        settings(main_kv_placement="host", hot_pool_gib="auto"),
        max_num_seqs=4,
        speculative_tokens=3,
        speculative_method="mtp",
        with_connector=True,
    )
    config = PrefillLaneConfig(enabled=True, min_prompt_tokens=1000)
    config.resolve({})
    s.vllm_config.prefill_lane_config = config
    s.lane = PrefillLaneScheduler(
        s.vllm_config,
        mamba_align=s.need_mamba_block_aligned_split,
        mamba_state_block_size=s.mamba_state_block_size or 16,
        use_eagle=s.use_eagle,
        host_pool=s.host_history_pool,
        host_geometry=s.kv_cache_manager.admission_ledger.plan.geometry,
        host_spare=s._lane_hot_spare,
    )
    connector = s.connector.connector_scheduler
    host_group = s.kv_cache_config.host_kv_group_id
    segments = s.kv_cache_config.block_segments
    history = segments.group_segments[host_group]
    # A store pending on every ID of the history segment, as the host group
    # names it; the lane's own blocks are fenced by the test above.
    connector._block_id_to_pending_jobs = {
        connector._block_identity(host_group, block_id): {100_000 + block_id}
        for block_id in range(1, segments.num_blocks[history])
    }
    (request,) = make_requests(1, PROMPT, 4, tag="lane")
    s.add_request(request)
    out = s.schedule()
    (job,) = out.lane_jobs
    assert job.host_hot_ids
    flushed = out.kv_connector_metadata.jobs_to_flush
    assert {100_000 + block_id for block_id in job.host_hot_ids} <= set(flushed)


def _shared(pool):
    # The scheduler-side view of host_hot_mode="shared".
    pool.hot_mode = "shared"
    assert pool.shared_hot


def _admit_shared(s, tag):
    """One long prompt into the lane in the shared mode (its lent IDs move to
    the lane's partition: roles.lend, not claims)."""
    from tests.v1.core.test_long_context_admission import make_requests

    (request,) = make_requests(1, PROMPT, 4, tag=tag)
    s.add_request(request)
    out = _step(s)
    (job,) = out.lane_jobs
    assert set(job.host_hot_ids) <= set(out.host_kv.lend)
    return request, job


def test_shared_lane_jobs_stay_within_their_share():
    from tests.v1.core.test_long_context_admission import make_requests

    s, pool = _lane_scheduler(max_jobs=4)
    _shared(pool)
    first, job = _admit_shared(s, "first")
    held = pool.num_lane_lent()
    # A share the first job's IDs fill: the next job cannot borrow its own
    # working set and waits for the lane while the first runs.
    s.lane.config.host_hot_lane_share = held / (pool.num_donated() + held)
    (second,) = make_requests(1, PROMPT, 4, tag="shared")
    s.add_request(second)
    out = _step(s)
    assert not out.lane_jobs
    assert pool.num_lane_lent() == held
    assert second.request_id not in out.num_scheduled_tokens
    assert second.status == RequestStatus.WAITING


def test_shared_lane_partition_too_small_keeps_the_main_path():
    from tests.v1.core.test_long_context_admission import make_requests

    s, pool = _lane_scheduler()
    _shared(pool)
    s.lane.config.host_hot_lane_share = 0.0
    (request,) = make_requests(1, PROMPT, 4, tag="none")
    s.add_request(request)
    out = _step(s)
    assert not out.lane_jobs
    assert request.request_id in out.num_scheduled_tokens


def test_shared_lane_share_one_is_bound_by_the_spare_ids_only():
    s, pool = _lane_scheduler()
    _shared(pool)
    assert s.lane.config.host_hot_lane_share == 1.0
    geo, k = s.lane.host_geometry, pool.slots_per_block
    # Enough for one pass's working set, less than the whole history.
    spare = -(-(geo.hot_row_groups + geo.hot_tail_groups) // k)
    s.lane.host_spare = lambda request: spare
    _, job = _admit_shared(s, "spare")
    assert len(job.host_hot_ids) == spare


def test_a_long_prompt_waits_for_hot_ids_while_jobs_run():
    from tests.v1.core.test_long_context_admission import make_requests

    s, pool = _lane_scheduler(max_jobs=2)
    first, job = _admit(s, pool)
    # The region has nothing left to lend: the next long prompt waits for the
    # lane at the head of the queue instead of prefilling on the main path,
    # and a short prompt behind it is not admitted before it (FCFS).
    spare = s.lane.host_spare
    s.lane.host_spare = lambda request: 0
    (second,) = make_requests(1, PROMPT, 4, tag="wait")
    (short,) = make_requests(1, 64, 4, tag="short")
    s.add_request(second)
    s.add_request(short)
    out = _step(s)
    assert not out.lane_jobs
    assert second.request_id not in out.num_scheduled_tokens
    assert short.request_id not in out.num_scheduled_tokens
    assert second.status == RequestStatus.WAITING
    assert not s.lane.stats.main_path
    # The first job returns its IDs: the waiting prompt takes the lane.
    s.lane.host_spare = spare
    out = _step(s, LaneReport(finished={job.job_id}))
    out = out if out.lane_jobs else _step(s)
    assert [j.new_req.req_id for j in out.lane_jobs] == [second.request_id]


def test_with_no_job_running_a_short_region_takes_the_main_path():
    from tests.v1.core.test_long_context_admission import make_requests

    s, pool = _lane_scheduler()
    s.lane.host_spare = lambda request: 0
    (request,) = make_requests(1, PROMPT, 4, tag="main")
    s.add_request(request)
    out = _step(s)
    assert not out.lane_jobs
    assert request.request_id in out.num_scheduled_tokens
    assert s.lane.stats.main_path == {"hot region": 1}


def test_an_idle_short_region_waits_while_the_main_path_runs():
    """Long prompts always take the lane: with no lane job running and the
    region short of one row's working set, a long prompt waits for the lane
    while main-path requests (which give blocks back) run, without holding
    up the requests behind it. Once the main path drains, it stops waiting."""
    from tests.v1.core.test_long_context_admission import make_requests

    s, pool = _lane_scheduler()
    s.lane.host_spare = lambda request: 0
    s.lane.main_busy = lambda: True
    (request,) = make_requests(1, PROMPT, 4, tag="wait")
    (short,) = make_requests(1, 64, 4, tag="short")
    s.add_request(request)
    s.add_request(short)
    out = _step(s)
    assert not out.lane_jobs
    assert request.request_id not in out.num_scheduled_tokens
    assert request.status == RequestStatus.WAITING
    assert short.request_id in out.num_scheduled_tokens
    assert not s.lane.stats.main_path
    s.lane.main_busy = lambda: False
    out = _step(s)
    assert request.request_id in out.num_scheduled_tokens
    assert s.lane.stats.main_path == {"hot region": 1}


@pytest.mark.parametrize("limit", [0, 2, None])
def test_short_hot_region_cannot_defer_a_prompt_forever(limit, caplog_vllm):
    from tests.v1.core.test_long_context_admission import make_requests

    caplog_vllm.set_level(logging.INFO, logger="vllm")
    s, _ = _lane_scheduler()
    if limit is None:
        limit = 32  # Default.
    else:
        s.lane.config.host_hot_wait_steps = limit
    s.lane.host_spare = lambda request: 0
    s.lane.main_busy = lambda: True
    (request,) = make_requests(1, PROMPT, 4, tag="waiting")
    s.add_request(request)
    for _ in range(limit):
        assert request.request_id not in _step(s).num_scheduled_tokens
        assert not s.lane.stats.main_path
    out = _step(s)
    assert not out.lane_jobs
    assert request.request_id in out.num_scheduled_tokens
    assert s.lane.stats.main_path == {"hot region": 1}
    assert f"hot region short after {limit} deferred steps" in caplog_vllm.text


def test_hot_slots_recovered_at_the_limit_still_take_the_lane():
    from tests.v1.core.test_long_context_admission import make_requests

    s, _ = _lane_scheduler()
    s.lane.config.host_hot_wait_steps = 1
    spare = s.lane.host_spare
    s.lane.host_spare = lambda request: 0
    s.lane.main_busy = lambda: True
    (request,) = make_requests(1, PROMPT, 4, tag="recover")
    s.add_request(request)
    assert request.request_id not in _step(s).num_scheduled_tokens
    s.lane.host_spare = spare
    assert _step(s).lane_jobs
    assert not s.lane.stats.main_path


def test_a_returned_request_does_not_wait_for_itself():
    """A request back from a lane job stays among the in-flight prefills
    while it waits for its next one. With no lane job running and the region
    short, it frees nothing by waiting: it takes the main path."""
    s, pool = _lane_scheduler()
    s.lane.retention_interval = 1664
    request, job = _admit(s, pool)
    assert job.end == 1664
    _step(s, LaneReport(finished={job.job_id}))
    # Back from its job (returned) next step; the region is short then.
    s.lane.host_spare = lambda request: 0
    out = _step(s)
    assert request.num_computed_tokens > job.end
    assert not out.lane_jobs
    assert out.num_scheduled_tokens.get(request.request_id, 0) > 0
    assert s.lane.stats.main_path == {"hot region": 1}


def test_shared_share_counts_the_region_after_the_requests_own_blocks():
    """The shared mode's cap is a share of the region once the request's own
    blocks (allocated after admission) have left it."""
    s, pool = _lane_scheduler()
    _shared(pool)
    own = 40
    s.lane.host_need = lambda request: own
    s.lane.config.host_hot_lane_share = 0.25
    cap = int(0.25 * (pool.num_donated() - own))
    assert _working_set_ids(s) <= cap < int(0.25 * pool.num_donated())
    request, job = _admit_shared(s, "own")
    assert pool.num_lane_lent() == min(cap, _history_ids(s, request))


def _history_ids(s, request):
    """The IDs a lane job for ``request`` needs for its whole history."""
    from vllm.models.qwen4_exp.nvidia.host_kv.planning import history_groups

    geo, k = s.lane.host_geometry, s.host_history_pool.slots_per_block
    end = s.lane.lane_end(request)
    groups = history_groups(
        end, geo.dcp_world_size, geo.dcp_interleave, geo.hot_group_tokens
    )
    return -(-groups // k)


def _working_set_ids(s):
    geo, k = s.lane.host_geometry, s.host_history_pool.slots_per_block
    return -(-(geo.hot_row_groups + geo.hot_tail_groups) // k)


@pytest.mark.parametrize("mode", ["lend", "shared"])
def test_a_second_job_waits_for_its_whole_history(mode):
    from tests.v1.core.test_long_context_admission import make_requests

    s, pool = _lane_scheduler(max_jobs=2)
    if mode == "shared":
        _shared(pool)
    (first,) = make_requests(1, PROMPT, 4, tag="first")
    s.add_request(first)
    (job,) = _step(s).lane_jobs
    history = _history_ids(s, first)
    assert len(job.host_hot_ids) == history
    # One row's working set to spare, not the whole history: while the
    # first job holds IDs the second waits for the lane.
    assert _working_set_ids(s) < history
    spare = s.lane.host_spare
    s.lane.host_spare = lambda request: history - 1
    (second,) = make_requests(1, PROMPT, 4, tag="second")
    s.add_request(second)
    out = _step(s)
    assert not out.lane_jobs
    assert second.request_id not in out.num_scheduled_tokens
    assert second.status == RequestStatus.WAITING
    assert not s.lane.stats.main_path
    # The first job returns its IDs: the second borrows its whole history.
    s.lane.host_spare = spare
    out = _step(s, LaneReport(finished={job.job_id}))
    out = out if out.lane_jobs else _step(s)
    (job2,) = out.lane_jobs
    assert job2.new_req.req_id == second.request_id
    assert len(job2.host_hot_ids) == _history_ids(s, second)


@pytest.mark.parametrize("mode", ["lend", "shared"])
def test_a_job_alone_takes_what_the_region_has(mode):
    from tests.v1.core.test_long_context_admission import make_requests

    s, pool = _lane_scheduler()
    if mode == "shared":
        _shared(pool)
    working_set = _working_set_ids(s)
    s.lane.host_spare = lambda request: working_set
    (request,) = make_requests(1, PROMPT, 4, tag="alone")
    assert working_set < _history_ids(s, request)
    s.add_request(request)
    (job,) = _step(s).lane_jobs
    assert len(job.host_hot_ids) == working_set


def test_shared_share_short_of_a_whole_history_waits():
    from tests.v1.core.test_long_context_admission import make_requests

    s, pool = _lane_scheduler(max_jobs=2)
    _shared(pool)
    first, job = _admit_shared(s, "first")
    held = pool.num_lane_lent()
    # The share leaves room for one row's working set beyond the first job,
    # not for the second's whole history: it waits for the lane.
    room = _working_set_ids(s)
    assert room < _history_ids(s, first)
    s.lane.config.host_hot_lane_share = (held + room) / (pool.num_donated() + held)
    # A prompt of its own: the first's pages are hit once its job is back.
    second = make_requests(2, PROMPT, 4, tag="second")[1]
    s.add_request(second)
    out = _step(s)
    assert not out.lane_jobs
    assert pool.num_lane_lent() == held
    assert second.status == RequestStatus.WAITING
    assert not s.lane.stats.main_path
    out = _step(s, LaneReport(finished={job.job_id}))
    out = out if out.lane_jobs else _step(s)
    assert [j.new_req.req_id for j in out.lane_jobs] == [second.request_id]


def _start(mode, lendable, *, by_default, share=1.0):
    """Start a scheduler with the lane on and a hot region that can lend an
    idle lane ``lendable`` IDs above its floor (lend mode) or the share."""
    from tests.v1.core.test_history_shared_region import _host_scheduler
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.structured_output import StructuredOutputManager

    s = _host_scheduler(max_num_seqs=4)
    kv = s.kv_cache_config
    k = s.host_history_pool.slots_per_block
    usable = s.host_history_pool.num_gpu_blocks - 1
    kv.long_context_plan = replace(
        kv.long_context_plan,
        host_hot_mode=mode,
        hot_pool_min_groups=(usable - lendable) * k,
    )
    config = PrefillLaneConfig(enabled=True, min_prompt_tokens=1000)
    config.resolve({})
    config.enabled_by_default = by_default
    config.host_hot_lane_share = share
    s.vllm_config.prefill_lane_config = config
    return Scheduler(
        vllm_config=s.vllm_config,
        kv_cache_config=kv,
        structured_output_manager=StructuredOutputManager(s.vllm_config),
        block_size=16,
        hash_block_size=16,
    )


def _working_set(s):
    geo = s.kv_cache_manager.admission_ledger.plan.geometry
    k = s.host_history_pool.slots_per_block
    return -(-(geo.hot_row_groups + geo.hot_tail_groups) // k)


@pytest.mark.parametrize("mode", ["lend", "shared"])
def test_start_up_keeps_the_lane_when_the_region_lends_a_row(mode):
    s = _start(mode, 2000, by_default=False)
    assert s.host_history_pool.hot_mode == mode
    assert s.lane is not None
    assert s.lane.hot_region_too_small(*s._lane_hot_start_up_need()) is None


def _too_small(mode):
    """A region one ID short of one row's working set: in lend mode above
    its floor, in shared mode within the lane's share."""
    s = _start(mode, 2000, by_default=True)
    need = _working_set(s)
    if mode == "lend":
        return {"lendable": need - 1}
    return {"lendable": 2000, "share": (need - 1) / s.host_history_pool.num_donated()}


@pytest.mark.parametrize("mode", ["lend", "shared"])
def test_start_up_turns_a_default_lane_off_when_the_region_is_too_small(mode):
    s = _start(mode, by_default=True, **_too_small(mode))
    assert s.lane is None


@pytest.mark.parametrize("mode", ["lend", "shared"])
def test_start_up_fails_an_explicit_lane_when_the_region_is_too_small(mode):
    with pytest.raises(ValueError, match="one row's working set"):
        _start(mode, by_default=False, **_too_small(mode))


def test_start_up_counts_the_request_own_blocks_as_admission_does():
    """The start-up check leaves room for a max_model_len request's history
    and ring blocks (the capacity plan's count, not its hot groups) and the
    hot floor once it has committed: exactly one row's working set beyond
    them keeps a default lane; one ID less turns it off."""
    probe = _start("lend", 2000, by_default=True)
    own, floor = probe._lane_hot_start_up_need()
    plan = probe.kv_cache_manager.admission_ledger.plan
    geo = plan.geometry
    assert own == geo.history_blocks(geo.max_model_len) + geo.ring_blocks_per_request
    need = _working_set(probe)
    # _start puts the floor at the usable IDs less ``lendable``.
    for lendable, kept in ((need + own, True), (need + own - 1, False)):
        s = _start("lend", lendable, by_default=True)
        assert s._lane_hot_start_up_need()[1] <= s.host_history_pool.floor_blocks()
        assert (s.lane is not None) == kept


def test_a_settled_lane_request_counts_as_a_waiting_kv_holder():
    """A request whose lane job every rank has reported holds its blocks and
    goes back to the main path without a lookup: when another request's
    allocation fails, it is among the KV holders that still get scheduled
    (holders_only), so the step does not stall behind the failed request."""
    s, pool = _lane_scheduler()
    request, job = _admit(s, pool)
    assert request.status == RequestStatus.WAITING_FOR_LANE
    assert not s._is_waiting_kv_holder(request)
    _step(s, LaneReport(finished={job.job_id}))
    assert request.status == RequestStatus.WAITING_FOR_LANE
    assert s.lane.settled(request)
    assert s._is_waiting_kv_holder(request)
