# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill lane with host KV on the scheduler: hot slots lent from the shared
hot region, returned after every rank's report, and the planner's lane bill."""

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

    s = _host_scheduler(max_num_seqs=4, **kw)
    config = PrefillLaneConfig(enabled=True, min_prompt_tokens=1000, max_jobs=max_jobs)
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


def test_tight_pool_takes_the_normal_path_at_once():
    """TP4/DCP2, MTP3: a GPU history pool with room for one max_model_len
    request and its floor. Lending hot slots first would leave the request
    without room for its own IDs and floor every step; it runs on the normal
    path instead."""
    from tests.v1.core.long_context_kv_utils import mtp_specs
    from tests.v1.core.test_long_context_admission import (
        build,
        make_requests,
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
    s = Scheduler(
        vllm_config=config,
        kv_cache_config=generate_scheduler_kv_cache_config([kv]),
        structured_output_manager=StructuredOutputManager(config),
        block_size=16,
        hash_block_size=16,
    )
    assert s.lane is not None and s.lane.unsupported_reason is None
    (request,) = make_requests(1, geo.max_model_len - 100, 4, tag="tight")
    s.add_request(request)
    out = _step(s)
    assert not out.lane_jobs and not s.host_history_pool._lane_lent
    assert out.num_scheduled_tokens.get(request.request_id, 0) > 0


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
