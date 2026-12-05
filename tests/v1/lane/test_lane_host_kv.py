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


def _lane_scheduler(**kw):
    from tests.v1.core.test_history_shared_region import _host_scheduler

    s = _host_scheduler(max_num_seqs=4, **kw)
    config = PrefillLaneConfig(enabled=True, min_prompt_tokens=1000)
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


@pytest.mark.parametrize("outcome", ["failed", "aborted_running", "aborted_settled"])
def test_failed_and_aborted_jobs_return_their_hot_ids(outcome):
    from vllm.v1.request import RequestStatus as Status

    s, pool = _lane_scheduler()
    request, job = _admit(s, pool)
    lent = set(job.host_hot_ids)
    if outcome == "aborted_running":
        s.finish_requests(request.request_id, Status.FINISHED_ABORTED)
        _step(s)
        assert not lent & _donated(pool)  # still lent until the reports
        _step(s, LaneReport(finished={job.job_id}))
    elif outcome == "aborted_settled":
        _step(s, LaneReport(finished={job.job_id}))
        s.finish_requests(request.request_id, Status.FINISHED_ABORTED)
    else:
        _step(s, LaneReport(failed={job.job_id}))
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


def test_withdraw_returns_what_admit_lent():
    s, pool = _lane_scheduler()
    from tests.v1.core.test_long_context_admission import make_requests

    (request,) = make_requests(1, PROMPT, 4, tag="lane")
    before = pool.num_donated()
    assert s.lane.admit(request, 0) is not None
    assert pool.num_donated() < before and pool._lane_lent
    s.lane.withdraw()
    assert pool.num_donated() == before and not pool._lane_lent
    # Membership is back as the worker last saw it: no role change.
    roles = pool.finish_roles()
    assert not roles.claim and not roles.donate


def test_planner_bills_the_lane_view_only_when_asked():
    from tests.v1.core.test_long_context_admission import build, settings
    from vllm.models.qwen4_exp.nvidia.host_kv.budget import history_metadata_bytes
    from vllm.v1.core.long_context_kv import (
        lane_view_bytes,
        plan_long_context_capacity,
        shared_region_fixed_bytes,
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
    default = plan_long_context_capacity(cfg, geo, budget, 4, lane_view=False)
    on = plan_long_context_capacity(cfg, geo, budget, 4, lane_view=True)
    # Lane off: the plan the scheduler runs with, unchanged.
    assert off == default == plan and not off.lane_view
    assert off.hot_slots_per_block > 0
    per_block, fixed = lane_view_bytes(geo, 4)
    k, layers = geo.shared_slots_per_block, geo.hot_layers
    meta = history_metadata_bytes(geo.local_block_tokens, layers, geo.hot_group_tokens)
    assert per_block == meta["group_to_slot"] + meta["wanted"] + k * (12 * layers + 16)
    assert 0 < fixed < shared_region_fixed_bytes(geo, 4)
    assert on.history_bytes_per_block == off.history_bytes_per_block + per_block
    assert on.hot_pool_bytes == off.hot_pool_bytes + fixed
    assert on.gpu_history_blocks < off.gpu_history_blocks
    # The static pool (no shared region) has no lane view to bill.
    static = replace(geo, index_page_strides=())
    assert plan_long_context_capacity(
        cfg, static, budget, 4, lane_view=True
    ) == plan_long_context_capacity(cfg, static, budget, 4)
