# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A pending store is flushed in the step that can overwrite its source page.

The scheduler fences a store whenever its source page is a load target, a new
allocation or a zeroing target, even in a step that runs no forward pass.
"""

from types import SimpleNamespace

import pytest

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    RequestRunner,
    generate_store_output,
)
from tests.v1.kv_connector.unit.utils import create_model_runner_output
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
)
from vllm.v1.request import RequestStatus

pytestmark = pytest.mark.cpu_test

BLOCK = 4


def _runner(async_scheduling: bool) -> RequestRunner:
    # Four usable pages: a three-page request always reuses a freed page.
    runner = RequestRunner(
        block_size=BLOCK, num_gpu_blocks=5, async_scheduling=async_scheduling
    )
    runner.manager.prepare_store.side_effect = lambda keys, ctx: generate_store_output(
        keys
    )
    return runner


def _step(runner, completed_jobs=None, finished_recving=None):
    """One scheduler step; the worker only reports the given completions."""
    sched = runner.scheduler
    output = sched.schedule()
    meta = output.kv_connector_metadata
    assert isinstance(meta, OffloadingConnectorMetadata)
    sched.update_from_output(
        output,
        create_model_runner_output(
            sched.running,
            finished_recving=finished_recving,
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs=completed_jobs or {}
            ),
        ),
    )
    return output, meta


def _producer_with_pending_store(runner):
    """Request 0 prefills, its store never completes, then it finishes."""
    runner.new_request(token_ids=list(range(100, 112)))
    _, meta = _step(runner)
    store_jobs = set(meta.store_jobs)
    assert store_jobs
    sched = runner.scheduler
    sched.finish_requests("0", RequestStatus.FINISHED_STOPPED)
    _, meta = _step(runner)
    store_jobs |= set(meta.store_jobs)
    pending = runner.connector_scheduler._block_id_to_pending_jobs
    assert pending
    assert set().union(*pending.values()) == store_jobs
    return store_jobs, set(pending)


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_load_only_step_flushes_store_on_load_target(async_scheduling):
    """(a) The step has a load and no forward; its target is a store source."""
    runner = _runner(async_scheduling)
    store_jobs, sources = _producer_with_pending_store(runner)

    # Request 1 restores two pages from the host tier into pages that the
    # first request's pending stores still read.
    runner.connector_scheduler._maximal_prefix_lookup = lambda key, ctx: 2
    runner.new_request(token_ids=list(range(10)))
    output, meta = _step(runner)

    assert not output.num_scheduled_tokens
    ((load_id, load),) = meta.load_jobs.items()
    dst = set(load.transfer_spec[1].block_ids.tolist())
    assert dst & sources
    assert meta.jobs_to_flush == store_jobs
    assert load_id not in meta.jobs_to_flush


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_store_flushed_when_source_reallocated_before_receipt(async_scheduling):
    """(b) The source page is released and reallocated within two steps and the
    store receipt arrives only after the reuse."""
    runner = _runner(async_scheduling)
    store_jobs, sources = _producer_with_pending_store(runner)
    scheduler = runner.connector_scheduler

    runner.new_request(token_ids=list(range(200, 210)))
    output, meta = _step(runner)
    assert output.num_scheduled_tokens
    assert meta.jobs_to_flush == store_jobs
    assert not meta.load_jobs

    # The late receipts still retire the jobs and clear the fence map.
    _step(runner, completed_jobs=dict.fromkeys(store_jobs, 1))
    assert not scheduler._block_id_to_pending_jobs
    assert not (store_jobs & scheduler._jobs.keys())


def test_zero_target_flushes_store_in_load_only_step():
    """(c) A page announced for zeroing, in a step without any forward pass,
    flushes the pending store that reads it."""
    runner = _runner(async_scheduling=False)
    store_jobs, sources = _producer_with_pending_store(runner)
    scheduler = runner.connector_scheduler
    page = min(sources)
    (job,) = scheduler._block_id_to_pending_jobs[page]

    output = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[], new_block_ids=[], resumed_req_ids=set()
        ),
        num_scheduled_tokens={},
        finished_req_ids=set(),
        preempted_req_ids=set(),
        boundary_state_offloads=None,
        new_block_ids_to_zero=[page],
    )
    runner.new_request(token_ids=list(range(300, 304)))  # keep a live request
    assert scheduler.build_connector_meta(output).jobs_to_flush == {job}
