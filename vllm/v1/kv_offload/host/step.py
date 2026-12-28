# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-side Host KV step publication and worker retirement."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from vllm.v1.core.history_block_pool import HistoryBlockPool
    from vllm.v1.core.long_context_kv import LongContextGeometry
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.core.value_arbiter import ValueArbiter
    from vllm.v1.kv_offload.host.receive import ReceiveTxn
    from vllm.v1.metrics.store import StoreMetrics
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request


def batch(
    geo: LongContextGeometry,
    requests: Mapping[str, Request],
    num_scheduled_tokens: dict[str, int],
) -> dict[str, tuple[int, int, int]]:
    """Rows, local groups at the post-step length, and decode/prefill class."""
    from .device.planning import history_groups

    dcp, interleave = geo.dcp_world_size, geo.dcp_interleave
    out = {}
    for req_id, rows in num_scheduled_tokens.items():
        request = requests[req_id]
        length = min(request.num_computed_tokens + rows, geo.max_model_len)
        groups = history_groups(length, dcp, interleave, geo.hot_group_tokens)
        kind = 0 if rows <= geo.decode_rows_per_request else 1
        out[req_id] = (rows, groups, kind)
    return out


def publish(
    host_pool: HistoryBlockPool,
    step: int,
    scheduler_output: SchedulerOutput,
    arbitrate: Callable[[], int | None],
    build_batch: Callable[[dict[str, int]], dict[str, tuple[int, int, int]]],
) -> None:
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        OffloadingConnectorMetadata,
    )
    from vllm.v1.kv_offload.base import GPULoadStoreSpec
    from vllm.v1.kv_offload.host.page_table import HostKVStep
    from vllm.v1.kv_offload.host.receive import HostReceiveSpec

    num_scheduled_tokens = scheduler_output.num_scheduled_tokens
    tickets = host_pool.finish_schedule(num_scheduled_tokens)
    metadata = scheduler_output.kv_connector_metadata
    if isinstance(metadata, OffloadingConnectorMetadata):
        for job_id, job in (metadata.load_jobs | metadata.store_jobs).items():
            source, target = job.transfer_spec
            if isinstance(source, HostReceiveSpec):
                # ReceiveTxn owns physical handles and rank retirement.
                continue
            gpu = source if isinstance(source, GPULoadStoreSpec) else target
            assert isinstance(gpu, GPULoadStoreSpec)
            group_id = host_pool.host_group_id
            start = sum(gpu.group_sizes[:group_id])
            end = start + gpu.group_sizes[group_id]
            if end > start:
                host_pool.track_job(job_id, gpu.block_ids[start:end].tolist())
    arbiter_epoch = arbitrate()
    # Roles after job tracking: an ID with an in-flight transfer is
    # held, never donated to the hot region this step.
    roles = host_pool.finish_roles()
    scheduler_output.host_kv = HostKVStep(
        step,
        list(host_pool.binding_updates.items()),
        tickets,
        donate=roles.donate,
        claim=roles.claim,
        lend=roles.lend,
        unlend=roles.unlend,
        hot_slots=roles.hot_slots,
        floor_slots=roles.floor_slots,
        requests=build_batch(num_scheduled_tokens) if host_pool.elastic else {},
        arbiter_epoch=arbiter_epoch,
    )
    host_pool.binding_updates.clear()
    scheduler_output.new_block_ids_to_zero = host_pool.filter_zero_ids(
        scheduler_output.new_block_ids_to_zero
    )


def retire(
    pool: HistoryBlockPool,
    output: KVConnectorOutput | None,
    metrics: StoreMetrics | None,
    arbiter: ValueArbiter | None,
) -> None:
    """Apply seals and retire transfers before advancing the page watermark."""
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        OffloadingWorkerMetadata,
    )

    meta = output.kv_connector_worker_meta if output is not None else None
    if not isinstance(meta, OffloadingWorkerMetadata):
        raise RuntimeError("Host KV step is missing its worker receipts")
    for ticket, (completed, failed, compute_failed) in meta.seal_results.items():
        try:
            page = pool.host_pages.get(ticket.handle)
        except ValueError:
            continue
        if page.ticket != ticket:
            continue
        if ticket in meta.seal_bytes:
            pool.host_pages.seal_result(
                ticket,
                completed,
                failed,
                compute_failed,
                dma_bytes=meta.seal_bytes[ticket],
            )
        else:
            pool.host_pages.seal_result(ticket, completed, failed, compute_failed)
        if compute_failed and pool.hgen[ticket.hid] == ticket.hgen:
            pool.evict_blocks({ticket.hid})
            if pool.blocks[ticket.hid].ref_cnt == 0:
                pool.unbind(ticket.hid)
    pool.complete_jobs(meta.completed_jobs)
    if metrics is not None:
        metrics.worker_hot(meta.hot_metrics)
    for step, ranks in meta.completed_steps.items():
        pool.host_pages.complete_step(step, ranks)
    if arbiter is not None:
        all_ranks = pool.host_pages.all_ranks
        for step, (ranks, values) in meta.value_counters.items():
            arbiter.add_rank_counters(step, ranks, values, all_ranks)


def restore(pool: HistoryBlockPool, arbiter: ValueArbiter, txn: ReceiveTxn) -> None:
    """Account for completed loads by the same canonical key as evictions."""
    hashes = []
    for entry in txn.new_loads:
        try:
            page = pool.host_pages.get(entry.handle)
        except ValueError:
            continue
        if page.key is not None:
            hashes.append(page.key)
    if hashes:
        arbiter.on_index_restored(hashes)
