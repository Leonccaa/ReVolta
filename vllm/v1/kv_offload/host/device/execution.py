# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host KV step execution for both the main runner and prefill lane.

Use scheduler metadata and CPU batch order only. All ranks must choose the
same intervals before launching attention.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .planning import history_groups, plan_step_passes

if TYPE_CHECKING:
    from vllm.v1.kv_offload.host.page_table import HostKVStep
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.input_batch import InputBatch

    from .history import HostHistoryStore, _RunnerState


def begin_step(store: HostHistoryStore, step: HostKVStep, *, first: bool) -> None:
    """Apply loans before the lane's ready event, even on a lane-only step."""
    from vllm import envs

    if first and store.shape.slots_per_block:
        # Capture and warmup used the shared index pages with dummy batches.
        store.reset_hot_state()
    store.bind_pages(step.bindings)
    store.apply_roles(step.donate, step.claim, lend=step.lend, unlend=step.unlend)
    if store.shared and envs.VLLM_SM70_HOST_KV_SHARED_CHECK:
        store.check_shared_invariants()
    store.set_step_plan(step.hot_slots or None, None)


def clear_write_plan(store: _RunnerState) -> None:
    store.write_plan = None
    store.write_plan_kind = "none"
    store.write_plan_all_prefill = False


def prepare_draft(store: _RunnerState) -> None:
    """Recursive MTP positions cannot use the target's staged prefill rows."""
    from vllm.v1.kv_cache_interface import is_mtp_draft_prefix

    if any(map(is_mtp_draft_prefix, store.layer_index)):
        clear_write_plan(store)


def plan_writes(
    store: _RunnerState,
    batch: InputBatch,
    *,
    eager: bool,
    tables: BlockTables,
    group: int | None,
) -> None:
    if not store.shape.staged_writethrough:
        return
    clear_write_plan(store)
    if not eager or not batch.is_prefilling_np.any():
        return
    assert group is not None
    store.prepare_prefill_write(
        tables.cpu_mirrors[group],
        batch.idx_mapping_np,
        batch.num_scheduled_tokens,
        batch.num_computed_prefill_tokens_np,
        batch.is_prefilling_np,
        batch.num_tokens_after_padding,
        *tables.group_cp(group),
        tables.cp_interleave,
    )


def plan_main(store: _RunnerState, step: HostKVStep | None, batch: InputBatch) -> None:
    if step is None or not step.requests:
        store.set_step_plan(None, None)
        return
    _plan_reads(store, batch, step.requests, step.hot_slots)


def plan_lane(store: _RunnerState, batch: InputBatch) -> None:
    """One chunk uses the job's own partition, without a synthetic scheduler step."""
    s = store.shape
    rows = int(batch.num_scheduled_tokens[0])
    end = int(batch.num_computed_tokens_np[0]) + rows
    groups = history_groups(end, s.dcp_world_size, s.interleave, s.group_tokens)
    _plan_reads(
        store, batch, {batch.req_ids[0]: (rows, groups, 1)}, store.available_slots
    )


def _plan_reads(
    store: _RunnerState,
    batch: InputBatch,
    requests: dict[str, tuple[int, int, int]],
    hot_slots: int,
) -> None:
    s = store.shape
    rows = [requests[r][0] for r in batch.req_ids]
    # MLA attention decodes only uniform one-row or full verification steps.
    # Shorter verification, mixed widths and even short prefills need a plan.
    if max(rows, default=0) <= s.decode_rows and (
        s.planes != 1
        or (
            len(set(rows)) == 1
            and rows[0] in (1, s.decode_rows)
            and not batch.is_prefilling_np.any()
        )
    ):
        store.set_step_plan(hot_slots or None, None)
        return

    capacity = hot_slots or store.available_slots
    if s.prefill_gather == "union":
        from .history import UnionStepInfo

        store.set_step_plan(
            hot_slots or None,
            None,
            UnionStepInfo(
                capacity=capacity,
                rows_by_req=tuple(rows),
                groups=tuple(requests[r][1] for r in batch.req_ids),
                decode=tuple(requests[r][2] == 0 for r in batch.req_ids),
            ),
        )
        return
    store.set_step_plan(
        hot_slots or None,
        plan_step_passes(
            batch.req_ids,
            batch.num_tokens,
            requests,
            capacity,
            s.read_rows,
            row_groups=s.row_groups,
            tail_groups=s.tail_groups,
            single_request_fast=s.staged_writethrough,
        ),
    )
