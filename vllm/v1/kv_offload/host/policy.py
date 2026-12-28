# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host KV admission, lending and reclamation. The scheduler owns queue mutations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Set

    from vllm.config.kernel import LongContextKVConfig
    from vllm.v1.core.history_block_pool import HistoryBlockPool
    from vllm.v1.core.long_context_kv import (
        LongContextAdmissionLedger,
        LongContextGeometry,
    )
    from vllm.v1.core.value_arbiter import ValueArbiter
    from vllm.v1.request import Request


def idle_victims(
    request: Request | None, requests: Mapping[str, Request]
) -> Iterator[Request]:
    """Only recompute idle peers with no tokens in flight."""
    from vllm.v1.request import RequestStatus

    for peer in reversed(list(requests.values())):
        if (
            peer is request
            or peer.status
            not in (
                RequestStatus.WAITING,
                RequestStatus.PREEMPTED,
                RequestStatus.WAITING_FOR_STREAMING_REQ,
            )
            or peer.num_computed_tokens == 0
            or peer.num_in_flight_tokens != 0
        ):
            continue
        yield peer


def idle_hot_victims(
    ledger: LongContextAdmissionLedger,
    request: Request,
    requests: Mapping[str, Request],
) -> Iterator[Request]:
    """Recheck demand after each victim is released, newest idle peer first."""
    from vllm.v1.core.long_context_kv import HOT

    empty_demand = [0] * len(ledger.group_domains)
    if ledger.blocking_domain(request, empty_demand) != HOT:
        return
    for peer in idle_victims(request, requests):
        yield peer
        if ledger.blocking_domain(request, empty_demand) != HOT:
            break


def lane_startup_need(
    pool: HistoryBlockPool, ledger: LongContextAdmissionLedger
) -> tuple[int, int]:
    """IDs for the longest request including its rings, and the committed hot floor."""
    plan = ledger.plan
    geo = plan.geometry
    max_len = geo.max_model_len
    own = geo.history_blocks(max_len) + geo.ring_blocks_per_request
    floor = pool.floor_blocks(plan.hot_floor_groups(geo.hot_reserve_groups(max_len)))
    return own, floor


def lane_spare(
    pool: HistoryBlockPool,
    ledger: LongContextAdmissionLedger,
    request: Request,
    inflight: Set[Request],
    need_for: Callable[[Request], int],
) -> int:
    """Protect current and post-commit floors and all admitted prefills."""
    need = sum(need_for(r) for r in inflight | {request} if not r.is_finished())
    floor = max(
        pool.floor_blocks(),
        pool.floor_blocks(ledger.plan.hot_floor_groups(ledger.hot_used_after(request))),
    )
    return min(
        pool.num_donated() - pool.floor_blocks(),
        pool.raw_free_blocks() - floor - need,
    )


def committed_reserve(
    pool: HistoryBlockPool,
    inflight: Iterable[Request],
    remaining: Callable[[Request], list[int]],
) -> int:
    """Physical pages reserved against background SSD writes. Rings own IDs only."""
    group_id = pool.host_group_id
    return sum(
        remaining(request)[group_id]
        for request in inflight
        if not request.is_finished()
    )


def _lane_cap(share: float, donated: int, own: int, lent: int = 0) -> int:
    # The cap covers all jobs after the request's own allocation.
    return max(0, int(share * max(0, donated + lent - own)) - lent)


def lane_blocks(
    pool: HistoryBlockPool,
    geo: LongContextGeometry,
    end: int,
    spare: int,
    share: float,
    own: int,
) -> int | None:
    """Concurrent jobs need their full history to avoid thrashing. A lone job
    can reuse slots between passes if one row and its tail fit."""
    from .device.planning import history_groups

    k = pool.slots_per_block
    groups = history_groups(
        end, geo.dcp_world_size, geo.dcp_interleave, geo.hot_group_tokens
    )
    history = -(-groups // k)
    num_blocks = min(spare, history)
    working_set = min(groups, geo.hot_row_groups + geo.hot_tail_groups)
    lent = pool.num_lane_lent()
    if pool.shared_hot:
        num_blocks = min(num_blocks, _lane_cap(share, pool.num_donated(), own, lent))
    if lent and num_blocks < history:
        return None
    if num_blocks * k < working_set:
        return None
    return num_blocks


def lane_shortage(
    pool: HistoryBlockPool, geo: LongContextGeometry, own: int, floor: int, share: float
) -> str | None:
    """Check the idle lane's one-row minimum at startup."""
    k = pool.slots_per_block
    floor = max(floor, pool.floor_blocks())
    lendable = pool.num_donated() - floor - own
    what = (
        f"{pool.num_donated()} DONATED history IDs less the hot floor "
        f"{floor} and a max_model_len request's {own}"
    )
    if pool.shared_hot:
        cap = _lane_cap(share, pool.num_donated(), own)
        if cap < lendable:
            lendable = cap
            what = f"host_hot_lane_share={share} of the region, {cap} IDs"
    working_set = geo.hot_row_groups + geo.hot_tail_groups
    if lendable * k >= working_set:
        return None
    return (
        f"the host KV hot region can lend the lane {lendable * k} hot "
        f"slots ({what}, {k} slots each), fewer than one row's working "
        f"set of {working_set} (hot_row_groups {geo.hot_row_groups} + "
        f"hot_tail_groups {geo.hot_tail_groups})"
    )


def lane_shortfall(
    *, pending_jobs: bool, main_busy: Callable[[], bool] | None, waited: int, limit: int
) -> Literal["wait", "defer", "main"]:
    """Only wait at the head while running jobs can return IDs."""
    if pending_jobs:
        return "wait"
    if main_busy is not None and main_busy() and waited < limit:
        return "defer"
    return "main"


def bind_arbiter(
    pool: HistoryBlockPool, geo: LongContextGeometry, settings: LongContextKVConfig
) -> ValueArbiter | None:
    """Charge value samples at the same per-layer cost used for admission."""
    from vllm.v1.core.value_arbiter import ArbiterConfig, ValueArbiter

    config = ArbiterConfig.from_settings(
        settings.value_arbitration, settings.value_arbiter_settings
    )
    if not config.enabled:
        return None
    layers = max(geo.hot_layers, 1)
    arbiter = ValueArbiter(
        config,
        pool,
        default_target=pool.index_cache_target,
        slot_bytes=geo.hot_slot_bytes // layers,
        index_block_bytes=geo.index_bytes_per_block,
        num_ranks=pool.host_pages.num_workers,
        hot_layers=layers,
        forced_counts=lambda: pool.stats,
    )
    pool.value_observer = arbiter.on_index_evicted
    return arbiter
