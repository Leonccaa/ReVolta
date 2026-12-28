# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler side of the prefill lane.

A request the lane takes gets its blocks on the normal allocation path
(caching delayed) and waits in ``WAITING_FOR_LANE`` outside the main batch.
The job goes to the workers in ``SchedulerOutput.lane_jobs``. Once every rank
has reported the job, the request is promoted back to ``WAITING``: its
blocks up to the job's end are cached and it continues from there: on the
main path, which computes the rest and samples, or, when the lane ended the
job at a Mamba state boundary and enough of the prompt is left, in a further
lane job of the same request (``returned``). A job that fails on any rank stops
the engine (``PrefillLaneScheduler.update`` raises).

An aborted request keeps its blocks until every rank has reported its job.
Requests waiting for the lane are not in ``running`` and are never preempted.

With host KV, admission lends the job DONATED history IDs of the shared hot
region (``HistoryBlockPool.lend_lane``) as its hot slots, before the
request's blocks are allocated; they go back once every rank has reported
the job, whether it finished or was aborted. While other jobs hold IDs, a
job is admitted only with the IDs for its whole history, else it waits for
them (``LANE_WAIT``); a job alone in the lane takes what the region has, at
least one row's working set.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NoReturn

from vllm.logger import init_logger
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.lane import (
    lane_takes_multimodal,
    lane_unsupported_reason,
    prefill_lane_chunk_limits,
)
from vllm.v1.lane.jobs import LaneJob, LaneReport, plan_chunks

if TYPE_CHECKING:
    from collections.abc import Callable

    from vllm.config import VllmConfig
    from vllm.distributed.ec_transfer.ec_connector.base import (
        ECConnectorBase,
        ECConnectorMetadata,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        ReplicaWriteHashes,
    )
    from vllm.multimodal.inputs import MultiModalFeatureSpec
    from vllm.v1.core.history_block_pool import HistoryBlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.core.long_context_kv import LongContextGeometry
    from vllm.v1.kv_cache_interface import KVCacheGroupSpec
    from vllm.v1.metrics.store import StoreMetrics
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import Request, RequestStatus

logger = init_logger(__name__)


@dataclass
class _LaneJobState:
    job: LaneJob
    request: Request
    # The prefix cache hit the job starts from.
    start: int
    issued_at: float
    # Every rank has reported the job.
    settled: bool = False
    # Images or video left to encode: the lane runs multimodal_max_jobs such
    # jobs at a time.
    encodes: bool = False
    # A job that only encodes for the main path: the status its request
    # resumes with.
    resume: RequestStatus | None = None
    aborted: bool = False
    settled_at: float = 0.0
    # Main-path steps that ran while the job was in flight.
    decode_steps: int = 0
    decode_time: float = 0.0


# admit(): the request waits for the lane (stays WAITING, keeps its place).
LANE_WAIT = -1


@dataclass
class LaneStats:
    # Long prompts (at or above the threshold) that took the main path, by
    # reason: once per request, when it takes the main path (after its lane
    # jobs, if any). ``jobs`` counts every job, several for a request the
    # lane splits at Mamba state boundaries.
    main_path: dict[str, int] = field(default_factory=dict)
    jobs: int = 0
    finished: int = 0
    # Failed jobs, for the error that stops the engine.
    failed: int = 0
    aborted: int = 0
    lane_tokens: int = 0
    lane_time: float = 0.0


def lane_block_ids(
    blocks: KVCacheBlocks,
    kv_cache_groups: list[KVCacheGroupSpec],
    end: int,
    mamba_align: bool,
) -> tuple[list[int], ...]:
    """Block IDs for a lane job.

    In align mode a request allocated in one go up to ``end`` has a real
    Mamba state block only where it ends; the slots before it are null. The
    main path advances such state chunk by chunk in its last block, and so
    does the lane: null state slots before the last one point at that block,
    which holds the running state between lane chunks.
    """
    block_ids = blocks.get_block_ids()
    if not mamba_align:
        return block_ids
    lane_ids: list[list[int]] = []
    for group, group_blocks, ids in zip(
        kv_cache_groups, blocks.blocks, block_ids, strict=True
    ):
        if not isinstance(group.kv_cache_spec, MambaSpec):
            lane_ids.append(ids)
            continue
        last = (end - 1) // group.kv_cache_spec.block_size
        running = group_blocks[last]
        assert not running.is_null, "align mode allocates the end state block"
        lane_ids.append(
            [
                running.block_id if i < last and block.is_null else block.block_id
                for i, block in enumerate(group_blocks)
            ]
        )
    return tuple(lane_ids)


def _to_encode(
    request: Request, num_computed_tokens: int
) -> list[MultiModalFeatureSpec]:
    """The request's image and video inputs that end past
    ``num_computed_tokens`` (for the prefix cache hit: those before it are not
    encoded again)."""
    return [
        f
        for f in request.mm_features
        if f.mm_position.offset + f.mm_position.length > num_computed_tokens
    ]


class PrefillLaneScheduler:
    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        mamba_align: bool,
        mamba_state_block_size: int,
        use_eagle: bool,
        host_pool: HistoryBlockPool | None = None,
        host_geometry: LongContextGeometry | None = None,
        host_spare: Callable[[Request], int] | None = None,
        host_need: Callable[[Request], int] | None = None,
        main_busy: Callable[[], bool] | None = None,
    ) -> None:
        # Set by the first failed job; the engine stops on it.
        self._stopping = False
        # The last long prompt admit left to the main path, and why.
        self._main_path_reason: tuple[str, str] | None = None
        self._last_main_path_reason: str | None = None
        self.config = vllm_config.prefill_lane_config
        assert self.config.min_prompt_tokens is not None
        self.min_prompt_tokens = self.config.min_prompt_tokens
        # Jobs not yet settled (aborted ones included): each holds one of the
        # lane runner's request slots until every rank has reported it.
        max_num_seqs = vllm_config.scheduler_config.max_num_seqs
        self.max_jobs = min(self.config.max_jobs or max_num_seqs, max_num_seqs)
        # The worker plans jobs with the restricted tier's chunk limit.
        self.chunk_limit = prefill_lane_chunk_limits(vllm_config)[0]
        self.mamba_align = mamba_align
        self.mamba_state_block_size = mamba_state_block_size
        self.use_eagle = use_eagle
        # Don't use a separately limited lane slot for optional tail work.
        self.mtp_tail = (
            self.config.mtp_tail
            and mamba_align
            and use_eagle
            and host_pool is not None
            and self.max_jobs == max_num_seqs
            and not vllm_config.scheduler_config.async_scheduling
            and vllm_config.speculative_config is not None
            and vllm_config.speculative_config.method == "mtp"
        )
        self.decode_pressure = False
        # Whether a job also reads the input at its end, for the drafter's
        # lookahead (set at start-up from the workers' drafter).
        self.reads_end_input = True
        # Host KV with the shared hot region: jobs borrow their hot slots.
        self.host_pool = host_pool
        self.host_geometry = host_geometry
        self.host_spare = host_spare
        # The request's own history-pool blocks (they leave the region once
        # allocated), and whether the main path holds requests that will
        # give blocks back.
        self.host_need = host_need
        self.main_busy = main_busy
        self.max_model_len = vllm_config.model_config.max_model_len
        self._hot_ids: list[int] = []
        self.jobs: dict[int, _LaneJobState] = {}
        self.job_of_request: dict[str, int] = {}
        self.stats = LaneStats()
        self.store_metrics: StoreMetrics | None = None
        self._next_job_id = 0
        self._pending: list[LaneJob] = []
        self.main_idle = True
        self._last_step_at: float | None = None
        # The main path's periodic state checkpoint interval in align mode
        # (prefix_cache_retention_interval; set by the scheduler). The lane
        # keeps a state only at its end, so it ends a job at the first one.
        self.retention_interval: int | None = None
        self.replay_boundaries: Callable[[Request, int], tuple[int, ...]] | None = None
        # Requests back from a prefill job the lane ended at a state boundary
        # and not yet admitted again: they may take the lane again from there.
        self.returned: set[str] = set()
        self.multimodal = lane_takes_multimodal(vllm_config)
        assert self.config.multimodal_max_jobs is not None
        self.multimodal_max_jobs = self.config.multimodal_max_jobs
        # Set by the scheduler: the EC connector a job loads the outputs it
        # needs from and, on a producer, saves the ones it encodes to.
        self.ec_connector: ECConnectorBase | None = None
        # Set by the scheduler when the lane is the instance's encoder
        # (lane_encodes_for_main): jobs that only encode write the main
        # path's inputs to the EC connector's host region.
        self.encodes_to_host = False
        # Set by admit: the request waits for a lane slot.
        self.deferred = False
        self.unsupported_reason = lane_unsupported_reason(vllm_config)
        if self.unsupported_reason is not None:
            logger.warning(
                "Prefill lane is enabled but %s; every request takes the normal path.",
                self.unsupported_reason,
            )

    def lane_end(self, request: Request) -> int:
        """Exclusive end of the lane's tokens. The last prompt token is left
        to the main path, which samples. With Mamba align caching the lane
        stops at the last state checkpoint the normal path would cache."""
        end = request.num_tokens - 1
        if self.mamba_align:
            block_size = self.mamba_state_block_size
            checkpoint = end - end % block_size
            if self.use_eagle:
                checkpoint = max(checkpoint - block_size, 0)
            end = min(end, checkpoint)
        return end

    def _one_more_page(self, request: Request, position: int) -> bool:
        """Keep the MTP resend checkpoint, then finish a page as a new job."""
        return (
            self.decode_pressure
            and not request.mm_features
            and request.num_tokens == request.num_prompt_tokens
            and request.num_tokens - position > self.mamba_state_block_size
        )

    def finishing_prefix(self, request: Request, hash_size: int) -> bool:
        """A full prefix that is still one MTP checkpoint short of a hit."""
        for state in self.jobs.values():
            if state.aborted or state.resume is not None:
                continue
            end = state.job.end
            if end <= self.lane_end(state.request) or end >= request.num_tokens:
                continue
            # The prefix hash includes the salt. Look up only complete pages.
            n, rem = divmod(end, hash_size)
            other = state.request.block_hashes
            if rem or n > min(len(request.block_hashes), len(other)):
                continue
            if request.block_hashes[n - 1] == other[n - 1]:
                return True
        return False

    def admit(self, request: Request, num_computed_tokens: int) -> int | None:
        """The lane's end for a plain WAITING request, or one back from a
        lane job (``returned``: from its end on); LANE_WAIT to keep it
        waiting for the lane (its place in the queue kept); None to keep it
        on the normal path, a long prompt counted by reason. With the
        multimodal lane, a request with images or video left to encode takes
        the lane whatever its length, if the lane can plan it; when the lane
        is full, or runs ``multimodal_max_jobs`` jobs with inputs to encode
        already, ``deferred`` is set: the request waits for the lane instead
        of taking the normal path. A long prompt that comes while the lane is
        full is deferred the same way."""
        # Only this call's reason counts (scheduled_on_main_path).
        self._main_path_reason = None
        self.deferred = False
        if self.unsupported_reason is not None:
            return None
        # Inputs that end in the prefix cache hit are not encoded again.
        to_encode = _to_encode(request, num_computed_tokens) if self.multimodal else []
        encodes = bool(to_encode)
        end = self.lane_end(request)
        tail = (
            num_computed_tokens == end
            and request.request_id in self.returned
            and self._one_more_page(request, end)
        )
        if tail:
            end += self.mamba_state_block_size
        elif not encodes and end - num_computed_tokens < self.min_prompt_tokens:
            return None
        # Not supported in the lane yet: multimodal inputs without the
        # multimodal lane, prompt embeddings, pooling, prompt logprobs.
        if request.mm_features and not self.multimodal:
            return self._main_path(request, "multimodal")
        if request.prompt_embeds is not None:
            return self._main_path(request, "prompt embeddings")
        if request.sampling_params is None:
            return self._main_path(request, "pooling")
        if request.sampling_params.prompt_logprobs is not None:
            return self._main_path(request, "prompt logprobs")
        if self.mamba_align:
            # The lane only leaves state at a job's end. Stop at the first
            # checkpoint the main path keeps, then admit the rest again.
            block_size = self.mamba_state_block_size
            stops = []
            # A drafter group can rewind the prefix lookup even when
            # use_eagle is false. Its page may be smaller than a state block.
            if self.replay_boundaries is not None:
                for boundary in self.replay_boundaries(request, block_size):
                    if num_computed_tokens < boundary < end:
                        stops.append((boundary, "replay boundary"))
            junction = request.shared_prefix_boundary // block_size * block_size
            if num_computed_tokens < junction < end:
                stops.append((junction, "shared prefix boundary"))
            interval = self.retention_interval
            if interval:
                checkpoint = (num_computed_tokens // interval + 1) * interval
                if checkpoint < end:
                    stops.append((checkpoint, "retention interval"))
            if stops:
                end, reason = min(stops)
                if not encodes and end - num_computed_tokens < self.min_prompt_tokens:
                    return self._main_path(request, reason)
        state_block_size = self.mamba_state_block_size if self.mamba_align else None
        if (
            plan_chunks(
                num_computed_tokens,
                end,
                limit=self.chunk_limit,
                state_block_size=state_block_size,
            )
            is None
        ):
            return self._main_path(request, "no chunk plan")
        if self._full(encodes):
            if tail:
                return None
            # Long prompts always take the lane: one waits for a lane slot
            # beside the queue (deferred), so later requests are still
            # admitted while it waits; it keeps its place for the next step.
            self.deferred = True
            return None
        if self.encodes_to_host and self._reads_writing(
            request, num_computed_tokens, end
        ):
            # Another job is still writing an output the job would read: it
            # waits for that save beside the queue instead of encoding it
            # again.
            self.deferred = True
            return None
        if self.host_pool is not None:
            num_blocks = self._hot_blocks(request, end)
            if num_blocks is None:
                if tail:
                    return None
                # The hot region cannot lend what the job needs now. Long
                # prompts wait at the head of the queue for running lane
                # jobs to return their IDs. While only the main path runs,
                # later requests can pass and keep taking the freed slots,
                # so bound that wait per request.
                # With neither, waiting frees nothing (cached IDs may keep
                # the region short), so it takes the main path; start-up
                # checked that an idle region lends one row's working set
                # beside a max_model_len request's own blocks.
                if any(not state.settled for state in self.jobs.values()):
                    return LANE_WAIT
                if (
                    self.main_busy is not None
                    and self.main_busy()
                    and request.lane_hot_wait_steps < self.config.host_hot_wait_steps
                ):
                    request.lane_hot_wait_steps += 1
                    self.deferred = True
                    return None
                return self._main_path(request, "hot region")
            self._hot_ids = self.host_pool.lend_lane(self._next_job_id, num_blocks)
        return end

    def _main_path(self, request: Request, reason: str) -> int | None:
        """A long prompt the lane leaves to the main path: counted by
        ``scheduled_on_main_path`` once the main path admits it; admit's
        None."""
        self._main_path_reason = (request.request_id, reason)
        return None

    def scheduled_on_main_path(self, request: Request) -> None:
        """The scheduler admitted ``request`` to the main path: count the
        reason the lane gave for it, if it was a long prompt."""
        self.returned.discard(request.request_id)
        noted = self._main_path_reason
        self._main_path_reason = None
        if noted is not None and noted[0] == request.request_id:
            counts = self.stats.main_path
            reason = noted[1]
            counts[reason] = counts.get(reason, 0) + 1
            if (
                reason == "hot region"
                and request.lane_hot_wait_steps == self.config.host_hot_wait_steps
            ):
                logger.info(
                    "Prefill lane left a long prompt on the main path: "
                    "hot region short after %d deferred steps",
                    request.lane_hot_wait_steps,
                )
            elif reason != self._last_main_path_reason:
                logger.info(
                    "Prefill lane left a long prompt on the main path: %s", reason
                )
            self._last_main_path_reason = reason

    def _full(self, encodes: bool) -> bool:
        """Whether a job (one with inputs to encode when ``encodes``) waits
        for the lane. Jobs every rank has reported no longer hold a lane
        slot, even while their requests wait to go back to the main path."""
        running = [state for state in self.jobs.values() if not state.settled]
        return len(running) >= self.max_jobs or (
            encodes
            and sum(state.encodes for state in running) >= self.multimodal_max_jobs
        )

    def encode_first(self, request: Request, num_computed_tokens: int) -> bool:
        """When the lane is the instance's encoder, a request the lane does
        not prefill has it encode instead of the main path (_encode_to_host):
        True while the request waits for that."""
        self.deferred = False
        if not self.encodes_to_host:
            return False
        return self._encode_to_host(request, num_computed_tokens)

    def _encode_to_host(self, request: Request, num_computed_tokens: int) -> bool:
        """encode_first when the lane is the instance's encoder. The main path
        loads every input it computes from ``num_computed_tokens`` on from the
        EC connector's host region, once its entry is ready (the save has
        landed: a job's reports cover only its compute). Inputs with no entry
        get a job that only encodes and saves them, a budget at a time; the
        request goes back to its status once every rank has reported the job
        and is checked again here. While a job is not possible yet (lane full)
        or an entry is still being written, the request waits beside the
        queue (``deferred``). Once all are ready the request pins them until
        it has computed them (pin_request, unpin_request): no running request
        finds an input evicted, so the main path never has to encode one. A
        preempted request comes back here for those evicted since."""
        connector = self.ec_connector
        assert connector is not None
        to_encode: list[int] = []
        writing = False
        seen: set[str] = set()
        for i, feature in enumerate(request.mm_features):
            pos = feature.mm_position
            identifier = feature.identifier
            if pos.offset + pos.length <= num_computed_tokens or identifier in seen:
                continue
            seen.add(identifier)
            entry = connector.lookup(identifier)
            if entry is None:
                to_encode.append(i)
            elif not entry.ready:
                writing = True
        if to_encode:
            if self._full(True):
                self.deferred = True
                return True
            # Pin the ready ones first: the job's allocations may evict a
            # ready entry not yet pinned.
            connector.pin_request(request, num_computed_tokens)
            self._issue_encode(request, num_computed_tokens, tuple(to_encode))
            return True
        if writing:
            self.deferred = True
            return True
        connector.pin_request(request, num_computed_tokens)
        return False

    def _reads_writing(self, request: Request, start: int, end: int) -> bool:
        """Whether a job over [start, end] would read an output whose save
        is still in flight (build_lane_meta loads only ready entries)."""
        connector = self.ec_connector
        assert connector is not None
        for feature in request.mm_features:
            pos = feature.mm_position
            if pos.offset <= end and pos.offset + pos.length > start:
                entry = connector.lookup(feature.identifier)
                if entry is not None and not entry.ready:
                    return True
        return False

    def _issue_encode(
        self, request: Request, num_computed_tokens: int, inputs: tuple[int, ...]
    ) -> None:
        """Queue a job that only encodes ``inputs`` (no blocks); the request
        waits for it in WAITING_FOR_LANE."""
        new_req = NewRequestData.from_request(request, ())
        new_req.num_computed_tokens = num_computed_tokens
        job = LaneJob(
            job_id=self._next_job_id,
            new_req=new_req,
            end=num_computed_tokens,
            ec_metadata=self._ec_meta(
                request, num_computed_tokens, num_computed_tokens, inputs
            ),
            handover=inputs,
        )
        self._next_job_id += 1
        self.jobs[job.job_id] = _LaneJobState(
            job=job,
            request=request,
            start=num_computed_tokens,
            issued_at=time.monotonic(),
            encodes=True,
            resume=request.status,
        )
        self.job_of_request[request.request_id] = job.job_id
        self._pending.append(job)
        self.stats.jobs += 1

    def _ec_meta(
        self, request: Request, start: int, end: int, handover: tuple[int, ...]
    ) -> ECConnectorMetadata | None:
        """The job's EC loads, and its saves on a producer (build_lane_meta)."""
        if self.ec_connector is None:
            return None
        return self.ec_connector.build_lane_meta(request, start, end, handover)

    def _hot_blocks(self, request: Request, end: int) -> int | None:
        """Shared-region IDs to lend a job ending at ``end``: enough for all
        its local groups (its whole history) when the region has them to
        spare (``host_spare``: after the request's own allocation and
        commit). While other jobs hold IDs, None unless it has them all:
        jobs sharing the region with less than their history thrash it, as
        each chunk reads the whole history. With no job holding IDs, what
        the region has; None when that cannot hold one row's working set."""
        from vllm.models.qwen4_exp.nvidia.host_kv.planning import history_groups

        pool, geo = self.host_pool, self.host_geometry
        assert pool is not None and geo is not None and self.host_spare is not None
        k = pool.slots_per_block
        groups = history_groups(
            end, geo.dcp_world_size, geo.dcp_interleave, geo.hot_group_tokens
        )
        history = -(-groups // k)
        num_blocks = min(self.host_spare(request), history)
        working_set = min(groups, geo.hot_row_groups + geo.hot_tail_groups)
        lent = pool.num_lane_lent()
        if pool.shared_hot:
            # All lane jobs together hold at most their share of the region.
            # Each job's borrowed slots are its partition (another job's go
            # back to the main path when that job settles).
            # The share is of the region once the request's own blocks
            # (allocated after admission) have left it.
            share = self.config.host_hot_lane_share
            own = self.host_need(request) if self.host_need is not None else 0
            cap = int(share * max(0, pool.num_donated() + lent - own))
            num_blocks = min(num_blocks, max(0, cap - lent))
        if lent and num_blocks < history:
            return None
        if num_blocks * k < working_set:
            return None
        return num_blocks

    def hot_region_too_small(self, own: int, floor: int) -> str | None:
        """With host KV, at start-up: why the hot region cannot lend even an
        idle lane one row's working set beside a max_model_len request's own
        blocks (such long prompts would take the main path), else None.
        Shorter prompts do not take the lane. ``own`` is the history and ring
        IDs such a request allocates, ``floor`` the hot floor in IDs once it
        has committed (as ``Scheduler._lane_hot_spare`` counts them)."""
        pool, geo = self.host_pool, self.host_geometry
        if pool is None:
            return None
        assert geo is not None
        k = pool.slots_per_block
        floor = max(floor, pool.floor_blocks())
        lendable = pool.num_donated() - floor - own
        what = (
            f"{pool.num_donated()} DONATED history IDs less the hot floor "
            f"{floor} and a max_model_len request's {own}"
        )
        if pool.shared_hot:
            share = self.config.host_hot_lane_share
            cap = int(share * max(0, pool.num_donated() - own))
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

    def withdraw(self) -> None:
        """The request ``admit`` accepted could not be allocated: return the
        IDs it lent."""
        if self.host_pool is not None:
            self.host_pool.return_lane(self._next_job_id)
            self._hot_ids = []

    def issue(
        self, request: Request, block_ids: tuple[list[int], ...], end: int
    ) -> None:
        """Queue the job for the step being scheduled. The request's blocks
        are allocated and its num_computed_tokens is its prefix cache hit."""
        new_req = NewRequestData.from_request(
            request, block_ids, request._all_token_ids
        )
        job = LaneJob(
            job_id=self._next_job_id,
            new_req=new_req,
            end=end,
            host_hot_ids=self._hot_ids,
            ec_metadata=self._ec_meta(request, request.num_computed_tokens, end, ()),
        )
        self.returned.discard(request.request_id)
        self._hot_ids = []
        self._next_job_id += 1
        self.jobs[job.job_id] = _LaneJobState(
            job=job,
            request=request,
            start=request.num_computed_tokens,
            issued_at=time.monotonic(),
            encodes=bool(_to_encode(request, request.num_computed_tokens)),
        )
        self.job_of_request[request.request_id] = job.job_id
        self._pending.append(job)
        self.stats.jobs += 1

    def take_jobs(self) -> list[LaneJob]:
        """Jobs issued in this step. Their new blocks stay in the step's
        ``new_block_ids_to_zero``: the main runner zeroes them at the step
        head, before it hands the jobs to the lane."""
        jobs, self._pending = self._pending, []
        return jobs

    def record_main_step(self) -> None:
        """Count one main step independently of lane completion."""
        now = time.monotonic()
        if self._last_step_at is not None:
            step_time = now - self._last_step_at
            for state in self.jobs.values():
                if not state.settled:
                    state.decode_steps += 1
                    state.decode_time += step_time
        self._last_step_at = now if self.jobs else None

    def update(self, report: LaneReport | None) -> list[Request]:
        """Settle a group report and return aborted requests safe to free."""
        if not report:
            return []
        now = time.monotonic()
        if report.failed:
            if self._stopping:
                # The engine is already stopping on an earlier failure (these
                # come from draining the outputs in flight): only log them.
                logger.error(
                    "Prefill lane jobs %s also failed while the engine stops.",
                    sorted(report.failed),
                )
                return []
            self._stopping = True
            self._fail(report.failed)
        metrics = self.store_metrics
        if report.replica_write_hashes is not None and metrics is not None:
            metrics.counters["host_kv_replica_dropped"] += report.replica_write_dropped
        to_free = []
        for job_id in sorted(report.finished):
            state = self.jobs[job_id]
            state.settled = True
            state.settled_at = now
            if report.replica_write_hashes is not None:
                self._settle_replica_writes(
                    state, report.replica_write_hashes.pop(job_id)
                )
            if self.host_pool is not None and state.resume is None:
                # Every rank's lane is done with the job's hot slots.
                self.host_pool.return_lane(job_id)
            self._log_settled(state)
            if state.aborted:
                del self.jobs[job_id]
                to_free.append(state.request)
        return to_free

    def _settle_replica_writes(
        self, state: _LaneJobState, hashes: ReplicaWriteHashes
    ) -> None:
        metrics = self.store_metrics
        if state.aborted:
            if metrics is not None:
                metrics.counters["host_kv_replica_unpaired"] += sum(
                    len(writes) for rows in hashes.values() for writes in rows.values()
                )
            return
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
            _log_replica_write_differences,
        )

        _log_replica_write_differences(hashes, metrics, job_id=state.job.job_id)

    def settled(self, request: Request) -> bool:
        """Whether every rank has reported the job of a request waiting for
        the lane: it holds its KV and can go back to the main path."""
        job_id = self.job_of_request.get(request.request_id)
        return job_id is not None and self.jobs[job_id].settled

    def promote(
        self, request: Request, kv_cache_manager: KVCacheManager
    ) -> RequestStatus | None:
        """Return a request whose job every rank has reported to the main
        path: the status it resumes with. None while the job is still
        running."""
        from vllm.v1.request import RequestStatus

        state = self.jobs[self.job_of_request[request.request_id]]
        if not state.settled:
            return None
        del self.jobs[state.job.job_id]
        del self.job_of_request[request.request_id]
        if state.resume is None:
            kv_cache_manager.cache_blocks(request, state.job.end)
            request.num_computed_tokens = state.job.end
            if state.job.end < self.lane_end(request) or self._one_more_page(
                request, state.job.end
            ):
                self.returned.add(request.request_id)
            if self.host_pool is not None:
                # Every rank wrote the job's pages: other requests hit them
                # locally now; the main path seals them when it runs this one.
                pending = self.host_pool.pending_seals.get(request.request_id, {})
                for hid, _, _ in pending:
                    self.host_pool.tail_ready(hid)
        return state.resume or RequestStatus.WAITING

    def abort(self, request: Request) -> bool:
        """Drop an aborted request's job. True when its blocks must wait for
        the ranks' reports."""
        job_id = self.job_of_request.pop(request.request_id)
        state = self.jobs[job_id]
        self.stats.aborted += 1
        if not state.settled:
            state.aborted = True
            return True
        del self.jobs[job_id]
        return False

    def _fail(self, job_ids: set[int]) -> NoReturn:
        """A lane job failed on at least one rank: stop the engine. The
        exception ends EngineCore, whose shutdown stops every worker, so no
        rank is left waiting in a collective."""
        stats = self.stats
        stats.failed += len(job_ids)
        jobs = "; ".join(
            f"job {job_id} (request {state.request.request_id}, lane tokens "
            f"[{state.start}, {state.job.end}) of {state.request.num_prompt_tokens} "
            "prompt tokens)"
            for job_id in sorted(job_ids)
            for state in (self.jobs[job_id],)
        )
        raise RuntimeError(
            f"Prefill lane job failed: {jobs}. The worker logs have the rank, "
            "chunk and SM tier (ERROR 'Prefill lane job N ... failed on rank "
            "R at ...') and the traceback (ERROR 'Lane prefill_lane: job N "
            "failed'). This is a bug in the prefill lane or a configuration "
            "it does not handle: please report an issue with this log. To "
            "serve without the lane meanwhile, start with --prefill-lane-config "
            f"'{{\"enabled\": false}}'. Lane jobs: {stats.jobs} issued, "
            f"{stats.finished} finished, {stats.failed} failed, {stats.aborted} "
            "aborted."
        )

    def _log_settled(self, state: _LaneJobState) -> None:
        stats = self.stats
        num_tokens = state.job.end - state.start
        duration = state.settled_at - state.issued_at
        step_ms = (
            state.decode_time / state.decode_steps * 1000 if state.decode_steps else 0
        )
        stats.finished += 1
        stats.lane_time += duration
        if state.aborted:
            # The ranks finished using the job's blocks, but may have
            # written only part of the span. Do not credit all its tokens.
            logger.info(
                "Prefill lane job %d: aborted, all ranks reported %.2f s after issue.",
                state.job.job_id,
                duration,
            )
            return
        stats.lane_tokens += num_tokens
        logger.info(
            "Prefill lane job %d: %d tokens in %.2f s (%.0f tok/s); "
            "%d main-path steps meanwhile, %.1f ms/step. Totals: jobs=%d "
            "finished=%d failed=%d aborted=%d; long prompts on the main path: %s.",
            state.job.job_id,
            num_tokens,
            duration,
            num_tokens / duration if duration > 0 else 0.0,
            state.decode_steps,
            step_ms,
            stats.jobs,
            stats.finished,
            stats.failed,
            stats.aborted,
            ", ".join(f"{k} {v}" for k, v in sorted(stats.main_path.items())) or "none",
        )


class LaneReportAggregator:
    """Merge rank reports for direct delivery or an ordered main output.

    A job is reported to the scheduler as finished once every rank has
    reported it, and as failed as soon as one rank has: that stops the engine,
    and the other ranks may never report it. Reports that arrive with an
    output the scheduler does not get are kept for the next one.
    """

    def __init__(self, world_size: int):
        self.world_size = world_size
        self._remaining: dict[int, int] = {}
        self._ready = LaneReport()
        # At most the scheduler's in-flight jobs, moved into _ready upon
        # the last rank's report and consumed at scheduler settlement.
        self._hashes: dict[int, ReplicaWriteHashes] | None = None

    def aggregate(
        self, outputs: list[ModelRunnerOutput | None], output_rank: int = 0
    ) -> ModelRunnerOutput | None:
        for output in outputs:
            if output is not None and output.lane_report:
                self.add(output.lane_report)
        output = outputs[output_rank]
        if output is not None:
            output.lane_report = self.take_ready()
        return output

    def add(self, report: LaneReport) -> None:
        """Collect one rank without waiting for a main output."""
        if report.replica_write_hashes is not None:
            if self._hashes is None:
                self._hashes = {}
            for job_id, hashes in report.replica_write_hashes.items():
                self._hashes.setdefault(job_id, {}).update(hashes)
            self._ready.replica_write_dropped += report.replica_write_dropped
        self._ready.failed.update(report.failed)
        for job_id in report.finished:
            self._finish(job_id)

    def take_ready(self) -> LaneReport | None:
        if not self._ready:
            return None
        report, self._ready = self._ready, LaneReport()
        return report

    def _finish(self, job_id: int) -> None:
        # Each rank has a single consumer, either its pipe or the main output.
        remaining = self._remaining.get(job_id, self.world_size) - 1
        if remaining:
            self._remaining[job_id] = remaining
            return
        self._remaining.pop(job_id, None)
        if self._hashes is not None:
            if self._ready.replica_write_hashes is None:
                self._ready.replica_write_hashes = {}
            self._ready.replica_write_hashes[job_id] = self._hashes.pop(job_id)
        self._ready.finished.add(job_id)
