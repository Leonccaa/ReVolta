# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
TieringOffloadingManager: Multi-tier KV cache offloading orchestrator.

This manager coordinates between a CPU primary tier (with direct GPU access)
and zero or more secondary tiers (Storage, Network, etc.) to provide
hierarchical KV cache offloading.

Key Design Principles:
1. Always offload to all tiers — When a block is stored to the primary tier,
   it is cascaded to ALL secondary tiers
2. Primary tier is the gateway — Secondary tiers cannot access GPU memory
   directly; all data flows through the CPU primary tier
3. Staged promotion — Blocks in secondary tiers must be promoted to the
   primary tier before GPU can access them
4. Transparent retry mechanism — Return None from lookup() to signal
   "data is being promoted, try later"
5. ref_cnt as eviction protection — primary.prepare_read() increments ref_cnt,
   protecting blocks from eviction until complete_read() is called
"""

import time
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import numpy as np

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    LoadStoreSpec,
    OffloadingEvent,
    OffloadingManager,
    OffloadKey,
    OffloadPolicy,
    PrepareStoreOutput,
    ReqContext,
    RequestOffloadingContext,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.manager import (
    CPUOffloadingManager,
    GroupedCPUOffloadingManager,
    ssd_snapshot,
)
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.tiering.base import (
    JobId,
    JobMetadata,
    SecondaryTierManager,
)
from vllm.v1.kv_offload.tiering.delayed_write import DelayedWriteQueue, WriteVolume

logger = init_logger(__name__)


@dataclass
class PendingPromotion:
    """Accumulator for blocks awaiting submit_load() for one (tier, request)."""

    req_context: ReqContext
    keys: list[OffloadKey] = field(default_factory=list)
    block_ids: list[int] = field(default_factory=list)


class CPUPrimaryTierOffloadingManager(CPUOffloadingManager):
    """CPUOffloadingManager with a primary/secondary transfer interface.

    The inherited prepare_store/complete_store/prepare_load/complete_load are the
    GPU-facing OffloadingManager interface. These aliases expose the same operations
    from the secondary tier perspective, where read/write refers to secondary
    accessing primary. This avoids confusion when reading TieringOffloadingManager
    code (e.g. calling prepare_load inside a cascade/store path would be misleading).
    """

    def __init__(
        self,
        num_blocks: int,
        mmap_region: SharedOffloadRegion,
        cache_policy: str = "lru",
        enable_events: bool = False,
    ):
        super().__init__(
            num_blocks=num_blocks,
            cache_policy=cache_policy,  # type: ignore[arg-type]
            enable_events=enable_events,
        )
        self._mmap_region = mmap_region
        # read/write is for CPU<->secondary transfers,
        # load/store is for CPU<->GPU transfers.
        # These aliases avoid calling prepare_load inside a store path.
        self.prepare_read = self.prepare_load
        self.complete_read = self.complete_load
        self.prepare_write = self.prepare_store
        self.complete_write = self.complete_store

        self._kv_memoryview = mmap_region.create_kv_memoryview()

    def get_kv_memoryview(self) -> memoryview:
        """Return the memoryview over the primary tier's KV cache buffer.

        The view has shape (num_blocks, row_stride_bytes) and is backed by the
        SharedOffloadRegion mmap.  Secondary tiers address block *b* as
        ``view[b]``.
        """
        return self._kv_memoryview

    def pool_bytes(self) -> tuple[int, int]:
        """(capacity, in-use) bytes of the CPU pool across all workers."""
        row = self._mmap_region._row_stride
        used = self._num_blocks - self._get_num_free_blocks()
        return self._num_blocks * row, used * row

    def shutdown(self) -> None:
        super().shutdown()
        self._kv_memoryview.release()
        self._mmap_region.cleanup()


class TieringOffloadingManager(OffloadingManager):
    """
    Orchestrates multi-tier KV cache offloading.

    This manager coordinates between a CPU primary tier (with direct GPU access)
    and zero or more secondary tiers (Storage, Network, etc.) to provide
    hierarchical KV cache offloading.

    Key internal state:
      - Minimal state tracking; relies on secondary tiers to report completion
        via get_finished_jobs()
      - Secondary tiers return JobResult objects containing all necessary
        information
      - job_id_counter: monotonically increasing counter for job IDs
    """

    def __init__(
        self,
        primary_tier: CPUPrimaryTierOffloadingManager,
        secondary_tiers: list[SecondaryTierManager] | None = None,
        enable_events: bool = False,
    ):
        """
        Initialize the TieringOffloadingManager.

        Args:
            primary_tier: The primary tier manager (CPU-based).
            secondary_tiers: List of secondary tier managers (e.g., Storage,
                            Network). Can be None or empty list.
            enable_events: Whether to track offloading events
        """
        self.primary_tier: CPUPrimaryTierOffloadingManager = primary_tier
        self.secondary_tiers = secondary_tiers or []

        self._job_id_counter: int = 0
        self.events: list[OffloadingEvent] | None = [] if enable_events else None

        # Job tracking: maps job_id to metadata for all in-flight transfers.
        # JobMetadata.is_promotion distinguishes direction:
        #   True:  secondary → primary (promotion)
        #   False: primary → secondary (cascade)
        self._transfer_jobs: dict[JobId, JobMetadata] = {}

        # Pending promotion requests accumulated during lookup() calls; flushed
        # as one batched submit_load() per (tier, request) in take_events().
        # Outer key: tier. Inner key: req_context.req_id — the same ReqContext
        # object is reused for all block lookups of a given request per engine step.
        self._pending_load_submissions: dict[
            SecondaryTierManager, dict[str, PendingPromotion]
        ] = {}

        # Primary-tier blocks that lookup() reported ready to a request in the
        # current step. The request has not pinned them yet (prepare_load()
        # comes after its lookup), so a promotion for the same request must
        # not evict them. Keyed by req_context.req_id; reset in take_events().
        self._lookup_ready_keys: defaultdict[str, set[OffloadKey]] = defaultdict(set)

        # Gate for once-per-step execution of _maybe_process_finished_jobs().
        # Reset at the end of each step in take_events().
        self._processed_jobs_this_step: bool = False

        # Per-request set of secondary tiers that requested REQUEST_LEVEL
        # policy. Populated in on_new_request(),
        # cleaned up in on_request_finished().
        self._request_level_tiers: defaultdict[str, set[SecondaryTierManager]] = (
            defaultdict(set)
        )

        # Delayed write-through (see tiering/delayed_write.py): tiers that
        # return a delayed_write_config() get a queue; others keep the
        # immediate cascade unchanged.
        self._delayed: dict[SecondaryTierManager, DelayedWriteQueue] = {}
        # Drop superseded-but-protected request states from the queues (the
        # scheduler calls drop_pending_secondary_writes on request finish).
        self.state_latest_only: bool = False
        for tier in self.secondary_tiers:
            config_fn = getattr(tier, "delayed_write_config", None)
            config = config_fn() if callable(config_fn) else None
            if config is None:
                continue
            volume = None
            if config.get("volume_path"):
                volume = WriteVolume.shared(
                    config["volume_path"], config["warn_bytes_24h"]
                )
            self._delayed[tier] = DelayedWriteQueue(
                delay_s=float(config["delay_s"]),
                page_bytes=int(config["page_bytes"]),
                volume=volume,
            )
            logger.info(
                "%s: delayed write-through %.0f s (CPU rows are not pinned while "
                "waiting), 24 h write warning at %d bytes, state latest only: %s",
                tier.tier_type,
                float(config["delay_s"]),
                config.get("warn_bytes_24h", 0),
                bool(config.get("state_latest_only")),
            )
            self._delayed[tier].latest_only = bool(config.get("state_latest_only"))
            self.state_latest_only |= self._delayed[tier].latest_only
        self._delayed_logged_at: float = time.monotonic()

    def _next_job_id(self) -> JobId:
        """Generate a unique job ID for async transfer tracking."""
        job_id = self._job_id_counter
        self._job_id_counter += 1
        return job_id

    def _maybe_process_finished_jobs(self):
        """
        Poll secondary tiers for completed jobs (at most once per step).

        Guarded by _processed_jobs_this_step: the first call in an engine step
        does the actual polling; subsequent calls are no-ops. The flag is reset
        in take_events() at the end of each step.
        """
        if self._processed_jobs_this_step:
            return
        self._processed_jobs_this_step = True
        self._process_finished_jobs()

    def _process_finished_jobs(self):
        """
        Unconditionally poll all secondary tiers for completed jobs.

        This method:
        1. Calls get_finished_jobs() on each secondary tier
        2. For completed stores (primary→secondary): calls primary.complete_read()
           to decrement ref_cnt
        3. For completed loads (secondary→primary): calls primary.complete_write()
           to make blocks available
        """
        for i, tier in enumerate(self.secondary_tiers):
            for completed_job in tier.get_finished_jobs():
                job_id = completed_job.job_id
                job_metadata = self._transfer_jobs.pop(job_id, None)
                assert job_metadata is not None, (
                    f"Finished job_id {job_id} from tier #{i}"
                    f" ({tier.tier_type}) not in _transfer_jobs"
                )

                if job_metadata.is_promotion:
                    # secondary→primary transfer (promotion) completed.
                    # Make blocks available in primary tier.
                    self.primary_tier.complete_write(
                        job_metadata.keys,
                        job_metadata.req_context,
                        completed_job.success,
                    )
                else:
                    # primary→secondary transfer completed.
                    # Decrement ref_cnt on primary blocks.
                    self.primary_tier.complete_read(
                        job_metadata.keys, job_metadata.req_context
                    )

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> bool | None:
        """
        Check whether a single block is offloaded and ready.

        Algorithm:
            1. Process any completed async jobs first.
            2. Query primary tier — short-circuit on hit or in-flight.
            3. On primary miss, query secondary tiers — stop on first
               hit and initiate promotion.

        Args:
            key: Block hash to look up.
            req_context: Per-request context.

        Returns:
            True  — block is ready in the primary tier.
            None  — block found but not yet ready (primary in-flight,
                    promotion started, or a secondary tier is busy).
            False — block not found in any tier, or the primary tier cannot
                    accept a promotion without evicting a block this request
                    already found ready in the current step.
        """
        self._maybe_process_finished_jobs()

        primary_hit = self.primary_tier.lookup(key, req_context)
        if primary_hit is True:
            self._lookup_ready_keys[req_context.req_id].add(key)
            return True
        if primary_hit is None:
            return None

        any_none = False
        for tier in self.secondary_tiers:
            result = tier.lookup(key, req_context)
            if result is True:
                if not self._initiate_promotion(tier, key, req_context):
                    return False  # primary full, block unavailable
                return None  # promotion started, retry later
            if result is None:
                any_none = True

        if any_none:
            return None
        return False

    def _initiate_promotion(
        self,
        tier: SecondaryTierManager,
        key: OffloadKey,
        req_context: ReqContext,
    ) -> bool:
        """
        Queue a block for promotion from a secondary tier to the primary tier.

        Allocates space in the primary tier immediately (sets ref_cnt=-1 so
        subsequent lookups within the same step see the slot as in-flight),
        then defers the actual submit_load() call to _flush_pending_promotions()
        so all blocks queued during one engine step are submitted as a single
        batched job.

        Args:
            tier: The secondary tier to promote from
            key: Block to promote
            req_context: Per-request context forwarded to primary.prepare_write().

        Returns:
            True if promotion was initiated, False if the primary tier has no
            slot for it.
        """
        # Allocate space in primary tier for promoted block.
        # Must happen immediately so primary.lookup() returns None (in-flight)
        # for this key on any subsequent lookup() call within the same step,
        # preventing duplicate promotion attempts.
        #
        # The blocks this request already found ready are part of the same
        # hit. Evicting one to make room would undo the lookup that asked for
        # this block: the request would defer, look up again, promote the
        # evicted block back and evict another one, without ever finishing.
        primary_write_result = self.primary_tier.prepare_write(
            [key],
            req_context,
            protected=self._lookup_ready_keys.get(req_context.req_id, ()),
        )

        if primary_write_result is None:
            # No slot can be freed; caller should treat the block as
            # unavailable rather than retrying indefinitely.
            return False

        store_spec = primary_write_result.store_spec
        assert isinstance(store_spec, CPULoadStoreSpec)
        # Defer submit_load to take_events(). Group by (tier, request) so each
        # request's blocks are submitted as one batched job per tier.
        tier_pending = self._pending_load_submissions.setdefault(tier, {})
        ctx_id = req_context.req_id
        if ctx_id not in tier_pending:
            tier_pending[ctx_id] = PendingPromotion(
                keys=[], block_ids=[], req_context=req_context
            )
        entry = tier_pending[ctx_id]
        entry.keys.extend(primary_write_result.keys_to_store)
        entry.block_ids.extend(store_spec.block_ids)
        return True

    def _flush_pending_promotions(self) -> None:
        """Submit one batched submit_load() per (tier, request).

        Called from take_events() at the end of each engine step, flushing
        all promotion requests deferred during lookup().
        """
        if not self._pending_load_submissions:
            return

        for tier, pending_by_ctx in self._pending_load_submissions.items():
            for entry in pending_by_ctx.values():
                job_id = self._next_job_id()
                job_metadata = JobMetadata(
                    job_id=job_id,
                    keys=entry.keys,
                    block_ids=np.array(entry.block_ids, dtype=np.int64),
                    is_promotion=True,
                    req_context=entry.req_context,
                )
                self._transfer_jobs[job_id] = job_metadata
                tier.submit_load(job_metadata)

        self._pending_load_submissions.clear()

    def cancel_pending_promotions(self, req_context: ReqContext) -> None:
        """Drop the unsubmitted promotions queued for ``req_context`` this step.

        Called when the request's lookup ends in a miss after some of its
        blocks were already queued for promotion. Without it those blocks hold
        primary-tier slots until take_events() reads them from the secondary
        tier, for a hit that no longer exists.
        """
        ctx_id = req_context.req_id
        self._lookup_ready_keys.pop(ctx_id, None)
        for pending_by_ctx in self._pending_load_submissions.values():
            entry = pending_by_ctx.pop(ctx_id, None)
            if entry is not None:
                self.primary_tier.complete_write(entry.keys, entry.req_context, False)

    def prepare_load(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> LoadStoreSpec:
        """
        Prepare blocks to be loaded from primary tier to GPU.

        CRITICAL: This method calls _maybe_process_finished_jobs() FIRST to ensure
        that any completed promotions have been finalized and blocks are ready.

        This increments ref_cnt on the blocks in the primary tier, protecting
        them from eviction during the transfer.

        Args:
            keys: Blocks to prepare for loading.
            req_context: Per-request context.

        Returns:
            LoadStoreSpec for reading from primary tier.
        """
        # Process completed promotions to ensure blocks are ready
        self._maybe_process_finished_jobs()

        return self.primary_tier.prepare_load(keys, req_context)

    def touch(self, keys: Collection[OffloadKey], req_context: ReqContext):
        """
        Mark blocks as recently used in all tiers.

        Args:
            keys: Blocks to mark as recently used.
            req_context: Per-request context.
        """
        self.primary_tier.touch(keys, req_context)
        for tier in self.secondary_tiers:
            tier.touch(keys, req_context)

    def demote(self, keys: Collection[OffloadKey], req_context: ReqContext):
        """Demote in the CPU tier; secondary tiers keep their own policy."""
        self.primary_tier.demote(keys, req_context)

    def complete_load(self, keys: Collection[OffloadKey], req_context: ReqContext):
        """
        Mark blocks as done loading from primary tier to GPU.

        This decrements ref_cnt on the blocks in the primary tier, allowing
        them to be evicted again.

        Args:
            keys: Blocks that finished loading.
            req_context: Per-request context.
        """
        self.primary_tier.complete_load(keys, req_context)

    def prepare_store(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> PrepareStoreOutput | None:
        """
        Prepare blocks to be stored from GPU to primary tier.

        CRITICAL: This method calls _maybe_process_finished_jobs() FIRST to ensure
        that any completed async transfers have their ref_cnt decremented
        before the primary tier makes eviction decisions.

        For request-level tiers, blocks already present in the primary tier
        are immediately cascaded via submit_store().

        Args:
            keys: Blocks to prepare for storing.
            req_context: Per-request context.

        Returns:
            PrepareStoreOutput describing where to store blocks and what was
            evicted, or None if store cannot proceed.
        """
        # Step 1: Poll for completed async jobs FIRST
        # This decrements ref_cnt on primary blocks that have been
        # successfully transferred to secondary tiers.
        self._maybe_process_finished_jobs()

        # Step 2: Store to primary tier (new blocks only).
        # Cascading of these newly-stored blocks to ALL secondary tiers
        # happens later in complete_store(), after the GPU→Primary transfer
        # completes.
        primary_result = self.primary_tier.prepare_store(keys, req_context)

        if primary_result is None:
            return None

        # Step 3: For request-level tiers, cascade blocks already in primary
        request_level_tiers = self._request_level_tiers.get(req_context.req_id)
        if request_level_tiers is not None:
            keys_to_store_set = set(primary_result.keys_to_store)
            keys_already_in_primary = tuple(
                k for k in keys if k not in keys_to_store_set
            )
            if keys_already_in_primary:
                self._cascade_existing_blocks_to_request_level_tiers(
                    keys_already_in_primary, req_context, request_level_tiers
                )

        return primary_result

    def _cascade_existing_blocks_to_request_level_tiers(
        self,
        keys: Sequence[OffloadKey],
        req_context: ReqContext,
        request_level_tiers: set[SecondaryTierManager],
    ) -> None:
        """
        For tiers that requested request-level policy, submit_store() for
        blocks that are already present in the primary tier.
        """
        # Filter out keys that are not ready in primary (e.g. in-flight)
        ready_keys = tuple(
            k for k in keys if self.primary_tier.lookup(k, req_context) is True
        )
        if not ready_keys:
            return

        for tier in request_level_tiers:
            primary_blocks_spec = self.primary_tier.prepare_read(
                ready_keys, req_context
            )

            job_id = self._next_job_id()
            assert isinstance(primary_blocks_spec, CPULoadStoreSpec)
            job_metadata = JobMetadata(
                job_id=job_id,
                keys=ready_keys,
                block_ids=primary_blocks_spec.block_ids,
                is_promotion=False,
                req_context=req_context,
            )
            self._transfer_jobs[job_id] = job_metadata
            tier.submit_store(job_metadata)

    def complete_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        success: bool = True,
    ):
        """
        Mark blocks as done storing from GPU to primary tier.

        This is where secondary tier cascading happens — after blocks are
        confirmed to be in the primary tier, they are cascaded to ALL
        secondary tiers.

        For each secondary tier:
        1. Call primary.prepare_read() to get LoadStoreSpec AND increment
           ref_cnt (protecting blocks during async transfer)
        2. Call tier.submit_store() to start async transfer: primary→secondary
        3. Track the job in _store_jobs dictionary

        Args:
            keys: Blocks that finished storing.
            success: Whether the GPU→primary transfer succeeded.
            req_context: Per-request context forwarded to primary.prepare_read().
        """
        # Step 1: Complete store in primary tier (makes blocks loadable)
        self.primary_tier.complete_store(keys, req_context, success)

        if not success:
            # If GPU→Primary transfer failed, don't cascade to secondary tiers
            return

        # Step 2: Cascade to ALL secondary tiers
        # For each secondary tier, call primary.prepare_read() to get the
        # LoadStoreSpec AND to increment ref_cnt (protecting blocks from
        # eviction during the async transfer). One prepare_read() call per
        # secondary tier.
        for tier in self.secondary_tiers:
            queue = self._delayed.get(tier)
            if queue is not None:
                # Delayed: remember the keys only. The CPU blocks are not
                # pinned, so the CPU policy may evict them meanwhile.
                queue.enqueue(keys, req_context)
                continue
            self._submit_cascade(tier, keys, req_context)

        # Note: The async transfers are now in flight. Their completion is
        # tracked via get_finished_jobs() / _maybe_process_finished_jobs().

    def _submit_cascade(
        self,
        tier: SecondaryTierManager,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        """primary.prepare_read() (pins the CPU blocks) + tier.submit_store()."""
        primary_blocks_spec = self.primary_tier.prepare_read(keys, req_context)

        # Submit async store job: primary→secondary
        job_id = self._next_job_id()

        # Track this store job
        assert isinstance(primary_blocks_spec, CPULoadStoreSpec)
        job_metadata = JobMetadata(
            job_id=job_id,
            keys=keys,
            block_ids=primary_blocks_spec.block_ids,
            is_promotion=False,
            req_context=req_context,
        )
        self._transfer_jobs[job_id] = job_metadata

        tier.submit_store(job_metadata)

    def _write_delayed(self, tier: SecondaryTierManager, batches) -> None:
        """Write the still-live keys of due batches (one job per batch, the
        original prefix-chain order kept). Block IDs are resolved again by key
        in prepare_read(): a CPU slot reused meanwhile is never written under
        the old key."""
        queue = self._delayed[tier]
        for batch in batches:
            live = queue.select(
                batch, self.primary_tier.is_ready_resident, self.primary_tier.is_demoted
            )
            if not live:
                continue
            queue.account(live)
            self._submit_cascade(tier, live, batch.req_context)

    def flush_delayed_writes(self) -> None:
        """Write every due batch (called once per engine step)."""
        for tier, queue in self._delayed.items():
            due = queue.take_due()
            if due:
                self._write_delayed(tier, due)
        now = time.monotonic()
        if self._delayed and now - self._delayed_logged_at >= 60:
            self._delayed_logged_at = now
            for tier, queue in self._delayed.items():
                logger.info("Delayed writes (%s): %s", tier.tier_type, queue.summary())
                read_stats = getattr(tier, "get_revolta_stats", None)
                if read_stats is not None:
                    stats = read_stats()
                    loaded = stats["pages_verified"]
                    logger.info(
                        "SSD tier stats (%s): verified_load_pages=%d "
                        "verified_load_bytes=%d stats=%s",
                        tier.tier_type,
                        loaded,
                        loaded * int(getattr(tier, "_block_size", 0)),
                        stats,
                    )

    def has_pending_delayed_writes(self) -> bool:
        """Delayed rows queued, or cascades to secondary tiers still in flight
        (their CPU pins are released when the completion is polled)."""
        if not self._delayed:
            return False
        return any(q.depth for q in self._delayed.values()) or any(
            not job.is_promotion for job in self._transfer_jobs.values()
        )

    def delayed_write_step(self) -> None:
        """Idle-engine service on the scheduler thread (no engine step runs)."""
        self._process_finished_jobs()
        self.flush_delayed_writes()

    def drop_pending_secondary_writes(self, keys: Collection[OffloadKey]) -> int:
        """Do not write these pending keys to tiers with state_latest_only."""
        return sum(
            queue.drop(keys, "latest")
            for queue in self._delayed.values()
            if queue.latest_only
        )

    def tier_snapshot(self) -> dict[str, int]:
        capacity, used = self.primary_tier.pool_bytes()
        # An ungrouped CPU row holds every KV group, so it is not split by kind.
        return {
            "region_bytes": capacity,
            "allocated_main_bytes": used,
            "allocated_state_bytes": 0,
            "allocated_draft_bytes": 0,
            **ssd_snapshot(self.ssd_caches()),
            **{
                f"revolta_fs_enabled_{name}": int(reason is None)
                for name, reason in self.revolta_fs_disabled().items()
            },
        }

    def revolta_fs_disabled(self) -> dict[str, str | None]:
        """Disable reason (None while enabled) per revolta_fs tier, named by
        its secondary tier config position."""
        tiers: Sequence[Any] = self.secondary_tiers
        return {
            f"tier{i}": tier.disabled_reason
            for i, tier in enumerate(tiers)
            if tier.tier_type == "revolta_fs"
        }

    def ssd_caches(self) -> list:
        return [
            cache
            for tier in self.secondary_tiers
            if (cache := getattr(tier, "_cache", None)) is not None
        ]

    def delayed_write_stats(self) -> dict[str, dict[str, int]]:
        return {tier.tier_type: q.summary() for tier, q in self._delayed.items()}

    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        """
        Query each secondary tier for its offload policy preference.

        Returns REQUEST_LEVEL if ANY secondary tier wants request-level.
        Only stores REQUEST_LEVEL tier decisions for use in prepare_store.
        """
        for tier in self.secondary_tiers:
            tier_ctx = tier.on_new_request(req_context)
            if tier_ctx.policy == OffloadPolicy.REQUEST_LEVEL:
                self._request_level_tiers[req_context.req_id].add(tier)

        policy = (
            OffloadPolicy.REQUEST_LEVEL
            if req_context.req_id in self._request_level_tiers
            else OffloadPolicy.BLOCK_LEVEL
        )
        return RequestOffloadingContext(policy=policy)

    def on_request_finished(self, req_context: ReqContext) -> None:
        self.primary_tier.on_request_finished(req_context)
        for tier in self.secondary_tiers:
            tier.on_request_finished(req_context)
        self._request_level_tiers.pop(req_context.req_id, None)

    def take_events(self) -> Iterable[OffloadingEvent]:
        """
        End-of-step hook: flush deferred work, yield events, reset per-step state.

        Called once per engine step from Scheduler.update_from_output() →
        connector.take_events(). Ensures _maybe_process_finished_jobs() has run
        at least once this step, flushes pending promotions, yields collected
        events, and resets the per-step flag.

        Yields:
            New OffloadingEvents collected since the last call.
        """
        # TODO: Move _flush_pending_promotions() to a dedicated end_of_batch()
        # hook once one exists. For now, take_events() serves as the flush
        # point under the assumption that it is called at the end of each
        # engine step (Scheduler.update_from_output() → connector.take_events()).
        # When the dedicated hook is added, update tests that rely on
        # take_events() to signal end of step.

        self._maybe_process_finished_jobs()

        self._flush_pending_promotions()

        self.flush_delayed_writes()

        # Reset the per-step gate so next step's first call does real work.
        self._processed_jobs_this_step = False
        self._lookup_ready_keys.clear()

        if self.events is not None:
            yield from self.events
            self.events.clear()

        yield from self.primary_tier.take_events()

    def set_shutdown_deadline(self, deadline: float) -> None:
        """Share the absolute host KV deadline with every secondary tier."""
        self._shutdown_deadline = deadline

    def shutdown(self) -> None:
        """Shutdown all tiers and release resources."""
        deadline = getattr(self, "_shutdown_deadline", None)

        def bounded(callback, phase):
            if deadline is None:
                return callback()
            from vllm.v1.kv_offload.host.shutdown import wait_until

            return wait_until(callback, deadline, phase)

        # Pending delayed writes that are still live are submitted now, the
        # newest first; the tier's own bounded drain (drain_timeout_s) writes
        # what it can and drops the rest, so this never prolongs shutdown
        # beyond that bound.
        for tier, queue in self._delayed.items():
            pending = queue.take_all_newest_first()
            if pending and (deadline is None or time.monotonic() < deadline):
                before = queue.stats["written"]
                bounded(partial(self._write_delayed, tier, pending), "tiering-submit")
                logger.info(
                    "%s: submitted %d delayed rows at shutdown (bounded by the "
                    "tier's drain timeout)",
                    tier.tier_type,
                    queue.stats["written"] - before,
                )
            if queue.volume is not None:
                bounded(queue.volume.persist, "tiering-volume")
            logger.info("Delayed writes (%s): %s", tier.tier_type, queue.summary())
        for tier in self.secondary_tiers:
            if deadline is not None:
                tier.set_shutdown_deadline(deadline)
            bounded(tier.shutdown, "tiering-drain")
        # Do not release the primary view while any tier still owns IO.
        bounded(self.primary_tier.shutdown, "tiering-primary-close")


class TieringGroupedOffloadingManager(GroupedCPUOffloadingManager):
    """Grouped manager whose per-group pools are tiering managers."""

    def __init__(
        self,
        managers: Mapping[int, TieringOffloadingManager],
        state_groups: Collection[int],
    ):
        super().__init__(managers)
        self.tiers = managers
        self.state_groups = frozenset(state_groups)

    def tier_snapshot(self) -> dict[str, int]:
        """Store-state byte fields: per-kind CPU pool use and SSD tier use."""
        snapshot = {
            "region_bytes": 0,
            "allocated_main_bytes": 0,
            "allocated_state_bytes": 0,
            "allocated_draft_bytes": 0,
        }
        caches: dict[int, Any] = {}
        for group, manager in self.tiers.items():
            capacity, used = manager.primary_tier.pool_bytes()
            kind = "state" if group in self.state_groups else "main"
            snapshot["region_bytes"] += capacity
            snapshot[f"allocated_{kind}_bytes"] += used
            caches.update((id(c), c) for c in manager.ssd_caches())
        return {
            **snapshot,
            **ssd_snapshot(caches.values()),
            **{
                f"revolta_fs_enabled_{name}": int(reason is None)
                for name, reason in self.revolta_fs_disabled().items()
            },
        }

    def revolta_fs_disabled(self) -> dict[str, str | None]:
        """One entry per config position; a disabled group's reason wins."""
        reasons: dict[str, str | None] = {}
        for manager in self.tiers.values():
            for name, reason in manager.revolta_fs_disabled().items():
                if reasons.get(name) is None:
                    reasons[name] = reason
        return reasons
