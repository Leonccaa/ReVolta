# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import replace
from math import lcm
from typing import TYPE_CHECKING, NamedTuple

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashList,
    BlockHashListWithBlockSize,
    KVCacheBlock,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CrossAttentionManager,
    MambaManager,
    SingleTypeKVCacheManager,
    get_manager_for_kv_cache_spec,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    MambaSpec,
)
from vllm.v1.request import Request

if TYPE_CHECKING:
    from vllm.v1.core.long_context_kv import LongContextAdmissionLedger


class KVCacheCoordinator(ABC):
    """
    Coordinate the KV cache of different KV cache groups.
    """

    # Long-context mode only (see KVCacheManager): attributes allocations to
    # their KV cache group's domains. None leaves allocation unchanged.
    admission_ledger: "LongContextAdmissionLedger | None" = None
    # Separate block spaces (KVCacheConfig.block_segments): the pool of each
    # KV cache group. None: every group uses ``block_pool``. Class defaults
    # keep coordinators built without __init__ (tests) on the shared pool.
    _group_block_pools: "tuple[BlockPool, ...] | None" = None
    block_pools: "tuple[BlockPool, ...]" = ()
    # Truncate every full-attention spec group of a hybrid hit to the final
    # hit length, not only the first one (complete-prefix contract prefix regression).
    # Set with block segments.
    truncate_all_full_attention_hits: bool = False

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_in_flight_tokens: int,
        use_eagle: bool,
        enable_caching: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        pcp_world_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
    ):
        self.kv_cache_config = kv_cache_config
        self.max_model_len = max_model_len
        self.enable_caching = enable_caching
        self.retention_interval: int | None = None
        # Engine-level EAGLE/MTP rewind. ``Scheduler.use_eagle`` carries the same
        # flag (``SpeculativeConfig.use_eagle_kv_cache``): when it is on, the
        # scheduler ends the last prefill chunk one page below the deepest
        # aligned boundary, so that state is never produced at all.
        self.engine_use_eagle = use_eagle
        self.shared_prefix_boundary = 0
        self.admission_ledger = None
        from vllm.v1.core.history_block_pool import HistoryBlockPool

        def make_pool(index: int, num_blocks: int) -> BlockPool:
            host = bool(kv_cache_config.host_kv_layers) and (
                kv_cache_config.block_segments is None
                or index == kv_cache_config.block_segments.primary
            )
            pool_cls = HistoryBlockPool if host else BlockPool
            pool = pool_cls(
                num_gpu_blocks=num_blocks,
                enable_caching=enable_caching,
                hash_block_size=hash_block_size,
                enable_kv_cache_events=enable_kv_cache_events,
                metrics_collector=metrics_collector if host else None,
            )
            if isinstance(pool, HistoryBlockPool):
                from vllm.v1.kv_offload.host.region import host_region_layout

                layout = host_region_layout(kv_cache_config, "")
                group_id = next(
                    i
                    for i, group in enumerate(kv_cache_config.kv_cache_groups)
                    if set(kv_cache_config.host_kv_layers).intersection(
                        group.layer_names
                    )
                )
                pool.configure_host(
                    layout.num_pages,
                    layout.num_workers,
                    group_id,
                    half_rows=layout.replicas == 2,
                )
                plan = kv_cache_config.long_context_plan
                if plan is not None and plan.hot_slots_per_block:
                    pool.configure_elastic(
                        plan.hot_slots_per_block,
                        min_floor_slots=plan.hot_pool_min_groups,
                        hot_mode=plan.host_hot_mode,
                    )
            return pool

        segments = kv_cache_config.block_segments
        if segments is None:
            self.block_pool = (
                make_pool(0, kv_cache_config.num_blocks)
                if (kv_cache_config.host_kv_layers)
                else BlockPool(
                    num_gpu_blocks=kv_cache_config.num_blocks,
                    enable_caching=enable_caching,
                    hash_block_size=hash_block_size,
                    enable_kv_cache_events=enable_kv_cache_events,
                    metrics_collector=metrics_collector,
                )
            )
            self.block_pools = (self.block_pool,)
            self._group_block_pools = None
        else:
            # One pool per block space. Block IDs repeat across pools, so the
            # residency metrics (keyed by block ID) follow the primary pool.
            self.block_pools = tuple(
                make_pool(index, num_blocks)
                if kv_cache_config.host_kv_layers
                else BlockPool(
                    num_gpu_blocks=num_blocks,
                    enable_caching=enable_caching,
                    hash_block_size=hash_block_size,
                    enable_kv_cache_events=enable_kv_cache_events,
                    metrics_collector=metrics_collector
                    if index == segments.primary
                    else None,
                )
                for index, num_blocks in enumerate(segments.num_blocks)
            )
            self.block_pool = self.block_pools[segments.primary]
            self._group_block_pools = tuple(
                self.block_pools[segment] for segment in segments.group_segments
            )
            self.truncate_all_full_attention_hits = True

        # KV cache group indices that get the EAGLE last-block drop.
        self.eagle_group_ids: set[int] = {
            i for i, g in enumerate(kv_cache_config.kv_cache_groups) if g.is_eagle_group
        }
        # Conservatively fall back to flag all groups when no group is flagged.
        if use_eagle and not self.eagle_group_ids:
            self.eagle_group_ids = set(range(len(kv_cache_config.kv_cache_groups)))
        # Whether a replay of a prompt lands one checkpoint page below the
        # deepest aligned boundary its lookup can key. Default to the engine
        # rule so a coordinator that never configures sparse retention answers
        # exactly as before; ``configure_prefix_cache_retention`` replaces it
        # with the drop a page-granular cacheable group really takes, which a
        # drafter owning a sub-page cache (DFlash2) does not take.
        self.mamba_state_lookbehind = bool(self.eagle_group_ids)

        self.single_type_managers = tuple(
            get_manager_for_kv_cache_spec(
                kv_cache_spec=kv_cache_group.kv_cache_spec,
                max_in_flight_tokens=max_in_flight_tokens,
                max_model_len=max_model_len,
                block_pool=self.group_block_pool(i),
                enable_caching=enable_caching,
                kv_cache_group_id=i,
                dcp_world_size=dcp_world_size,
                pcp_world_size=pcp_world_size,
            )
            for i, kv_cache_group in enumerate(self.kv_cache_config.kv_cache_groups)
        )
        # vLLM #66881 HybridCheckpointManager: use the existing free hook.
        from vllm.v1.core.exact_end import ExactEndIndex

        self.exact_end = ExactEndIndex(self, hash_block_size)

    def group_block_pool(self, group_id: int) -> BlockPool:
        """The block pool that serves one KV cache group's block IDs."""
        pools = self._group_block_pools
        return self.block_pool if pools is None else pools[group_id]

    def configure_prefix_cache_retention(self, interval: int | None) -> None:
        """Validate after 1Cat has resolved the heterogeneous cache geometry."""
        self.retention_interval = interval
        if interval is None or not self.enable_caching:
            return
        mamba = [m for m in self.single_type_managers if isinstance(m, MambaManager)]
        if not mamba:
            if interval == 0:
                return
            raise ValueError(
                "prefix_cache_retention_interval requires a Mamba cache group "
                "in this backport"
            )
        alignment = getattr(self, "lcm_block_size", mamba[0].block_size)
        sparse_mamba = any(
            isinstance(m.kv_cache_spec, MambaSpec)
            and m.kv_cache_spec.mamba_cache_mode == "align"
            and m.block_size == alignment
            for m in mamba
        )
        # The lookbehind is only owed to a drop that costs a whole checkpoint
        # page, i.e. a drop taken by a cacheable group whose block size equals
        # the hit alignment. A drafter that owns a sub-page cache (DFlash2 flags
        # only its own group, and ``MambaManager.find_longest_cache_hit`` then
        # takes no drop at all) pops one of its own blocks and re-aligns inside
        # the page, so the deepest boundary a resend reaches stays
        # floor((num_tokens - 1) / alignment) * alignment. An engine that
        # rewinds ``last_cache_position`` keeps the rewind: it never produces
        # that state.
        page_granular_drop = self.engine_use_eagle or any(
            manager.kv_cache_group_id in self.eagle_group_ids
            and manager.block_size == alignment
            for manager in self.single_type_managers
            if manager.kv_cache_spec.prefix_cacheable
        )
        self.mamba_state_lookbehind = sparse_mamba and page_granular_drop
        # SWA must preserve the window at the checkpoint Mamba actually admits,
        # rather than the prompt's final (unrestorable) alignment boundary.
        for manager in self.single_type_managers:
            manager.mamba_replay_lookbehind = self.mamba_state_lookbehind
        # DFlash2's sub-page drafter takes no whole-state-page rewind.
        # Reuse the existing retention configuration rather than adding an API.
        sub_page_drafter = any(
            manager.kv_cache_group_id in self.eagle_group_ids
            and manager.block_size < alignment
            for manager in self.single_type_managers
        )
        for manager in mamba:
            manager.keep_decode_resume_state = (
                self.enable_caching
                and sparse_mamba
                and not page_granular_drop
                and sub_page_drafter
                and manager.mamba_cache_mode == "align"
                and manager.block_size == alignment
            )
        if interval < 0 or interval % alignment:
            raise ValueError(
                f"prefix_cache_retention_interval ({interval}) must be a non-negative "
                f"multiple of the resolved alignment ({alignment})"
            )

    def get_replay_boundaries(
        self, request: Request, alignment: int
    ) -> tuple[int, ...]:
        """Retain both identical resend and longer-sibling resume positions.

        Adapted from upstream #53945/#54713. Use the current request length so
        resumed output-token prefills follow 1Cat's existing scheduler behavior.
        Positions are aligned: the scheduler ends prefill chunks at them, and a
        raw ``num_tokens - 1`` would split every prompt one token before its end.
        """
        resend = (request.num_tokens - 1) // alignment * alignment
        extension = request.num_tokens // alignment * alignment
        if not self.eagle_group_ids:
            # At an exact boundary, retain the completed extension block now.
            # Once the cache horizon advances, the next decode token cannot
            # retroactively admit it. The preceding boundary serves a resend.
            return tuple(sorted({resend, extension}))
        rewound = {max(resend - alignment, 0), max(extension - alignment, 0)}
        lookbehind = getattr(self, "mamba_state_lookbehind", bool(self.eagle_group_ids))
        if not lookbehind:
            # Nothing rewinds this group's own lookup, so the unrewound
            # boundary is what a resend lands on and must be published. Keep
            # the rewound entry too: the scheduler already ends a chunk there,
            # so dropping it would move the last prefill stop and change the
            # recurrent chunk geometry (and its low bits) for no gain.
            return tuple(sorted(rewound | {resend, extension}))
        return tuple(sorted(rewound))

    def _cache_manager_blocks(
        self,
        manager: SingleTypeKVCacheManager,
        request: Request,
        num_tokens: int,
        alignment: int | None = None,
    ) -> None:
        if isinstance(manager, MambaManager):
            alignment = alignment or manager.block_size
            manager.cache_blocks(
                request,
                num_tokens,
                alignment_tokens=alignment,
                retention_interval=self.retention_interval,
                replay_boundaries=self.get_replay_boundaries(request, alignment),
            )
        else:
            manager.cache_blocks(request, num_tokens, alignment_tokens=alignment)

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
        num_encoder_tokens: int,
        total_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        num_external_computed_tokens: int = 0,
    ) -> int:
        """
        Get the number of blocks needed to be allocated for the request.

        Args:
            request_id: The request ID.
            num_tokens: The total number of tokens that need a slot (including
                tokens that are already allocated).
            new_computed_blocks: The new computed blocks just hitting the
                prefix caching.
            num_encoder_tokens: The number of encoder tokens for allocating
                blocks for cross-attention.
            total_computed_tokens: Include both local and external tokens.
            num_external_computed_tokens: Tokens supplied by the KV connector.
            num_tokens_main_model: The number of tokens for the main model (aka target
                model in spec decode). w/o spec decode, it is num_tokens;
                with spec decode, it is num_tokens - num_lookahead_tokens.
            apply_admission_cap: If True, apply the recycling-aware
                per-request admission cap (SWA / chunked-local). Set only by
                the full-sequence admission gate; per-step allocation must
                leave it False so the predictor matches `allocate_new_blocks`.

        Returns:
            The number of blocks to allocate.

        The shared-pool path also builds the per-group demand list. Disabling
        long-context admission preserves allocation decisions, with remaining
        CPU bookkeeping and observer/contract guards in the call path.
        """
        return sum(
            self.get_num_blocks_to_allocate_per_group(
                request_id,
                num_tokens,
                new_computed_blocks,
                num_encoder_tokens,
                total_computed_tokens,
                num_tokens_main_model,
                num_external_computed_tokens=num_external_computed_tokens,
                apply_admission_cap=apply_admission_cap,
            )
        )

    def get_num_blocks_to_allocate_per_group(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
        num_encoder_tokens: int,
        total_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        num_external_computed_tokens: int = 0,
    ) -> list[int]:
        """`get_num_blocks_to_allocate`, one count per KV cache group."""
        num_blocks_to_allocate: list[int] = []
        for i, manager in enumerate(self.single_type_managers):
            if isinstance(manager, CrossAttentionManager):
                # For cross-attention, we issue a single static allocation
                # of blocks based on the number of encoder input tokens.
                num_blocks_to_allocate.append(
                    manager.get_num_blocks_to_allocate(
                        request_id,
                        num_encoder_tokens,
                        [],
                        0,
                        num_encoder_tokens,
                        apply_admission_cap=apply_admission_cap,
                    )
                )
            else:
                num_blocks_to_allocate.append(
                    manager.get_num_blocks_to_allocate(
                        request_id,
                        num_tokens,
                        new_computed_blocks[i],
                        total_computed_tokens,
                        num_tokens_main_model,
                        num_external_computed_tokens=num_external_computed_tokens,
                        apply_admission_cap=apply_admission_cap,
                    )
                )
        return num_blocks_to_allocate

    def allocate_new_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
        *,
        later_main_pages: int = 0,
    ) -> None:
        """
        Add the new computed blocks to the request. Optionally allocate new
            blocks for external computed tokens (if any).

        Args:
            request_id: The request ID.
            new_computed_blocks: The new computed blocks just hitting the
                prefix cache.
            num_local_computed_tokens: The number of local computed tokens.
            num_external_computed_tokens: The number of external computed tokens.
            later_main_pages: Admitted host MAIN pages allocated after the receive.
        """
        # A running request is already tracked in num_cached_block and won't
        # have new prefix-cache hits, so this is a no-op for it.
        if any(
            request_id in manager.num_cached_block
            for manager in self.single_type_managers
        ):
            assert all(len(blocks) == 0 for blocks in new_computed_blocks)
            return

        # Two-phase allocation (vllm-project/vllm#33775): first touch every
        # group's local cache-hit blocks, then allocate external blocks for
        # every group. This ensures an earlier group's external
        # `get_new_blocks` cannot evict a later group's not-yet-touched
        # cache-hit blocks.
        ledger = self.admission_ledger
        for i, manager in enumerate(self.single_type_managers):
            if ledger is not None:
                ledger.enter_group(manager.kv_cache_group_id)
            manager.add_local_computed_blocks(
                request_id,
                new_computed_blocks[i],
                num_local_computed_tokens,
                num_external_computed_tokens,
            )
        if num_external_computed_tokens > 0:
            for manager in self.single_type_managers:
                if ledger is not None:
                    ledger.enter_group(manager.kv_cache_group_id)
                manager.allocate_external_computed_blocks(
                    request_id,
                    num_local_computed_tokens,
                    num_external_computed_tokens,
                    later_main_pages=later_main_pages,
                )
        if ledger is not None:
            ledger.enter_group(None)

    def allocate_new_blocks(
        self,
        request_id: str,
        num_tokens: int,
        num_tokens_main_model: int,
        num_encoder_tokens: int = 0,
    ) -> tuple[list[KVCacheBlock], ...]:
        """
        Allocate new blocks for the request to give it at least `num_tokens`
        token slots.

        Args:
            request_id: The request ID.
            num_tokens: The total number of tokens that need a slot (including
                tokens that are already allocated).
            num_tokens_main_model: The number of tokens for the main model (aka target
                model in spec decode). w/o spec decode, it is num_tokens;
                with spec decode, it is num_tokens - num_lookahead_tokens.
            num_encoder_tokens: The number of encoder tokens for allocating
                blocks for cross-attention.

        Returns:
            The new allocated blocks.
        """
        ledger = self.admission_ledger
        if ledger is not None:
            return self._allocate_new_blocks_in_scope(
                ledger,
                request_id,
                num_tokens,
                num_tokens_main_model,
                num_encoder_tokens,
            )
        return tuple(
            manager.allocate_new_blocks(
                request_id,
                num_encoder_tokens
                if isinstance(manager, CrossAttentionManager)
                else num_tokens,
                num_tokens_main_model,
            )
            for manager in self.single_type_managers
        )

    def _allocate_new_blocks_in_scope(
        self,
        ledger: "LongContextAdmissionLedger",
        request_id: str,
        num_tokens: int,
        num_tokens_main_model: int,
        num_encoder_tokens: int,
    ) -> tuple[list[KVCacheBlock], ...]:
        """`allocate_new_blocks`, attributing each group's blocks to it."""
        new_blocks: list[list[KVCacheBlock]] = []
        for manager in self.single_type_managers:
            ledger.enter_group(manager.kv_cache_group_id)
            new_blocks.append(
                manager.allocate_new_blocks(
                    request_id,
                    num_encoder_tokens
                    if isinstance(manager, CrossAttentionManager)
                    else num_tokens,
                    num_tokens_main_model,
                )
            )
        ledger.enter_group(None)
        return tuple(new_blocks)

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        """
        Cache the blocks for the request.

        Args:
            request: The request.
            num_computed_tokens: The total number of tokens
                that need to be cached
                (including tokens that are already cached).
        """
        for manager in self.single_type_managers:
            self._cache_manager_blocks(manager, request, num_computed_tokens)

    def free(self, request: Request) -> None:
        """
        Free the blocks for the request.

        Args:
            request: The request to free.
        """
        for manager in self.single_type_managers:
            manager.cache_blocks_on_free(request)
            manager.free(request.request_id)

    def get_num_common_prefix_blocks(self, running_request_id: str) -> list[int]:
        """
        Get the number of common prefix blocks for all requests with allocated
        KV cache for each kv cache group.

        Args:
            running_request_id: The request ID of any running request, used to
                identify the common prefix blocks.

        Returns:
            list[int]: The number of common prefix blocks for each kv cache group.
        """
        return [
            manager.get_num_common_prefix_blocks(running_request_id)
            for manager in self.single_type_managers
        ]

    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        """
        Remove the blocks that are no longer needed from `blocks` and replace
        the removed blocks with null_block.

        Args:
            request_id: The request ID.
            processed_computed_tokens: Computed-token prefix length covering
                fully processed and committed tokens only (safe to free).
            num_prompt_tokens: Optional prompt length. Prefix-anchored SWA
                managers use this to free gap blocks between the prefill tail
                and the decode window; other manager types ignore it.
        """
        for manager in self.single_type_managers:
            manager.remove_skipped_blocks(
                request_id, processed_computed_tokens, num_prompt_tokens
            )

    def get_blocks(self, request_id: str) -> tuple[list[KVCacheBlock], ...]:
        """
        Get the blocks for the request.
        """
        return tuple(
            manager.req_to_blocks.get(request_id) or []
            for manager in self.single_type_managers
        )

    @abstractmethod
    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        *,
        max_final_hit_length: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        pass

    def new_step_starts(self) -> None:
        """Called when a new step is started."""
        for manager in self.single_type_managers:
            manager.new_step_starts()


class KVCacheCoordinatorNoPrefixCache(KVCacheCoordinator):
    """
    KV cache coordinator to use if prefix caching is disabled or unsupported.
    In contrast to UnitaryKVCacheCoordinator and HybridKVCacheCoordinator,
    supports arbitrary numbers of KV cache groups (including 0 groups).
    Does not implement any features related to prefix caching.
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_in_flight_tokens: int,
        use_eagle: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        pcp_world_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
    ):
        super().__init__(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            use_eagle,
            False,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
        )
        self.num_single_type_manager = len(self.single_type_managers)

    def get_num_common_prefix_blocks(self, running_request_id: str) -> list[int]:
        return [0] * self.num_single_type_manager

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        *,
        max_final_hit_length: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        blocks: tuple[list[KVCacheBlock], ...] = tuple(
            [] for _ in range(self.num_single_type_manager)
        )
        return blocks, 0


class UnitaryKVCacheCoordinator(KVCacheCoordinator):
    """
    KV cache coordinator for models with only one KV cache group. This is the
    case for models with only one KV cache type, e.g., all attention layers use
    full attention or all attention layers use sliding window attention.
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_in_flight_tokens: int,
        use_eagle: bool,
        enable_caching: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        pcp_world_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
    ):
        super().__init__(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            use_eagle,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
        )
        self.kv_cache_spec = self.kv_cache_config.kv_cache_groups[0].kv_cache_spec
        self.block_size = self.kv_cache_spec.global_block_size(
            dcp_world_size, pcp_world_size
        )
        self.dcp_world_size = dcp_world_size if self.kv_cache_spec.dcp_sharded else 1
        self.pcp_world_size = pcp_world_size if self.kv_cache_spec.dcp_sharded else 1
        # For models using only Mamba, block_size is set to max_model_len when
        # prefix caching is disabled, and hash_block_size validation is skipped.
        assert not enable_caching or (hash_block_size == self.block_size), (
            "UnitaryKVCacheCoordinator assumes hash_block_size == block_size"
        )
        assert len(self.kv_cache_config.kv_cache_groups) == 1, (
            "UnitaryKVCacheCoordinator assumes only one kv cache group"
        )
        # Single group; useless but just set ``use_eagle`` for consistency regardless.
        self.single_type_managers[0].use_eagle = 0 in self.eagle_group_ids

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        *,
        max_final_hit_length: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        if max_final_hit_length is not None:
            horizon = max_final_hit_length
            if 0 in self.eagle_group_ids:
                horizon += self.block_size
            max_cache_hit_length = min(max_cache_hit_length, horizon)
        hit_blocks = self.single_type_managers[0].find_longest_cache_hit(
            block_hashes=block_hashes,
            max_length=max_cache_hit_length,
            kv_cache_group_ids=[0],
            block_pool=self.block_pool,
            kv_cache_spec=self.kv_cache_spec,
            drop_eagle_block=0 in self.eagle_group_ids,
            alignment_tokens=self.block_size,
            dcp_world_size=self.dcp_world_size,
            pcp_world_size=self.pcp_world_size,
        )
        return hit_blocks, len(hit_blocks[0]) * self.block_size


class SpecGroup(NamedTuple):
    """KV cache groups that share one spec, batched together for a single
    cache-hit lookup.

    ``use_eagle`` is True iff any member group is an EAGLE/MTP group. Members
    sharing a spec are cached and looked up jointly, so the EAGLE last-block drop
    is necessarily decided for the whole spec group.
    """

    spec: KVCacheSpec
    group_ids: list[int]
    manager_cls: type[SingleTypeKVCacheManager]
    use_eagle: bool


class HybridKVCacheCoordinator(KVCacheCoordinator):
    """
    KV cache coordinator for hybrid models with multiple KV cache types, and
    thus multiple kv cache groups.
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_in_flight_tokens: int,
        use_eagle: bool,
        enable_caching: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        pcp_world_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
    ):
        super().__init__(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            use_eagle,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
        )
        # hash_block_size: the block size used to compute block hashes.
        # The actual block size usually equals hash_block_size, but in cases where
        # different KV cache groups have different block sizes, the actual block size
        # can be a multiple of hash_block_size.
        self.hash_block_size = hash_block_size
        participating_block_sizes = [
            manager.block_size
            for manager in self.single_type_managers
            if manager.kv_cache_spec.prefix_cacheable
        ]
        assert all(
            block_size % hash_block_size == 0
            for block_size in participating_block_sizes
        ), "block_size must be divisible by hash_block_size"
        assert pcp_world_size == 1, "PCP not support hybrid attn now."
        if dcp_world_size > 1:
            assert all(
                isinstance(g.kv_cache_spec, FullAttentionSpec)
                or not g.kv_cache_spec.dcp_sharded
                for g in kv_cache_config.kv_cache_groups
            ), "Hybrid DCP requires full-attention shards or replicated cache owners."
        self.verify_and_split_kv_cache_groups()

    def verify_and_split_kv_cache_groups(self) -> None:
        """
        Groups KV cache groups by their spec type for efficient batch processing
        during cache hit lookup.
        """
        self.attention_groups: list[SpecGroup] = []
        for i, g in enumerate(self.kv_cache_config.kv_cache_groups):
            # Skip groups that opt out of prefix caching (e.g. GLM-5.3-Flash
            # kpool tail): their blocks are per-request scratch, never
            # shareable, so they must not participate in hit lookup (their
            # manager-level hooks already no-op). Their slot in the per-group
            # hit tuple stays empty.
            if not g.kv_cache_spec.prefix_cacheable:
                continue
            manager_cls = self.single_type_managers[i].__class__
            spec = g.kv_cache_spec
            use_eagle = i in self.eagle_group_ids
            if self.single_type_managers[i].block_size != spec.block_size:
                # Prefix lookup operates in global tokens; keep worker specs
                # local so their physical cache strides are unchanged.
                spec = replace(
                    spec,
                    block_size=self.single_type_managers[i].block_size,
                    dcp_sharded=False,
                )

            # Try to find an existing group with the same spec (and, with
            # separate block spaces, the same pool: a lookup reads one pool)
            for idx, group in enumerate(self.attention_groups):
                if group.spec == spec and self.group_block_pool(
                    group.group_ids[0]
                ) is self.group_block_pool(i):
                    assert manager_cls is group.manager_cls, (
                        "Expected same manager class for identical KV cache specs."
                    )
                    group.group_ids.append(i)
                    if use_eagle and not group.use_eagle:
                        self.attention_groups[idx] = group._replace(use_eagle=True)
                    break
            else:
                self.attention_groups.append(
                    SpecGroup(spec, [i], manager_cls, use_eagle)
                )

        assert self.attention_groups, (
            "HybridKVCacheCoordinator requires at least one cacheable group."
        )

        # Put full attention first: its efficient left-to-right scan provides
        # a tighter initial bound, reducing work for subsequent groups.
        self.attention_groups.sort(
            key=lambda g: not isinstance(g.spec, FullAttentionSpec)
        )

        # The LCM of the block sizes of all attention types.
        # The cache hit length must be a multiple of the LCM of the block sizes
        # to make sure the cache hit length is a multiple of the block size of
        # each attention type. Requiring this because we don't support partial
        # block cache hit yet.
        block_sizes = [group.spec.block_size for group in self.attention_groups]
        self.lcm_block_size = lcm(*block_sizes)

        # Propagate the eagle bit to each manager (default to ``use_eagle=False``).
        for group in self.attention_groups:
            if group.use_eagle:
                for gid in group.group_ids:
                    self.single_type_managers[gid].use_eagle = True

        # Hits are always a multiple of ``lcm_block_size`` (see
        # ``find_longest_cache_hit``), which is also the segment size
        # ``cache_blocks`` caches within. Managers need it when deciding which
        # released blocks can still serve a future hit.
        for manager in self.single_type_managers:
            manager.alignment_tokens = self.lcm_block_size

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        # Cache hits in this coordinator are always a multiple of
        # ``lcm_block_size`` tokens (see ``find_longest_cache_hit``). Within an
        # aligned region, SWA groups may only consult a subset of blocks per
        # ``lcm_block_size``-segment so the unused blocks also stay out of the
        # prefix-cache hash map.
        # Shifted draft KV may still be waiting for the successor token of
        # the last complete block. Publish it once its key is available.
        num_computed_tokens = min(
            num_computed_tokens, len(request.block_hashes) * self.hash_block_size
        )
        aligned_num_computed_tokens = (
            num_computed_tokens // self.lcm_block_size * self.lcm_block_size
        )
        for manager in self.single_type_managers:
            num_tokens_to_cache = aligned_num_computed_tokens
            # EAGLE groups match one block past each aligned boundary and drop
            # it, so make that lookahead block eligible to be cached.
            if manager.use_eagle and aligned_num_computed_tokens > 0:
                num_tokens_to_cache = min(
                    num_computed_tokens,
                    aligned_num_computed_tokens + manager.block_size,
                )
            self._cache_manager_blocks(
                manager, request, num_tokens_to_cache, self.lcm_block_size
            )

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        *,
        max_final_hit_length: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        """
        Find the longest cache hit using an iterative fixed-point algorithm.

        Each attention type either accepts the current candidate length or
        reduces it. If any type reduces the length, restart checks over all
        types. This converges because length monotonically decreases and is
        bounded below by 0.

        Args:
            block_hashes: The block hashes of the request.
            max_cache_hit_length: The maximum length of the cache hit.
            max_final_hit_length: Optional usable-prefix limit from residency
                probes. EAGLE/MTP may still inspect an extra page within the
                original max_cache_hit_length search horizon.

        Returns:
            A tuple containing:
                - A tuple of the cache hit blocks for each single type manager.
                - The number of tokens of the longest cache hit.
        """

        def _get_block_hashes(kv_cache_spec: KVCacheSpec) -> BlockHashList:
            if kv_cache_spec.block_size == self.hash_block_size:
                return block_hashes
            return BlockHashListWithBlockSize(
                block_hashes, self.hash_block_size, kv_cache_spec.block_size
            )

        self.shared_prefix_boundary = 0
        longest_hit_length = 0
        num_groups = len(self.kv_cache_config.kv_cache_groups)
        hit_length = (
            max_cache_hit_length
            if max_final_hit_length is None
            else min(max_cache_hit_length, max_final_hit_length)
        )
        hit_blocks_by_group: list[list[KVCacheBlock] | None] = [None] * num_groups

        # Simple hybrid (1 full attn + 1 other): one iteration suffices.
        # Full attn is always first if it exists.
        is_simple_hybrid = len(self.attention_groups) == 2 and isinstance(
            self.attention_groups[0].spec, FullAttentionSpec
        )

        # Attention-group indices whose EAGLE drop is verified at the current
        # ``curr_hit_length``. Each eagle group applies the drop at most once
        # per candidate length (see issue #32802).
        eagle_verified: set[int] = set()

        while True:
            curr_hit_length = hit_length

            for idx, (spec, group_ids, manager_cls, use_eagle) in enumerate(
                self.attention_groups
            ):
                cached_blocks = hit_blocks_by_group[group_ids[0]]
                if isinstance(spec, FullAttentionSpec) and cached_blocks is not None:
                    # Full attention is downward-closed: we only need to look
                    # up cached blocks once; on subsequent iterations just trim
                    # to the (reduced) current hit length.
                    curr_hit_length = (
                        curr_hit_length // spec.block_size * spec.block_size
                    )
                    continue

                drop_eagle_block = use_eagle and idx not in eagle_verified

                _max_length = curr_hit_length
                if drop_eagle_block:
                    # Eagle needs to match one more block and then pop the last.
                    _max_length = min(
                        curr_hit_length + spec.block_size, max_cache_hit_length
                    )
                hit_blocks = manager_cls.find_longest_cache_hit(
                    block_hashes=_get_block_hashes(spec),
                    max_length=_max_length,
                    kv_cache_group_ids=group_ids,
                    block_pool=self.group_block_pool(group_ids[0]),
                    kv_cache_spec=spec,
                    drop_eagle_block=drop_eagle_block,
                    alignment_tokens=self.lcm_block_size,
                )
                _new_hit_length = len(hit_blocks[0]) * spec.block_size
                longest_hit_length = max(longest_hit_length, _new_hit_length)
                if drop_eagle_block:
                    eagle_verified.add(idx)
                elif _new_hit_length < curr_hit_length:
                    # length shrunk; invalidate previous eagle verifications
                    eagle_verified.clear()
                curr_hit_length = _new_hit_length
                for group_id, blocks in zip(group_ids, hit_blocks):
                    hit_blocks_by_group[group_id] = blocks

            if curr_hit_length >= hit_length:
                break
            hit_length = curr_hit_length
            if is_simple_hybrid:
                break

        if longest_hit_length > hit_length:
            self.shared_prefix_boundary = longest_hit_length

        # Truncate full attention blocks to final hit_length (if present)
        first_group = self.attention_groups[0]
        if self.truncate_all_full_attention_hits:
            # A later full-attention spec group was looked up once, at a longer
            # candidate length, and skipped afterwards: trim it as well, or it
            # hands blocks past the hit to the request (complete-prefix contract prefix
            # regression).
            truncated = [
                group
                for group in self.attention_groups
                if isinstance(group.spec, FullAttentionSpec)
            ]
        elif isinstance(first_group.spec, FullAttentionSpec):
            truncated = [first_group]
        else:
            truncated = []
        for group in truncated:
            num_blocks = hit_length // group.spec.block_size
            for group_id in group.group_ids:
                if (blks := hit_blocks_by_group[group_id]) is not None:
                    del blks[num_blocks:]

        return tuple(
            blocks if blocks is not None else [] for blocks in hit_blocks_by_group
        ), hit_length


def get_kv_cache_coordinator(
    kv_cache_config: KVCacheConfig,
    max_model_len: int,
    max_in_flight_tokens: int,
    use_eagle: bool,
    enable_caching: bool,
    enable_kv_cache_events: bool,
    dcp_world_size: int,
    pcp_world_size: int,
    hash_block_size: int,
    metrics_collector: KVCacheMetricsCollector | None = None,
) -> KVCacheCoordinator:
    if not enable_caching:
        return KVCacheCoordinatorNoPrefixCache(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            use_eagle,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
        )
    if len(kv_cache_config.kv_cache_groups) == 1:
        return UnitaryKVCacheCoordinator(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            use_eagle,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
        )
    return HybridKVCacheCoordinator(
        kv_cache_config,
        max_model_len,
        max_in_flight_tokens,
        use_eagle,
        enable_caching,
        enable_kv_cache_events,
        dcp_world_size=dcp_world_size,
        pcp_world_size=pcp_world_size,
        hash_block_size=hash_block_size,
        metrics_collector=metrics_collector,
    )
