# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import itertools
import time
from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import replace
from typing import Any

from vllm.compilation.cuda_graph import CUDAGraphStat
from vllm.config import VllmConfig
from vllm.distributed.ec_transfer.ec_connector.base import (
    ECConnectorBase,
    ECConnectorMetadata,
    ECConnectorRole,
)
from vllm.distributed.ec_transfer.ec_connector.factory import ECConnectorFactory
from vllm.distributed.ec_transfer.ec_connector.utils import (
    PlaceholderMetadataResolver,
    consumer_cannot_encode_locally,
)
from vllm.distributed.kv_events import EventPublisherFactory, KVEventBatch
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1 import (
    KVConnectorBase_V1,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    RoutedExpertsManager,
)
from vllm.multimodal import MULTIMODAL_REGISTRY, MultiModalRegistry
from vllm.multimodal.encoder_budget import MultiModalBudget
from vllm.multimodal.inputs import MultiModalFeatureSpec, MultiModalKwargsItem
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.v1.core.encoder_cache_manager import (
    EncoderCacheManager,
    EncoderDecoderCacheManager,
)
from vllm.v1.core.kv_cache_hit_contract import (
    cross_group_hit_check_enabled,
    load_failure_recompute_enabled,
)
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.sched.interface import PauseState, SchedulerInterface
from vllm.v1.core.sched.lane import LANE_WAIT, PrefillLaneScheduler, lane_block_ids
from vllm.v1.core.sched.mixed_prefill import MixedPrefillBudget
from vllm.v1.core.sched.output import (
    CachedRequestData,
    GrammarOutput,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.core.sched.request_queue import (
    RequestQueue,
    SchedulingPolicy,
    create_request_queue,
)
from vllm.v1.core.sched.utils import check_stop, remove_all
from vllm.v1.core.value_arbiter import BusyTime
from vllm.v1.engine import (
    EngineCoreEventType,
    EngineCoreOutput,
    EngineCoreOutputs,
    RequestError,
)
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    CrossAttentionSpec,
    KpoolTailSpec,
    KVCacheConfig,
    MambaSpec,
)
from vllm.v1.lane import lane_encodes_for_main
from vllm.v1.lane.jobs import LaneReport
from vllm.v1.metrics.perf import ModelMetrics, PerfStats
from vllm.v1.metrics.stats import PrefixCacheStats, SchedulerStats
from vllm.v1.metrics.store import CPU_SAMPLE_STRIDE, StoreMetrics
from vllm.v1.outputs import DraftTokenIds, KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus, StreamingUpdate
from vllm.v1.spec_decode.ddtree_payload import DDTreeDraftPayload
from vllm.v1.spec_decode.dynamic.adaptive_mtp import (
    MIN_ADAPTIVE_MTP_DEPTH,
    AdaptiveMTPDepth,
)
from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup
from vllm.v1.spec_decode.metrics import (
    SpecDecodingStats,
    has_hard_token_mask,
)
from vllm.v1.structured_output import StructuredOutputGrammar, StructuredOutputManager
from vllm.v1.utils import record_function_or_nullcontext

logger = init_logger(__name__)


_PIXEL_KEYS = ("pixel_values", "pixel_values_videos")


def _without_pixels(
    features: list[MultiModalFeatureSpec],
) -> list[MultiModalFeatureSpec]:
    """Copy features for the workers without their pixel tensors."""
    slim = []
    for feature in features:
        if feature.data is not None:
            data = MultiModalKwargsItem(
                {k: v for k, v in feature.data.items() if k not in _PIXEL_KEYS}
            )
            feature = replace(feature, data=data)
        slim.append(feature)
    return slim


class Scheduler(SchedulerInterface):
    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        structured_output_manager: StructuredOutputManager,
        block_size: int,
        hash_block_size: int | None = None,
        mm_registry: MultiModalRegistry = MULTIMODAL_REGISTRY,
        include_finished_set: bool = False,
        log_stats: bool = False,
    ) -> None:
        self.vllm_config = vllm_config
        self.scheduler_config = vllm_config.scheduler_config
        self.cache_config = vllm_config.cache_config
        self.lora_config = vllm_config.lora_config
        self.kv_cache_config = kv_cache_config
        self.kv_events_config = vllm_config.kv_events_config
        self.parallel_config = vllm_config.parallel_config
        self.log_stats = log_stats
        self.observability_config = vllm_config.observability_config
        self.kv_metrics_collector: KVCacheMetricsCollector | None = None
        if self.observability_config.kv_cache_metrics:
            self.kv_metrics_collector = KVCacheMetricsCollector(
                self.observability_config.kv_cache_metrics_sample,
            )
        self.structured_output_manager = structured_output_manager
        self.is_encoder_decoder = vllm_config.model_config.is_encoder_decoder
        self.is_encoder_only = vllm_config.is_encoder_only

        # include_finished_set controls whether a separate set of finished
        # request ids should be included in the EngineCoreOutputs returned
        # by update_from_outputs(). This is currently used in the multi-engine
        # case to track request lifetimes efficiently.
        self.finished_req_ids_dict: dict[int, set[str]] | None = (
            defaultdict(set) if include_finished_set else None
        )
        # Track requests scheduled in prior step (MRV1-only).
        self.prev_step_scheduled_req_ids: set[str] = set()
        # Management APIs can preempt between schedule() calls. Workers must
        # flush these requests' transfers before reusing their source blocks.
        self._pending_preempted_req_ids: set[str] = set()

        # Scheduling constraints.
        self.max_num_running_reqs = self.scheduler_config.max_num_seqs
        self.max_num_scheduled_tokens = (
            self.scheduler_config.max_num_scheduled_tokens
            if self.scheduler_config.max_num_scheduled_tokens
            else self.scheduler_config.max_num_batched_tokens
        )
        self.adaptive_long_prefill_threshold = (
            self.scheduler_config.long_prefill_token_threshold_adaptive
        )
        if self.scheduler_config.prefill_pressure_token_budget > 0:
            logger.info(
                "Prefill-pressure scheduling enabled with token_budget=%d and "
                "active_prefill_threshold=%d.",
                self.scheduler_config.prefill_pressure_token_budget,
                self.scheduler_config.prefill_pressure_threshold,
            )
        self.max_model_len = vllm_config.model_config.max_model_len
        self.mixed_prefill_budget = MixedPrefillBudget(
            self.max_num_scheduled_tokens,
            self.scheduler_config.mixed_prefill_step_latency_ms,
        )
        self.mixed_prefill_enabled = current_platform.device_type == "cuda"
        self.enable_kv_cache_events = (
            self.kv_events_config is not None
            and self.kv_events_config.enable_kv_cache_events
        )

        # Create KVConnector for the Scheduler. Note that each Worker
        # will have a corresponding KVConnector with Role=WORKER.
        # KV Connector pushes/pull of remote KVs for P/D and offloading.
        self.connector = None
        self.connector_prefix_cache_stats: PrefixCacheStats | None = None
        self.recompute_kv_load_failures = True
        # Abandoned external loads (KVConnectorBase_V1.take_failed_loads) void
        # the request's external hit; it is recomputed, never failed.
        self.recompute_failed_loads = False
        if self.vllm_config.kv_transfer_config is not None:
            assert not self.is_encoder_decoder, (
                "Encoder-decoder models are not currently supported with KV connectors"
            )
            self.connector = KVConnectorFactory.create_connector(
                config=self.vllm_config,
                role=KVConnectorRole.SCHEDULER,
                kv_cache_config=self.kv_cache_config,
            )
            if self.log_stats:
                self.connector_prefix_cache_stats = PrefixCacheStats()
            kv_load_failure_policy = (
                self.vllm_config.kv_transfer_config.kv_load_failure_policy
            )
            self.recompute_kv_load_failures = kv_load_failure_policy == "recompute"
            self.recompute_failed_loads = load_failure_recompute_enabled(
                self.vllm_config
            )

        self.kv_event_publisher = EventPublisherFactory.create(
            self.kv_events_config,
            self.parallel_config.data_parallel_index,
        )
        self.ec_connector = None
        if self.vllm_config.ec_transfer_config is not None:
            self.ec_connector = ECConnectorFactory.create_connector(
                config=self.vllm_config, role=ECConnectorRole.SCHEDULER
            )

        num_gpu_blocks = self.cache_config.num_gpu_blocks
        assert num_gpu_blocks is not None and num_gpu_blocks > 0

        self.block_size = block_size
        self.dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
        self.pcp_world_size = vllm_config.parallel_config.prefill_context_parallel_size

        # req_id -> Request
        self.requests: dict[str, Request] = {}
        speculative_config = vllm_config.speculative_config
        # req_id -> latest DDTree payload returned by a dflash_ddtree drafter.
        self.ddtree_payloads_by_req_id: dict[str, DDTreeDraftPayload] = {}
        self.dflash_ddtree_tree_verify = (
            speculative_config is not None
            and speculative_config.use_dflash_ddtree()
            and not speculative_config.ddtree_disable_tree_verify
        )
        # A branched DDTree accept path is not necessarily a prefix of the
        # scheduled tree-token order. Attention-only models compact accepted
        # DDTree KV rows in the worker. Hybrid models still need equivalent
        # GDN/Mamba state compaction, so keep them on flat-chain-equivalent
        # payloads for now.
        self.dflash_ddtree_enable_hybrid_tree_state = False
        self.dflash_ddtree_allow_branched_tree = self.dflash_ddtree_tree_verify and (
            not vllm_config.model_config.is_hybrid
            or self.dflash_ddtree_enable_hybrid_tree_state
        )
        # Scheduling policy
        try:
            self.policy = SchedulingPolicy(self.scheduler_config.policy)
        except ValueError as e:
            raise ValueError(
                f"Unknown scheduling policy: {self.scheduler_config.policy}"
            ) from e
        # Priority queues for requests.
        self.waiting = create_request_queue(self.policy)
        # requests skipped in waiting flow due async deps or constraints.
        self.skipped_waiting = create_request_queue(self.policy)
        self.running: list[Request] = []

        # The request IDs that are finished in between the previous and the
        # current steps. This is used to notify the workers about the finished
        # requests so that they can free the cached states for those requests.
        # This is flushed at the end of each scheduling step.
        self.finished_req_ids: set[str] = set()

        # Counter for requests waiting for streaming input. Used to calculate
        # number of unfinished requests
        self.num_waiting_for_streaming_input: int = 0

        # KV Connector: requests in process of async KV loading or recving
        self.finished_recving_kv_req_ids: set[str] = set()
        self.failed_recving_kv_req_ids: set[str] = set()

        # Grammar compilation and runtime failures to finish as per-request
        # errors in update_from_output, after consuming in-flight model output.
        self.grammar_compile_error_reqs: dict[str, RequestError | None] = {}
        # Requests failed because an item would be encoded here with no input.
        self.missing_encoder_input_reqs: set[str] = set()
        self._ec_metadata_resolver: PlaceholderMetadataResolver | None = None

        # Encoder-related.
        # Calculate encoder cache size if applicable
        supports_mm_inputs = mm_registry.supports_multimodal_inputs(
            vllm_config.model_config
        )
        mm_budget = (
            MultiModalBudget(vllm_config, mm_registry) if supports_mm_inputs else None
        )

        # NOTE: Text-only encoder-decoder models are implemented as
        # multi-modal models for convenience
        # Example: https://github.com/vllm-project/bart-plugin
        if self.is_encoder_decoder:
            assert mm_budget and len(mm_budget.mm_max_toks_per_item) <= 1, (
                "Encoder-decoder models are expected to implement the "
                "multimodal interface with at most one modality."
            )

        self.mm_encoder_budget = mm_budget.get_encoder_budget() if mm_budget else 0
        self.max_num_encoder_input_tokens = (
            mm_budget.encoder_compute_budget if mm_budget else 0
        )
        encoder_cache_size = mm_budget.encoder_cache_size if mm_budget else 0
        self.encoder_cache_manager = (
            EncoderDecoderCacheManager(cache_size=encoder_cache_size)
            if self.is_encoder_decoder
            else EncoderCacheManager(cache_size=encoder_cache_size)
        )
        if self.ec_connector is not None and not self.is_encoder_decoder:
            self.ec_connector.bind_encoder_cache_query(self._main_encoder_hit)
        self._lane_reads: tuple[int, int] | None = None

        self.use_eagle = False
        self.num_spec_tokens = vllm_config.num_speculative_tokens
        self.dynamic_sd_lookup: list[int] | None = None
        if (
            speculative_config is not None
            and speculative_config.num_speculative_tokens_per_batch_size is not None
        ):
            self.dynamic_sd_lookup = build_dynamic_sd_schedule_lookup(
                speculative_config.num_speculative_tokens_per_batch_size,
                vllm_max_batch_size=self.scheduler_config.max_num_seqs,
                vllm_num_speculative_tokens=self.num_spec_tokens,
            )
        self.exact_end_draft_threshold = (
            speculative_config.exact_end_draft_threshold
            if speculative_config is not None
            and speculative_config.gdn_spec_state_replay
            and self.dynamic_sd_lookup is not None
            and self.cache_config.enable_prefix_caching
            else None
        )
        self._adaptive_mtp_cap = (
            self.dynamic_sd_lookup[1]
            if self.dynamic_sd_lookup is not None and vllm_config.adaptive_mtp_enabled
            else 0
        )
        self._adaptive_mtp_depths: dict[str, AdaptiveMTPDepth] = {}
        # Last running total of rejection fallbacks seen from the workers.
        self._rejection_fallbacks_total = 0
        self.num_lookahead_tokens = vllm_config.num_lookahead_tokens
        self.can_skip_drafts = (
            self.num_lookahead_tokens > 0 and vllm_config.use_v2_model_runner
        )
        if speculative_config and speculative_config.use_eagle_kv_cache():
            self.use_eagle = True

        # Create the KV cache manager.
        if hash_block_size is None:
            hash_block_size = block_size
        self.kv_cache_manager = KVCacheManager(
            kv_cache_config=kv_cache_config,
            max_model_len=self.max_model_len,
            max_in_flight_tokens=vllm_config.max_in_flight_tokens,
            enable_caching=self.cache_config.enable_prefix_caching,
            use_eagle=self.use_eagle,
            log_stats=self.log_stats,
            enable_kv_cache_events=self.enable_kv_cache_events,
            dcp_world_size=self.dcp_world_size,
            pcp_world_size=self.pcp_world_size,
            hash_block_size=hash_block_size,
            metrics_collector=self.kv_metrics_collector,
            prefix_cache_retention_interval=self.cache_config.prefix_cache_retention_interval,
            cross_group_hit_check=cross_group_hit_check_enabled(vllm_config),
        )
        self.kv_cache_manager.coordinator.exact_end.native_gdn_replay = bool(
            speculative_config
            and speculative_config.gdn_spec_state_replay
            and speculative_config.gdn_deferred_commit_metadata
        )
        # Adapted from vLLM #44560, #57104 and #59880. Mamba managers already
        # include their speculative states. Fixed ring/tail and cross-attention
        # allocations do not grow during decode. Other attention groups need
        # a margin while async loads are allocated without lookahead slots.
        spec_step_tokens = (
            1 + self.num_spec_tokens + self.num_lookahead_tokens
            if self.num_spec_tokens
            else 0
        )
        self._spec_decode_step_blocks = sum(
            cdiv(spec_step_tokens, manager.block_size)
            for manager in self.kv_cache_manager.coordinator.single_type_managers
            if not isinstance(
                manager.kv_cache_spec,
                (MambaSpec, CircularBufferSpec, KpoolTailSpec, CrossAttentionSpec),
            )
        )
        self._inflight_prefills: set[Request] = set()
        # Bind GPU block pool to the KV connector. This must happen after
        # kv_cache_manager is constructed so block_pool is available.
        if self.connector is not None:
            self.connector.bind_gpu_block_pool(self.kv_cache_manager.block_pool)

        self.use_pp = self.parallel_config.pipeline_parallel_size > 1
        self.use_v2_model_runner = vllm_config.use_v2_model_runner
        # An EC consumer that drops the vision tower loads every encoding
        # through the EC connector. Its workers read the item grids and
        # placeholders but never the pixels.
        self.send_worker_pixels = not consumer_cannot_encode_locally(vllm_config)
        self.current_step = 0
        from vllm.v1.core.history_block_pool import HistoryBlockPool

        self.host_history_pool = (
            self.kv_cache_manager.block_pool
            if isinstance(self.kv_cache_manager.block_pool, HistoryBlockPool)
            else None
        )
        self.host_region = None
        # host SSD persistence: host-page SSD controller, attached by EngineCore when
        # host_kv.ssd is enabled; flush plan set by EngineCore.shutdown.
        self.host_kv_ssd: Any = None
        self.host_kv_flush_plan: Any = None
        if self.host_history_pool is not None:
            # R_host protects admitted HOST demand with either GPU pool layout.
            self.host_history_pool.host_pages.committed_reserve = (
                self._host_committed_reserve
            )
        if self.host_history_pool is not None and self.connector is not None:
            from vllm.distributed.kv_transfer.kv_connector.v1 import (
                offloading_connector,
            )

            assert isinstance(self.connector, offloading_connector.OffloadingConnector)
            hits = self.kv_cache_manager.host_kv_hits
            if hits is not None:
                assert self.connector.connector_scheduler is not None
                hits.attach_connector(self.connector.connector_scheduler)
        self.value_arbiter: Any = None
        self._value_step_clock: float | None = None
        self._value_busy = BusyTime()
        self._init_value_arbiter()
        self.store_metrics = (
            StoreMetrics()
            if self.log_stats and vllm_config.observability_config.enable_store_metrics
            else None
        )
        self._store_schedule_cpu: dict[int, int] = {}
        offload_scheduler = getattr(self.connector, "connector_scheduler", None)
        if offload_scheduler is not None:
            offload_scheduler.store_metrics = self.store_metrics
        self.scheduler_reserve_full_isl = (
            self.scheduler_config.scheduler_reserve_full_isl
        )

        self.has_mamba_layers = kv_cache_config.has_mamba_layers
        self.needs_kv_cache_zeroing = kv_cache_config.needs_kv_cache_zeroing
        self.need_mamba_block_aligned_split = (
            self.has_mamba_layers and self.cache_config.mamba_cache_mode == "align"
        )
        # A Mamba state is materialized only when a scheduler chunk ends on
        # the Mamba group's own block grid. The global cache block size can be
        # much smaller in heterogeneous layouts (Qwen3.8 uses 16-token hashes
        # with an 816-token recurrent-state block), so it is not a valid grid.
        mamba_specs = [
            group.kv_cache_spec
            for group in kv_cache_config.kv_cache_groups
            if isinstance(group.kv_cache_spec, MambaSpec)
        ]
        mamba_state_block_sizes = {spec.block_size for spec in mamba_specs}
        assert len(mamba_state_block_sizes) <= 1, (
            "mamba align scheduling requires a single state block size, "
            f"got {sorted(mamba_state_block_sizes)}"
        )
        self.mamba_state_block_size = (
            next(iter(mamba_state_block_sizes)) if mamba_state_block_sizes else None
        )
        self.lane: PrefillLaneScheduler | None = None
        self._lane_reports: dict[int, list[LaneReport]] = {}
        if vllm_config.prefill_lane_config.enabled:
            # Host KV: lane jobs borrow hot slots from the shared hot region.
            ledger = self.kv_cache_manager.admission_ledger
            self.lane = PrefillLaneScheduler(
                vllm_config,
                mamba_align=self.need_mamba_block_aligned_split,
                mamba_state_block_size=(
                    self.mamba_state_block_size or self.cache_config.block_size
                ),
                use_eagle=self.use_eagle,
                host_pool=self.host_history_pool,
                host_geometry=ledger.plan.geometry if ledger is not None else None,
                host_spare=self._lane_hot_spare,
                host_need=self._lane_hot_need,
                main_busy=self._lane_main_busy,
            )
            self.lane.store_metrics = self.store_metrics
            self.lane.ec_connector = self.ec_connector
            # The lane is the instance's encoder: it writes every output to
            # the EC connector's host region and the main path encodes none.
            self.lane.encodes_to_host = lane_encodes_for_main(vllm_config)
            reason = None
            if self.host_history_pool is not None:
                own, floor = self._lane_hot_start_up_need()
                reason = self.lane.hot_region_too_small(own, floor)
            if reason is not None:
                # Workers that started the lane keep it idle: no jobs come.
                if not vllm_config.prefill_lane_config.enabled_by_default:
                    raise ValueError(
                        f"Prefill lane cannot run: {reason}. Give the KV "
                        "cache more memory (gpu_memory_utilization), raise "
                        "host_hot_lane_share in "
                        "host_hot_mode=shared, or turn the lane off with "
                        "--prefill-lane-config '{\"enabled\": false}'."
                    )
                logger.warning(
                    "Prefill lane disabled: %s; long prompts take the main path.",
                    reason,
                )
                self.lane = None
        # Sparse admission only retains replay/shared-prefix and periodic
        # boundaries. Materializing discarded states must not split the whole
        # model's prefill into one-state-block forwards. Mixed alignments still
        # use dense admission in MambaManager, so keep their dense scheduling.
        coordinator = self.kv_cache_manager.coordinator
        self.mamba_state_retention_interval = (
            self.cache_config.prefix_cache_retention_interval
            if self.need_mamba_block_aligned_split
            and all(spec.mamba_cache_mode == "align" for spec in mamba_specs)
            and getattr(coordinator, "lcm_block_size", self.mamba_state_block_size)
            == self.mamba_state_block_size
            else None
        )
        if self.lane is not None:
            self.lane.retention_interval = self.mamba_state_retention_interval
            self.lane.replay_boundaries = coordinator.get_replay_boundaries
            if self.mamba_state_retention_interval:
                logger.info(
                    "Prefill lane: prompts that cross a "
                    "prefix_cache_retention_interval boundary (every %d tokens) "
                    "take one lane job per interval, which keeps those states.",
                    self.mamba_state_retention_interval,
                )
        # Full-chunk recurrent states need dense boundaries under contention
        # to preserve concurrent decode throughput. A lone request still uses
        # sparse replay boundaries: forcing dense admission there changes its
        # prefix reuse and regresses speculative acceptance on warm repeats.
        self.mamba_dense_boundaries_on_contention = (
            self.mamba_state_retention_interval is not None
            and self.mamba_state_block_size is not None
            and self.mamba_state_block_size >= self.max_num_scheduled_tokens
        )
        if (
            self.scheduler_config.prefill_pressure_token_budget > 0
            and self.need_mamba_block_aligned_split
        ):
            logger.info(
                "Prefill-pressure budget is floored to whole %d-token Mamba "
                "state blocks when it covers at least one block.",
                self.mamba_state_block_size or self.cache_config.block_size,
            )
        self.perf_metrics: ModelMetrics | None = None
        if self.log_stats and vllm_config.observability_config.enable_mfu_metrics:
            self.perf_metrics = ModelMetrics(vllm_config)

        self.enable_return_routed_experts = (
            vllm_config.model_config.enable_return_routed_experts
        )

        if self.enable_return_routed_experts:
            assert self.dcp_world_size == 1 and self.pcp_world_size == 1, (
                "enable_return_routed_experts does not support context parallelism "
                "(dcp_world_size > 1 or pcp_world_size > 1)"
            )

            self.routed_experts_mgr = RoutedExpertsManager(
                vllm_config=vllm_config,
                kv_cache_config=kv_cache_config,
            )
            # Block-ID snapshot taken at schedule time (before forward),
            # so update_from_output can read slot data even if a later
            # schedule() frees the blocks (async scheduling race).
            self._re_block_ids: dict[str, list[int]] = {}

        self._pause_state: PauseState = PauseState.UNPAUSED

    @staticmethod
    def _ddtree_payload_is_flat_chain(payload: object) -> bool:
        is_flat_chain = getattr(payload, "is_flat_chain", None)
        if callable(is_flat_chain):
            return bool(is_flat_chain())
        flat = getattr(payload, "flat_draft_token_ids", ())
        tree = getattr(payload, "tree_token_ids", ())
        parents = tuple(getattr(payload, "parent_indices", ()))
        depths = tuple(getattr(payload, "node_depths", ()))
        num_nodes = len(tree)
        expected_parents = () if num_nodes == 0 else (-1,) + tuple(range(num_nodes - 1))
        expected_depths = tuple(range(1, num_nodes + 1))
        return (
            tuple(tree) == tuple(flat)
            and parents == expected_parents
            and depths == expected_depths
        )

    def _ddtree_payload_for_tree_schedule(
        self,
        request: Request,
    ) -> DDTreeDraftPayload | None:
        if not self.dflash_ddtree_tree_verify or not request.spec_token_ids:
            return None
        payload = self.ddtree_payloads_by_req_id.get(request.request_id)
        if payload is None:
            return None
        if tuple(request.spec_token_ids) != getattr(
            payload, "flat_draft_token_ids", ()
        ):
            return None
        if (
            not self.dflash_ddtree_allow_branched_tree
            and not self._ddtree_payload_is_flat_chain(payload)
        ):
            return None
        return payload

    @staticmethod
    def _ddtree_payload_max_output_tokens(payload: object) -> int:
        node_depths = tuple(getattr(payload, "node_depths", ()))
        if not node_depths:
            return 1
        return max(int(depth) for depth in node_depths) + 1

    @staticmethod
    def _remaining_output_tokens(request: Request) -> int:
        return max(
            0,
            request.max_tokens
            - request.num_output_tokens
            - request.num_output_placeholders,
        )

    def _spec_successor_tokens(self, request: Request) -> int:
        # Prefill samples a token. If that finishes the turn, only prefill's
        # own lookahead needs room, even while the lane is still working.
        return (
            1 + self.num_spec_tokens
            if self._remaining_output_tokens(request) > 1
            else 0
        )

    def _num_new_tokens_with_spec(self, request: Request) -> int:
        num_new_tokens = (
            request.num_tokens_with_spec
            + request.num_output_placeholders
            - request.num_computed_tokens
        )
        threshold = self.exact_end_draft_threshold
        if threshold is not None and (drafts := len(request.spec_token_ids)):
            remaining = self._remaining_output_tokens(request)
            kept = (
                0 if remaining <= min(threshold, drafts) else min(drafts, remaining - 1)
            )
            num_new_tokens -= drafts - kept
        return num_new_tokens

    def _drafts_unused(
        self,
        request: Request,
        num_computed_tokens: int,
        num_new_tokens: int,
        next_draft_threshold: int = 0,
    ) -> bool:
        """Whether the drafts proposed for `request` after this step are sure to
        go unused.

        Drafts proposed after a step are verified in the request's next decode
        step. They go unused in these cases:

        1. This step is a non-final prefill chunk. It samples no token, and the
           scheduler drops drafts proposed after a prefill chunk.
        2. This step samples the request's last output token: even if every
           draft is rejected, the request reaches `max_tokens` and finishes.
        3. Synchronous exact-end scheduling will verify no drafts next step.

        Stop tokens and stop strings also end requests, but they cannot be known
        in advance. This returns True only when it is sure.

        The model runner proposes no drafts (K=0) in a step where this is True
        for every scheduled request on every DP rank.

        Args:
            request: A request scheduled in this step.
            num_computed_tokens: Tokens computed before this step, including
                prefix-cache and KV-connector hits for a newly admitted request.
            num_new_tokens: Tokens scheduled for this step.
            next_draft_threshold: Single-token tail threshold for the next step.

        """
        # Case 1: a non-final prefill chunk stops before the request's last
        # known token, so this step samples nothing.
        if num_computed_tokens + num_new_tokens < request.num_tokens:
            return True

        if next_draft_threshold:
            return max(0, self._remaining_output_tokens(request) - 1) <= (
                next_draft_threshold
            )

        # Case 2: this step samples the request's last output token. Drafts may
        # all be rejected, so count only the output tokens the request is sure
        # to have once this step finishes: the verified ones, plus one from each
        # step that samples. This step samples one.
        min_num_output_tokens = request.num_output_tokens + 1
        if request.num_output_placeholders > 0:
            # Async scheduling: a step that samples is still in flight, and it
            # adds one more.
            min_num_output_tokens += 1
        # Reaching max_tokens finishes the request, so no step verifies the drafts.
        return min_num_output_tokens >= request.max_tokens

    def _mamba_block_aligned_split(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_local_computed_tokens: int = 0,
        num_external_computed_tokens: int = 0,
    ) -> int:
        start = (
            request.num_computed_tokens
            + num_new_local_computed_tokens
            + num_external_computed_tokens
        )
        # `request.num_tokens - 1` extends prefill handling to resumed requests
        # replaying output tokens while leaving ordinary decode untouched.
        prefill_end = max(request.num_prompt_tokens, request.num_tokens - 1)
        if start >= prefill_end:
            return num_new_tokens

        block_size = (
            self.mamba_state_block_size
            if self.mamba_state_block_size is not None
            else self.cache_config.block_size
        )
        # Prefix lookup is capped at n - 1. Flooring from n would register an
        # unreachable state whenever the request length is block aligned.
        last_token = request.num_tokens - 1
        last_cache_position = last_token - last_token % block_size
        if self.use_eagle:
            last_cache_position = max(last_cache_position - block_size, 0)

        end = start + num_new_tokens
        if end < prefill_end:
            aligned_end = end // block_size * block_size
            # Only take the aligned end when it advances past `start`. Otherwise
            # this returns 0, the caller treats that as "cannot schedule", and
            # the request is skipped on every step while it holds its KV blocks
            # and encoder-cache entries. The condition recurs whenever the chunk
            # available this step is shorter than one state block -- e.g. when
            # the encoder-cache gate caps it just before an image placeholder --
            # so the request starves indefinitely. Scheduling the shorter,
            # unaligned chunk only skips this block's Mamba state checkpoint, and
            # it cannot straddle two state blocks because `aligned_end <= start`
            # implies `end < next_block_boundary`.
            if aligned_end > start:
                end = aligned_end

        # The align allocator only materializes the state at the chunk end.
        # Stop at every *retained* boundary so none is admitted with a null
        # state, while batching across the discarded interior states.
        retention_interval = getattr(self, "mamba_state_retention_interval", None)
        if getattr(self, "mamba_dense_boundaries_on_contention", False) and (
            len(self.running) + len(self.waiting) > 1
        ):
            retention_interval = None
        if retention_interval is None:
            retained_boundaries = [(start // block_size + 1) * block_size]
        else:
            retained_boundaries = list(
                self.kv_cache_manager.coordinator.get_replay_boundaries(
                    request, block_size
                )
            )
            if retention_interval:
                retained_boundaries.append(
                    (start // retention_interval + 1) * retention_interval
                )
        end = min(
            (
                stop
                for stop in (
                    *retained_boundaries,
                    last_cache_position,
                    getattr(request, "shared_prefix_boundary", 0)
                    // block_size
                    * block_size,
                )
                if start < stop < end
            ),
            default=end,
        )
        return max(end - start, 0)

    def _get_prefill_pressure_token_budget(self) -> int | None:
        budget = self.scheduler_config.prefill_pressure_token_budget
        if budget <= 0:
            return None

        num_running_prefills = sum(
            request.num_computed_tokens < request.num_prompt_tokens
            for request in self.running
        )
        num_running_decodes = len(self.running) - num_running_prefills
        if num_running_decodes == 0:
            return None

        num_waiting_prefills = sum(
            request.num_computed_tokens < request.num_prompt_tokens
            for request in itertools.chain(self.waiting, self.skipped_waiting)
        )
        if (
            num_running_prefills + num_waiting_prefills
            < self.scheduler_config.prefill_pressure_threshold
        ):
            return None

        budget = min(budget, self.max_num_scheduled_tokens)
        block_size = self.mamba_state_block_size or self.cache_config.block_size
        if self.need_mamba_block_aligned_split and budget >= block_size:
            # Align mode floors each chunk end to the recurrent-state block
            # grid, so a prefill rarely uses a partial block of this budget.
            # The unused remainder would go to the next prefill as a short
            # unaligned chunk; keep whole blocks instead.
            budget = budget // block_size * block_size
        return budget

    def schedule(self) -> SchedulerOutput:
        self.current_step += 1
        store_cpu_start = (
            time.thread_time_ns()
            if self.store_metrics is not None
            and self.current_step % CPU_SAMPLE_STRIDE == 0
            else 0
        )
        host_pool = getattr(self, "host_history_pool", None)
        if host_pool is not None:
            host_pool.start_step(self.current_step)
            ssd = getattr(self, "host_kv_ssd", None)
            if ssd is not None:
                # Before admission: background SSD IO only takes net headroom.
                ssd.step()
        # NOTE(woosuk) on the scheduling algorithm:
        # There's no "decoding phase" nor "prefill phase" in the scheduler.
        # Each request just has the num_computed_tokens and
        # num_tokens_with_spec. num_tokens_with_spec =
        # len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids).
        # At each step, the scheduler tries to assign tokens to the requests
        # so that each request's num_computed_tokens can catch up its
        # num_tokens_with_spec. This is general enough to cover
        # chunked prefills, prefix caching, speculative decoding,
        # and the "jump decoding" optimization in the future.

        scheduled_new_reqs: list[Request] = []
        scheduled_resumed_reqs: list[Request] = []
        scheduled_running_reqs: list[Request] = []
        preempted_reqs: list[Request] = []

        req_to_new_blocks: dict[str, KVCacheBlocks] = {}
        num_scheduled_tokens: dict[str, int] = {}
        token_budget = self.max_num_scheduled_tokens
        prefill_token_budget = self._get_prefill_pressure_token_budget()
        if self.lane is not None and self.lane.mtp_tail:
            self.lane.decode_pressure = prefill_token_budget is not None
        if self._pause_state == PauseState.PAUSED_ALL:
            # Do not schedule any requests when paused.
            token_budget = 0

        control_mixed_prefill = (
            self.mixed_prefill_enabled
            and self.scheduler_config.mixed_prefill_step_latency_ms > 0
            and self.scheduler_config.enable_chunked_prefill
            and not self.scheduler_config.disable_chunked_mm_input
            and self.parallel_config.pipeline_parallel_size == 1
            and not self.is_encoder_decoder
        )
        prefill_remaining: dict[str, int] = {}
        resident_tokens: dict[str, int] = {}
        if control_mixed_prefill:
            # Preserve decode capacity even if a running partial prefill precedes a
            # resident in FCFS order. Replay after preemption counts as prefill too.
            for r in self.running:
                prefill_left = (
                    max(r.num_prompt_tokens, r.num_tokens - 1) - r.num_computed_tokens
                )
                prefill_remaining[r.request_id] = max(0, prefill_left)
                if (
                    prefill_left <= 0
                    and r.num_output_tokens > 0
                    and self.current_step >= r.next_decode_eligible_step
                ):
                    tokens = self._num_new_tokens_with_spec(r)
                    if tokens > 0:
                        resident_tokens[r.request_id] = tokens
            control_mixed_prefill = bool(resident_tokens)

        def limit_prefill(req_id: str, tokens: int) -> int:
            if not control_mixed_prefill or prefill_remaining.get(req_id, 0) <= 0:
                return tokens
            used = sum(
                min(n, prefill_remaining.get(rid, 0))
                for rid, n in num_scheduled_tokens.items()
            )
            reserve = sum(
                n
                for rid, n in resident_tokens.items()
                if rid not in num_scheduled_tokens
            )
            return max(
                0,
                min(
                    tokens,
                    self.mixed_prefill_budget.tokens - used,
                    token_budget - reserve,
                ),
            )

        # Encoder-related.
        scheduled_encoder_inputs: dict[str, list[int]] = {}
        encoder_compute_budget = self.max_num_encoder_input_tokens
        # Spec decode-related.
        scheduled_spec_decode_tokens: dict[str, list[int]] = {}
        # Stays set if a request is preempted later in this step.
        drafts_needed = (
            not self.can_skip_drafts or self.exact_end_draft_threshold is not None
        )
        scheduled_ddtree_payloads: dict[str, DDTreeDraftPayload] = {}

        # For logging.
        scheduled_timestamp = time.monotonic()

        self.kv_cache_manager.new_step_starts()

        # `long_prefill_token_threshold` exists to stop a long prefill from
        # starving other requests of the token budget. When it is the only
        # request there is nobody to starve, so let it use the whole budget.
        num_eligible_reqs = (
            len(self.running) + len(self.waiting) + len(self.skipped_waiting)
        )
        long_prefill_token_threshold = (
            self.scheduler_config.long_prefill_token_threshold
            if num_eligible_reqs > 1
            else 0
        )
        if long_prefill_token_threshold > 0 and self.adaptive_long_prefill_threshold:
            # Floor the cap at a fair share of the token budget so it never
            # cuts a request below max_num_scheduled_tokens / num requests.
            long_prefill_token_threshold = max(
                long_prefill_token_threshold,
                self.max_num_scheduled_tokens // num_eligible_reqs,
            )

        # First, schedule the RUNNING requests.
        req_index = 0
        while req_index < len(self.running) and token_budget > 0:
            request = self.running[req_index]

            if self.current_step < request.next_decode_eligible_step:
                req_index += 1
                continue

            if (
                request.num_output_placeholders > 0
                # This is (num_computed_tokens + 1) - (num_output_placeholders - 1).
                # Since output placeholders are also included in the computed tokens
                # count, we subtract (num_output_placeholders - 1) to remove any draft
                # tokens, so that we can be sure no further steps are needed even if
                # they are all rejected.
                and request.num_computed_tokens + 2 - request.num_output_placeholders
                >= request.num_prompt_tokens + request.max_tokens
            ):
                # Async scheduling: Avoid scheduling an extra step when we are sure that
                # the previous step has reached request.max_tokens. We don't schedule
                # partial draft tokens since this prevents uniform decode optimizations.
                req_index += 1
                continue

            # A later prefill chunk may need an encoding evicted since admission.
            if (
                self.ec_connector is not None
                and request.mm_features
                and not self.ec_connector.ensure_cache_available(
                    request,
                    request.num_computed_tokens - request.num_output_placeholders,
                )
            ):
                req_index += 1
                continue

            num_new_tokens = self._num_new_tokens_with_spec(request)
            ddtree_payload_for_tree_schedule = self._ddtree_payload_for_tree_schedule(
                request
            )
            ddtree_payload_fits_output_budget = True
            if ddtree_payload_for_tree_schedule is not None:
                flat_len = len(request.spec_token_ids)
                tree_len = len(
                    getattr(ddtree_payload_for_tree_schedule, "tree_token_ids", ())
                )
                tree_num_new_tokens = num_new_tokens + max(0, tree_len - flat_len)
                tree_max_output_tokens = self._ddtree_payload_max_output_tokens(
                    ddtree_payload_for_tree_schedule
                )
                remaining_output_tokens = self._remaining_output_tokens(request)
                threshold = long_prefill_token_threshold
                max_len_tokens = self.max_model_len - 1 - request.num_computed_tokens
                ddtree_payload_fits_output_budget = (
                    tree_max_output_tokens <= remaining_output_tokens
                )
                if (
                    tree_len > flat_len
                    and ddtree_payload_fits_output_budget
                    and (threshold <= 0 or tree_num_new_tokens <= threshold)
                    and tree_num_new_tokens <= token_budget
                    and tree_num_new_tokens <= max_len_tokens
                ):
                    num_new_tokens = tree_num_new_tokens
            if 0 < long_prefill_token_threshold < num_new_tokens:
                num_new_tokens = long_prefill_token_threshold
            is_prefill = request.num_computed_tokens < request.num_prompt_tokens
            if is_prefill and prefill_token_budget is not None:
                if prefill_token_budget == 0:
                    req_index += 1
                    continue
                num_new_tokens = min(num_new_tokens, prefill_token_budget)
            num_new_tokens = min(num_new_tokens, token_budget)

            num_new_tokens = limit_prefill(request.request_id, num_new_tokens)

            # Make sure the input position does not exceed the max model len.
            # This is necessary when using spec decoding.
            num_new_tokens = min(
                num_new_tokens, self.max_model_len - 1 - request.num_computed_tokens
            )

            # Schedule encoder inputs.
            encoder_inputs_to_schedule = None
            external_load_encoder_input: list[int] = []
            new_encoder_compute_budget = encoder_compute_budget
            if request.has_encoder_inputs:
                (
                    encoder_inputs_to_schedule,
                    num_new_tokens,
                    new_encoder_compute_budget,
                    external_load_encoder_input,
                ) = self._try_schedule_encoder_inputs(
                    request,
                    request.num_computed_tokens,
                    num_new_tokens,
                    encoder_compute_budget,
                    shift_computed_tokens=1 if self.use_eagle else 0,
                )

            if self.need_mamba_block_aligned_split:
                num_new_tokens = self._mamba_block_aligned_split(
                    request, num_new_tokens
                )
            if ddtree_payload_for_tree_schedule is not None:
                flat_len = len(request.spec_token_ids)
                tree_len = len(
                    getattr(ddtree_payload_for_tree_schedule, "tree_token_ids", ())
                )
                num_scheduled_spec_tokens = (
                    num_new_tokens
                    + request.num_computed_tokens
                    - request.num_tokens
                    - request.num_output_placeholders
                )
                if num_scheduled_spec_tokens not in (flat_len, tree_len):
                    num_new_tokens -= num_scheduled_spec_tokens - flat_len

            if num_new_tokens == 0:
                # The request cannot be scheduled because one of the following
                # reasons:
                # 1. No new tokens to schedule. This may happen when
                #    (1) PP>1 and we have already scheduled all prompt tokens
                #    but they are not finished yet.
                #    (2) Async scheduling and the request has reached to either
                #    its max_total_tokens or max_model_len.
                # 2. The encoder budget is exhausted.
                # 3. The encoder cache is exhausted.
                # 4. Insufficient budget for a block-aligned chunk in hybrid
                #    models with mamba cache mode \"align\".
                # NOTE(woosuk): Here, by doing `continue` instead of `break`,
                # we do not strictly follow the FCFS scheduling policy and
                # allow the lower-priority requests to be scheduled.
                req_index += 1
                continue

            # Schedule newly needed KV blocks for the request.
            with record_function_or_nullcontext("schedule: allocate_slots"):
                while True:
                    new_blocks = self.kv_cache_manager.allocate_slots(
                        request,
                        num_new_tokens,
                        num_lookahead_tokens=self.num_lookahead_tokens,
                    )

                    if new_blocks is not None:
                        # The request can be scheduled.
                        break

                    # The request cannot be scheduled.
                    victim = (
                        max(self.running, key=lambda r: (r.priority, r.arrival_time))
                        if self.policy == SchedulingPolicy.PRIORITY
                        else self.running[-1]
                    )
                    if victim is request and self._reclaim_idle_sessions(
                        request, scheduled_timestamp, holders=True, beside=request
                    ):
                        # Long-context: rather than preempting itself, the
                        # last runnable request recomputes an idle KV holder.
                        continue
                    # Preempt the lowest-priority request.
                    if self.policy == SchedulingPolicy.PRIORITY:
                        preempted_req = max(
                            self.running,
                            key=lambda r: (r.priority, r.arrival_time),
                        )
                        self.running.remove(preempted_req)
                        if preempted_req in scheduled_running_reqs:
                            preempted_req_id = preempted_req.request_id
                            scheduled_running_reqs.remove(preempted_req)
                            preempted_num_tokens = num_scheduled_tokens.pop(
                                preempted_req_id
                            )
                            token_budget += preempted_num_tokens
                            if (
                                prefill_token_budget is not None
                                and preempted_req.num_computed_tokens
                                < preempted_req.num_prompt_tokens
                            ):
                                prefill_token_budget += preempted_num_tokens
                            req_to_new_blocks.pop(preempted_req_id)
                            scheduled_spec_decode_tokens.pop(preempted_req_id, None)
                            scheduled_ddtree_payloads.pop(preempted_req_id, None)
                            preempted_encoder_inputs = scheduled_encoder_inputs.pop(
                                preempted_req_id, None
                            )
                            if preempted_encoder_inputs:
                                # Restore encoder compute budget if the preempted
                                # request had encoder inputs scheduled in this step.
                                num_embeds_to_restore = sum(
                                    preempted_req.get_num_encoder_embeds(i)
                                    for i in preempted_encoder_inputs
                                )
                                encoder_compute_budget += num_embeds_to_restore
                            req_index -= 1
                    else:
                        preempted_req = self.running.pop()

                    self._preempt_request(preempted_req, scheduled_timestamp)
                    preempted_reqs.append(preempted_req)
                    if preempted_req == request:
                        # No more request to preempt. Cannot schedule this request.
                        break

            if new_blocks is None:
                # Cannot schedule this request.
                break

            # Schedule the request.
            scheduled_running_reqs.append(request)
            request_id = request.request_id
            req_to_new_blocks[request_id] = new_blocks
            num_scheduled_tokens[request_id] = num_new_tokens
            token_budget -= num_new_tokens
            if is_prefill and prefill_token_budget is not None:
                prefill_token_budget -= num_new_tokens
            req_index += 1
            drafts_needed = drafts_needed or not self._drafts_unused(
                request, request.num_computed_tokens, num_new_tokens
            )

            # Speculative decode related.
            if request.spec_token_ids:
                num_scheduled_spec_tokens = (
                    num_new_tokens
                    + request.num_computed_tokens
                    - request.num_tokens
                    - request.num_output_placeholders
                )
                if num_scheduled_spec_tokens > 0:
                    ddtree_payload = self._ddtree_payload_for_tree_schedule(request)
                    ddtree_tree_token_ids = (
                        getattr(ddtree_payload, "tree_token_ids", ())
                        if ddtree_payload is not None
                        else ()
                    )
                    if (
                        ddtree_payload is not None
                        and ddtree_payload_fits_output_budget
                        and num_scheduled_spec_tokens == len(ddtree_tree_token_ids)
                    ):
                        spec_token_ids = list(ddtree_tree_token_ids)
                        scheduled_ddtree_payloads[request_id] = ddtree_payload
                    else:
                        spec_token_ids = list(
                            request.spec_token_ids[:num_scheduled_spec_tokens]
                        )
                    scheduled_spec_decode_tokens[request.request_id] = spec_token_ids
                    if (
                        ddtree_payload is not None
                        and ddtree_payload_fits_output_budget
                        and tuple(spec_token_ids)
                        == getattr(ddtree_payload, "flat_draft_token_ids", ())
                    ):
                        scheduled_ddtree_payloads[request_id] = ddtree_payload

                # New spec tokens will be set in `update_draft_token_ids` before the
                # next step when applicable.
                request.spec_token_ids = []
                self.ddtree_payloads_by_req_id.pop(request_id, None)

            # Encoder-related. Register external loads first: the connector
            # pins a load when it is registered, and a local encode's save may
            # otherwise evict this request's selected hit from the CPU cache.
            if external_load_encoder_input:
                for i in external_load_encoder_input:
                    self.encoder_cache_manager.allocate(request, i)
                    if self.ec_connector is not None:
                        self.ec_connector.update_state_after_alloc(request, i)
            if encoder_inputs_to_schedule:
                scheduled_encoder_inputs[request_id] = encoder_inputs_to_schedule
                # Allocate the encoder cache.
                for i in encoder_inputs_to_schedule:
                    self.encoder_cache_manager.allocate(request, i)
                    if self.ec_connector is not None:
                        self.ec_connector.update_state_after_alloc(request, i)
                encoder_compute_budget = new_encoder_compute_budget

        # Record the LoRAs in scheduled_running_reqs
        scheduled_loras: set[int] = set()
        if self.lora_config:
            scheduled_loras = set(
                req.lora_request.lora_int_id
                for req in scheduled_running_reqs
                if req.lora_request and req.lora_request.lora_int_id > 0
            )
            assert len(scheduled_loras) <= self.lora_config.max_loras

        # Next, schedule the WAITING requests.
        if not preempted_reqs and self._pause_state == PauseState.UNPAUSED:
            step_skipped_waiting = create_request_queue(self.policy)
            # Wait exits : once the queue head cannot allocate,
            # waiting requests that already hold KV (completed async loads,
            # re-queued sessions) go first, so they finish and release it.
            holders_only = False

            while (self.waiting or self.skipped_waiting) and token_budget > 0:
                if len(self.running) == self.max_num_running_reqs:
                    break

                request_queue = self._select_waiting_queue_for_scheduling()
                assert request_queue is not None

                request = request_queue.peek_request()
                request_id = request.request_id

                if holders_only and not self._is_waiting_kv_holder(request):
                    request_queue.pop_request()
                    step_skipped_waiting.prepend_request(request)
                    continue

                # try to promote blocked statuses while traversing skipped queue.
                if self._is_blocked_waiting_status(
                    request.status
                ) and not self._try_promote_blocked_waiting_request(request):
                    if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                        logger.debug(
                            "%s is still in WAITING_FOR_REMOTE_KVS state.",
                            request_id,
                        )
                    request_queue.pop_request()
                    step_skipped_waiting.prepend_request(request)
                    continue

                # A parked KV load already holds blocks and a future runner
                # slot, including after transfer completion. Let it promote,
                # but do not admit additional work into its reserved slot.
                if request not in self._inflight_prefills and (
                    len(self.running)
                    + sum(
                        req.status != RequestStatus.RUNNING
                        for req in self._inflight_prefills
                    )
                    >= self.max_num_running_reqs
                ):
                    request_queue.pop_request()
                    step_skipped_waiting.prepend_request(request)
                    continue

                # Check that adding the request still respects the max_loras
                # constraint.
                if (
                    self.lora_config
                    and request.lora_request
                    and (
                        len(scheduled_loras) == self.lora_config.max_loras
                        and request.lora_request.lora_int_id not in scheduled_loras
                    )
                ):
                    # Scheduling would exceed max_loras, skip.
                    request_queue.pop_request()
                    step_skipped_waiting.prepend_request(request)
                    continue

                num_external_computed_tokens = 0
                load_kv_async = False
                connector_prefix_cache_queries, connector_prefix_cache_hits = 0, 0

                # Get already-cached tokens.
                if request.num_computed_tokens == 0:
                    # A resend during the tail would miss the MTP checkpoint
                    # and start from zero. Defer just this lookup, before
                    # recording any cache metrics. Never assume a hit.
                    if (
                        self.lane is not None
                        and self.lane.mtp_tail
                        and self.kv_cache_manager.enable_caching
                        and request.status == RequestStatus.WAITING
                        and not request.skip_reading_prefix_cache
                        and self.lane.finishing_prefix(
                            request, self.kv_cache_manager.hash_block_size
                        )
                    ):
                        request_queue.pop_request()
                        step_skipped_waiting.prepend_request(request)
                        continue
                    if self.store_metrics is not None:
                        self.store_metrics.begin_lookup(request)
                    elif self.log_stats:
                        request.prefix_cache_attempt += 1
                    # Get locally-cached tokens.
                    new_computed_blocks, num_new_local_computed_tokens = (
                        self.kv_cache_manager.get_computed_blocks(request)
                    )
                    if (
                        self.store_metrics is not None
                        and self.cache_config.enable_prefix_caching
                    ):
                        self.store_metrics.lookup(
                            request,
                            "local",
                            request.num_tokens,
                            num_new_local_computed_tokens,
                        )

                    # A previous capacity rejection did not consume its hit.
                    exact_end = self.kv_cache_manager.coordinator.exact_end
                    exact_end.discard_hit(request.request_id)
                    offload_scheduler = getattr(
                        self.connector, "connector_scheduler", None
                    )
                    if self.connector is None or offload_scheduler is not None:
                        new_computed_blocks, num_new_local_computed_tokens = (
                            self.kv_cache_manager.extend_exact_end(
                                request,
                                new_computed_blocks,
                                num_new_local_computed_tokens,
                            )
                        )
                        if (
                            offload_scheduler is not None
                            and request.request_id in exact_end.hits
                        ):
                            offload_scheduler.skip_external_once(request.request_id)

                    # Get externally-cached tokens if using a KVConnector.
                    if self.connector is not None:
                        # An SSD reservation in the external lookup may reclaim
                        # retired cached bindings; keep the local hits bound.
                        self.kv_cache_manager.keep_hit_pages(new_computed_blocks)
                        ext_tokens, load_kv_async = (
                            self.connector.get_num_new_matched_tokens(
                                request, num_new_local_computed_tokens
                            )
                        )
                        if request.skip_reading_prefix_cache:
                            ext_tokens, load_kv_async = 0, False

                        if ext_tokens is None:
                            if self.store_metrics is not None:
                                self.store_metrics.lookup(
                                    request,
                                    "external",
                                    request.num_tokens - num_new_local_computed_tokens,
                                    0,
                                )
                            ssd = self.host_kv_ssd
                            reason = (
                                "ssd_prefetch"
                                if ssd is not None and ssd.waiting(request.request_id)
                                else "connector"
                            )
                            self._store_retry(request, reason, scheduled_timestamp)
                            # The request cannot be scheduled because
                            # the KVConnector couldn't determine
                            # the number of matched tokens.
                            request_queue.pop_request()
                            step_skipped_waiting.prepend_request(request)
                            continue

                        num_external_computed_tokens = ext_tokens
                        if self.store_metrics is not None:
                            self.store_metrics.prefetch_ready(
                                request, scheduled_timestamp
                            )

                        connector_prefix_cache_queries = (
                            request.num_tokens - num_new_local_computed_tokens
                        )
                        connector_prefix_cache_hits = num_external_computed_tokens
                        if self.store_metrics is not None:
                            self.store_metrics.lookup(
                                request,
                                "external",
                                connector_prefix_cache_queries,
                                connector_prefix_cache_hits,
                            )

                    if (
                        self.connector is not None
                        and offload_scheduler is None
                        and not num_external_computed_tokens
                        and not load_kv_async
                    ):
                        new_computed_blocks, num_new_local_computed_tokens = (
                            self.kv_cache_manager.extend_exact_end(
                                request,
                                new_computed_blocks,
                                num_new_local_computed_tokens,
                            )
                        )

                    # Total computed tokens (local + external).
                    num_computed_tokens = (
                        num_new_local_computed_tokens + num_external_computed_tokens
                    )
                    assert num_computed_tokens <= request.num_tokens

                    # Track first scheduled prefill, not post-preemption repeat prefills
                    if request.prefill_stats is not None:
                        assert num_computed_tokens <= request.num_prompt_tokens
                        request.prefill_stats.set(
                            num_prompt_tokens=request.num_prompt_tokens,
                            num_local_cached_tokens=num_new_local_computed_tokens,
                            num_external_cached_tokens=num_external_computed_tokens,
                        )
                else:
                    # KVTransfer: WAITING reqs have num_computed_tokens > 0
                    # after async KV recvs are completed.
                    new_computed_blocks = self.kv_cache_manager.empty_kv_cache_blocks
                    num_new_local_computed_tokens = 0
                    num_computed_tokens = request.num_computed_tokens

                encoder_inputs_to_schedule = None
                external_load_encoder_input = []
                new_encoder_compute_budget = encoder_compute_budget

                lane_end = None
                lane_checked = False
                if (
                    self.lane is not None
                    and request.status == RequestStatus.WAITING
                    # Or the rest of a request back from a lane job.
                    and (
                        request.num_computed_tokens == 0
                        or request_id in self.lane.returned
                    )
                    and not load_kv_async
                    and not num_external_computed_tokens
                    # An exact-end hit may need a state gather in this step,
                    # which the main runner does after the lane has started.
                    and request.request_id
                    not in self.kv_cache_manager.coordinator.exact_end.hits
                ):
                    lane_end = self.lane.admit(request, num_computed_tokens)
                    lane_checked = True
                    if lane_end == LANE_WAIT:
                        # The host KV hot region cannot lend the job its IDs
                        # while other lane jobs hold theirs: it waits for the
                        # lane at the head of the queue, and no later request
                        # is admitted before it.
                        break
                    if self.lane.deferred:
                        # It waits for the lane (lane full, or the hot region
                        # short while the main path runs) beside the queue;
                        # later requests are still admitted.
                        request_queue.pop_request()
                        step_skipped_waiting.prepend_request(request)
                        continue
                # Use the KV frontier for both new and resumed requests. After
                # the lane's admission: a request waiting for a lane slot does
                # not fetch its encoder outputs before it can use them. Before
                # encode_first: a job that only encodes loads what the
                # connector has.
                if lane_end is not None:
                    assert self.lane is not None
                    self._lane_reads = (
                        num_computed_tokens,
                        lane_end if self.lane.reads_end_input else lane_end - 1,
                    )
                # The host region must hold all of the request's outputs; else
                # it waits (can_admit) before any read is started for it.
                available = (
                    self.ec_connector is None
                    or not request.mm_features
                    or (
                        self.ec_connector.can_admit(request, num_computed_tokens)
                        and self.ec_connector.ensure_cache_available(
                            request, num_computed_tokens
                        )
                    )
                )
                self._lane_reads = None
                if not available:
                    if lane_end is not None:
                        assert self.lane is not None
                        self.lane.withdraw()
                    request_queue.pop_request()
                    step_skipped_waiting.prepend_request(request)
                    continue
                if (
                    lane_end is None
                    and self.lane is not None
                    and request.has_encoder_inputs
                    and not load_kv_async
                    and self.lane.encode_first(request, num_computed_tokens)
                ):
                    # The lane encodes the inputs first (or the request waits
                    # for a lane slot to); the main path encodes none.
                    request_queue.pop_request()
                    if not self.lane.deferred:
                        request.status = RequestStatus.WAITING_FOR_LANE
                    step_skipped_waiting.prepend_request(request)
                    continue

                # Blocks are allocated now; their tokens are computed later.
                parked = load_kv_async or lane_end is not None

                if load_kv_async:
                    # KVTransfer: loading remote KV, do not allocate for new work.
                    assert num_external_computed_tokens > 0
                    num_new_tokens = 0
                elif lane_end is not None:
                    # Prefill lane: the lane computes these tokens.
                    num_new_tokens = lane_end - num_computed_tokens
                else:
                    # Number of tokens to be scheduled.
                    # We use `request.num_tokens` instead of
                    # `request.num_prompt_tokens` to consider the resumed
                    # requests, which have output tokens.
                    num_new_tokens = request.num_tokens - num_computed_tokens
                    if 0 < long_prefill_token_threshold < num_new_tokens:
                        num_new_tokens = long_prefill_token_threshold

                    # chunked prefill has to be enabled explicitly to allow
                    # pooling requests to be chunked
                    if (
                        not self.scheduler_config.enable_chunked_prefill
                        and num_new_tokens > token_budget
                        and not self.is_encoder_only
                    ):
                        # If chunked_prefill is disabled,
                        # we can stop the scheduling here.
                        self._store_retry(request, "budget", scheduled_timestamp)
                        break

                    num_new_tokens = min(num_new_tokens, token_budget)
                    is_prefill = num_computed_tokens < request.num_prompt_tokens
                    if is_prefill and prefill_token_budget is not None:
                        num_new_tokens = min(num_new_tokens, prefill_token_budget)
                        if num_new_tokens == 0:
                            self._store_retry(request, "budget", scheduled_timestamp)
                            request_queue.pop_request()
                            step_skipped_waiting.prepend_request(request)
                            continue
                    assert num_new_tokens > 0
                    if control_mixed_prefill:
                        prefill_remaining[request.request_id] = max(
                            0,
                            max(request.num_prompt_tokens, request.num_tokens - 1)
                            - num_computed_tokens,
                        )
                        num_new_tokens = limit_prefill(
                            request.request_id, num_new_tokens
                        )
                    if num_new_tokens == 0:
                        self._store_retry(request, "budget", scheduled_timestamp)
                        break

                    # Schedule encoder inputs.
                    if request.has_encoder_inputs:
                        (
                            encoder_inputs_to_schedule,
                            num_new_tokens,
                            new_encoder_compute_budget,
                            external_load_encoder_input,
                        ) = self._try_schedule_encoder_inputs(
                            request,
                            num_computed_tokens,
                            num_new_tokens,
                            encoder_compute_budget,
                            shift_computed_tokens=1 if self.use_eagle else 0,
                        )
                        if num_new_tokens == 0:
                            # The request cannot be scheduled.
                            self._store_retry(request, "budget", scheduled_timestamp)
                            break

                # Skip block alignment when setting up async receive (no local work).
                if self.need_mamba_block_aligned_split and not parked:
                    num_new_tokens = self._mamba_block_aligned_split(
                        request,
                        num_new_tokens,
                        num_new_local_computed_tokens,
                        num_external_computed_tokens,
                    )
                    if num_new_tokens == 0:
                        self._store_retry(request, "budget", scheduled_timestamp)
                        break

                # Handles an edge case when P/D Disaggregation
                # is used with Spec Decoding where an
                # extra block gets allocated which
                # creates a mismatch between the number
                # of local and remote blocks.
                limit_lookahead_tokens = parked and self.use_eagle
                effective_lookahead_tokens = (
                    0 if limit_lookahead_tokens else self.num_lookahead_tokens
                )

                # Determine if we need to allocate cross-attention blocks.
                num_encoder_tokens = 0
                if (
                    self.is_encoder_decoder
                    and request.has_encoder_inputs
                    and encoder_inputs_to_schedule
                ):
                    num_encoder_tokens = sum(
                        request.get_num_encoder_embeds(i)
                        for i in encoder_inputs_to_schedule
                    )

                reserved_blocks = 0
                reserved_per_group = None
                num_tokens_to_reserve = 0
                if parked:
                    # Parked transfers cannot be preempted to recover memory.
                    # Protect earlier prefills and this load's first spec step.
                    # A request back from a lane job is among the in-flight
                    # prefills: its own demand is what it allocates now.
                    others = self._inflight_prefills - {request}
                    reserved_blocks = (
                        sum(self._request_remaining_blocks(r) for r in others)
                        + self._spec_decode_step_blocks
                    )
                    # Separate pools must reserve by group even without a
                    # hot-pool ledger. A fixed extra history page can block
                    # the only request when its last page has enough slack.
                    if (
                        self.kv_cache_manager.admission_ledger is not None
                        or self.kv_cache_config.block_segments is not None
                    ):
                        managers = (
                            self.kv_cache_manager.coordinator.single_type_managers
                        )
                        reserved_per_group = [0] * len(managers)
                        for inflight in others:
                            remaining = self._request_remaining_blocks_per_group(
                                inflight
                            )
                            for group_id, count in enumerate(remaining):
                                reserved_per_group[group_id] += count
                        if self.num_spec_tokens:
                            # Ask the allocator for the successor's net demand.
                            # A full-ISL reservation, block slack or allocated
                            # lookahead may already cover the entire margin.
                            spec_successor_tokens = self._spec_successor_tokens(request)
                            num_tokens_to_reserve = min(
                                request.num_tokens
                                + spec_successor_tokens
                                + self.num_lookahead_tokens,
                                self.max_model_len,
                            )
                            logger.debug(
                                "Long-context async reservation: request=%s "
                                "prefill_tokens=%d spec_successor_tokens=%d "
                                "lookahead=%d reserve_tokens=%d",
                                request.request_id,
                                request.num_tokens,
                                spec_successor_tokens,
                                self.num_lookahead_tokens,
                                num_tokens_to_reserve,
                            )

                new_blocks = self.kv_cache_manager.allocate_slots(
                    request,
                    num_new_tokens,
                    num_new_computed_tokens=num_new_local_computed_tokens,
                    new_computed_blocks=new_computed_blocks,
                    num_lookahead_tokens=effective_lookahead_tokens,
                    num_external_computed_tokens=num_external_computed_tokens,
                    delay_cache_blocks=parked,
                    num_encoder_tokens=num_encoder_tokens,
                    full_sequence_must_fit=self.scheduler_reserve_full_isl,
                    reserved_blocks=reserved_blocks,
                    reserved_blocks_per_group=reserved_per_group,
                    num_tokens_to_reserve=num_tokens_to_reserve,
                )

                if new_blocks is None:
                    self._store_retry(request, "capacity", scheduled_timestamp)
                    # The request cannot be scheduled.
                    if lane_end is not None:
                        assert self.lane is not None
                        self.lane.withdraw()

                    # NOTE: we need to untouch the request from the encode cache
                    # manager
                    if request.has_encoder_inputs:
                        self.encoder_cache_manager.free(request)
                    if self._reclaim_waiting_hot_reservations(
                        request, scheduled_timestamp
                    ):
                        continue
                    if holders_only or self._has_waiting_kv_holder(request):
                        holders_only = True
                        request_queue.pop_request()
                        step_skipped_waiting.prepend_request(request)
                        continue
                    if self._reclaim_idle_sessions(request, scheduled_timestamp):
                        continue
                    break

                # KVTransfer: the connector uses this info to determine
                # if a load is needed. Note that
                # This information is used to determine if a load is
                # needed for this request.
                load_abandoned = False
                if self.connector is not None:
                    self.connector.update_state_after_alloc(
                        request,
                        self.kv_cache_manager.get_blocks(request_id),
                        num_external_computed_tokens,
                    )
                    if self.recompute_failed_loads:
                        abandoned = self.connector.take_failed_loads()
                        load_abandoned = request_id in abandoned
                        abandoned.discard(request_id)
                        self._void_failed_loads(abandoned)
                request = request_queue.pop_request()
                if load_abandoned:
                    self._store_retry(request, "connector", scheduled_timestamp)
                    # The connector could not restore a complete prefix after
                    # all and issued no transfer. Park the request as a failed
                    # remote load that already finished: the next step releases
                    # its blocks and schedules it again from its local hit.
                    if not load_kv_async:
                        # Synchronous loads cached their blocks already.
                        self.kv_cache_manager.evict_blocks(
                            {
                                block_id
                                for ids in self.kv_cache_manager.get_block_ids(
                                    request_id
                                )
                                for block_id in ids
                                if block_id
                            }
                        )
                    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
                    step_skipped_waiting.prepend_request(request)
                    request.num_computed_tokens = 0
                    self.failed_recving_kv_req_ids.add(request_id)
                    self.finished_recving_kv_req_ids.add(request_id)
                    self._inflight_prefills.add(request)
                    continue
                self._record_prefix_admission(
                    request,
                    num_new_local_computed_tokens,
                    num_external_computed_tokens,
                    scheduled_timestamp,
                )
                if load_kv_async:
                    # If loading async, allocate memory and put request
                    # into the WAITING_FOR_REMOTE_KV state.
                    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
                    step_skipped_waiting.prepend_request(request)
                    # Set num_computed_tokens even though KVs are not yet loaded.
                    # request.num_computed_tokens will not be used anywhere until
                    # the request finished the KV transfer.
                    #
                    # If a transfer error is reported by the connector,
                    # request.num_computed_tokens will be re-set accordingly in
                    # _update_requests_with_invalid_blocks.
                    #
                    # When the transfer is finished, either successfully or not,
                    # request.num_computed_tokens will correctly reflect the number
                    # of computed tokens.
                    # _update_waiting_for_remote_kv will then cache
                    # only the successfully loaded tokens.
                    request.num_computed_tokens = num_computed_tokens
                    self._inflight_prefills.add(request)
                    continue
                if lane_end is not None:
                    assert self.lane is not None
                    request.status = RequestStatus.WAITING_FOR_LANE
                    step_skipped_waiting.prepend_request(request)
                    request.num_computed_tokens = num_computed_tokens
                    self.lane.issue(
                        request,
                        lane_block_ids(
                            self.kv_cache_manager.get_blocks(request_id),
                            self.kv_cache_config.kv_cache_groups,
                            lane_end,
                            self.lane.mamba_align,
                        ),
                        lane_end,
                    )
                    self._inflight_prefills.add(request)
                    continue

                if self.lane is not None and lane_checked:
                    self.lane.scheduled_on_main_path(request)
                self.running.append(request)
                if self.log_stats:
                    request.record_event(
                        EngineCoreEventType.SCHEDULED, scheduled_timestamp
                    )
                    if self.store_metrics is not None:
                        state = self.store_metrics.state(request)
                        if not state.scheduled:
                            state.scheduled = scheduled_timestamp
                if request.status == RequestStatus.WAITING:
                    scheduled_new_reqs.append(request)
                elif request.status == RequestStatus.PREEMPTED:
                    scheduled_resumed_reqs.append(request)
                else:
                    raise RuntimeError(f"Invalid request status: {request.status}")

                if self.lora_config and request.lora_request:
                    scheduled_loras.add(request.lora_request.lora_int_id)
                req_to_new_blocks[request_id] = self.kv_cache_manager.get_blocks(
                    request_id
                )
                num_scheduled_tokens[request_id] = num_new_tokens
                token_budget -= num_new_tokens
                if (
                    not load_kv_async
                    and is_prefill
                    and prefill_token_budget is not None
                ):
                    prefill_token_budget -= num_new_tokens
                request.status = RequestStatus.RUNNING
                request.num_computed_tokens = num_computed_tokens
                drafts_needed = drafts_needed or not self._drafts_unused(
                    request, num_computed_tokens, num_new_tokens
                )
                if num_computed_tokens + num_new_tokens < request.num_tokens:
                    self._inflight_prefills.add(request)
                # Encoder-related. Register external loads first: the connector
                # pins a load when it is registered, and a local encode's save may
                # otherwise evict this request's selected hit from the CPU cache.
                if external_load_encoder_input:
                    for i in external_load_encoder_input:
                        self.encoder_cache_manager.allocate(request, i)
                        if self.ec_connector is not None:
                            self.ec_connector.update_state_after_alloc(request, i)
                if encoder_inputs_to_schedule:
                    scheduled_encoder_inputs[request_id] = encoder_inputs_to_schedule
                    # Allocate the encoder cache.
                    for i in encoder_inputs_to_schedule:
                        self.encoder_cache_manager.allocate(request, i)
                        if self.ec_connector is not None:
                            self.ec_connector.update_state_after_alloc(request, i)
                    encoder_compute_budget = new_encoder_compute_budget

            # re-queue requests skipped in this pass ahead of older skipped items.
            if step_skipped_waiting:
                self.skipped_waiting.prepend_requests(step_skipped_waiting)
            if holders_only and not self.running:
                # Every KV holder was refused too and nothing runs: recompute
                # one holder so the next step can make progress .
                self._reclaim_idle_sessions(None, scheduled_timestamp, holders=True)

        # Check if the scheduling constraints are satisfied.
        total_num_scheduled_tokens = sum(num_scheduled_tokens.values())
        assert total_num_scheduled_tokens <= self.max_num_scheduled_tokens

        assert token_budget >= 0
        assert len(self.running) <= self.max_num_running_reqs
        # Since some requests in the RUNNING queue may not be scheduled in
        # this step, the total number of scheduled requests can be smaller than
        # len(self.running).
        assert len(scheduled_new_reqs) + len(scheduled_resumed_reqs) + len(
            scheduled_running_reqs
        ) <= len(self.running)

        # Get the longest common prefix among all requests in the running queue.
        # This can be potentially used for cascade attention.
        num_common_prefix_blocks = [0] * len(self.kv_cache_config.kv_cache_groups)
        with record_function_or_nullcontext("schedule: get_num_common_prefix_blocks"):
            if self.running:
                any_request_id = self.running[0].request_id
                num_common_prefix_blocks = (
                    self.kv_cache_manager.get_num_common_prefix_blocks(any_request_id)
                )

        # Construct the scheduler output.
        if self.use_v2_model_runner:
            scheduled_new_reqs.extend(scheduled_resumed_reqs)
            scheduled_resumed_reqs.clear()
            new_reqs_data = [
                NewRequestData.from_request(
                    req,
                    req_to_new_blocks[req.request_id].get_block_ids(),
                    req._all_token_ids,
                )
                for req in scheduled_new_reqs
            ]
            # While the lane is the instance's encoder only lane jobs, which
            # carry their own request data, encode: the main path's workers
            # get no pixels. EngineCore may drop the lane after start-up.
            if not self.send_worker_pixels or (
                self.lane is not None and self.lane.encodes_to_host
            ):
                for req_data in new_reqs_data:
                    req_data.mm_features = _without_pixels(req_data.mm_features)
        else:
            new_reqs_data = [
                NewRequestData.from_request(
                    req, req_to_new_blocks[req.request_id].get_block_ids()
                )
                for req in scheduled_new_reqs
            ]

        with record_function_or_nullcontext("schedule: make_cached_request_data"):
            cached_reqs_data = self._make_cached_request_data(
                scheduled_running_reqs,
                scheduled_resumed_reqs,
                num_scheduled_tokens,
                scheduled_spec_decode_tokens,
                req_to_new_blocks,
            )

        # Record the request ids that were scheduled in this step (MRV1-only).
        if not self.use_v2_model_runner:
            self.prev_step_scheduled_req_ids.clear()
            self.prev_step_scheduled_req_ids.update(num_scheduled_tokens.keys())

        new_block_ids_to_zero = (
            (self.kv_cache_manager.take_new_block_ids() or None)
            if self.needs_kv_cache_zeroing
            else None
        )
        # A Mamba ``align`` table is not append-only. Drain exact committed
        # boundary-state block IDs before the connector builds store jobs.
        boundary_state_offloads = self.kv_cache_manager.take_boundary_state_offloads()
        exact_end = self.kv_cache_manager.coordinator.exact_end
        mamba_state_gathers = exact_end.pending_gathers
        exact_end.pending_gathers = []

        num_spec_tokens_to_schedule = self.num_spec_tokens
        if self.dynamic_sd_lookup is not None and num_scheduled_tokens:
            num_spec_tokens_to_schedule = self.dynamic_sd_lookup[
                len(num_scheduled_tokens)
            ]
        if (
            self._adaptive_mtp_depths
            and len(num_scheduled_tokens) == 1
            and scheduled_running_reqs
        ):
            # Only a scheduled resident can use adaptive depth. Its computed
            # count still excludes this step, so replay is easy to distinguish.
            req = scheduled_running_reqs[0]
            depth = self._adaptive_mtp_depths.get(req.request_id)
            if (
                depth is not None
                and req.num_output_tokens > 0
                and req.num_computed_tokens >= req.num_tokens - 1
            ):
                # The current target inputs already contain the previous proposal.
                num_spec_tokens_to_schedule = min(
                    num_spec_tokens_to_schedule, depth.depth
                )
        if self.exact_end_draft_threshold is not None:
            # Only now is the DSD width for the final batch known.
            next_threshold = min(
                self.exact_end_draft_threshold, num_spec_tokens_to_schedule
            )
            drafts_needed = any(
                not self._drafts_unused(
                    self.requests[rid],
                    self.requests[rid].num_computed_tokens,
                    num_new_tokens,
                    next_threshold,
                )
                for rid, num_new_tokens in num_scheduled_tokens.items()
            )

        scheduler_output = SchedulerOutput(
            scheduled_new_reqs=new_reqs_data,
            scheduled_cached_reqs=cached_reqs_data,
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=total_num_scheduled_tokens,
            mixed_prefill_tokens=(
                sum(
                    min(n, prefill_remaining.get(rid, 0))
                    for rid, n in num_scheduled_tokens.items()
                )
                if control_mixed_prefill
                else 0
            ),
            mixed_decode_tokens=(
                sum(
                    n
                    for rid, n in num_scheduled_tokens.items()
                    if rid in resident_tokens
                )
                if control_mixed_prefill
                else 0
            ),
            mixed_prefill_budget=(
                self.mixed_prefill_budget.tokens if control_mixed_prefill else 0
            ),
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
            num_spec_tokens_to_schedule=num_spec_tokens_to_schedule,
            skip_drafts=not drafts_needed,
            scheduled_ddtree_payloads=scheduled_ddtree_payloads or None,
            scheduled_encoder_inputs=scheduled_encoder_inputs,
            num_common_prefix_blocks=num_common_prefix_blocks,
            preempted_req_ids=self._pending_preempted_req_ids,
            # finished_req_ids is an existing state in the scheduler,
            # instead of being newly scheduled in this step.
            # It contains the request IDs that are finished in between
            # the previous and the current steps.
            finished_req_ids=self.finished_req_ids,
            free_encoder_mm_hashes=self.encoder_cache_manager.get_freed_mm_hashes(),
            new_block_ids_to_zero=new_block_ids_to_zero,
            mamba_state_gathers=mamba_state_gathers,
            boundary_state_offloads=(
                boundary_state_offloads if self.connector is not None else None
            ),
        )
        if self.lane is not None:
            scheduler_output.lane_jobs = self.lane.take_jobs()
            # Publish a snapshot, including on a finish-only step. Keep the
            # abort visible until every rank has reported the job.
            if self.lane.jobs:
                scheduler_output.aborted_lane_job_ids = tuple(
                    jid
                    for jid, state in self.lane.jobs.items()
                    # Encoder loads and saves were reserved at dispatch.
                    # Let those jobs deliver all their transfer receipts.
                    if state.aborted and state.job.ec_metadata is None
                )
            # The worker samples main_load on submission, including zero. A
            # step that schedules none of the running requests (one still
            # in flight, say) leaves them load: the lane's tier follows the
            # requests the main path has, not one step's batch.
            scheduler_output.num_main_requests = len(self.running)
            self.lane.main_idle = not num_scheduled_tokens

        # NOTE(Kuntai): this function is designed for multiple purposes:
        # 1. Plan the KV cache store
        # 2. Wrap up all the KV cache load / save ops into an opaque object
        # 3. Clear the internal states of the connector
        if self.connector is not None:
            meta = self._build_kv_connector_meta(self.connector, scheduler_output)
            scheduler_output.kv_connector_metadata = meta

        if host_pool is not None:
            from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
                OffloadingConnectorMetadata,
            )
            from vllm.v1.kv_offload.base import GPULoadStoreSpec
            from vllm.v1.kv_offload.host.page_table import HostKVStep
            from vllm.v1.kv_offload.host.receive import HostReceiveSpec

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
            arbiter_epoch = self._value_arbiter_step()
            # Roles after job tracking: an ID with an in-flight transfer is
            # held, never donated to the hot region this step.
            roles = host_pool.finish_roles()
            scheduler_output.host_kv = HostKVStep(
                self.current_step,
                list(host_pool.binding_updates.items()),
                tickets,
                donate=roles.donate,
                claim=roles.claim,
                lend=roles.lend,
                unlend=roles.unlend,
                hot_slots=roles.hot_slots,
                floor_slots=roles.floor_slots,
                requests=self._host_kv_batch(num_scheduled_tokens)
                if host_pool.elastic
                else {},
                arbiter_epoch=arbiter_epoch,
            )
            host_pool.binding_updates.clear()
            scheduler_output.new_block_ids_to_zero = host_pool.filter_zero_ids(
                scheduler_output.new_block_ids_to_zero
            )

        self._pending_preempted_req_ids = set()

        # Exact source IDs are scheduler-side connector inputs only.
        scheduler_output.boundary_state_offloads = None

        # Build the connector meta for ECConnector
        if self.ec_connector is not None:
            ec_meta: ECConnectorMetadata = self.ec_connector.build_connector_meta(
                scheduler_output
            )
            scheduler_output.ec_connector_metadata = ec_meta

        with record_function_or_nullcontext("schedule: update_after_schedule"):
            self._update_after_schedule(scheduler_output)
        # A lookup can be deferred before allocation (budget, encoder or an
        # asynchronous tier). Only admitted requests retain host prefix pins.
        host_hits = self.kv_cache_manager.host_kv_hits
        if host_hits is not None:
            host_hits.release_uncommitted()
        arbiter = self.value_arbiter
        if (
            arbiter is not None
            and getattr(getattr(arbiter, "config", None), "busy_time", False)
            and self._value_busy.has_work(scheduler_output)
        ):
            # The worker dispatch boundary. Concurrent batches share one busy
            # interval; each output owns only time since the previous output.
            self._value_busy.start(self.current_step, time.monotonic())
            arbiter.mark_busy(self.current_step)
        if store_cpu_start:
            self._store_schedule_cpu[id(scheduler_output)] = (
                time.thread_time_ns() - store_cpu_start
            )
        return scheduler_output

    def _store_retry(self, request: Request, reason: str, timestamp: float) -> None:
        metrics = getattr(self, "store_metrics", None)
        if metrics is not None:
            metrics.retry(request, reason, timestamp)

    def _record_prefix_admission(
        self, request: Request, local: int, external: int, now: float
    ) -> None:
        if not self.log_stats:
            return
        if request.prefix_cache_recorded_attempt == request.prefix_cache_attempt:
            return
        request.prefix_cache_recorded_attempt = request.prefix_cache_attempt
        if self.log_stats:
            stats = self.kv_cache_manager.prefix_cache_stats
            if (
                stats is not None
                and self.cache_config.enable_prefix_caching
                and not request.skip_reading_prefix_cache
            ):
                stats.record(request.num_tokens, local, request.num_preemptions > 0)
            stats = self.connector_prefix_cache_stats
            if (
                stats is not None
                and request.num_tokens > local
                and not request.skip_reading_prefix_cache
            ):
                stats.record(
                    request.num_tokens - local, external, request.num_preemptions > 0
                )
        if self.store_metrics is not None:
            self.store_metrics.admit(
                request,
                local,
                external,
                self.host_history_pool is not None,
                now,
                local_query=self.cache_config.enable_prefix_caching
                and not request.skip_reading_prefix_cache,
                external_query=self.connector is not None
                and not request.skip_reading_prefix_cache,
            )

    def _init_value_arbiter(self) -> None:
        """value arbitration: bounded value feedback on T_idx, only for the shared
        region
        with ``long_context_kv.value_arbitration`` (otherwise T_idx keeps the
        shared hot region default split and nothing here runs)."""
        pool = self.host_history_pool
        ledger = self.kv_cache_manager.admission_ledger
        if (
            pool is None
            or not pool.elastic
            or ledger is None
            or not ledger.plan.value_shadow
        ):
            return
        from vllm.v1.core.value_arbiter import ArbiterConfig, ValueArbiter

        settings = self.vllm_config.kernel_config.long_context_kv
        config = ArbiterConfig.from_settings(
            settings.value_arbitration, settings.value_arbiter_settings
        )
        if not config.enabled:
            return
        geo = ledger.plan.geometry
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
        self.value_arbiter = arbiter
        pool.value_observer = arbiter.on_index_evicted
        scheduler = getattr(self.connector, "connector_scheduler", None)
        if scheduler is not None:
            scheduler.value_restore_hook = self._value_restore

    def _value_restore(self, txn) -> None:
        """A receive every rank completed without a failure: its NEW_LOAD
        entries copied index pages host -> GPU (keyed like evictions: the
        canonical page's offload key)."""
        pool = self.host_history_pool
        arbiter = getattr(self, "value_arbiter", None)
        if txn.cancelled or pool is None or arbiter is None:
            return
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

    def _value_arbiter_step(self) -> int | None:
        """Per host-KV step, before the roles are finished: register the
        step, evaluate closed windows (value donations join this step's
        roles) and return the worker's shadow epoch."""
        arbiter = getattr(self, "value_arbiter", None)
        if arbiter is None:
            return None
        now = time.monotonic()
        last, self._value_step_clock = self._value_step_clock, now
        epoch = arbiter.begin_step(
            self.current_step,
            None
            if getattr(getattr(arbiter, "config", None), "busy_time", False)
            or last is None
            else now - last,
        )
        assert self.host_history_pool is not None
        arbiter.end_step(
            self.current_step,
            completed_step=self.host_history_pool.host_pages.watermark,
        )
        return epoch

    def _host_kv_batch(
        self, num_scheduled_tokens: dict[str, int]
    ) -> dict[str, tuple[int, int, int]]:
        """shared hot region planner inputs: rows, G_q at the length after this step and
        the
        decode/prefill class. Runs before the computed-token update."""
        from vllm.models.qwen4_exp.nvidia.host_kv.planning import history_groups

        ledger = self.kv_cache_manager.admission_ledger
        assert ledger is not None
        geo = ledger.plan.geometry
        dcp, interleave = geo.dcp_world_size, geo.dcp_interleave
        out = {}
        for req_id, rows in num_scheduled_tokens.items():
            request = self.requests[req_id]
            length = min(request.num_computed_tokens + rows, geo.max_model_len)
            groups = history_groups(length, dcp, interleave, geo.hot_group_tokens)
            kind = 0 if rows <= geo.decode_rows_per_request else 1
            out[req_id] = (rows, groups, kind)
        return out

    def _build_kv_connector_meta(
        self, connector: KVConnectorBase_V1, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        return connector.build_connector_meta(scheduler_output)

    def _is_waiting_kv_holder(self, request: Request) -> bool:
        """A waiting request that holds KV and can run without a lookup."""
        if (
            self.kv_cache_manager.admission_ledger is None
            and not self.kv_cache_manager.holds_blocks(request.request_id)
        ):
            # Without the ledger ask the KV cache manager directly: encode-only
            # lane jobs, new arrivals and requests whose blocks were freed on
            # preemption hold none.
            return False
        if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
            return request.request_id in self.finished_recving_kv_req_ids
        if request.status == RequestStatus.WAITING_FOR_LANE:
            # A settled lane job's request holds its blocks and goes back to
            # the main path without a lookup.
            return self.lane is not None and self.lane.settled(request)
        return (
            request.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
            and request.num_computed_tokens > 0
        )

    def _has_waiting_kv_holder(self, blocked: Request) -> bool:
        # Without the long-context ledger only lane prefills count: the
        # arrival-order queue choice can put a request before one.
        if self.kv_cache_manager.admission_ledger is None and self.lane is None:
            return False
        return any(
            peer is not blocked and self._is_waiting_kv_holder(peer)
            for peer in itertools.chain(self.waiting, self.skipped_waiting)
        )

    def _reclaim_idle_sessions(
        self,
        request: Request | None,
        timestamp: float,
        *,
        holders: bool = False,
        beside: Request | None = None,
    ) -> bool:
        """load regression for GPU, HOST and STATE refusals: with nothing running,
        nothing
        else can release KV, so recompute one idle KV-holding peer and retry.

        Only peers without in-flight tokens. Promoted loads and re-queued
        partial prefills (``holders``) are reclaimed only after every holder
        was refused, or instead of the last running request (``beside``)
        preempting itself; parked loads still waiting for their transfer
        never."""
        if self.kv_cache_manager.admission_ledger is None or any(
            r is not beside for r in self.running
        ):
            return False
        for peer in reversed(list(self.requests.values())):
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
                or (peer in self._inflight_prefills and not holders)
            ):
                continue
            self._preempt_request(peer, timestamp, enqueue=False)
            logger.debug(
                "Long-context idle reclamation: request=%s peer=%s",
                None if request is None else request.request_id,
                peer.request_id,
            )
            return True
        return False

    def _reclaim_waiting_hot_reservations(
        self, request: Request, timestamp: float
    ) -> bool:
        """Let the queue head grow by recomputing idle sessions when needed."""
        ledger = self.kv_cache_manager.admission_ledger
        if ledger is None:
            return False
        from vllm.v1.core.long_context_kv import HOT

        empty_demand = [0] * len(ledger.group_domains)
        if ledger.blocking_domain(request, empty_demand) != HOT:
            return False
        reclaimed = 0
        for peer in reversed(list(self.requests.values())):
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
            self._preempt_request(peer, timestamp, enqueue=False)
            reclaimed += 1
            if ledger.blocking_domain(request, empty_demand) != HOT:
                break
        if reclaimed:
            logger.debug(
                "Long-context HOT reclamation: request=%s peers=%d "
                "hot_used=%d hot_capacity=%d",
                request.request_id,
                reclaimed,
                ledger.hot_used,
                ledger.plan.hot_pool_groups,
            )
        return reclaimed > 0

    def _preempt_request(
        self, request: Request, timestamp: float, *, enqueue: bool = True
    ) -> None:
        """Release KV for recomputation, optionally enqueueing a running request.

        Running callers remove the request from the running queue first.
        Idle-session reclamation keeps its existing waiting queue membership.
        """
        waiting_for_input = request.status == RequestStatus.WAITING_FOR_STREAMING_REQ
        if enqueue:
            assert request.status == RequestStatus.RUNNING
        else:
            # Queue membership and the streaming-input wait count stay intact.
            assert request.status in (
                RequestStatus.WAITING,
                RequestStatus.PREEMPTED,
                RequestStatus.WAITING_FOR_STREAMING_REQ,
            )
            # A continuing input stream can still have discarded frames
            # from the stopped turn. Their outputs are ignored on arrival.
            assert request.num_in_flight_tokens == request.num_stale_in_flight_tokens
        self._pending_preempted_req_ids.add(request.request_id)
        offload = getattr(self.connector, "connector_scheduler", None)
        preempt_unified = getattr(offload, "preempt_unified_request", None)
        if preempt_unified is not None:
            preempt_unified(request.request_id)
        host_pool = getattr(self, "host_history_pool", None)
        if host_pool is not None:
            host_pool.cancel_scheduled(request.request_id)
        self.kv_cache_manager.free(request)
        self.encoder_cache_manager.free(request)
        if self.ec_connector is not None:
            # Give back the host entries the request pinned: requests waiting
            # with pins could each keep out what another lacks. Admitted
            # again, it pins those still there and has the rest encoded
            # (encode_first). Loads in flight hold pins of their own.
            self.ec_connector.unpin_request(request, request.num_tokens)
        self._inflight_prefills.discard(request)
        if self.lane is not None:
            self.lane.returned.discard(request.request_id)
        if not waiting_for_input:
            request.status = RequestStatus.PREEMPTED
        request.num_computed_tokens = 0
        if request.spec_token_ids:
            request.spec_token_ids = []
        request.num_preemptions += 1
        if self.store_metrics is not None:
            self.store_metrics.preempt(request, timestamp)
        request.prefix_cache_attempt += 1
        if self.log_stats:
            request.record_event(EngineCoreEventType.PREEMPTED, timestamp)

        # Put the request back to the waiting queue.
        if enqueue:
            self.waiting.prepend_request(request)

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        # Advance the number of computed tokens for the request AFTER
        # the request is scheduled.
        # 1. The scheduler_output of the current step has to include the
        #    original number of scheduled tokens to determine input IDs.
        # 2. Advance the number of computed tokens here allowing us to
        #    schedule the prefill request again immediately in the next
        #    scheduling step.
        # 3. If some tokens (e.g. spec tokens) are rejected later, the number of
        #    computed tokens will be adjusted in update_from_output.
        num_scheduled_tokens = scheduler_output.num_scheduled_tokens
        for req_id, num_scheduled_token in num_scheduled_tokens.items():
            request = self.requests[req_id]
            request.num_computed_tokens += num_scheduled_token
            request.num_in_flight_tokens += num_scheduled_token
            request.is_prefill_chunk = request.num_computed_tokens < (
                request.num_tokens + request.num_output_placeholders
            )
            if not request.is_prefill_chunk:
                if request.use_structured_output:
                    scheduler_output.has_structured_output_requests = True
                    if scheduler_output.structured_output_req_ids is None:
                        scheduler_output.structured_output_req_ids = set()
                    scheduler_output.structured_output_req_ids.add(req_id)
                self._inflight_prefills.discard(request)

        # Snapshot block IDs for routed experts before forward starts.
        # A concurrent schedule() may preempt requests and free blocks
        # before update_from_output runs; the snapshot survives that.
        # Use update() to preserve entries from the previous step that
        # have not yet been consumed by update_from_output (async
        # scheduling may call _update_after_schedule again before the
        # prior update_from_output runs).
        if self.enable_return_routed_experts:
            gid = self.routed_experts_mgr.attn_gid
            self._re_block_ids.update(
                {
                    rid: self.kv_cache_manager.get_blocks(rid).get_block_ids()[gid]
                    for rid in num_scheduled_tokens
                }
            )

        # Clear the finished request IDs.
        # NOTE: We shouldn't do self.finished_req_ids.clear() here because
        # it will also affect the scheduler output.
        self.finished_req_ids = set()

    def _update_request_as_session(
        self,
        session: Request,
        update: StreamingUpdate,
        kept_tokens: int | None = None,
    ) -> None:
        """
        Updates the waiting session with the next streaming update.

        Discards the last sampled output token from the prior input chunk.
        """

        # Current streaming input behaviour: Keep only computed output tokens
        # (discard final sampled output token).
        num_computed_tokens = session.num_computed_tokens
        if kept_tokens is not None:
            # The turn's final frame stopped a session preempted while that
            # frame was in flight: its history ends before the final sampled
            # token, though all of its KV is recomputed.
            num_computed_tokens = kept_tokens
        elif (
            session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
            and num_computed_tokens == 0
        ):
            # An idle session released its KV (for a peer's growth, or it was
            # preempted while its final frame was in flight). Its accepted
            # input/output history still ends just before the final sampled
            # token, even though all KV must now be recomputed.
            num_computed_tokens = session.num_tokens - 1
        kept_output_tokens = session._all_token_ids[
            session.num_prompt_tokens : num_computed_tokens
        ]
        del session._all_token_ids[num_computed_tokens:]
        # A shifted draft row can include the discarded token in the
        # preceding block's key. Rehash it with the new input as well.
        shifted = (
            self.use_eagle
            and self.vllm_config.model_config.hf_config.model_type == "mistral5_nano"
        )
        kept_hash_tokens = max(0, num_computed_tokens - int(shifted))
        del session.block_hashes[
            kept_hash_tokens // self.kv_cache_manager.hash_block_size :
        ]
        session._output_token_ids.clear()
        assert session.prompt_token_ids is not None
        # Extend prompt with kept output tokens.
        session.prompt_token_ids.extend(kept_output_tokens)

        if update.mm_features:
            base = session.num_tokens
            for mm_feature in update.mm_features:
                mm_feature.mm_position = replace(
                    mm_feature.mm_position, offset=mm_feature.mm_position.offset + base
                )
            session.mm_features.extend(update.mm_features)

        session._all_token_ids.extend(update.prompt_token_ids or ())
        session.prompt_token_ids.extend(update.prompt_token_ids or ())
        # Update block hashes for the new tokens.
        session.update_block_hashes()
        session.num_prompt_tokens = len(session.prompt_token_ids)
        session.arrival_time = update.arrival_time
        session.sampling_params = update.sampling_params
        if session.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
            self.num_waiting_for_streaming_input -= 1
        session.status = RequestStatus.WAITING
        if shifted and session.num_computed_tokens:
            # The last draft row embeds the discarded sample. Re-enter
            # through prefix lookup to restore both history and GDP from
            # a safe checkpoint, including when the row is mid-page.
            self._preempt_request(session, time.monotonic(), enqueue=False)

        if self.log_stats:
            session.record_event(EngineCoreEventType.QUEUED)

    def _make_cached_request_data(
        self,
        running_reqs: list[Request],
        resumed_reqs: list[Request],
        num_scheduled_tokens: dict[str, int],
        spec_decode_tokens: dict[str, list[int]],
        req_to_new_blocks: dict[str, KVCacheBlocks],
    ) -> CachedRequestData:
        req_ids: list[str] = []
        new_token_ids: list[list[int]] = []
        new_block_ids: list[tuple[list[int], ...] | None] = []
        all_token_ids: dict[str, list[int]] = {}
        num_computed_tokens: list[int] = []
        num_output_tokens: list[int] = []
        resumed_req_ids = set()
        qwen_reasoning_eos_ended_req_ids: set[str] | None = None

        num_running_reqs = len(running_reqs)
        for idx, req in enumerate(itertools.chain(running_reqs, resumed_reqs)):
            req_id = req.request_id
            req_ids.append(req_id)
            if req.qwen_reasoning_eos_ended:
                if qwen_reasoning_eos_ended_req_ids is None:
                    qwen_reasoning_eos_ended_req_ids = set()
                qwen_reasoning_eos_ended_req_ids.add(req_id)
            # NOTE: In PP+async scheduling, we consume token ids via a direct GPU
            # broadcast path (`input_batch.prev_sampled_token_ids`), so we can
            # omit this payload.
            if self.use_pp and not self.scheduler_config.async_scheduling:
                # When using PP, the scheduler sends the sampled tokens back,
                # because there's no direct communication between the first-
                # stage worker and the last-stage worker. Otherwise, we don't
                # need to send the sampled tokens back because the model runner
                # will cache them.
                num_tokens = num_scheduled_tokens[req_id] - len(
                    spec_decode_tokens.get(req_id, ())
                )
                token_ids = req.all_token_ids[
                    req.num_computed_tokens : req.num_computed_tokens + num_tokens
                ]
                new_token_ids.append(token_ids)
            if idx >= num_running_reqs:
                resumed_req_ids.add(req_id)
            # MRV1-only: the V2 model runner keeps its own token history and
            # receives resumed requests as new requests, so it never reads this.
            if not self.use_v2_model_runner:  # noqa: SIM102
                if req_id not in self.prev_step_scheduled_req_ids:
                    all_token_ids[req_id] = req.all_token_ids.copy()
            new_block_ids.append(
                req_to_new_blocks[req_id].get_block_ids(allow_none=True)
            )
            num_computed_tokens.append(req.num_computed_tokens)
            num_output_tokens.append(
                req.num_output_tokens + req.num_output_placeholders
            )

        return CachedRequestData(
            req_ids=req_ids,
            resumed_req_ids=resumed_req_ids,
            new_token_ids=new_token_ids,
            all_token_ids=all_token_ids,
            new_block_ids=new_block_ids,
            num_computed_tokens=num_computed_tokens,
            num_output_tokens=num_output_tokens,
            qwen_reasoning_eos_ended_req_ids=qwen_reasoning_eos_ended_req_ids,
        )

    @staticmethod
    def _tokens_before_encoder_input(
        num_computed_tokens: int, start_pos: int, shift_computed_tokens: int
    ) -> int:
        """Decoder tokens to schedule when the encoder input at `start_pos`
        cannot be scheduled in this step.

        Normally stop `shift_computed_tokens` early, so the EAGLE/MTP drafter
        lookahead does not reach the encoder input either. If the request
        already stands within the shift before `start_pos`, that would be zero
        tokens, and the same state would repeat on every step (e.g. an
        adjacent previous item still holds the encoder cache until its last
        token is computed). Then compute the remaining tokens before the item;
        the drafter embeds the lookahead position as a plain placeholder token.
        """
        num_new_tokens = start_pos - (num_computed_tokens + shift_computed_tokens)
        if num_new_tokens <= 0 and num_computed_tokens < start_pos:
            return start_pos - num_computed_tokens
        return max(0, num_new_tokens)

    def _reject_on_missing_encoder_input(self, request: Request, input_id: int) -> bool:
        """Fail a request whose item would be encoded here with no input.

        A metadata-only item (the consumer side of EPD) can only be served from
        the EC connector or from transferred KV. When neither covers it, such as
        an EC miss or a KV consumer recomputing a failed load, scheduling a
        local encode would hand the model no pixels and kill the engine core.
        """
        mm_config = self.vllm_config.model_config.multimodal_config
        if (
            mm_config is None
            or not mm_config.allow_missing_mm_embeddings
            or self.is_encoder_decoder
        ):
            return False
        if self._ec_metadata_resolver is None:
            self._ec_metadata_resolver = PlaceholderMetadataResolver(
                self.vllm_config.model_config
            )
        feature = request.mm_features[input_id]
        if self._ec_metadata_resolver.has_encoder_input(feature):
            return False
        logger.warning(
            "Request %s input %d (identifier %r) has only placeholder metadata "
            "and neither the EC connector nor transferred KV covers it; failing "
            "the request instead of encoding it with no input.",
            request.request_id,
            input_id,
            feature.identifier,
        )
        self.missing_encoder_input_reqs.add(request.request_id)
        return True

    def _main_encoder_hit(self, request: Request, input_id: int) -> int | None:
        """The EC connector's view of the main encoder cache: a hit there
        spares fetching the input, but only for the main path. An input in
        the tokens a lane job is being admitted for reads (``_lane_reads``,
        the last included) is read with the lane's own encoder cache, so it
        counts as a miss."""
        if self._lane_reads is not None:
            start, end = self._lane_reads
            pos = request.mm_features[input_id].mm_position
            if pos.offset <= end and pos.offset + pos.length > start:
                return None
        return self.encoder_cache_manager.get_cached_num_encoder_embeds(
            request, input_id
        )

    def _try_schedule_encoder_inputs(
        self,
        request: Request,
        num_computed_tokens: int,
        num_new_tokens: int,
        encoder_compute_budget: int,
        shift_computed_tokens: int = 0,
    ) -> tuple[list[int], int, int, list[int]]:
        """
        Determine which encoder inputs need to be scheduled in the current step,
        and update `num_new_tokens` and encoder token budget accordingly.

        An encoder input will be scheduled if:
        - Its output tokens overlap with the range of tokens being computed
        in this step, i.e.,
        [num_computed_tokens, num_computed_tokens + num_new_tokens).
        - It is not already computed and stored in the encoder cache.
        - It is not exist on remote encoder cache (via ECConnector)
        - There is sufficient encoder token budget to process it.
        - The encoder cache has space to store it.

        If an encoder input cannot be scheduled due to cache or budget
        limitations, the method adjusts `num_new_tokens` to schedule only the
        decoder tokens up to just before the unschedulable encoder input.

        Note that num_computed_tokens includes both locally cached
        blocks and externally cached blocks (via KVConnector).
        """
        if num_new_tokens == 0 or not request.has_encoder_inputs:
            return [], num_new_tokens, encoder_compute_budget, []
        encoder_inputs_to_schedule: list[int] = []
        mm_features = request.mm_features
        assert mm_features is not None
        assert len(mm_features) > 0
        external_load_encoder_input = []

        # NOTE: since scheduler operates on the request level (possibly with
        # multiple encoder inputs per request), we need to create temporary
        # trackers for accounting at the encoder input level.
        mm_hashes_to_schedule = set()
        num_embeds_to_schedule = 0
        encoder_window_end = num_computed_tokens + num_new_tokens

        for i, mm_feature in enumerate(mm_features):
            start_pos = mm_feature.mm_position.offset
            num_encoder_tokens = mm_feature.mm_position.length
            num_encoder_embeds = mm_feature.mm_position.get_num_embeds()
            item_identifier = mm_feature.identifier

            # The encoder output is needed if the two ranges overlap:
            # [num_computed_tokens, num_computed_tokens + num_new_tokens) and
            # [start_pos, start_pos + num_encoder_tokens)
            if start_pos >= encoder_window_end + shift_computed_tokens:
                # The encoder input is not needed in this step.
                break

            if self.is_encoder_decoder and num_computed_tokens > 0:
                assert start_pos == 0, (
                    "Encoder input should be processed at the beginning of "
                    "the sequence when encoder-decoder models are used."
                )
                # Encoder input has already been computed
                # The calculation here is a bit different. We don't turn encoder
                # output into tokens that get processed by the decoder and
                # reflected in num_computed_tokens. Instead, start_pos reflects
                # the position where we need to ensure we calculate encoder
                # inputs. This should always be 0 to ensure we calculate encoder
                # inputs before running the decoder.  Once we've calculated some
                # decoder tokens (num_computed_tokens > 0), then we know we
                # already calculated encoder inputs and can skip here.
                continue
            elif start_pos + num_encoder_tokens <= num_computed_tokens:
                # The encoder input is already computed and stored
                # in the decoder's KV cache.
                continue

            if not self.is_encoder_decoder:
                # We are not using the encoder cache for encoder-decoder models,
                # yet.
                if item_identifier in mm_hashes_to_schedule:
                    # The same encoder input has already been scheduled in the
                    # current step.
                    continue

                if self.encoder_cache_manager.check_and_update_cache(request, i):
                    # The encoder input is already computed and cached from a
                    # previous step.
                    continue

            # If no encoder input chunking is allowed, we do not want to
            # partially schedule a multimodal item. If the scheduled range would
            # only cover part of the mm input, roll back to before the mm item.
            if (
                self.scheduler_config.disable_chunked_mm_input
                and num_computed_tokens < start_pos
                and (num_computed_tokens + num_new_tokens)
                < (start_pos + num_encoder_tokens)
            ):
                # Account for EAGLE shift when rolling back to avoid
                # encoder cache miss. This ensures the scheduled range
                # stops before start_pos even with the shift.
                num_new_tokens = self._tokens_before_encoder_input(
                    num_computed_tokens, start_pos, shift_computed_tokens
                )
                break
            start_idx_rel = max(0, num_computed_tokens - start_pos)
            end_idx_rel = min(num_encoder_tokens, encoder_window_end - start_pos)
            curr_embeds_start, curr_embeds_end = (
                mm_feature.mm_position.get_embeds_indices_in_range(
                    start_idx_rel, end_idx_rel
                )
            )
            if curr_embeds_start == curr_embeds_end:
                continue

            # Earlier allocations may evict a runner hit. If the connector
            # still needs the encoding, defer to its admission path. This also
            # lets consumer-only models fail a miss with no remote source.
            needs_readmission = (
                not self.is_encoder_decoder
                and self.ec_connector is not None
                and self.ec_connector.requires_encoder_cache_readmission(request, i)
            )
            if needs_readmission or not self.encoder_cache_manager.can_allocate(
                request, i, encoder_compute_budget, num_embeds_to_schedule
            ):
                # The encoder cache is full or the encoder budget is exhausted.
                # NOTE(woosuk): We assume that the encoder input tokens should
                # be processed altogether, as the encoder usually uses
                # bidirectional attention.
                if num_computed_tokens < start_pos:
                    # We only schedule the decoder tokens just before the
                    # encoder input.
                    num_new_tokens = self._tokens_before_encoder_input(
                        num_computed_tokens, start_pos, shift_computed_tokens
                    )
                else:
                    # Because of prefix caching, num_computed_tokens is greater
                    # than start_pos even though its encoder input is not
                    # available. In this case, we can't schedule any token for
                    # the request in this step.
                    num_new_tokens = 0
                break

            if self.ec_connector is not None and self.ec_connector.has_cache_item(
                item_identifier
            ):
                mm_hashes_to_schedule.add(item_identifier)
                external_load_encoder_input.append(i)
                num_embeds_to_schedule += num_encoder_embeds
                continue

            if self._reject_on_missing_encoder_input(request, i):
                return [], 0, encoder_compute_budget, []

            num_embeds_to_schedule += num_encoder_embeds
            encoder_compute_budget -= num_encoder_embeds
            mm_hashes_to_schedule.add(item_identifier)
            encoder_inputs_to_schedule.append(i)

        return (
            encoder_inputs_to_schedule,
            num_new_tokens,
            encoder_compute_budget,
            external_load_encoder_input,
        )

    def get_grammar_bitmask(
        self, scheduler_output: SchedulerOutput
    ) -> GrammarOutput | None:
        # Collect list of scheduled request ids that use structured output.
        # The corresponding rows of the bitmask will be in this order.
        if not scheduler_output.has_structured_output_requests:
            return None

        structured_output_request_ids = [
            req_id
            for req_id in scheduler_output.num_scheduled_tokens
            if (req := self.requests.get(req_id))
            and (req.use_structured_output and not req.is_prefill_chunk)
        ]
        if not structured_output_request_ids:
            return None

        bitmask = self.structured_output_manager.grammar_bitmask(
            self.requests,
            structured_output_request_ids,
            scheduler_output.scheduled_spec_decode_tokens,
            retain_invalid_draft=self._retains_invalid_grammar_draft,
        )
        return GrammarOutput(structured_output_request_ids, bitmask)

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ) -> dict[int, EngineCoreOutputs]:
        schedule_cpu = (
            self._store_schedule_cpu.pop(id(scheduler_output), None)
            if self.store_metrics is not None
            else None
        )
        store_cpu_start = time.thread_time_ns() if schedule_cpu is not None else 0
        host_meta = scheduler_output.host_kv
        if host_meta is not None and host_meta.step in self._value_busy.steps:
            seconds = self._value_busy.finish(host_meta.step, time.monotonic())
            assert self.value_arbiter is not None and seconds is not None
            self.value_arbiter.record_step_seconds(host_meta.step, seconds)
        if getattr(self, "host_history_pool", None) is not None:
            self.update_host_kv_output(model_runner_output.kv_connector_output)
        self.mixed_prefill_budget.update(model_runner_output.mixed_prefill_timing)
        sampled_token_ids = model_runner_output.sampled_token_ids
        logprobs = model_runner_output.logprobs
        prompt_logprobs_dict = model_runner_output.prompt_logprobs_dict
        num_scheduled_tokens = scheduler_output.num_scheduled_tokens
        pooler_outputs = model_runner_output.pooler_output
        num_nans_in_logits = model_runner_output.num_nans_in_logits
        kv_connector_output = model_runner_output.kv_connector_output
        ec_connector_output = model_runner_output.ec_connector_output
        cudagraph_stats = model_runner_output.cudagraph_stats

        perf_stats: PerfStats | None = None
        if self.perf_metrics and self.perf_metrics.is_enabled():
            perf_stats = self.perf_metrics.get_step_perf_stats_per_gpu(scheduler_output)

        outputs: dict[int, list[EngineCoreOutput]] = defaultdict(list)
        logprob_rows: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
        spec_decoding_stats: SpecDecodingStats | None = None
        kv_connector_stats = self._collect_kv_connector_stats(kv_connector_output)

        failed_kv_load_req_ids = None
        if kv_connector_output and kv_connector_output.invalid_block_ids:
            # These blocks contain externally computed tokens that failed to
            # load. Identify affected requests and adjust their computed token
            # count to trigger recomputation of the invalid blocks.
            failed_kv_load_req_ids = self._handle_invalid_blocks(
                kv_connector_output.invalid_block_ids,
                num_scheduled_tokens,
            )

        # Persist per-step routed experts into the scheduler-side slot
        # buffer (CPU->CPU fancy-index assign; ~few MB per step).
        # MUST precede the per-request routing reads below: stopped
        # requests may terminate on tokens generated in this very step,
        # whose routing was just D2H'd into model_runner_output.
        routing_data = None
        routing_offsets: dict[str, int] = {}
        if model_runner_output.routed_experts is not None:
            re = model_runner_output.routed_experts
            self.routed_experts_mgr.store_batch(re.routing_data, re.slot_mapping)
            routing_data = re.routing_data.astype(
                self.routed_experts_mgr.routed_experts_by_slot.dtype,
                copy=False,
            )
            # Build offset map using model runner's request order
            # (input_batch ordering), NOT scheduler dict order.
            offset = 0
            for rid in model_runner_output.req_ids:
                routing_offsets[rid] = offset
                offset += num_scheduled_tokens[rid]

        # NOTE(woosuk): As len(num_scheduled_tokens) can be up to 1K or more,
        # the below loop can be a performance bottleneck. We should do our best
        # to avoid expensive operations inside the loop.
        stopped_running_reqs: set[Request] = set()
        for req_id, num_tokens_scheduled in num_scheduled_tokens.items():
            assert num_tokens_scheduled > 0
            request = self.requests.get(req_id)
            if request is not None:
                request.num_in_flight_tokens -= num_tokens_scheduled
                if request.num_stale_in_flight_tokens > 0:
                    # Scheduled before its streaming-input turn stopped.
                    request.num_stale_in_flight_tokens -= num_tokens_scheduled
                    assert request.num_stale_in_flight_tokens >= 0
                    continue
            if failed_kv_load_req_ids and req_id in failed_kv_load_req_ids:
                # skip failed or rescheduled requests from KV load failure
                continue
            if request is None or request.is_finished():
                # The request is already finished. This can happen if the
                # request is aborted while the model is executing it (e.g.,
                # in pipeline parallelism or in async scheduling).
                # NOTE(Kuntai): When delay_free_blocks=True (for async KV
                # cache transfer in KV connector), the aborted request will not
                # be set to None (in order to finish async KV transfer).
                # In this case, we use is_finished() to check.
                continue

            structured_req = request.structured_output_request
            if structured_req is not None and isinstance(
                structured_req.grammar, Exception
            ):
                # Matcher failure during mask fill/draft validation. The model
                # step is complete, so blocks can now be safely released below.
                self.grammar_compile_error_reqs[req_id] = None
                continue

            req_index = model_runner_output.req_id_to_index[req_id]
            generated_token_ids = (
                sampled_token_ids[req_index] if sampled_token_ids else []
            )

            scheduled_spec_token_ids = (
                scheduler_output.scheduled_spec_decode_tokens.get(req_id)
            )
            request.state_end = request.num_computed_tokens
            request.last_accepted = len(generated_token_ids)
            if scheduled_spec_token_ids and generated_token_ids:
                num_draft_tokens = len(scheduled_spec_token_ids)
                num_accepted = len(generated_token_ids) - 1
                num_rejected = num_draft_tokens - num_accepted
                # num_computed_tokens represents the number of tokens
                # processed in the current step, considering scheduled
                # tokens and rejections. If some tokens are rejected,
                # num_computed_tokens is decreased by the number of rejected
                # tokens.
                if request.num_computed_tokens > 0:
                    request.num_computed_tokens -= num_rejected
                # If async scheduling, num_output_placeholders also includes
                # the scheduled spec tokens count and so is similarly adjusted.
                if request.num_output_placeholders > 0:
                    request.num_output_placeholders -= num_rejected
                spec_decoding_stats = self.make_spec_decoding_stats(
                    spec_decoding_stats,
                    num_draft_tokens=num_draft_tokens,
                    num_accepted_tokens=num_accepted,
                    num_invalid_spec_tokens=scheduler_output.num_invalid_spec_tokens,
                    request=request,
                )

            # Free encoder inputs only after the step has actually executed.
            if request.has_encoder_inputs:
                self._free_encoder_inputs(request)

            stopped = False
            new_token_ids = generated_token_ids
            pooler_output = pooler_outputs[req_index] if pooler_outputs else None
            kv_transfer_params = None
            ec_transfer_params = None
            status_before_stop = request.status
            num_output_tokens_before = len(request._output_token_ids)

            # Check for stop and update request status.
            if new_token_ids:
                new_token_ids, stopped = self._update_request_with_output(
                    request, new_token_ids
                )
                if new_token_ids and self.store_metrics is not None:
                    state = request.store_attempt
                    if state is None or not state.first_token:
                        self.store_metrics.first_token(request, time.monotonic())
                if stopped and request.resumable:
                    self._end_streaming_turn(request, status_before_stop)
            elif request.pooling_params and pooler_output is not None:
                # Pooling stops as soon as there is output.
                request.status = RequestStatus.FINISHED_STOPPED
                stopped = True
            elif (
                self.is_encoder_only
                and request.num_computed_tokens - request.num_in_flight_tokens
                >= request.num_prompt_tokens
            ):
                # Encoder-only steps publish embeddings instead of sampling.
                # Wait for the full prompt to finish, including queued chunks.
                request.status = RequestStatus.FINISHED_STOPPED
                stopped = True

            try:
                if new_token_ids and self.structured_output_manager.should_advance(
                    request, new_token_ids=new_token_ids
                ):
                    struct_output_request = request.structured_output_request
                    assert struct_output_request is not None
                    grammar = struct_output_request.grammar
                    assert isinstance(grammar, StructuredOutputGrammar)
                    # new_token_ids can be a mixed block of reasoning content, then
                    # the reasoning end marker, then the start of the grammar content.
                    # Trim reasoning so the grammar only sees grammar content.
                    advance_token_ids = (
                        self.structured_output_manager.trim_reasoning_for_advance(
                            request, new_token_ids
                        )
                    )
                    if advance_token_ids and not grammar.accept_tokens(
                        req_id, advance_token_ids
                    ):
                        logger.error(
                            "Unexpected: grammar rejected tokens %s for request %s. "
                            "Terminating request.",
                            advance_token_ids,
                            req_id,
                        )
                        request.status = RequestStatus.FINISHED_ERROR
                        request.resumable = False
                        stopped = True
            except Exception as exc:
                # Only structured-output processing is guarded here. Other
                # scheduler/model errors retain their fatal error semantics.
                if request.structured_output_request is None:
                    raise
                StructuredOutputManager.handle_runtime_error(request, exc)
                request.status = RequestStatus.FINISHED_ERROR
                request.resumable = False
                new_token_ids = []
                stopped = True

            routed_experts = None
            if (
                self.enable_return_routed_experts
                and routing_data is not None
                and new_token_ids
            ):
                req_offset = routing_offsets[req_id]
                end = req_offset + num_tokens_scheduled
                block_ids = self._re_block_ids.pop(req_id, [])
                if num_output_tokens_before == 0:
                    # Prefill completed: read full prompt routing from
                    # slot buffer using the block-ID snapshot taken at
                    # schedule time (immune to async preemption).
                    if (
                        request.sampling_params is not None
                        and request.sampling_params.routed_experts_prompt_start
                        is not None
                    ):
                        prompt_start = (
                            request.sampling_params.routed_experts_prompt_start
                        )
                        assert prompt_start < request.num_prompt_tokens
                    else:
                        prompt_start = 0
                    routed_experts = self.routed_experts_mgr.get(
                        block_ids,
                        request.num_prompt_tokens,
                        token_start=prompt_start,
                    )
                else:
                    if scheduled_spec_token_ids:
                        # Spec decode: accepted tokens at the START of
                        # the scheduled range, rejected at the end.
                        routed_experts = routing_data[
                            req_offset : req_offset + len(new_token_ids)
                        ]
                    else:
                        # Normal decode / re-prefill: token(s) at the END.
                        routed_experts = routing_data[end - len(new_token_ids) : end]

            # Streaming resumption can change sampling params on stop.
            num_logprob_positions = None
            if (
                logprobs is not None
                and request.sampling_params is not None
                and request.sampling_params.num_logprobs is not None
            ):
                num_logprob_positions = len(new_token_ids)

            finish_reason = None
            if stopped:
                # Capture finish_reason BEFORE _handle_stopped_request, which may
                # reset the status to WAITING for streaming requests that continue.
                finish_reason = request.get_finished_reason()
                kept_tokens = None
                if status_before_stop != RequestStatus.RUNNING:
                    # A preempted request is already queued. Dequeue it before
                    # a continuing streaming session is enqueued again (it was
                    # dropped from every queue), and keep its turn's history.
                    self.waiting.remove_requests((request,))
                    self.skipped_waiting.remove_requests((request,))
                    kept_tokens = request.num_tokens - 1
                finished = self._handle_stopped_request(request, kept_tokens)
                if finished:
                    kv_transfer_params, ec_transfer_params = self._free_request(request)

                if status_before_stop == RequestStatus.RUNNING:
                    stopped_running_reqs.add(request)
            elif (
                self._adaptive_mtp_cap > MIN_ADAPTIVE_MTP_DEPTH
                and scheduled_spec_token_ids
                and new_token_ids
                and not (scheduler_output.num_invalid_spec_tokens or {}).get(req_id)
                # Widths at the output boundary can be clipped by exact-end.
                and len(scheduled_spec_token_ids)
                < request.max_tokens - num_output_tokens_before - 1
            ):
                depth = self._adaptive_mtp_depths.get(req_id)
                if depth is None:
                    depth = AdaptiveMTPDepth(self._adaptive_mtp_cap)
                    self._adaptive_mtp_depths[req_id] = depth
                depth.observe(
                    len(scheduled_spec_token_ids),
                    len(new_token_ids) - 1,
                    self._adaptive_mtp_cap,
                )

            if num_nans_in_logits is not None and req_id in num_nans_in_logits:
                request.num_nans_in_logits = num_nans_in_logits[req_id]

            # Get prompt logprobs for this request.
            prompt_logprobs_tensors = prompt_logprobs_dict.get(req_id)
            if (
                new_token_ids
                or pooler_output is not None
                or kv_transfer_params
                or ec_transfer_params
                or stopped
            ):
                client_outputs = outputs[request.client_index]
                if num_logprob_positions is not None:
                    logprob_rows[request.client_index].append(
                        (len(client_outputs), req_index, num_logprob_positions)
                    )
                client_outputs.append(
                    EngineCoreOutput(
                        request_id=req_id,
                        new_token_ids=new_token_ids,
                        finish_reason=finish_reason,
                        new_prompt_logprobs_tensors=prompt_logprobs_tensors,
                        pooling_output=pooler_output,
                        stop_reason=request.stop_reason,
                        events=request.take_events(),
                        prefill_stats=request.take_prefill_stats(),
                        kv_transfer_params=kv_transfer_params,
                        ec_transfer_params=ec_transfer_params,
                        trace_headers=request.trace_headers,
                        routed_experts=routed_experts,
                        num_nans_in_logits=request.num_nans_in_logits,
                    )
                )
            else:
                # Invariant: EngineCore returns no partial prefill outputs.
                assert not prompt_logprobs_tensors

        # Remove the stopped requests from the running and waiting queues.
        if stopped_running_reqs:
            self.running = remove_all(self.running, stopped_running_reqs)
        # Stopped preempted requests were dequeued above (rare case).

        grammar_errors = self.grammar_compile_error_reqs
        self.grammar_compile_error_reqs = {}
        error_req_ids = set(grammar_errors)
        encoder_error_req_ids = self.missing_encoder_input_reqs
        self.missing_encoder_input_reqs = set()
        if failed_kv_load_req_ids and not self.recompute_kv_load_failures:
            error_req_ids.update(failed_kv_load_req_ids)
        if self.ec_connector is not None:
            # An encoder input the connector can no longer obtain. Failing is
            # retryable: re-issuing the request re-runs the encode.
            encoder_error_req_ids.update(self.ec_connector.take_unavailable_requests())
        error_req_ids.update(encoder_error_req_ids)

        if error_req_ids:
            error_reqs = self.finish_requests(
                error_req_ids, RequestStatus.FINISHED_ERROR
            )
            for request in error_reqs:
                outputs[request.client_index].append(
                    EngineCoreOutput(
                        request_id=request.request_id,
                        new_token_ids=[],
                        finish_reason=request.get_finished_reason(),
                        error=grammar_errors.get(request.request_id),
                        stop_reason=(
                            "Required multimodal encoder embeddings are unavailable."
                            if self.vllm_config.is_ec_consumer_only
                            and request.request_id in encoder_error_req_ids
                            else None
                        ),
                        events=request.take_events(),
                        trace_headers=request.trace_headers,
                    )
                )

        # KV Connector: update state for finished KV Transfers.
        if kv_connector_output:
            self._update_from_kv_xfer_finished(kv_connector_output)

        if self.lane is not None:
            self.lane.record_main_step()
            self.settle_lane_report(model_runner_output.lane_report)
            for report in self._lane_reports.pop(id(scheduler_output), ()):
                self.settle_lane_report(report)

        if self.ec_connector is not None and ec_connector_output:
            self.ec_connector.update_connector_output(ec_connector_output)

        self._publish_kv_events()

        # Create EngineCoreOutputs for all clients that have requests with
        # outputs in this step.
        engine_core_outputs = {
            client_index: EngineCoreOutputs(outputs=outs)
            for client_index, outs in outputs.items()
        }

        for client_index, rows in logprob_rows.items():
            assert logprobs is not None
            batch = engine_core_outputs[client_index]
            batch.packed_logprobs = logprobs.gather_requests(rows, len(batch.outputs))

        finished_req_ids = self.finished_req_ids_dict
        if finished_req_ids:
            # Include ids of requests that finished since last outputs
            # were sent.
            for client_index, finished_set in finished_req_ids.items():
                # Set finished request set in EngineCoreOutputs for this client.
                if (eco := engine_core_outputs.get(client_index)) is not None:
                    eco.finished_requests = finished_set
                else:
                    engine_core_outputs[client_index] = EngineCoreOutputs(
                        finished_requests=finished_set
                    )
            finished_req_ids.clear()

        spec_decoding_stats = self._observe_rejection_fallbacks(
            spec_decoding_stats, model_runner_output.rejection_fallbacks_total
        )
        if (
            stats := self.make_stats(
                spec_decoding_stats, kv_connector_stats, cudagraph_stats, perf_stats
            )
        ) is not None:
            # Return stats to only one of the front-ends.
            if (eco := next(iter(engine_core_outputs.values()), None)) is None:
                # We must return the stats even if there are no request
                # outputs this step.
                engine_core_outputs[0] = eco = EngineCoreOutputs()
            stats.lookup_stats = getattr(model_runner_output, "lookup_stats", None)
            eco.scheduler_stats = stats

        if self.store_metrics is not None and schedule_cpu is not None:
            self.store_metrics.step_cpu(
                schedule_cpu + time.thread_time_ns() - store_cpu_start
            )
        return engine_core_outputs

    @staticmethod
    def _is_blocked_waiting_status(status: RequestStatus) -> bool:
        return status in (
            RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR,
            RequestStatus.WAITING_FOR_REMOTE_KVS,
            RequestStatus.WAITING_FOR_STREAMING_REQ,
            RequestStatus.WAITING_FOR_LANE,
        )

    def _enqueue_waiting_request(self, request: Request) -> None:
        if self._is_blocked_waiting_status(request.status):
            self.skipped_waiting.add_request(request)
        else:
            self.waiting.add_request(request)

    def _select_waiting_queue_for_scheduling(self) -> RequestQueue | None:
        if self.policy == SchedulingPolicy.FCFS:
            if (
                self.ec_connector is not None
                and self.ec_connector.is_consumer
                and type(self.ec_connector).can_admit is not ECConnectorBase.can_admit
                and self.waiting
                and self.skipped_waiting
            ):
                # The EC connector admits requests to its host blocks in
                # arrival order (can_admit): one preempted back to the waiting
                # queue, or behind a text request there, goes before later
                # ones that were skipped.
                waiting_req = self.waiting.peek_request()
                skipped_req = self.skipped_waiting.peek_request()
                if waiting_req.arrival_time < skipped_req.arrival_time:
                    return self.waiting
            return self.skipped_waiting or self.waiting or None

        # PRIORITY mode: compare queue heads when both queues are non-empty.
        if self.waiting and self.skipped_waiting:
            waiting_req = self.waiting.peek_request()
            skipped_req = self.skipped_waiting.peek_request()
            return self.waiting if waiting_req < skipped_req else self.skipped_waiting

        return self.waiting or self.skipped_waiting or None

    def _end_streaming_turn(
        self, request: Request, status_before_stop: RequestStatus
    ) -> None:
        """Drop the work of a stopped streaming-input turn beyond its tokens.

        A stop can trim accepted draft tokens, and with async scheduling
        later steps of the turn may already be in flight. Neither belongs to
        the session: the KV that remains valid ends just before the final
        sampled token (which the next input chunk discards), and the outputs
        of the in-flight steps are dropped when they return.
        """
        self._adaptive_mtp_depths.pop(request.request_id, None)
        request.num_stale_in_flight_tokens = request.num_in_flight_tokens
        request.num_output_placeholders = 0
        request.spec_token_ids = []
        if status_before_stop == RequestStatus.RUNNING:
            request.num_computed_tokens = min(
                request.num_computed_tokens, request.num_tokens - 1
            )

    def _handle_stopped_request(
        self, request: Request, kept_tokens: int | None = None
    ) -> bool:
        """Return True if finished (can be False for resumable requests)."""
        if not request.resumable:
            return True

        if request.streaming_queue:
            update = request.streaming_queue.popleft()
            if update is None:
                # Streaming request finished.
                return True
            self._update_request_as_session(request, update, kept_tokens)
        else:
            request.status = RequestStatus.WAITING_FOR_STREAMING_REQ
            self.num_waiting_for_streaming_input += 1

        self._enqueue_waiting_request(request)
        return False

    def _update_request_with_output(
        self, request: Request, new_token_ids: list[int]
    ) -> tuple[list[int], bool]:
        # Append generated tokens and check for stop. Note that if
        # a request is still being prefilled, we expect the model runner
        # to return empty token ids for the request.
        # Append a whole accepted run when no prefix can trigger check_stop.
        # Use its live stop IDs, which can change after SamplingParams init.
        n = len(new_token_ids)
        if (
            n > 1
            and (params := request.sampling_params) is not None
            and params.repetition_detection is None
            and request.num_tokens + n < self.max_model_len
            and request.num_output_tokens + n < request.max_tokens
            and params.eos_token_id not in new_token_ids
            and (
                not params.stop_token_ids
                or set(new_token_ids).isdisjoint(params.stop_token_ids)
            )
        ):
            request.append_output_token_ids(new_token_ids)
            return new_token_ids, False

        stopped = False
        for num_new, output_token_id in enumerate(new_token_ids, 1):
            request.append_output_token_ids(output_token_id)

            # Check for stop and update request state.
            # This must be called before we make the EngineCoreOutput.
            stopped = check_stop(request, self.max_model_len)
            if stopped:
                del new_token_ids[num_new:]  # Trim new tokens if needed.
                break
        return new_token_ids, stopped

    def _free_encoder_inputs(self, request: Request) -> None:
        # Steps scheduled ahead (async scheduling) may still be rejected and roll
        # num_computed_tokens back, and their drafts re-gather embeddings from
        # the confirmed position. Only confirmed tokens may release an input,
        # or another request's admission evicts it first (#1485).
        num_confirmed_tokens = (
            request.num_computed_tokens - request.num_in_flight_tokens
        )
        if self.ec_connector is not None:
            # Also the host entries the request pinned (lane_encodes_for_main),
            # including those a lane job computed.
            self.ec_connector.unpin_request(request, num_confirmed_tokens)

        cached_encoder_input_ids = self.encoder_cache_manager.get_cached_input_ids(
            request
        )
        # OPTIMIZATION: Avoid list(set) if the set is empty.
        if not cached_encoder_input_ids:
            return

        # Here, we use list(set) to avoid modifying the set while iterating
        # over it.
        for input_id in list(cached_encoder_input_ids):
            mm_feature = request.mm_features[input_id]
            start_pos = mm_feature.mm_position.offset
            num_tokens = mm_feature.mm_position.length
            end_pos = start_pos + num_tokens
            if self.is_encoder_decoder and request.num_computed_tokens > 0:
                # With Whisper, as soon as we've generated a single token,
                # we know we're done with the encoder input. Cross Attention
                # KVs have been calculated and cached already.
                self.encoder_cache_manager.free_encoder_input(request, input_id)
            elif end_pos <= num_confirmed_tokens:
                # The encoder output is already processed and stored
                # in the decoder's KV cache.
                self.encoder_cache_manager.free_encoder_input(request, input_id)

    @property
    def _retains_invalid_grammar_draft(self) -> bool:
        spec_config = self.vllm_config.speculative_config
        return (
            self.use_v2_model_runner
            and not self.scheduler_config.async_scheduling
            and spec_config is not None
            and spec_config.rejection_sample_method == "standard"
            and spec_config.draft_sample_method == "probabilistic"
        )

    def _validate_grammar_draft_tokens(
        self,
        request: Request,
        spec_token_ids: list[int],
        *,
        retain_invalid_draft: bool = False,
    ) -> list[int]:
        try:
            metadata = request.structured_output_request
            if metadata is not None and isinstance(metadata.grammar, Exception):
                self.grammar_compile_error_reqs[request.request_id] = None
                return []
            if self.structured_output_manager.should_advance(request):
                assert metadata is not None
                grammar = metadata.grammar
                assert isinstance(grammar, StructuredOutputGrammar)
                valid_tokens = grammar.validate_tokens(spec_token_ids)
                params = request.sampling_params
                if (
                    retain_invalid_draft
                    and params is not None
                    and params.temperature > 0
                    and len(valid_tokens) < len(spec_token_ids)
                    and spec_token_ids[len(valid_tokens)] >= 0
                    and not grammar.is_terminated()
                    and (
                        not valid_tokens
                        or valid_tokens[-1] not in params.all_stop_token_ids
                    )
                ):
                    # The original proposal must reach rejection sampling at this
                    # position so it draws from the residual instead of a bonus row.
                    return spec_token_ids[: len(valid_tokens) + 1]
                return valid_tokens
        except Exception as exc:
            if request.structured_output_request is None:
                raise
            StructuredOutputManager.handle_runtime_error(request, exc)
            self.grammar_compile_error_reqs[request.request_id] = None
            return []
        return spec_token_ids

    def update_draft_token_ids(self, draft_token_ids: DraftTokenIds) -> None:
        retain_invalid_draft = self._retains_invalid_grammar_draft
        for req_id, spec_token_ids in zip(
            draft_token_ids.req_ids,
            draft_token_ids.draft_token_ids,
        ):
            self.ddtree_payloads_by_req_id.pop(req_id, None)
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                # The request may have been finished. Skip.
                continue

            if request.is_prefill_chunk:
                # Ignore draft tokens for prefill chunks.
                if request.spec_token_ids:
                    request.spec_token_ids = []
                continue

            # Add newly generated spec token ids to the request.
            spec_token_ids = self._validate_grammar_draft_tokens(
                request, spec_token_ids, retain_invalid_draft=retain_invalid_draft
            )
            request.spec_token_ids = list(spec_token_ids)

        if draft_token_ids.ddtree_payloads is None:
            return

        for req_id, ddtree_payload in zip(
            draft_token_ids.req_ids,
            draft_token_ids.ddtree_payloads,
            strict=True,
        ):
            if ddtree_payload is None:
                continue
            request = self.requests.get(req_id)
            if (
                request is None
                or request.is_finished()
                or request.is_prefill_chunk
                or not request.spec_token_ids
            ):
                continue
            if tuple(request.spec_token_ids) == ddtree_payload.flat_draft_token_ids:
                self.ddtree_payloads_by_req_id[req_id] = ddtree_payload

    def update_draft_token_ids_in_output(
        self, draft_token_ids: DraftTokenIds, scheduler_output: SchedulerOutput
    ) -> None:
        num_invalid_spec_tokens: dict[str, int] = {}

        sched_spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        sched_ddtree_payloads = scheduler_output.scheduled_ddtree_payloads
        for idx, (req_id, spec_token_ids) in enumerate(
            zip(
                draft_token_ids.req_ids,
                draft_token_ids.draft_token_ids,
                strict=True,
            )
        ):
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                # The request may have been finished. Skip.
                continue

            placeholder_spec_tokens = sched_spec_tokens.get(req_id)
            if not placeholder_spec_tokens:
                continue

            scheduled_ddtree_payload = (
                sched_ddtree_payloads.get(req_id)
                if sched_ddtree_payloads is not None
                else None
            )
            if scheduled_ddtree_payload is not None and tuple(
                placeholder_spec_tokens
            ) == getattr(scheduled_ddtree_payload, "tree_token_ids", ()):
                # A branched DDTree verifier schedules more tree tokens than
                # the flat DFlash draft row returned by the proposer. Keep the
                # scheduled tree placeholders intact; replacing them with the
                # flat row plus -1 padding would silently disable tree verify.
                continue

            orig_num_spec_tokens = len(placeholder_spec_tokens)
            # Trim drafts to scheduled number of spec tokens
            # (needed for chunked prefill case for example). Make a snapshot
            # instead of mutating the worker-returned row in-place; the same
            # row can still be used for diagnostics or async state repair.
            spec_token_ids = list(spec_token_ids[:orig_num_spec_tokens])
            # Filter out spec tokens which do not adhere to the grammar.
            spec_token_ids = self._validate_grammar_draft_tokens(
                request, spec_token_ids
            )
            # Pad to original number of spec tokens.
            num_invalid_tokens = orig_num_spec_tokens - len(spec_token_ids)
            if num_invalid_tokens:
                spec_token_ids.extend([-1] * num_invalid_tokens)
                num_invalid_spec_tokens[req_id] = num_invalid_tokens

            sched_spec_tokens[req_id] = spec_token_ids
            if sched_ddtree_payloads is None:
                continue

            ddtree_payload = None
            if draft_token_ids.ddtree_payloads is not None:
                ddtree_payload = draft_token_ids.ddtree_payloads[idx]
            if (
                ddtree_payload is not None
                and tuple(spec_token_ids) == ddtree_payload.flat_draft_token_ids
            ):
                sched_ddtree_payloads[req_id] = ddtree_payload
            else:
                sched_ddtree_payloads.pop(req_id, None)

        scheduler_output.num_invalid_spec_tokens = num_invalid_spec_tokens

    def get_request_counts(self) -> tuple[int, int]:
        """Returns (num_running_reqs, num_waiting_reqs)."""
        return len(self.running), len(self.waiting) + len(self.skipped_waiting)

    def add_request(self, request: Request) -> None:
        existing = self.requests.get(request.request_id)
        if existing is not None:
            update = StreamingUpdate.from_request(request)
            if existing.status != RequestStatus.WAITING_FOR_STREAMING_REQ:
                assert existing.streaming_queue is not None, "duplicate request id"
                # Queue next input chunk (or finished sentinel).
                existing.streaming_queue.append(update)
            elif update is not None:
                # Commence next input chunk.
                self._update_request_as_session(existing, update)
            else:
                # Streaming-input session finished.
                self.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
        else:
            if request.resumable:
                request.streaming_queue = deque()
            self._enqueue_waiting_request(request)
            self.requests[request.request_id] = request
            if self.connector is not None:
                self.connector.on_new_request(request)
            if self.log_stats:
                request.record_event(EngineCoreEventType.QUEUED)
                if self.store_metrics is not None:
                    self.store_metrics.queued(request, request.events[-1].timestamp)

    def finish_requests(
        self, request_ids: str | Iterable[str] | None, finished_status: RequestStatus
    ) -> list[Request]:
        """Handles the finish signal from outside the scheduler.

        For example, the API server can abort a request when the client
        disconnects.

        If request_ids is None, all requests will be finished.

        Returns:
            List of requests that were aborted. Will not include any that were
            already finished.
        """
        assert RequestStatus.is_finished(finished_status)
        if isinstance(request_ids, str):
            request_ids = (request_ids,)
        elif request_ids is not None:
            request_ids = set(request_ids)
        else:
            request_ids = self.requests.keys()

        running_requests_to_remove = set()
        waiting_requests_to_remove = []
        valid_requests = []

        # First pass: collect requests to remove from queues
        for req_id in request_ids:
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                # Invalid request ID.
                continue

            valid_requests.append(request)
            if request.status == RequestStatus.RUNNING:
                running_requests_to_remove.add(request)
            else:
                if request.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
                    self.num_waiting_for_streaming_input -= 1
                waiting_requests_to_remove.append(request)

        # Remove all requests from queues at once for better efficiency
        if running_requests_to_remove:
            self.running = remove_all(self.running, running_requests_to_remove)
        if waiting_requests_to_remove:
            self.waiting.remove_requests(waiting_requests_to_remove)
            self.skipped_waiting.remove_requests(waiting_requests_to_remove)

        # Second pass: set status and free requests
        for request in valid_requests:
            delay_free_blocks = False
            if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                delay_free_blocks = (
                    request.request_id not in self.finished_recving_kv_req_ids
                )
                self.finished_recving_kv_req_ids.discard(request.request_id)
                self.failed_recving_kv_req_ids.discard(request.request_id)
            elif request.status == RequestStatus.WAITING_FOR_LANE:
                assert self.lane is not None
                delay_free_blocks = self.lane.abort(request)

            request.status = finished_status
            self._free_request(request, delay_free_blocks=delay_free_blocks)

        return valid_requests

    def _free_request(
        self, request: Request, delay_free_blocks: bool = False
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        assert request.is_finished()

        self._inflight_prefills.discard(request)
        if self.lane is not None:
            self.lane.returned.discard(request.request_id)
        connector_delay_free_blocks, kv_xfer_params = self._connector_finished(request)
        ec_xfer_params = None
        if self.ec_connector is not None:
            ec_delay_free, ec_xfer_params = self.ec_connector.request_finished(request)
            connector_delay_free_blocks |= ec_delay_free
        self.encoder_cache_manager.free(request)
        request_id = request.request_id
        self._adaptive_mtp_depths.pop(request_id, None)
        if getattr(self, "host_kv_ssd", None) is not None:
            self.host_kv_ssd.cancel(request_id)
        self.finished_req_ids.add(request_id)
        if self.finished_req_ids_dict is not None:
            self.finished_req_ids_dict[request.client_index].add(request_id)

        delay_free_blocks |= connector_delay_free_blocks
        if not delay_free_blocks:
            self._free_blocks(request)

        return kv_xfer_params, ec_xfer_params

    def _publish_kv_events(self) -> None:
        # collect KV cache events from KV cache manager
        events = self.kv_cache_manager.take_events()

        # collect KV cache events from connector
        if self.connector is not None:
            connector_events = self.connector.take_events()
            if connector_events:
                if events is None:
                    events = list(connector_events)
                else:
                    events.extend(connector_events)

        # publish collected KV cache events
        if events:
            batch = KVEventBatch(ts=time.time(), events=events)
            self.kv_event_publisher.publish(batch)

    def lane_report_received(
        self, report: LaneReport, after: SchedulerOutput | None
    ) -> None:
        """Fence success behind batches already issued when the report arrived.

        The newest of those batches retires after all earlier ones, including
        the step that issued the job. Later batches cannot extend this wait.
        A failure stops the engine without returning any blocks.
        """
        if after is not None and not report.failed:
            self._lane_reports.setdefault(id(after), []).append(report)
            return
        self.settle_lane_report(report)
        self._publish_kv_events()

    def settle_lane_report(self, report: LaneReport | None) -> None:
        """On the scheduler thread, settle one complete group report."""
        assert self.lane is not None
        for request in self.lane.update(report):
            self._free_blocks(request)
        if report:
            self._unpin_paused_lane_inputs()

    def _free_blocks(self, request: Request):
        assert request.is_finished()
        self.kv_cache_manager.free(request)
        self.ddtree_payloads_by_req_id.pop(request.request_id, None)
        del self.requests[request.request_id]

    @property
    def pause_state(self) -> PauseState:
        return self._pause_state

    def set_pause_state(self, pause_state: PauseState) -> None:
        self._pause_state = pause_state
        if (
            pause_state != PauseState.UNPAUSED
            and self.lane is not None
            and self.lane.encodes_to_host
        ):
            # A promoted request may be waiting for the save to land.
            # It will check the host cache again on admission.
            assert self.ec_connector is not None
            for request in itertools.chain(self.waiting, self.skipped_waiting):
                if request.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED):
                    self.ec_connector.unpin_request(request, request.num_tokens)
        self._unpin_paused_lane_inputs()

    def _unpin_paused_lane_inputs(self) -> None:
        # Pause and completion can arrive in either order. An encode-only
        # request checks the cache again on admission. Its pins would keep
        # EC busy until resume, while a real transfer retains its own pin.
        if (
            self._pause_state != PauseState.UNPAUSED
            and self.ec_connector is not None
            and self.lane is not None
        ):
            for job in self.lane.jobs.values():
                if job.settled and job.resume is not None:
                    self.ec_connector.unpin_request(job.request, job.request.num_tokens)

    def get_num_unfinished_requests(self) -> int:
        if self._pause_state != PauseState.UNPAUSED:
            # Both pauses must drain work already on the lane. Aborts
            # remain visible through has_finished_requests().
            count = (
                len(self.running) if self._pause_state == PauseState.PAUSED_NEW else 0
            )
            if self.lane is not None:
                count += sum(
                    not job.settled and not job.aborted
                    for job in self.lane.jobs.values()
                )
            return count
        num_waiting = (
            len(self.waiting)
            + len(self.skipped_waiting)
            - self.num_waiting_for_streaming_input
        )
        return num_waiting + len(self.running)

    def has_request(self, request_id: str) -> bool:
        """Include open streaming sessions waiting for another input."""
        return request_id in self.requests

    def has_requests(self) -> bool:
        if self.lane is None or self._pause_state == PauseState.UNPAUSED:
            return super().has_requests()
        # Paused requests leave the runnable count before their transfers
        # finish. Keep collecting worker receipts until both paths drain.
        return (
            self.has_unfinished_requests()
            or self.has_finished_requests()
            # V2 reports post-draft Host KV writes on the next step, outside
            # offloading jobs. After any nonempty main step, Host KV publishes
            # zero main load once on pause, even without speculative decoding.
            or (self.host_history_pool is not None and not self.lane.main_idle)
            or self._lane_transfers_pending()
        )

    def can_wait_for_lane(self) -> bool:
        """Wait only after publishing zero main load, finish and preemption IDs.

        EC polling, KV and EC receipts and Host KV role changes still
        require steps. Only lane reports wake us independently.
        """
        lane = self.lane
        if (
            lane is None
            or not lane.main_idle
            or not lane.jobs
            or self.finished_req_ids
            or self._pending_preempted_req_ids
        ):
            return False
        # Paused requests cannot be admitted until resume. Wait-mode
        # continues to schedule running requests, keep-mode freezes them.
        if self._pause_state == PauseState.UNPAUSED:
            if len(self.requests) != len(lane.jobs) or any(
                job.settled for job in lane.jobs.values()
            ):
                return False
        elif (self._pause_state == PauseState.PAUSED_NEW and self.running) or all(
            job.settled for job in lane.jobs.values()
        ):
            return False
        if self.ec_connector is not None and self.ec_connector.needs_idle_poll():
            return False
        if self._lane_transfers_pending():
            return False
        pool = self.host_history_pool
        return pool is None or not pool.has_pending_role_updates()

    def _lane_transfers_pending(self) -> bool:
        ec = self.ec_connector
        if ec is not None:
            if self._pause_state == PauseState.UNPAUSED:
                if ec.has_pending_push_work():
                    return True
            elif ec.has_pending_pause_work():
                return True
        if self.connector is None:
            return False
        from vllm.distributed.kv_transfer.kv_connector.v1 import offloading_connector

        assert isinstance(self.connector, offloading_connector.OffloadingConnector)
        return self.connector.has_pending_transfers()

    def has_finished_requests(self) -> bool:
        if self.finished_req_ids:
            return True
        if self.connector is None and self.lane is None:
            return False
        # Finished requests waiting on delayed connector or lane cleanup remain in
        # self.requests after they have been removed from scheduling queues.
        num_in_queues = (
            len(self.waiting) + len(self.skipped_waiting) + len(self.running)
        )
        return len(self.requests) > num_in_queues

    def reset_prefix_cache(
        self, reset_running_requests: bool = False, reset_connector: bool = False
    ) -> bool:
        """Reset the KV prefix cache.

        If reset_running_requests is True, all the running requests will be
        preempted and moved to the waiting queue.
        Otherwise, this method will only reset the KV prefix cache when there
        is no running requests taking KV cache.
        """
        if reset_running_requests:
            # For logging.
            timestamp = time.monotonic()
            # Invalidate all the current running requests KV's by pushing them to
            # the waiting queue. In this case, we can reduce the ref count of all
            # the kv blocks to 0 and thus we can make sure the reset is successful.
            # Preempt in reverse order so the requests will be added back to the
            # running queue in FIFO order.
            while self.running:
                request = self.running.pop()
                self._preempt_request(request, timestamp)
                # For async scheduling, any output frames already in flight at
                # preemption time are now stale and must be discarded when they
                # return. num_output_placeholders is exactly that count: 0 if
                # the engine has drained (e.g. pause_generation(keep) waited
                # for idle), 1 for vanilla async mid-step, or 1 + spec/PP frames
                # otherwise.
                request.async_tokens_to_discard = request.num_output_placeholders
                request.num_output_placeholders = 0

            # A lane or remote load may have finished without a main
            # batch admitting its request. Recompute in place after reset.
            # In-flight loads are not holders and still reject a direct reset.
            if self.lane is not None:
                for request in itertools.chain(self.waiting, self.skipped_waiting):
                    if not self._is_waiting_kv_holder(request):
                        continue
                    if self._is_blocked_waiting_status(request.status):
                        self._try_promote_blocked_waiting_request(request)
                    if request.num_computed_tokens:
                        self._preempt_request(request, timestamp, enqueue=False)

            # Clear scheduled request ids cache. Since we are forcing preemption
            # + resumption in the same step, we must act as if these requests were
            # not scheduled in the prior step. They will be flushed from the
            # persistent batch in the model runner.
            self.prev_step_scheduled_req_ids.clear()

        reset_successful = self.kv_cache_manager.reset_prefix_cache()
        if reset_running_requests and not reset_successful:
            raise RuntimeError(
                "Failed to reset KV cache even when all the running requests are "
                "preempted and moved to the waiting queue. This is likely due to "
                "the presence of running requests waiting for remote KV transfer, "
                "which is not supported yet."
            )

        if reset_connector:
            reset_successful = self.reset_connector_cache() and reset_successful

        return reset_successful

    def reset_connector_cache(self) -> bool:
        if self.connector is None:
            # No connector attached -> nothing to reset, treat as success so
            # callers that unconditionally request a connector reset (e.g. as
            # part of a cache-clearing cascade after a weight update) don't
            # see reset_prefix_cache() flip to False purely because they
            # didn't configure a connector.
            logger.debug(
                "reset_connector requested but no KV connector is configured; "
                "treating as no-op success."
            )
            return True

        if self.connector.reset_cache() is False:
            return False

        if self.log_stats:
            assert self.connector_prefix_cache_stats is not None
            self.connector_prefix_cache_stats.reset = True

        return True

    def reset_encoder_cache(self) -> None:
        """Reset the encoder cache to invalidate all cached encoder outputs.

        This should be called when model weights are updated to ensure
        stale vision embeddings are not reused.
        """
        self.encoder_cache_manager.reset()
        if self.ec_connector is not None:
            self.ec_connector.reset_encoder_cache()

    def _collect_kv_connector_stats(
        self, kv_connector_output: KVConnectorOutput | None
    ) -> KVConnectorStats | None:
        """Worker-reported connector stats of this step, aggregated with the
        scheduler-side connector stats (e.g. CPU-tier evictions).

        The scheduler side is collected every step, also when no worker
        transfer reported stats: otherwise its counters wait for the next
        transfer, or never show when there is none.
        """
        kv_connector_stats: KVConnectorStats | None = (
            kv_connector_output.kv_connector_stats if kv_connector_output else None
        )
        if self.log_stats and self.connector:
            kv_stats = self.connector.get_kv_connector_stats()
            if kv_stats:
                kv_connector_stats = (
                    kv_stats
                    if kv_connector_stats is None
                    else kv_connector_stats.aggregate(kv_stats)
                )
        return kv_connector_stats

    def make_stats(
        self,
        spec_decoding_stats: SpecDecodingStats | None = None,
        kv_connector_stats: KVConnectorStats | None = None,
        cudagraph_stats: CUDAGraphStat | None = None,
        perf_stats: PerfStats | None = None,
    ) -> SchedulerStats | None:
        if not self.log_stats:
            return None
        prefix_cache_stats = self.kv_cache_manager.make_prefix_cache_stats()
        assert prefix_cache_stats is not None
        connector_prefix_cache_stats: PrefixCacheStats | None = None
        if self.connector_prefix_cache_stats is not None:
            connector_prefix_cache_stats = self.connector_prefix_cache_stats
            self.connector_prefix_cache_stats = PrefixCacheStats()
        eviction_events = (
            self.kv_metrics_collector.drain_events()
            if self.kv_metrics_collector is not None
            else []
        )
        spec_stats = spec_decoding_stats
        connector_stats_payload = (
            kv_connector_stats.data if kv_connector_stats else None
        )
        return SchedulerStats(
            num_running_reqs=len(self.running),
            num_waiting_reqs=len(self.waiting),
            num_skipped_waiting_reqs=len(self.skipped_waiting),
            kv_cache_usage=self.kv_cache_manager.usage,
            prefix_cache_stats=prefix_cache_stats,
            connector_prefix_cache_stats=connector_prefix_cache_stats,
            kv_cache_eviction_events=eviction_events,
            spec_decoding_stats=spec_stats,
            kv_connector_stats=connector_stats_payload,
            cudagraph_stats=cudagraph_stats,
            perf_stats=perf_stats,
            store_stats=self._export_store_stats(),
        )

    def get_idle_stats(self) -> tuple[SchedulerStats | None, float | None]:
        metrics = self.store_metrics
        if metrics is None:
            return None, None
        payload = self._export_store_stats(idle=True)
        stats = None
        if payload is not None:
            # Do not drain step-owned prefix, eviction or connector statistics.
            stats = SchedulerStats(
                num_running_reqs=len(self.running),
                num_waiting_reqs=len(self.waiting),
                num_skipped_waiting_reqs=len(self.skipped_waiting),
                kv_cache_usage=self.kv_cache_manager.usage,
                store_stats=payload,
            )
        return stats, max(0.0, metrics.next_export - time.monotonic())

    def _export_store_stats(self, *, idle: bool = False):
        metrics = getattr(self, "store_metrics", None)
        if metrics is None:
            return None
        now = time.monotonic()
        if now < metrics.next_export:
            return None
        offload = getattr(self.connector, "connector_scheduler", None)
        return metrics.export(
            now,
            pool=self.host_history_pool,
            ssd=self.host_kv_ssd,
            arbiter=self.value_arbiter,
            manager=getattr(offload, "manager", None),
            ledger=self.kv_cache_manager.admission_ledger,
            exact_end=self.kv_cache_manager.coordinator.exact_end,
            idle=idle,
        )

    def _observe_rejection_fallbacks(
        self,
        spec_decoding_stats: SpecDecodingStats | None,
        total: int | None,
    ) -> SpecDecodingStats | None:
        # The worker reports a running total; count only the increase.
        if total is None or total <= self._rejection_fallbacks_total:
            return spec_decoding_stats
        delta = total - self._rejection_fallbacks_total
        self._rejection_fallbacks_total = total
        if not self.log_stats:
            return spec_decoding_stats
        if spec_decoding_stats is None:
            spec_decoding_stats = SpecDecodingStats.new(self.num_spec_tokens)
        spec_decoding_stats.num_rejection_fallbacks += delta
        return spec_decoding_stats

    def make_spec_decoding_stats(
        self,
        spec_decoding_stats: SpecDecodingStats | None,
        num_draft_tokens: int,
        num_accepted_tokens: int,
        num_invalid_spec_tokens: dict[str, int] | None,
        request: Request,
    ) -> SpecDecodingStats | None:
        if not self.log_stats or not num_draft_tokens:
            return None
        if spec_decoding_stats is None:
            spec_decoding_stats = SpecDecodingStats.new(self.num_spec_tokens)
        # The target runs all scheduled positions, including padded ones.
        num_verified_tokens = num_draft_tokens
        if num_invalid_spec_tokens:
            num_draft_tokens -= num_invalid_spec_tokens.get(request.request_id, 0)
        # Evaluate the mask against the request's current sampling params
        # and its output length before this verification round (output
        # tokens of the current round are appended further below), so
        # expired min_tokens and streaming-input param changes are
        # classified per round.
        spec_decoding_stats.observe_draft(
            num_draft_tokens=num_draft_tokens,
            num_verified_tokens=num_verified_tokens,
            num_accepted_tokens=num_accepted_tokens,
            hard_constrained=has_hard_token_mask(
                request.sampling_params, len(request.output_token_ids)
            ),
        )
        return spec_decoding_stats

    def update_host_kv_output(self, output: KVConnectorOutput | None) -> None:
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
            OffloadingWorkerMetadata,
        )

        pool = self.host_history_pool
        assert pool is not None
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
        metrics = getattr(self, "store_metrics", None)
        if metrics is not None:
            metrics.worker_hot(meta.hot_metrics)
        for step, ranks in meta.completed_steps.items():
            pool.host_pages.complete_step(step, ranks)
        arbiter = getattr(self, "value_arbiter", None)
        if arbiter is not None:
            all_ranks = pool.host_pages.all_ranks
            for step, (ranks, values) in meta.value_counters.items():
                arbiter.add_rank_counters(step, ranks, values, all_ranks)

    def shutdown(self, deadline: float | None = None) -> None:
        ssd = getattr(self, "host_kv_ssd", None)
        plan = getattr(self, "host_kv_flush_plan", None)
        if deadline is None and plan is not None:
            deadline = plan.deadline
        if self.kv_event_publisher:
            self.kv_event_publisher.shutdown()
        if self.connector is not None:
            if deadline is not None:
                self.connector.set_shutdown_deadline(deadline)
            self.connector.shutdown()
        if self.ec_connector is not None:
            self.ec_connector.shutdown()
        if ssd is not None:
            from vllm.v1.kv_offload.host.persist import FlushPlan, run_final_flush

            if plan is None and deadline is not None:
                plan = FlushPlan(
                    ssd.options["shutdown_flush_timeout_s"], deadline, None, "ok"
                )
            # Design 3.5 step 4 (after the Host KV drain), then step 5.
            run_final_flush(ssd, plan, ssd.clock())
            ssd.close(deadline=deadline)
        if self.host_region is not None:
            pages = getattr(self.host_history_pool, "host_pages", None)
            if (ssd is not None and ssd.quarantined) or (
                pages is not None
                and ssd is not None
                and any(any(j < 0 for j in p.io) for p in pages.pages)
            ):
                # An SSD transfer may still touch the rows: keep the region
                # mapped rather than risk a fault. Its name was removed at
                # startup, so process exit still frees the backing.
                logger.error(
                    "Host KV region %s kept after SSD IO quarantine",
                    getattr(self.host_region, "mmap_path", "?"),
                )
                raise TimeoutError("Host KV SSD shutdown quarantined; retaining region")
            # IO has stopped. Unmap now, but keep the fd so the last worker
            # to unmap never has to reclaim the backing pages.
            self.host_region.unmap()
        self.host_kv_ssd = None

    def release_host_region(self) -> None:
        """Close the scheduler's last reference to the Host KV region.

        The name was removed at startup, so the last process to release the
        region frees all of its pages synchronously. Call this only after the
        workers have retired, so this work stays out of their shutdown.
        """
        if self.host_region is not None:
            self.host_region.cleanup()
            self.host_region = None

    ########################################################################
    # KV Connector Related Methods
    ########################################################################

    def get_kv_connector(self) -> KVConnectorBase_V1 | None:
        return self.connector

    def get_ec_connector(self) -> ECConnectorBase | None:
        return self.ec_connector

    def _connector_finished(
        self, request: Request
    ) -> tuple[bool, dict[str, Any] | None]:
        """
        Invoke the KV connector request_finished() method if applicable.

        Returns optional kv transfer parameters to be included with the
        request outputs.
        """
        if self.connector is None:
            return False, None

        # Free any out-of-window prefix blocks before we hand the block table to
        # the connector, on the processed-token basis (see `allocate_slots`).
        self.kv_cache_manager.remove_skipped_blocks(
            request_id=request.request_id,
            processed_computed_tokens=max(
                0, request.num_computed_tokens - request.num_in_flight_tokens
            ),
            num_prompt_tokens=request.num_prompt_tokens,
        )

        block_ids = self.kv_cache_manager.get_block_ids_for_computed_tokens(
            request_id=request.request_id,
            num_computed_tokens=request.num_computed_tokens,
        )

        if not isinstance(self.connector, SupportsHMA):
            # NOTE(Kuntai): We should deprecate this code path after we enforce
            # all connectors to support HMA.
            # Hybrid memory allocator should be already turned off for this
            # code path, but let's double-check here.
            assert len(self.kv_cache_config.kv_cache_groups) == 1
            return self.connector.request_finished(request, block_ids[0])

        return self.connector.request_finished_all_groups(request, block_ids)

    def _request_remaining_blocks(self, request: Request) -> int:
        return sum(self._request_remaining_blocks_per_group(request))

    def _request_remaining_blocks_per_group(self, request: Request) -> list[int]:
        """Remaining allocator demand through prefill and speculative promotion."""
        full_num_tokens = min(request.num_tokens, self.max_model_len)
        num_tokens = full_num_tokens
        if self.num_spec_tokens:
            num_tokens = min(
                num_tokens
                + self._spec_successor_tokens(request)
                + self.num_lookahead_tokens,
                self.max_model_len,
            )
        return self.kv_cache_manager.coordinator.get_num_blocks_to_allocate_per_group(
            request_id=request.request_id,
            num_tokens=num_tokens,
            new_computed_blocks=self.kv_cache_manager.empty_kv_cache_blocks.blocks,
            num_encoder_tokens=0,
            total_computed_tokens=request.num_computed_tokens,
            num_tokens_main_model=full_num_tokens,
            apply_admission_cap=True,
        )

    def _lane_main_busy(self) -> bool:
        """Whether main-path work runs that gives blocks back: running
        requests and in-flight prefills, not requests back from a lane job
        (``returned``) that wait for their next one."""
        assert self.lane is not None
        return bool(self.running) or any(
            r.request_id not in self.lane.returned for r in self._inflight_prefills
        )

    def _lane_hot_need(self, request: Request) -> int:
        """History-pool blocks ``request`` still needs."""
        pool = self.host_history_pool
        assert pool is not None
        coordinator = self.kv_cache_manager.coordinator
        remaining = self._request_remaining_blocks_per_group(request)
        return sum(
            remaining[group_id]
            for group_id in range(len(self.kv_cache_config.kv_cache_groups))
            if coordinator.group_block_pool(group_id) is pool
        )

    def _lane_hot_start_up_need(self) -> tuple[int, int]:
        """The history IDs a max_model_len request allocates (its history and
        ring blocks, as the capacity plan counts them) and the hot floor in
        IDs once it has committed, for the lane's start-up check."""
        pool = self.host_history_pool
        ledger = self.kv_cache_manager.admission_ledger
        assert pool is not None and ledger is not None
        plan = ledger.plan
        geo = plan.geometry
        max_len = geo.max_model_len
        own = geo.history_blocks(max_len) + geo.ring_blocks_per_request
        floor = pool.floor_blocks(
            plan.hot_floor_groups(geo.hot_reserve_groups(max_len))
        )
        return own, floor

    def _lane_hot_spare(self, request: Request) -> int:
        """DONATED history IDs above the floor that a lane job for
        ``request`` may borrow and still leave the history pool room for the
        request's blocks, the admitted prefills' and the floor after the
        request's commit (``LongContextAdmissionLedger.blocking_domain``)."""
        pool = self.host_history_pool
        ledger = self.kv_cache_manager.admission_ledger
        assert pool is not None and ledger is not None
        need = sum(
            self._lane_hot_need(r)
            for r in self._inflight_prefills | {request}
            if not r.is_finished()
        )
        floor = max(
            pool.floor_blocks(),
            pool.floor_blocks(
                ledger.plan.hot_floor_groups(ledger.hot_used_after(request))
            ),
        )
        return min(
            pool.num_donated() - pool.floor_blocks(),
            pool.raw_free_blocks() - floor - need,
        )

    def _host_committed_reserve(self) -> int:
        """R_host: fresh private pages the admitted in-flight prefills and
        parked loads still need for their host-group blocks (ring IDs own no
        page). Background SSD writes must leave them free."""
        pool = self.host_history_pool
        assert pool is not None
        group_id = pool.host_group_id
        return sum(
            self._request_remaining_blocks_per_group(request)[group_id]
            for request in self._inflight_prefills
            if not request.is_finished()
        )

    def _inflight_prefill_reserved_blocks(self) -> int:
        """Protect the remaining demand of admitted prefills and async loads."""
        return sum(
            self._request_remaining_blocks(req) for req in self._inflight_prefills
        )

    def _update_waiting_for_remote_kv(self, request: Request) -> None:
        """
        KV Connector: update request state after async recv is finished.

        When the kv transfer is ready, we cache the blocks
        and the request state will be moved back to WAITING from
        WAITING_FOR_REMOTE_KV.
        """
        assert self.connector is not None

        if request.request_id in self.failed_recving_kv_req_ids:
            if self.store_metrics is not None:
                self.store_metrics.fail(request, time.monotonic())
            request.prefix_cache_attempt += 1
            # Request had KV load failures; num_computed_tokens was already
            # updated in _update_requests_with_invalid_blocks
            if request.num_computed_tokens:
                # Cache any valid computed tokens.
                self.kv_cache_manager.cache_blocks(request, request.num_computed_tokens)
            else:
                # No valid computed tokens, release allocated blocks.
                # There may be a local cache hit on retry.
                self.kv_cache_manager.free(request)
                self._inflight_prefills.discard(request)

            self.failed_recving_kv_req_ids.remove(request.request_id)
        else:
            # Now that the blocks are ready, actually cache them.
            if self.store_metrics is not None:
                self.store_metrics.restored(request, time.monotonic())
            # This will cache the blocks iff caching is enabled.
            self.kv_cache_manager.cache_blocks(request, request.num_computed_tokens)

            # on a full prompt hit, we need to re-compute the last token
            # in order to be able to sample the next token
            if request.num_computed_tokens == request.num_tokens:
                request.num_computed_tokens = request.num_tokens - 1

        self.finished_recving_kv_req_ids.remove(request.request_id)

    def _try_promote_blocked_waiting_request(self, request: Request) -> bool:
        """
        Try to promote a blocked waiting request back to schedulable states.
        """
        if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
            # finished_recving_kv_req_ids is populated during
            # update_from_output(), based on worker-side connector signals
            # in KVConnectorOutput.finished_recving
            if request.request_id not in self.finished_recving_kv_req_ids:
                self._store_retry(request, "receive", time.monotonic())
                return False
            self._update_waiting_for_remote_kv(request)
            if request.num_preemptions:
                request.status = RequestStatus.PREEMPTED
            else:
                request.status = RequestStatus.WAITING
            return True

        if request.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR:
            structured_output_req = request.structured_output_request
            if not structured_output_req or structured_output_req.grammar is None:
                return False
            if isinstance(structured_output_req.grammar, Exception):
                self.grammar_compile_error_reqs[request.request_id] = RequestError(
                    "validation_error",
                    "Could not compile the structured output grammar.",
                )
                return False
            request.status = RequestStatus.WAITING
            return True

        if request.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
            assert not request.streaming_queue
            return False

        if request.status == RequestStatus.WAITING_FOR_LANE:
            assert self.lane is not None
            status = self.lane.promote(request, self.kv_cache_manager)
            if status is None:
                return False
            if request.num_computed_tokens == 0:
                self._inflight_prefills.discard(request)
            elif self.ec_connector is not None:
                # The lane confirmed the prefix: the host entries the request
                # pinned for it and no longer reads go back now, not when the
                # main path next confirms tokens.
                self.ec_connector.unpin_request(request, request.num_computed_tokens)
            request.status = status
            return True

        raise AssertionError(
            "Unexpected blocked waiting status in promotion: "
            f"{request.status.name} for request {request.request_id}"
        )

    def _update_from_kv_xfer_finished(self, kv_connector_output: KVConnectorOutput):
        """
        KV Connector: update the scheduler state based on the output.

        The Worker side connectors add finished_recving and
        finished_sending reqs to the output.
        * if finished_sending: free the blocks
        # if finished_recving: add to state so we can
            schedule the request during the next step.
        """

        if self.connector is not None:
            self.connector.update_connector_output(kv_connector_output)
            if self.recompute_failed_loads:
                self._void_failed_loads(self.connector.take_failed_loads())

        # KV Connector:: update recv and send status from last step.
        for req_id in kv_connector_output.finished_recving or ():
            logger.debug("Finished recving KV transfer for request %s", req_id)
            assert req_id in self.requests
            req = self.requests[req_id]
            if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                self.finished_recving_kv_req_ids.add(req_id)
            else:
                assert RequestStatus.is_finished(req.status)
                self._free_blocks(self.requests[req_id])
        for req_id in kv_connector_output.finished_sending or ():
            logger.debug("Finished sending KV transfer for request %s", req_id)
            assert req_id in self.requests
            self._free_blocks(self.requests[req_id])

    def _void_failed_loads(self, req_ids: Iterable[str]) -> None:
        """Void the external hit of requests whose async load failed.

        The load's GPU blocks hold no valid prefix, and they were allocated
        with caching delayed, so nothing was published. Mark the request as a
        failed receive with no computed tokens: when its transfer completes,
        ``_update_waiting_for_remote_kv`` releases all its blocks and the
        request is scheduled again from its local prefix hit. Other requests
        are untouched (no block-ID matching, which separate block spaces
        would make ambiguous).
        """
        for req_id in req_ids:
            request = self.requests.get(req_id)
            if (
                request is None
                or request.status != RequestStatus.WAITING_FOR_REMOTE_KVS
            ):
                # Finished or aborted meanwhile: its blocks are freed with it.
                continue
            logger.warning(
                "External KV load of request %s failed; recomputing it.", req_id
            )
            request.num_computed_tokens = 0
            self.failed_recving_kv_req_ids.add(req_id)

    def _update_requests_with_invalid_blocks(
        self,
        requests: Iterable[Request],
        invalid_block_ids: set[int],
        num_scheduled_tokens: dict[str, int],
        evict_blocks: bool = True,
    ) -> tuple[set[str], int, set[int]]:
        """
        Identify and update requests affected by invalid KV cache blocks.

        This method scans the given requests, detects those with invalid blocks
        and adjusts their `num_computed_tokens` to the longest valid prefix.
        For observability, it also accumulates the total number of tokens that
        will need to be recomputed across all affected requests.

        Args:
            requests: The set of requests to scan for invalid blocks.
            invalid_block_ids: IDs of invalid blocks.
            num_scheduled_tokens: req_id -> number of scheduled tokens.
            evict_blocks: Whether to collect blocks for eviction (False for
                async requests which aren't cached yet).

        Returns:
            tuple:
                - affected_req_ids (set[str]): IDs of requests impacted by
                invalid blocks.
                - total_affected_tokens (int): Total number of tokens that must
                be recomputed across all affected requests.
                - blocks_to_evict (set[int]): Block IDs to evict from cache,
                including invalid blocks and downstream dependent blocks.
        """
        if self.kv_cache_config.block_segments is not None and invalid_block_ids:
            raise ValueError(
                "Bare invalid_block_ids are unsupported with split KV block spaces; "
                "use request-scoped failed loads."
            )
        affected_req_ids: set[str] = set()
        total_affected_tokens = 0
        blocks_to_evict: set[int] = set()
        # If a block is invalid and shared by multiple requests in the batch,
        # these requests must be rescheduled, but only the first will recompute
        # it. This set tracks blocks already marked for recomputation.
        marked_invalid_block_ids: set[int] = set()
        for request in requests:
            is_affected = False
            marked_invalid_block = False
            req_id = request.request_id
            block_groups = self.kv_cache_manager.get_block_ids(req_id)
            # We iterate only over blocks that may contain externally computed
            # tokens
            req_num_computed_tokens = (
                request.num_computed_tokens - num_scheduled_tokens.get(req_id, 0)
            )

            if len(block_groups) > 1:
                # An async hybrid transfer has not published its cache entries.
                # A token offset in one attention group is not a valid restore
                # point for recurrent state or fixed ring/tail groups. Recompute
                # the whole prefix on any group failure, and release all groups
                # only when the transfer completes in _update_waiting_for_remote_kv.
                null_id = self.kv_cache_manager.block_pool.null_block.block_id
                if not any(
                    block_id != null_id and block_id in invalid_block_ids
                    for group in block_groups
                    for block_id in group
                ):
                    # The failure scan also visits RUNNING peers. Unrelated
                    # hybrid requests must not enter single-group recovery.
                    continue
                if not evict_blocks:
                    affected_req_ids.add(req_id)
                    total_affected_tokens += req_num_computed_tokens
                    request.num_computed_tokens = 0
                    continue

            # Synchronous hybrid connector recovery remains unsupported here.
            (req_block_ids,) = block_groups

            req_num_computed_blocks = (
                req_num_computed_tokens + self.block_size - 1
            ) // self.block_size
            for idx, block_id in zip(range(req_num_computed_blocks), req_block_ids):
                if block_id not in invalid_block_ids:
                    continue

                is_affected = True

                if block_id in marked_invalid_block_ids:
                    # This invalid block is shared with a previous request
                    # and was already marked for recomputation.
                    # This means this request can still consider this block
                    # as computed when rescheduled.
                    # Currently this only applies to sync loading; Async
                    # loading does not yet support block sharing
                    continue

                marked_invalid_block_ids.add(block_id)

                if marked_invalid_block:
                    # This request has already marked an invalid block for
                    # recomputation and updated its num_computed_tokens.
                    continue

                marked_invalid_block = True
                # Truncate the computed tokens at the first failed block
                request.num_computed_tokens = idx * self.block_size
                num_affected_tokens = (
                    req_num_computed_tokens - request.num_computed_tokens
                )
                total_affected_tokens += num_affected_tokens

                # collect invalid block and all downstream dependent blocks
                if evict_blocks:
                    blocks_to_evict.update(req_block_ids[idx:])

            if is_affected:
                if not marked_invalid_block:
                    # All invalid blocks of this request are shared with
                    # previous requests and will be recomputed by them.
                    # Revert to considering only cached tokens as computed.
                    # Currently this only applies to sync loading; Async
                    # loading does not yet support block sharing
                    total_affected_tokens += (
                        request.num_computed_tokens - req_num_computed_tokens
                    )
                    request.num_computed_tokens = req_num_computed_tokens

                affected_req_ids.add(request.request_id)

        return affected_req_ids, total_affected_tokens, blocks_to_evict

    def _handle_invalid_blocks(
        self, invalid_block_ids: set[int], num_scheduled_tokens: dict[str, int]
    ) -> set[str]:
        """
        Handle requests affected by invalid KV cache blocks.

        Returns:
            Set of affected request IDs to skip in update_from_output main loop.
        """
        should_fail = not self.recompute_kv_load_failures

        # handle async KV loads (not cached yet, evict_blocks=False)
        async_load_reqs = (
            req
            for req in self.skipped_waiting
            if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        )
        async_failed_req_ids, num_failed_tokens, _ = (
            self._update_requests_with_invalid_blocks(
                async_load_reqs,
                invalid_block_ids,
                num_scheduled_tokens,
                evict_blocks=False,
            )
        )

        total_failed_requests = len(async_failed_req_ids)
        total_failed_tokens = num_failed_tokens

        # handle sync loads (may be cached, collect blocks for eviction)
        sync_failed_req_ids, num_failed_tokens, sync_blocks_to_evict = (
            self._update_requests_with_invalid_blocks(
                self.running, invalid_block_ids, num_scheduled_tokens, evict_blocks=True
            )
        )

        total_failed_requests += len(sync_failed_req_ids)
        total_failed_tokens += num_failed_tokens

        if not total_failed_requests:
            return set()

        if self.store_metrics is not None:
            failure_time = time.monotonic()
            for req_id in async_failed_req_ids | sync_failed_req_ids:
                self.store_metrics.fail(self.requests[req_id], failure_time)

        # evict invalid blocks and downstream dependent blocks from cache
        # only when not using recompute policy (where blocks will be recomputed
        # and reused by other requests sharing them)
        if sync_blocks_to_evict and not self.recompute_kv_load_failures:
            self.kv_cache_manager.evict_blocks(sync_blocks_to_evict)

        if should_fail:
            all_failed_req_ids = async_failed_req_ids | sync_failed_req_ids
            logger.error(
                "Failing %d request(s) due to KV load failure "
                "(failure_policy=fail, %d tokens affected). Request IDs: %s",
                total_failed_requests,
                total_failed_tokens,
                all_failed_req_ids,
            )
            return all_failed_req_ids

        logger.warning(
            "Recovered from KV load failure: "
            "%d request(s) rescheduled (%d tokens affected).",
            total_failed_requests,
            total_failed_tokens,
        )

        # Mark async requests with KV load failures for retry once loading completes
        self.failed_recving_kv_req_ids |= async_failed_req_ids
        # Return sync affected IDs to skip in update_from_output
        return sync_failed_req_ids
