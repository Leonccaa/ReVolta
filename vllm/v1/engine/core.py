# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gc
import os
import queue
import signal
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from enum import IntEnum
from functools import partial
from inspect import isclass, signature
from logging import DEBUG
from multiprocessing.connection import Connection
from multiprocessing.queues import Queue
from typing import TYPE_CHECKING, Any, TypeVar, cast

import msgspec
import zmq

import vllm.envs as envs
from vllm.config import ParallelConfig, VllmConfig
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    stateless_destroy_torch_distributed_process_group,
)
from vllm.distributed.ec_transfer.ec_connector.encoder_output_width import (
    measure_encoder_output_widths,
)
from vllm.envs import enable_envs_cache
from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.logging_utils.dump_input import dump_engine_exception
from vllm.lora.request import LoRARequest
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache import MultiModalCacheMissError
from vllm.tasks import POOLING_TASKS, SupportedTask
from vllm.tracing import instrument, maybe_init_worker_tracer
from vllm.transformers_utils.config import maybe_register_config_serialize_by_value
from vllm.utils import numa_utils
from vllm.utils.gc_utils import (
    freeze_gc_heap,
    maybe_attach_gc_debug_callback,
)
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.utils.mem_utils import format_gib
from vllm.utils.network_utils import make_zmq_socket
from vllm.utils.system_utils import decorate_logs, set_process_title
from vllm.utils.watch_dog import get_watch_dog, start_watch_dog
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    generate_scheduler_kv_cache_config,
    get_kv_cache_configs,
    get_request_block_hasher,
    init_none_hash,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.sched.interface import PauseState, SchedulerInterface
from vllm.v1.core.sched.lane import LaneReportAggregator
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.engine import (
    EEP_NOTIFICATION_CALL_ID,
    EEPNotificationType,
    EngineCoreOutput,
    EngineCoreOutputs,
    EngineCoreReadyResponse,
    EngineCoreRequest,
    EngineCoreRequestType,
    FinishReason,
    PauseMode,
    ReconfigureDistributedRequest,
    ReconfigureRankType,
    RequestError,
    UtilityOutput,
    UtilityResult,
)
from vllm.v1.engine.tensor_ipc import TensorIpcReceiver
from vllm.v1.engine.utils import (
    EngineHandshakeMetadata,
    EngineZmqAddresses,
    SignalCallback,
    get_device_indices,
)
from vllm.v1.executor import Executor
from vllm.v1.kv_cache_interface import KVCacheConfig, get_kv_cache_spec_kind
from vllm.v1.lane import prefill_lane_chunk_limits
from vllm.v1.lane.jobs import LaneReport
from vllm.v1.metrics.stats import SchedulerStats
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder
from vllm.v1.spec_decode.lookup_stats import initialize_owner, merge_output
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.utils import IterationDetails, compute_iteration_details
from vllm.version import __version__ as VLLM_VERSION

logger = init_logger(__name__)


@contextmanager
def _shutdown_step(name: str):
    """Time one shutdown step so a stop log shows which stage dominates."""
    t0 = time.monotonic()
    try:
        yield
    finally:
        logger.info("Shutdown step=%s elapsed=%.3fs", name, time.monotonic() - t0)


if TYPE_CHECKING:
    from vllm.v1.core.history_block_pool import HistoryBlockPool
    from vllm.v1.kv_offload.host.region import HostRegionOwner

HANDSHAKE_TIMEOUT_MINS = 5

_R = TypeVar("_R")  # Return type for collective_rpc


class EngineCore:
    """Inner loop of vLLM's Engine."""

    _lane_can_wait: Callable[[], bool] | None = None

    def __init__(
        self,
        vllm_config: VllmConfig,
        executor_class: type[Executor],
        log_stats: bool,
        executor_fail_callback: Callable | None = None,
        include_finished_set: bool = False,
    ):
        # plugins need to be loaded at the engine/scheduler level too
        from vllm.plugins import load_general_plugins

        load_general_plugins()

        self.vllm_config = vllm_config
        self._shutdown_requested_at: float | None = None
        self._host_region_owner: HostRegionOwner | None = None
        if not vllm_config.parallel_config.data_parallel_rank_local:
            logger.info(
                "Initializing a V1 LLM engine (v%s) with config: %s",
                VLLM_VERSION,
                vllm_config,
            )

        self.log_stats = log_stats
        self.lookup_stats = initialize_owner(vllm_config, log_stats)
        from vllm.v1.spec_decode.lookup_shutdown import LookupStatsShutdown

        self.lookup_stats_shutdown = (
            LookupStatsShutdown(self) if self.lookup_stats else None
        )

        # Setup Model.
        self.model_executor = executor_class(vllm_config)
        if self.lookup_stats is not None:
            statuses = self.model_executor.collective_rpc("get_lookup_stats_status")
            expected_rank = self.lookup_stats.registration.output_rank
            expected = {
                (rank, rank == expected_rank)
                for rank in range(vllm_config.parallel_config.world_size)
            }
            if set(statuses) != expected or len(statuses) != len(expected):
                raise RuntimeError(
                    f"Lookup effective_collect_stats readback failed {statuses!r}"
                )
            logger.info(
                "Lookup effective_collect_stats=True output_rank=%d period=1s",
                expected_rank,
            )
        if executor_fail_callback is not None:
            self.model_executor.register_failure_callback(executor_fail_callback)

        self.available_gpu_memory_for_kv_cache = -1

        if envs.VLLM_ELASTIC_EP_SCALE_UP_LAUNCH:
            self._eep_scale_up_before_kv_init()

        measure_encoder_output_widths(vllm_config, self.collective_rpc)

        try:
            # Setup KV Caches and update CacheConfig after profiling.
            kv_cache_config = self._initialize_kv_caches(vllm_config)
            self.structured_output_manager = StructuredOutputManager(vllm_config)

            # Setup scheduler.
            Scheduler = vllm_config.scheduler_config.get_scheduler_cls()

            if len(kv_cache_config.kv_cache_groups) == 0:  # noqa: SIM102
                # Encoder models without KV cache don't support
                # chunked prefill. But do SSM models?
                if vllm_config.scheduler_config.enable_chunked_prefill:
                    logger.warning(
                        "Disabling chunked prefill for model without KVCache"
                    )
                    vllm_config.scheduler_config.enable_chunked_prefill = False

            scheduler_block_size, hash_block_size = resolve_kv_cache_block_sizes(
                kv_cache_config, vllm_config
            )

            self.scheduler: SchedulerInterface = Scheduler(
                vllm_config=vllm_config,
                kv_cache_config=kv_cache_config,
                structured_output_manager=self.structured_output_manager,
                include_finished_set=include_finished_set,
                log_stats=self.log_stats,
                block_size=scheduler_block_size,
                hash_block_size=hash_block_size,
            )
            lane_states: list[tuple[bool, int | None, bool]] = (
                self.collective_rpc("prefill_lane_running")
                if getattr(self.scheduler, "lane", None) is not None
                else []
            )
            if lane_states and not all(running for running, _, _ in lane_states):
                # A worker found the lane unsupported or over its memory budget.
                cast(Any, self.scheduler).lane = None
            elif (
                hasattr(self.scheduler, "lane")
                and cast(Any, self.scheduler).lane is None
                and vllm_config.prefill_lane_config.enabled
            ):
                # The scheduler turned the lane off after the KV cache was sized
                # (host KV hot region too small); the workers keep theirs idle.
                self.collective_rpc("prefill_lane_left_out")
            if getattr(self.scheduler, "lane", None) is not None:
                cast(Any, self.scheduler).lane.reads_end_input = all(
                    self.collective_rpc("prefill_lane_reads_end_input")
                )
            self.use_spec_decode = vllm_config.speculative_config is not None
            if getattr(self.scheduler, "host_history_pool", None) is not None:
                from vllm.v1.kv_offload.host.region import host_region_layout

                host_layout = host_region_layout(
                    kv_cache_config, vllm_config.instance_id
                )
                host_scheduler = cast(Any, self.scheduler)
                host_scheduler.host_region = host_layout.open(None)
                # Every worker mapped the region in initialize_from_config and this
                # is the last mapping; nothing reopens it by name. Remove the name
                # now so the kernel frees the backing with the last mapping, even
                # if every process is killed.
                host_scheduler.host_region.unlink()
                self._host_region_owner = None
                from vllm.v1.kv_offload.host.persist import create_host_page_ssd

                host_scheduler.host_kv_ssd = create_host_page_ssd(
                    vllm_config,
                    kv_cache_config,
                    host_scheduler.host_history_pool.host_pages,
                    host_scheduler.host_region,
                    host_layout,
                )
                connector_scheduler = getattr(
                    host_scheduler.connector, "connector_scheduler", None
                )
                if host_scheduler.host_kv_ssd is not None and connector_scheduler:
                    connector_scheduler.host_page_ssd = host_scheduler.host_kv_ssd
                    unified = getattr(connector_scheduler, "unified", None)
                    if unified is not None:
                        unified.attach_ssd(host_scheduler.host_kv_ssd)
        except BaseException:
            if self._host_region_owner is not None:
                # Mapped workers can finish teardown on the unlinked inode.
                # Any late worker can only open the name, never recreate it.
                try:
                    self._host_region_owner.cleanup()
                except BaseException:
                    logger.exception("Host KV cleanup failed during startup")
                try:
                    self.model_executor.shutdown()
                except BaseException:
                    logger.exception("Executor shutdown failed during Host KV startup")
            raise
        if self.scheduler.connector is not None:  # type: ignore
            self.model_executor.init_kv_output_aggregator(self.scheduler.connector)  # type: ignore
        if self.scheduler.ec_connector is not None:  # type: ignore
            self.model_executor.init_ec_output_aggregator()
        if vllm_config.prefill_lane_config.enabled:
            self.model_executor.init_lane_output_aggregator()

        mm_registry = MULTIMODAL_REGISTRY
        self.mm_receiver_cache = mm_registry.engine_receiver_cache_from_config(
            vllm_config
        )

        # If a KV connector is initialized for scheduler, we want to collect
        # handshake metadata from all workers so the connector in the scheduler
        # will have the full context
        kv_connector = self.scheduler.get_kv_connector()
        if kv_connector is not None:
            # Collect and store KV connector xfer metadata from workers
            # (after KV cache registration)
            xfer_handshake_metadata = (
                self.model_executor.get_kv_connector_handshake_metadata()
            )

            if xfer_handshake_metadata:
                # xfer_handshake_metadata is list of dicts from workers
                # Each dict already has structure {tp_rank: metadata}
                # Merge all worker dicts into a single dict
                content: dict[int, Any] = {}
                for worker_dict in xfer_handshake_metadata:
                    if worker_dict is not None:
                        content.update(worker_dict)
                kv_connector.set_xfer_handshake_metadata(content)

        # Setup batch queue for pipeline parallelism.
        # Batch queue for scheduled batches. This enables us to asynchronously
        # schedule and execute batches, and is required by pipeline parallelism
        # to eliminate pipeline bubbles.
        self.batch_queue_size = self.model_executor.max_concurrent_batches
        self.batch_queue: (
            deque[tuple[Future[ModelRunnerOutput], SchedulerOutput, Future[Any]]] | None
        ) = None
        if self.batch_queue_size > 1:
            logger.debug("Batch queue is enabled with size %d", self.batch_queue_size)
            self.batch_queue = deque(maxlen=self.batch_queue_size)
            if envs.VLLM_SM70_ASYNC_SCHEDULING_QUEUE_DEPTH > 0:
                logger.info(
                    "SM70 async scheduling queue depth override active: %d",
                    self.batch_queue_size,
                )
        self._sm70_async_cpu_trace_step = 0

        self.is_ec_consumer = (
            vllm_config.ec_transfer_config is None
            or vllm_config.ec_transfer_config.is_ec_consumer
        )
        self.is_pooling_model = vllm_config.model_config.runner_type == "pooling"

        self.request_block_hasher: Callable[[Request], list[BlockHash]] | None = None
        if vllm_config.cache_config.enable_prefix_caching or kv_connector is not None:
            caching_hash_fn = get_hash_fn_by_name(
                vllm_config.cache_config.prefix_caching_hash_algo
            )
            init_none_hash(
                caching_hash_fn,
                kv_transfer_config=vllm_config.kv_transfer_config,
                vllm_config=vllm_config,
            )

            self.request_block_hasher = get_request_block_hasher(
                hash_block_size,
                caching_hash_fn,
                include_next_token=(
                    vllm_config.speculative_config is not None
                    and vllm_config.model_config.hf_config.model_type == "mistral5_nano"
                ),
            )

        self.step_fn = (
            self.step if self.batch_queue is None else self.step_with_batch_queue
        )
        self.async_scheduling = vllm_config.scheduler_config.async_scheduling

        self.aborts_queue = queue.Queue[list[str]]()

        self._idle_state_callbacks: list[Callable] = []

        # Mark the startup heap as static so that it's ignored by GC.
        # Reduces pause times of oldest generation collections.
        freeze_gc_heap()
        # If enable, attach GC debugger after static variable freeze.
        maybe_attach_gc_debug_callback()
        # Enable environment variable cache (e.g. assume no more
        # environment variable overrides after this point)
        enable_envs_cache()

    @staticmethod
    def _schedule_main_step_without_lane(
        vllm_config: VllmConfig, step: int | None
    ) -> None:
        """The prefill lane is off; ``step`` is the workers' main step. Where
        they turned the lane off before sizing the main path's buffers (GPUs
        without peer access), they gave the main path its full step back:
        schedule that. Elsewhere the main path keeps the lane's step, which
        its buffers and graphs were built for."""
        scheduler = vllm_config.scheduler_config
        old = scheduler.max_num_scheduled_tokens
        scheduler.max_num_scheduled_tokens = step
        lane = vllm_config.prefill_lane_config
        if step == old and lane._scheduled_tokens_from_lane:
            logger.warning(
                "The main path keeps the prefill lane's step of %s tokens "
                "(max_num_scheduled_tokens; its buffers were sized before the "
                "lane turned off). For its full step, start with "
                "--prefill-lane-config '{\"enabled\": false}'.",
                step,
            )

    def _kv_cache_configs_without_lane_if_needed(
        self,
        vllm_config: VllmConfig,
        kv_cache_specs: list,
        available_gpu_memory: list[int],
    ) -> list[KVCacheConfig]:
        """The KV cache configs, planned with the prefill lane only where it
        runs. When they fail with it (the KV cache would not hold a
        max_model_len request) and the lane is on by the model profile's
        default, turn it off on every worker, profile the main path again as
        if the lane had been off from the start and plan once more without
        it. A fixed KV cache size is planned again with the same size. Turned
        on explicitly, the lane makes start-up fail there instead."""
        lane = vllm_config.prefill_lane_config
        if lane.enabled:
            running, steps, twins = zip(
                *self.model_executor.collective_rpc("prefill_lane_running")
            )
            if not all(twins):
                # The requested twin may have fallen back to a single runner.
                # All workers must use the same host history layout.
                lane.compact_buffers = False
            if not all(running):
                # A worker found the lane unsupported: plan the KV cache (host
                # KV's lane view included) without it.
                self.model_executor.collective_rpc("drop_prefill_lane")
                lane.enabled = False
                self._schedule_main_step_without_lane(vllm_config, steps[0])
        max_model_len = vllm_config.model_config.max_model_len
        try:
            return get_kv_cache_configs(
                vllm_config, kv_cache_specs, available_gpu_memory
            )
        except ValueError as error:
            if not lane.enabled:
                raise
            without_lane = self.model_executor.collective_rpc("drop_prefill_lane")
            lane.enabled = False
            lane_bytes = [
                max(0, without - memory)
                for without, memory in zip(without_lane, available_gpu_memory)
            ]
            # A planning error may list its problems below a header line.
            head, *items = [
                s.strip().removeprefix("- ").rstrip(".")
                for s in str(error).splitlines()
                if s.strip()
            ] or [type(error).__name__]
            reason = " ".join(
                [head] + [f"({i}) {item}" for i, item in enumerate(items, 1)]
            )
            fixed = vllm_config.cache_config.kv_cache_memory_bytes
            if not lane.enabled_by_default:
                off = "--prefill-lane-config '{\"enabled\": false}'"
                chunk, full = prefill_lane_chunk_limits(vllm_config)
                smaller = (
                    "lower chunk_tokens and chunk_tokens_full in "
                    f"--prefill-lane-config (now {chunk} and {full}; smaller "
                    "chunks leave more KV cache but slow down an idle long "
                    "prompt)"
                )
                if fixed:
                    raise ValueError(
                        "Prefill lane cannot run: the fixed KV cache size "
                        "would not hold a --max-model-len request with the lane "
                        f"on ({reason}). Raise --kv-cache-memory-bytes or lower "
                        "--max-model-len. With Host KV the lane's view takes "
                        f"room in it too: {smaller}, or turn the lane off with "
                        f"{off}."
                    ) from error
                raise ValueError(
                    "Prefill lane cannot run: the KV cache would not hold a "
                    f"--max-model-len request with the lane ({reason}). With the "
                    "lane off, the KV cache profiled again would be up to "
                    f"{format_gib(max(lane_bytes))} GiB larger on a rank. Raise "
                    f"--gpu-memory-utilization, lower --max-model-len, {smaller}, "
                    f"or turn the lane off with {off}."
                ) from error
            # An auto-fit context length from the failed plan does not carry
            # over.
            vllm_config.model_config.max_model_len = max_model_len
            if fixed:
                # A fixed size does not take the lane's memory, but host KV
                # plans the lane's view inside it: plan it again without the
                # lane, with the same size.
                logger.warning(
                    "Prefill lane disabled: the fixed KV cache size would not "
                    "hold a --max-model-len request with it (%s); planning it "
                    "again without the lane, with the same size.",
                    reason,
                )
            else:
                logger.warning(
                    "Prefill lane disabled: the KV cache would not hold a "
                    "--max-model-len request with it (%s). With the lane off, "
                    "the KV cache profiled again is up to %s GiB larger on a "
                    "rank; planning it again without the lane.",
                    reason,
                    format_gib(max(lane_bytes)),
                )
            available_gpu_memory = without_lane
            self.available_gpu_memory_for_kv_cache = available_gpu_memory[0]
            self._schedule_main_step_without_lane(
                vllm_config, vllm_config.scheduler_config.max_num_scheduled_tokens
            )
            return get_kv_cache_configs(
                vllm_config, kv_cache_specs, available_gpu_memory
            )

    @instrument(span_name="Prepare model")
    def _initialize_kv_caches(self, vllm_config: VllmConfig) -> KVCacheConfig:
        start = time.time()

        # Get all kv cache needed by the model
        kv_cache_specs = self.model_executor.get_kv_cache_specs()

        has_kv_cache = any(kv_cache_spec for kv_cache_spec in kv_cache_specs)
        if has_kv_cache:
            if envs.VLLM_ELASTIC_EP_SCALE_UP_LAUNCH:
                # NOTE(yongji): should already be set
                # during _eep_scale_up_before_kv_init
                assert self.available_gpu_memory_for_kv_cache > 0
                available_gpu_memory = [self.available_gpu_memory_for_kv_cache] * len(
                    kv_cache_specs
                )
            else:
                # Profiles the peak memory usage of the model to determine how
                # much memory can be allocated for kv cache.
                available_gpu_memory = self.model_executor.determine_available_memory()
                self.available_gpu_memory_for_kv_cache = available_gpu_memory[0]
        else:
            # Attention free models don't need memory for kv cache
            available_gpu_memory = [0] * len(kv_cache_specs)

        assert len(kv_cache_specs) == len(available_gpu_memory)

        # Track max_model_len before KV cache config to detect auto-fit changes
        max_model_len_before = vllm_config.model_config.max_model_len

        kv_cache_configs = self._kv_cache_configs_without_lane_if_needed(
            vllm_config, kv_cache_specs, available_gpu_memory
        )

        # If auto-fit reduced max_model_len, sync the new value to workers.
        # This is needed because workers were spawned before memory profiling
        # and have the original (larger) max_model_len cached.
        max_model_len_after = vllm_config.model_config.max_model_len
        if max_model_len_after != max_model_len_before:
            self.collective_rpc("update_max_model_len", args=(max_model_len_after,))

        scheduler_kv_cache_config = generate_scheduler_kv_cache_config(kv_cache_configs)
        vllm_config.cache_config.num_gpu_blocks = scheduler_kv_cache_config.num_blocks
        kv_cache_groups = scheduler_kv_cache_config.kv_cache_groups
        if kv_cache_groups:
            participating_block_sizes = [
                group.kv_cache_spec.block_size
                for group in kv_cache_groups
                if group.kv_cache_spec.prefix_cacheable
            ]
            vllm_config.cache_config.block_size = min(
                participating_block_sizes
                or [group.kv_cache_spec.block_size for group in kv_cache_groups]
            )

        vllm_config.validate_block_size()

        # Initialize kv cache and warmup the execution
        if scheduler_kv_cache_config.host_kv_layers:
            from vllm.v1.kv_offload.host.region import (
                HostRegionOwner,
                host_region_layout,
            )

            self._host_region_owner = HostRegionOwner(
                host_region_layout(scheduler_kv_cache_config, vllm_config.instance_id)
            )
        self.model_executor.initialize_from_config(kv_cache_configs)

        elapsed = time.time() - start
        compile_time = vllm_config.compilation_config.compilation_time
        encoder_compile_time = vllm_config.compilation_config.encoder_compilation_time
        if encoder_compile_time > 0:
            logger.info_once(
                "init engine (profile, create kv cache, warmup model) took "
                "%.2f s (compilation: %.2f s — language_model: %.2f s, "
                "encoder: %.2f s)",
                elapsed,
                compile_time + encoder_compile_time,
                compile_time,
                encoder_compile_time,
            )
        elif compile_time > 0:
            logger.info_once(
                "init engine (profile, create kv cache, warmup model) took "
                "%.2f s (compilation: %.2f s)",
                elapsed,
                compile_time,
            )
        else:
            logger.info_once(
                "init engine (profile, create kv cache, warmup model) took %.2f s",
                elapsed,
            )
        return scheduler_kv_cache_config

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        return self.model_executor.supported_tasks

    def get_kv_cache_group_metadata(self) -> list[dict[str, int | str | None]]:
        """Return msgspec-serializable metadata for scheduler KV cache groups."""
        kv_cache_config = getattr(self.scheduler, "kv_cache_config", None)
        if kv_cache_config is None:
            return []

        metadata: list[dict[str, int | str | None]] = []
        for group_idx, group in enumerate(kv_cache_config.kv_cache_groups):
            spec = group.kv_cache_spec
            metadata.append(
                {
                    "group_idx": group_idx,
                    "kind": get_kv_cache_spec_kind(spec).value,
                    "block_size": spec.block_size,
                    "sliding_window": getattr(spec, "sliding_window", None),
                }
            )
        return metadata

    def add_request(self, request: Request, request_wave: int = 0):
        """Add request to the scheduler.

        `request_wave`: indicate which wave of requests this is expected to
        belong to in DP case
        """
        # Validate the request_id type.
        if not isinstance(request.request_id, str):
            raise TypeError(
                f"request_id must be a string, got {type(request.request_id)}"
            )

        if pooling_params := request.pooling_params:
            supported_pooling_tasks = [
                task for task in self.get_supported_tasks() if task in POOLING_TASKS
            ]

            if pooling_params.task not in supported_pooling_tasks:
                raise ValueError(
                    f"Unsupported task: {pooling_params.task!r} "
                    f"Supported tasks: {supported_pooling_tasks}"
                )

        if request.kv_transfer_params is not None and (
            not self.scheduler.get_kv_connector()
        ):
            logger.warning(
                "Got kv_transfer_params, but no KVConnector found. "
                "Disabling KVTransfer for this request."
            )

        if (
            request.ec_transfer_params is not None
            and self.scheduler.get_ec_connector() is None
        ):
            logger.warning(
                "Got ec_transfer_params, but no ECConnector found. "
                "Disabling ECTransfer for this request."
            )

        self.scheduler.add_request(request)
        if request.abort_immediately:
            # Immediately abort so the connector's request_finished hook runs
            # to free any pre-admission KV-transfer resources.
            self.abort_requests([request.request_id])

    def abort_requests(self, request_ids: list[str]):
        """Abort requests from the scheduler."""

        # TODO: The scheduler doesn't really need to know the
        # specific finish reason, TBD whether we propagate that
        # (i.e. client-aborted vs stop criteria met).
        self.scheduler.finish_requests(request_ids, RequestStatus.FINISHED_ABORTED)

    @contextmanager
    def log_error_detail(self, scheduler_output: SchedulerOutput):
        """Execute the model and log detailed info on failure."""
        try:
            yield
        except Exception as err:
            # We do not want to catch BaseException here since we're only
            # interested in dumping info when the exception is due to an
            # error from execute_model itself.

            # NOTE: This method is exception-free
            dump_engine_exception(
                self.vllm_config, scheduler_output, self.scheduler.make_stats()
            )
            raise err

    @contextmanager
    def log_iteration_details(self, scheduler_output: SchedulerOutput | None):
        if not self.vllm_config.observability_config.enable_logging_iteration_details:
            yield
            return
        # 0-token step: let the dummy_batch wrapper log it (avoids double-log).
        if scheduler_output and scheduler_output.total_num_scheduled_tokens == 0:
            yield
            return
        self._iteration_index = getattr(self, "_iteration_index", 0)
        # scheduler_output=None marks a DP dummy iteration.
        if scheduler_output is None:
            iteration_details = IterationDetails(0, 0, 0, 0)
            is_dummy = True
        else:
            iteration_details = compute_iteration_details(scheduler_output)
            is_dummy = False
        before = time.monotonic()
        yield
        logger.info(
            "".join(
                [
                    "Iteration(",
                    str(self._iteration_index),
                    "): ",
                    str(iteration_details.num_ctx_requests),
                    " context requests, ",
                    str(iteration_details.num_ctx_tokens),
                    " context tokens, ",
                    str(iteration_details.num_generation_requests),
                    " generation requests, ",
                    str(iteration_details.num_generation_tokens),
                    " generation tokens, iteration elapsed time: ",
                    format((time.monotonic() - before) * 1000, ".2f"),
                    " ms",
                    " (dummy)" if is_dummy else "",
                ]
            )
        )
        self._iteration_index += 1

    def step(self) -> tuple[dict[int, EngineCoreOutputs], bool]:
        """Schedule, execute, and make output.

        Returns tuple of outputs and a flag indicating whether the model
        was executed.
        """

        # Check for any requests remaining in the scheduler - unfinished,
        # or finished and not yet removed from the batch.
        if not self._has_scheduler_work():
            return {}, False
        scheduler_output = self.scheduler.schedule()
        future = self.model_executor.execute_model(scheduler_output, non_block=True)
        grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
        with (
            self.log_error_detail(scheduler_output),
            self.log_iteration_details(scheduler_output),
        ):
            model_output = future.result()
            if model_output is None:
                model_output = self.model_executor.sample_tokens(grammar_output)

        # Before processing the model output, process any aborts that happened
        # during the model execution.
        self._process_aborts_queue()
        merge_output(self, model_output)
        engine_core_outputs = self.scheduler.update_from_output(
            scheduler_output, model_output
        )

        return engine_core_outputs, scheduler_output.total_num_scheduled_tokens > 0

    def post_step(self, model_executed: bool) -> None:
        # When using async scheduling we can't get draft token ids in advance,
        # so we update draft token ids in the worker process and don't
        # need to update draft token ids here.
        if not self.async_scheduling and self.use_spec_decode and model_executed:
            # Take the draft token ids.
            draft_token_ids = self.model_executor.take_draft_token_ids()
            if draft_token_ids is not None:
                self.scheduler.update_draft_token_ids(draft_token_ids)

    def step_with_batch_queue(
        self,
    ) -> tuple[dict[int, EngineCoreOutputs] | None, bool]:
        """Schedule and execute batches with the batch queue.
        Note that if nothing to output in this step, None is returned.

        The execution flow is as follows:
        1. Try to schedule a new batch if the batch queue is not full.
        If a new batch is scheduled, directly return an empty engine core
        output. In other words, fulfilling the batch queue has a higher priority
        than getting model outputs.
        2. If there is no new scheduled batch, meaning that the batch queue
        is full or no other requests can be scheduled, we block until the first
        batch in the job queue is finished.
        3. Update the scheduler from the output.
        """

        batch_queue = self.batch_queue
        assert batch_queue is not None

        trace_enabled = envs.VLLM_SM70_ASYNC_CPU_TRACE
        trace_step = self._sm70_async_cpu_trace_step
        trace_log = trace_enabled and (
            trace_step % envs.VLLM_SM70_ASYNC_CPU_TRACE_EVERY == 0
        )
        if trace_enabled:
            self._sm70_async_cpu_trace_step += 1
        trace_t0 = time.perf_counter() if trace_log else 0.0
        trace_schedule_ms = 0.0
        trace_execute_submit_ms = 0.0
        trace_sample_submit_ms = 0.0
        trace_wait_ms = 0.0
        trace_update_ms = 0.0
        trace_scheduled_tokens = 0

        # Try to schedule a new batch if the batch queue is not full, but
        # the scheduler may return an empty batch if all requests are scheduled.
        # Note that this is not blocking.
        assert len(batch_queue) < self.batch_queue_size

        model_executed = False
        deferred_scheduler_output = None
        if self._has_scheduler_work() and not (
            batch_queue and self._lane_can_wait and self._lane_can_wait()
        ):
            trace_schedule_t0 = time.perf_counter() if trace_log else 0.0
            scheduler_output = self.scheduler.schedule()
            if trace_log:
                trace_schedule_ms = (time.perf_counter() - trace_schedule_t0) * 1000.0
                trace_scheduled_tokens = scheduler_output.total_num_scheduled_tokens
            with self.log_error_detail(scheduler_output):
                trace_execute_t0 = time.perf_counter() if trace_log else 0.0
                exec_future = self.model_executor.execute_model(
                    scheduler_output, non_block=True
                )
                if trace_log:
                    trace_execute_submit_ms = (
                        time.perf_counter() - trace_execute_t0
                    ) * 1000.0
            if self.is_ec_consumer:
                model_executed = scheduler_output.total_num_scheduled_tokens > 0

            if self.is_pooling_model or not model_executed:
                # No sampling required (no requests scheduled).
                future = cast(Future[ModelRunnerOutput], exec_future)
            else:
                if not scheduler_output.pending_structured_output_tokens:
                    # We aren't waiting for any tokens, get any grammar output
                    # and sample immediately.
                    trace_sample_t0 = time.perf_counter() if trace_log else 0.0
                    # The async scheduler has no earlier structured step to
                    # consume here, but this step can still have draft placeholders.
                    requests = getattr(self.scheduler, "requests", None)
                    if (
                        requests is not None
                        and self.async_scheduling
                        and self.use_spec_decode
                        and scheduler_output.has_structured_output_requests
                        and any(
                            -1 in tokens
                            and (request := requests.get(req_id)) is not None
                            and request.use_structured_output
                            and not request.is_prefill_chunk
                            for req_id, tokens in (
                                scheduler_output.scheduled_spec_decode_tokens.items()
                            )
                        )
                    ):
                        draft_token_ids = self.model_executor.take_draft_token_ids()
                        if draft_token_ids is not None:
                            self.scheduler.update_draft_token_ids_in_output(
                                draft_token_ids, scheduler_output
                            )
                    grammar_output = self.scheduler.get_grammar_bitmask(
                        scheduler_output
                    )
                    future = self.model_executor.sample_tokens(
                        grammar_output, non_block=True
                    )
                    if trace_log:
                        trace_sample_submit_ms = (
                            time.perf_counter() - trace_sample_t0
                        ) * 1000.0
                else:
                    # We need to defer sampling until we have processed the model output
                    # from the prior step.
                    deferred_scheduler_output = scheduler_output

            if not deferred_scheduler_output:
                # Add this step's future to the queue.
                batch_queue.appendleft((future, scheduler_output, exec_future))
                if (
                    model_executed
                    and len(batch_queue) < self.batch_queue_size
                    and not batch_queue[-1][0].done()
                ):
                    # Don't block on next worker response unless the queue is full
                    # or there are no more requests to schedule.
                    if trace_log:
                        logger.info(
                            "SM70 async cpu trace step=%d mode=enqueue_return "
                            "total_ms=%.3f schedule_ms=%.3f "
                            "execute_submit_ms=%.3f sample_submit_ms=%.3f "
                            "queue_len=%d queue_size=%d scheduled_tokens=%d "
                            "oldest_done=%s",
                            trace_step,
                            (time.perf_counter() - trace_t0) * 1000.0,
                            trace_schedule_ms,
                            trace_execute_submit_ms,
                            trace_sample_submit_ms,
                            len(batch_queue),
                            self.batch_queue_size,
                            trace_scheduled_tokens,
                            batch_queue[-1][0].done(),
                        )
                    return None, True

        elif not batch_queue:
            # Queue is empty. We should not reach here since this method should
            # only be called when the scheduler contains requests or the queue
            # is non-empty.
            return None, False

        # Block until the next result is available.
        future, scheduler_output, exec_model_fut = batch_queue.pop()
        with (
            self.log_error_detail(scheduler_output),
            self.log_iteration_details(scheduler_output),
        ):
            trace_wait_t0 = time.perf_counter() if trace_log else 0.0
            model_output = future.result()
            if trace_log:
                trace_wait_ms = (time.perf_counter() - trace_wait_t0) * 1000.0
            if model_output is None:
                # None from sample_tokens() implies that the original execute_model()
                # call failed - raise that exception.
                exec_model_fut.result()
                raise RuntimeError("unexpected error")

        # Before processing the model output, process any aborts that happened
        # during the model execution.
        self._process_aborts_queue()
        trace_update_t0 = time.perf_counter() if trace_log else 0.0
        merge_output(self, model_output)
        engine_core_outputs = self.scheduler.update_from_output(
            scheduler_output, model_output
        )
        if trace_log:
            trace_update_ms = (time.perf_counter() - trace_update_t0) * 1000.0

        # NOTE(nick): We can either handle the deferred tasks here or save
        # in a field and do it immediately once step_with_batch_queue is
        # re-called. The latter slightly favors TTFT over TPOT/throughput.
        if deferred_scheduler_output:
            # If we are doing speculative decoding with structured output,
            # we need to get the draft token ids from the prior step before
            # we can compute the grammar bitmask for the deferred request.
            if self.use_spec_decode:
                draft_token_ids = self.model_executor.take_draft_token_ids()
                assert draft_token_ids is not None
                # Update the draft token ids in the scheduler output to
                # filter out the invalid spec tokens, which will be padded
                # with -1 and skipped by the grammar bitmask computation.
                self.scheduler.update_draft_token_ids_in_output(
                    draft_token_ids, deferred_scheduler_output
                )
            # We now have the tokens needed to compute the bitmask for the
            # deferred request. Get the bitmask and call sample tokens.
            grammar_output = self.scheduler.get_grammar_bitmask(
                deferred_scheduler_output
            )
            future = self.model_executor.sample_tokens(grammar_output, non_block=True)
            batch_queue.appendleft((future, deferred_scheduler_output, exec_future))

        if trace_log:
            logger.info(
                "SM70 async cpu trace step=%d mode=block_result total_ms=%.3f "
                "schedule_ms=%.3f execute_submit_ms=%.3f "
                "sample_submit_ms=%.3f wait_ms=%.3f update_ms=%.3f "
                "queue_len=%d queue_size=%d scheduled_tokens=%d "
                "deferred_sample=%s",
                trace_step,
                (time.perf_counter() - trace_t0) * 1000.0,
                trace_schedule_ms,
                trace_execute_submit_ms,
                trace_sample_submit_ms,
                trace_wait_ms,
                trace_update_ms,
                len(batch_queue),
                self.batch_queue_size,
                trace_scheduled_tokens,
                deferred_scheduler_output is not None,
            )

        return engine_core_outputs, model_executed

    def _process_aborts_queue(self):
        if not self.aborts_queue.empty():
            request_ids = []
            while not self.aborts_queue.empty():
                ids = self.aborts_queue.get_nowait()
                # Should be a list here, but also handle string just in case.
                request_ids.extend((ids,) if isinstance(ids, str) else ids)
            # More efficient to abort all as a single batch.
            self.abort_requests(request_ids)

    def _has_scheduler_work(self) -> bool:
        if self.scheduler.has_requests():
            return True
        if getattr(self, "_shutdown_requested_at", None) is not None:
            return False
        connector = self.scheduler.get_ec_connector()
        return connector is not None and connector.needs_idle_poll()

    def request_shutdown(self) -> None:
        """Record t0 once, at REQUESTED, including request-drain time."""
        if getattr(self, "_shutdown_requested_at", None) is None:
            self._shutdown_requested_at = time.monotonic()
        if (
            getattr(self, "shutdown_state", EngineShutdownState.RUNNING)
            == EngineShutdownState.RUNNING
        ):
            self.shutdown_state = EngineShutdownState.REQUESTED

    def shutdown_deadline(self) -> float | None:
        """Shared absolute monotonic deadline: t0 + shutdown_timeout - 5s.

        None before REQUESTED. page ownership, tiering and host SSD persistence must
        consume this same
        deadline; zero/expired budget never authorizes releasing live IO.
        """
        t0 = getattr(self, "_shutdown_requested_at", None)
        if t0 is None:
            return None
        return t0 + self.vllm_config.shutdown_timeout - 5.0

    def _drain_host_kv(
        self, host_scheduler: Any, host_pool: "HistoryBlockPool", deadline: float
    ) -> None:
        from vllm.v1.kv_offload.host.shutdown import remaining, wait_until

        queue = getattr(self, "batch_queue", None)
        while queue:
            future, scheduled, execute_future = queue[-1]
            output = wait_until(future.result, deadline, "batch-output")
            if output is None:
                wait_until(execute_future.result, deadline, "batch-execute")
                raise RuntimeError("Host KV shutdown has a failed batch")
            self.scheduler.update_from_output(scheduled, output)
            queue.pop()
        receipts = wait_until(
            lambda: self.model_executor.collective_rpc(
                "drain_host_kv", timeout=remaining(deadline)
            ),
            deadline,
            "rank-drain",
        )
        ranks = [rank for rank, _, _ in receipts]
        self._host_kv_received_ranks = ranks
        expected = set(range(host_pool.host_pages.num_workers))
        failures = [error for _, _, error in receipts if error is not None]
        if set(ranks) != expected or len(ranks) != len(expected) or failures:
            raise RuntimeError(
                f"Host KV drain failed, retaining resources {receipts!r}"
            )
        for _, output, _ in receipts:
            if output is not None and output.kv_connector_worker_meta is not None:
                host_scheduler.update_host_kv_output(output)
                host_scheduler.connector.update_connector_output(output)
        # SSD IO owners (negative ids) retire in final_flush after worker IO.
        if host_pool._jobs or any(
            p.ticket or any(job_id >= 0 for job_id in p.io)
            for p in host_pool.host_pages.pages
        ):
            raise RuntimeError("Host KV drain left owners, retaining resources")
        if host_pool.host_pages.watermark != host_scheduler.current_step:
            raise RuntimeError("Host KV drain left a step gap, retaining resources")
        self._host_kv_drained = True

    def _host_kv_shutdown_deadline(self) -> float | None:
        """Read the shared deadline owned by the shutdown controller."""
        return self.shutdown_deadline()

    def shutdown(self):
        if getattr(self, "_shutdown_requested_at", None) is None:
            self.request_shutdown()
        controller = getattr(self, "lookup_stats_shutdown", None)
        if controller is None:
            return self._shutdown_resources()
        if not controller.lock.acquire(blocking=False):
            return
        try:
            if controller.started:
                return
            controller.started = True
            controller.protect_uniproc()
            shared = self.shutdown_deadline()
            assert shared is not None
            controller.drain_batches(shared)
            return self._shutdown_resources()
        except BaseException as error:
            if controller.receipt is None:
                receipt = controller.finish(
                    prerequisite_error=f"prerequisite_failed/{type(error).__name__}"
                )
                if not receipt.isolated and not getattr(
                    self, "_host_kv_quarantined", False
                ):
                    self._shutdown_model_executor()
            raise
        finally:
            controller.lock.release()

    def _shutdown_model_executor(self) -> None:
        with _shutdown_step("model-executor-shutdown"):
            # Worker cleanup shares the request-drain budget.
            self.model_executor._worker_shutdown_requested_at = (
                self._shutdown_requested_at
            )
            self.model_executor.shutdown()

    def _release_host_region(self) -> None:
        """Release the Host KV region after worker retirement."""
        scheduler = cast(Any, self.scheduler)
        if getattr(scheduler, "host_region", None) is not None:
            with _shutdown_step("host-kv-release"):
                scheduler.release_host_region()

    def _shutdown_resources(self):
        if getattr(self, "_host_kv_shutdown_complete", False):
            return
        if getattr(self, "_host_kv_quarantined", False):
            raise RuntimeError("Host KV shutdown quarantined; retaining resources")
        host_scheduler = cast(Any, self.scheduler)
        host_pool = getattr(host_scheduler, "host_history_pool", None)
        deadline = None
        if host_pool is not None:
            deadline = self.shutdown_deadline()
            assert deadline is not None
        try:
            if (
                host_pool is not None
                and self.model_executor
                and not getattr(self, "_host_kv_drained", False)
            ):
                assert deadline is not None
                with _shutdown_step("drain-host-kv"):
                    self._drain_host_kv(host_scheduler, host_pool, deadline)
            host_ssd = getattr(host_scheduler, "host_kv_ssd", None)
            if host_ssd is not None:
                from vllm.v1.kv_offload.host.persist import plan_final_flush

                host_scheduler.host_kv_flush_plan = plan_final_flush(
                    host_ssd.options["shutdown_flush_timeout_s"],
                    self.vllm_config.shutdown_timeout,
                    self._host_kv_shutdown_deadline(),
                    time.monotonic(),
                    getattr(self, "_shutdown_requested_at", None),
                )
            controller = getattr(self, "lookup_stats_shutdown", None)
            if controller is not None:
                receipt = controller.finish()
                if receipt.isolated:
                    return
            self.structured_output_manager.clear_backend()
            # Host KV is drained: persist (SSD final flush) before the executor
            # stop, whose host-memory release is bounded by worker reaping. The
            # executor stops even if the SSD shutdown runs out of the deadline.
            try:
                if self.scheduler and deadline is not None:
                    with _shutdown_step("scheduler-shutdown"):
                        self.scheduler.shutdown(deadline=deadline)
            finally:
                if self.model_executor:
                    self._shutdown_model_executor()
            # An exiting process releases the region after its retirement
            # receipt, inside its reap budget. See _shutdown_for_process_exit().
            if not getattr(self, "_exiting_process", False):
                self._release_host_region()
            if self.scheduler and deadline is None:
                with _shutdown_step("scheduler-shutdown"):
                    self.scheduler.shutdown()
        except TimeoutError as error:
            if host_pool is None:
                raise
            self._host_kv_quarantined = True
            skip_writeback = self.vllm_config.shutdown_timeout == 0
            if skip_writeback:
                logger.info(
                    "Host KV final write-back skipped because --shutdown-timeout "
                    "is 0; unwritten pages will miss after restart. To preserve "
                    "them, set a positive timeout (recommended: 20 seconds)."
                )
            else:
                logger.exception(
                    "Host KV shutdown quarantined (not a successful drain or SIGKILL): "
                    "deadline=%s status=%s pending_seals=%d missing_ranks=%s",
                    deadline,
                    host_pool.host_pages.diagnostics(),
                    sum(
                        len(p) for p in getattr(host_pool, "pending_seals", {}).values()
                    ),
                    sorted(
                        set(range(host_pool.host_pages.num_workers))
                        - set(getattr(self, "_host_kv_received_ranks", ()))
                    ),
                )
            from vllm.v1.executor.multiproc_executor import MultiprocExecutor

            # Core keeps its mapping. Separate workers retire their own IO
            # before unmapping; an in-process drain can still be using it.
            if isinstance(self.model_executor, MultiprocExecutor) and not getattr(
                self, "_host_kv_drained", False
            ):
                controller = getattr(self, "lookup_stats_shutdown", None)
                if controller is not None:
                    controller.finish(
                        prerequisite_error=f"prerequisite_failed/{type(error).__name__}"
                    )
                # No final flush follows, so there is nothing to defer worker
                # reaping for. Reap now: with a positive timeout the error below
                # skips the later reap_workers() in _shutdown_for_process_exit.
                self.model_executor._defer_worker_reap = False
                self._shutdown_model_executor()
            if skip_writeback:
                return
            raise

        # Undo the gc.freeze() from __init__ so that the objects allocated
        # during engine startup (model weights, KV caches, etc.) become
        # visible to the garbage collector again. Without this, deleting
        # the engine in-process (e.g. unit tests) leaks GPU memory.
        gc.unfreeze()
        # Tear down distributed state initialized in this EngineCore process
        # before it exits and release cached memory.
        with _shutdown_step("dist-env-cleanup"):
            cleanup_dist_env_and_memory()
        if host_pool is not None:
            self._host_kv_shutdown_complete = True
        self._resources_shutdown_complete = True

    def profile(self, is_start: bool = True, profile_prefix: str | None = None):
        self.model_executor.profile(is_start, profile_prefix)

    def reset_mm_cache(self):
        # NOTE: Since this is mainly for debugging, we don't attempt to
        # re-sync the internal caches (P0 sender, P1 receiver)
        if self.scheduler.has_unfinished_requests():
            logger.warning(
                "Resetting the multi-modal cache when requests are "
                "in progress may lead to desynced internal caches."
            )

        # The cache either exists in EngineCore or WorkerWrapperBase
        if self.mm_receiver_cache is not None:
            self.mm_receiver_cache.clear_cache()

        self.model_executor.reset_mm_cache()

    def reset_prefix_cache(
        self, reset_running_requests: bool = False, reset_connector: bool = False
    ) -> bool:
        return self.scheduler.reset_prefix_cache(
            reset_running_requests, reset_connector
        )

    def reset_encoder_cache(self) -> None:
        """Reset the encoder cache to invalidate all cached encoder outputs.

        This should be called when model weights are updated to ensure
        stale vision embeddings computed with old weights are not reused.
        Clears both the scheduler's cache manager and the GPU model runner's cache.
        """
        # NOTE: Since this is mainly for debugging, we don't attempt to
        # re-sync the internal caches (P0 sender, P1 receiver)
        if self.scheduler.has_unfinished_requests():
            logger.warning(
                "Resetting the encoder cache when requests are "
                "in progress may lead to desynced internal caches."
            )

        # Reset the scheduler's encoder cache manager (logical state)
        self.scheduler.reset_encoder_cache()
        # Reset the GPU model runner's encoder cache (physical storage)
        self.model_executor.reset_encoder_cache()

    def _reset_caches(
        self,
        reset_running_requests: bool = True,
        reset_connector: bool = True,
        reset_mm_cache: bool = True,
    ) -> None:
        # reset_connector=True so external connectors clear alongside
        # local caches, matching the pause_generation(clear_cache=True)
        # contract. No-op when no connector is configured.
        self.reset_prefix_cache(
            reset_running_requests=reset_running_requests,
            reset_connector=reset_connector,
        )
        if reset_mm_cache:
            self.reset_mm_cache()
        self.reset_encoder_cache()

    def pause_scheduler(
        self, mode: PauseMode = "abort", clear_cache: bool = True
    ) -> Future | None:
        """Pause generation; behavior depends on mode.

        All pause modes queue new adds -- "abort" and "keep" skip step();
        "wait" allows step() so in-flight requests can drain.

        - ``abort``: Set PAUSED_NEW, abort all requests, wait for abort
          outputs to be sent (when running with output_queue), optionally
          clear caches, then complete the returned Future.
        - ``wait``: Set PAUSED_NEW (queue adds, keep stepping); when drained,
          optionally clear caches, then complete the returned Future.
        - ``keep``: Set PAUSED_ALL; return a Future that completes when the
          output queue is empty.
        """
        if mode not in ("keep", "abort", "wait"):
            raise ValueError(f"Invalid pause mode: {mode}")
        if mode == "wait":
            raise ValueError("'wait' mode can't be used in inproc-engine mode")

        if mode == "abort":
            self.scheduler.finish_requests(None, RequestStatus.FINISHED_ABORTED)

        pause_state = PauseState.PAUSED_ALL if mode == "keep" else PauseState.PAUSED_NEW
        self.scheduler.set_pause_state(pause_state)
        if clear_cache:
            self._reset_caches()

        return None

    def resume_scheduler(self) -> None:
        """Resume the scheduler and flush any requests queued while paused."""
        self.scheduler.set_pause_state(PauseState.UNPAUSED)

    def is_scheduler_paused(self) -> bool:
        """Return whether the scheduler is in any pause state."""
        return self.scheduler.pause_state != PauseState.UNPAUSED

    def sleep(self, level: int = 1, mode: PauseMode = "abort") -> None | Future:
        """Put the engine to sleep at the specified level.

        Args:
            level: Sleep level.
                - Level 0: Pause scheduling only. Requests are still accepted
                           but not processed. No GPU memory changes.
                - Level 1: Offload model weights to CPU, discard KV cache.
                - Level 2: Discard all GPU memory.
            mode: Pause mode - how to deal with any existing requests, see
                documentation of pause_scheduler method.
        """

        # Check every worker before aborting requests or clearing caches.
        # An allocator import/binding failure must leave serving untouched.
        if level >= 1:
            self.model_executor.check_sleep()

        # Pause scheduler before sleeping.
        clear_prefix_cache = level >= 1
        pause_future = self.pause_scheduler(mode=mode, clear_cache=clear_prefix_cache)
        if level < 1:
            return pause_future

        # Level 1+: Delegate to executor for GPU memory management
        model_executor = self.model_executor
        if pause_future is None:
            model_executor.sleep(level)
            return None

        future = Future[Any]()

        def pause_complete(f: Future):
            try:
                f.result()  # propagate any exception
                future.set_result(model_executor.sleep(level))
            except Exception as e:
                future.set_exception(e)

        logger.info("Waiting for in-flight requests to complete before sleeping...")
        pause_future.add_done_callback(pause_complete)
        return future

    def wake_up(self, tags: list[str] | None = None):
        """Wake up the engine from sleep.

        Args:
            tags: Tags to wake up. Use ["scheduling"] for level 0 wake up.
        """
        if tags is not None and "scheduling" in tags:
            # Remove "scheduling" from tags if there are other tags to process.
            tags = [t for t in tags if t != "scheduling"]

        if tags is None or tags:
            self.model_executor.wake_up(tags)

        # Resume scheduling (applies to all levels)
        self.resume_scheduler()

    def is_sleeping(self) -> bool:
        """Check if engine is sleeping at any level."""
        return self.is_scheduler_paused() or self.model_executor.is_sleeping

    def execute_dummy_batch(self):
        self.model_executor.execute_dummy_batch()

    def add_lora(self, lora_request: LoRARequest) -> bool:
        return self.model_executor.add_lora(lora_request)

    def remove_lora(self, lora_id: int) -> bool:
        return self.model_executor.remove_lora(lora_id)

    def list_loras(self) -> set[int]:
        return self.model_executor.list_loras()

    def pin_lora(self, lora_id: int) -> bool:
        return self.model_executor.pin_lora(lora_id)

    def save_sharded_state(
        self,
        path: str,
        pattern: str | None = None,
        max_size: int | None = None,
    ) -> None:
        self.model_executor.save_sharded_state(
            path=path, pattern=pattern, max_size=max_size
        )

    def collective_rpc(
        self,
        method: str | Callable[..., _R],
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict[str, Any] | None = None,
    ) -> list[_R]:
        return self.model_executor.collective_rpc(method, timeout, args, kwargs)

    def preprocess_add_request(self, request: EngineCoreRequest) -> tuple[Request, int]:
        """Preprocess the request.

        This function could be directly used in input processing thread to allow
        request initialization running in parallel with Model forward
        """
        # Note on thread safety: no race condition.
        # `mm_receiver_cache` is reset at the end of LLMEngine init,
        # and will only be accessed in the input processing thread afterwards.
        # Account for every Rust SHM handout before admission can reject a
        # request. An aborted request may never reach any encoder worker.
        if self.mm_receiver_cache is not None and request.mm_features:
            request.mm_features = self.mm_receiver_cache.get_and_update_features(
                request.mm_features
            )

        # Rust bypasses InputProcessor. A single oversize item cannot be
        # split across encoder steps, even when chunked prefill is enabled.
        if request.mm_features and envs.VLLM_USE_RUST_FRONTEND:
            budget = self.scheduler.mm_encoder_budget
            if budget is not None:
                for feature in request.mm_features:
                    size = feature.mm_position.get_num_embeds()
                    if size > budget:
                        raise VLLMValidationError(
                            f"{feature.modality} item with {size} embedding tokens "
                            f"exceeds the encoder budget {budget}. Reduce the input "
                            "size or increase --max-num-batched-tokens and "
                            "--encoder-cache-size."
                        )

        req = Request.from_engine_core_request(request, self.request_block_hasher)
        params = req.sampling_params
        # Parallel sampling prefixes each internal ID with the sample index.
        if envs.VLLM_USE_RUST_FRONTEND and params and params.extra_args:
            external_id = request.external_req_id or request.request_id
            if (
                external_id.startswith("chatcmpl-")
                and params.extra_args.pop("_revolta_chat_reasoning", None) is True
            ):
                self.structured_output_manager.apply_chat_reasoning_mask(
                    req, request.reasoning_parser_kwargs
                )
            if (
                external_id.startswith(("chatcmpl-", "resp_"))
                and params.extra_args.pop("_revolta_forced_tools", None) is True
                and req.structured_output_request is not None
            ):
                req.structured_output_request.forced_tools = True
        if req.use_structured_output:
            # Note on thread safety: no race condition.
            # `grammar_init` is only invoked in input processing thread. For
            # `structured_output_manager`, each request is independent and
            # grammar compilation is async. Scheduler always checks grammar
            # compilation status before scheduling request.
            self.structured_output_manager.grammar_init(req)
        return req, request.current_wave

    def _eep_scale_up_before_kv_init(self):
        raise NotImplementedError

    def _eep_send_engine_core_notification(
        self,
        notification_type: EEPNotificationType,
        vllm_config: VllmConfig | None = None,
    ):
        raise NotImplementedError


class EngineShutdownState(IntEnum):
    RUNNING = 0
    REQUESTED = 1
    SHUTTING_DOWN = 2


class EngineCoreProc(EngineCore):
    """ZMQ-wrapper for running EngineCore in background process."""

    _input_queue_cls: type[queue.Queue[tuple[EngineCoreRequestType, Any]]] = queue.Queue
    ENGINE_CORE_DEAD = b"ENGINE_CORE_DEAD"
    _idle_batch_wait_s = 0.0
    _abort_requests_on_shutdown = False
    addresses: EngineZmqAddresses

    @instrument(span_name="EngineCoreProc init")
    def __init__(
        self,
        vllm_config: VllmConfig,
        local_client: bool,
        handshake_address: str,
        executor_class: type[Executor],
        log_stats: bool,
        client_handshake_address: str | None = None,
        tensor_queue: Queue | None = None,
        *,
        engine_index: int = 0,
    ):
        self.input_queue = self._input_queue_cls()
        self.output_queue = queue.Queue[tuple[int, EngineCoreOutputs] | bytes]()
        executor_fail_callback = lambda: self.input_queue.put_nowait(
            (EngineCoreRequestType.EXECUTOR_FAILED, b"")
        )

        self.engine_index = engine_index
        identity = self.engine_index.to_bytes(length=2, byteorder="little")
        self.engines_running = False
        self.shutdown_state = EngineShutdownState.RUNNING
        self.reject_new_requests = False

        # Receiver for tensor IPC
        self.tensor_ipc_receiver: TensorIpcReceiver | None = None
        if tensor_queue is not None:
            self.tensor_ipc_receiver = TensorIpcReceiver(tensor_queue)
            logger.info("Using tensor IPC queue for multimodal tensor sharing")

        with self._perform_handshakes(
            handshake_address,
            identity,
            local_client,
            vllm_config,
            client_handshake_address,
        ) as addresses:
            # Set up data parallel environment.
            self.has_coordinator = addresses.coordinator_output is not None
            self.frontend_stats_publish_address = (
                addresses.frontend_stats_publish_address
            )
            logger.debug(
                "Has DP Coordinator: %s, stats publish address: %s",
                self.has_coordinator,
                self.frontend_stats_publish_address,
            )
            internal_dp_balancing = (
                self.has_coordinator
                and not vllm_config.parallel_config.data_parallel_external_lb
            )
            # Only publish request queue stats to coordinator for "internal"
            # and "hybrid" LB modes.
            self.publish_dp_lb_stats = internal_dp_balancing

            self.addresses = addresses
            self.process_input_queue_block = True
            if envs.VLLM_ELASTIC_EP_SCALE_UP_LAUNCH:
                self._eep_send_engine_core_notification(
                    EEPNotificationType.NEW_CORE_ENGINES_INIT_READY,
                    vllm_config=vllm_config,
                )
            self._init_data_parallel(vllm_config)

            super().__init__(
                vllm_config,
                executor_class,
                log_stats,
                executor_fail_callback,
                internal_dp_balancing,
            )

            self._idle_batch_wait_s = (
                vllm_config.scheduler_config.idle_batch_wait_ms / 1000
            )
            self._lane_readers = self._start_lane_reports()
            # Background Threads and Queues for IO. These enable us to
            # overlap ZMQ socket IO with GPU since they release the GIL,
            # and to overlap some serialization/deserialization with the
            # model forward pass.
            # Threads handle Socket <-> Queues and core_busy_loop uses Queue.
            ready_event = threading.Event()
            input_thread = threading.Thread(
                target=self.process_input_sockets,
                args=(
                    addresses.inputs,
                    addresses.coordinator_input,
                    identity,
                    ready_event,
                ),
                daemon=True,
            )
            input_thread.start()

            self.output_thread = threading.Thread(
                target=self.process_output_sockets,
                args=(
                    addresses.outputs,
                    addresses.coordinator_output,
                    self.engine_index,
                ),
                daemon=True,
            )
            self.output_thread.start()

            # Don't complete handshake until DP coordinator ready message is
            # received.
            while not ready_event.wait(timeout=10):
                if not input_thread.is_alive():
                    raise RuntimeError("Input socket thread died during startup")
                assert addresses.coordinator_input is not None
                logger.info("Waiting for READY message from DP Coordinator...")

    @contextmanager
    def _perform_handshakes(
        self,
        handshake_address: str,
        identity: bytes,
        local_client: bool,
        vllm_config: VllmConfig,
        client_handshake_address: str | None,
    ) -> Generator[EngineZmqAddresses, None, None]:
        """
        Perform startup handshakes.

        For DP=1 or offline mode, this is with the colocated front-end process.

        For DP>1 with internal load-balancing this is with the shared front-end
        process which may reside on a different node.

        For DP>1 with external or hybrid load-balancing, two handshakes are
        performed:
            - With the rank 0 front-end process which retrieves the
              DP Coordinator ZMQ addresses and DP process group address.
            - With the colocated front-end process which retrieves the
              client input/output socket addresses.
        with the exception of the rank 0 and colocated engines themselves which
        don't require the second handshake.

        Here, "front-end" process can mean the process containing the engine
        core client (which is the API server process in the case the API
        server is not scaled out), OR the launcher process running the
        run_multi_api_server() function in serve.py.
        """
        input_ctx = zmq.Context()
        is_local = local_client and client_handshake_address is None
        headless = not local_client
        handshake = self._perform_handshake(
            input_ctx,
            handshake_address,
            identity,
            is_local,
            headless,
            vllm_config,
            vllm_config.parallel_config,
        )
        if client_handshake_address is None:
            # We only need to handshake with one party.
            with handshake as addresses:
                yield addresses
        else:
            # We need to handshake with rank 0 front-end and our colocated frontend.
            assert local_client
            local_handshake = self._perform_handshake(
                input_ctx, client_handshake_address, identity, True, False, vllm_config
            )
            with handshake as addresses, local_handshake as client_addresses:
                # 1. Obtain DP Coordinator zmq address and DP process group address
                #    (addresses).
                # 2. Add front-end input/output addresses from colocated front-end
                #    (client_addresses).
                addresses.inputs = client_addresses.inputs
                addresses.outputs = client_addresses.outputs
                yield addresses

        # Update config which may have changed from the handshake
        vllm_config.__post_init__()

    @contextmanager
    def _perform_handshake(
        self,
        ctx: zmq.Context,
        handshake_address: str,
        identity: bytes,
        local_client: bool,
        headless: bool,
        vllm_config: VllmConfig,
        parallel_config_to_update: ParallelConfig | None = None,
    ) -> Generator[EngineZmqAddresses, None, None]:
        with make_zmq_socket(
            ctx,
            handshake_address,
            zmq.DEALER,
            identity=identity,
            linger=5000,
            bind=False,
        ) as handshake_socket:
            # Register engine with front-end.
            addresses = self.startup_handshake(
                handshake_socket, local_client, headless, parallel_config_to_update
            )
            yield addresses

            # Send ready message.
            ready_msg = {
                "status": "READY",
                "local": local_client,
                "headless": headless,
            }
            # Include config hash for DP configuration validation
            if vllm_config.parallel_config.data_parallel_size > 1:
                ready_msg["parallel_config_hash"] = (
                    vllm_config.parallel_config.compute_hash()
                )

            handshake_socket.send(msgspec.msgpack.encode(ready_msg))

    @staticmethod
    def startup_handshake(
        handshake_socket: zmq.Socket,
        local_client: bool,
        headless: bool,
        parallel_config: ParallelConfig | None = None,
    ) -> EngineZmqAddresses:
        # Send registration message.
        handshake_socket.send(
            msgspec.msgpack.encode(
                {
                    "status": "HELLO",
                    "local": local_client,
                    "headless": headless,
                }
            )
        )

        # Receive initialization message.
        logger.debug("Waiting for init message from front-end.")
        if not handshake_socket.poll(timeout=HANDSHAKE_TIMEOUT_MINS * 60_000):
            raise RuntimeError(
                "Did not receive response from front-end "
                f"process within {HANDSHAKE_TIMEOUT_MINS} "
                f"minutes"
            )
        init_bytes = handshake_socket.recv()
        init_message: EngineHandshakeMetadata = msgspec.msgpack.decode(
            init_bytes, type=EngineHandshakeMetadata
        )
        logger.debug("Received init message: %s", init_message)

        if parallel_config is not None:
            for key, value in init_message.parallel_config.items():
                setattr(parallel_config, key, value)

        return init_message.addresses

    @staticmethod
    def run_engine_core(*args, dp_rank: int = 0, local_dp_rank: int = 0, **kwargs):
        """Launch EngineCore busy loop in background process."""

        parent_death_pipe = kwargs.pop("parent_death_pipe", None)
        parent_death_writer_fd = kwargs.pop("parent_death_writer_fd", None)
        if parent_death_writer_fd is not None:
            os.close(parent_death_writer_fd)
        retirement_pipe = kwargs.pop("retirement_pipe", None)
        engine_core: EngineCoreProc | None = None
        signal_callback: SignalCallback | None = None
        parent_exited = False
        try:
            # Unwind startup once so another SIGTERM cannot interrupt rollback.
            startup_shutdown_requested = False

            def startup_signal_handler(signum, frame):
                nonlocal startup_shutdown_requested
                if not startup_shutdown_requested:
                    startup_shutdown_requested = True
                    # Non-zero, as the default action would report.
                    raise SystemExit(128 + signum)

            signal.signal(signal.SIGTERM, startup_signal_handler)

            vllm_config: VllmConfig = kwargs["vllm_config"]
            parallel_config: ParallelConfig = vllm_config.parallel_config
            data_parallel = parallel_config.data_parallel_size > 1 or dp_rank > 0
            moe_data_parallel = data_parallel and vllm_config.model_config.is_moe
            # MoE DP peers must stop together. An independent EOF can leave
            # another rank waiting for this one in a new DP wave.
            if parent_death_pipe is not None and moe_data_parallel:
                parent_death_pipe.close()
            elif parent_death_pipe is not None:

                def monitor_parent():
                    nonlocal parent_exited
                    with parent_death_pipe:
                        try:
                            parent_death_pipe.recv_bytes()
                        except EOFError:
                            parent_exited = True
                            # Reuse the startup rollback or the normal cleanup
                            # path, whichever currently owns SIGTERM.
                            os.kill(os.getpid(), signal.SIGTERM)

                threading.Thread(
                    target=monitor_parent, daemon=True, name="EngineCoreDeathMonitor"
                ).start()

            # Ensure we can serialize transformer config after spawning
            maybe_register_config_serialize_by_value()

            idle_seconds = envs.VLLM_SM70_IDLE_CLOCK_SECONDS
            if data_parallel:
                parallel_config.data_parallel_rank_local = local_dp_rank
                process_title = f"EngineCore_DP{dp_rank}"
            else:
                process_title = "EngineCore"
            set_process_title(process_title)
            maybe_init_worker_tracer("vllm.engine_core", "engine_core", process_title)
            decorate_logs()
            if parallel_config.numa_bind:
                numa_utils.log_current_affinity_state(process_title)

            if data_parallel and vllm_config.kv_transfer_config is not None:
                # modify the engine_id and append the local_dp_rank to it to ensure
                # that the kv_transfer_config is unique for each DP rank.
                vllm_config.kv_transfer_config.engine_id = (
                    f"{vllm_config.kv_transfer_config.engine_id}_dp{local_dp_rank}"
                )
                logger.debug(
                    "Setting kv_transfer_config.engine_id to %s",
                    vllm_config.kv_transfer_config.engine_id,
                )

            parallel_config.data_parallel_index = dp_rank
            if moe_data_parallel:
                # Set data parallel rank for this engine process.
                parallel_config.data_parallel_rank = dp_rank
                engine_core = DPEngineCoreProc(*args, **kwargs)
            else:
                # Non-MoE DP ranks are completely independent, so treat like DP=1.
                # Note that parallel_config.data_parallel_index will still reflect
                # the original DP rank.
                parallel_config.data_parallel_size = 1
                parallel_config.data_parallel_size_local = 1
                parallel_config.data_parallel_rank = 0
                if idle_seconds and not data_parallel:
                    if (
                        parallel_config.enable_eplb
                        and parallel_config.eplb_config.use_async
                    ):
                        raise ValueError(
                            "V100 idle clocks cannot be enabled with asynchronous EPLB"
                        )
                    from vllm.v1.engine.idle_gpu_clocks import IdleClockEngineCoreProc

                    engine_core = IdleClockEngineCoreProc(
                        *args,
                        engine_index=dp_rank,
                        idle_clock_seconds=idle_seconds,
                        **kwargs,
                    )
                else:
                    engine_core = EngineCoreProc(*args, engine_index=dp_rank, **kwargs)

            assert engine_core is not None

            def wakeup_engine():
                # Wakes up idle engine via input_queue when shutdown is requested
                # Not safe in a signal handler - we may interrupt the main thread
                # while it is holding the non-reentrant input_queue.mutex
                engine_core.input_queue.put_nowait((EngineCoreRequestType.WAKEUP, None))

            signal_callback = SignalCallback(wakeup_engine)

            def signal_handler(signum, frame):
                nonlocal parent_exited
                if parent_exited:
                    engine_core._abort_requests_on_shutdown = True
                    parent_exited = False
                engine_core.request_shutdown()
                signal_callback.trigger()
                if signum == signal.SIGTERM:
                    get_watch_dog().handle_failure("SIGTERM")

            signal.signal(signal.SIGTERM, signal_handler)
            signal.signal(signal.SIGINT, signal_handler)

            start_watch_dog(f"engine_{dp_rank}", vllm_config.watchdog_config, logger)
            if idle_seconds and data_parallel:
                logger.warning("V100 idle clocks disabled for data parallelism")
            engine_core.run_busy_loop()

        except SystemExit:
            logger.debug("EngineCore exiting.")
            raise
        except Exception as e:
            if engine_core is None:
                logger.exception("EngineCore failed to start.")
            else:
                logger.exception("EngineCore encountered a fatal error.")
                engine_core._send_engine_dead()
            raise e
        finally:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            get_watch_dog().stop()
            signal.signal(signal.SIGINT, signal.SIG_DFL)
            if signal_callback is not None:
                signal_callback.stop()
            if engine_core is not None:
                engine_core._shutdown_for_process_exit(retirement_pipe)

    def _shutdown_for_process_exit(self, retirement_pipe) -> None:
        from vllm.utils.process_reaping import notify_process_retired
        from vllm.v1.executor.multiproc_executor import MultiprocExecutor

        executor = self.model_executor
        # Retired workers cannot issue new IO. Persist and release engine
        # resources before spending the kernel-exit budget.
        self._exiting_process = True
        if isinstance(executor, MultiprocExecutor):
            executor._defer_worker_reap = True
        self.shutdown()
        complete = getattr(self, "_resources_shutdown_complete", False)
        if complete:
            notify_process_retired(retirement_pipe)
        if isinstance(executor, MultiprocExecutor):
            # Retired workers have already unmapped their views. Reclaim
            # the backing while polling their exits, so the two waits do
            # not add up inside the core's own reap deadline.
            if complete and getattr(self.scheduler, "host_region", None) is not None:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    release = pool.submit(self._release_host_region)
                    executor.reap_workers()
                    release.result()
                return
            executor.reap_workers()
        if complete:
            # After this process's receipt, inside its reap budget.
            self._release_host_region()

    def _start_lane_reports(self) -> list[Connection]:
        """Route local workers' completions through the engine input queue."""
        if getattr(self.scheduler, "lane", None) is None or (
            self.vllm_config.parallel_config.data_parallel_size != 1
        ):
            return []

        from vllm.v1.executor.multiproc_executor import MultiprocExecutor
        from vllm.v1.executor.uniproc_executor import UniProcExecutor

        executor = self.model_executor
        readers: list[Connection] = []
        if isinstance(executor, MultiprocExecutor) and executor.lane_readers:
            executor.collective_rpc("enable_lane_reports")
            # Transfer ownership to the input poller, which closes on EOF.
            readers, executor.lane_readers = executor.lane_readers, []
        elif isinstance(executor, UniProcExecutor):
            executor.collective_rpc("enable_lane_reports", args=(self._wake_for_lane,))
        else:
            return []
        self._lane_can_wait = cast(Any, self.scheduler).can_wait_for_lane
        return readers

    def _wake_for_lane(self, report: LaneReport) -> None:
        self.input_queue.put_nowait((EngineCoreRequestType.WAKEUP, report))

    def _init_data_parallel(self, vllm_config: VllmConfig):
        pass

    def check_health_generate(self) -> str:
        """Answer the frontend readiness RPC between steps."""
        if self.is_sleeping():
            return "sleeping"
        if self.has_work():
            return "busy"
        # Dummy batches can evict LoRA adapters and require coordinated DP.
        config = self.vllm_config
        if (
            config.lora_config is not None
            or config.parallel_config.data_parallel_size > 1
        ):
            raise RuntimeError("Idle forward probe requires DP=1 without LoRA")
        errors = self.model_executor.collective_rpc("probe_forward")
        if any(errors):
            raise RuntimeError("Forward probe failed")
        return "ok"

    def has_work(self) -> bool:
        """Returns true if the engine should be stepped."""
        return (
            self.engines_running or self._has_scheduler_work() or bool(self.batch_queue)
        )

    def is_running(self) -> bool:
        """Returns true if shutdown has not been requested."""
        return self.shutdown_state == EngineShutdownState.RUNNING

    def run_busy_loop(self):
        """Core busy loop of the EngineCore."""
        while self._handle_shutdown():
            # 1) Poll the input queue until there is work to do.
            self._process_input_queue()
            # A shutdown wakeup may have interrupted first-batch collection.
            if self.shutdown_state == EngineShutdownState.REQUESTED:
                continue
            # 2) Step the engine core and return the outputs.
            self._process_engine_step()

        raise SystemExit

    def _can_block_for_lane(self) -> bool:
        # Shutdown never blocks here. Drain queued results before waiting.
        return (
            self._lane_can_wait is not None
            and self.is_running()
            and not self.batch_queue
            and self._lane_can_wait()
        )

    def _collect_idle_batch(self) -> None:
        # Use one deadline for the whole burst. Control messages, including
        # aborts and shutdown wakeups, must interrupt the wait.
        deadline = time.monotonic() + self._idle_batch_wait_s
        limit = self.vllm_config.scheduler_config.max_num_seqs
        while (
            self.is_running()
            and 0 < self.scheduler.get_num_unfinished_requests() < limit
        ):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                kind, data = self.input_queue.get(timeout=remaining)
            except queue.Empty:
                break
            self._handle_client_request(kind, data)
            if kind is not EngineCoreRequestType.ADD:
                break

    def _process_input_queue(self):
        """Exits when an engine step needs to be performed."""

        waited = False
        while self.is_running():
            # An outstanding lane job keeps the engine busy for pause and
            # shutdown. It can still sleep here until a report or client input.
            waiting_for_lane = self.has_work()
            if waiting_for_lane:
                if not self._can_block_for_lane():
                    break
            else:
                self._notify_idle_state_callbacks()
            stats, stats_timeout = self.scheduler.get_idle_stats()
            if stats is not None:
                # Like step statistics, send once through a frontend channel.
                self.output_queue.put_nowait(
                    (0, EngineCoreOutputs(scheduler_stats=stats))
                )
            if self.input_queue.empty():
                # Drain aborts queue; all aborts are also processed via input_queue.
                with self.aborts_queue.mutex:
                    self.aborts_queue.queue.clear()
                if logger.isEnabledFor(DEBUG):
                    logger.debug("EngineCore waiting for work.")
                    waited = True
            block = self.process_input_queue_block
            connector = self.scheduler.get_kv_connector()
            persistence_pending = (
                connector is not None
                and getattr(connector, "has_pending_persistence", lambda: False)()
            )
            try:
                with get_watch_dog().disable():
                    timeout = stats_timeout
                    if persistence_pending:
                        timeout = 1.0 if timeout is None else min(1.0, timeout)
                    req = self.input_queue.get(block=block, timeout=timeout)
                self._handle_client_request(*req)
                if (
                    req[0] is EngineCoreRequestType.ADD
                    and self._idle_batch_wait_s
                    and block
                    and not waiting_for_lane
                ):
                    self._collect_idle_batch()
                del req  # else kept while the loop waits
                get_watch_dog().feed()
            except queue.Empty:
                if persistence_pending:
                    # All policy mutation and completion polling stays on the
                    # scheduler thread, including when there are zero requests.
                    persistence_step = getattr(connector, "persistence_step", None)
                    if persistence_step is not None:
                        persistence_step()
                if waiting_for_lane and block:
                    continue
                break
            if not block:
                break

        if waited:
            logger.debug("EngineCore loop active.")

        # Handle any more client requests.
        while not self.input_queue.empty():
            req = self.input_queue.get_nowait()
            self._handle_client_request(*req)
            del req
            get_watch_dog().feed()

    def _process_engine_step(self) -> bool:
        """Called only when there are unfinished local requests."""

        # Step the engine core.
        get_watch_dog().feed()
        outputs, model_executed = self.step_fn()
        get_watch_dog().feed()
        # Put EngineCoreOutputs into the output queue.
        for output in outputs.items() if outputs else ():
            self.output_queue.put_nowait(output)
        # Post-step hook.
        self.post_step(model_executed)

        # If no model execution happened but there is still scheduler work
        # (e.g. WAITING_FOR_REMOTE_KVS or delayed KV connector frees), yield
        # the GIL briefly to allow background transfer threads to make progress.
        if (
            not model_executed
            and self._has_scheduler_work()
            and not self._can_block_for_lane()
        ):
            time.sleep(0.001)

        return model_executed

    def _notify_idle_state_callbacks(self) -> None:
        while self._idle_state_callbacks:
            callback = self._idle_state_callbacks.pop()
            callback(self)

    def _handle_shutdown(self) -> bool:
        # Check if shutdown was requested and handle it
        if self.shutdown_state == EngineShutdownState.RUNNING:
            return True

        abort_requests = self._abort_requests_on_shutdown
        if self.shutdown_state == EngineShutdownState.REQUESTED or abort_requests:
            self.request_shutdown()
            if abort_requests:
                self._abort_requests_on_shutdown = False
            shutdown_timeout = self.vllm_config.shutdown_timeout

            if abort_requests:
                logger.info("Owner process exited, stopping request drain")
            else:
                logger.info("Shutdown initiated (timeout=%d)", shutdown_timeout)

            if shutdown_timeout == 0 or abort_requests:
                num_requests = self.scheduler.get_num_unfinished_requests()
                if num_requests > 0:
                    logger.info("Aborting %d requests", num_requests)
                aborted_reqs = self.scheduler.finish_requests(
                    None, RequestStatus.FINISHED_ABORTED
                )
                self._send_abort_outputs(aborted_reqs)
            else:
                num_requests = self.scheduler.get_num_unfinished_requests()
                if num_requests > 0:
                    logger.info(
                        "Draining %d in-flight requests (timeout=%ds)",
                        num_requests,
                        shutdown_timeout,
                    )

            self.shutdown_state = EngineShutdownState.SHUTTING_DOWN

        if getattr(self.scheduler, "host_history_pool", None) is not None:
            deadline = self.shutdown_deadline()
            if deadline is not None and time.monotonic() >= deadline:
                if self.vllm_config.shutdown_timeout:
                    logger.error(
                        "Host KV request-drain budget exhausted; entering shutdown"
                    )
                    # The engine does not step again, so only tell the clients:
                    # shutdown() still drains this scheduler's Host KV state.
                    self._send_abort_outputs(
                        [
                            request
                            for request in cast(Any, self.scheduler).requests.values()
                            if not request.is_finished()
                        ]
                    )
                return False
        else:
            requested_at = self._shutdown_requested_at
            assert requested_at is not None
            if time.monotonic() >= requested_at + self.vllm_config.shutdown_timeout:
                aborted_reqs = self.scheduler.finish_requests(
                    None, RequestStatus.FINISHED_ABORTED
                )
                if aborted_reqs:
                    logger.info(
                        "Request-drain deadline reached, aborting %d requests",
                        len(aborted_reqs),
                    )
                    self._send_abort_outputs(aborted_reqs)

        # Exit when no work remaining
        if not self.has_work():
            logger.info("Shutdown complete")
            return False

        return True

    def _handle_client_request(
        self, request_type: EngineCoreRequestType, request: Any
    ) -> None:
        """Dispatch request from client."""

        if request_type == EngineCoreRequestType.WAKEUP:
            if isinstance(request, LaneReport):
                after = self.batch_queue[0][1] if self.batch_queue else None
                cast(Any, self.scheduler).lane_report_received(request, after)
            return
        elif request_type == EngineCoreRequestType.ADD:
            req, request_wave = request
            if self._reject_add_in_shutdown(req):
                return
            # A user pause rejects new work, but existing streaming inputs
            # must still drain and connector cleanup must still run.
            if (
                self.reject_new_requests
                and not req.abort_immediately
                and not self.scheduler.has_request(req.request_id)
            ):
                self._send_finish_outputs_to_client(
                    [req.request_id],
                    req.client_index,
                    FinishReason.ERROR,
                    RequestError(
                        "engine_paused",
                        "Generation is paused. Please retry after it resumes.",
                        retryable=True,
                    ),
                )
                return
            self.add_request(req, request_wave)
        elif request_type == EngineCoreRequestType.ABORT:
            self.abort_requests(request)
        elif request_type == EngineCoreRequestType.UTILITY:
            client_idx, call_id, method_name, args = request
            if self._reject_utility_in_shutdown(client_idx, call_id, method_name):
                return
            output = UtilityOutput(call_id)
            # Lazily look-up utility method so that failure will be handled/returned.
            get_result = lambda: (
                (method := getattr(self, method_name))
                and method(*self._convert_msgspec_args(method, args))
            )
            enqueue_output = lambda out: self.output_queue.put_nowait(
                (client_idx, EngineCoreOutputs(utility_output=out))
            )
            self._invoke_utility_method(method_name, get_result, output, enqueue_output)
        elif request_type == EngineCoreRequestType.EXECUTOR_FAILED:
            raise RuntimeError("Executor failed.")
        else:
            logger.error(
                "Unrecognized input request type encountered: %s", request_type
            )

    def _reject_add_in_shutdown(self, request: Request) -> bool:
        if self.shutdown_state == EngineShutdownState.RUNNING:
            return False

        logger.info("Rejecting request %s (server shutting down)", request.request_id)
        self._send_abort_outputs_to_client([request.request_id], request.client_index)
        return True

    def _reject_utility_in_shutdown(
        self, client_idx: int, call_id: int, method_name: str
    ) -> bool:
        if self.shutdown_state == EngineShutdownState.RUNNING:
            return False

        logger.warning("Rejecting utility call %s (server shutting down)", method_name)
        output = UtilityOutput(call_id, failure_message="Server shutting down")
        self.output_queue.put_nowait(
            (client_idx, EngineCoreOutputs(utility_output=output))
        )
        return True

    @staticmethod
    def _invoke_utility_method(
        name: str, get_result: Callable, output: UtilityOutput, enqueue_output: Callable
    ):
        try:
            result = get_result()
            if isinstance(result, Future):
                # Defer utility output handling until future completion.
                callback = lambda future: EngineCoreProc._invoke_utility_method(
                    name, future.result, output, enqueue_output
                )
                result.add_done_callback(callback)
                return
            output.result = UtilityResult(result)
        except Exception as e:
            logger.exception("Invocation of %s method failed", name)
            output.failure_message = f"Call to {name} method failed: {str(e)}"
        enqueue_output(output)

    @staticmethod
    def _convert_msgspec_args(method, args):
        """If a provided arg type doesn't match corresponding target method
        arg type, try converting to msgspec object."""
        if not args:
            return args
        arg_types = signature(method).parameters.values()
        assert len(args) <= len(arg_types)
        return tuple(
            msgspec.convert(v, type=p.annotation)
            if isclass(p.annotation)
            and issubclass(p.annotation, msgspec.Struct)
            and not isinstance(v, p.annotation)
            else v
            for v, p in zip(args, arg_types)
        )

    def _send_engine_dead(self):
        """Send EngineDead status to the EngineCoreClient."""

        # Put ENGINE_CORE_DEAD in the queue.
        self.output_queue.put_nowait(EngineCoreProc.ENGINE_CORE_DEAD)

        # Wait until msg sent by the daemon before shutdown.
        self.output_thread.join(timeout=5.0)
        if self.output_thread.is_alive():
            logger.fatal(
                "vLLM shutdown signal from EngineCore failed "
                "to send. Please report this issue."
            )

    def process_input_sockets(
        self,
        input_addresses: list[str],
        coord_input_address: str | None,
        identity: bytes,
        ready_event: threading.Event,
    ):
        """Input socket IO thread."""

        # Msgpack serialization decoding with optional tensor IPC receiver.
        add_request_decoder = MsgpackDecoder(
            EngineCoreRequest, oob_tensor_provider=self.tensor_ipc_receiver
        )
        generic_decoder = MsgpackDecoder(oob_tensor_provider=self.tensor_ipc_receiver)

        with ExitStack() as stack, zmq.Context() as ctx:
            input_sockets = [
                stack.enter_context(
                    make_zmq_socket(
                        ctx, input_address, zmq.DEALER, identity=identity, bind=False
                    )
                )
                for input_address in input_addresses
            ]
            if coord_input_address is None:
                coord_socket = None
            else:
                coord_socket = stack.enter_context(
                    make_zmq_socket(
                        ctx,
                        coord_input_address,
                        zmq.XSUB,
                        identity=identity,
                        bind=False,
                    )
                )
                # Send subscription message to coordinator.
                coord_socket.send(b"\x01")

            # Register sockets with poller.
            poller = zmq.Poller()
            parallel = self.vllm_config.parallel_config
            scheduler = self.vllm_config.scheduler_config
            lora = self.vllm_config.lora_config
            mm_config = self.vllm_config.model_config.multimodal_config
            ready_response = EngineCoreReadyResponse(
                block_size=self.vllm_config.cache_config.block_size,
                world_size=parallel.world_size,
                data_parallel_size=parallel.data_parallel_size,
                tensor_parallel_size=parallel.tensor_parallel_size,
                pipeline_parallel_size=parallel.pipeline_parallel_size,
                decode_context_parallel_size=parallel.decode_context_parallel_size,
                data_parallel_rank=self.engine_index,
                max_num_seqs=scheduler.max_num_seqs,
                max_num_batched_tokens=scheduler.max_num_batched_tokens,
                instance_id=self.vllm_config.instance_id,
                supports_lora=lora is not None,
                max_loras=lora.max_loras if lora is not None else 0,
                max_model_len=self.vllm_config.model_config.max_model_len,
                num_gpu_blocks=self.vllm_config.cache_config.num_gpu_blocks or 0,
                dp_stats_address=self.frontend_stats_publish_address,
                # Match the Python processor and the FP32 CPU vision tower.
                # The EC connector keeps the configured output dtype.
                dtype=(
                    "float32"
                    if self.vllm_config.is_cpu_encoder_only
                    else str(self.vllm_config.model_config.dtype).removeprefix("torch.")
                ),
                vllm_version=VLLM_VERSION,
                lookup_stats_registration=(
                    self.lookup_stats.registration if self.lookup_stats else None
                ),
                allow_missing_mm_embeddings=(
                    mm_config is not None and mm_config.allow_missing_mm_embeddings
                ),
            )
            ready_payload = msgspec.msgpack.encode(ready_response)
            for input_socket in input_sockets:
                # Send initial message to each input socket - this is required
                # before the front-end ROUTER socket can send input messages
                # back to us.
                input_socket.send(ready_payload)
                poller.register(input_socket, zmq.POLLIN)

            if coord_socket is not None:
                # Wait for ready message from coordinator.
                assert coord_socket.recv() == b"READY"
                poller.register(coord_socket, zmq.POLLIN)

            # A rank's pipe has one writer (its lane thread) and one reader
            # (this thread). Keep main RPC replies on their original FIFO.
            readers = {reader.fileno(): reader for reader in self._lane_readers}
            for fd in readers:
                poller.register(fd, zmq.POLLIN)
            reports = LaneReportAggregator(len(readers))
            ready_event.set()
            del ready_event
            while True:
                for input_socket, _ in poller.poll():
                    if isinstance(input_socket, int):
                        reader = readers[input_socket]
                        try:
                            report = reader.recv()
                        except (EOFError, OSError):
                            # The worker monitor owns process failure and exit.
                            poller.unregister(input_socket)
                            reader.close()
                            continue
                        reports.add(report)
                        if ready := reports.take_ready():
                            self._wake_for_lane(ready)
                        continue
                    self._read_input(
                        input_socket, coord_socket, add_request_decoder, generic_decoder
                    )

    def _read_input(
        self,
        input_socket: zmq.Socket,
        coord_socket: zmq.Socket | None,
        add_request_decoder: MsgpackDecoder,
        generic_decoder: MsgpackDecoder,
    ) -> None:
        """Read, decode and queue one input message. A method of its own so
        the input thread keeps nothing of it (e.g. its images) once queued."""
        # (RequestType, RequestData)
        type_frame, *data_frames = input_socket.recv_multipart(copy=False)
        # NOTE(yongji): ignore READY message sent by DP coordinator
        # that is used to notify newly started engines
        if type_frame.buffer == b"READY":
            assert input_socket == coord_socket
            return
        request_type = EngineCoreRequestType(bytes(type_frame.buffer))

        # Deserialize the request data.
        request: Any
        if request_type == EngineCoreRequestType.ADD:
            req: EngineCoreRequest = add_request_decoder.decode(data_frames)
            try:
                request = self.preprocess_add_request(req)
            except VLLMValidationError as e:
                self._send_finish_outputs_to_client(
                    [req.request_id],
                    req.client_index,
                    FinishReason.ERROR,
                    RequestError("validation_error", str(e)),
                )
                return
            except MultiModalCacheMissError as e:
                self._handle_mm_cache_miss(req, e)
                return
            except Exception:
                self._handle_request_preproc_error(req)
                return
        else:
            request = generic_decoder.decode(data_frames)

            if request_type == EngineCoreRequestType.ABORT:
                # Aborts are added to *both* queues, allows us to eagerly
                # process aborts while also ensuring ordering in the input
                # queue to avoid leaking requests. This is ok because
                # aborting in the scheduler is idempotent.
                self.aborts_queue.put_nowait(request)

        # Push to input queue for core busy loop.
        self.input_queue.put_nowait((request_type, request))

    def process_output_sockets(
        self, output_paths: list[str], coord_output_path: str | None, engine_index: int
    ):
        """Output socket IO thread."""

        # Msgpack serialization encoding.
        encoder = MsgpackEncoder()
        # Send buffers to reuse.
        reuse_buffers: list[bytearray] = []
        # Keep references to outputs and buffers until zmq is finished
        # with them (outputs may contain tensors/np arrays whose
        # backing buffers were extracted for zero-copy send).
        pending = deque[tuple[zmq.MessageTracker, Any, bytearray]]()

        # We must set linger to ensure the ENGINE_CORE_DEAD
        # message is sent prior to closing the socket.
        with ExitStack() as stack, zmq.Context() as ctx:
            sockets = [
                stack.enter_context(
                    make_zmq_socket(ctx, output_path, zmq.PUSH, linger=4000)
                )
                for output_path in output_paths
            ]
            coord_socket = (
                stack.enter_context(
                    make_zmq_socket(
                        ctx, coord_output_path, zmq.PUSH, bind=False, linger=4000
                    )
                )
                if coord_output_path is not None
                else None
            )
            max_reuse_bufs = len(sockets) + 1

            while True:
                output = self.output_queue.get()
                if output == EngineCoreProc.ENGINE_CORE_DEAD:
                    for socket in sockets:
                        socket.send(output)
                    break
                assert not isinstance(output, bytes)
                client_index, outputs = output
                outputs.engine_index = engine_index

                if client_index == -1:
                    # Don't reuse buffer for coordinator message
                    # which will be very small.
                    assert coord_socket is not None
                    coord_socket.send_multipart(encoder.encode(outputs))
                    continue

                # Reclaim buffers that zmq is finished with.
                while pending and pending[-1][0].done:
                    reclaimed = pending.pop()[2]
                    if len(reuse_buffers) < max_reuse_bufs:
                        reuse_buffers.append(reclaimed)

                buffer = reuse_buffers.pop() if reuse_buffers else bytearray()
                buffers = encoder.encode_into(outputs, buffer)
                tracker = self._send_msg_tracking_payload(
                    sockets[client_index], buffers
                )
                if not tracker.done:
                    ref = outputs if len(buffers) > 1 else None
                    pending.appendleft((tracker, ref, buffer))
                elif len(reuse_buffers) < max_reuse_bufs:
                    # Limit the number of buffers to reuse.
                    reuse_buffers.append(buffer)

    @staticmethod
    def _send_msg_tracking_payload(
        socket: zmq.Socket, buffers: Sequence[bytes | bytearray | memoryview]
    ) -> zmq.MessageTracker:
        # send_multipart only tracks its last frame, which can be copied
        # while the reusable msgpack payload is still being sent zero-copy.
        flags = zmq.SNDMORE if len(buffers) > 1 else 0
        tracker = socket.send(buffers[0], flags, copy=False, track=True)
        if flags:
            socket.send_multipart(buffers[1:], copy=False)
        return tracker

    def _handle_mm_cache_miss(
        self, request: EngineCoreRequest, err: MultiModalCacheMissError
    ) -> None:
        """Fail a request whose multi-modal items are missing from the engine
        cache although the frontend sent them without data (P0/P1 drift).

        The frontend drops the items it sent without data for a request that
        fails, so a retry sends them again. Expected after a request that was
        rendered but rejected before it reached the engine, so this logs a
        warning rather than a traceback.
        """
        logger.warning(
            "Multi-modal items %s of request %s are not in the engine cache "
            "(frontend/engine cache drift); failing the request so that a "
            "retry sends their data again.",
            err.mm_hashes,
            request.request_id,
        )
        self._send_error_outputs_to_client([request.request_id], request.client_index)

    def _handle_request_preproc_error(self, request: EngineCoreRequest) -> None:
        """Log and return a request-scoped error response for exceptions raised
        from the add request preprocessing in the input socket processing thread.
        """
        logger.exception(
            "Unexpected error pre-processing request %s", request.request_id
        )
        self._send_error_outputs_to_client([request.request_id], request.client_index)

    def pause_generation(
        self, mode: PauseMode = "abort", clear_cache: bool = True
    ) -> Future | None:
        """v0.36 user pause. Internal pauses still queue new requests."""
        future = self.pause_scheduler(mode, clear_cache, reset_mm_cache=mode != "keep")
        self.reject_new_requests = mode != "keep"
        return future

    def resume_scheduler(self) -> None:
        super().resume_scheduler()
        self.reject_new_requests = False

    def pause_scheduler(
        self,
        mode: PauseMode = "abort",
        clear_cache: bool = True,
        *,
        reset_mm_cache: bool = True,
    ) -> Future | None:
        """Pause generation; behavior depends on mode.

        All modes queue new adds. "wait" drains running requests. Even
        when generation is frozen, issued lane jobs and worker transfers
        must finish before the engine can clear caches.

        - ``abort``: Set PAUSED_NEW, abort all requests, wait for abort
          outputs to be sent (when running with output_queue), optionally
          clear caches, then complete the returned Future.
        - ``wait``: Set PAUSED_NEW (queue adds, keep stepping); when drained,
          optionally clear caches, then complete the returned Future.
        - ``keep``: Set PAUSED_ALL, freeze running requests, then complete
          after outstanding work drains and optional cache clearing.
        """
        if mode not in ("keep", "abort", "wait"):
            raise ValueError(f"Invalid pause mode: {mode}")

        def engine_idle_callback(engine: "EngineCoreProc", future: Future[Any]) -> None:
            try:
                if clear_cache:
                    engine._reset_caches(reset_mm_cache=reset_mm_cache)
            except Exception as error:
                future.set_exception(error)
            else:
                future.set_result(None)

        if mode == "abort":
            aborted_reqs = self.scheduler.finish_requests(
                None, RequestStatus.FINISHED_ABORTED
            )
            self._send_abort_outputs(aborted_reqs)

        pause_state = PauseState.PAUSED_ALL if mode == "keep" else PauseState.PAUSED_NEW
        self.scheduler.set_pause_state(pause_state)

        if self._pause_complete():
            if clear_cache:
                self._reset_caches(reset_mm_cache=reset_mm_cache)
            return None

        future = Future[Any]()
        self._idle_state_callbacks.append(partial(engine_idle_callback, future=future))
        return future

    def _pause_complete(self) -> bool:
        """Returns True if the pause has fully completed and the caller can
        return ``None`` synchronously; False if the pause is still pending
        and the caller should register an idle-state callback to finish it.
        """
        return not self.has_work()

    def _send_finish_outputs_to_client(
        self,
        req_ids: list[str],
        client_index: int,
        finish_reason: FinishReason,
        error: RequestError | None = None,
    ) -> None:
        outputs = [
            EngineCoreOutput(req_id, [], finish_reason=finish_reason, error=error)
            for req_id in req_ids
        ]
        eco = EngineCoreOutputs(finished_requests=set(req_ids), outputs=outputs)
        self.output_queue.put_nowait((client_index, eco))

    def _send_abort_outputs_to_client(
        self, req_ids: list[str], client_index: int
    ) -> None:
        self._send_finish_outputs_to_client(req_ids, client_index, FinishReason.ABORT)

    def _send_error_outputs_to_client(
        self, req_ids: list[str], client_index: int
    ) -> None:
        self._send_finish_outputs_to_client(req_ids, client_index, FinishReason.ERROR)

    def _send_abort_outputs(self, aborted_reqs: list[Request]) -> None:
        # TODO(nick) this will be moved inside the scheduler
        if aborted_reqs:
            # Map client_index to list of request_ids that belong to that client.
            by_client = defaultdict[int, set[str]](set)
            for request in aborted_reqs:
                by_client[request.client_index].add(request.request_id)
            for client_index, req_ids in by_client.items():
                self._send_abort_outputs_to_client(list(req_ids), client_index)


class DPEngineCoreProc(EngineCoreProc):
    """ZMQ-wrapper for running EngineCore in background process
    in a data parallel context."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        local_client: bool,
        handshake_address: str,
        executor_class: type[Executor],
        log_stats: bool,
        client_handshake_address: str | None = None,
        tensor_queue: Queue | None = None,
    ):
        assert vllm_config.model_config.is_moe, (
            "DPEngineCoreProc should only be used for MoE models"
        )

        # Counts forward-passes of the model so that we can synchronize
        # finished with DP peers every N steps.
        self.step_counter = 0
        self.current_wave = 0
        self.last_counts = (0, 0)

        # Two-phase pause protocol state. When pending_pause is True, the
        # engine keeps stepping (dummy batches) while waiting for all DP
        # ranks to also set pending_pause. Once all ranks agree via
        # all-reduce, ignore_start_dp_wave is set so that stale
        # START_DP_WAVE messages cannot re-wake the engines.
        self.pending_pause = False
        self.ignore_start_dp_wave = False

        from vllm.distributed.elastic_ep.elastic_state import ElasticEPScalingState

        self.eep_scaling_state: ElasticEPScalingState | None = None

        # Initialize the engine.
        dp_rank = vllm_config.parallel_config.data_parallel_rank
        super().__init__(
            vllm_config,
            local_client,
            handshake_address,
            executor_class,
            log_stats,
            client_handshake_address,
            engine_index=dp_rank,
            tensor_queue=tensor_queue,
        )

    def _init_data_parallel(self, vllm_config: VllmConfig):
        # Configure GPUs and stateless process group for data parallel.
        parallel_config = vllm_config.parallel_config
        dp_rank = parallel_config.data_parallel_rank
        dp_size = parallel_config.data_parallel_size
        local_dp_rank = parallel_config.data_parallel_rank_local

        assert dp_size > 1
        assert local_dp_rank is not None
        assert 0 <= local_dp_rank <= dp_rank < dp_size

        self.dp_rank = dp_rank
        self.dp_size = dp_size
        dp_group, dp_store = parallel_config.stateless_init_dp_group(return_store=True)
        self.dp_group, self.dp_store = dp_group, dp_store

    def shutdown(self):
        super().shutdown()
        if dp_group := getattr(self, "dp_group", None):
            stateless_destroy_torch_distributed_process_group(dp_group)

    def _pause_complete(self) -> bool:
        """Two-phase DP-aware pause.

        Phase 1: Set local pause state and ``pending_pause`` flag. If the
        engines are idle, kick-start them by setting ``engines_running`` to
        True so ranks enter the stepping loop and reach the all-reduce
        consensus checkpoint in ``_has_global_unfinished_reqs``.

        Phase 2 (in ``_has_global_unfinished_reqs``): Once the all-reduce
        confirms that **all** ranks have ``pending_pause`` set, collectively
        stop stepping and set ``ignore_start_dp_wave`` so that stale
        ``START_DP_WAVE`` messages cannot re-wake any engine.
        """
        self.pending_pause = True
        self.engines_running = True

        return False

    def add_request(self, request: Request, request_wave: int = 0):
        super().add_request(request, request_wave)
        if self.has_coordinator and request_wave != self.current_wave:
            if request_wave > self.current_wave:
                self.current_wave = request_wave
            elif (
                not self.engines_running
                and self.scheduler.pause_state == PauseState.UNPAUSED
            ):
                # Request received for an already-completed wave, notify
                # front-end that we need to start the next one.
                self.engines_running = True
                self.output_queue.put_nowait(
                    (-1, EngineCoreOutputs(start_wave=self.current_wave))
                )

    def resume_scheduler(self):
        if self.pending_pause or (self.engines_running and self.ignore_start_dp_wave):
            raise RuntimeError(
                "resume_scheduler called while pause is still in "
                "flight. Wait for the pause future to resolve before "
                "resuming."
            )
        if self.engines_running:
            logger.debug("Resume called while engines are not paused, ignoring.")
            return

        super().resume_scheduler()
        self.ignore_start_dp_wave = False

        # Barrier: wait for all DP ranks to have resumed (and cleared
        # ignore_start_dp_wave) before any rank starts stepping. Uses
        # the existing all-reduce which is safe because engines are
        # stopped.
        has_global_unfinished = ParallelConfig.has_unfinished_dp(
            self.dp_group, self.scheduler.has_unfinished_requests()
        )

        if has_global_unfinished:
            self.engines_running = True

    def barrier(self):
        """Blocking barrier on the DP process group (test-only utility)."""
        import torch.distributed as dist

        dist.barrier(group=self.dp_group)

    def _handle_client_request(
        self, request_type: EngineCoreRequestType, request: Any
    ) -> None:
        if request_type == EngineCoreRequestType.START_DP_WAVE:
            if self.ignore_start_dp_wave:
                return
            new_wave, exclude_eng_index = request
            if exclude_eng_index != self.engine_index and (
                new_wave >= self.current_wave
            ):
                self.current_wave = new_wave
                if not self.engines_running:
                    logger.debug(
                        "EngineCore starting idle loop for wave %d.",
                        new_wave,
                    )
                    self.engines_running = True
        else:
            super()._handle_client_request(request_type, request)

    def _maybe_publish_request_counts(self):
        if not self.publish_dp_lb_stats:
            return

        # Publish our request counts (if they've changed).
        counts = self.scheduler.get_request_counts()
        if counts != self.last_counts:
            self.last_counts = counts
            stats = SchedulerStats(
                *counts, step_counter=self.step_counter, current_wave=self.current_wave
            )
            self.output_queue.put_nowait((-1, EngineCoreOutputs(scheduler_stats=stats)))

    def run_busy_loop(self):
        """Core busy loop of the EngineCore for data parallel case."""

        # Loop until process is sent a SIGINT or SIGTERM
        while self._handle_shutdown():
            # 1) Poll the input queue until there is work to do.
            self._process_input_queue()
            # Publish request counts before and after GPU step to ensure freshness.
            self._maybe_publish_request_counts()

            if self.eep_scaling_state is not None:
                _ = self.eep_scaling_state.progress()
                if self.eep_scaling_state.is_complete():
                    if self.eep_scaling_state.worker_type == "removing":
                        raise SystemExit
                    self.process_input_queue_block = True
                    self.eep_scaling_state = None

            executed = self._process_engine_step()
            self._maybe_publish_request_counts()

            local_unfinished_reqs = self.scheduler.has_unfinished_requests()
            if not executed:
                if not local_unfinished_reqs and not self.engines_running:
                    # All engines are idle.
                    continue

                # We are in a running state and so must execute a dummy pass
                # if the model didn't execute any ready requests.
                with self.log_iteration_details(None):
                    self.execute_dummy_batch()

            # 3) All-reduce operation to determine global unfinished reqs.
            self.engines_running = self._has_global_unfinished_reqs(
                local_unfinished_reqs
            )

            if not self.engines_running:
                if self.dp_rank == 0 or not self.has_coordinator:
                    # Notify client that we are pausing the loop.
                    logger.debug(
                        "Wave %d finished, pausing engine loop.", self.current_wave
                    )
                    # In the coordinator case, dp rank 0 sends updates to the
                    # coordinator. Otherwise (offline spmd case), each rank
                    # sends the update to its colocated front-end process.
                    client_index = -1 if self.has_coordinator else 0
                    self.output_queue.put_nowait(
                        (
                            client_index,
                            EngineCoreOutputs(wave_complete=self.current_wave),
                        )
                    )
                # Increment wave count and reset step counter.
                self.current_wave += 1
                self.step_counter = 0

        raise SystemExit

    def _has_global_unfinished_reqs(self, local_unfinished: bool) -> bool:
        # Optimization - only perform finish-sync all-reduce every 32 steps.
        self.step_counter += 1
        if self.step_counter % 32 != 0:
            return True

        has_unfinished, pause_consensus = ParallelConfig.sync_dp_state(
            self.dp_group,
            has_unfinished=local_unfinished,
            pending_pause=self.pending_pause,
        )

        if pause_consensus:
            self.ignore_start_dp_wave = True
            self.pending_pause = False
            logger.debug("DP pause consensus reached, ignoring START_DP_WAVE.")

        return has_unfinished

    def reinitialize_distributed(
        self, reconfig_request: ReconfigureDistributedRequest
    ) -> None:
        from copy import deepcopy

        from vllm.distributed.elastic_ep.elastic_state import ElasticEPScalingState

        new_parallel_config = deepcopy(self.vllm_config.parallel_config)
        old_dp_size = new_parallel_config.data_parallel_size
        new_parallel_config.data_parallel_size = reconfig_request.new_data_parallel_size
        if (
            reconfig_request.new_data_parallel_rank
            != ReconfigureRankType.KEEP_CURRENT_RANK
        ):
            new_parallel_config.data_parallel_rank = (
                reconfig_request.new_data_parallel_rank
            )
        new_parallel_config.data_parallel_master_ip = (
            reconfig_request.new_data_parallel_master_ip
        )
        new_parallel_config.data_parallel_master_port = (
            reconfig_request.new_data_parallel_master_port
        )
        new_parallel_config._data_parallel_master_port_list = (
            reconfig_request.new_data_parallel_master_port_list
        )
        new_parallel_config._coord_store_port = reconfig_request.coord_store_port

        is_scale_down = reconfig_request.new_data_parallel_size < old_dp_size
        is_shutdown = (
            reconfig_request.new_data_parallel_rank
            == ReconfigureRankType.SHUTDOWN_CURRENT_RANK
        )

        self.eep_scaling_state = ElasticEPScalingState(
            model_executor=self.model_executor,
            engine_core=self,
            vllm_config=self.vllm_config,
            new_parallel_config=new_parallel_config,
            worker_type="removing" if is_shutdown else "existing",
            scale_type="scale_down" if is_scale_down else "scale_up",
            reconfig_request=reconfig_request,
        )
        self.process_input_queue_block = False
        logger.info(
            "[Elastic EP] Received reconfiguration request and starting scaling up/down"
        )

    def _eep_send_engine_core_notification(
        self,
        notification_type: EEPNotificationType,
        vllm_config: VllmConfig | None = None,
    ):
        """
        Send notifications to EngineCoreClient, which can then forward
        the notifications to other engine core processes. It is used for:
        1) In scale up: new core engines to notify existing core engines
           that they are ready;
        2) In scale down: removing core engines to notify EngineCoreClient
           so EngineCoreClient can release their ray placement groups;
        3) Both scale up/down: to notify EngineCoreClient that existing
           core engines have already switched to the new parallel setup.
        """
        if vllm_config is None:
            dp_rank = self.vllm_config.parallel_config.data_parallel_rank
        else:
            dp_rank = vllm_config.parallel_config.data_parallel_rank
        notification_data = (notification_type.value, dp_rank)
        outputs = EngineCoreOutputs(
            utility_output=UtilityOutput(
                call_id=EEP_NOTIFICATION_CALL_ID,
                result=UtilityResult(notification_data),
            )
        )
        outputs.engine_index = self.engine_index

        if hasattr(self, "output_thread") and self.output_thread.is_alive():
            self.output_queue.put_nowait((0, outputs))
        else:
            encoder = MsgpackEncoder()
            with (
                zmq.Context() as ctx,
                make_zmq_socket(
                    ctx, self.addresses.outputs[0], zmq.PUSH, linger=4000
                ) as socket,
            ):
                socket.send_multipart(encoder.encode(outputs))

    def eep_handle_engine_core_notification(
        self, notification_type: str | EEPNotificationType
    ):
        """
        Handle notification received from EngineCoreClient
        (forwarded from new core engines).
        """
        assert self.eep_scaling_state is not None
        if isinstance(notification_type, str):
            notification_type = EEPNotificationType(notification_type)
        self.eep_scaling_state.handle_notification(notification_type)

    def _eep_scale_up_before_kv_init(self):
        from vllm.distributed.elastic_ep.elastic_state import ElasticEPScalingState

        self.eep_scaling_state = ElasticEPScalingState(
            model_executor=self.model_executor,
            engine_core=self,
            vllm_config=self.vllm_config,
            new_parallel_config=self.vllm_config.parallel_config,
            worker_type="new",
            scale_type="scale_up",
            reconfig_request=None,
        )
        self.eep_scaling_state.run_pre_kv_init_states()
        self.process_input_queue_block = False


class EngineCoreActorMixin:
    """
    Ray actor for running EngineCore in a data parallel context
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        addresses: EngineZmqAddresses,
        dp_rank: int = 0,
        local_dp_rank: int = 0,
    ):
        # Initialize tracer for distributed tracing if configured.
        maybe_init_worker_tracer(
            instrumenting_module_name="vllm.engine_core",
            process_kind="engine_core",
            process_name=f"DPEngineCoreActor_DP{dp_rank}",
        )

        self.addresses = addresses
        vllm_config.parallel_config.data_parallel_index = dp_rank
        vllm_config.parallel_config.data_parallel_rank_local = local_dp_rank

        self._set_nixl_side_channel_host()

        # Set CUDA_VISIBLE_DEVICES as early as possible in actor life cycle
        # NOTE: in MP we set CUDA_VISIBLE_DEVICES at process creation time,
        # and this cannot be done in the same way for Ray because:
        # 1) Ray manages life cycle of all ray workers (including
        # DPEngineCoreActor)
        # 2) Ray sets CUDA_VISIBLE_DEVICES based on num_gpus configuration
        # To bypass 2, we need to also set
        # RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES, but vLLM workers created
        # thereafter would have CUDA_VISIBLE_DEVICES set, which is sticky:
        # https://github.com/ray-project/ray/blob/e752fc319ddedd9779a0989b6d3613909bad75c9/python/ray/_private/worker.py#L456
        # # noqa: E501
        # This is problematic because when the vLLM worker (a Ray actor)
        # executes a task, it indexes into the sticky CUDA_VISIBLE_DEVICES
        # rather than directly using the GPU ID, potentially resulting in
        # index out of bounds error. See:
        # https://github.com/ray-project/ray/pull/40461/files#diff-31e8159767361e4bc259b6d9883d9c0d5e5db780fcea4a52ead4ee3ee4a59a78R1860
        # # noqa: E501
        # and get_accelerator_ids_for_accelerator_resource() in worker.py
        # of ray.
        self._set_visible_devices(vllm_config, local_dp_rank)

    @staticmethod
    def _set_nixl_side_channel_host():
        import ray

        # The driver-side value is excluded from Ray actor env propagation.
        # Fill in an actor-local default while preserving explicit overrides.
        os.environ.setdefault(
            "VLLM_NIXL_SIDE_CHANNEL_HOST", ray.util.get_node_ip_address()
        )

    def _set_visible_devices(self, vllm_config: VllmConfig, local_dp_rank: int):
        from vllm.platforms import current_platform

        if current_platform.is_xpu():
            pass
        else:
            device_control_env_var = current_platform.device_control_env_var
            self._set_cuda_visible_devices(
                vllm_config, local_dp_rank, device_control_env_var
            )

    def _set_cuda_visible_devices(
        self, vllm_config: VllmConfig, local_dp_rank: int, device_control_env_var: str
    ):
        world_size = vllm_config.parallel_config.world_size
        # Set CUDA_VISIBLE_DEVICES or equivalent.
        try:
            value = get_device_indices(
                device_control_env_var, local_dp_rank, world_size
            )
            os.environ[device_control_env_var] = value
        except IndexError as e:
            raise Exception(
                f"Error setting {device_control_env_var}: "
                f"local range: [{local_dp_rank * world_size}, "
                f"{(local_dp_rank + 1) * world_size}) "
                f'base value: "{os.getenv(device_control_env_var)}"'
            ) from e

    @contextmanager
    def _perform_handshakes(
        self,
        handshake_address: str,
        identity: bytes,
        local_client: bool,
        vllm_config: VllmConfig,
        client_handshake_address: str | None,
    ):
        """
        For Ray, we don't need to actually perform handshake.
        All addresses information is known before the actor creation.
        Therefore, we simply yield these addresses.
        """
        yield self.addresses

    def wait_for_init(self):
        """
        Wait until the engine core is initialized.

        This is just an empty method. When ray.get() on this method
        (or any other method of the actor) returns, it is guaranteed
        that actor creation (i.e., __init__) is complete.
        """
        pass

    def run(self):
        """
        Run the engine core busy loop.
        """
        try:
            self.run_busy_loop()  # type: ignore[attr-defined]
        except SystemExit:
            logger.debug("EngineCore exiting.")
            raise
        except Exception:
            logger.exception("EngineCore encountered a fatal error.")
            raise
        finally:
            self.shutdown()  # type: ignore[attr-defined]


class DPMoEEngineCoreActor(EngineCoreActorMixin, DPEngineCoreProc):
    """Used for MoE model data parallel cases."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        local_client: bool,
        addresses: EngineZmqAddresses,
        executor_class: type[Executor],
        log_stats: bool,
        dp_rank: int = 0,
        local_dp_rank: int = 0,
    ):
        vllm_config.parallel_config.data_parallel_rank = dp_rank

        EngineCoreActorMixin.__init__(
            self, vllm_config, addresses, dp_rank, local_dp_rank
        )
        DPEngineCoreProc.__init__(
            self, vllm_config, local_client, "", executor_class, log_stats
        )


class EngineCoreActor(EngineCoreActorMixin, EngineCoreProc):
    """Used for non-MoE and/or non-DP cases."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        local_client: bool,
        addresses: EngineZmqAddresses,
        executor_class: type[Executor],
        log_stats: bool,
        dp_rank: int = 0,
        local_dp_rank: int = 0,
    ):
        vllm_config.parallel_config.data_parallel_size = 1
        vllm_config.parallel_config.data_parallel_size_local = 1
        vllm_config.parallel_config.data_parallel_rank = 0

        EngineCoreActorMixin.__init__(
            self, vllm_config, addresses, dp_rank, local_dp_rank
        )
        EngineCoreProc.__init__(
            self,
            vllm_config,
            local_client,
            "",
            executor_class,
            log_stats,
            engine_index=dp_rank,
        )
