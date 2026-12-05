# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill lane: long prompts prefill on a side thread while decode goes on.

``PrefillLaneRunner`` shares the main runner's model, draft model and KV
cache, keeps its own request state, inputs, metadata builders and block
tables, runs eager, and reruns none of the load-time preparation of shared
modules. Start-up: ``PrefillLane.create`` (after the main compile warm-up,
before memory profiling) reserves the lane buffers and runs one forward
without attention, so the profile counts both; ``finish_setup`` (after the KV
cache exists) binds the KV cache, runs one full forward and freezes the scope.
"""

from __future__ import annotations

import functools
from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.model_executor.offloader import get_offloader, set_offloader
from vllm.utils.mem_utils import format_gib
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.lane import lane_unsupported_reason, prefill_lane_chunk_tokens
from vllm.v1.lane.jobs import LaneJob, LaneReport, plan_chunks
from vllm.v1.lane.runtime import LaneRuntime
from vllm.v1.lane.scope import RunnerScope, lane_reserve, lane_support
from vllm.v1.worker.gpu.attn_utils import init_attn_backend
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.model_states import init_model_state
from vllm.v1.worker.gpu.spec_decode.eagle.cudagraph import (
    DecodeEagleCudaGraphManager,
    PrefillEagleCudaGraphManager,
)
from vllm.v1.worker.gpu.spec_decode.eagle.speculator import EagleSpeculator

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.lane.partition import SmPartition

logger = init_logger(__name__)

__all__ = ["PrefillLane", "PrefillLaneRunner"]

# How long an idle step waits for the lane before returning, so an engine with
# only lane work does not spin (as in PR #71544).
IDLE_WAIT_S = 0.005


class PrefillLaneRunner(GPUModelRunner):
    """Model runner for the prefill lane; runs only on the lane thread."""

    def __init__(self, main: GPUModelRunner, chunk_limit: int):
        self.main = main
        self.chunk_limit = chunk_limit
        self.state_block_size: int | None = None
        # GPUModelRunner.__init__ installs a fresh process-wide offloader; the
        # main runner's stays in place.
        offloader = get_offloader()
        super().__init__(main.vllm_config, main.device)
        set_offloader(offloader)
        self.load_model()

    def load_model(self, *args, **kwargs) -> None:
        """Adopt the main runner's model as is (nothing is loaded or prepared)."""
        main = self.main
        self.model = main.model
        self.model_memory_usage = 0
        # The main runner's compiled hc-sp graph is fixed to its peer mode.
        self._hc_sp_enabled = False
        if self.speculator is not None:
            spec, main_spec = self.speculator, main.speculator
            assert isinstance(spec, EagleSpeculator)
            assert isinstance(main_spec, EagleSpeculator)
            # Shared draft model. EagleSpeculator.load_model would load a
            # second one and rewrite the shared logits processor and static
            # draft head, so none of it runs. share_mtp_topk_indices stays
            # False: the lane never flips the shared indexer's skip_topk.
            spec.model = main_spec.model
            spec.draft_attn_layer_names = main_spec.draft_attn_layer_names
        self.model_state = init_model_state(
            self.vllm_config, self.model, self.encoder_cache, self.device
        )
        connector = self.main._ple_offload_connector
        if connector is not None:
            # PLE offload: the lane has its own channel (results, ready
            # flags, request thread), handed to the model as an input.
            channel = connector.lane_channel(
                self.input_buffers.input_ids,
                self.model_state.ple_query_start_loc,
                getattr(self.model_state, "ngram_context", None),
            )
            self._ple_offload_connector = channel
            self.model_state.ple_offload_io = channel.io

    def init_kv_cache_from_main(self) -> None:
        """Use the main runner's KV cache with lane-owned metadata."""
        main = self.main
        self.kv_cache_config = main.kv_cache_config
        self.attn_groups, _, self._kernel_block_sizes = init_attn_backend(
            self.kv_cache_config, self.vllm_config, self.device
        )
        self.block_tables = BlockTables(device=self.device, **main.block_table_kwargs)
        self.cudagraph_manager = ModelCudaGraphManager(
            self.vllm_config,
            self.device,
            CUDAGraphMode.NONE,
            decode_query_len=self.decode_query_len,
        )
        spec = self.speculator
        if spec is not None:
            assert isinstance(spec, EagleSpeculator)
            # EagleSpeculator.init_cudagraph_manager reads the global mode.
            spec.prefill_cudagraph_manager = PrefillEagleCudaGraphManager(
                self.vllm_config,
                self.device,
                CUDAGraphMode.NONE,
                self.num_speculative_steps + 1,
            )
            spec.decode_cudagraph_manager = DecodeEagleCudaGraphManager(
                self.vllm_config, self.device, CUDAGraphMode.NONE, decode_query_len=1
            )
            spec.set_attn(self.model_state, self.kv_cache_config, self.block_tables)
        self.kv_caches = main.kv_caches
        if self.cache_config.mamba_cache_mode == "align":
            sizes = {
                g.kv_cache_spec.block_size
                for g in self.kv_cache_config.kv_cache_groups
                if isinstance(g.kv_cache_spec, MambaSpec)
            }
            self.state_block_size = next(iter(sizes), None)

    def reserve_buffers(self) -> None:
        """Create the model's lane buffers that the profile warm-up does not
        reach (the draft model runs KV-only prefill in the lane, which uses
        no attention scratch)."""
        reserve = lane_reserve(self.model)
        if reserve is not None:
            reserve(self.model)

    def warmup(self, num_tokens: int, profile: bool) -> int:
        """One dummy chunk of ``num_tokens``; returns its transient peak.

        Shaped like a lane job (one request), unlike ``_dummy_run``, which
        splits the tokens over many requests and runs draft decode steps the
        lane never runs. ``profile`` skips attention, as the main runner's
        profile run does before the KV cache exists.
        """
        torch.accelerator.reset_peak_memory_stats(self.device)
        out = SchedulerOutput.make_empty()
        out.total_num_scheduled_tokens = num_tokens
        out.num_scheduled_tokens = {"_lane_warmup": num_tokens}
        self.execute_model(
            out, dummy_run=True, skip_attn_for_dummy_run=profile, is_profile=profile
        )
        state = self.execute_model_state
        self.execute_model_state = None
        if self.speculator is not None and not profile:
            assert isinstance(self.speculator, EagleSpeculator) and state is not None
            self.speculator.run_kv_only_prefill(
                num_tokens, state.attn_metadata, state.slot_mappings_by_layer, None
            )
        del state
        torch.cuda.current_stream().synchronize()
        after = torch.accelerator.memory_allocated(self.device)
        return torch.accelerator.max_memory_allocated(self.device) - after

    def run_job(self, job: LaneJob) -> None:
        """Prefill the job's tokens chunk by chunk, then forget the request."""
        new_req = job.new_req
        req_id = new_req.req_id
        chunks = plan_chunks(
            new_req.num_computed_tokens,
            job.end,
            limit=self.chunk_limit,
            state_block_size=self.state_block_size,
        )
        assert chunks is not None, "the scheduler admits only plannable jobs"
        try:
            for i, (lo, hi) in enumerate(chunks):
                out = SchedulerOutput.make_empty()
                if i == 0:
                    out.scheduled_new_reqs = [new_req]
                else:
                    out.scheduled_cached_reqs = CachedRequestData(
                        req_ids=[req_id],
                        resumed_req_ids=set(),
                        new_token_ids=[[]],
                        all_token_ids={},
                        new_block_ids=[None],
                        num_computed_tokens=[lo],
                        num_output_tokens=[0],
                    )
                out.num_scheduled_tokens = {req_id: hi - lo}
                out.total_num_scheduled_tokens = hi - lo
                self.execute_model(out)
                self.sample_tokens(None)
        finally:
            self._remove_request(req_id)


class PrefillLane:
    """The prefill lane of one worker: its thread, scope and runner."""

    def __init__(self, main: GPUModelRunner, partition: SmPartition, chunk_limit: int):
        from vllm.v1.worker.workspace import WorkspaceManager

        self.main = main
        self.partition = partition
        self.scope = RunnerScope(name="prefill_lane", stream=partition.stream)
        self.chunk_limit = chunk_limit
        # The lane runs eager, so its workspace may grow during the warm-ups,
        # without the device-wide sync of releasing the old buffer.
        self.workspace = WorkspaceManager(main.device, release_on_grow=False)
        self.runtime = LaneRuntime(
            self.scope, workspace_manager=self.workspace, name="prefill-lane"
        )
        self.runner: PrefillLaneRunner = self.runtime.call(
            PrefillLaneRunner, main, chunk_limit
        )
        self.runtime.call(self.runner.reserve_buffers)
        self.activation_peak: int = self.runtime.call(
            self.runner.warmup, chunk_limit, True
        )
        # Held through memory profiling so the KV cache leaves room for what
        # the lane allocates after it (released in finish_setup).
        self.post_kv_reserve = main.vllm_config.prefill_lane_config.post_kv_reserve_mib
        self._post_kv_placeholder: torch.Tensor | None = torch.empty(
            self.post_kv_reserve << 20, dtype=torch.uint8, device=main.device
        )

    @classmethod
    def create(
        cls, main: GPUModelRunner, vllm_config: VllmConfig
    ) -> PrefillLane | None:
        """Start the lane when it is enabled and possible; else log why not.

        Call on every rank at the same point: the lane groups are created
        collectively. The checks depend only on the configuration, the model
        and the platform, so all ranks of a deployment decide alike.
        """
        config = vllm_config.prefill_lane_config
        if not config.enabled:
            return None
        reason = lane_unsupported_reason(vllm_config)
        if reason is None:
            ok, why = lane_support(main.model)
            reason = None if ok else why
            logger.info("Prefill lane model support: %s", why)
        spec = main.speculator
        if (
            reason is None
            and spec is not None
            and not getattr(spec.model, "supports_last_row_prefill", False)
        ):
            reason = "the draft model has no KV-only prefill"
        if reason is None:
            from vllm.v1.lane.partition import create_partition

            assert config.lane_sms is not None  # PrefillLaneConfig.resolve
            try:
                partition = create_partition(main.device, config.lane_sms)
            except RuntimeError as e:
                reason = str(e)
        if reason is not None:
            logger.warning("Prefill lane disabled: %s", reason)
            return None

        from vllm.distributed.parallel_state import init_tp_lane_group

        tp_lane = init_tp_lane_group()
        logger.info("Prefill lane communicator: %s", tp_lane.unique_name)
        chunk_limit = prefill_lane_chunk_tokens(vllm_config)
        lane = cls(main, partition, chunk_limit)
        logger.info(
            "Prefill lane started: %d of %d SMs, chunks up to %d tokens. Counted "
            "by memory profiling: %s GiB of lane buffers, %s GiB activation peak.",
            partition.sms,
            partition.total_sms,
            chunk_limit,
            format_gib(lane.scope.reserved_bytes()),
            format_gib(lane.activation_peak),
        )
        return lane

    def finish_setup(self) -> bool:
        """After the KV cache exists: bind to it, warm up, freeze.

        Returns False, on every rank alike, when the lane needed more than
        ``post_kv_reserve_mib``; the lane is then shut down.
        """
        device = self.main.device
        self._post_kv_placeholder = None  # its memory goes back to the allocator

        def setup() -> int:
            before = torch.accelerator.memory_allocated(device)
            torch.accelerator.reset_peak_memory_stats(device)
            self.runner.init_kv_cache_from_main()
            self.runner.warmup(self.chunk_limit, False)
            self.scope.freeze()
            self.workspace.lock()
            return torch.accelerator.max_memory_allocated(device) - before

        need = self.runtime.call(setup)
        budget = self.post_kv_reserve << 20
        # All ranks must agree, or a lane job would wait on a rank without one.
        over = torch.tensor([int(need > budget)], dtype=torch.int32)
        from vllm.distributed.parallel_state import get_world_group

        torch.distributed.all_reduce(
            over, op=torch.distributed.ReduceOp.MAX, group=get_world_group().cpu_group
        )
        if over.item():
            logger.warning(
                "Prefill lane disabled: it needs %s GiB after the KV cache on this "
                "rank, more than prefill_lane_config.post_kv_reserve_mib (%d MiB) "
                "on at least one rank. Raise it to at least %d to use the lane.",
                format_gib(need),
                self.post_kv_reserve,
                -(-need >> 20),
            )
            self.shutdown()
            return False
        logger.info(
            "Prefill lane ready: %s GiB used after the KV cache (of %d MiB set "
            "aside); %s GiB of lane buffers in all (frozen).",
            format_gib(need),
            self.post_kv_reserve,
            format_gib(self.scope.reserved_bytes()),
        )
        return True

    def submit(self, jobs: Iterable[LaneJob]) -> None:
        """Queue the step's jobs; call on the main thread at the step head."""
        for job in jobs:
            # The scheduler leaves these out of new_block_ids_to_zero: they
            # are zeroed here, on the main stream, before the job's ready
            # event is recorded.
            if job.zero_block_ids:
                self.main._zero_block_ids(job.zero_block_ids)
            self.runtime.submit(job.job_id, functools.partial(self.runner.run_job, job))

    def take_report(self, idle: bool) -> LaneReport:
        return self.runtime.take_report(IDLE_WAIT_S if idle else 0.0)

    def shutdown(self) -> None:
        self.runtime.shutdown()
