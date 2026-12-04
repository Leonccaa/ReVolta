# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from copy import copy
from datetime import timedelta
from typing import TYPE_CHECKING

import torch
from torch import nn

from vllm.config import set_current_vllm_config
from vllm.distributed import (
    ensure_model_parallel_initialized,
    init_distributed_environment,
)
from vllm.distributed.ec_transfer import (
    ensure_ec_transfer_initialized,
    ensure_ec_transfer_shutdown,
)
from vllm.model_executor.model_loader import get_model
from vllm.tasks import SupportedTask
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.outputs import ModelRunnerOutput, make_empty_encoder_model_runner_output
from vllm.v1.worker.gpu.ec_connector import get_ec_connector
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.mm.encoder_runner import EncoderRunner
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec
    from vllm.v1.worker.cpu.mtmd.encoder import MtmdEncoder


class CPUEncoderWorker(WorkerBase):
    """Run the multimodal tower without allocating decoder state."""

    device: torch.device
    mtmd_encoder: "MtmdEncoder | None" = None

    def init_device(self) -> None:
        self.device = torch.device("cpu")
        parallel_config = self.parallel_config
        os.environ["VLLM_DIST_IDENT"] = self.distributed_init_method.split(":")[-1]
        timeout = parallel_config.distributed_timeout_seconds
        init_distributed_environment(
            parallel_config.world_size,
            self.rank,
            self.distributed_init_method,
            self.local_rank,
            self.current_platform.dist_backend,
            timedelta(seconds=timeout) if timeout is not None else None,
        )
        ensure_model_parallel_initialized(
            parallel_config.tensor_parallel_size,
            parallel_config.pipeline_parallel_size,
            parallel_config.prefill_context_parallel_size,
            parallel_config.decode_context_parallel_size,
        )
        ensure_ec_transfer_initialized(self.vllm_config)
        set_random_seed(self.model_config.seed)

        self.encoder_cache = EncoderCache()
        self.ec_connector = get_ec_connector(self.vllm_config, self.encoder_cache)

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        mm_config = self.model_config.multimodal_config
        if mm_config is not None and mm_config.mm_encoder_backend == "mtmd":
            from vllm.v1.worker.cpu.mtmd.encoder import MtmdEncoder

            self.mtmd_encoder = MtmdEncoder(self.vllm_config)
            self.model = self.mtmd_encoder
            return

        # Keep the declared dtype on the serving config used by the EC connector.
        compute_config = copy(self.vllm_config)
        compute_config.model_config = copy(self.model_config)
        compute_config.model_config.dtype = torch.float32
        with set_current_vllm_config(compute_config):
            self.model = get_model(vllm_config=compute_config)
        self.encoder_runner = EncoderRunner(
            model=self.model,
            max_num_tokens=0,
            hidden_size=self.model_config.get_inputs_embeds_size(),
            encoder_cache=self.encoder_cache,
            dtype=torch.float32,
            device=self.device,
        )

    def get_model(self) -> nn.Module:
        return self.model

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        return ("generate",)

    # Executors start decoder PLE offload through these hooks; an encoder-only
    # CPU worker has no decoder, so they do nothing.
    def prepare_ple_offload_spawn(self) -> None:
        pass

    def spawn_ple_offload(self) -> None:
        pass

    def wait_ple_offload_ready(self) -> None:
        pass

    def get_kv_cache_spec(self) -> dict[str, "KVCacheSpec"]:
        return {}

    def initialize_from_config(self, kv_cache_config: "KVCacheConfig") -> None:
        self.cache_config.num_gpu_blocks = kv_cache_config.num_blocks

    def compile_or_warm_up_model(self) -> CompilationTimes:
        return CompilationTimes(language_model=0, encoder=0)

    def reset_encoder_cache(self) -> None:
        self.encoder_cache.reset_encoder_cache()

    @torch.inference_mode()
    def execute_model(self, scheduler_output: "SchedulerOutput") -> ModelRunnerOutput:
        cache = self.encoder_cache
        finished = scheduler_output.finished_req_ids.union(
            scheduler_output.preempted_req_ids or ()
        )
        for req_id in finished:
            cache.remove_request(req_id)
        for mm_hash in scheduler_output.free_encoder_mm_hashes:
            cache.free_encoder_cache(mm_hash)
        for request in scheduler_output.scheduled_new_reqs:
            cache.add_request(request.req_id, request.mm_features)

        with self.ec_connector.maybe_get_output(scheduler_output) as ec_output:
            if self.mtmd_encoder is not None:
                self.mtmd_encoder.encode_scheduled(
                    cache, scheduler_output.scheduled_encoder_inputs
                )
            else:
                mm_hashes, mm_kwargs = self.encoder_runner.prepare_mm_inputs(
                    scheduler_output.scheduled_encoder_inputs
                )
                if mm_kwargs:
                    embeddings = self.encoder_runner.execute_mm_encoder(mm_kwargs)
                    cache.encoder_outputs.update(
                        zip(
                            mm_hashes,
                            (x.to(self.model_config.dtype) for x in embeddings),
                        )
                    )
        return ModelRunnerOutput.with_ec_conn_output(
            make_empty_encoder_model_runner_output(scheduler_output), ec_output
        )

    def shutdown(self) -> None:
        if self.mtmd_encoder is not None:
            self.mtmd_encoder.close()
        ensure_ec_transfer_shutdown()
