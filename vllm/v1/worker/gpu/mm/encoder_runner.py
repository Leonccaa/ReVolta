# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import cast

import numpy as np
import torch

from vllm import envs
from vllm._custom_ops import swap_blocks_batch
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.models.interfaces import SupportsMultiModal
from vllm.multimodal.encoder_budget import MultiModalBudget
from vllm.multimodal.inputs import MultiModalKwargsItem
from vllm.multimodal.registry import MultiModalRegistry
from vllm.multimodal.utils import group_and_batch_mm_kwargs
from vllm.platforms import current_platform
from vllm.utils.mem_utils import format_gib
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache, HostEncoderOutput
from vllm.v1.worker.utils import (
    reserve_encoder_cache_residency,
    sanity_check_mm_encoder_outputs,
)

logger = init_logger(__name__)


class EncoderRunner:
    def __init__(
        self,
        model: SupportsMultiModal,
        max_num_tokens: int,
        hidden_size: int,
        encoder_cache: EncoderCache,
        dtype: torch.dtype,
        device: torch.device,
        host_encoder_cache: bool = False,
    ):
        self.model = model
        self.max_num_tokens = max_num_tokens
        self.hidden_size = hidden_size
        self.encoder_cache = encoder_cache
        self.dtype = dtype
        self.device = device

        self.inputs_embeds = torch.zeros(
            max_num_tokens, hidden_size, dtype=dtype, device=device
        )
        # Host-resident encoder outputs are copied here one step's rows at a
        # time. A step gathers at most max_num_tokens rows; the drafter's
        # gather reuses the buffer after the target forward has consumed it.
        self.host_staging: torch.Tensor | None = None
        if host_encoder_cache:
            self.host_staging = torch.empty(
                max_num_tokens * self._cache_width() * dtype.itemsize,
                dtype=torch.uint8,
                device=device,
            )
        # Where the batched copy into it runs: a stream of the device's
        # primary context, not the caller's. A prefill lane runs on
        # green-context streams, and cuMemcpyBatchAsync from a green-context
        # stream into memory the caching allocator mapped with expandable
        # segments crashes the process in the driver.
        self.host_copy_stream: torch.Stream | None = None

    def _cache_width(self) -> int:
        # DeepStack models carry the multiscale features alongside the
        # visual embedding.
        return getattr(self.model, "visual_dim", self.hidden_size) + getattr(
            self.model, "multiscale_dim", 0
        )

    @torch.inference_mode()
    def profile_encoder_cache(
        self, vllm_config: VllmConfig, mm_registry: MultiModalRegistry
    ) -> None:
        """Profile multimodal encoder and temporary encoder cache memory.

        The dummy outputs and reservations stay in the encoder cache under
        ``tmp_*`` keys through the decoder profile; profile_run clears them.
        """
        budget = MultiModalBudget(vllm_config, mm_registry)
        if (encoder_budget := budget.get_encoder_budget()) <= 0:
            return
        encoder_outputs = self.encoder_cache.encoder_outputs

        if not budget.mm_max_toks_per_item:
            logger.info(
                "Skipping encoder profiling for embedding-only mode "
                "(all modality limits=0 with enable_mm_embeds=True).",
            )
            budget.reset_cache()
            return

        width = self._cache_width()
        if vllm_config.is_ec_consumer_only:
            # No local tower to run: an EC consumer loads embeddings from the
            # encoder instance. The cache still fills with full-width outputs
            # on every rank.
            if self.host_staging is not None:
                # The outputs stay in the ECCPU host region; only the staging
                # buffer, allocated at init, is on the GPU.
                budget.reset_cache()
                return
            no_outputs = torch.empty(0, width, dtype=self.dtype, device=self.device)
            cache_bytes = reserve_encoder_cache_residency(
                encoder_outputs, [no_outputs], budget.encoder_cache_size
            )
            logger.info_once(
                "Encoder cache can hold %s tokens of embeddings without a local "
                "encoder (%s GiB, taken from the KV cache).",
                budget.encoder_cache_size,
                format_gib(cache_bytes),
            )
            budget.reset_cache()
            return

        mm_config = vllm_config.model_config.get_multimodal_config()
        if mm_config.mm_encoder_tp_mode == "data":
            self._profile_data_parallel_encoder(vllm_config, mm_registry, budget)
            budget.reset_cache()
            return

        # NOTE: Currently model is profiled with a single non-text modality
        # with the max possible input tokens even when it supports multiple.
        dummy_modality = budget.get_modality_with_max_tokens()
        max_mm_items_per_batch = budget.mm_max_items_per_batch[dummy_modality]

        logger.info_once(
            "Encoder cache will be initialized with a budget of %s tokens, "
            "and profiled with %s %s items of the maximum feature size.",
            encoder_budget,
            max_mm_items_per_batch,
            dummy_modality,
        )

        dummy_inputs = mm_registry.get_dummy_mm_inputs(
            vllm_config.model_config,
            mm_counts={dummy_modality: 1},
            processor=budget.processor,
        )
        dummy_item = dummy_inputs["mm_kwargs"][dummy_modality][0]
        assert dummy_item is not None
        dummy_encoder_outputs = self.execute_mm_encoder(
            [(dummy_modality, dummy_item)] * max_mm_items_per_batch
        )

        sanity_check_mm_encoder_outputs(
            dummy_encoder_outputs,
            expected_num_items=max_mm_items_per_batch,
        )
        encoder_outputs.update(
            (f"tmp_{i}", output) for i, output in enumerate(dummy_encoder_outputs)
        )
        cache_bytes = reserve_encoder_cache_residency(
            encoder_outputs,
            dummy_encoder_outputs,
            budget.encoder_cache_size,
        )
        logger.info_once(
            "Encoder cache can hold %s tokens of %s embeddings across requests "
            "(%s GiB, taken from the KV cache).",
            budget.encoder_cache_size,
            dummy_modality,
            format_gib(cache_bytes),
        )
        budget.reset_cache()

    def check_host_region(
        self, vllm_config: VllmConfig, mm_registry: MultiModalRegistry
    ) -> None:
        """Refuse an ECCPU host region below the floor. Run once at startup,
        after the KV cache settles ``max_model_len`` (``--max-model-len -1``),
        also when the multimodal profile is skipped (``--skip-mm-profiling``)."""
        if self.host_staging is None:
            return
        self.check_host_capacity(vllm_config, mm_registry, self._cache_width())

    @classmethod
    def preflight_host_region(
        cls, vllm_config: VllmConfig, mm_registry: MultiModalRegistry
    ) -> None:
        """Check the configured row width before loading model weights."""
        model = vllm_config.model_config
        vision = getattr(model.hf_config, "vision_config", None)
        width = getattr(vision, "out_hidden_size", model.get_inputs_embeds_size())
        if vision is not None:
            width *= 1 + len(getattr(vision, "deepstack_visual_indexes", None) or ())
        cls.check_host_capacity(
            vllm_config, mm_registry, width, auto_fit=model.original_max_model_len == -1
        )

    @classmethod
    def check_host_capacity(
        cls,
        vllm_config: VllmConfig,
        mm_registry: MultiModalRegistry,
        width: int,
        *,
        auto_fit: bool = False,
    ) -> None:
        budget = MultiModalBudget(vllm_config, mm_registry)
        if budget.get_encoder_budget() > 0:
            cls._check_host_region(vllm_config, budget, width, auto_fit=auto_fit)
        budget.reset_cache()

    @staticmethod
    def _check_host_region(
        vllm_config: VllmConfig,
        budget: MultiModalBudget,
        width: int,
        *,
        auto_fit: bool = False,
    ) -> None:
        """The ECCPU region holds, in whole blocks, the outputs a full encoder
        cache keeps pinned and the encoder outputs of one request: a request
        is admitted only when all of its outputs fit
        (ECCPUScheduler.can_admit), and the encoder cache releases its loads
        only when it evicts them, also while idle. With less, a request at
        the limit would never be admitted.

        Every encoder output row fills a prompt position, so a request has
        no more rows than its context, whatever the processor and the
        request do to the item sizes; it has up to the per-prompt limits of
        items (embedding inputs are not limited). Each output takes whole
        blocks.
        """
        ec_config = vllm_config.ec_transfer_config
        assert ec_config is not None
        cpu_bytes = int(ec_config.get_from_extra_config("ec_cpu_bytes", 0))
        itemsize = cast(torch.dtype, vllm_config.model_config.dtype).itemsize
        row_bytes = width * itemsize
        block_bytes = vllm_config.model_config.get_inputs_embeds_size() * itemsize
        if auto_fit:
            # The request length may shrink after KV profiling. Only the
            # configured resident cache is a known lower bound here.
            rows = vllm_config.scheduler_config.encoder_cache_size
            assert rows is not None
            required = _whole_blocks(rows, rows, row_bytes, block_bytes) * block_bytes
            if cpu_bytes < required:
                raise ValueError(
                    f"ec_cpu_bytes={cpu_bytes} is too small: the encoder cache "
                    f"alone needs {required} bytes before fitting --max-model-len."
                )
            return
        request_rows = budget.max_model_len
        # Embedding inputs are not counted against the limits; the context
        # is their item bound.
        request_items = (
            request_rows
            if vllm_config.model_config.get_multimodal_config().enable_mm_embeds
            else min(sum(budget.mm_limits.values()), request_rows)
        )
        request_blocks = _whole_blocks(
            request_rows, request_items, row_bytes, block_bytes
        )
        resident_rows = budget.encoder_cache_size
        resident_blocks = _whole_blocks(
            resident_rows, resident_rows, row_bytes, block_bytes
        )
        needed_bytes = (resident_blocks + request_blocks) * block_bytes
        if cpu_bytes // block_bytes < resident_blocks + request_blocks:
            raise ValueError(
                f"ec_cpu_bytes={cpu_bytes} ({format_gib(cpu_bytes)} GiB) is too "
                f"small: the ECCPUConnector host region needs "
                f"{format_gib(needed_bytes)} GiB, {resident_blocks} blocks for "
                f"the {resident_rows} encoder cache tokens it keeps pinned "
                f"(--encoder-cache-size) plus {request_blocks} blocks for the "
                f"encoder outputs of one request ({request_rows} rows, "
                f"--max-model-len). "
                f"Set ec_cpu_bytes in --ec-transfer-config to at least "
                f"{needed_bytes}, or lower --max-model-len or "
                f"--encoder-cache-size."
            )

    def _profile_data_parallel_encoder(
        self,
        vllm_config: VllmConfig,
        mm_registry: MultiModalRegistry,
        budget: MultiModalBudget,
    ) -> None:
        """Profile replicated encoders and retain cache space for the decoder.

        An item is indivisible in data TP mode: a single maximum-size image
        runs entirely on one rank. Use the real item assignment, without
        dividing the encoder budget by TP. KV allocation takes the minimum
        block count across ranks, so the busiest encoder rank limits every
        rank's KV pool.
        """
        # Data TP may return views into a padded all-gather: one item's
        # backing storage can be TP times its logical size. Reserve that
        # full-cache upper bound on every rank, also during encoder execution,
        # and keep it alive through the max_num_batched_tokens decoder profile.
        reserved = torch.empty(
            budget.encoder_cache_size
            * vllm_config.parallel_config.tensor_parallel_size,
            self.hidden_size,
            dtype=self.dtype,
            device=self.device,
        )
        self.encoder_cache.encoder_outputs["tmp_residency"] = reserved
        for modality, num_items in budget.mm_max_items_per_batch.items():
            if num_items == 0:
                continue
            # Profile each enabled tower modality: the one with the most
            # output tokens need not have the largest activation peak.
            dummy_inputs = mm_registry.get_dummy_mm_inputs(
                vllm_config.model_config,
                mm_counts={modality: 1},
                processor=budget.processor,
            )
            dummy_item = dummy_inputs["mm_kwargs"][modality][0]
            assert dummy_item is not None
            logger.info(
                "Profiling data-parallel encoder with %d maximum-size %s "
                "items and %d encoder cache tokens (%d reserved bytes) per rank",
                num_items,
                modality,
                budget.encoder_cache_size,
                reserved.nbytes,
            )
            for _, batch_size, kwargs in group_and_batch_mm_kwargs(
                [(modality, dummy_item)] * num_items,
                device=self.device,
                pin_memory=False,
            ):
                # Do not use execute_mm_encoder: its optional diagnostic
                # logging resets peak stats and would discard earlier peaks.
                outputs = self.model.embed_multimodal(**kwargs)
                sanity_check_mm_encoder_outputs(outputs, expected_num_items=batch_size)
                del outputs
            del kwargs, dummy_inputs, dummy_item

    def prepare_mm_inputs(
        self, scheduled_encoder_inputs: dict[str, list[int]]
    ) -> tuple[list[str], list[tuple[str, MultiModalKwargsItem]]]:
        mm_hashes: list[str] = []
        mm_kwargs: list[tuple[str, MultiModalKwargsItem]] = []
        for req_id, encoder_input_ids in scheduled_encoder_inputs.items():
            mm_features = self.encoder_cache.mm_features[req_id]
            for mm_input_id in encoder_input_ids:
                mm_feature = mm_features[mm_input_id]
                if mm_feature.data is None:
                    continue
                if mm_feature.identifier in self.encoder_cache.encoder_outputs:
                    continue
                mm_hashes.append(mm_feature.identifier)
                mm_kwargs.append((mm_feature.modality, mm_feature.data))

        return mm_hashes, mm_kwargs

    @torch.inference_mode()
    def execute_mm_encoder(
        self,
        mm_kwargs: list[tuple[str, MultiModalKwargsItem]],
    ) -> list[torch.Tensor]:
        log_peak = self.device.type != "cpu" and envs.VLLM_SM70_LOG_MEMORY_PEAKS
        if log_peak:
            torch.accelerator.synchronize()
            base = torch.accelerator.memory_allocated(self.device)
            torch.accelerator.reset_peak_memory_stats(self.device)
        encoder_outputs: list[torch.Tensor] = []
        for modality, num_items, mm_kwargs_batch in group_and_batch_mm_kwargs(
            mm_kwargs, device=self.device, pin_memory=False
        ):
            batch_outputs = self.model.embed_multimodal(**mm_kwargs_batch)
            sanity_check_mm_encoder_outputs(batch_outputs, expected_num_items=num_items)
            # Cache entries are evicted independently. A split/all-gather view
            # must not keep the rest of its batch (or TP padding) alive.
            encoder_outputs.extend(
                out.clone() if out.untyped_storage().nbytes() > out.nbytes else out
                for out in batch_outputs
            )
            # Release source storage before the next encoder's activations.
            del batch_outputs
        if log_peak:
            torch.accelerator.synchronize()
            peak = torch.accelerator.max_memory_allocated(self.device)
            held = torch.accelerator.memory_allocated(self.device)
            logger.info(
                "Encoder memory: %d items, peak +%.1f MiB, outputs held "
                "+%.1f MiB over %.1f MiB allocated",
                len(mm_kwargs),
                (peak - base) / 2**20,
                (held - base) / 2**20,
                base / 2**20,
            )
        return encoder_outputs

    def gather_mm_embeddings(
        self,
        req_ids: list[str],
        total_num_scheduled_tokens: int,
        num_scheduled_tokens: np.ndarray,
        query_start_loc: np.ndarray,
        prefill_lens: np.ndarray,
        computed_prefill_lens: np.ndarray,
        num_lookahead_tokens: int = 0,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        # `computed_prefill_lens` already includes `num_lookahead_tokens` when
        # gathering for the EAGLE/MTP drafter.
        is_prefilling = (computed_prefill_lens < prefill_lens).tolist()
        all_decode = not any(is_prefilling)
        if all_decode:
            # All decode requests, so no need to gather any embeddings.
            return [], torch.zeros(
                total_num_scheduled_tokens, dtype=torch.bool, device=self.device
            )

        query_start = computed_prefill_lens.tolist()
        query_end = (computed_prefill_lens + num_scheduled_tokens).tolist()

        mm_embeds: list[torch.Tensor] = []
        is_mm_embed = torch.zeros(
            total_num_scheduled_tokens, dtype=torch.bool, device="cpu"
        )
        host_copies: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        staged_bytes = 0
        for i, req_id in enumerate(req_ids):
            if not is_prefilling[i]:
                # OPTIMIZATION: Skip decode requests.
                continue

            mm_features = self.encoder_cache.mm_features[req_id]
            for mm_feature in mm_features:
                pos_info = mm_feature.mm_position
                start_pos = pos_info.offset
                num_encoder_tokens = pos_info.length

                if start_pos >= query_end[i]:
                    # The encoder output is not needed in this step.
                    break
                if start_pos + num_encoder_tokens <= query_start[i]:
                    # The encoder output is already processed and stored
                    # in the decoder's KV cache.
                    continue

                start_idx = max(query_start[i] - start_pos, 0)
                end_idx = min(query_end[i] - start_pos, num_encoder_tokens)
                assert start_idx < end_idx
                curr_embeds_start, curr_embeds_end = (
                    pos_info.get_embeds_indices_in_range(start_idx, end_idx)
                )
                # If there are no embeddings in the current range, we skip
                # gathering the embeddings.
                if curr_embeds_start == curr_embeds_end:
                    continue

                mm_hash = mm_feature.identifier
                encoder_output = self.encoder_cache.encoder_outputs.get(mm_hash, None)
                if (
                    encoder_output is None
                    and num_lookahead_tokens > 0
                    and start_pos >= query_end[i] - num_lookahead_tokens
                ):
                    # Only the drafter lookahead reaches this item, and the
                    # scheduler did not encode it yet (it could not fit in
                    # the encoder cache). Keep the placeholder token embedding
                    # for that position; this only affects the draft.
                    continue
                assert encoder_output is not None, f"Encoder cache miss for {mm_hash}."

                if (is_embed := pos_info.is_embed) is not None:
                    is_embed = is_embed[start_idx:end_idx]
                    rows = (curr_embeds_start, curr_embeds_end)
                else:
                    rows = (start_idx, end_idx)
                if isinstance(encoder_output, HostEncoderOutput):
                    mm_embeds_item = self._stage_host_rows(
                        encoder_output, *rows, staged_bytes, host_copies
                    )
                    staged_bytes += mm_embeds_item.nbytes
                else:
                    mm_embeds_item = encoder_output[rows[0] : rows[1]]

                req_start_pos = query_start_loc[i] + start_pos - query_start[i]
                is_mm_embed[req_start_pos + start_idx : req_start_pos + end_idx] = (
                    True if is_embed is None else is_embed
                )
                mm_embeds.append(mm_embeds_item)

        if host_copies:
            # One batched H2D copy on host_copy_stream, after the compute
            # stream's earlier readers of the staging buffer and ahead of every
            # reader of the staged rows. The ECCPU connector keeps the host
            # blocks pinned until an event recorded on the compute stream after
            # this copy has fired.
            src, dst, sizes = (np.concatenate(parts) for parts in zip(*host_copies))
            compute = current_platform.current_stream()
            if self.host_copy_stream is None:
                self.host_copy_stream = current_platform.Stream()
            copy = self.host_copy_stream
            copy.wait_stream(compute)
            with current_platform.stream(copy):
                swap_blocks_batch(
                    torch.from_numpy(src),
                    torch.from_numpy(dst),
                    torch.from_numpy(sizes),
                )
            compute.wait_stream(copy)
        return mm_embeds, is_mm_embed

    def _stage_host_rows(
        self,
        output: HostEncoderOutput,
        start: int,
        end: int,
        offset: int,
        host_copies: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    ) -> torch.Tensor:
        """Queue the copies of rows `[start, end)` of a host-resident output
        to staging byte `offset`, and return the staged view."""
        assert self.host_staging is not None
        addrs, offsets, sizes = output.row_copies(start, end)
        dst_base = self.host_staging.data_ptr() + offset
        host_copies.append((addrs, offsets + dst_base, sizes))
        num_bytes = (end - start) * output.shape[1] * output.dtype.itemsize
        staged = self.host_staging[offset : offset + num_bytes]
        return staged.view(output.dtype).view(end - start, output.shape[1])

    @torch.inference_mode()
    def get_inputs_embeds(
        self,
        input_ids: torch.Tensor,
        mm_embeds: list[torch.Tensor],
        is_mm_embed: torch.Tensor,
    ) -> torch.Tensor:
        x = self.model.embed_input_ids(
            input_ids, multimodal_embeddings=mm_embeds, is_multimodal=is_mm_embed
        )
        # Copy to the pre-allocated buffer for CUDA graphs.
        self.inputs_embeds[: x.shape[0]] = x
        return self.inputs_embeds


def _whole_blocks(rows: int, num_items: int, row_bytes: int, block_bytes: int) -> int:
    """Upper bound on the blocks of ``rows`` output rows split into at most
    ``num_items`` outputs, each rounded up to whole blocks."""
    if rows == 0:
        return 0
    return min(
        rows * -(-row_bytes // block_bytes),
        -(-rows * row_bytes // block_bytes) + num_items - 1,
    )
