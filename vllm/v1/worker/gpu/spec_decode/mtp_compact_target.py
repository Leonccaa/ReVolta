# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compact sampling for SM70 MTP verification."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.sample.gumbel import apply_temperature
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.reasoning_eos import NUM_MASKED_EOS
from vllm.v1.worker.gpu.spec_decode.dflash2.sparse_rejection import (
    _TARGET_TOP_K,
    _supports_sparse_sampling_contract,
)
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    greedy_draft_sparse_topk_rejection_sample,
)

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig
    from vllm.v1.core.sched.output import GrammarOutput
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

logger = init_logger(__name__)


def _is_sm70(device: torch.device) -> bool:
    return device.type == "cuda" and current_platform.is_device_capability(
        70, device.index
    )


def compact_window_needed(reasoning: bool) -> int:
    """Smallest candidate window that keeps compact sampling exact.

    The kernel samples from the first ``_TARGET_TOP_K`` window entries. The
    window is the exact top of each row by score, then ID, so those entries
    are the dense top-k. A reasoning row also loses up to ``NUM_MASKED_EOS``
    EOS IDs to the mask, which ``ReasoningEOSState.mask_window`` moves to the
    end; with that many entries more, the first ``_TARGET_TOP_K`` are still
    the top-k of the masked full-vocabulary row, as in dense sampling.
    """
    return _TARGET_TOP_K + (NUM_MASKED_EOS if reasoning else 0)


def try_mtp_compact_target_rejection(
    model: Any,
    spec_config: SpeculativeConfig,
    draft_logits: torch.Tensor | None,
    rejection_sampler: RejectionSampler,
    sample_hidden_states: torch.Tensor,
    input_batch: InputBatch,
    grammar_output: GrammarOutput | None,
    *,
    has_lora: bool,
) -> SamplerOutput | None:
    """Attempt compact sampling; None leaves the runner's normal route intact."""

    def dense(reason: str) -> SamplerOutput | None:
        logger.debug(
            "SM70 MTP compact target route=dense reason=%s requests=%d rows=%d",
            reason,
            input_batch.num_reqs,
            sample_hidden_states.shape[0],
        )
        return None

    if spec_config.draft_sample_method != "greedy" or draft_logits is not None:
        return dense("not_greedy_draft")
    if grammar_output is not None or input_batch.has_structured_output_reqs:
        return dense("grammar")
    if has_lora:
        return dense("lora")
    if not _is_sm70(sample_hidden_states.device):
        return dense("not_sm70")
    probe = getattr(model, "get_mtp_target_topk_with_fallback", None)
    sampler = rejection_sampler.sampler
    states = sampler.sampling_states
    if probe is None:
        return dense("unsupported_target")
    if input_batch.is_dummy_batch:
        return dense("dummy_batch")
    # The kernel verifies each request between its own row bounds, so any
    # batch size and any mix of draft counts up to the configured depth work.
    max_steps = rejection_sampler.num_speculative_steps
    row_counts = np.diff(input_batch.cu_num_logits_np)
    if row_counts.min() < 1 or row_counts.max() > max_steps + 1:
        return dense("unsupported_width")
    idx = input_batch.idx_mapping_np
    # The contract keeps temperature 0 (greedy) and other sampler features on
    # the dense path; any positive temperature is applied to the window below.
    if not _supports_sparse_sampling_contract(rejection_sampler, input_batch):
        return dense("sampling_transform_or_nonstandard_rejection")

    reasoning_eos = sampler.reasoning_eos
    reasoning = (
        reasoning_eos is not None and len(reasoning_eos.active_requests(idx)) > 0
    )
    window = rejection_sampler.compact_window
    if window < compact_window_needed(reasoning):
        return dense("compact_window_too_small")

    # The callback keeps the exact window path (no approximate selector); the
    # compact route samples every request from that window.
    ids, logits, _ = probe(sample_hidden_states, window)
    indices = input_batch.logits_indices
    draft_sampled = input_batch.input_ids[indices]
    if reasoning:
        assert reasoning_eos is not None
        ids, logits = reasoning_eos.mask_window(
            ids,
            logits,
            input_batch.expanded_idx_mapping,
            draft_sampled,
            input_batch.expanded_local_pos,
        )
    if np.any(states.temperature.np[idx] != np.float32(1.0)):
        # The same FP32 division as dense sampling, after the reasoning mask
        # and before top-k and top-p. A positive temperature keeps the window
        # order: its scores are model-dtype logits, far enough apart that no
        # two of them divide to the same FP32 value. The kernel then samples
        # the scaled shortlist as it samples temperature 1.
        apply_temperature(
            logits, input_batch.expanded_idx_mapping, states.temperature.gpu
        )
    sampled, num_sampled = greedy_draft_sparse_topk_rejection_sample(
        ids,
        logits,
        draft_sampled,
        input_batch.cu_num_logits,
        input_batch.positions[indices],
        input_batch.idx_mapping,
        states.top_p.gpu,
        states.seeds.gpu,
        # Keep the configured output stride shared with the dense fallback.
        # The kernel bounds verification and the bonus by each actual row end.
        max_steps,
        sampler.use_fp64_gumbel,
        target_top_k=_TARGET_TOP_K,
    )
    logger.info_once(
        "Using SM70 MTP compact target sampling "
        "(sm70_sparse_target_sampling True and 'device_top64' select this mode)."
    )
    logger.debug(
        "SM70 MTP compact target route=compact requests=%d rows=%d reasoning=%s",
        input_batch.num_reqs,
        sample_hidden_states.shape[0],
        reasoning,
    )
    return SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
    )
