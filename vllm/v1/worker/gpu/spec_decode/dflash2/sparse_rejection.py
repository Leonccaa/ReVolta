# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Strictly gated compact target rejection for DFlash2 on SM70."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

import vllm.envs as envs
from vllm.config.sm70_dflash2 import (
    sm70_dflash2_enabled,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.logits_processor import CachedLogitsFallback
from vllm.triton_utils import tl, triton
from vllm.v1.sample.ops.topk_topp_triton import sort_topk_with_vocab_ties
from vllm.v1.worker.gpu.sample.gumbel import apply_temperature
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    dflash2_sparse_topk_rejection_sample,
    rejection_sample,
)

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import GrammarOutput
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

logger = init_logger(__name__)

_TARGET_TOP_K = 20
_SCALED_SINGLE_PROBE = 24
_SELECTOR_ALIGNMENT_DUMP_COUNT = 0
_SELECTOR_ALIGNMENT_STEP = 0


@dataclass(frozen=True)
class DFlash2LogitsFallback:
    """A completed dense projection; non-gather ranks may have no logits."""

    logits: torch.Tensor | None


@triton.jit
def _compact_target_reference_rows_kernel(
    probe,
    reference_rows,
    row_stride: tl.constexpr,
    width: tl.constexpr,
    top_k: tl.constexpr,
    block: tl.constexpr,
    check_cutoff: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    row_probe = probe + row * row_stride
    values = tl.load(row_probe + col, col < width, -float("inf"))
    first = tl.load(row_probe)
    has_nan = tl.sum((values != values).to(tl.int32), 0) > 0
    bad_first = (first != first) | (tl.abs(first) == float("inf"))
    flags = (bad_first | has_nan).to(tl.uint8)
    if check_cutoff:
        cutoff = tl.load(row_probe + top_k - 1)
        last = tl.load(row_probe + width - 1)
        flags |= ((last > -float("inf")) & (last == cutoff)).to(tl.uint8) << 1
    tl.store(reference_rows + row, flags)


def _launch_compact_target_reference_rows(
    probe: torch.Tensor, check_cutoff: bool = False
) -> torch.Tensor:
    rows, width = probe.shape
    result = torch.empty(rows, device=probe.device, dtype=torch.uint8)
    _compact_target_reference_rows_kernel[(rows,)](
        probe,
        result,
        probe.stride(0),
        width,
        _TARGET_TOP_K,
        triton.next_power_of_2(width),
        check_cutoff,
        num_warps=1,
    )
    return result


def _compact_target_reference_rows_gpu(
    probe: torch.Tensor, check_cutoff: bool | np.ndarray = False
) -> np.ndarray:
    """Read one flag byte per row from the already temperature-scaled probe."""
    check = bool(np.any(check_cutoff))
    flags = _launch_compact_target_reference_rows(probe, check).cpu().numpy()
    if not check:
        return flags.view(np.bool_)
    return ((flags & 1) != 0) | (((flags & 2) != 0) & check_cutoff)


def _compact_target_reference_rows(
    probe_logits: torch.Tensor, check_cutoff: bool | np.ndarray = False
) -> np.ndarray:
    probe = probe_logits.detach().cpu().float().numpy()
    bad = ~np.isfinite(probe[:, 0]) | np.isnan(probe).any(axis=-1)
    if np.any(check_cutoff):
        last = probe[:, -1]
        bad |= check_cutoff & np.isfinite(last) & (last == probe[:, _TARGET_TOP_K - 1])
    return bad


def _pack_reference_requests(
    input_batch: InputBatch,
    reference_reqs: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cu = input_batch.cu_num_logits_np
    row_indices = np.concatenate([np.arange(cu[i], cu[i + 1]) for i in reference_reqs])
    sub_cu = np.zeros(len(reference_reqs) + 1, dtype=np.int32)
    np.cumsum(np.diff(cu)[reference_reqs], out=sub_cu[1:])
    # Pack metadata into a single CPU-to-GPU transfer.
    # The rejection kernels accept either int32 or int64 cumulative offsets.
    packed = np.concatenate((row_indices, reference_reqs, sub_cu)).astype(np.int64)
    metadata = torch.from_numpy(packed).to(
        device=input_batch.logits_indices.device, non_blocking=True
    )
    rows, reqs, cu_num_logits = metadata.split(
        [row_indices.size, reference_reqs.size, sub_cu.size]
    )
    return rows, reqs, cu_num_logits


def _sample_reference_requests(
    logits: torch.Tensor,
    reference_reqs: np.ndarray,
    input_batch: InputBatch,
    rejection_sampler: RejectionSampler,
    draft_logits: torch.Tensor | None,
    *,
    packed_metadata: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the dense contract for whole requests requiring reference logits.

    With packed metadata the logits already contain only those requests.
    Original request-slot IDs, positions and draft indices still drive sampling.
    """
    if packed_metadata is None:
        rows, reqs, cu_num_logits = _pack_reference_requests(
            input_batch, reference_reqs
        )
        logits = logits[rows]
    else:
        rows, reqs, cu_num_logits = packed_metadata
    indices = input_batch.logits_indices[rows]
    draft_sampled = input_batch.input_ids[indices]
    pos = input_batch.positions[indices]
    expanded_idx_mapping = input_batch.expanded_idx_mapping[rows]
    expanded_local_pos = input_batch.expanded_local_pos[rows]
    sampler = rejection_sampler.sampler
    processed = sampler.apply_sampling_params(
        logits,
        expanded_idx_mapping,
        input_batch.idx_mapping_np[reference_reqs],
        pos,
        draft_sampled,
        expanded_local_pos,
    )
    sampled, num_sampled = rejection_sample(
        processed,
        draft_logits,
        draft_sampled,
        cu_num_logits,
        pos,
        input_batch.idx_mapping[reqs],
        expanded_idx_mapping,
        expanded_local_pos,
        sampler.sampling_states.temperature.gpu,
        sampler.sampling_states.seeds.gpu,
        rejection_sampler.num_speculative_steps,
        use_fp64=sampler.use_fp64_gumbel,
        fallback_count=rejection_sampler.fallback_count,
    )
    return reqs, sampled, num_sampled


def _parse_alignment_steps(raw_steps: str | None) -> set[int] | None:
    if not raw_steps:
        return None
    steps: set[int] = set()
    try:
        for item in raw_steps.split(","):
            item = item.strip()
            if not item:
                continue
            if "-" in item:
                start_text, end_text = item.split("-", 1)
                start = int(start_text)
                end = int(end_text)
                if start < 0 or end < start:
                    return set()
                steps.update(range(start, end + 1))
            else:
                step = int(item)
                if step < 0:
                    return set()
                steps.add(step)
    except ValueError:
        return set()
    return steps


def _safe_dump_tag(raw_tag: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in raw_tag)


def _diagnostic_rank() -> int:
    # Multiprocess workers need not export RANK/LOCAL_RANK. Falling back to
    # zero there dumps every TP replica and overcounts independent samples.
    if torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return int(os.getenv("RANK", os.getenv("LOCAL_RANK", "0")))


def _maybe_dump_selector_alignment(
    *,
    speculator: DFlash2Speculator,
    rejection_sampler: RejectionSampler,
    input_batch: InputBatch,
    target_topk_ids: torch.Tensor,
    target_topk_logits: torch.Tensor,
    draft_topk_ids: torch.Tensor,
    draft_topk_logits: torch.Tensor,
    draft_sampled: torch.Tensor,
    pos: torch.Tensor,
    sampled: torch.Tensor,
    num_sampled: torch.Tensor,
) -> None:
    """Dump one exact B1 selector/target alignment record when requested."""
    if not envs.VLLM_SPEC_DUMP_ALIGNMENT:
        return
    if _diagnostic_rank() != 0:
        return

    global _SELECTOR_ALIGNMENT_DUMP_COUNT, _SELECTOR_ALIGNMENT_STEP
    _SELECTOR_ALIGNMENT_STEP += 1
    if _SELECTOR_ALIGNMENT_DUMP_COUNT >= envs.VLLM_SPEC_DUMP_ALIGNMENT_LIMIT:
        return
    selected_steps = _parse_alignment_steps(envs.VLLM_SPEC_DUMP_ALIGNMENT_STEPS)
    if selected_steps is not None and _SELECTOR_ALIGNMENT_STEP not in selected_steps:
        return

    shadow = speculator.get_selector_alignment_shadow()
    if shadow is None:
        return
    shadow_ids, unary_logits, lattice_scores = shadow
    req_state = int(input_batch.idx_mapping_np[0])
    packed_row = 0
    sampling_states = rejection_sampler.sampler.sampling_states

    with torch.no_grad():
        draft_sampled_cpu = draft_sampled.detach().cpu()
        if bool(torch.all(draft_sampled_cpu == 0).item()):
            return
        payload = {
            "format": "dflash2_selector_alignment_v1",
            "rank": _diagnostic_rank(),
            "step": _SELECTOR_ALIGNMENT_STEP,
            "request_state": req_state,
            "selector_top_k": speculator.selector_top_k,
            "num_speculative_steps": speculator.num_speculative_steps,
            "target_topk_ids": target_topk_ids.detach().cpu(),
            "target_topk_logits": target_topk_logits.detach().float().cpu(),
            "draft_candidate_ids": draft_topk_ids[req_state].detach().cpu(),
            "draft_realized_logits": (
                draft_topk_logits[req_state].detach().float().cpu()
            ),
            "selector_candidate_ids": shadow_ids[packed_row].detach().cpu(),
            "selector_unary_logits": (unary_logits[packed_row].detach().float().cpu()),
            "selector_lattice_scores": (
                lattice_scores[packed_row].detach().float().cpu()
            ),
            "draft_sampled": draft_sampled_cpu,
            "positions": pos.detach().cpu(),
            "cu_num_logits": input_batch.cu_num_logits.detach().cpu(),
            "idx_mapping": input_batch.idx_mapping.detach().cpu(),
            "temperature": float(sampling_states.temperature.np[req_state]),
            "top_p": float(sampling_states.top_p.np[req_state]),
            "top_k": int(sampling_states.top_k.np[req_state]),
            "sampled_token_ids": sampled.detach().cpu(),
            "num_sampled": num_sampled.detach().cpu(),
        }
        _SELECTOR_ALIGNMENT_DUMP_COUNT += 1
        dump_dir = os.getenv("VLLM_SPEC_DUMP_ALIGNMENT_DIR", "/tmp")
        os.makedirs(dump_dir, exist_ok=True)
        tag = _safe_dump_tag(os.getenv("VLLM_SPEC_DUMP_ALIGNMENT_TAG", ""))
        tag_part = f"{tag}_" if tag else ""
        dump_path = os.path.join(
            dump_dir,
            f"spec_alignment_dflash2_selector_{tag_part}pid{os.getpid()}_"
            f"step{_SELECTOR_ALIGNMENT_STEP:06d}_"
            f"{_SELECTOR_ALIGNMENT_DUMP_COUNT}.pt",
        )
        torch.save(payload, dump_path)
        logger.warning("Dumped DFlash2 selector alignment diagnostics to %s", dump_path)


def _supports_sparse_sampling_contract(
    rejection_sampler: RejectionSampler,
    input_batch: InputBatch,
    max_top_k: int | None = None,
) -> bool:
    """Whether compact logits preserve every requested sampling transform.

    Without max_top_k every request must use the verifier's target top-k;
    with it, any top-k up to max_top_k qualifies.
    """
    if rejection_sampler.rejection_sample_method != "standard":
        return False
    # Requests in prefill qualify: each has one logits row and samples only its
    # bonus token.

    sampler = rejection_sampler.sampler
    idx = input_batch.idx_mapping_np
    states = sampler.sampling_states
    temperatures = states.temperature.np[idx]
    top_k = states.top_k.np[idx]
    top_p = states.top_p.np[idx]
    if np.any(temperatures <= 0.0):
        return False
    if max_top_k is None:
        if np.any(top_k != _TARGET_TOP_K):
            return False
    elif np.any(top_k > max_top_k):
        return False
    if np.any((top_p <= 0.0) | (top_p > 1.0)):
        return False
    if np.any(states.min_p.np[idx] != 0.0):
        return False

    if np.any(sampler.penalties_state.use_penalty[idx]):
        return False
    if np.any(sampler.logit_bias_state.use_logit_bias[idx]):
        return False
    if np.any(sampler.bad_words_state.num_bad_words.np[idx] != 0):
        return False
    if states.max_num_logprobs(idx) != NO_LOGPROBS:
        return False
    if sampler.logprob_token_ids_state.max_num_token_ids(idx) != 0:
        return False
    return not sampler.compute_nans


def warmup_dflash2_sparse_target_rejection(
    speculator: DFlash2Speculator,
    rejection_sampler: RejectionSampler,
) -> bool:
    candidates = speculator.get_sparse_draft_logits()
    if candidates is None or rejection_sampler.rejection_sample_method != "standard":
        return False

    window = rejection_sampler.compact_window
    if window < _TARGET_TOP_K:
        return False

    # Compile the narrow and configured wide probes without a model forward.
    steps = rejection_sampler.num_speculative_steps
    rows = steps + 1
    device = speculator.device
    vocab_size = rejection_sampler.sampler.sampling_states.vocab_size
    shapes = [
        (_TARGET_TOP_K + 1, _TARGET_TOP_K),
        (_SCALED_SINGLE_PROBE, _TARGET_TOP_K),
    ]
    wide_probe = speculator.max_num_reqs > 1 and vocab_size >= 32768
    if wide_probe:
        shapes.append((window, window))
    draft_width = candidates[0].shape[-1]
    draft_ids = torch.arange(draft_width, device=device).repeat(1, steps, 1)
    draft_logits = torch.zeros(draft_ids.shape, device=device, dtype=torch.float32)
    request_ids = torch.zeros(rows, device=device, dtype=torch.int32)
    cu_num_logits = torch.tensor([0, rows], device=device, dtype=torch.int32)
    positions = torch.arange(rows, device=device, dtype=torch.int64)
    temperature = torch.full((1,), 0.9, device=device, dtype=torch.float32)
    top_p = torch.ones_like(temperature)
    seeds = torch.zeros(1, device=device, dtype=torch.int64)
    for width, keep in shapes:
        target_ids = torch.arange(width, device=device).repeat(rows, 1)
        target_logits = torch.zeros(
            target_ids.shape, device=device, dtype=torch.float32
        )
        apply_temperature(target_logits, request_ids, temperature)
        target_logits, target_ids = sort_topk_with_vocab_ties(
            target_logits, target_ids, vocab_size=vocab_size, descending=True
        )
        if keep == width:
            _launch_compact_target_reference_rows(target_logits)
            _launch_compact_target_reference_rows(target_logits, check_cutoff=True)
        dflash2_sparse_topk_rejection_sample(
            target_ids[:, :keep],
            target_logits[:, :keep],
            draft_ids,
            draft_logits,
            request_ids,
            cu_num_logits,
            positions,
            request_ids[:1],
            temperature,
            top_p,
            seeds,
            steps,
            use_fp64=rejection_sampler.sampler.use_fp64_gumbel,
            target_top_k=_TARGET_TOP_K,
        )
    # A partially ambiguous batch packs its request offsets into int64.
    # The ordinary sampler warmup only exercises the int32 offsets.
    if speculator.max_num_reqs > 1:
        full_logits = torch.zeros(
            (rows, vocab_size), device=device, dtype=torch.float32
        )
        rejection_sample(
            full_logits,
            speculator.draft_logits,
            request_ids,
            cu_num_logits.to(torch.int64),
            positions,
            request_ids[:1],
            request_ids,
            request_ids,
            temperature,
            seeds,
            steps,
            use_fp64=rejection_sampler.sampler.use_fp64_gumbel,
            fallback_count=torch.zeros_like(rejection_sampler.fallback_count),
        )
    return True


def try_dflash2_sparse_target_rejection(
    model: Any,
    speculator: Any,
    rejection_sampler: RejectionSampler,
    sample_hidden_states: torch.Tensor,
    input_batch: InputBatch,
    grammar_output: GrammarOutput | None,
) -> SamplerOutput | DFlash2LogitsFallback | None:
    """Sample compact supports or retain computed logits for exact fallback."""
    if not sm70_dflash2_enabled(
        "sparse_target_rejection", getattr(speculator, "_sm70_dflash2_policy", None)
    ):
        return None
    if not isinstance(speculator, DFlash2Speculator):
        return None

    def dense(reason: str, result: Any = None) -> Any:
        logger.debug(
            "SM70 DFlash2 sparse target route=dense reason=%s requests=%d",
            reason,
            input_batch.num_reqs,
        )
        return result

    if grammar_output is not None or input_batch.has_structured_output_reqs:
        return dense("grammar")
    if sample_hidden_states.device.type != "cuda":
        return dense("not_cuda")
    if torch.cuda.get_device_capability(sample_hidden_states.device) != (7, 0):
        return dense("not_sm70")
    if not hasattr(model, "get_topk_tokens_and_logits"):
        return dense("unsupported_target")
    # The DFlash2 draft logits cover decoding requests only.
    if np.any(input_batch.is_prefilling_np):
        return dense("prefill")
    if not _supports_sparse_sampling_contract(rejection_sampler, input_batch):
        return dense("sampling_transform_or_nonstandard_rejection")

    reasoning_eos = rejection_sampler.sampler.reasoning_eos
    guarded = (
        reasoning_eos.active_requests(input_batch.idx_mapping_np)
        if reasoning_eos is not None
        else []
    )
    # A selector that has already truncated the vocabulary cannot replace
    # masked EOS candidates reliably. Use the existing dense reference route.
    if len(guarded) == input_batch.num_reqs:
        return dense("reasoning_eos_all")

    sparse_draft_logits = speculator.get_sparse_draft_logits()
    if sparse_draft_logits is None:
        return dense("no_sparse_draft")
    draft_topk_ids, draft_topk_logits = sparse_draft_logits
    idx = input_batch.idx_mapping_np
    states = rejection_sampler.sampler.sampling_states
    window = rejection_sampler.compact_window
    if window < _TARGET_TOP_K:
        return dense("compact_window_too_small")
    wide_probe = idx.size > 1 and getattr(states, "vocab_size", 0) >= 32768
    scaled = states.temperature.np[idx] != np.float32(1.0)
    apply_scaling = np.any(scaled)
    probe_k = window if wide_probe else _TARGET_TOP_K + 1
    fallback = None
    exact_window = hasattr(model, "get_topk_tokens_and_logits_with_fallback")
    if exact_window:
        # A short tie at rank 20 can otherwise send every draft row to
        # dense sampling. Keep the same top-20 cut and check the new tail.
        if idx.size == 1 and apply_scaling:
            probe_k = _SCALED_SINGLE_PROBE
        target_topk_ids, target_topk_logits, fallback = (
            model.get_topk_tokens_and_logits_with_fallback(
                sample_hidden_states, probe_k
            )
        )
    else:
        target_topk_ids, target_topk_logits = model.get_topk_tokens_and_logits(
            sample_hidden_states, probe_k
        )
    if apply_scaling:
        # Use the dense FP32 temperature operation. It may merge adjacent
        # scores, so a boundary tie at non-unit temperature still needs a
        # full-vocabulary reference when it reaches the end of the probe.
        target_topk_logits = torch.empty_like(
            target_topk_logits, dtype=torch.float32
        ).copy_(target_topk_logits)
        states.apply_temperature(
            target_topk_logits, input_batch.expanded_idx_mapping, idx
        )
    if apply_scaling or not exact_window:
        target_topk_logits, target_topk_ids = sort_topk_with_vocab_ties(
            target_topk_logits.float(),
            target_topk_ids,
            vocab_size=states.vocab_size,
            descending=True,
        )
    check_cutoff: bool | np.ndarray = not exact_window
    if exact_window and apply_scaling:
        check_cutoff = np.repeat(scaled, np.diff(input_batch.cu_num_logits_np))
    reference_rows = (
        _compact_target_reference_rows_gpu(target_topk_logits, check_cutoff)
        if wide_probe
        else _compact_target_reference_rows(target_topk_logits, check_cutoff)
    )
    reference_reqs = np.flatnonzero(
        np.logical_or.reduceat(reference_rows, input_batch.cu_num_logits_np[:-1])
    )
    if guarded:
        reference_reqs = np.union1d(reference_reqs, list(guarded))
    reference_logits = None
    packed_metadata = None
    if reference_reqs.size:
        logger.info_once(
            "DFlash2 target cutoff requires full-vocabulary reference sampling."
        )
        if fallback is None:
            return dense("reference_unavailable")
        if reference_reqs.size == idx.size:
            return dense("reference_all", DFlash2LogitsFallback(fallback()))
        # On SM70 the shared target probe selects the same requests on all
        # ranks. Guarded rows come from rank-local state, so only they force
        # a whole-batch gather; with none, keep the packed row gather.
        if not guarded and isinstance(fallback, CachedLogitsFallback):
            packed_metadata = _pack_reference_requests(input_batch, reference_reqs)
            reference_logits = fallback.gather_rows(packed_metadata[0])
        else:
            reference_logits = fallback()
        if reference_logits is None:
            return dense("reference_logits_unavailable", DFlash2LogitsFallback(None))
    if not wide_probe:
        target_topk_ids = target_topk_ids[:, :_TARGET_TOP_K]
        target_topk_logits = target_topk_logits[:, :_TARGET_TOP_K]
    num_rows = target_topk_ids.shape[0]
    if input_batch.num_tokens == num_rows:
        # Uniform decode logits_indices spans the entire real query.
        # Keep views instead of launching two identity gather kernels.
        draft_sampled = input_batch.input_ids[:num_rows]
        pos = input_batch.positions[:num_rows]
    else:
        draft_sampled = input_batch.input_ids[input_batch.logits_indices]
        pos = input_batch.positions[input_batch.logits_indices]
    sampled, num_sampled = dflash2_sparse_topk_rejection_sample(
        target_topk_ids,
        target_topk_logits,
        draft_topk_ids,
        draft_topk_logits,
        draft_sampled,
        input_batch.cu_num_logits,
        pos,
        input_batch.idx_mapping,
        rejection_sampler.sampler.sampling_states.temperature.gpu,
        rejection_sampler.sampler.sampling_states.top_p.gpu,
        rejection_sampler.sampler.sampling_states.seeds.gpu,
        rejection_sampler.num_speculative_steps,
        use_fp64=rejection_sampler.sampler.use_fp64_gumbel,
        target_top_k=_TARGET_TOP_K,
    )
    if reference_logits is not None:
        reqs, dense_sampled, dense_num_sampled = _sample_reference_requests(
            reference_logits,
            reference_reqs,
            input_batch,
            rejection_sampler,
            speculator.draft_logits,
            packed_metadata=packed_metadata,
        )
        sampled.index_copy_(0, reqs, dense_sampled)
        num_sampled.index_copy_(0, reqs, dense_num_sampled)
    if envs.VLLM_SPEC_DUMP_ALIGNMENT:
        _maybe_dump_selector_alignment(
            speculator=speculator,
            rejection_sampler=rejection_sampler,
            input_batch=input_batch,
            target_topk_ids=target_topk_ids,
            target_topk_logits=target_topk_logits,
            draft_topk_ids=draft_topk_ids,
            draft_topk_logits=draft_topk_logits,
            draft_sampled=draft_sampled,
            pos=pos,
            sampled=sampled,
            num_sampled=num_sampled,
        )
    logger.info_once("Using SM70 DFlash2 compact target top-k rejection sampling.")
    logger.debug(
        "SM70 DFlash2 sparse target route=compact requests=%d "
        "reference_requests=%d guarded=%d",
        input_batch.num_reqs,
        reference_reqs.size,
        len(guarded),
    )
    return SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
    )
