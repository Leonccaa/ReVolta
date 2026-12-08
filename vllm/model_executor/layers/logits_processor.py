# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A layer that compute logits from hidden_stats."""

import json
import os
import time
from collections.abc import Callable

import torch

from vllm import envs
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_gather,
)
from vllm.logger import init_logger
from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)


@triton.jit
def _tp_top1_pick_kernel(gathered_ptr, out_ptr, TP: tl.constexpr, TP_PAD: tl.constexpr):
    # gathered[row] = TP (value, id) float32 pairs, rank-major.
    row = tl.program_id(0)
    rank = tl.arange(0, TP_PAD)
    base = gathered_ptr + row * 2 * TP + rank * 2
    values = tl.load(base, mask=rank < TP, other=float("-inf"))
    ids = tl.load(base + 1, mask=rank < TP, other=0.0)
    best = tl.argmax(values, axis=0)
    token = tl.sum(tl.where(rank == best, ids, 0.0), axis=0)
    tl.store(out_ptr + row, token.to(tl.int64))


@triton.jit
def _score_is_nan(value):
    return (value.to(tl.uint32, bitcast=True) & 0x7FFFFFFF) > 0x7F800000


@triton.jit
def _matches_cutoff(value, cutoff):
    return (value == cutoff) | (_score_is_nan(value) & _score_is_nan(cutoff))


@triton.jit
def _repair_cutoff_ties(
    scores,
    top_values,
    top_indices,
    out_values,
    out_ids,
    stride_row,
    stride_col,
    width: tl.constexpr,
    block_width: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, block_width)
    cutoff = tl.load(top_values + row * width + width - 1)
    value = tl.load(top_values + row * width + col, col < width, 0)
    token = tl.load(top_indices + row * width + col, col < width, 0).to(tl.int32)
    tied = (col < width) & _matches_cutoff(value, cutoff)
    rank = tl.cumsum(tied.to(tl.int32)) - 1
    budget = tl.sum(tied.to(tl.int32))

    # The largest returned tie ID bounds the search. Scan in increasing ID
    # order and stop once we have the first budget matches.
    base = scores + row * stride_row
    ids_row = out_ids + row * width
    end = tl.max(tl.where(tied, token, 0)) + 1
    found = 0
    start = 0
    while found < budget:
        ids = start + tl.arange(0, block)
        valid = ids < end
        values = tl.load(base + ids * stride_col, valid, 0)
        matches = valid & _matches_cutoff(values, cutoff)
        count = tl.sum(matches.to(tl.int32))
        if count > 0:
            slots = found + tl.cumsum(matches.to(tl.int32)) - 1
            tl.store(ids_row + slots, ids.to(tl.int64), matches & (slots < budget))
        found += count
        start += block

    # Use the ID output as scratch for the ordered ties. The CTA must finish
    # writing the scratch before reading it, and reading it before overwriting it.
    tl.debug_barrier()
    replacement = tl.load(ids_row + rank, tied, 0).to(tl.int32)
    tl.debug_barrier()
    token = tl.where(tied, replacement, token)

    # Sort only the repaired window. Read the original scores for output so
    # signed zeros and NaN payloads survive key construction.
    value = tl.load(base + token * stride_col, col < width, 0)
    bits = tl.where(value == 0, 0, value.to(tl.uint32, bitcast=True))
    ordered = bits ^ tl.where(bits >= 0x80000000, 0xFFFFFFFF, 0x80000000)
    ordered = tl.where(_score_is_nan(value), 0xFFFFFFFF, ordered)
    key = (ordered.to(tl.uint64) << 32) | (0xFFFFFFFF - token.to(tl.uint64))
    key = tl.sort(tl.where(col < width, key, 0), descending=True)
    token = (0xFFFFFFFF - (key & 0xFFFFFFFF)).to(tl.int32)
    value = tl.load(base + token * stride_col, col < width, 0)
    tl.store(out_values + row * width + col, value, col < width)
    tl.store(ids_row + col, token.to(tl.int64), col < width)


def _select_local_topk(
    scores: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    values, positions = scores.topk(k, dim=-1)
    out_values = torch.empty_like(values)
    out_ids = torch.empty_like(positions)
    _repair_cutoff_ties[(scores.shape[0],)](
        scores,
        values,
        positions,
        out_values,
        out_ids,
        *scores.stride(),
        k,
        triton.next_power_of_2(k),
        # Eight warps load 32 FP32 scores per lane in a coalesced tile.
        8192,
        num_warps=8,
    )
    return out_values, out_ids


def select_topk_by_score_and_id(
    scores: torch.Tensor, k: int, ids: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select FP32 scores descending, breaking ties by ascending vocabulary ID."""
    if ids is None and (scores.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"):
        return _select_local_topk(scores, k)

    if ids is not None and (
        scores.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"
    ):
        values = torch.empty(
            (scores.shape[0], k), dtype=scores.dtype, device=scores.device
        )
        tokens = torch.empty((scores.shape[0], k), dtype=ids.dtype, device=ids.device)
        _merge_topk_score_id_kernel[(scores.shape[0],)](
            scores,
            ids,
            values,
            tokens,
            *scores.stride(),
            *ids.stride(),
            scores.shape[1],
            k,
            triton.next_power_of_2(scores.shape[1]),
            triton.next_power_of_2(k),
        )
        return values, tokens

    return _select_topk_score_id_keys(scores, k, ids)


@triton.jit
def _merge_topk_score_id_kernel(
    scores,
    ids,
    out_values,
    out_ids,
    score_row_stride,
    score_col_stride,
    id_row_stride,
    id_col_stride,
    width: tl.constexpr,
    k: tl.constexpr,
    block: tl.constexpr,
    out_block: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    value = tl.load(
        scores + row * score_row_stride + col * score_col_stride, col < width, 0
    )
    token = tl.load(ids + row * id_row_stride + col * id_col_stride, col < width, 0).to(
        tl.uint32
    )
    bits = tl.where(value == 0, 0, value.to(tl.uint32, bitcast=True))
    ordered = bits ^ tl.where(bits >= 0x80000000, 0xFFFFFFFF, 0x80000000)
    ordered = tl.where(_score_is_nan(value), 0xFFFFFFFF, ordered)
    keys = (ordered.to(tl.uint64) << 32) | (0xFFFFFFFF - token.to(tl.uint64))
    sorted_keys = tl.sort(tl.where(col < width, keys, 0), descending=True)
    out_col = tl.arange(0, out_block)
    selected = tl.gather(sorted_keys, out_col, axis=0)
    # Recover the source position so the original FP32 bits are preserved.
    positions = tl.max(
        tl.where(
            (keys[:, None] == selected[None, :]) & (col[:, None] < width),
            col[:, None],
            0,
        ),
        axis=0,
    )
    selected_value = tl.gather(value, positions, axis=0)
    selected_id = (0xFFFFFFFF - (selected & 0xFFFFFFFF)).to(tl.int64)
    tl.store(out_values + row * k + out_col, selected_value, out_col < k)
    tl.store(out_ids + row * k + out_col, selected_id, out_col < k)


def _select_topk_score_id_keys(
    scores: torch.Tensor, k: int, ids: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    # Flip the lower bits of negative floats to get signed integer order.
    # Normalize signed zeros only in the key. NaNs retain torch.topk priority.
    bits = scores.view(torch.int32)
    bits = bits.masked_fill(bits == -0x80000000, 0)
    ordered = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    ordered.masked_fill_(scores.isnan(), 0x7FFFFFFF)
    # Within a shard column order is global ID order. Across shards the IDs
    # must be used explicitly because the input already contains a shortlist.
    tie_ids = (
        torch.arange(scores.shape[-1], device=scores.device) if ids is None else ids
    )
    keys = (ordered.to(torch.int64) << 32) | (0xFFFFFFFF - tie_ids)
    positions = keys.topk(k, dim=-1).indices
    selected_scores = scores.gather(-1, positions)
    selected_ids = positions if ids is None else ids.gather(-1, positions)
    return selected_scores, selected_ids


def _ddtree_worker_profile_enabled() -> bool:
    return os.getenv("VLLM_DFLASH_DDTREE_WORKER_PROFILE", "0") == "1"


def _cuda_profile_enabled(tensor: torch.Tensor) -> bool:
    return (
        _ddtree_worker_profile_enabled()
        and torch.cuda.is_available()
        and tensor.is_cuda
    )


def _cuda_sync_breakdown_ms(tensor: torch.Tensor) -> tuple[float, float]:
    t0 = time.perf_counter()
    torch.cuda.current_stream(tensor.device).synchronize()
    current_stream_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    torch.accelerator.synchronize(tensor.device)
    device_extra_ms = (time.perf_counter() - t0) * 1000.0
    return current_stream_ms, device_extra_ms


def _cuda_stage_start(enabled: bool) -> torch.cuda.Event | None:
    if not enabled:
        return None
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


def _cuda_stage_ms(
    enabled: bool,
    start_event: torch.cuda.Event | None,
) -> float:
    if not enabled or start_event is None:
        return 0.0
    end_event = torch.cuda.Event(enable_timing=True)
    end_event.record()
    end_event.synchronize()
    return start_event.elapsed_time(end_event)


def _parse_step_filter(raw: str | None) -> set[int] | None:
    if raw is None:
        return None
    steps: set[int] = set()
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            start_text, end_text = item.split("-", 1)
            start = int(start_text)
            end = int(end_text)
            if start < 0 or end < start:
                raise ValueError(f"invalid top-token margin step range: {item}")
            steps.update(range(start, end + 1))
            continue
        step = int(item)
        if step < 0:
            raise ValueError(f"invalid top-token margin step: {item}")
        steps.add(step)
    return steps


def _parse_token_probe(raw: str | None) -> list[int]:
    if raw is None:
        return []
    token_ids: list[int] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        token_id = int(item)
        if token_id < 0:
            raise ValueError(f"invalid top-token margin probe token: {item}")
        token_ids.append(token_id)
    return token_ids


def _top_token_margin_dump_step(module: torch.nn.Module) -> int | None:
    out_dir = envs.VLLM_SM70_DUMP_TOP_TOKEN_MARGIN_DIR
    if not out_dir:
        return None
    enable_file = envs.VLLM_SM70_DUMP_TOP_TOKEN_MARGIN_ENABLE_FILE
    if enable_file and not os.path.exists(enable_file):
        return None
    step = int(getattr(module, "_sm70_top_token_margin_step", 0))
    module._sm70_top_token_margin_step = step + 1
    steps = _parse_step_filter(envs.VLLM_SM70_DUMP_TOP_TOKEN_MARGIN_STEPS)
    if steps is not None and step not in steps:
        return None
    reports = int(getattr(module, "_sm70_top_token_margin_reports", 0))
    max_reports = envs.VLLM_SM70_DUMP_TOP_TOKEN_MARGIN_MAX_REPORTS
    if max_reports > 0 and reports >= max_reports:
        return None
    module._sm70_top_token_margin_reports = reports + 1
    return step


def _write_top_token_margin_record(record: dict[str, object]) -> None:
    out_dir = envs.VLLM_SM70_DUMP_TOP_TOKEN_MARGIN_DIR
    if not out_dir:
        return
    os.makedirs(out_dir, exist_ok=True)
    device = (
        torch.accelerator.current_device_index() if torch.cuda.is_available() else "cpu"
    )
    path = os.path.join(
        out_dir,
        f"top_token_margin_pid{os.getpid()}_cuda{device}.jsonl",
    )
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


def _cuda_graph_capture_active() -> bool:
    if not torch.cuda.is_available():
        return False
    is_capturing = getattr(torch.cuda, "is_current_stream_capturing", None)
    if is_capturing is None:
        return False
    try:
        return bool(is_capturing())
    except RuntimeError:
        return False


def _maybe_sync_top1_all_gather(
    module: torch.nn.Module, local_pair: torch.Tensor
) -> None:
    raw_steps = envs.VLLM_SM70_SYNC_TOP1_ALLGATHER_STEPS
    if not raw_steps or not local_pair.is_cuda:
        return
    if torch.compiler.is_compiling() or _cuda_graph_capture_active():
        return

    step = int(getattr(module, "_sm70_top1_allgather_sync_step", 0)) + 1
    module._sm70_top1_allgather_sync_step = step
    target_steps = _parse_step_filter(raw_steps)
    if target_steps is not None and step not in target_steps:
        return

    mode = envs.VLLM_SM70_SYNC_TOP1_ALLGATHER_MODE.strip().lower()
    if mode == "d2h":
        _ = local_pair.detach().cpu()
    elif mode == "device":
        torch.accelerator.synchronize(local_pair.device)
    else:
        torch.cuda.current_stream(local_pair.device).synchronize()


class CachedLogitsFallback:
    """Retained TP-local projection, gathered whole or by rows on demand."""

    def __init__(self, processor: "LogitsProcessor", logits: torch.Tensor):
        self.processor = processor
        self.logits = logits

    def __call__(self) -> torch.Tensor | None:
        return self.processor._gather_cached_logits(self.logits)

    def gather_rows(self, rows: torch.Tensor) -> torch.Tensor | None:
        return self.processor._gather_cached_logits(self.logits.index_select(0, rows))


@PluggableLayer.register("logits_processor")
# --8<-- [start:logits_processor]
class LogitsProcessor(PluggableLayer):
    """Process logits and apply logits processors from sampling metadata.

    This layer does the following:
    1. Gather logits from model hidden_states.
    2. Scale logits if needed.
    3. Apply logits processors (if any).
    """

    # --8<-- [end:logits_processor]

    def __init__(
        self,
        vocab_size: int,
        org_vocab_size: int | None = None,
        scale: float = 1.0,
        logits_as_input: bool = False,
        soft_cap: float | None = None,
    ) -> None:
        """
        Args:
            scale: A scaling factor to apply to the logits.
        """
        super().__init__()
        self.scale = scale
        self.vocab_size = vocab_size
        # Whether the input is logits (default is hidden states).
        self.logits_as_input = logits_as_input
        # original vocabulary size (without LoRA).
        self.org_vocab_size = org_vocab_size or vocab_size
        # Soft cap the logits. Used in Gemma 2.
        self.soft_cap = soft_cap
        # Whether to use gather or all-gather to gather the logits.
        self.use_all_gather = current_platform.use_all_gather()

    def forward(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        embedding_bias: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if self.logits_as_input:
            logits = hidden_states
        else:
            # Get the logits for the next tokens.
            logits = self._get_logits(hidden_states, lm_head, embedding_bias)
        return self._apply_logits_transforms(logits)

    def _apply_logits_transforms(
        self, logits: torch.Tensor | None
    ) -> torch.Tensor | None:
        if logits is not None:
            if self.soft_cap is not None:
                logits = logits / self.soft_cap
                logits = torch.tanh(logits)
                logits = logits * self.soft_cap

            if self.scale != 1.0:
                logits *= self.scale
        return logits

    def _gather_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """gather/all-gather the logits tensor across model parallel group."""
        if self.use_all_gather:
            # Gather is not supported for some devices such as TPUs.
            # Use all-gather instead.
            # NOTE(woosuk): Here, the outputs of every device should not be None
            # because XLA requires strict SPMD among all devices. Every device
            # should execute the same operations after gathering the logits.
            logits = tensor_model_parallel_all_gather(logits)
        else:
            # None may be returned for rank > 0
            logits = tensor_model_parallel_gather(logits)
        return logits

    def _get_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        embedding_bias: torch.Tensor | None,
    ) -> torch.Tensor | None:
        profile_enabled = _cuda_profile_enabled(hidden_states)
        pre_stream_sync_ms = 0.0
        pre_device_extra_sync_ms = 0.0
        if profile_enabled:
            pre_stream_sync_ms, pre_device_extra_sync_ms = _cuda_sync_breakdown_ms(
                hidden_states
            )
        pre_sync_ms = pre_stream_sync_ms + pre_device_extra_sync_ms

        # Get the logits for the next tokens.
        stage_start = _cuda_stage_start(profile_enabled)
        logits = lm_head.quant_method.apply(lm_head, hidden_states, bias=embedding_bias)
        local_lm_head_ms = _cuda_stage_ms(profile_enabled, stage_start)

        # Gather logits for TP
        stage_start = _cuda_stage_start(profile_enabled)
        logits = self._gather_logits(logits)
        gather_logits_ms = _cuda_stage_ms(profile_enabled, stage_start)

        # Remove paddings in vocab (if any).
        stage_start = _cuda_stage_start(profile_enabled)
        if logits is not None:
            logits = logits[..., : self.org_vocab_size]
        trim_vocab_ms = _cuda_stage_ms(profile_enabled, stage_start)
        if profile_enabled:
            logger.info(
                "DFLASH_DDTREE_WORKER_PROFILE full_logits_split "
                "pre_sync_ms=%.3f local_lm_head_ms=%.3f "
                "gather_logits_ms=%.3f trim_vocab_ms=%.3f rows=%d "
                "local_vocab=%d output_vocab=%d use_all_gather=%s "
                "pre_stream_sync_ms=%.3f pre_device_extra_sync_ms=%.3f",
                pre_sync_ms,
                local_lm_head_ms,
                gather_logits_ms,
                trim_vocab_ms,
                int(hidden_states.shape[0]),
                int(lm_head.num_embeddings_per_partition),
                int(logits.shape[-1]) if logits is not None else -1,
                self.use_all_gather,
                pre_stream_sync_ms,
                pre_device_extra_sync_ms,
            )
        return logits

    def get_local_top1(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        embedding_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return this shard's maximum values and global vocabulary indices."""
        local_top1 = lm_head.maybe_get_sm70_lm_head_top1(hidden_states, embedding_bias)
        if local_top1 is None:
            logits = lm_head.quant_method.apply(
                lm_head, hidden_states, bias=embedding_bias
            )
            if self.soft_cap is not None:
                logits = torch.tanh(logits / self.soft_cap) * self.soft_cap
            if self.scale != 1.0:
                logits = logits * self.scale

            # Mask out padding entries beyond org_vocab_size on this shard.
            num_pad = lm_head.shard_indices.num_org_vocab_padding
            if num_pad > 0:
                logits[..., -num_pad:] = -float("inf")

            local_max_vals, local_max_indices = logits.max(dim=-1)

            # Convert shard-local indices to global vocab indices.
            vocab_start = lm_head.shard_indices.org_vocab_start_index
            global_indices = local_max_indices + vocab_start
        else:
            local_max_vals, global_indices = local_top1

        return local_max_vals, global_indices

    def _get_local_top1_pair(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        embedding_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        pair_getter = getattr(lm_head, "maybe_get_sm70_lm_head_top1_pair", None)
        if pair_getter is not None and self.soft_cap is None and self.scale == 1.0:
            pair = pair_getter(hidden_states, embedding_bias)
            if pair is not None:
                return pair
        rows = hidden_states.shape[0]
        local_top1 = None
        if (
            self.soft_cap is None
            and self.scale == 1.0
            and 1 <= rows <= 128
            and hidden_states.dtype == torch.float16
            and lm_head.weight.dtype == torch.float16
            and hidden_states.is_cuda
            and current_platform.is_device_capability(70)
            and hasattr(torch.ops._C, "qwen38_mtp_local_top1_sm70_out")
        ):
            local_top1 = lm_head.maybe_get_sm70_lm_head_top1(
                hidden_states, embedding_bias
            )
            if local_top1 is None:
                # Without a fused head top-1, one segmented top-1 pass over
                # the local logits writes the pairs (as the MTP draft head).
                logits = lm_head.quant_method.apply(
                    lm_head, hidden_states, bias=embedding_bias
                )
                shard = lm_head.shard_indices
                if logits.dtype == torch.float16:
                    valid = shard.num_org_elements
                    pairs = logits.new_empty((rows, 2), dtype=torch.float32)
                    partial = logits.new_empty(
                        (rows, (valid + 511) // 512, 2), dtype=torch.float32
                    )
                    torch.ops._C.qwen38_mtp_local_top1_sm70_out(
                        pairs, partial, logits, valid, shard.org_vocab_start_index
                    )
                    return pairs
                # An FP32 projection (DFlash2 fp32_logits) keeps its precision:
                # the segmented kernel reads FP16 logits only.
                if shard.num_org_vocab_padding > 0:
                    logits[..., -shard.num_org_vocab_padding :] = -float("inf")
                values, indices = logits.max(dim=-1)
                local_top1 = (values, indices + shard.org_vocab_start_index)
        if local_top1 is None:
            local_top1 = self.get_local_top1(lm_head, hidden_states, embedding_bias)
        values, indices = local_top1
        # Use float32 to avoid bf16 precision loss on vocabulary indices.
        return torch.stack([values.float(), indices.float()], dim=-1)

    def _maybe_sm70_top1x(self, local_pair: torch.Tensor) -> torch.Tensor | None:
        """Two-hop NVLink top-1 exchange when kernel_config.sm70_top1x is set."""
        from vllm.distributed.device_communicators.sm70_hc_ll import get_tp_hc_ll

        ll = get_tp_hc_ll()
        runtime = ll.hcx if ll is not None else None
        if (
            runtime is None
            or not runtime.top1_enabled
            or not 1 <= local_pair.shape[0] <= 64
            or torch.compiler.is_compiling()
        ):
            return None
        logger.info_once("SM70 two-hop top1 exchange enabled.")
        return runtime.top1(local_pair)

    def get_top_tokens(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        embedding_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Vocab-parallel argmax gathering only (value, index) pairs."""
        if self.scale <= 0.0 and self.scale != 1.0:
            raise ValueError(
                "The local argmax reduction optimization is not supported for "
                "non-positive logit scaling factors."
            )
        tp_size = get_tensor_model_parallel_world_size()
        if tp_size == 1:
            _, global_indices = self.get_local_top1(
                lm_head, hidden_states, embedding_bias
            )
            self._maybe_dump_top_token_margin(
                lm_head, hidden_states, embedding_bias, global_indices
            )
            return global_indices

        # All-gather (value, index) pairs, then reduce to global argmax.
        local_pair = self._get_local_top1_pair(lm_head, hidden_states, embedding_bias)
        exchanged = self._maybe_sm70_top1x(local_pair)
        if exchanged is not None:
            self._maybe_dump_top_token_margin(
                lm_head, hidden_states, embedding_bias, exchanged
            )
            return exchanged
        _maybe_sync_top1_all_gather(self, local_pair)
        custom_top_tokens = self._maybe_custom_top1_argmax(local_pair)
        if custom_top_tokens is not None:
            self._maybe_dump_top_token_margin(
                lm_head, hidden_states, embedding_bias, custom_top_tokens
            )
            return custom_top_tokens

        # [batch, 2] -> [batch, 2 * tp_size]
        gathered = tensor_model_parallel_all_gather(local_pair, dim=-1)
        if gathered.is_cuda:
            rows = hidden_states.shape[0]
            top_tokens = gathered.new_empty((rows,), dtype=torch.int64)
            _tp_top1_pick_kernel[(rows,)](
                gathered,
                top_tokens,
                TP=tp_size,
                TP_PAD=triton.next_power_of_2(tp_size),
            )
            self._maybe_dump_top_token_margin(
                lm_head, hidden_states, embedding_bias, top_tokens
            )
            return top_tokens
        # [batch, tp_size, 2] where [:, :, 0]=values, [:, :, 1]=indices
        gathered = gathered.view(hidden_states.shape[0], tp_size, 2)
        max_rank_idx = gathered[:, :, 0].argmax(dim=-1, keepdim=True)
        top_tokens = gathered[:, :, 1].gather(dim=-1, index=max_rank_idx)
        top_tokens = top_tokens.squeeze(-1).to(torch.int64)
        self._maybe_dump_top_token_margin(
            lm_head, hidden_states, embedding_bias, top_tokens
        )
        return top_tokens

    def get_topk_tokens_and_logprobs(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        top_k: int,
        embedding_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vocab-parallel top-k with exact global logprobs.

        This keeps DDTree candidate extraction on the compact TP path: each
        rank computes local top-k and a local logsumexp, then gathers only
        ``top_k`` pairs plus one normalizer scalar per row.
        """
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if self.scale <= 0.0 and self.scale != 1.0:
            raise ValueError(
                "The local top-k reduction optimization is not supported for "
                "non-positive logit scaling factors."
            )

        profile_enabled = _cuda_profile_enabled(hidden_states)
        pre_stream_sync_ms = 0.0
        pre_device_extra_sync_ms = 0.0
        if profile_enabled:
            pre_stream_sync_ms, pre_device_extra_sync_ms = _cuda_sync_breakdown_ms(
                hidden_states
            )
        pre_sync_ms = pre_stream_sync_ms + pre_device_extra_sync_ms
        stage_start = _cuda_stage_start(profile_enabled)
        logits = lm_head.quant_method.apply(lm_head, hidden_states, bias=embedding_bias)
        local_lm_head_ms = _cuda_stage_ms(profile_enabled, stage_start)

        stage_start = _cuda_stage_start(profile_enabled)
        if self.soft_cap is not None:
            logits = torch.tanh(logits / self.soft_cap) * self.soft_cap
        if self.scale != 1.0:
            logits = logits * self.scale

        # Mask out padding entries beyond org_vocab_size on this shard.
        num_pad = lm_head.shard_indices.num_org_vocab_padding
        if num_pad > 0:
            logits[..., -num_pad:] = -float("inf")

        logits_float = logits.float()
        postprocess_ms = _cuda_stage_ms(profile_enabled, stage_start)
        local_k = min(top_k, logits_float.shape[-1])
        stage_start = _cuda_stage_start(profile_enabled)
        local_vals, local_indices = torch.topk(
            logits_float,
            k=local_k,
            dim=-1,
        )
        local_topk_ms = _cuda_stage_ms(profile_enabled, stage_start)
        stage_start = _cuda_stage_start(profile_enabled)
        vocab_start = lm_head.shard_indices.org_vocab_start_index
        local_global_indices = local_indices + vocab_start
        local_indices_ms = _cuda_stage_ms(profile_enabled, stage_start)
        stage_start = _cuda_stage_start(profile_enabled)
        local_log_z = torch.logsumexp(logits_float, dim=-1, keepdim=True)
        local_logsumexp_ms = _cuda_stage_ms(profile_enabled, stage_start)

        tp_size = get_tensor_model_parallel_world_size()
        gather_vals_ms = 0.0
        gather_indices_ms = 0.0
        gather_logz_ms = 0.0
        global_logz_ms = 0.0
        merge_topk_ms = 0.0
        if tp_size > 1:
            stage_start = _cuda_stage_start(profile_enabled)
            gathered_vals = tensor_model_parallel_all_gather(local_vals, dim=-1)
            gather_vals_ms = _cuda_stage_ms(profile_enabled, stage_start)
            stage_start = _cuda_stage_start(profile_enabled)
            gathered_indices = tensor_model_parallel_all_gather(
                local_global_indices, dim=-1
            )
            gather_indices_ms = _cuda_stage_ms(profile_enabled, stage_start)
            stage_start = _cuda_stage_start(profile_enabled)
            gathered_log_z = tensor_model_parallel_all_gather(local_log_z, dim=-1)
            gather_logz_ms = _cuda_stage_ms(profile_enabled, stage_start)
            stage_start = _cuda_stage_start(profile_enabled)
            global_log_z = torch.logsumexp(
                gathered_log_z.float(),
                dim=-1,
                keepdim=True,
            )
            global_logz_ms = _cuda_stage_ms(profile_enabled, stage_start)
            effective_k = min(top_k, gathered_vals.shape[-1])
            stage_start = _cuda_stage_start(profile_enabled)
            top_vals, top_positions = torch.topk(
                gathered_vals.float(),
                k=effective_k,
                dim=-1,
            )
            top_indices = gathered_indices.gather(-1, top_positions)
            merge_topk_ms = _cuda_stage_ms(profile_enabled, stage_start)
        else:
            global_log_z = local_log_z
            top_vals = local_vals
            top_indices = local_global_indices

        stage_start = _cuda_stage_start(profile_enabled)
        top_logprobs = top_vals.float() - global_log_z
        logprob_ms = _cuda_stage_ms(profile_enabled, stage_start)
        if profile_enabled:
            logger.info(
                "DFLASH_DDTREE_WORKER_PROFILE compact_topk_split "
                "pre_sync_ms=%.3f local_lm_head_ms=%.3f "
                "postprocess_ms=%.3f local_topk_ms=%.3f "
                "local_indices_ms=%.3f local_logsumexp_ms=%.3f "
                "gather_vals_ms=%.3f gather_indices_ms=%.3f "
                "gather_logz_ms=%.3f global_logz_ms=%.3f "
                "merge_topk_ms=%.3f logprob_ms=%.3f rows=%d "
                "local_vocab=%d top_k=%d local_k=%d tp_size=%d "
                "pre_stream_sync_ms=%.3f pre_device_extra_sync_ms=%.3f",
                pre_sync_ms,
                local_lm_head_ms,
                postprocess_ms,
                local_topk_ms,
                local_indices_ms,
                local_logsumexp_ms,
                gather_vals_ms,
                gather_indices_ms,
                gather_logz_ms,
                global_logz_ms,
                merge_topk_ms,
                logprob_ms,
                int(hidden_states.shape[0]),
                int(logits_float.shape[-1]),
                top_k,
                local_k,
                tp_size,
                pre_stream_sync_ms,
                pre_device_extra_sync_ms,
            )
        return top_indices.to(torch.int64), top_logprobs

    def get_topk_tokens_and_logits(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        top_k: int,
        embedding_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ids, values, _ = self._get_topk_tokens_and_logits(
            lm_head, hidden_states, top_k, embedding_bias, retain_local_logits=False
        )
        return ids, values

    def get_topk_tokens_and_logits_with_fallback(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        top_k: int,
        embedding_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[], torch.Tensor | None] | None]:
        """Select an exact target window and retain the local projection.

        The callback gathers and transforms the local logits on demand.
        """
        return self._get_topk_tokens_and_logits(
            lm_head, hidden_states, top_k, embedding_bias, retain_local_logits=True
        )

    def _gather_cached_logits(self, local_logits: torch.Tensor) -> torch.Tensor | None:
        logits = self._gather_logits(local_logits)
        if logits is not None:
            logits = logits[..., : self.org_vocab_size]
        return self._apply_logits_transforms(logits)

    def _get_topk_tokens_and_logits(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        top_k: int,
        embedding_bias: torch.Tensor | None,
        *,
        retain_local_logits: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[], torch.Tensor | None] | None]:
        """Vocab-parallel global top-k logits without gathering full vocab."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if self.scale <= 0.0 and self.scale != 1.0:
            raise ValueError(
                "The local top-k reduction optimization is not supported for "
                "non-positive logit scaling factors."
            )

        profile_enabled = _cuda_profile_enabled(hidden_states)
        pre_stream_sync_ms = 0.0
        pre_device_extra_sync_ms = 0.0
        if profile_enabled:
            pre_stream_sync_ms, pre_device_extra_sync_ms = _cuda_sync_breakdown_ms(
                hidden_states
            )
        pre_sync_ms = pre_stream_sync_ms + pre_device_extra_sync_ms

        stage_start = _cuda_stage_start(profile_enabled)
        local_logits = None
        # The QPN8 draft selector searches approximate support and cannot
        # establish the exact target window, even when it returns Top21.
        local_candidates = (
            None
            if retain_local_logits
            else lm_head.maybe_get_sm70_dflash2_top20(
                hidden_states, top_k, embedding_bias
            )
        )
        if local_candidates is None:
            logits = lm_head.quant_method.apply(
                lm_head, hidden_states, bias=embedding_bias
            )
            if retain_local_logits:
                local_logits = logits
            local_lm_head_ms = _cuda_stage_ms(profile_enabled, stage_start)

            stage_start = _cuda_stage_start(profile_enabled)
            if self.soft_cap is not None:
                logits = torch.tanh(logits / self.soft_cap) * self.soft_cap
            if self.scale != 1.0:
                logits = logits * self.scale

            num_pad = lm_head.shard_indices.num_org_vocab_padding
            if num_pad > 0:
                if logits is local_logits:
                    logits = logits.clone()
                logits[..., -num_pad:] = -float("inf")

            logits_float = logits.float()
            postprocess_ms = _cuda_stage_ms(profile_enabled, stage_start)

            local_k = min(top_k, logits_float.shape[-1])
            stage_start = _cuda_stage_start(profile_enabled)
            if retain_local_logits:
                local_vals, local_indices = select_topk_by_score_and_id(
                    logits_float, local_k
                )
            else:
                local_vals, local_indices = torch.topk(logits_float, k=local_k, dim=-1)
            local_topk_ms = _cuda_stage_ms(profile_enabled, stage_start)

            stage_start = _cuda_stage_start(profile_enabled)
            vocab_start = lm_head.shard_indices.org_vocab_start_index
            local_global_indices = local_indices + vocab_start
            local_indices_ms = _cuda_stage_ms(profile_enabled, stage_start)
            local_vocab_size = int(logits_float.shape[-1])
        else:
            local_vals, local_global_indices = local_candidates
            local_lm_head_ms = _cuda_stage_ms(profile_enabled, stage_start)
            stage_start = _cuda_stage_start(profile_enabled)
            # Positive scale and tanh soft-capping are monotonic, so applying
            # them after the exact local top-k preserves the dense ordering.
            if self.soft_cap is not None:
                local_vals = torch.tanh(local_vals / self.soft_cap) * self.soft_cap
            if self.scale != 1.0:
                local_vals = local_vals * self.scale
            local_vals = local_vals.float()
            postprocess_ms = _cuda_stage_ms(profile_enabled, stage_start)
            local_k = int(local_vals.shape[-1])
            local_topk_ms = 0.0
            local_indices_ms = 0.0
            local_vocab_size = int(lm_head.weight.shape[0])

        tp_size = get_tensor_model_parallel_world_size()
        gather_vals_ms = 0.0
        gather_indices_ms = 0.0
        merge_topk_ms = 0.0
        if tp_size > 1:
            stage_start = _cuda_stage_start(profile_enabled)
            gathered_vals = tensor_model_parallel_all_gather(local_vals, dim=-1)
            gather_vals_ms = _cuda_stage_ms(profile_enabled, stage_start)

            stage_start = _cuda_stage_start(profile_enabled)
            gathered_indices = tensor_model_parallel_all_gather(
                local_global_indices,
                dim=-1,
            )
            gather_indices_ms = _cuda_stage_ms(profile_enabled, stage_start)

            effective_k = min(top_k, gathered_vals.shape[-1])
            stage_start = _cuda_stage_start(profile_enabled)
            if retain_local_logits:
                top_vals, top_indices = select_topk_by_score_and_id(
                    gathered_vals, effective_k, gathered_indices
                )
            else:
                top_vals, top_positions = torch.topk(
                    gathered_vals.float(), k=effective_k, dim=-1
                )
                top_indices = gathered_indices.gather(-1, top_positions)
            merge_topk_ms = _cuda_stage_ms(profile_enabled, stage_start)
        else:
            top_vals = local_vals
            top_indices = local_global_indices

        if profile_enabled:
            logger.info(
                "DFLASH_DDTREE_WORKER_PROFILE compact_topk_logits_split "
                "pre_sync_ms=%.3f local_lm_head_ms=%.3f "
                "postprocess_ms=%.3f local_topk_ms=%.3f "
                "local_indices_ms=%.3f gather_vals_ms=%.3f "
                "gather_indices_ms=%.3f merge_topk_ms=%.3f rows=%d "
                "local_vocab=%d top_k=%d local_k=%d tp_size=%d "
                "pre_stream_sync_ms=%.3f pre_device_extra_sync_ms=%.3f",
                pre_sync_ms,
                local_lm_head_ms,
                postprocess_ms,
                local_topk_ms,
                local_indices_ms,
                gather_vals_ms,
                gather_indices_ms,
                merge_topk_ms,
                int(hidden_states.shape[0]),
                local_vocab_size,
                top_k,
                local_k,
                tp_size,
                pre_stream_sync_ms,
                pre_device_extra_sync_ms,
            )
        fallback = None
        if local_logits is not None:
            fallback = CachedLogitsFallback(self, local_logits)
        return top_indices.to(torch.int64), top_vals.float(), fallback

    def _maybe_dump_top_token_margin(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        embedding_bias: torch.Tensor | None,
        selected_tokens: torch.Tensor,
    ) -> None:
        if torch.compiler.is_compiling():
            return
        step = _top_token_margin_dump_step(self)
        if step is None:
            return
        with torch.no_grad():
            logits = lm_head.quant_method.apply(
                lm_head, hidden_states, bias=embedding_bias
            )
            if self.soft_cap is not None:
                logits = torch.tanh(logits / self.soft_cap) * self.soft_cap
            if self.scale != 1.0:
                logits = logits * self.scale
            num_pad = lm_head.shard_indices.num_org_vocab_padding
            if num_pad > 0:
                logits[..., -num_pad:] = -float("inf")
            logits = self._gather_logits(logits)
            if logits is None:
                return
            logits = logits[..., : self.org_vocab_size]
            top_k = min(8, logits.shape[-1])
            top_vals, top_indices = torch.topk(logits, k=top_k, dim=-1)
            selected_tokens = selected_tokens.to(logits.device).view(-1, 1)
            selected_vals = logits.gather(dim=-1, index=selected_tokens).squeeze(-1)
            margins = top_vals[:, 0] - top_vals[:, 1] if top_k > 1 else top_vals[:, 0]
            probe_token_ids = _parse_token_probe(
                os.getenv("VLLM_SM70_DUMP_TOP_TOKEN_MARGIN_PROBE_TOKENS")
            )
            if probe_token_ids:
                valid_probe_token_ids = [
                    token_id
                    for token_id in probe_token_ids
                    if token_id < logits.shape[-1]
                ]
                probe_index = torch.tensor(
                    valid_probe_token_ids,
                    dtype=torch.long,
                    device=logits.device,
                )
                probe_values = (
                    logits.index_select(dim=-1, index=probe_index)
                    .detach()
                    .float()
                    .cpu()
                    .tolist()
                )
            else:
                valid_probe_token_ids = []
                probe_values = []

        top_ids_list = top_indices.detach().cpu().tolist()
        top_vals_list = top_vals.detach().float().cpu().tolist()
        selected_list = selected_tokens.squeeze(-1).detach().cpu().tolist()
        selected_ranks = []
        for selected, top_ids in zip(selected_list, top_ids_list, strict=False):
            selected_ranks.append(
                top_ids.index(selected) if selected in top_ids else None
            )
        _write_top_token_margin_record(
            {
                "device": int(torch.accelerator.current_device_index())
                if torch.cuda.is_available()
                else None,
                "decode_step": step,
                "num_tokens": int(hidden_states.shape[0]),
                "pid": int(os.getpid()),
                "selected_tokens": selected_list,
                "selected_top_ranks": selected_ranks,
                "selected_values": selected_vals.detach().float().cpu().tolist(),
                "top_ids": top_ids_list,
                "top_values": top_vals_list,
                "top1_top2_margins": margins.detach().float().cpu().tolist(),
                "probe_token_ids": valid_probe_token_ids,
                "probe_values": probe_values,
            }
        )

    def _maybe_custom_top1_argmax(
        self,
        local_pair: torch.Tensor,
    ) -> torch.Tensor | None:
        if not envs.VLLM_SM70_TOP1_CUSTOM_AR:
            return None
        if local_pair.numel() != 2 or local_pair.dtype != torch.float32:
            return None
        try:
            communicator = get_tp_group().device_communicator
            ca_comm = getattr(communicator, "ca_comm", None)
            if ca_comm is None:
                return None
            top_tokens = ca_comm.custom_top1_argmax(local_pair.reshape(-1))
        except Exception as exc:
            logger.warning_once(
                "SM70 custom top1 argmax failed; falling back to all_gather: %s",
                exc,
            )
            return None
        if top_tokens is None:
            return None
        logger.info_once("SM70 custom top1 argmax path enabled.")
        return top_tokens

    def extra_repr(self) -> str:
        s = f"vocab_size={self.vocab_size}"
        s += f", org_vocab_size={self.org_vocab_size}"
        s += f", scale={self.scale}, logits_as_input={self.logits_as_input}"
        return s
