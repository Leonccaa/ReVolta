# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Greedy draft-only channel-QPN8 projection adapted from 1Cat #821."""

import torch

from vllm import _sm70_ops
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.sm70_mtp_draft_qpn8 import (
    prepare_mtp_draft_qpn8_weight,
)
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding


class MTPQPN8LogitsProcessor(LogitsProcessor):
    def __init__(
        self, vocab_size: int, weight: torch.Tensor, hot_start: int | None = None
    ) -> None:
        super().__init__(vocab_size)
        shared = getattr(weight, "_sm70_shared_qpn8", None)
        codes, scales = shared or prepare_mtp_draft_qpn8_weight(weight)
        self.register_buffer("codes", codes, persistent=False)
        self.register_buffer("scales", scales, persistent=False)
        # The full-vocabulary head keeps its M1..8 route. A static draft
        # vocabulary also covers multi-request draft prefill (M9..32) and, as
        # its rows are the whole local shard, uses the single-launch hot top-1
        # from 1Cat #1701 with shard-offset ids.
        self.max_rows = 8 if hot_start is None else 32
        hot_ids = None
        if hot_start is not None and hasattr(
            torch.ops._C, "sm70_mtp_hot_local_top1_out"
        ):
            hot_ids = torch.arange(
                hot_start,
                hot_start + weight.shape[0],
                dtype=torch.int32,
                device=weight.device,
            )
        self.register_buffer("hot_ids", hot_ids, persistent=False)

    def _get_local_top1_pair(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        embedding_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        x = hidden_states
        rows = x.shape[0]
        if not 1 <= rows <= self.max_rows:
            return super()._get_local_top1_pair(lm_head, x, embedding_bias)

        logits = x.new_empty((rows, lm_head.weight.shape[0]))
        _sm70_ops.fp8_qpn8_gemm_sm70_out(
            logits,
            x.contiguous(),
            self.codes,
            self.scales,
            8 if rows <= 16 else 16,
            2,
            True,
        )
        if self.hot_ids is not None:
            pairs = logits.new_empty((rows, 2), dtype=torch.float32)
            torch.ops._C.sm70_mtp_hot_local_top1_out(pairs, logits, self.hot_ids)
            return pairs
        shard = lm_head.shard_indices
        valid, start = shard.num_org_elements, shard.org_vocab_start_index
        pairs = logits.new_empty((rows, 2), dtype=torch.float32)
        partial = logits.new_empty((rows, (valid + 511) // 512, 2), dtype=torch.float32)
        torch.ops._C.qwen38_mtp_local_top1_sm70_out(
            pairs, partial, logits, valid, start
        )
        return pairs
