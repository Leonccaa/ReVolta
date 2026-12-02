# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model Runner V2 state for Hy4 Flash RoPE and Engram."""

from typing import Any

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.states import RequestState


class HYV4FlashModelState(DefaultModelState):
    """Pass each request's committed tokens before this step to Engram.

    Engram hashes n-grams that start before the scheduled tokens, so every
    request needs its last ``engram_max_ngram_size - 1`` committed tokens.
    Positions before the prompt start are filled with ``engram_pad_id``. The
    tensor is a persistent buffer so full decode CUDA graphs replay on it.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        config = self.model_config.hf_text_config
        self.lookback_len = (
            int(config.engram_max_ngram_size) - 1 if config.engram_layer_ids else 0
        )
        if self.lookback_len <= 0:
            return
        self.pad_token_id = int(config.engram_pad_id)
        self.lookback_token_ids = torch.full(
            (self.max_num_reqs, self.lookback_len),
            self.pad_token_id,
            dtype=torch.int32,
            device=self.device,
        )
        self.lookback_offsets = torch.arange(
            -self.lookback_len, 0, dtype=torch.int64, device=self.device
        )

    def _prepare_lookback(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        lookback = self.lookback_token_ids[: input_batch.num_reqs_after_padding]
        lookback.fill_(self.pad_token_id)
        if num_reqs == 0:
            return lookback
        req_indices = input_batch.idx_mapping[:num_reqs].long()
        end = req_states.num_computed_tokens.gpu[req_indices].long()
        token_indices = end.unsqueeze(1) + self.lookback_offsets
        valid = token_indices >= 0
        token_indices.clamp_min_(0)
        tokens = req_states.all_token_ids.gpu[req_indices.unsqueeze(1), token_indices]
        lookback[:num_reqs].copy_(
            torch.where(valid, tokens, tokens.new_full((), self.pad_token_id))
        )
        return lookback

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, Any]:
        model_inputs = super().prepare_inputs(input_batch, req_states)
        # The default state uses `positions` for RoPE. Keep that tensor separate
        # from the runner's logical token positions.
        if self.rope_state is not None:
            model_inputs["rope_positions"] = model_inputs["positions"]
            model_inputs["positions"] = input_batch.positions
        if self.lookback_len > 0:
            model_inputs["lookback_token_ids"] = self._prepare_lookback(
                input_batch, req_states
            )
        return model_inputs

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        if self.rope_state is not None:
            model_inputs["rope_positions"] = model_inputs.pop("positions")
        if self.lookback_len > 0:
            lookback = self.lookback_token_ids[:num_reqs]
            lookback.fill_(self.pad_token_id)
            model_inputs["lookback_token_ids"] = lookback
        return model_inputs
