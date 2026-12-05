# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest

from vllm.multimodal.inputs import PlaceholderRange
from vllm.v1.engine.input_processor import InputProcessor

pytestmark = pytest.mark.cpu_test


def _processor(cache_size: int, budget: int) -> InputProcessor:
    processor = object.__new__(InputProcessor)
    processor.model_config = SimpleNamespace(
        max_model_len=65536, runner_type="generate"
    )
    processor.renderer = SimpleNamespace(tokenizer=None)
    processor.skip_prompt_length_check = False
    processor.supports_mm_inputs = True
    processor.mm_encoder_cache_size = cache_size
    processor.mm_encoder_budget = budget
    return processor


def _image_prompt(num_embeds: int) -> dict:
    return {
        "type": "multimodal",
        "prompt_token_ids": [0] * (num_embeds + 8),
        "mm_placeholders": {"image": [PlaceholderRange(offset=4, length=num_embeds)]},
    }


def test_mm_item_over_encoder_compute_budget_is_rejected():
    """An encoder cache larger than the per-step encoder compute budget must
    not admit an item the encoder can never run; that request would wait
    forever instead of failing."""
    processor = _processor(cache_size=32768, budget=8192)
    with pytest.raises(ValueError, match="encoder budget 8192"):
        processor._validate_model_input(_image_prompt(16384), "decoder")
    processor._validate_model_input(_image_prompt(8192), "decoder")
