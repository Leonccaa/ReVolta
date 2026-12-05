# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The encoder memory profile runs the vision tower on maximum-size dummies.

Uses the checkpoint's processor and a tiny vision tower: the token arithmetic
depends only on patch and merge sizes, which the tiny tower keeps.
"""

from copy import deepcopy

import pytest
import torch
from torch import nn

from vllm.config import ModelConfig
from vllm.models.hy_v4_flash.nvidia.vision import HYV4VisionTransformer
from vllm.models.hy_v4_flash.nvidia.vl_model import HYV4FlashVLForConditionalGeneration
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.utils import group_and_batch_mm_kwargs
from vllm.v1.worker.utils import sanity_check_mm_encoder_outputs

MAX_MODEL_LEN = 8192


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("modality", ["image", "video"])
@torch.inference_mode()
def test_maximum_dummy_runs_through_the_tower(checkpoint_assets, cpu_vllm, modality):
    model_config = ModelConfig(
        model=str(checkpoint_assets),
        dtype="float32",
        max_model_len=MAX_MODEL_LEN,
        enforce_eager=True,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(model_config)
    dummy = MULTIMODAL_REGISTRY.get_dummy_mm_inputs(
        model_config, mm_counts={modality: 1}, processor=processor
    )
    item = dummy["mm_kwargs"][modality][0]
    num_embeds = dummy["mm_placeholders"][modality][0].get_num_embeds()

    vision_config = deepcopy(model_config.hf_config.vision_config)
    vision_config.hidden_size = 32
    vision_config.intermediate_size = 64
    vision_config.num_hidden_layers = 1
    vision_config.num_attention_heads = 2
    vision_config.num_key_value_heads = 2
    vision_config.out_hidden_size = 16
    model = HYV4FlashVLForConditionalGeneration.__new__(
        HYV4FlashVLForConditionalGeneration
    )
    nn.Module.__init__(model)
    model.visual = HYV4VisionTransformer(vision_config, prefix="visual")
    model.encoder_only = False
    generator = torch.Generator().manual_seed(0)
    for parameter in model.parameters():
        parameter.uniform_(-0.1, 0.1, generator=generator)

    ((_, num_items, kwargs),) = group_and_batch_mm_kwargs(
        [(modality, item)], device=torch.device("cpu"), pin_memory=False
    )
    outputs = model.embed_multimodal(**kwargs)

    sanity_check_mm_encoder_outputs(outputs, expected_num_items=num_items)
    (output,) = outputs
    assert output.shape == (num_embeds, vision_config.out_hidden_size)
    assert torch.isfinite(output).all()
    max_tokens = processor.info.get_mm_max_tokens_per_item(
        MAX_MODEL_LEN, {modality: 1}
    )[modality]
    assert 0 < num_embeds <= max_tokens
