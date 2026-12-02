# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import AutoTokenizer

from vllm.model_executor.models.registry import ModelRegistry
from vllm.models.hy_v4_flash.configs import HYV4FlashConfig, HYV4FlashVLConfig
from vllm.models.hy_v4_flash.nvidia.engram import FlashNgramHashState
from vllm.models.hy_v4_flash.nvidia.mm_preprocess import HYV4VLMultiModalProcessor
from vllm.models.hy_v4_flash.nvidia.model import HYV4FlashForCausalLM
from vllm.models.hy_v4_flash.nvidia.vl_model import HYV4FlashVLForConditionalGeneration
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalFieldConfig,
    MultiModalKwargsItem,
    MultiModalKwargsItems,
    PlaceholderRange,
)
from vllm.multimodal.processing.processor import apply_token_matches
from vllm.renderers.base import BaseRenderer
from vllm.transformers_utils.processors.hy_v4 import HYV4VLProcessor, smart_resize


def test_architectures():
    text = {"hidden_size": 3072}
    plain = HYV4FlashConfig.from_dict({"text_config": text})
    vl = HYV4FlashConfig.from_dict({"text_config": text, "vision_config": {}})
    assert type(plain) is HYV4FlashConfig
    assert type(vl) is HYV4FlashVLConfig
    assert vl.get_text_config().to_dict() == plain.to_dict()
    assert vl.vision_config.out_hidden_size == plain.hidden_size
    for config, expected in (
        (plain, HYV4FlashForCausalLM),
        (vl, HYV4FlashVLForConditionalGeneration),
    ):
        model_cls, _ = ModelRegistry.resolve_model_cls(
            config.architectures, SimpleNamespace(model_impl="auto")
        )
        assert model_cls is expected


@pytest.fixture
def checkpoint_assets():
    path = os.environ.get("HYV4_FLASH_CHECKPOINT_METADATA", "")
    if not path:
        pytest.skip("Set HYV4_FLASH_CHECKPOINT_METADATA to the checkpoint metadata")
    return Path(path)


def _feature(modality, grid, length):
    field = MultiModalFieldConfig.batched(modality, keep_on_cpu=True)
    key = f"{modality}_grid_thw"
    return MultiModalFeatureSpec(
        data=MultiModalKwargsItem(
            {key: field.build_elems(key, torch.tensor([grid]))[0]}
        ),
        modality=modality,
        identifier=modality,
        mm_position=PlaceholderRange(offset=0, length=length),
    )


@pytest.mark.parametrize("modalities", [("image",), ("image", "image"), ("video",)])
def test_placeholder_and_mrope(checkpoint_assets, modalities):
    config = HYV4FlashConfig.from_pretrained(checkpoint_assets)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_assets)
    processor = HYV4VLProcessor.from_pretrained(
        checkpoint_assets, config=config, tokenizer=tokenizer
    )
    assert smart_resize(65, 97) == (64, 96)
    tokens = [13]
    features = []
    for modality in modalities:
        is_video = modality == "video"
        grid = (2 if is_video else 1, 4, 6)
        replacement = processor.get_replacement(
            modality, grid, [0.0, 0.5] if is_video else None
        )
        pad = getattr(config, f"{modality}_token_id")
        assert replacement.count(pad) == grid[0] * (2 * (3 + 1))
        placeholder = processor.get_placeholder(modality)
        assert tokenizer.encode(placeholder, add_special_tokens=False) == [
            getattr(config, f"{modality}_start_token_id"),
            pad,
            getattr(config, f"{modality}_end_token_id"),
        ]
        features.append(_feature(modality, grid, len(replacement)))
        fields = dict(features[-1].data)
        if is_video:
            timestamp_field = MultiModalFieldConfig.batched("video")
            fields["video_timestamps"] = timestamp_field.build_elems(
                "video_timestamps", torch.tensor([[0.0, 0.5]])
            )[0]
        mm_processor = object.__new__(HYV4VLMultiModalProcessor)
        mm_processor.info = SimpleNamespace(get_hf_processor=lambda **kw: processor)
        updates = mm_processor._get_prompt_updates(
            None, {}, MultiModalKwargsItems({modality: [MultiModalKwargsItem(fields)]})
        )
        target = tokenizer.encode(f"<{modality}>", add_special_tokens=False)
        update = next(u for u in updates if u.modality == modality)
        replaced, _ = apply_token_matches(
            target, {modality: [[update.resolve(0)]]}, tokenizer
        )
        assert replaced == [
            getattr(config, f"{modality}_start_token_id"),
            *replacement,
            getattr(config, f"{modality}_end_token_id"),
        ]
        tokens.extend([*replaced, 13])

    model = SimpleNamespace(config=config)
    positions, delta = HYV4FlashVLForConditionalGeneration.get_mrope_input_positions(
        model, tokens, features
    )
    # Each 2x4 grid (including the newline column) consumes four RoPE steps
    # for eight visual tokens. Text and frame timestamps consume one each.
    pad = config.video_token_id if modalities == ("video",) else config.image_token_id
    expected: list[tuple[int, ...]] = []
    cursor = start = 0
    while cursor < len(tokens):
        if tokens[cursor] == pad:
            expected.extend(
                (start, start + row, start + col)
                for row in range(2)
                for col in range(4)
            )
            cursor += 8
            start += 4
        else:
            expected.append((start,) * 3)
            cursor += 1
            start += 1
    assert torch.equal(positions, torch.tensor(expected).T)
    assert delta == start - len(tokens)


def test_text_forward_keeps_logical_positions():
    model = HYV4FlashVLForConditionalGeneration.__new__(
        HYV4FlashVLForConditionalGeneration
    )
    torch.nn.Module.__init__(model)
    model.language_model = Mock()
    model.embed_multimodal = Mock(side_effect=AssertionError("Unexpected encoder call"))
    renderer = SimpleNamespace(_process_multimodal=Mock())
    prompt = BaseRenderer._process_tokens(renderer, {"prompt_token_ids": [13, 14, 15]})
    renderer._process_multimodal.assert_not_called()
    ids = torch.tensor(prompt["prompt_token_ids"])
    positions = torch.arange(ids.numel())
    lookback = torch.tensor([[0, 0]])
    model(ids, positions, lookback_token_ids=lookback)
    assert model.language_model.call_args.args[1] is positions
    assert model.language_model.call_args.kwargs["lookback_token_ids"] is lookback
    model.embed_multimodal.assert_not_called()


def test_real_checkpoint_names():
    path = os.environ.get("HYV4_FLASH_CHECKPOINT_INDEX", "")
    if not path:
        pytest.skip("Set HYV4_FLASH_CHECKPOINT_INDEX to the checkpoint weight index")
    names = json.loads(Path(path).read_text())["weight_map"]
    mapper = HYV4FlashVLForConditionalGeneration.hf_to_vllm_mapper
    mapped = dict(zip(names, mapper.apply_list(list(names))))
    vision = {
        source: target for source, target in mapped.items() if source.startswith("vit.")
    }
    assert len(vision) == 441
    assert all(value == "visual." + key[4:] for key, value in vision.items())
    assert (
        mapped["model.embed_tokens.weight"]
        == "language_model.model.embed_tokens.weight"
    )
    assert mapped["lm_head.weight"] == "language_model.lm_head.weight"


def test_engram_masks_only_visual_rows(checkpoint_assets):
    config = HYV4FlashConfig.from_pretrained(checkpoint_assets).get_text_config()
    hashes = FlashNgramHashState(config, dummy=True)
    ids = torch.tensor([17, 120120, 23, 120124, 29], dtype=torch.int32)
    metadata = SimpleNamespace(
        num_actual_tokens=len(ids), query_start_loc=torch.tensor([0, len(ids)])
    )
    lookback = torch.full((1, 2), config.engram_pad_id, dtype=torch.int32)
    before = hashes.prepare_hashes(ids, lookback, metadata)
    hashes.visual_token_ids = (120120, 120124)
    after = hashes.prepare_hashes(ids, lookback, metadata)
    assert (after[:, [1, 3]] == -1).all()
    assert (before[:, [1, 3]] != -1).all()
    assert torch.equal(after[:, [0, 2, 4]], before[:, [0, 2, 4]])
