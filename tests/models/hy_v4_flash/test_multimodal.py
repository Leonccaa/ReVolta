# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import os
from copy import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from transformers import AutoTokenizer

from vllm.config import ModelConfig, SchedulerConfig
from vllm.forward_context import set_forward_context
from vllm.model_executor.models.registry import ModelRegistry
from vllm.models.hy_v4_flash.configs import (
    SLIDING_ATTENTION,
    SPARSE_ATTENTION,
    HYV4FlashConfig,
    HYV4FlashVLConfig,
)
from vllm.models.hy_v4_flash.nvidia import mm_preprocess, vl_model
from vllm.models.hy_v4_flash.nvidia.engram import FlashNgramHashState
from vllm.models.hy_v4_flash.nvidia.mm_preprocess import HYV4VLMultiModalProcessor
from vllm.models.hy_v4_flash.nvidia.model import HYV4FlashForCausalLM
from vllm.models.hy_v4_flash.nvidia.vl_model import HYV4FlashVLForConditionalGeneration
from vllm.models.hy_v4_flash.sm70.attention import HYV4FlashAttention
from vllm.models.hy_v4_flash.sm70.capture import SelectionCapture
from vllm.multimodal import MULTIMODAL_REGISTRY, pixel_limits
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalFieldConfig,
    MultiModalKwargsItem,
    MultiModalKwargsItems,
    PlaceholderRange,
)
from vllm.multimodal.processing import ProcessorInputs, TimingContext
from vllm.multimodal.processing.processor import apply_token_matches
from vllm.renderers.base import BaseRenderer
from vllm.transformers_utils.processors.hy_v4 import HYV4VLProcessor, smart_resize
from vllm.v1.core.encoder_cache_manager import compute_mm_encoder_budget
from vllm.v1.worker.gpu import buffer_utils
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.spec_decode.dfly2 import DFly2Speculator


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


@pytest.fixture
def mm_model_config(checkpoint_assets):
    return ModelConfig(
        model=str(checkpoint_assets),
        dtype="half",
        max_model_len=4096,
        enforce_eager=True,
    )


@pytest.fixture
def cpu_rope_buffers(monkeypatch):
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("requires the Triton CPU interpreter")

    def cpu_uva(size, dtype):
        cpu = torch.zeros(size, dtype=dtype)
        return SimpleNamespace(cpu=cpu, np=cpu.numpy(), uva=cpu)

    monkeypatch.setattr(buffer_utils, "UvaBuffer", cpu_uva)
    monkeypatch.setattr(
        buffer_utils,
        "async_tensor_h2d",
        lambda data, dtype, device: torch.tensor(data, dtype=dtype, device=device),
    )


@pytest.mark.skip_global_cleanup
def test_checkpoint_mrope_reaches_runner_and_dfly2(
    mm_model_config, cpu_vllm, cpu_rope_buffers
):
    assert mm_model_config.architectures == ["HYV4FlashVLForConditionalGeneration"]
    rope = mm_model_config.hf_text_config.rope_parameters
    assert rope[SLIDING_ATTENTION]["mrope_section"] == [12, 10, 10]
    assert rope[SPARSE_ATTENTION]["mrope_section"] == [12, 10, 10]
    assert mm_model_config.uses_mrope

    # Use the real model's position method without loading model weights.
    model = HYV4FlashVLForConditionalGeneration.__new__(
        HYV4FlashVLForConditionalGeneration
    )
    nn.Module.__init__(model)
    model.config = config = mm_model_config.hf_config
    hf = MULTIMODAL_REGISTRY.create_processor(mm_model_config).info.get_hf_processor()
    grid = (1, 4, 6)
    replacement = hf.get_replacement("image", grid, None)
    ids = [13, config.image_start_token_id, *replacement, config.image_end_token_id, 13]
    feature = _feature("image", grid, len(replacement))
    feature.mm_position = PlaceholderRange(offset=2, length=len(replacement))
    count = len(ids)
    cpu_vllm.model_config = mm_model_config
    cpu_vllm.scheduler_config.max_num_seqs = 1
    cpu_vllm.scheduler_config.max_num_batched_tokens = count
    device = torch.device("cpu")
    state = model.get_model_state_cls()(cpu_vllm, model, EncoderCache(), device)
    assert state.rope_state is not None
    state.add_request(0, SimpleNamespace(prefill_token_ids=ids, mm_features=[feature]))
    state.apply_staged_writes()
    batch = SimpleNamespace(
        num_reqs=1,
        num_reqs_after_padding=1,
        num_tokens_after_padding=count,
        idx_mapping=torch.tensor([0], dtype=torch.int32),
        query_start_loc=torch.tensor([0, count], dtype=torch.int32),
        positions=torch.arange(count),
    )
    reqs = SimpleNamespace(
        prefill_len=SimpleNamespace(gpu=torch.tensor([count], dtype=torch.int32)),
        num_computed_tokens=SimpleNamespace(gpu=torch.zeros(1, dtype=torch.int32)),
        all_token_ids=SimpleNamespace(gpu=torch.tensor([ids], dtype=torch.int32)),
    )
    prepared = state.prepare_inputs(batch, reqs)
    # Same T/H/W grid as the phase oracle, including the image newline column.
    expected = torch.tensor(
        [(0, 0, 0), (1, 1, 1)]
        + [(2, 2 + row, 2 + col) for row in range(2) for col in range(4)]
        + [(6, 6, 6), (7, 7, 7)]
    ).T
    assert prepared["positions"] is batch.positions
    torch.testing.assert_close(prepared["rope_positions"], expected)
    assert state.rope_state.prefill_delta.gpu.tolist() == [-4]

    spec = object.__new__(DFly2Speculator)
    spec.vllm_config = cpu_vllm
    spec.device, spec.dtype = device, torch.float32
    spec.max_num_reqs = 1
    spec.block_size = 4
    spec.use_graphs = False
    spec.offsets = torch.arange(spec.block_size)
    spec.draft_tokens = torch.empty(1, 3, dtype=torch.long)
    spec.draft_model_config = mm_model_config
    spec.paired = [None]
    spec.capture_buf = SelectionCapture((0,), 1, spec.block_size, 1, device)
    spec._init_inputs(1)
    spec._draft = Mock(side_effect=lambda n: spec.inputs["drafts"][:n].zero_())
    spec.set_attn(state, None, None)
    spec.propose(
        batch,
        {},
        {},
        torch.zeros(count, mm_model_config.hf_text_config.hidden_size),
        None,
        torch.ones(1, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32),
        torch.tensor([[13]]),
        torch.zeros(1),
        torch.zeros(1),
        torch.zeros(1),
    )
    assert spec.inputs["rope_positions"].tolist() == [[8, 9, 10, 11]]


def test_text_checkpoint_has_no_mrope(checkpoint_assets, tmp_path):
    # Use the same per-layer RoPE metadata with the text-only architecture.
    config = json.loads((checkpoint_assets / "config.json").read_text())
    del config["vision_config"]
    (tmp_path / "config.json").write_text(json.dumps(config))
    text = ModelConfig(model=str(tmp_path), dtype="half", max_model_len=4096)
    assert text.architectures == ["HYV4FlashForCausalLM"]
    assert not text.uses_mrope


def _limits(info, request=None):
    merged = info._merge_and_resolve_mm_processor_kwargs(request or {})
    images, videos = merged["images_kwargs"], merged["videos_kwargs"]
    return images["max_pixels"], videos["max_frames"], videos["max_pixels"]


def _capture_logs(monkeypatch):
    logged = []
    for module in (mm_preprocess, pixel_limits):
        monkeypatch.setattr(
            module.logger,
            "info_once",
            lambda msg, *args: logged.append(msg % args),
        )
    return logged


def _config(checkpoint_assets, kwargs):
    return ModelConfig(
        model=str(checkpoint_assets),
        dtype="half",
        max_model_len=4096,
        mm_processor_kwargs=kwargs,
    )


def _apply(processor, modality, data, kwargs):
    prompt = processor.info.get_hf_processor().get_placeholder(modality)
    result = processor.apply(
        ProcessorInputs(
            prompt=prompt,
            mm_data_items=processor.info.parse_mm_data({modality: [data]}),
            hf_processor_mm_kwargs=kwargs,
        ),
        TimingContext(enabled=False),
    )
    item = result["mm_kwargs"][modality][0]
    embeds = result["mm_placeholders"][modality][0].get_num_embeds()
    return item[f"{modality}_grid_thw"].data.tolist(), embeds


def _video(frames, side=64):
    pixels = np.zeros((frames, side, side, 3), dtype=np.uint8)
    metadata = {
        "fps": 2.0,
        "total_num_frames": frames,
        "frames_indices": list(range(frames)),
    }
    return pixels, metadata


def _admitted(info, embeds):
    # Image-only launch: the encoder cache is sized from the image estimate.
    limits = info.get_mm_max_tokens_per_item(4096, {"image": 1})
    scheduler = SchedulerConfig(
        max_num_batched_tokens=1024,
        max_num_seqs=8,
        max_model_len=4096,
        is_encoder_decoder=False,
    )
    _, cache_size = compute_mm_encoder_budget(scheduler, {"image": limits["image"]})
    return embeds <= cache_size


def test_video_processor_config(mm_model_config, monkeypatch):
    logged = _capture_logs(monkeypatch)
    info = MULTIMODAL_REGISTRY.create_processor(mm_model_config).info
    # The checkpoint limits stay on the loaded processor.
    hf = info.get_hf_processor()
    assert hf.video_processor.max_frames == 2048
    assert hf.video_processor.max_pixels == 61_440_000
    assert hf.image_processor.size["longest_edge"] == 4_194_304
    assert _limits(info) == (1_048_576, 16, 12_582_912)
    assert logged == [
        "HYV4 image max_pixels=1048576 source=default",
        "HYV4 video max_pixels=12582912 source=default",
        "HYV4 video max_frames=16 source=default",
    ]

    # The startup profile uses the same defaults.
    config = info.get_hf_config().vision_config
    limits = info.get_mm_max_tokens_per_item(524288, {"image": 1, "video": 1})
    extra = 2 * 16 * int(bool(config.cat_extra_token))
    assert limits["video"] == 2 * (12_582_912 // 32**2 + 16) + extra
    assert limits["image"] == 1500
    assert info.get_dummy_video_shape(524288, {"video": 1})[0] == 16
    assert info.get_max_frames_per_video() == 16


def test_operator_processor_limits(checkpoint_assets, monkeypatch):
    logged = _capture_logs(monkeypatch)
    kwargs = {
        "images_kwargs": {"max_pixels": 4_194_304},
        "videos_kwargs": {"max_frames": 2048, "max_pixels": 61_440_000},
    }
    info = MULTIMODAL_REGISTRY.create_processor(_config(checkpoint_assets, kwargs)).info
    assert _limits(info) == (4_194_304, 2048, 61_440_000)
    assert logged == [
        "HYV4 image max_pixels=4194304 source=operator",
        "HYV4 video max_pixels=61440000 source=operator",
        "HYV4 video max_frames=2048 source=operator",
    ]
    limits = info.get_mm_max_tokens_per_item(524288, {"image": 1, "video": 1})
    assert limits["image"] == 4914
    assert limits["video"] >= 2 * (61_440_000 // 32**2 + 2048)


def test_request_processor_limits(mm_model_config, monkeypatch):
    processor = MULTIMODAL_REGISTRY.create_processor(mm_model_config)
    info = processor.info
    logged = _capture_logs(monkeypatch)
    request = {
        "videos_kwargs": {"max_frames": 32, "max_pixels": 2**24},
        "images_kwargs": {"max_pixels": 4_194_304},
    }
    assert _limits(info, request) == (4_194_304, 32, 2**24)
    assert logged == [
        "HYV4 image max_pixels=4194304 source=request",
        "HYV4 video max_pixels=16777216 source=request",
        "HYV4 video max_frames=32 source=request",
    ]
    # images_kwargs only changes the image budget.
    assert _limits(info, {"images_kwargs": {"max_pixels": 2**21}}) == (
        2**21,
        16,
        12_582_912,
    )
    # A request value applies to that request only.
    image = Image.new("RGB", (2048, 2048))
    assert _apply(processor, "image", image, request)[0] == [1, 128, 128]
    assert _apply(processor, "image", image, {})[0] == [1, 64, 64]
    assert _limits(info) == (1_048_576, 16, 12_582_912)


@pytest.mark.parametrize(
    "operator,request_kwargs,expected",
    [
        # Operator top-level pixels and 20 frames; the request changes only the
        # nested video pixel budget.
        (
            {"max_pixels": 2**23, "videos_kwargs": {"max_frames": 20}},
            {"videos_kwargs": {"max_pixels": 61_440_000}},
            (2**23, 20, 61_440_000),
        ),
        # A request top-level value beats an operator nested one.
        (
            {"videos_kwargs": {"max_frames": 20, "max_pixels": 2**23}},
            {"max_pixels": 2**24},
            (2**24, 20, 2**24),
        ),
        # As upstream, HYV4 does not complete size aliases: within one source
        # the processor lets max_pixels win over size.longest_edge.
        (
            {
                "max_pixels": 4_194_304,
                "images_kwargs": {"size": {"longest_edge": 2**21}},
            },
            {},
            (4_194_304, 16, 4_194_304),
        ),
        (
            {},
            {
                "max_pixels": 4_194_304,
                "images_kwargs": {"size": {"longest_edge": 2**21}},
            },
            (4_194_304, 16, 4_194_304),
        ),
    ],
)
def test_flat_and_scoped_precedence(
    checkpoint_assets, operator, request_kwargs, expected
):
    processor = MULTIMODAL_REGISTRY.create_processor(
        _config(checkpoint_assets, operator)
    )
    assert _limits(processor.info, request_kwargs) == expected
    frames = expected[1]
    grid, _ = _apply(processor, "video", _video(frames), request_kwargs)
    assert grid == [frames, 4, 4]


def test_long_image_fits_startup_budget(mm_model_config):
    processor = MULTIMODAL_REGISTRY.create_processor(mm_model_config)
    # Rounding turns this 199.5:1 image into a 64x15,968 grid of 1,497 tokens.
    grid, embeds = _apply(processor, "image", Image.new("RGB", (80, 15_960)), {})
    assert (grid, embeds) == ([1, 998, 4], 1497)
    assert _admitted(processor.info, embeds)


def test_no_resize_long_image_fits_startup_budget(checkpoint_assets):
    config = _config(checkpoint_assets, {"images_kwargs": {"do_resize": False}})
    processor = MULTIMODAL_REGISTRY.create_processor(config)
    assert _limits(processor.info)[0] == 1_048_576
    for size in ((64, 16_384), (32, 32_768)):
        grid, embeds = _apply(processor, "image", Image.new("RGB", size), {})
        assert grid == [1, size[1] // 16, size[0] // 16]
        assert _admitted(processor.info, embeds)
    assert (
        processor.info.get_mm_max_tokens_per_item(4096, {"image": 1})["image"] == 2048
    )


def test_no_resize_keeps_image_max_pixels(checkpoint_assets):
    # The HYV4 image processor still checks max_pixels without resizing, so a
    # larger image needs an explicit max_pixels as well.
    config = _config(checkpoint_assets, {"images_kwargs": {"do_resize": False}})
    processor = MULTIMODAL_REGISTRY.create_processor(config)
    image = Image.new("RGB", (2048, 2048))
    with pytest.raises(ValueError) as error:
        _apply(processor, "image", image, {})
    assert "Image exceeds max_pixels with resizing disabled" in str(
        error.value.__cause__
    )
    kwargs = {"images_kwargs": {"do_resize": False, "max_pixels": 4_194_304}}
    processor = MULTIMODAL_REGISTRY.create_processor(_config(checkpoint_assets, kwargs))
    grid, embeds = _apply(processor, "image", image, {})
    assert grid == [1, 128, 128]
    assert _admitted(processor.info, embeds)


def test_min_pixels_and_do_resize_keep_default_budget(mm_model_config):
    processor = MULTIMODAL_REGISTRY.create_processor(mm_model_config)
    info = processor.info
    default = _apply(processor, "video", _video(16, 1024), {})
    assert default[1] == 11_232
    kwargs = {"videos_kwargs": {"min_pixels": 32_768}}
    assert _apply(processor, "video", _video(16, 1024), kwargs) == default
    overrides: list[dict] = [
        {"videos_kwargs": {"do_resize": False}},
        {"images_kwargs": {"min_pixels": 8192}, "do_resize": False},
    ]
    for override in overrides:
        assert _limits(info, override) == (1_048_576, 16, 12_582_912)
    # Without resizing, the default budget still rejects 16 frames of 1024x1024.
    with pytest.raises(ValueError) as error:
        _apply(processor, "video", _video(16, 1024), {"do_resize": False})
    assert "total max_pixels budget" in str(error.value.__cause__)


@pytest.mark.parametrize(
    "operator,request_kwargs",
    [
        ({"min_pixels": 65_536}, {}),
        ({"images_kwargs": {"min_pixels": 65_536}}, {}),
        ({}, {"min_pixels": 65_536}),
        ({}, {"images_kwargs": {"min_pixels": 65_536}}),
    ],
)
def test_explicit_min_pixels(checkpoint_assets, operator, request_kwargs):
    # An explicit min_pixels upscales a small image as the equivalent
    # size.shortest_edge does, rather than falling back to the default.
    image = Image.new("RGB", (64, 64))
    size_form = MULTIMODAL_REGISTRY.create_processor(
        _config(
            checkpoint_assets, {"images_kwargs": {"size": {"shortest_edge": 65_536}}}
        )
    )
    expected = _apply(size_form, "image", image, {})
    processor = MULTIMODAL_REGISTRY.create_processor(
        _config(checkpoint_assets, operator)
    )
    assert expected[1] == 72
    assert _apply(processor, "image", image, request_kwargs) == expected


def test_video_apply_preserves_timestamps(mm_model_config):
    processor = MULTIMODAL_REGISTRY.create_processor(mm_model_config)
    hf = processor.info.get_hf_processor()
    assets = Path(__file__).parents[2] / "multimodal" / "assets"
    frames = []
    for name in ("image1.png", "image2.png"):
        with Image.open(assets / name) as image:
            x, y = image.width // 2, image.height // 2
            frame = image.convert("RGB").crop((x, y, x + 64, y + 64))
            frames.append(np.asarray(frame))
    video = (
        np.stack(frames),
        {"fps": 5.0, "frames_indices": [2561, 2562], "total_num_frames": 2563},
    )
    result = processor.apply(
        ProcessorInputs(
            prompt=hf.get_placeholder("video"),
            mm_data_items=processor.info.parse_mm_data({"video": [video]}),
            # Already RGB and aligned; the CPU test environment has no torchvision.
            hf_processor_mm_kwargs={
                "do_convert_rgb": False,
                "do_resize": False,
                "do_normalize": False,
            },
        ),
        TimingContext(enabled=False),
    )
    text = hf.tokenizer.decode(result["prompt_token_ids"])
    assert "<512.2 seconds>" in text and "<512.4 seconds>" in text
    item = result["mm_kwargs"]["video"][0]
    assert item["pixel_values_videos"].data.dtype == torch.float16
    assert item["video_timestamps"].data.dtype == torch.float64
    assert item["video_timestamps"].data.tolist() == [512.2, 512.4]


def test_disable_mm_with_zero_limits(checkpoint_assets, mm_model_config, monkeypatch):
    assert MULTIMODAL_REGISTRY.supports_multimodal_inputs(mm_model_config)
    disabled = ModelConfig(
        model=str(checkpoint_assets),
        dtype="half",
        max_model_len=4096,
        enforce_eager=True,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    assert disabled.hf_config.architectures == mm_model_config.hf_config.architectures
    assert not MULTIMODAL_REGISTRY.supports_multimodal_inputs(disabled)

    tower = Mock(side_effect=AssertionError("Unexpected tower initialization"))
    monkeypatch.setattr(vl_model, "HYV4VisionTransformer", tower)
    language_model = nn.Module()
    language_model.token_lookback_depth = 2
    hashes = SimpleNamespace(visual_token_ids=None)
    language_model.model = SimpleNamespace(engram_hash=hashes)
    monkeypatch.setattr(
        vl_model, "HYV4FlashForCausalLM", Mock(return_value=language_model)
    )
    model = HYV4FlashVLForConditionalGeneration(
        vllm_config=SimpleNamespace(
            model_config=disabled, is_ec_consumer_only=False, is_encoder_only=False
        )
    )
    tower.assert_not_called()
    assert model.visual is None
    config = disabled.hf_config
    assert hashes.visual_token_ids == (config.image_token_id, config.video_token_id)


@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_text_forward_matches_text_model(
    mm_model_config, cpu_vllm, cpu_rope_buffers, monkeypatch
):
    real_text = mm_model_config.hf_text_config
    # One dense SWA layer with the checkpoint tokenizer and RoPE settings.
    text_config = HYV4FlashConfig(
        vocab_size=real_text.vocab_size,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=1,
        layer_types=[SLIDING_ATTENTION],
        swa_num_attention_heads=2,
        swa_qk_nope_head_dim=8,
        swa_qk_rope_head_dim=real_text.swa_qk_rope_head_dim,
        swa_v_head_dim=16,
        q_lora_rank=16,
        kv_lora_rank=16,
        rope_parameters=real_text.rope_parameters,
        engram_layer_ids=[1],
        engram_pad_id=real_text.engram_pad_id,
        engram_n_head_per_ngram=1,
        engram_n_embed_per_ngram=8,
        engram_layer_head_vocab_sizes={"1": [[17], [19]]},
    )
    cpu_vllm.model_config = mm_model_config
    mm_model_config.hf_text_config = text_config
    mm_model_config.model_arch_config.hidden_size = text_config.hidden_size
    mm_model_config.dtype = torch.float32
    cpu_vllm.load_config.load_format = "dummy"
    cpu_vllm.scheduler_config.max_num_batched_tokens = 16
    text_vllm = copy(cpu_vllm)
    text_vllm.model_config = copy(mm_model_config)
    text_vllm.model_config.hf_config = text_config
    text_vllm.model_config.multimodal_config = None
    text = HYV4FlashForCausalLM(vllm_config=text_vllm)

    # The real encoder cannot run on this CPU; fail if forward dispatches it.
    monkeypatch.setattr(vl_model, "HYV4VisionTransformer", lambda *a, **kw: nn.Module())
    vl = HYV4FlashVLForConditionalGeneration(vllm_config=cpu_vllm)
    vl.embed_multimodal = Mock(side_effect=AssertionError("Unexpected encoder call"))
    generator = torch.Generator().manual_seed(59)
    for parameter in text.parameters():
        parameter.uniform_(-0.2, 0.2, generator=generator)
    vl.language_model.load_state_dict(text.state_dict())

    renderer = SimpleNamespace(_process_multimodal=Mock())
    ids = AutoTokenizer.from_pretrained(mm_model_config.model).encode(
        "What is the capital of Canada?"
    )
    prompt = BaseRenderer._process_tokens(renderer, {"prompt_token_ids": ids})
    renderer._process_multimodal.assert_not_called()
    input_ids = torch.tensor(prompt["prompt_token_ids"], dtype=torch.int32)
    count = input_ids.numel()
    positions = torch.arange(count)
    axes, delta = vl.get_mrope_input_positions(ids, [])
    assert delta == 0 and torch.equal(axes, positions.expand(3, -1))

    cache = EncoderCache()
    cache.mm_features["text"] = []
    text_state = text.get_model_state_cls()(text_vllm, text, None, torch.device("cpu"))
    vl_state = vl.get_model_state_cls()(cpu_vllm, vl, cache, torch.device("cpu"))
    vl_state.add_request(0, SimpleNamespace(prefill_token_ids=ids, mm_features=[]))
    vl_state.apply_staged_writes()
    batch = SimpleNamespace(
        req_ids=["text"],
        num_reqs=1,
        num_reqs_after_padding=1,
        num_tokens=count,
        num_tokens_after_padding=count,
        input_ids=input_ids,
        positions=positions,
        idx_mapping=torch.tensor([0], dtype=torch.int32),
        query_start_loc=torch.tensor([0, count], dtype=torch.int32),
        idx_mapping_np=np.array([0]),
        num_scheduled_tokens=np.array([count]),
        query_start_loc_np=np.array([0, count]),
    )
    reqs = SimpleNamespace(
        prefill_len=SimpleNamespace(
            np=np.array([count]), gpu=torch.tensor([count], dtype=torch.int32)
        ),
        num_computed_prefill_tokens=np.array([0]),
        num_computed_tokens=SimpleNamespace(gpu=torch.zeros(1, dtype=torch.int32)),
        all_token_ids=SimpleNamespace(gpu=input_ids.unsqueeze(0)),
    )
    text_inputs = text_state.prepare_inputs(batch, reqs)
    vl_inputs = vl_state.prepare_inputs(batch, reqs)
    assert torch.equal(
        vl_inputs["lookback_token_ids"], text_inputs["lookback_token_ids"]
    )
    assert "positions" not in text_inputs and "rope_positions" not in text_inputs
    assert vl_inputs["positions"] is positions
    assert torch.equal(vl_inputs["rope_positions"], axes)
    embeds = vl_state.get_mm_embeddings({}, batch, reqs)
    assert torch.equal(embeds, text.embed_input_ids(input_ids))

    rotated: list[tuple[torch.Tensor, torch.Tensor]] = []

    def aggregate(self, q, kv_c, k_pe, hidden, q_c, pos, cos, sin, metadata):
        # VL rotates with three axes, but causal attention still uses token order.
        assert torch.equal(pos, (positions, axes)[len(rotated)])
        rotated.append((q[..., -self.qk_rope_head_dim :], k_pe))
        keys = torch.cat((kv_c, k_pe), dim=-1)
        scores = torch.einsum("thd,sd->hts", q, keys) * self.scaling
        distances = positions[:, None] - positions[None, :]
        scores.masked_fill_((distances < 0) | (distances >= self.window), -torch.inf)
        return scores.softmax(-1).matmul(kv_c).transpose(0, 1)

    monkeypatch.setattr(HYV4FlashAttention, "_aggregate", aggregate)
    engram_inputs = []
    layer_outputs = []
    outputs = []
    for model, body, inputs in (
        (text, text.model, {**text_inputs, "positions": positions}),
        (vl, vl.language_model.model, {**vl_inputs, "inputs_embeds": embeds}),
    ):
        layer = body.layers[0]
        layer.engram_layer.register_forward_pre_hook(
            lambda _, args: engram_inputs.append(args)
        )
        layer.register_forward_hook(lambda _, args, out: layer_outputs.append(out[0]))
        metadata = SimpleNamespace(
            num_actual_tokens=count, query_start_loc=torch.tensor([0, count])
        )
        with set_forward_context({layer.self_attn.attn.prefix: metadata}, cpu_vllm):
            outputs.append(model(input_ids, **inputs))
    for left, right in (*zip(*rotated), *zip(*engram_inputs), layer_outputs, outputs):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    torch.testing.assert_close(
        vl.compute_logits(outputs[1]), text.compute_logits(outputs[0]), rtol=0, atol=0
    )
    vl.embed_multimodal.assert_not_called()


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
