# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast
from transformers.models.qwen3_vl import Qwen3VLVideoProcessor
from transformers.video_utils import VideoMetadata

from vllm import envs
from vllm.config import SchedulerConfig
from vllm.config import vllm as vllm_config
from vllm.config.multimodal import MultiModalConfig
from vllm.model_executor.models.qwen3_vl import (
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalProcessor,
)
from vllm.models.qwen4_exp.config import Qwen4ExpConfig
from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpProcessingInfo
from vllm.multimodal import pixel_limits
from vllm.multimodal.media import ImageMediaIO, VideoMediaIO
from vllm.multimodal.processing import (
    InputProcessingContext,
    ProcessorInputs,
    TimingContext,
)
from vllm.platforms import current_platform
from vllm.v1.core.encoder_cache_manager import compute_mm_encoder_budget


@pytest.fixture
def info_factory(tmp_path):
    tokens = [
        "[UNK]",
        "<|image_pad|>",
        "<|video_pad|>",
        "<|vision_start|>",
        "<|vision_end|>",
    ]
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(dict(zip(tokens, range(5))), "[UNK]")),
        additional_special_tokens=tokens[1:],
    )
    tokenizer.save_pretrained(tmp_path)
    image_config = dict(
        size={"longest_edge": 16777216, "shortest_edge": 65536},
        patch_size=16,
        temporal_patch_size=2,
        merge_size=2,
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
        processor_class="Qwen3VLProcessor",
        image_processor_type="Qwen2VLImageProcessorFast",
    )
    video_config = image_config | dict(
        size={"longest_edge": 25165824, "shortest_edge": 4096},
        video_processor_type="Qwen3VLVideoProcessor",
    )
    video_config.pop("image_processor_type")
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(image_config))
    (tmp_path / "video_preprocessor_config.json").write_text(json.dumps(video_config))
    config = Qwen4ExpConfig(
        vision_config=dict(patch_size=16, spatial_merge_size=2, temporal_patch_size=2),
        image_token_id=1,
        video_token_id=2,
        vision_start_token_id=3,
        vision_end_token_id=4,
    )

    def make_info(kwargs=None):
        mm_config = MultiModalConfig(mm_processor_kwargs=kwargs)
        model = SimpleNamespace(
            model=str(tmp_path),
            revision=None,
            trust_remote_code=False,
            hf_config=config,
            dtype=torch.float16,
            multimodal_config=mm_config,
            get_multimodal_config=lambda: mm_config,
        )
        return Qwen4ExpProcessingInfo(InputProcessingContext(model, tokenizer))

    return make_info


def test_modality_defaults():
    config = MultiModalConfig()
    assert [config.get_limit_per_prompt(m) for m in ("image", "video", "audio")] == [
        8,
        1,
        1,
    ]
    assert config.get_limit_per_prompt("other") == 999
    explicit = MultiModalConfig(limit_per_prompt={"image": 16, "audio": 16})
    assert [explicit.get_limit_per_prompt(m) for m in ("image", "video", "audio")] == [
        16,
        1,
        16,
    ]
    assert MultiModalConfig(language_model_only=True).get_limit_per_prompt("image") == 0


def _process(info, image, request=None):
    """Run the image through the model's real HF processor call."""
    processor = Qwen3VLMultiModalProcessor(info, Qwen3VLDummyInputsBuilder(info))
    return processor._call_hf_processor(
        prompt="<|vision_start|><|image_pad|><|vision_end|>",
        mm_data={"images": [image]},
        mm_kwargs=request or {},
        tok_kwargs={},
    )


def _grid(info, image, request=None):
    return _process(info, image, request).image_grid_thw.tolist()


def _max_pixels(info, request=None):
    merged = info._merge_and_resolve_mm_processor_kwargs(request or {})
    return merged["images_kwargs"]["size"]["longest_edge"]


@pytest.mark.parametrize("kwargs", [None, {}, {"do_rescale": True}])
def test_unset_image_size(info_factory, kwargs):
    info = info_factory(kwargs)
    merged = info._merge_and_resolve_mm_processor_kwargs({})
    assert merged["images_kwargs"]["size"] == {
        "longest_edge": 1048576,
        "shortest_edge": 65536,
    }
    assert _grid(info, Image.new("RGB", (2048, 2048))) == [[1, 64, 64]]


@pytest.mark.parametrize(
    "kwargs,expected,grid",
    [
        (
            {"size": {"longest_edge": 4194304, "shortest_edge": 65536}},
            4194304,
            [1, 128, 128],
        ),
        ({"max_pixels": 4194304}, 4194304, [1, 128, 128]),
        ({"images_kwargs": {"max_pixels": 4194304}}, 4194304, [1, 128, 128]),
        (
            {"images_kwargs": {"size": {"longest_edge": 4194304}}},
            4194304,
            [1, 128, 128],
        ),
        # min_pixels and do_resize do not lift the default budget.
        ({"min_pixels": 32768}, 1048576, [1, 64, 64]),
        ({"images_kwargs": {"size": {"shortest_edge": 32768}}}, 1048576, [1, 64, 64]),
        # Without resizing, the HF processor keeps the input size.
        ({"do_resize": False}, 1048576, [1, 128, 128]),
    ],
)
def test_operator_and_request_size(info_factory, kwargs, expected, grid):
    image = Image.new("RGB", (2048, 2048))
    operator = info_factory(kwargs)
    assert _max_pixels(operator) == expected
    assert _grid(operator, image) == [grid]
    request = info_factory({})
    assert _max_pixels(request, kwargs) == expected
    assert _grid(request, image, kwargs) == [grid]


@pytest.mark.parametrize(
    "operator,request_kwargs,expected",
    [
        # operator flat < operator scoped < request flat < request scoped
        ({"max_pixels": 4194304}, {"images_kwargs": {"max_pixels": 2097152}}, 2097152),
        (
            {"max_pixels": 4194304},
            {"images_kwargs": {"size": {"longest_edge": 2097152}}},
            2097152,
        ),
        ({"images_kwargs": {"max_pixels": 4194304}}, {"max_pixels": 2097152}, 2097152),
        (
            {"images_kwargs": {"size": {"longest_edge": 4194304}}},
            {"size": {"longest_edge": 2097152}},
            2097152,
        ),
        # As upstream, aliases are completed in the request only: within the
        # operator kwargs the HF processor lets max_pixels win over size.
        (
            {
                "max_pixels": 4194304,
                "images_kwargs": {"size": {"longest_edge": 2097152}},
            },
            {},
            4194304,
        ),
        (
            {},
            {
                "max_pixels": 4194304,
                "images_kwargs": {"size": {"longest_edge": 2097152}},
            },
            2097152,
        ),
        # A request min_pixels keeps the operator's max_pixels.
        ({"images_kwargs": {"max_pixels": 4194304}}, {"min_pixels": 32768}, 4194304),
    ],
)
def test_flat_and_scoped_precedence(info_factory, operator, request_kwargs, expected):
    info = info_factory(operator)
    assert _max_pixels(info, request_kwargs) == expected
    side = 2048 if expected == 4194304 else 1448
    grid = _grid(info, Image.new("RGB", (2048, 2048)), request_kwargs)[0]
    assert grid[1] * grid[2] * 16**2 <= expected
    assert grid[1] * 16 >= side - 32


@pytest.mark.parametrize(
    "width,height,grid,tokens",
    [
        (2048, 2048, [1, 64, 64], 1024),
        (4032, 3024, [1, 54, 72], 972),
        (1920, 1080, [1, 48, 84], 1008),
        (1024, 1024, [1, 64, 64], 1024),
        (800, 600, [1, 38, 50], 475),
    ],
)
def test_real_image_grid(info_factory, width, height, grid, tokens):
    info = info_factory({})
    # Nonuniform pixels also exercise the bitwise comparison below.
    image = Image.fromarray(
        np.random.default_rng(42).integers(0, 256, (height, width, 3), dtype=np.uint8)
    )
    result = _process(info, image)
    assert result.image_grid_thw.tolist() == [grid]
    assert result.pixel_values.shape == (tokens * 4, 1536)
    assert grid[1] * grid[2] * 16**2 <= 1048576
    assert (
        info.get_num_image_tokens(
            image_width=width,
            image_height=height,
            image_processor=info.get_image_processor(),
            mm_kwargs={},
        )
        == tokens
    )
    if width * height <= 1048576:
        old_result = _process(info_factory({"max_pixels": 16777216}), image)
        assert torch.equal(result.pixel_values, old_result.pixel_values)
        assert torch.equal(result.input_ids, old_result.input_ids)


def test_dummy_profile(info_factory):
    dummy = Qwen3VLDummyInputsBuilder(info_factory({})).get_dummy_mm_data(
        seq_len=524288,
        mm_counts={"image": 1},
        mm_options={},
    )
    assert dummy["image"][0].size == (1024, 1024)


def _admitted(info, tokens):
    # Image-only launch: the encoder cache is sized from the image estimate.
    scheduler = SchedulerConfig(
        max_num_batched_tokens=512,
        max_num_seqs=8,
        max_model_len=4096,
        is_encoder_decoder=False,
    )
    limits = info.get_mm_max_tokens_per_item(4096, {"image": 1})
    _, cache_size = compute_mm_encoder_budget(scheduler, {"image": limits["image"]})
    return tokens <= cache_size


@pytest.mark.parametrize(
    "kwargs,size,grid",
    [
        # Rounding turns this 199.5:1 image into a 64 x 15,968 grid.
        ({}, (80, 15960), [1, 998, 4]),
        ({"images_kwargs": {"do_resize": False}}, (64, 16384), [1, 1024, 4]),
        ({"images_kwargs": {"do_resize": False}}, (32, 32768), [1, 2048, 2]),
        # Without resizing the HF processor neither scales nor checks the
        # image, so anything the media loader accepts must be admitted.
        ({"images_kwargs": {"do_resize": False}}, (4096, 4096), [1, 256, 256]),
    ],
)
def test_long_image_fits_startup_budget(info_factory, kwargs, size, grid):
    info = info_factory(kwargs)
    result = _grid(info, Image.new("RGB", size))
    assert result == [grid]
    assert _admitted(info, grid[1] * grid[2] // 4)


def test_video_default(info_factory):
    info = info_factory({})
    p = info.get_hf_processor()
    assert p.image_processor.size["longest_edge"] == 16777216
    assert p.video_processor.size == {"longest_edge": 25165824, "shortest_edge": 4096}
    videos = info._merge_and_resolve_mm_processor_kwargs({})["videos_kwargs"]
    assert videos["size"] == {"longest_edge": 4194304, "shortest_edge": 4096}
    # Eight frames of about 0.5 MP: the startup estimate and a real video,
    # which keeps four temporal positions.
    assert info.get_max_video_tokens(524288, {"video": 1}) == 2048
    t, h, w = _video_grid(info, 8, 1088, 1920)[0]
    assert t == 4
    assert t * h * w // 4 <= 2048
    # The checkpoint's budget, set explicitly or with video resizing off.
    info = info_factory({"videos_kwargs": {"max_pixels": 25165824}})
    assert info.get_max_video_tokens(524288, {"video": 1}) == 12288
    info = info_factory({"videos_kwargs": {"do_resize": False}})
    assert info.get_max_video_tokens(524288, {"video": 1}) == 12288
    # With resizing off a video keeps its size even under a smaller pixel
    # limit (resized it would give 1,944 rows): 4 frames of 1920x2560 give
    # 9,600 rows. That is over a request budget of 8,192, but the encoder
    # budget rises to the largest item and admits it.
    small = {"videos_kwargs": {"max_pixels": 4194304}}
    t, h, w = _video_grid(info, 4, 1920, 2560, small)[0]
    rows = t * h * w // 4
    assert rows == 9600
    scheduler = SchedulerConfig(
        max_num_batched_tokens=8192,
        max_num_seqs=8,
        max_model_len=32768,
        is_encoder_decoder=False,
    )
    estimate = info.get_mm_max_tokens_per_item(32768, {"video": 1})["video"]
    compute, cache_size = compute_mm_encoder_budget(scheduler, {"video": estimate})
    assert 8192 < rows <= min(compute, cache_size)


def test_request_override_does_not_leak(info_factory):
    info = info_factory({})
    image = Image.new("RGB", (2048, 2048))
    assert _grid(info, image, {"max_pixels": 4194304}) == [[1, 128, 128]]
    assert _grid(info, image) == [[1, 64, 64]]
    assert _max_pixels(info) == 1048576


def test_video_default_and_decode_limits():
    assert VideoMediaIO(ImageMediaIO()).num_frames == 16
    assert VideoMediaIO(ImageMediaIO(), num_frames=32).num_frames == 32
    assert envs.VLLM_MAX_IMAGE_PIXELS == 16777216
    assert envs.VLLM_MAX_VIDEO_FRAMES == 64


@pytest.mark.parametrize(
    "kwargs,request_kwargs,expected,source",
    [
        ({}, {}, 1048576, "default"),
        ({"max_pixels": 4194304}, {}, 4194304, "operator"),
        ({"max_pixels": 4194304}, {"max_pixels": 2097152}, 2097152, "request"),
    ],
)
def test_image_budget_log(
    info_factory, monkeypatch, kwargs, request_kwargs, expected, source
):
    logs = []
    monkeypatch.setattr(
        pixel_limits.logger, "info_once", lambda fmt, *args: logs.append(fmt % args)
    )
    info_factory(kwargs)._merge_and_resolve_mm_processor_kwargs(request_kwargs)
    # A flat max_pixels sets the video budget too.
    video = 4194304 if source == "default" else expected
    assert logs == [
        f"Qwen4Exp image max_pixels={expected} source={source}",
        f"Qwen4Exp video max_pixels={video} source={source}",
    ]


def test_text_tokenization_unchanged(info_factory):
    info = info_factory({})
    processor = Qwen3VLMultiModalProcessor(info, Qwen3VLDummyInputsBuilder(info))
    new = processor._call_hf_processor(
        prompt="example text", mm_data={}, mm_kwargs={}, tok_kwargs={}
    )
    old = info.get_hf_processor()(text="example text", return_tensors="pt")
    assert torch.equal(new.input_ids, old.input_ids)


def test_small_image_alignment_boundary(info_factory):
    # HF alignment can cross the new area budget even for a smaller source.
    image = Image.new("RGB", (977, 1073))
    new = _grid(info_factory({}), image)
    old = _grid(info_factory({"max_pixels": 16777216}), image)
    assert image.width * image.height <= 1048576
    assert old == [[1, 68, 62]]
    assert new == [[1, 66, 60]]


@pytest.mark.parametrize(
    "kwargs,tokens",
    [
        ({}, 1024),
        # Without resizing, VLLM_MAX_IMAGE_PIXELS bounds the image instead.
        ({"images_kwargs": {"do_resize": False}}, 16384),
        ({"max_pixels": 4194304}, 4096),
        ({"max_pixels": 16777216}, 16384),
        ({"images_kwargs": {"do_resize": False, "max_pixels": 4194304}}, 16384),
    ],
)
def test_startup_estimate_matches_dummy_image(info_factory, kwargs, tokens):
    # The profiled dummy image produces exactly the estimated token count.
    info = info_factory(kwargs)
    assert info.get_max_image_tokens() == tokens
    size = info.get_image_size_with_most_features()
    grid = _grid(info, Image.new("RGB", tuple(size)))[0]
    assert grid[1] * grid[2] // 4 == tokens


def _limit_config(architecture, limits):
    mm_config = MultiModalConfig(limit_per_prompt=limits)
    return SimpleNamespace(architectures=[architecture], multimodal_config=mm_config)


@pytest.mark.parametrize(
    "architecture,images",
    [
        ("Qwen4ExpForConditionalGeneration", 128),
        ("Qwen4MoeForConditionalGeneration", 128),
        ("HYV4FlashVLForConditionalGeneration", 16),
    ],
)
@pytest.mark.parametrize(
    "limits,expected,sources",
    [
        ({}, (None, 1), ("default", "default")),
        ({"image": 4}, (4, 1), ("operator", "default")),
        ({"video": 0}, (None, 0), ("default", "operator")),
    ],
)
def test_default_mm_limits(
    monkeypatch, architecture, images, limits, expected, sources
):
    expected = (expected[0] or images, expected[1])
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    logs = []
    monkeypatch.setattr(
        vllm_config.logger, "info_once", lambda fmt, *args: logs.append(fmt % args)
    )
    model_config = _limit_config(architecture, limits)
    vllm_config._apply_default_mm_limits(model_config)
    mm_config = model_config.multimodal_config
    assert (
        mm_config.get_limit_per_prompt("image"),
        mm_config.get_limit_per_prompt("video"),
    ) == expected
    frames = [] if images == 16 else ["Multimodal video num_frames=8 source=default"]
    assert logs == [
        f"Multimodal limit image={expected[0]} source={sources[0]}",
        f"Multimodal limit video={expected[1]} source={sources[1]}",
        *frames,
    ]
    assert mm_config.media_io_kwargs == (
        {} if images == 16 else {"video": {"num_frames": 8}}
    )


@pytest.mark.parametrize(
    "media_io_kwargs,expected",
    [
        ({"video": {"num_frames": 16}}, {"video": {"num_frames": 16}}),
        ({"video": {"fps": 2}}, {"video": {"fps": 2, "num_frames": 8}}),
    ],
)
def test_profile_video_frames_keep_an_operator_value(
    monkeypatch, media_io_kwargs, expected
):
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    model_config = _limit_config("Qwen4ExpForConditionalGeneration", {})
    model_config.multimodal_config.media_io_kwargs = media_io_kwargs
    vllm_config._apply_default_mm_limits(model_config)
    assert model_config.multimodal_config.media_io_kwargs == expected


@pytest.mark.parametrize("cpu_encoder_only,expected", [(True, 128), (False, 8)])
def test_cpu_encoder_takes_the_inference_defaults(
    monkeypatch, cpu_encoder_only, expected
):
    """Without --limit-mm-per-prompt, a 9-image request must pass the encoder.

    serve-epd forwards only explicit options, so a CPU encoder instance has to
    reach the same default as the CUDA inference server.
    """
    monkeypatch.setattr(current_platform, "is_cuda", lambda: False)
    model_config = _limit_config("Qwen4ExpForConditionalGeneration", {})
    vllm_config._apply_default_mm_limits(model_config, cpu_encoder_only)
    mm_config = model_config.multimodal_config
    assert mm_config.get_limit_per_prompt("image") == expected
    if cpu_encoder_only:
        assert mm_config.get_limit_per_prompt("image") >= 9
        assert mm_config.get_limit_per_prompt("video") == 1


def test_other_models_keep_mm_limits(monkeypatch):
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    model_config = _limit_config("Qwen3VLForConditionalGeneration", {})
    vllm_config._apply_default_mm_limits(model_config)
    assert model_config.multimodal_config.limit_per_prompt == {}


def test_request_item_ceiling_holds_the_profile_counts():
    """The raw-media item ceiling does not refuse a request within the counts."""
    from vllm.revolta_profiles import REVOLTA_MODEL_PROFILES

    for profile in set(REVOLTA_MODEL_PROFILES.values()):
        if counts := profile.mm_limits_default():
            assert sum(counts.values()) <= envs.VLLM_MAX_MEDIA_REQUEST_ITEMS


def _video_call(info, frames, height, width, request=None, sample=False, fps=2.0):
    """Run the video through the model's real HF processor call.

    With sample, the processor samples the frames itself, as for a short file
    the loader reads whole (at its 2 fps it keeps every frame of a 2 fps file).
    """
    processor = Qwen3VLMultiModalProcessor(info, Qwen3VLDummyInputsBuilder(info))
    metadata = dict(
        fps=fps if sample else 8.0,
        total_num_frames=frames,
        frames_indices=list(range(frames)),
        do_sample_frames=sample,
    )
    video = np.zeros((frames, height, width, 3), dtype=np.uint8)
    result = processor._call_hf_processor(
        prompt="<|vision_start|><|video_pad|><|vision_end|>",
        mm_data={"videos": [(video, metadata)]},
        mm_kwargs=request or {},
        tok_kwargs={},
    )
    return result


def _video_grid(info, frames, height, width, request=None, sample=False):
    return _video_call(info, frames, height, width, request, sample)[
        "video_grid_thw"
    ].tolist()


@pytest.mark.parametrize(
    "operator,request_kwargs",
    [
        ({"videos_kwargs": {"max_pixels": 8388608}}, {}),
        ({"max_pixels": 8388608}, {}),
        (
            {"videos_kwargs": {"max_pixels": 1048576}},
            {"videos_kwargs": {"size": {"longest_edge": 8388608}}},
        ),
        ({}, {"videos_kwargs": {"max_pixels": 8388608}}),
    ],
)
def test_video_pixel_alias_reaches_processor(info_factory, operator, request_kwargs):
    # The min/max_pixels aliases are folded into size once; HF must not get
    # them back from the configured kwargs.
    expected = _video_grid(
        info_factory({"videos_kwargs": {"size": {"longest_edge": 8388608}}}),
        4,
        2048,
        2048,
    )
    assert expected != _video_grid(info_factory({}), 4, 2048, 2048)
    assert _video_grid(info_factory(operator), 4, 2048, 2048, request_kwargs) == (
        expected
    )


def test_video_pixel_alias_dummy_profile(info_factory):
    info = info_factory({"videos_kwargs": {"max_pixels": 4194304}})
    processor = Qwen3VLMultiModalProcessor(info, Qwen3VLDummyInputsBuilder(info))
    dummy = processor.dummy_inputs.get_dummy_mm_data(
        seq_len=524288, mm_counts={"video": 1}, mm_options={}
    )
    result = processor._call_hf_processor(
        prompt="<|vision_start|><|video_pad|><|vision_end|>",
        mm_data={"videos": dummy["video"]},
        mm_kwargs={},
        tok_kwargs={},
    )
    t, h, w = result["video_grid_thw"][0].tolist()
    assert t * h * w * 16**2 * 2 <= 4194304


@pytest.mark.parametrize(
    "image_pixels,decode_bytes,tokens",
    [
        (16777216, 536870912, 16384),
        # 0 disables the per-image limit; the request decode budget remains.
        (0, 536870912, 131072),
        (0, 33554432, 8192),
        # With both disabled, the checkpoint's own max_pixels.
        (0, 0, 16384),
    ],
)
def test_no_resize_estimate_follows_loader_limits(
    info_factory, monkeypatch, image_pixels, decode_bytes, tokens
):
    monkeypatch.setattr(envs, "VLLM_MAX_IMAGE_PIXELS", image_pixels)
    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", decode_bytes)
    info = info_factory({"images_kwargs": {"do_resize": False}})
    assert info.get_max_image_tokens() == tokens


def test_no_resize_checkpoint_size_ignores_configured_max_pixels(
    info_factory, monkeypatch
):
    # With both loader limits disabled, a configured max_pixels does not
    # bound an image that is not resized.
    monkeypatch.setattr(envs, "VLLM_MAX_IMAGE_PIXELS", 0)
    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", 0)
    info = info_factory({"images_kwargs": {"do_resize": False}, "max_pixels": 4194304})
    assert info.get_max_image_tokens() == 16384


@pytest.mark.parametrize("modality", ["image", "video"])
def test_configured_text_kwargs_with_tokenizer_kwargs(info_factory, modality):
    # The dummy inputs pass a flat truncation=False; a configured
    # text_kwargs.truncation must not reach HF a second time.
    info = info_factory({"text_kwargs": {"truncation": False}})
    processor = Qwen3VLMultiModalProcessor(info, Qwen3VLDummyInputsBuilder(info))
    inputs = processor.dummy_inputs.get_dummy_processor_inputs(
        seq_len=524288, mm_counts={modality: 1}, mm_options={}
    )
    assert inputs.tokenization_kwargs == {"truncation": False}
    result = processor.apply(inputs, timing_ctx=TimingContext(enabled=False))
    assert result["mm_kwargs"].get_data()[f"{modality}_grid_thw"].shape == (1, 3)

    # A normal request with the same configured kwargs.
    image = Image.new("RGB", (512, 512))
    result = processor.apply(
        ProcessorInputs(
            prompt="<|vision_start|><|image_pad|><|vision_end|>",
            mm_data_items=info.parse_mm_data({"image": [image]}),
            hf_processor_mm_kwargs={"images_kwargs": {"max_pixels": 65536}},
        ),
        timing_ctx=TimingContext(enabled=False),
    )
    assert result["mm_kwargs"].get_data()["image_grid_thw"].tolist() == [[1, 16, 16]]


def test_raw_prompt_with_return_tensors(info_factory):
    # A raw prompt with tokenization_kwargs return_tensors reaches HF once.
    info = info_factory({})
    processor = Qwen3VLMultiModalProcessor(info, Qwen3VLDummyInputsBuilder(info))
    image = Image.new("RGB", (512, 512))
    result = processor.apply(
        ProcessorInputs(
            prompt="<|vision_start|><|image_pad|><|vision_end|>",
            mm_data_items=info.parse_mm_data({"image": [image]}),
            hf_processor_mm_kwargs={"images_kwargs": {"max_pixels": 65536}},
            tokenization_kwargs={"return_tensors": "pt"},
        ),
        timing_ctx=TimingContext(enabled=False),
    )
    assert result["mm_kwargs"].get_data()["image_grid_thw"].tolist() == [[1, 16, 16]]


@pytest.mark.parametrize("sample", [False, True])
@pytest.mark.parametrize("frames", range(1, 10))
def test_odd_frame_counts_stay_within_the_estimate(info_factory, frames, sample):
    # Padded after resizing, 5 frames of 1024x1024 took 3,072 rows with
    # Transformers 5.24.1; padded before, every count fits.
    for operator in ({}, {"videos_kwargs": {"max_pixels": 8388608}}):
        info = info_factory(operator)
        estimate = info.get_max_video_tokens(524288, {"video": 1})
        for height, width in [(1088, 1920), (1024, 1024), (768, 1120)]:
            t, h, w = _video_grid(info, frames, height, width, sample=sample)[0]
            assert t == (frames + 1) // 2
            assert t * h * w // 4 <= estimate


def test_odd_frame_padding_matches_the_processor_padding(info_factory):
    # Unresized, padding first gives the same pixels as the processor's own.
    padded = info_factory({}).get_hf_processor().video_processor
    plain = copy.copy(padded)
    plain.__class__ = Qwen3VLVideoProcessor
    video = np.random.default_rng(0).integers(0, 256, (5, 64, 64, 3), np.uint8)
    metadata = VideoMetadata(
        total_num_frames=5, fps=8.0, frames_indices=[0, 1, 2, 3, 4]
    )
    a, b = (
        p(videos=[video], video_metadata=[metadata], do_sample_frames=False)
        for p in (padded, plain)
    )
    assert a["video_grid_thw"].tolist() == b["video_grid_thw"].tolist() == [[3, 4, 4]]
    assert torch.equal(a["pixel_values_videos"], b["pixel_values_videos"])


def test_sampled_odd_frame_count_keeps_one_timestamp_per_pair(info_factory):
    # A 4 fps file of 10 frames: the processor samples 5 at 2 fps, padded to 6.
    result = _video_call(info_factory({}), 10, 1024, 1024, sample=True, fps=4.0)
    ((t, h, w),) = result["video_grid_thw"].tolist()
    assert t == 3 and t * h * w // 4 <= 2048
    timestamps = result["timestamps"][0]
    assert len(timestamps) == t and timestamps == sorted(timestamps)


def _ec_config(
    architecture, ec_transfer_config=None, language_model_only=False, limits=None
):
    model_config = _limit_config(architecture, limits or {})
    model_config.multimodal_config.language_model_only = language_model_only
    model_config.max_model_len = 524288
    model_config.dtype = torch.float16
    model_config.get_inputs_embeds_size = lambda: 2560
    return SimpleNamespace(
        model_config=model_config, ec_transfer_config=ec_transfer_config
    )


@pytest.mark.parametrize(
    "architecture",
    ["Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration"],
)
def test_profile_caches_encoder_outputs_in_eccpu(monkeypatch, architecture):
    """Flash-Next and Qwen4-35B-A3B default to an ec_both ECCPUConnector
    without NIXL, equal to writing it out: one 512K prompt's outputs (2.5
    GiB) rounded up to 3 GiB, plus 1 GiB."""
    from vllm.config.ec_transfer import ECTransferConfig
    from vllm.v1.worker.gpu.mm.encoder_cache import uses_host_encoder_cache

    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    cfg = _ec_config(architecture)
    vllm_config._apply_default_ec_cache(cfg)
    explicit = ECTransferConfig(
        ec_connector="ECCPUConnector",
        ec_role="ec_both",
        ec_connector_extra_config={"ec_cpu_bytes": 4 << 30},
    )
    default = cfg.ec_transfer_config
    fields = lambda c: {  # noqa: E731
        k: v
        for k, v in vars(c).items()
        if k not in ("engine_id", "local_cache_default")
    }
    assert fields(default) == fields(explicit)
    assert default.local_cache_default and not explicit.local_cache_default
    assert uses_host_encoder_cache(cfg)


def test_explicit_ec_config_wins(monkeypatch):
    from vllm.config.ec_transfer import ECTransferConfig

    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    explicit = ECTransferConfig(
        ec_connector="ECCPUConnector",
        ec_role="ec_consumer",
        ec_connector_extra_config={"ec_cpu_bytes": 8 << 30},
    )
    cfg = _ec_config("Qwen4ExpForConditionalGeneration", explicit)
    vllm_config._apply_default_ec_cache(cfg)
    assert cfg.ec_transfer_config is explicit


@pytest.mark.parametrize(
    "architecture,language_model_only,limits",
    [
        ("HYV4FlashVLForConditionalGeneration", False, None),
        ("Qwen3VLForConditionalGeneration", False, None),
        ("Qwen4ExpForConditionalGeneration", True, None),
        # The same text-only start, written as limits of 0.
        ("Qwen4ExpForConditionalGeneration", False, {"image": 0, "video": 0}),
        ("Qwen4MoeForConditionalGeneration", False, {"image": 0, "video": 0}),
    ],
)
def test_no_ec_default_without_profile_or_images(
    monkeypatch, architecture, language_model_only, limits
):
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    cfg = _ec_config(
        architecture, language_model_only=language_model_only, limits=limits
    )
    vllm_config._apply_default_ec_cache(cfg)
    assert cfg.ec_transfer_config is None


def test_ec_default_with_images_only(monkeypatch):
    """Video off still leaves images to cache."""
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    cfg = _ec_config("Qwen4ExpForConditionalGeneration", limits={"video": 0})
    vllm_config._apply_default_ec_cache(cfg)
    assert cfg.ec_transfer_config.ec_role == "ec_both"


@pytest.mark.parametrize("enable_mm_embeds", [False, True])
def test_default_ec_cache_takes_no_remote_embedding_inputs(
    monkeypatch, enable_mm_embeds
):
    """The default ECCPU cache has no remote producer: the frontend keeps
    refusing embedding inputs (and metadata-only ones) unless
    --enable-mm-embeds is given, and then still requires the tensors."""
    from vllm.config import VllmConfig
    from vllm.entrypoints.chat_utils import AsyncMultiModalContentParser

    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    cfg = _ec_config("Qwen4ExpForConditionalGeneration")
    mm_config = cfg.model_config.multimodal_config
    mm_config.enable_mm_embeds = enable_mm_embeds
    cfg.kv_transfer_config = None
    vllm_config._apply_default_ec_cache(cfg)
    VllmConfig._resolve_mm_embedding_inputs(cfg)
    assert mm_config.allow_missing_mm_embeddings is False
    assert mm_config.enable_mm_embeds is enable_mm_embeds
    if not enable_mm_embeds:
        parser = SimpleNamespace(
            model_config=SimpleNamespace(get_multimodal_config=lambda: mm_config)
        )
        with pytest.raises(ValueError, match="--enable-mm-embeds"):
            AsyncMultiModalContentParser.parse_image_embeds(parser, None)


@pytest.mark.parametrize("role", ["ec_consumer", "ec_both"])
def test_explicit_ec_consumer_takes_metadata_only_embeddings(monkeypatch, role):
    from vllm.config import VllmConfig
    from vllm.config.ec_transfer import ECTransferConfig

    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    explicit = ECTransferConfig(ec_connector="ECCPUConnector", ec_role=role)
    cfg = _ec_config("Qwen4ExpForConditionalGeneration", explicit)
    cfg.kv_transfer_config = None
    vllm_config._apply_default_ec_cache(cfg)
    VllmConfig._resolve_mm_embedding_inputs(cfg)
    mm_config = cfg.model_config.multimodal_config
    assert mm_config.allow_missing_mm_embeddings is True
    assert mm_config.enable_mm_embeds is True
