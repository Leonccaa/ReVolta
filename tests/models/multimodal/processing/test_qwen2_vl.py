# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from copy import deepcopy
from types import SimpleNamespace

import pytest
from packaging.version import Version
from transformers import __version__ as TRANSFORMERS_VERSION

from vllm.config.multimodal import MultiModalConfig
from vllm.model_executor.models.qwen2_vl import Qwen2VLProcessingInfo
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.processing.context import InputProcessingContext

from ....conftest import ImageTestAssets
from ...utils import build_model_context


@pytest.mark.parametrize(
    ("mm_kwargs", "expected"),
    [
        (
            {"size": {"shortest_edge": 64, "longest_edge": 1024}},
            {
                "size": {"shortest_edge": 64, "longest_edge": 1024},
                "min_pixels": 64,
                "max_pixels": 1024,
            },
        ),
        (
            {"min_pixels": 64, "max_pixels": 1024},
            {
                "min_pixels": 64,
                "max_pixels": 1024,
                "size": {"shortest_edge": 64, "longest_edge": 1024},
            },
        ),
        (
            {
                "size": {"shortest_edge": 64, "longest_edge": 1024},
                "min_pixels": 128,
                "max_pixels": 2048,
            },
            {
                "size": {"shortest_edge": 64, "longest_edge": 1024},
                "min_pixels": 128,
                "max_pixels": 2048,
            },
        ),
        (
            {
                "min_pixels": None,
                "size": {"shortest_edge": 0},
                "images_kwargs": {"max_pixels": 4096},
                "videos_kwargs": {"size": {"longest_edge": 8192}},
            },
            {
                "min_pixels": None,
                "size": {"shortest_edge": 0},
                "images_kwargs": {
                    "max_pixels": 4096,
                    "size": {"longest_edge": 4096},
                },
                "videos_kwargs": {
                    "size": {"longest_edge": 8192},
                    "max_pixels": 8192,
                },
            },
        ),
        (
            {"min_pixels": 0},
            {"min_pixels": 0, "size": {"shortest_edge": 0}},
        ),
        (
            {"size": None, "min_pixels": 64},
            {"size": {"shortest_edge": 64}, "min_pixels": 64},
        ),
    ],
)
def test_complete_mm_processor_size_aliases(
    mm_kwargs: dict[str, object],
    expected: dict[str, object],
) -> None:
    original = deepcopy(mm_kwargs)

    actual = Qwen2VLProcessingInfo._complete_mm_processor_size_aliases(mm_kwargs)

    assert actual == expected
    assert mm_kwargs == original


def test_merge_and_resolve_mm_processor_kwargs_preserves_request_alias_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mm_config = MultiModalConfig(
        mm_processor_kwargs={
            "images_kwargs": {"min_pixels": 64},
        },
    )
    model_config = SimpleNamespace(get_multimodal_config=lambda: mm_config)
    ctx = InputProcessingContext(model_config, tokenizer=None)  # type: ignore[arg-type]
    info = Qwen2VLProcessingInfo(ctx)
    monkeypatch.setattr(
        info,
        "get_supported_mm_processor_kwargs",
        lambda: {"images_kwargs": {"size", "min_pixels"}},
    )

    assert info._merge_and_resolve_mm_processor_kwargs(
        {"size": {"shortest_edge": 128}}
    ) == {
        "images_kwargs": {
            "size": {"shortest_edge": 128},
            "min_pixels": 128,
        },
    }


@pytest.mark.parametrize(
    ("mm_kwargs", "default_size", "expected"),
    [
        (
            {},
            {"shortest_edge": 32, "longest_edge": 1024},
            {"shortest_edge": 32, "longest_edge": 1024},
        ),
        (
            {"size": {"shortest_edge": 64}},
            {"shortest_edge": 32, "longest_edge": 1024},
            {"shortest_edge": 64, "longest_edge": 1024},
        ),
        (
            {
                "size": {"shortest_edge": 64, "longest_edge": 2048},
                "min_pixels": 128,
                "max_pixels": 4096,
            },
            {"shortest_edge": 32, "longest_edge": 1024},
            {"shortest_edge": 128, "longest_edge": 4096},
        ),
        (
            {
                "size": {"shortest_edge": 64},
                "max_pixels": 4096,
            },
            None,
            {"shortest_edge": 64, "longest_edge": 4096},
        ),
        (
            {
                "size": {"shortest_edge": 64, "longest_edge": 2048},
                "min_pixels": None,
                "max_pixels": 0,
            },
            {"shortest_edge": 32, "longest_edge": 1024},
            {"shortest_edge": 64, "longest_edge": 0},
        ),
    ],
)
def test_get_vision_size(
    mm_kwargs: dict[str, object],
    default_size: dict[str, object] | None,
    expected: dict[str, object],
) -> None:
    original_mm_kwargs = {
        key: dict(value) if isinstance(value, dict) else value
        for key, value in mm_kwargs.items()
    }
    original_default_size = dict(default_size) if default_size is not None else None

    actual = Qwen2VLProcessingInfo._get_vision_size(
        mm_kwargs,
        default_size=default_size,
    )

    assert actual == expected
    assert mm_kwargs == original_mm_kwargs
    assert default_size == original_default_size


@pytest.mark.parametrize(
    ("modality", "scope"),
    [
        ("image", "images_kwargs"),
        ("video", "videos_kwargs"),
    ],
)
def test_get_vision_info_reads_merged_modality_scope(
    monkeypatch: pytest.MonkeyPatch,
    modality: str,
    scope: str,
) -> None:
    vision_config = SimpleNamespace(
        patch_size=14,
        spatial_merge_size=2,
        temporal_patch_size=2,
    )
    ctx = SimpleNamespace(
        get_hf_config=lambda *_: SimpleNamespace(vision_config=vision_config)
    )
    info = Qwen2VLProcessingInfo(ctx)
    merged = {
        "images_kwargs": {"size": {"shortest_edge": 111}},
        "videos_kwargs": {"size": {"shortest_edge": 222}},
    }
    monkeypatch.setattr(
        info,
        "_merge_and_resolve_mm_processor_kwargs",
        lambda _: merged,
    )

    seen: list[dict[str, object]] = []

    def get_size(
        mm_kwargs: dict[str, object],
        default_size: dict[str, object] | None = None,
    ) -> dict[str, object]:
        seen.append(mm_kwargs)
        return dict(default_size or {})

    monkeypatch.setattr(info, "_get_vision_size", get_size)
    image_processor = SimpleNamespace(size={"shortest_edge": 32, "longest_edge": 1024})

    info._get_vision_info(
        image_width=28,
        image_height=28,
        num_frames=2,
        do_resize=False,
        image_processor=image_processor,
        mm_kwargs={},
        modality=modality,  # type: ignore[arg-type]
    )

    assert seen == [merged[scope]]


@pytest.mark.parametrize("model_id", ["Qwen/Qwen2-VL-2B-Instruct"])
@pytest.mark.parametrize(
    ("mm_processor_kwargs", "expected_toks_per_img", "expected_pixels_shape"),
    [
        ({}, 1426, (5704, 1176)),
        ({"min_pixels": 64**2, "max_pixels": 512**2}, 330, (1320, 1176)),
        (
            {
                "size": {
                    "shortest_edge": 64**2,
                    "longest_edge": 512**2,
                },
            },
            330,
            (1320, 1176),
        ),
    ],
)
@pytest.mark.parametrize("num_imgs", [1, 2])
@pytest.mark.parametrize("kwargs_on_init", [True, False])
def test_processor_override(
    image_assets: ImageTestAssets,
    model_id: str,
    mm_processor_kwargs: dict[str, object],
    expected_toks_per_img: int,
    expected_pixels_shape: tuple[int, int],
    num_imgs: int,
    kwargs_on_init: bool,
):
    """Ensure Qwen2VLMultiModalProcessor handles min/max pixels properly."""
    if (
        Version(TRANSFORMERS_VERSION) < Version("5.2.0")
        and "size" in mm_processor_kwargs
    ):
        pytest.skip("`size` ignored by `Qwen2VLProcessor.__call__`")

    ctx = build_model_context(
        model_id,
        mm_processor_kwargs=mm_processor_kwargs if kwargs_on_init else None,
        limit_mm_per_prompt={"image": num_imgs},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    tokenizer = processor.info.get_tokenizer()
    hf_processor_mm_kwargs = {} if kwargs_on_init else mm_processor_kwargs

    # Build the image str / prompt based on the number of images we pass
    prompt = "<|vision_start|><|image_pad|><|vision_end|>" * num_imgs
    mm_data = {"image": [image_assets[0].pil_image] * num_imgs}

    processed_inputs = processor(
        prompt,
        mm_items=processor.info.parse_mm_data(mm_data),
        hf_processor_mm_kwargs=hf_processor_mm_kwargs,
    )

    # Ensure we have the right number of placeholders per num_crops size
    hf_processor = processor.info.get_hf_processor(**hf_processor_mm_kwargs)
    image_token_id = tokenizer.convert_tokens_to_ids(hf_processor.image_token)
    img_tok_count = processed_inputs["prompt_token_ids"].count(image_token_id)
    pixel_shape = processed_inputs["mm_kwargs"].get_data()["pixel_values"].shape

    assert img_tok_count == expected_toks_per_img * num_imgs
    assert pixel_shape[0] == expected_pixels_shape[0] * num_imgs
    assert pixel_shape[1] == expected_pixels_shape[1]


@pytest.mark.parametrize("model_id", ["Qwen/Qwen2-VL-2B-Instruct"])
@pytest.mark.parametrize(
    "mm_processor_kwargs",
    [
        {"min_pixels": 28 * 28, "max_pixels": 1280 * 28 * 28},
        {"min_pixels": 28 * 28, "max_pixels": 1283 * 28 * 28},
        {"size": {"shortest_edge": 28 * 28, "longest_edge": 1280 * 28 * 28}},
        {"size": {"shortest_edge": 28 * 28, "longest_edge": 1283 * 28 * 28}},
    ],
)
def test_get_image_size_with_most_features(
    image_assets: ImageTestAssets,
    model_id: str,
    mm_processor_kwargs: dict[str, object],
):
    if (
        Version(TRANSFORMERS_VERSION) < Version("5.2.0")
        and "size" in mm_processor_kwargs
    ):
        pytest.skip("`size` ignored by `Qwen2VLProcessor.__call__`")

    ctx = build_model_context(
        model_id,
        mm_processor_kwargs=mm_processor_kwargs,
        limit_mm_per_prompt={"image": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)

    hf_processor = processor.info.get_hf_processor(**mm_processor_kwargs)
    merge_size = processor.info.get_hf_config().vision_config.spatial_merge_size

    max_image_size = processor.info.get_image_size_with_most_features()
    max_tokens = processor.info.get_num_image_tokens(
        image_width=max_image_size.width,
        image_height=max_image_size.height,
        image_processor=hf_processor.image_processor,
        mm_kwargs=mm_processor_kwargs,
    )

    prompt = "<|vision_start|><|image_pad|><|vision_end|>"
    for asset in image_assets:
        mm_data = {"image": [asset.pil_image]}
        processed_inputs = processor(
            prompt,
            mm_items=processor.info.parse_mm_data(mm_data),
            hf_processor_mm_kwargs=mm_processor_kwargs,
        )
        grid_thw = processed_inputs["mm_kwargs"].get_data()["image_grid_thw"].tolist()
        t, h, w = grid_thw[0]
        tokens = (t * h * w) // (merge_size**2)
        assert tokens < max_tokens


@pytest.mark.parametrize("model_id", ["Qwen/Qwen2-VL-2B-Instruct"])
@pytest.mark.parametrize(
    "request_kwargs",
    [
        {"images_kwargs": {"size": {"shortest_edge": 3136, "longest_edge": 512**2}}},
        {"images_kwargs": {"max_pixels": 512**2}},
    ],
)
def test_request_size_alias_reaches_processor(
    image_assets: ImageTestAssets,
    model_id: str,
    request_kwargs: dict[str, object],
):
    """A request `size` overrides a configured `max_pixels` in real processing,
    as the equivalent `max_pixels` does, and matches the estimate."""
    ctx = build_model_context(
        model_id,
        mm_processor_kwargs={"max_pixels": 1024**2},
        limit_mm_per_prompt={"image": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    info = processor.info
    image = image_assets[0].pil_image

    # The HF call made for items missing from the processing cache.
    processed = processor._apply_hf_processor_mm_only(
        mm_items=info.parse_mm_data({"image": [image]}),
        hf_processor_mm_kwargs=request_kwargs,
        tokenization_kwargs={},
    )
    hf_processor = info.get_hf_processor()
    tokens = int(processed["image_grid_thw"].prod()) // 4

    assert tokens == 330
    assert tokens == info.get_num_image_tokens(
        image_width=image.width,
        image_height=image.height,
        image_processor=hf_processor.image_processor,
        mm_kwargs=request_kwargs,
    )


@pytest.mark.parametrize("model_id", ["Qwen/Qwen2.5-VL-3B-Instruct"])
def test_configured_text_kwargs_with_tokenizer_kwargs(
    image_assets: ImageTestAssets,
    model_id: str,
):
    """A configured `text_kwargs.truncation` and the flat `truncation` of the
    dummy inputs reach the HF processor once."""
    ctx = build_model_context(
        model_id,
        mm_processor_kwargs={"text_kwargs": {"truncation": False}},
        limit_mm_per_prompt={"image": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    info = processor.info

    dummy = MULTIMODAL_REGISTRY.get_dummy_mm_inputs(
        ctx.model_config, {"image": 1}, processor=processor
    )
    assert dummy["mm_kwargs"].get_data()["image_grid_thw"].shape == (1, 3)

    # A normal request, through the HF call made on a processing cache miss.
    processed = processor._apply_hf_processor_mm_only(
        mm_items=info.parse_mm_data({"image": [image_assets[0].pil_image]}),
        hf_processor_mm_kwargs={"images_kwargs": {"max_pixels": 512**2}},
        tokenization_kwargs={"truncation": False},
    )
    assert int(processed["image_grid_thw"].prod()) // 4 == 330
