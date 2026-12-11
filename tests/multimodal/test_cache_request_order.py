# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""P0 and P1 update the processor cache in the same order.

Both read a request's hits before inserting its misses, so an insert cannot
evict a hit of the same request before it is read, and both caches evict the
same items when images and videos are interleaved.
"""

import functools
from io import BytesIO

import numpy as np
import pytest
import torch
from PIL import Image

from vllm import envs
from vllm.config import ModelConfig
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache import (
    MultiModalCache,
    MultiModalProcessorSenderCache,
    MultiModalReceiverCache,
)
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.multimodal.media import ImageMediaIO
from vllm.multimodal.processing import ProcessorInputs, TimingContext
from vllm.multimodal.utils import argsort_mm_positions
from vllm.utils.mem_constants import GiB_bytes

pytestmark = pytest.mark.cpu_test

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
PLACEHOLDERS = {
    "image": "<|vision_start|><|image_pad|><|vision_end|>",
    "video": "<|vision_start|><|video_pad|><|vision_end|>",
}
# Keys starting with "v" are videos, all others images.
COLORS = {
    "a": (10, 20, 30),
    "b": (40, 50, 60),
    "c": (70, 80, 90),
    "x": (1, 2, 3),
    "y": (4, 5, 6),
}


def _png(color):
    out = BytesIO()
    Image.new("RGB", (56, 56), color).save(out, "PNG")
    return out.getvalue()


def _create(num_items: int):
    """A sender and a receiver cache that hold `num_items` items each."""
    model_config = ModelConfig(
        model=MODEL_ID,
        mm_processor_cache_gb=(num_items + 0.5) * _item_size() / GiB_bytes,
        limit_mm_per_prompt={"image": 4, "video": 2},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(
        model_config, cache=MultiModalProcessorSenderCache(model_config)
    )
    return processor, MultiModalReceiverCache(model_config)


def _apply(processor, keys: str):
    """Process a request of keyed items."""
    media_io = ImageMediaIO()  # one decode budget per request
    data: dict[str, list] = {"image": [], "video": []}
    uuids: dict[str, list[str]] = {"image": [], "video": []}
    for key in keys:
        modality = "video" if key.startswith("v") else "image"
        if modality == "video":
            item = np.full((2, 56, 56, 3), ord(key), dtype=np.uint8)
        else:
            item = media_io.load_bytes(_png(COLORS[key]))
        data[modality].append(item)
        uuids[modality].append(key)
    data = {m: items for m, items in data.items() if items}
    inputs = ProcessorInputs(
        "".join(PLACEHOLDERS["video" if k.startswith("v") else "image"] for k in keys),
        processor.info.parse_mm_data(data, validate=False),
        {m: uuids[m] for m in data},
    )
    return processor.apply(inputs, TimingContext(enabled=False))


def _receive(receiver, output):
    """Feed P1 the way the engine does: items sorted by prompt position."""
    features = [
        MultiModalFeatureSpec(
            data=output["mm_kwargs"][modality][idx],
            modality=modality,
            identifier=output["mm_hashes"][modality][idx],
            mm_position=output["mm_placeholders"][modality][idx],
            mm_hash=output["mm_hashes"][modality][idx],
        )
        for modality, idx in argsort_mm_positions(output["mm_placeholders"])
    ]
    return receiver.get_and_update_features(features)


def _assert_mirrored(processor, receiver):
    assert list(processor.cache._cache.order) == list(receiver._cache.order)


@functools.cache
def _item_size() -> int:
    """Images and videos of this test differ in processed size by a few bytes."""
    model_config = ModelConfig(model=MODEL_ID, mm_processor_cache_gb=0)
    output = _apply(MULTIMODAL_REGISTRY.create_processor(model_config), "av")
    sizes = [
        MultiModalCache.get_item_size(item)
        for items in output["mm_kwargs"].values()
        for item in items
    ]
    assert max(sizes) - min(sizes) < 16, sizes
    return max(sizes)


def _uncached(keys: str):
    model_config = ModelConfig(
        model=MODEL_ID, mm_processor_cache_gb=0, limit_mm_per_prompt={"image": 4}
    )
    return _apply(MULTIMODAL_REGISTRY.create_processor(model_config), keys)


def test_conversation_larger_than_cache():
    """Every turn resends all earlier images; the cache holds two of them."""
    processor, receiver = _create(2)
    for keys in ("a", "ab", "abc", "abcx"):
        expected = _uncached(keys)
        actual = _apply(processor, keys)
        assert actual["prompt_token_ids"] == expected["prompt_token_ids"]
        assert actual["mm_placeholders"] == expected["mm_placeholders"]
        served = _receive(receiver, actual)
        for feature, item in zip(served, expected["mm_kwargs"]["image"]):
            torch.testing.assert_close(
                feature.data["pixel_values"].data,
                item["pixel_values"].data,
                rtol=0,
                atol=0,
            )
        _assert_mirrored(processor, receiver)


@pytest.mark.parametrize(
    ("warmup", "keys"),
    [
        # Hits a, b around a new video.
        ("ab", "avb"),
        # A new image before the hits v, a.
        ("va", "xva"),
    ],
)
def test_interleaved_modalities_stay_mirrored(warmup, keys):
    processor, receiver = _create(2)
    for request in (warmup, keys, "y", "v", warmup):
        _receive(receiver, _apply(processor, request))
        _assert_mirrored(processor, receiver)


def test_hits_are_not_decoded_again(monkeypatch):
    """`c, a, b` decodes only c when a and b are cached."""
    monkeypatch.setattr(
        envs, "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", 3 * 56 * 56 * 4, raising=False
    )
    expected = _uncached("cab")
    processor, receiver = _create(2)
    monkeypatch.setattr(processor, "supports_image_batch_splitting", True)
    _receive(receiver, _apply(processor, "ab"))

    # Room for one decoded image: decoding a or b again would fail the request.
    monkeypatch.setattr(
        envs, "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", 56 * 56 * 4, raising=False
    )
    actual = _apply(processor, "cab")
    assert actual["mm_hashes"] == expected["mm_hashes"]
    assert actual["mm_kwargs"]["image"][1:] == [None, None]
    torch.testing.assert_close(
        actual["mm_kwargs"]["image"][0]["pixel_values"].data,
        expected["mm_kwargs"]["image"][0]["pixel_values"].data,
        rtol=0,
        atol=0,
    )
    _receive(receiver, actual)
    _assert_mirrored(processor, receiver)
