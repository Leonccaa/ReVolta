# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Images are decoded only when they miss the processor cache."""

import threading
import time
import uuid
import weakref
from io import BytesIO

import numpy as np
import pybase64 as base64
import pytest
import torch
from PIL import Image

from vllm import envs
from vllm.config import ModelConfig
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache import MultiModalProcessorOnlyCache
from vllm.multimodal.hasher import MultiModalHasher
from vllm.multimodal.image import convert_image_mode, normalize_image
from vllm.multimodal.media import ImageMediaIO, MediaConnector, MediaWithBytes
from vllm.multimodal.media.base import LazyMediaWithBytes
from vllm.multimodal.parse import ImageProcessorItems, MultiModalDataItems
from vllm.multimodal.processing import ProcessorInputs, TimingContext
from vllm.multimodal.utils import fetch_image

pytestmark = pytest.mark.cpu_test

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
PROMPT = "<|vision_start|><|image_pad|><|vision_end|>"


def _png(color, size=(56, 56)):
    out = BytesIO()
    Image.new("RGB", size, color).save(out, "PNG")
    return out.getvalue()


def _jpeg_with_exif(orientation=6, image_id="abc"):
    image = Image.new("RGB", (64, 32))
    image.paste((255, 0, 0), (0, 0, 32, 32))
    exif = Image.Exif()
    exif[Image.ExifTags.Base.Orientation] = orientation
    exif[Image.ExifTags.Base.ImageID] = image_id
    out = BytesIO()
    image.save(out, "JPEG", exif=exif)
    return out.getvalue()


def _url(data):
    return "data:image/png;base64," + base64.b64encode(data).decode()


@pytest.fixture(scope="module")
def processor():
    model_config = ModelConfig(model=MODEL_ID, mm_processor_cache_gb=1)
    return MULTIMODAL_REGISTRY.create_processor(
        model_config, cache=MultiModalProcessorOnlyCache(model_config)
    )


@pytest.fixture
def decodes(monkeypatch):
    """Count the decodes of lazily loaded images."""
    calls = []
    original = ImageMediaIO._decode

    def counted(self, image):
        calls.append(threading.get_ident())
        return original(self, image)

    monkeypatch.setattr(ImageMediaIO, "_decode", counted)
    return calls


def _apply(processor, images, uuids=None):
    if uuids is None:
        uuids = [None] * len(images)
    inputs = ProcessorInputs(
        PROMPT * len(images),
        MultiModalDataItems({"image": ImageProcessorItems(images)}),
        {"image": uuids},
    )
    return processor.apply(inputs, TimingContext(enabled=False))


def _assert_same_output(a, b):
    assert a["prompt_token_ids"] == b["prompt_token_ids"]
    assert a["mm_hashes"] == b["mm_hashes"]
    assert a["mm_placeholders"] == b["mm_placeholders"]
    items_a, items_b = a["mm_kwargs"]["image"], b["mm_kwargs"]["image"]
    assert len(items_a) == len(items_b)
    for item_a, item_b in zip(items_a, items_b):
        assert item_a.keys() == item_b.keys()
        for key in item_a:
            torch.testing.assert_close(
                item_a[key].data, item_b[key].data, rtol=0, atol=0
            )


def test_hits_are_not_decoded_and_repeat_matches(processor, decodes):
    processor.cache.clear_cache()
    datas = [_png((10, 20, 30)), _png((40, 50, 60))]

    first = _apply(processor, [ImageMediaIO().load_bytes(d) for d in datas])
    assert len(decodes) == 2

    second_images = [ImageMediaIO().load_bytes(d) for d in datas]
    second = _apply(processor, second_images)
    assert len(decodes) == 2  # zero decodes on the repeat
    assert all(image._loader is not None for image in second_images)
    _assert_same_output(first, second)


def test_only_missing_images_are_decoded(processor, decodes):
    processor.cache.clear_cache()
    old = _png((1, 2, 3))
    _apply(processor, [ImageMediaIO().load_bytes(old)])
    decodes.clear()

    hit = ImageMediaIO().load_bytes(old)
    miss = ImageMediaIO().load_bytes(_png((4, 5, 6)))
    _apply(processor, [hit, miss])
    assert len(decodes) == 1
    assert hit._loader is not None
    assert miss._loader is None


def test_missing_images_are_decoded_in_parallel(processor, monkeypatch):
    processor.cache.clear_cache()
    # Each decode waits for the other one: a serial decode would time out.
    barrier = threading.Barrier(2, timeout=30)
    original = ImageMediaIO._decode

    def decode(self, image):
        barrier.wait()
        return original(self, image)

    monkeypatch.setattr(ImageMediaIO, "_decode", decode)
    images = [ImageMediaIO().load_bytes(_png((7, 8, c))) for c in (9, 10)]
    _apply(processor, images)
    assert all(image._loader is None for image in images)


def test_split_images_release_each_raster_and_match_batch(processor, monkeypatch):
    processor.cache.clear_cache()
    datas = [
        _png((7, 8, 9)),
        _jpeg_with_exif(),
        _png((7, 8, 10), (112, 84)),
    ]
    batched = _apply(processor, [ImageMediaIO().load_bytes(data) for data in datas])
    processor.cache.clear_cache()
    monkeypatch.setattr(processor, "supports_image_batch_splitting", True)

    rasters: list[weakref.ReferenceType[Image.Image]] = []
    original = ImageMediaIO._decode

    def decode(self, image):
        assert all(raster() is None for raster in rasters)
        raster = original(self, image)
        rasters.append(weakref.ref(raster))
        return raster

    monkeypatch.setattr(ImageMediaIO, "_decode", decode)
    images = [ImageMediaIO().load_bytes(data) for data in datas]
    split = _apply(processor, images)
    _assert_same_output(batched, split)
    assert len(rasters) == len(images)
    assert all(raster() is None for raster in rasters)

    _assert_same_output(split, _apply(processor, images))
    assert len(rasters) == len(images)


def test_decoded_budget_counts_only_missing_images(processor, monkeypatch):
    processor.cache.clear_cache()
    size = (56, 56)
    monkeypatch.setattr(
        envs,
        "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES",
        size[0] * size[1] * 4,
        raising=False,
    )
    datas = [_png((11, 0, 0), size), _png((12, 0, 0), size)]
    for data in datas:
        # One image per request fits the decoded budget.
        _apply(processor, [MediaConnector().fetch_image(_url(data))])

    # Both are cached now: the request charges nothing for them.
    connector = MediaConnector()
    _apply(processor, [connector.fetch_image(_url(d)) for d in datas])
    assert connector.budget._used["decoded"] == 0

    # One new image is charged once, the cached ones not at all.
    connector = MediaConnector()
    images = [connector.fetch_image(_url(d)) for d in datas]
    images.append(connector.fetch_image(_url(_png((13, 0, 0), size))))
    _apply(processor, images)
    assert connector.budget._used["decoded"] == size[0] * size[1] * 4

    # Two new images still exceed the budget.
    connector = MediaConnector()
    images = [connector.fetch_image(_url(_png((c, 0, 0), size))) for c in (14, 15)]
    with pytest.raises(ValueError, match="VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES"):
        _apply(processor, images)


def test_reused_fetch_image_is_charged_once(processor, monkeypatch):
    processor.cache.clear_cache()
    monkeypatch.setattr(processor, "supports_image_batch_splitting", True)
    size = (56, 56)
    monkeypatch.setattr(
        envs,
        "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES",
        size[0] * size[1] * 4,
        raising=False,
    )
    image = fetch_image(_url(_png((16, 0, 0), size)))
    first = _apply(processor, [image])
    processor.cache.clear_cache()
    _assert_same_output(first, _apply(processor, [image]))


def test_exif_orientation_matches_eager_decode():
    data = _jpeg_with_exif()
    eager = convert_image_mode(normalize_image(Image.open(BytesIO(data))), "RGB")
    lazy = ImageMediaIO().load_bytes(data)
    assert lazy.media.size == eager.size == (32, 64)
    np.testing.assert_array_equal(np.asarray(lazy.media), np.asarray(eager))


def test_lazy_hash_is_original_bytes_without_decoding(decodes):
    data = _jpeg_with_exif()
    lazy = ImageMediaIO().load_bytes(data)
    assert tuple(MultiModalHasher.serialize_item(lazy)) == tuple(
        MultiModalHasher.iter_item_to_bytes("image", data)
    )
    assert not decodes


def test_eager_wrapper_image_id_uuid_is_still_used():
    data = _png((31, 32, 33))
    image = Image.open(BytesIO(data))
    image_id = uuid.uuid4()
    image.getexif()[Image.ExifTags.Base.ImageID] = image_id
    assert MultiModalHasher.hash_kwargs(
        image=MediaWithBytes(image, data)
    ) == MultiModalHasher.hash_kwargs(image=image_id.bytes)


@pytest.mark.parametrize(
    "data",
    [
        _png((1, 1, 1))[:60],  # truncated PNG: header parses, pixels do not
        b"not an image",  # rejected while reading the header
    ],
)
def test_broken_image_is_a_client_error(processor, data):
    processor.cache.clear_cache()
    with pytest.raises(ValueError, match="Failed to load image"):
        _apply(processor, [ImageMediaIO().load_bytes(data)])


def test_keys_without_media_bytes_are_unchanged(processor, decodes):
    data = _png((21, 22, 23))
    pil = convert_image_mode(Image.open(BytesIO(data)), "RGB")
    pixel_key = MultiModalHasher.hash_kwargs(model_id=MODEL_ID, image=pil)

    # Without a uuid list the wrapper is unwrapped and hashed by its pixels.
    inputs = ProcessorInputs(
        PROMPT,
        MultiModalDataItems(
            {"image": ImageProcessorItems([ImageMediaIO().load_bytes(data)])}
        ),
    )
    assert inputs.get_mm_hashes(MODEL_ID) == {"image": [pixel_key]}


@pytest.mark.parametrize("split_images", [False, True])
def test_same_object_twice_is_decoded_and_charged_once(
    processor, monkeypatch, split_images
):
    processor.cache.clear_cache()
    monkeypatch.setattr(processor, "supports_image_batch_splitting", split_images)
    size = (2048, 2048)
    monkeypatch.setattr(
        envs,
        "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES",
        size[0] * size[1] * 4,
        raising=False,
    )
    original = ImageMediaIO._decode

    def slow_decode(self, image):
        time.sleep(0.5)  # a second decode of the same object would overlap
        return original(self, image)

    monkeypatch.setattr(ImageMediaIO, "_decode", slow_decode)
    connector = MediaConnector()
    image = connector.fetch_image(_url(_png((41, 42, 43), size)))
    out = _apply(processor, [image, image])
    assert len(out["mm_placeholders"]["image"]) == 2
    assert connector.budget._used["decoded"] == size[0] * size[1] * 4


def _ico(size=(256, 256)):
    out = BytesIO()
    Image.new("RGB", size, (51, 52, 53)).save(out, "ICO", sizes=[size])
    return out.getvalue()


def test_image_loaded_on_open_is_charged_on_hit(processor):
    processor.cache.clear_cache()
    data = _ico()
    _apply(processor, [MediaConnector().fetch_image(_url(data))])

    # ICO loads its pixels while opening: the hit is still charged.
    connector = MediaConnector()
    image = connector.fetch_image(_url(data))
    assert not isinstance(image, LazyMediaWithBytes)
    _apply(processor, [image])
    assert connector.budget._used["decoded"] == 256 * 256 * 4


def test_error_waits_for_started_decodes(processor, monkeypatch):
    processor.cache.clear_cache()
    finished = []
    original = ImageMediaIO._decode

    def decode(self, image):
        if image.size != (64, 64):
            return original(self, image)
        time.sleep(0.5)
        decoded = original(self, image)
        finished.append(image.size)
        return decoded

    monkeypatch.setattr(ImageMediaIO, "_decode", decode)
    bad = ImageMediaIO().load_bytes(_png((1, 1, 1))[:60])
    good = ImageMediaIO().load_bytes(_png((2, 2, 2), (64, 64)))
    with pytest.raises(ValueError, match="Failed to load image"):
        _apply(processor, [bad, good])
    assert finished == [(64, 64)]
