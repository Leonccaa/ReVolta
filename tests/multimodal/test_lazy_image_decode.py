# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Images are decoded only when they miss the processor cache."""

import threading
import uuid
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
from vllm.multimodal.parse import ImageProcessorItems, MultiModalDataItems
from vllm.multimodal.processing import ProcessorInputs, TimingContext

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


def test_exif_orientation_matches_eager_decode():
    data = _jpeg_with_exif()
    eager = convert_image_mode(normalize_image(Image.open(BytesIO(data))), "RGB")
    lazy = ImageMediaIO().load_bytes(data)
    assert lazy.media.size == eager.size == (32, 64)
    np.testing.assert_array_equal(np.asarray(lazy.media), np.asarray(eager))


def test_hash_matches_eager_path_without_decoding(decodes):
    data = _jpeg_with_exif(image_id="not-a-uuid")
    lazy = ImageMediaIO().load_bytes(data)
    eager = Image.open(BytesIO(data))
    eager = convert_image_mode(normalize_image(eager), "RGB")
    # The old path read the EXIF of the decoded image. Parsed EXIF values are
    # never `uuid.UUID`, so it hashed the original bytes.
    image_id = eager.getexif()[Image.ExifTags.Base.ImageID]
    assert not isinstance(image_id, uuid.UUID)
    old = tuple(MultiModalHasher.iter_item_to_bytes("image", data))
    assert tuple(MultiModalHasher.serialize_item(lazy)) == old
    assert tuple(MultiModalHasher.serialize_item(MediaWithBytes(eager, data))) == old
    assert not decodes


def test_pil_image_id_uuid_is_still_used():
    image = Image.new("RGB", (8, 8))
    image_id = uuid.uuid4()
    image.getexif()[Image.ExifTags.Base.ImageID] = image_id
    assert MultiModalHasher.hash_kwargs(image=image) == MultiModalHasher.hash_kwargs(
        image=image_id.bytes
    )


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

    # A PIL image, with or without a uuid list, hashes its pixels.
    for uuids in ({"image": [None]}, None):
        inputs = ProcessorInputs(
            PROMPT,
            MultiModalDataItems({"image": ImageProcessorItems([pil])}),
            uuids,
        )
        assert inputs.get_mm_hashes(MODEL_ID) == {"image": [pixel_key]}

    # Without a uuid list the wrapper is unwrapped and hashed by its pixels.
    inputs = ProcessorInputs(
        PROMPT,
        MultiModalDataItems(
            {"image": ImageProcessorItems([ImageMediaIO().load_bytes(data)])}
        ),
    )
    assert inputs.get_mm_hashes(MODEL_ID) == {"image": [pixel_key]}


def test_uuid_only_items_are_unchanged(processor):
    inputs = ProcessorInputs(
        PROMPT,
        MultiModalDataItems({"image": ImageProcessorItems([None])}),
        {"image": ["user-uuid"]},
    )
    assert inputs.get_mm_hashes(MODEL_ID) == {"image": ["user-uuid"]}
