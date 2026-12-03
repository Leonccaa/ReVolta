# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EPD metadata handoff through the real processors of a model checkpoint.

The encoder side processes the media and reports placeholder metadata, the
proxy rewrites the request, and the decoder side must then build exactly the
prompt, placeholder ranges, cache keys and M-RoPE positions it would have
built from the media itself.

Point EPD_TEST_QFN_MODEL / EPD_TEST_HY4_MODEL at a checkpoint directory with
the processor files (no language weights are loaded) to run these tests.
"""

import asyncio
import copy
import os

import msgspec
import numpy as np
import pytest
from PIL import Image

from vllm.config import ModelConfig
from vllm.distributed.ec_transfer.ec_connector.utils import (
    PlaceholderMetadataResolver,
    collect_ec_item_metadata,
)
from vllm.entrypoints.chat_utils import parse_chat_messages
from vllm.entrypoints.epd import disagg_epd_proxy as proxy
from vllm.model_executor.models.registry import ModelRegistry
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.multimodal.parse import parse_mm_uuids
from vllm.multimodal.utils import (
    argsort_mm_positions,
    encode_image_url,
    encode_video_url,
)

MODELS = {
    "qfn": os.environ.get("EPD_TEST_QFN_MODEL"),
    "hy4": os.environ.get("EPD_TEST_HY4_MODEL"),
}


@pytest.fixture(params=sorted(MODELS))
def model_path(request) -> str:
    path = MODELS[request.param]
    if not path or not os.path.isdir(path):
        pytest.skip(f"set EPD_TEST_{request.param.upper()}_MODEL to run")
    return str(path)


def _model_config(path: str, consumer: bool) -> ModelConfig:
    config = ModelConfig(
        path, runner="generate", limit_mm_per_prompt={"image": 4, "video": 2}
    )
    if consumer:
        # What VllmConfig resolves for an EC consumer.
        mm_config = config.get_multimodal_config()
        mm_config.enable_mm_embeds = True
        mm_config.allow_missing_mm_embeddings = True
    return config


def _process(config: ModelConfig, messages: list, mm_kwargs: dict | None):
    conversation, mm_data, mm_uuids = parse_chat_messages(
        messages, config, content_format="string"
    )
    prompt = "".join(message["content"] for message in conversation)
    processor = MULTIMODAL_REGISTRY.create_processor(config)
    out = processor(
        prompt,
        processor.info.parse_mm_data(mm_data),
        parse_mm_uuids(mm_uuids),
        mm_kwargs or {},
    )
    features = [
        MultiModalFeatureSpec(
            data=out["mm_kwargs"][modality][index],
            modality=modality,
            identifier=out["mm_hashes"][modality][index],
            mm_position=out["mm_placeholders"][modality][index],
            mm_hash=out["mm_hashes"][modality][index],
        )
        for modality, index in argsort_mm_positions(out["mm_placeholders"])
    ]
    return out, features


class _Response:
    status = 200

    def __init__(self, body: bytes):
        self._body = body

    async def read(self):
        return self._body

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _EncoderSession:
    """Runs each encoder subrequest through the real processor and reports
    what ECExampleConnector.request_finished reports for it."""

    def __init__(self, config: ModelConfig):
        self.config = config
        self.resolver = PlaceholderMetadataResolver(config)
        self.requests: list[dict] = []
        self.hashes: list[str] = []

    def post(self, url, *, data, headers):
        body = msgspec.json.decode(data)
        self.requests.append(body)
        _, features = _process(
            self.config, body["messages"], body.get("mm_processor_kwargs")
        )
        self.hashes += [feature.identifier for feature in features]
        params = collect_ec_item_metadata(features, self.resolver)
        return _Response(msgspec.json.encode({"ec_transfer_params": params}))


def _image(width: int, height: int, seed: int) -> str:
    pixels = np.random.default_rng(seed).integers(0, 255, (height, width, 3))
    return encode_image_url(Image.fromarray(pixels.astype(np.uint8)))


def _video(frames: int, seed: int) -> str:
    pixels = np.random.default_rng(seed).integers(0, 255, (frames, 96, 128, 3))
    return encode_video_url(pixels.astype(np.uint8))


def _request(with_video: bool) -> dict:
    first = _image(640, 480, 0)
    content: list[dict] = [
        {"type": "image_url", "image_url": {"url": first}},
        {"type": "text", "text": "Compare"},
        {"type": "image_url", "image_url": {"url": _image(300, 200, 1)}},
        # The same image twice in one request keeps one key.
        {"type": "image_url", "image_url": {"url": first}},
    ]
    if with_video:
        content.append({"type": "video_url", "video_url": {"url": _video(8, 2)}})
    return {"model": "m", "messages": [{"role": "user", "content": content}]}


def _mrope(config: ModelConfig, out, features):
    model_cls, _ = ModelRegistry.resolve_model_cls(config.architectures, config)
    # Only the config is read; skip building the model.
    model = object.__new__(model_cls)
    model.__dict__["config"] = config.hf_config
    positions, delta = model.get_mrope_input_positions(
        out["prompt_token_ids"], features
    )
    return positions.tolist(), delta


def _handoff(path: str, request: dict):
    producer = _model_config(path, consumer=False)
    session = _EncoderSession(producer)
    proxy.encode_session = session
    proxy.encoder_rr_idx = 0
    item_meta, handles = asyncio.run(
        proxy.fanout_encoder_primer(request, ["http://encoder"], "request")
    )
    rewritten = proxy.rewrite_for_decode(request, item_meta)
    return session, item_meta, handles, rewritten


@pytest.mark.parametrize("mm_kwargs", [None, {"max_pixels": 200_000}])
def test_metadata_path_matches_media_path(model_path, mm_kwargs):
    request = _request(with_video=True)
    if mm_kwargs is not None:
        request["mm_processor_kwargs"] = mm_kwargs
    original = copy.deepcopy(request)
    session, item_meta, handles, rewritten = _handoff(model_path, request)
    assert request == original

    # One batch of images and one video request, all keyed by the proxy's uuid.
    assert len(session.requests) == 2
    for body in session.requests:
        assert all(item["uuid"] for item in body["messages"][0]["content"])
        assert body.get("mm_processor_kwargs") == mm_kwargs

    content = rewritten["messages"][0]["content"]
    assert [item["type"] for item in content] == [
        "image_embeds",
        "text",
        "image_embeds",
        "image_embeds",
        "video_embeds",
    ]
    assert content[0] == content[3]
    # Metadata only: a few hundred bytes instead of the media.
    assert len(msgspec.json.encode(rewritten)) < 2048

    consumer = _model_config(model_path, consumer=True)
    meta_out, meta_features = _process(consumer, rewritten["messages"], mm_kwargs)
    # The media path, as the proxy forwards an item it could not rewrite.
    raw_messages = copy.deepcopy(original["messages"])
    for item in raw_messages[0]["content"]:
        if item["type"] != "text":
            item["uuid"] = proxy.content_uuid(item)
    raw_out, raw_features = _process(consumer, raw_messages, mm_kwargs)

    assert meta_out["prompt_token_ids"] == raw_out["prompt_token_ids"]
    assert meta_out["mm_hashes"] == raw_out["mm_hashes"]
    assert meta_out["mm_placeholders"] == raw_out["mm_placeholders"]
    assert _mrope(consumer, meta_out, meta_features) == _mrope(
        consumer, raw_out, raw_features
    )
    # The decoder looks up exactly the keys the encoder published under.
    assert [feature.identifier for feature in meta_features] == session.hashes
    assert set(handles) - {"ec_items"} == set(session.hashes)
    image_hashes = meta_out["mm_hashes"]["image"]
    assert image_hashes[0] == image_hashes[2] != image_hashes[1]

    resolver = PlaceholderMetadataResolver(consumer)
    assert not any(resolver.has_encoder_input(f) for f in meta_features)
    assert all(resolver.has_encoder_input(f) for f in raw_features)


def test_same_media_keeps_its_key_across_requests(model_path):
    _, _, first, _ = _handoff(model_path, _request(with_video=False))
    _, _, second, _ = _handoff(model_path, _request(with_video=False))
    assert set(first) - {"ec_items"} == set(second) - {"ec_items"}


def test_tampered_metadata_changes_the_prompt(model_path):
    """Reverse check: the comparison above sees a one-value change."""
    request = _request(with_video=False)
    _, _, _, rewritten = _handoff(model_path, request)
    consumer = _model_config(model_path, consumer=True)
    out, _ = _process(consumer, rewritten["messages"], None)
    grid = rewritten["messages"][0]["content"][2]["image_embeds"]["image_grid_thw"]
    grid[1] += 2
    tampered, _ = _process(consumer, rewritten["messages"], None)
    assert tampered["prompt_token_ids"] != out["prompt_token_ids"]


def test_missing_video_metadata_is_rejected(model_path):
    """Reverse check: a video reference without its timestamps cannot size
    the prompt, so the decoder rejects it instead of guessing."""
    request = _request(with_video=True)
    _, _, _, rewritten = _handoff(model_path, request)
    video = rewritten["messages"][0]["content"][4]["video_embeds"]
    video.pop("timestamps", None)
    video.pop("video_timestamps", None)
    consumer = _model_config(model_path, consumer=True)
    with pytest.raises(ValueError):
        _process(consumer, rewritten["messages"], None)


def test_one_item_without_metadata_stays_media(model_path):
    """An image the encoder reported no metadata for keeps every image of the
    request as media, while the video stays a metadata reference, and the
    decoder still builds the media-path prompt."""
    request = _request(with_video=True)
    session, item_meta, _, _ = _handoff(model_path, request)
    item_meta[1] = [{**item_meta[1][0], "metadata": {}}]
    rewritten = proxy.rewrite_for_decode(request, item_meta)
    content = rewritten["messages"][0]["content"]
    assert [item["type"] for item in content] == [
        "image_url",
        "text",
        "image_url",
        "image_url",
        "video_embeds",
    ]

    consumer = _model_config(model_path, consumer=True)
    mixed, features = _process(consumer, rewritten["messages"], None)
    raw_messages = copy.deepcopy(request["messages"])
    for item in raw_messages[0]["content"]:
        if item["type"] != "text":
            item["uuid"] = proxy.content_uuid(item)
    raw, _ = _process(consumer, raw_messages, None)
    assert mixed["prompt_token_ids"] == raw["prompt_token_ids"]
    assert mixed["mm_placeholders"] == raw["mm_placeholders"]
    assert [feature.identifier for feature in features] == session.hashes
