# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
from typing import Any

import msgspec
import pytest
from fastapi.testclient import TestClient

from vllm.entrypoints.epd import disagg_epd_proxy as proxy

pytestmark = pytest.mark.cpu_test


class EncoderResponse:
    status = 200

    async def read(self):
        return msgspec.json.encode(
            {"ec_transfer_params": {"image": {"peer_port": 1234}}}
        )

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class EncoderSession:
    def __init__(self):
        self.requests = []

    def post(self, url, *, data, headers):
        self.requests.append((url, msgspec.json.decode(data)))
        return EncoderResponse()


def test_single_image_requests_rotate_between_encoders(monkeypatch):
    session = EncoderSession()
    monkeypatch.setattr(proxy, "encode_session", session)
    monkeypatch.setattr(proxy, "encoder_rr_idx", 0)
    body = {
        "messages": [{"content": [{"type": "image_url", "image_url": {"url": "a"}}]}]
    }

    async def run():
        for _ in range(4):
            await proxy.fanout_encoder_primer(body, ["http://e0", "http://e1"], "r")

    asyncio.run(run())
    assert [url.split("/")[2] for url, _ in session.requests] == [
        "e0",
        "e1",
        "e0",
        "e1",
    ]


def test_one_encoder_with_two_inference_instances(monkeypatch):
    app = proxy.build_app(proxy.EPDProxyConfig(probe_interval=0))
    registry = app.state.registry
    registry.register(proxy.InstanceRecord(proxy.InstanceRole.ENCODE, "http://encoder"))
    registry.register(
        proxy.InstanceRecord(proxy.InstanceRole.PREFILL_DECODE, "http://d0")
    )
    registry.register(
        proxy.InstanceRecord(proxy.InstanceRole.PREFILL_DECODE, "http://d1")
    )
    session = EncoderSession()
    monkeypatch.setattr(proxy, "encode_session", session)
    seen = []

    async def forward(body, request_id, encoders, prefill, decoder, consumer, **kwargs):
        prepared, _, _ = await proxy.prepare_for_decode(
            body, request_id, encoders, prefill, consumer
        )
        seen.append((decoder, prepared))
        return proxy.Response(content=b"{}", media_type="application/json")

    monkeypatch.setattr(proxy, "forward_non_stream", forward)
    body = {
        "messages": [{"content": [{"type": "image_url", "image_url": {"url": "a"}}]}]
    }
    client = TestClient(app)
    for _ in range(2):
        assert client.post("/v1/chat/completions", json=body).status_code == 200
    assert [d for d, _ in seen] == ["http://d0", "http://d1"]
    assert all(
        data["ec_transfer_params"]["image"] == {"peer_port": 1234} for _, data in seen
    )
    assert len(session.requests) == 2


def test_images_batch_per_encoder_and_keep_ec_handles(monkeypatch):
    class Session:
        def __init__(self):
            self.requests = []

        def post(self, url, *, data, headers):
            body = msgspec.json.decode(data)
            self.requests.append((url, body))
            params = {
                item["image_url"]["url"]: {"peer_port": 1234, "item_indices": [i]}
                for i, item in enumerate(body["messages"][0]["content"])
            }

            class Response(EncoderResponse):
                async def read(self):
                    return msgspec.json.encode({"ec_transfer_params": params})

            return Response()

    session = Session()
    monkeypatch.setattr(proxy, "encode_session", session)
    monkeypatch.setattr(proxy, "encoder_rr_idx", 0)
    items = [{"type": "image_url", "image_url": {"url": str(i)}} for i in range(4)]
    body = {
        "messages": [{"content": items}],
        "mm_processor_kwargs": {"max_pixels": 1024},
    }
    _, params = asyncio.run(
        proxy.fanout_encoder_primer(body, ["http://e0", "http://e1"], "r")
    )
    assert [
        [item["image_url"]["url"] for item in data["messages"][0]["content"]]
        for _, data in session.requests
    ] == [["0", "2"], ["1", "3"]]
    assert all(
        data["mm_processor_kwargs"] == body["mm_processor_kwargs"]
        for _, data in session.requests
    )
    assert {key: value["peer_port"] for key, value in params.items()} == {
        str(i): 1234 for i in range(4)
    }


def test_video_seconds_go_only_to_their_video_child(monkeypatch):
    """An image and a video with second_per_grid_ts: the image child must not
    carry the video's time values, which its processor rejects for a request
    with no video, and each video child carries only its own."""
    session = EncoderSession()
    monkeypatch.setattr(proxy, "encode_session", session)
    monkeypatch.setattr(proxy, "encoder_rr_idx", 0)
    body: dict[str, Any] = {
        "messages": [
            {
                "content": [
                    {"type": "video_url", "video_url": {"url": "v0"}},
                    {"type": "image_url", "image_url": {"url": "i"}},
                    {"type": "video_url", "video_url": {"url": "v1"}},
                ]
            }
        ],
        "mm_processor_kwargs": {"second_per_grid_ts": [0.75, 0.5], "fps": 2},
    }
    asyncio.run(proxy.fanout_encoder_primer(body, ["http://e0"], "r"))
    sent = {}
    for _, data in session.requests:
        (item,) = data["messages"][0]["content"]
        sent[item[item["type"]]["url"]] = data["mm_processor_kwargs"]
    assert sent == {
        "v0": {"second_per_grid_ts": [0.75], "fps": 2},
        "i": {"fps": 2},
        "v1": {"second_per_grid_ts": [0.5], "fps": 2},
    }
    assert body["mm_processor_kwargs"]["second_per_grid_ts"] == [0.75, 0.5]


def test_null_video_seconds_pass_through_to_every_child(monkeypatch):
    """second_per_grid_ts: null asks the processor for its default timing;
    the proxy forwards it unchanged instead of splitting it."""
    session = EncoderSession()
    monkeypatch.setattr(proxy, "encode_session", session)
    monkeypatch.setattr(proxy, "encoder_rr_idx", 0)
    body: dict[str, Any] = {
        "messages": [
            {
                "content": [
                    {"type": "video_url", "video_url": {"url": "v0"}},
                    {"type": "image_url", "image_url": {"url": "i"}},
                ]
            }
        ],
        "mm_processor_kwargs": {"second_per_grid_ts": None},
    }
    asyncio.run(proxy.fanout_encoder_primer(body, ["http://e0"], "r"))
    assert [data["mm_processor_kwargs"] for _, data in session.requests] == [
        {"second_per_grid_ts": None}
    ] * 2
