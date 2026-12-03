# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from vllm.entrypoints.epd import disagg_epd_proxy as proxy


class Request:
    def __init__(self, disconnected=False):
        self.disconnected = disconnected

    async def receive(self):
        if not self.disconnected:
            await asyncio.Event().wait()
        return {"type": "http.disconnect"}


@pytest.mark.asyncio
async def test_encoder_failure_precedes_response(monkeypatch):
    encoder = AsyncMock(side_effect=HTTPException(400, "encoder failed"))
    monkeypatch.setattr(proxy, "fanout_encoder_primer", encoder)
    with pytest.raises(HTTPException) as exc:
        await proxy.start_streaming(Request(), {}, "r", ["e"], None, "d", None)
    assert exc.value.status_code == 400
    encoder.assert_awaited_once()


@pytest.mark.asyncio
async def test_disconnect_cancels_encoder(monkeypatch):
    cancelled = asyncio.Event()

    async def encode(*args):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    monkeypatch.setattr(proxy, "fanout_encoder_primer", encode)
    response = await proxy.start_streaming(
        Request(True), {}, "r", ["e"], None, "d", None
    )
    assert response.status_code == 499
    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_first_encoding_reused_and_sse_passes_through(monkeypatch):
    encoder = AsyncMock(return_value=({}, {"handle": "value"}))
    monkeypatch.setattr(proxy, "fanout_encoder_primer", encoder)
    monkeypatch.setattr(
        proxy, "maybe_prefill", AsyncMock(side_effect=lambda body, *_: body)
    )
    sent = []

    class Content:
        async def iter_any(self):
            yield b'data: {"error":"failed"}\n\n'
            yield b"data: [DONE]\n\n"

    class Response:
        status = 200
        content = Content()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            sent.append("closed")

        def raise_for_status(self):
            pass

    class Session:
        def post(self, *args, **kwargs):
            sent.append(proxy.msgspec.json.decode(kwargs["data"]))
            return Response()

    monkeypatch.setattr(proxy, "decode_session", Session())
    response = await proxy.start_streaming(Request(), {}, "r", ["e"], None, "d", None)
    chunks = [chunk async for chunk in response.body_iterator]
    assert chunks == [b'data: {"error":"failed"}\n\n', b"data: [DONE]\n\n"]
    assert sent == [{"ec_transfer_params": {"handle": "value"}}, "closed"]
    encoder.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["400", "500", "disconnect"])
async def test_decode_failure_ends_started_stream(monkeypatch, failure):
    monkeypatch.setattr(
        proxy, "fanout_encoder_primer", AsyncMock(return_value=({}, {}))
    )
    monkeypatch.setattr(
        proxy, "maybe_prefill", AsyncMock(side_effect=lambda body, *_: body)
    )
    monkeypatch.setattr(proxy, "DECODE_RETRIES", 0)
    closed = []

    class Content:
        async def iter_any(self):
            yield b"data: partial\n\n"
            raise ConnectionError("stream interrupted")

    class Response:
        status = int(failure) if failure != "disconnect" else 200
        content = Content()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            closed.append(True)

        def raise_for_status(self):
            if self.status != 200:
                raise RuntimeError(str(self.status))

    class Session:
        def post(self, *args, **kwargs):
            return Response()

    monkeypatch.setattr(proxy, "decode_session", Session())
    response = await proxy.start_streaming(Request(), {}, "r", ["e"], None, "d", None)
    assert response.status_code == 200
    if failure == "disconnect":
        assert await anext(response.body_iterator) == b"data: partial\n\n"
    with pytest.raises(HTTPException) as exc:
        await anext(response.body_iterator)
    assert exc.value.status_code == 500
    assert closed == [True]
