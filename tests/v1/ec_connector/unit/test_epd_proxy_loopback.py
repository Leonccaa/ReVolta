# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the packaged proxy over real loopback HTTP connections."""

import asyncio
import itertools
import json
import socket
from typing import Any

import aiohttp
import pytest
import pytest_asyncio
import uvicorn
from aiohttp import web
from aiohttp.test_utils import TestServer

from vllm.entrypoints.epd import disagg_epd_proxy as proxy


@pytest.fixture
def loopback_socket():
    sock = socket.socket()
    try:
        try:
            sock.bind(("127.0.0.1", 0))
        except PermissionError:
            pytest.skip("sandbox does not permit loopback bind")
        sock.listen()
        yield sock
    finally:
        sock.close()


@pytest_asyncio.fixture
async def services(loopback_socket, monkeypatch):
    state: dict[str, Any] = {
        "encoder": [],
        "engine": [],
        "encoder_mode": "ok",
        "engine_mode": "ok",
    }
    entered = asyncio.Event()
    release = asyncio.Event()
    cancelled = asyncio.Event()
    original_fanout = proxy.fanout_encoder_primer

    async def observed_fanout(*args, **kwargs):
        try:
            return await original_fanout(*args, **kwargs)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    monkeypatch.setattr(proxy, "fanout_encoder_primer", observed_fanout)

    async def encoder(request):
        state["encoder"].append(await request.json())
        if state["encoder_mode"] == "wait":
            entered.set()
            await release.wait()
        if state["encoder_mode"] == "error":
            return web.Response(status=500, text="encoder failed")
        return web.json_response({})

    async def engine(request):
        body = await request.json()
        state["engine"].append(body)
        mode = state["engine_mode"]
        if mode in ("400", "500"):
            return web.Response(status=int(mode), text="engine failed")
        if not body.get("stream"):
            return web.json_response({"result": "ok"})
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(b"data: partial\n\n")
        if mode == "disconnect":
            request.transport.close()
            return response
        if mode == "sse_error":
            await response.write(b'data: {"error":"failed"}\n\n')
        else:
            await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    encoder_app, engine_app = web.Application(), web.Application()
    encoder_app.router.add_post("/v1/chat/completions", encoder)
    engine_app.router.add_post("/v1/chat/completions", engine)
    e_server, d_server = TestServer(encoder_app), TestServer(engine_app)
    await e_server.start_server(host="127.0.0.1")
    await d_server.start_server(host="127.0.0.1")
    app_state = proxy.app.state
    app_state.e_urls = [str(e_server.make_url("/")).rstrip("/")]
    app_state.d_urls = [str(d_server.make_url("/")).rstrip("/")]
    app_state.p_urls = []
    app_state.d_ec_urls = []
    app_state.ec_consumer_dp_size = 1
    app_state.replica_counter = itertools.count()
    port = loopback_socket.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(proxy.app, log_level="error", lifespan="on"))
    task = asyncio.create_task(server.serve(sockets=[loopback_socket]))
    try:
        while not server.started:
            if task.done():
                await task
                raise RuntimeError("proxy did not start")
            await asyncio.sleep(0.01)
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=3)
        ) as client:
            yield (
                state,
                client,
                f"http://127.0.0.1:{port}",
                entered,
                release,
                cancelled,
                e_server,
            )
    finally:
        release.set()
        server.should_exit = True
        await task
        await e_server.close()
        await d_server.close()


def body(stream, image=True):
    content: list[dict[str, Any]] = [{"type": "text", "text": "describe"}]
    if image:
        content.append(
            {"type": "image_url", "image_url": {"url": "https://example.org/a.png"}}
        )
    return {
        "model": "test",
        "messages": [{"role": "user", "content": content}],
        "stream": stream,
    }


async def post(client, url, data):
    return await client.post(url + "/v1/chat/completions", json=data)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("image", [False, True])
async def test_success_and_text_bypass(services, stream, image):
    state, client, url, *_ = services
    async with await post(client, url, body(stream, image)) as response:
        assert response.status == 200
        result = await response.read()
    assert (b"data: [DONE]" if stream else b'"ok"') in result
    assert len(state["encoder"]) == int(image)
    assert state["engine"] == [body(stream, image)]
    if image:
        assert state["encoder"][0]["messages"][0]["content"] == [
            body(stream)["messages"][0]["content"][1]
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["error", "refused"])
async def test_encoder_failure_before_stream(services, failure):
    state, client, url, _, _, _, encoder = services
    if failure == "error":
        state["encoder_mode"] = "error"
    else:
        await encoder.close()
    async with await post(client, url, body(True)) as response:
        assert response.status == (500 if failure == "error" else 502)
        await response.read()
    assert state["engine"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["400", "500", "disconnect", "sse_error"])
async def test_engine_failure_stream_ends_and_next_request_works(services, mode):
    state, client, url, *_ = services
    state["engine_mode"] = mode
    received = bytearray()
    async with await post(client, url, body(True)) as response:
        assert response.status == 200
        try:
            async for chunk in response.content.iter_any():
                received.extend(chunk)
        except aiohttp.ClientPayloadError:
            pass
    if mode in ("disconnect", "sse_error"):
        assert b"data: partial" in received
    if mode == "sse_error":
        assert b'"error":"failed"' in received
    state["engine_mode"] = "ok"
    async with await post(client, url, body(False, False)) as response:
        assert response.status == 200
        assert (await response.json())["result"] == "ok"


@pytest.mark.asyncio
async def test_disconnect_during_encoding_cancels_work(services):
    state, _, url, entered, release, cancelled, _ = services
    state["encoder_mode"] = "wait"
    reader, writer = await asyncio.open_connection(
        "127.0.0.1", int(url.rsplit(":", 1)[1])
    )
    data = json.dumps(body(True)).encode()
    writer.write(
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
        b"Content-Type: application/json\r\nContent-Length: "
        + str(len(data)).encode()
        + b"\r\n\r\n"
        + data
    )
    await writer.drain()
    await asyncio.wait_for(entered.wait(), 3)
    writer.close()
    await writer.wait_closed()
    await asyncio.wait_for(cancelled.wait(), 3)
    release.set()
    assert state["engine"] == []
    del reader
