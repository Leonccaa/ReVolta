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
from fastapi import Request
from fastapi.responses import StreamingResponse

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
    partial_ready = asyncio.Event()
    original_fanout = proxy.fanout_encoder_primer
    original_forward = proxy.forward_stream
    state["decode_cancelled"] = asyncio.Event()

    async def observed_fanout(*args, **kwargs):
        try:
            return await original_fanout(*args, **kwargs)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    async def observed_forward(*args, **kwargs):
        try:
            return await original_forward(*args, **kwargs)
        except asyncio.CancelledError:
            state["decode_cancelled"].set()
            raise

    monkeypatch.setattr(proxy, "fanout_encoder_primer", observed_fanout)
    monkeypatch.setattr(proxy, "forward_stream", observed_forward)

    async def encoder(request):
        state["encoder"].append(await request.json())
        if state["encoder_mode"] == "partial":
            if len(state["encoder"]) == 1:
                response = web.StreamResponse(headers={"Content-Length": "100"})
                await response.prepare(request)
                await response.write(b"x")
                partial_ready.set()
                await release.wait()
                return response
            await partial_ready.wait()
            entered.set()
            await release.wait()
            return web.json_response({})
        if state["encoder_mode"] == "wait":
            entered.set()
            await release.wait()
        if state["encoder_mode"] == "truncated_error":
            response = web.StreamResponse(status=400, headers={"Content-Length": "100"})
            await response.prepare(request)
            await response.write(b"x")
            await entered.wait()
            request.transport.close()
            return response
        if state["encoder_mode"] == "error":
            return web.Response(status=500, text="encoder failed")
        return web.json_response({})

    async def engine(request):
        body = await request.json()
        state["engine"].append(body)
        mode = state["engine_mode"]
        if mode == "wait":
            entered.set()
            await release.wait()
        if mode in ("400", "500"):
            return web.Response(status=int(mode), text="engine failed")
        if not body.get("stream"):
            return web.json_response({"result": "ok"})
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(b"data: partial\n\n")
        if mode == "hold_stream":
            entered.set()
            await release.wait()
            return response
        if mode == "disconnect":
            entered.set()
            await release.wait()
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

    async def engine_get(request):
        if request.path == "/metrics":
            return web.Response(
                text=f"m {request.query_string}", content_type="text/plain"
            )
        if request.path == "/dashboard":
            raise web.HTTPTemporaryRedirect("/dashboard/")
        if request.path == "/style.css":
            return web.Response(body=b"a{}", headers={"Content-Type": "text/css"})
        return web.json_response({"version": "test"})

    for path in ("/version", "/metrics", "/health", "/dashboard", "/style.css"):
        engine_app.router.add_get(path, engine_get)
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
    expected = body(stream, image)
    if image:
        # The encoder reported no metadata, so the media goes to the engine
        # under the uuid the encoder keyed its embedding by.
        item = expected["messages"][0]["content"][1]
        item["uuid"] = proxy.content_uuid(item)
        assert state["encoder"][0]["messages"][0]["content"] == [item]
    assert state["engine"] == [expected]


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
    state, client, url, entered, release, *_ = services
    state["engine_mode"] = mode
    received = bytearray()
    async with await post(client, url, body(True)) as response:
        assert response.status == (int(mode) if mode in ("400", "500") else 200)
        if mode in ("400", "500"):
            assert await response.read() == b"engine failed"
        if mode == "disconnect":
            await asyncio.wait_for(entered.wait(), 3)
            received.extend(await response.content.readany())
            assert b"data: partial" in received
            release.set()
        try:
            async for chunk in response.content.iter_any():
                received.extend(chunk)
        except aiohttp.ClientPayloadError:
            pass
    if mode == "500":
        assert len(state["encoder"]) == 2
        assert len(state["engine"]) == 2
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


@pytest.mark.asyncio
async def test_disconnect_releases_multiple_encoder_connections(services):
    state, _, url, entered, release, cancelled, _ = services
    state["encoder_mode"] = "partial"
    request = body(True, False)
    request["messages"][0]["content"].extend(
        [
            {"type": "video_url", "video_url": {"url": "https://example.org/a.mp4"}},
            {"type": "video_url", "video_url": {"url": "https://example.org/b.mp4"}},
        ]
    )
    _, writer = await asyncio.open_connection("127.0.0.1", int(url.rsplit(":", 1)[1]))
    data = json.dumps(request).encode()
    writer.write(
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
        b"Content-Type: application/json\r\nContent-Length: "
        + str(len(data)).encode()
        + b"\r\n\r\n"
        + data
    )
    await writer.drain()
    await asyncio.wait_for(entered.wait(), 3)
    connector = proxy.encode_session.connector
    assert len(connector._acquired) == 2
    writer.close()
    await writer.wait_closed()
    await asyncio.wait_for(cancelled.wait(), 3)
    assert len(connector._acquired) == 0
    assert state["engine"] == []
    release.set()


@pytest.mark.asyncio
async def test_disconnect_before_decode_headers_cancels_request(services):
    state, _, url, entered, release, _, _ = services
    state["engine_mode"] = "wait"
    _, writer = await asyncio.open_connection("127.0.0.1", int(url.rsplit(":", 1)[1]))
    data = json.dumps(body(True, False)).encode()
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
    await asyncio.wait_for(state["decode_cancelled"].wait(), 3)
    assert len(state["engine"]) == 1
    release.set()


@pytest.mark.asyncio
async def test_disconnect_during_stream_releases_decode_connection(services):
    state, client, url, entered, release, _, _ = services
    state["engine_mode"] = "hold_stream"
    response = await post(client, url, body(True, False))
    assert response.status == 200
    assert b"data: partial" in await response.content.readany()
    await asyncio.wait_for(entered.wait(), 3)
    connector = proxy.decode_session.connector
    assert len(connector._acquired) == 1
    response.close()

    async def wait_for_release():
        while connector._acquired:
            await asyncio.sleep(0.01)

    await asyncio.wait_for(wait_for_release(), 3)
    release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_encoder_error_with_truncated_body_preserves_status(
    services, monkeypatch, stream
):
    state, client, url, entered, _, _, _ = services
    state["encoder_mode"] = "truncated_error"
    original_read = aiohttp.ClientResponse.read

    async def observed_read(response):
        if response.status == 400:
            entered.set()
        return await original_read(response)

    monkeypatch.setattr(aiohttp.ClientResponse, "read", observed_read)
    async with await post(client, url, body(stream)) as response:
        assert response.status == 400
        assert "<unable to read body>" in await response.text()
    assert state["engine"] == []


@pytest.mark.asyncio
async def test_cancel_after_headers_before_stream_releases_connection(
    services, monkeypatch
):
    state, _, _, entered, release, _, _ = services
    state["engine_mode"] = "hold_stream"
    before_stream = asyncio.Event()
    waiting = 0

    async def blocked_stream(self, scope, receive, send):
        assert waiting == 0
        before_stream.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(StreamingResponse, "__call__", blocked_stream)
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/chat/completions",
        "headers": [],
        "asgi": {"version": "3.0"},
    }

    async def receive():
        nonlocal waiting
        waiting += 1
        try:
            await asyncio.Event().wait()
        finally:
            waiting -= 1

    async def send(message):
        pass

    request = Request(scope, receive)
    response = await proxy.start_streaming(
        request,
        body(True, False),
        "r",
        proxy.app.state.e_urls,
        None,
        proxy.app.state.d_urls[0],
        None,
    )
    task = asyncio.create_task(response(scope, receive, send))
    await asyncio.wait_for(before_stream.wait(), 3)
    await asyncio.wait_for(entered.wait(), 3)
    connector = proxy.decode_session.connector
    assert len(connector._acquired) == 1
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(connector._acquired) == 0
    release.set()


@pytest.mark.asyncio
async def test_unrouted_get_is_answered_by_engine(services):
    _, client, url, *_ = services
    response = await client.get(url + "/version")
    assert response.status == 200
    assert await response.json() == {"version": "test"}
    response = await client.get(url + "/metrics?name=a&name=b")
    assert response.status == 200
    assert response.content_type == "text/plain"
    assert await response.text() == "m name=a&name=b"
    assert (await client.get(url + "/missing")).status == 404
    response = await client.get(url + "/dashboard", allow_redirects=False)
    assert (response.status, response.headers["Location"]) == (307, "/dashboard/")
    response = await client.get(url + "/style.css")
    assert response.headers["Content-Type"] == "text/css"
    # The proxy's own routes, redirects and methods still answer.
    response = await client.get(url + "/health")
    assert "version" not in await response.text()
    response = await client.get(url + "/health/", allow_redirects=False)
    assert response.status == 307
    response = await client.post(url + "/version")
    assert response.status == 404
