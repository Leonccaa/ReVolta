# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import aiohttp
import pytest

from vllm import connections, envs
from vllm.multimodal.media import ImageMediaIO, MediaConnector, connector

pytestmark = pytest.mark.skip_global_cleanup


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fetch_timeout, media, attempts, sleeps",
    [
        (5, True, [5, 4], [1]),
        (30, True, [30, 29], [1]),
        (1, True, [1, 1], [1, 0.75]),
        (None, True, [None] * 3, [1, 4]),
        (5, False, [5, 20, 80], [1, 4]),
    ],
)
async def test_async_media_retry_budget(
    monkeypatch, fetch_timeout, media, attempts, sleeps
):
    now = 100.0
    timeouts: list[float | None] = []
    backoffs = []

    def log_retry(*args):
        nonlocal now
        # The last retry warning can consume part of the remaining budget.
        if len(timeouts) == 2:
            now += 0.25

    async def sleep(delay):
        nonlocal now
        backoffs.append(delay)
        now += delay

    async def fail(url, *, timeout, **kwargs):
        nonlocal now
        if media and fetch_timeout is not None:
            assert isinstance(timeout, aiohttp.ClientTimeout)
            assert timeout.ceil_threshold > timeout.total
            timeout = timeout.total
        timeouts.append(timeout)
        # Fast failures can exhaust the budget during backoff alone.
        if timeout and fetch_timeout != 1:
            now += timeout
        raise TimeoutError("attempt timed out")

    clock = SimpleNamespace(monotonic=lambda: now)
    monkeypatch.setattr(connections, "_log_retry", log_retry)
    monkeypatch.setattr(connections, "time", clock)
    monkeypatch.setattr(connector, "time", clock)
    monkeypatch.setattr(connections.asyncio, "sleep", sleep)
    monkeypatch.setattr(envs, "VLLM_MEDIA_FETCH_MAX_RETRIES", 3)
    connection = connections.HTTPConnection()
    monkeypatch.setattr(connection, "get_async_response", fail)
    loader = MediaConnector(connection=connection)
    monkeypatch.setattr(loader, "_get_cached_bytes", lambda url: None)
    url = "https://example.com/media"
    with pytest.raises((TimeoutError, ValueError)) as error:
        if media:
            await loader.load_from_url_async(
                url, ImageMediaIO(), fetch_timeout=fetch_timeout
            )
        else:
            await connection.async_get_bytes(url, timeout=fetch_timeout)

    if media and fetch_timeout is not None:
        assert now - 100 == 2 * fetch_timeout
        assert isinstance(error.value, connections.MediaFetchDeadlineExceededError)
    else:
        assert isinstance(error.value, TimeoutError)
    assert timeouts == attempts
    assert backoffs == sleeps
