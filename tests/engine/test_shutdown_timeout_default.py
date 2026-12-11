# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""--shutdown-timeout defaults to 0, as upstream."""

import asyncio
import dataclasses
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import ValidationError

from vllm.config import DeviceConfig, VllmConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser


def _parse(argv):
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    return EngineArgs.from_cli_args(parser.parse_args(argv))


def test_cli_default_is_0():
    assert _parse([]).shutdown_timeout == 0


@pytest.mark.parametrize("value", [0, 1, 30, 120])
def test_cli_explicit_value_is_kept(value):
    assert _parse(["--shutdown-timeout", str(value)]).shutdown_timeout == value


def test_dataclass_and_config_defaults_are_0():
    assert EngineArgs().shutdown_timeout == 0
    field = {f.name: f for f in dataclasses.fields(VllmConfig)}["shutdown_timeout"]
    default = getattr(field.default, "default", field.default)  # pydantic FieldInfo
    assert default == 0


def test_engine_grace_defaults_validation_and_hash():
    device = DeviceConfig(device="cpu")
    config = VllmConfig(device_config=device)
    assert _parse([]).shutdown_engine_grace == config.shutdown_engine_grace == 5.0

    grace = _parse(["--shutdown-engine-grace", "2.5"]).shutdown_engine_grace
    assert grace == 2.5
    assert (
        VllmConfig(device_config=device, shutdown_engine_grace=grace).compute_hash()
        == config.compute_hash()
    )
    for invalid_grace in (-0.5, float("inf")):
        with pytest.raises(ValidationError, match="shutdown_engine_grace"):
            VllmConfig(device_config=device, shutdown_engine_grace=invalid_grace)


@pytest.mark.parametrize("outcome", ["normal", "reset_failed", "body_failed", "dead"])
def test_api_context_only_grants_engine_grace_on_normal_exit(monkeypatch, outcome):
    from vllm.entrypoints.openai.api_server import (
        build_async_engine_client_from_engine_args,
    )
    from vllm.v1.engine.async_llm import AsyncLLM

    client = Mock(errored=outcome == "dead", reset_mm_cache=AsyncMock())
    monkeypatch.setattr(AsyncLLM, "from_vllm_config", Mock(return_value=client))
    engine_args = SimpleNamespace(
        create_engine_config=Mock(
            return_value=SimpleNamespace(shutdown_timeout=30, shutdown_engine_grace=5.0)
        ),
        enable_log_requests=False,
        aggregate_engine_logging=False,
        disable_log_stats=True,
    )
    failure = RuntimeError(outcome)
    if outcome == "reset_failed":
        client.reset_mm_cache.side_effect = failure

    async def run():
        async with build_async_engine_client_from_engine_args(engine_args) as engine:
            assert engine is client
            if outcome == "body_failed":
                raise failure

    if outcome in ("reset_failed", "body_failed"):
        with pytest.raises(RuntimeError, match=outcome):
            asyncio.run(run())
    else:
        asyncio.run(run())
    client.shutdown.assert_called_once_with(timeout=35 if outcome == "normal" else 30)


def test_http_startup_failure_return_keeps_original_shutdown_timeout(monkeypatch):
    import uvicorn
    from fastapi import FastAPI

    from vllm.entrypoints.launcher import serve_http

    async def failed_startup(server, sockets=None):
        # Older Uvicorn returns normally with started=False on lifespan failure.
        server.should_exit = True

    monkeypatch.setattr(uvicorn.Server, "serve", failed_startup)
    app = FastAPI()
    client = Mock(vllm_config=SimpleNamespace(shutdown_timeout=30))
    app.state.engine_client = client

    async def run():
        shutdown = await serve_http(app, sock=None, port=0)
        await shutdown

    asyncio.run(run())
    client.shutdown.assert_called_once_with(timeout=30)


def _engine_like(cleanup_s, ready):
    import signal
    import time

    def on_term(*_):
        time.sleep(cleanup_s)  # Drain, flush and resource cleanup.
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, on_term)
    ready.send(True)
    while True:
        time.sleep(0.05)


@pytest.mark.parametrize(
    ("argv", "cleanup_s", "exitcode"),
    [([], 30.0, -9), (["--shutdown-timeout", "5"], 0.3, 0)],
)
def test_real_process_stop_follows_shutdown_timeout(argv, cleanup_s, exitcode):
    """The engine manager's stop: 0 kills at once, a positive value waits."""
    import multiprocessing
    import time

    from vllm.utils.process_reaping import process_reap_timeout
    from vllm.v1.utils import shutdown

    args = _parse(argv)
    context = multiprocessing.get_context("fork")
    reader, writer = context.Pipe(duplex=False)
    proc = context.Process(target=_engine_like, args=(cleanup_s, writer))
    proc.start()
    try:
        assert reader.poll(30) and reader.recv()
        started = time.monotonic()
        shutdown(
            [proc],
            timeout=args.shutdown_timeout,
            retirements={},
            reap_timeout=process_reap_timeout(args),
        )
        proc.join(10)
        elapsed = time.monotonic() - started
        assert proc.exitcode == exitcode
        assert elapsed < (2.0 if exitcode else 5.0)
    finally:
        if proc.is_alive():
            proc.kill()
            proc.join(5)
