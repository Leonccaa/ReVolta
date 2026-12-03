# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import argparse
import asyncio
import json
import signal

import pytest

from vllm.entrypoints.cli import serve_epd


@pytest.mark.asyncio
@pytest.mark.parametrize("cause", ["encoder", "engine", "proxy", "signal"])
async def test_process_lifecycle_and_bind_addresses(monkeypatch, tmp_path, cause):
    commands = []
    children = []
    handlers = {}
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(
        loop, "add_signal_handler", lambda sig, cb: handlers.update({sig: cb})
    )
    monkeypatch.setattr(loop, "remove_signal_handler", lambda sig: True)

    class Child:
        def __init__(self):
            self.returncode = None
            self.done = asyncio.Event()
            self.stdout = self
            self.terminated = False

        async def readline(self):
            await self.done.wait()
            return b""

        async def wait(self):
            await self.done.wait()
            return self.returncode

        def terminate(self):
            self.terminated = True
            self.returncode = -15
            self.done.set()

    async def spawn(*command, **kwargs):
        commands.append(command)
        child = Child()
        children.append(child)
        if len(children) == 3:
            if cause == "signal":
                loop.call_soon(handlers[signal.SIGTERM])
            else:
                target = children[["encoder", "engine", "proxy"].index(cause)]
                target.returncode = 7
                target.done.set()
        return child

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    args = argparse.Namespace(
        model="model",
        host="0.0.0.0",
        port=8000,
        encoder_port=8001,
        engine_port=8002,
        shared_dir=str(tmp_path),
        encoder_args="--device cpu",
        engine_args="--tensor-parallel-size 4",
    )
    assert await serve_epd.run(args) == 1
    assert len(children) == 3
    assert sum(child.terminated for child in children) == (
        3 if cause == "signal" else 2
    )
    for command in commands[:2]:
        assert command[command.index("--host") + 1] == "127.0.0.1"
    assert commands[2][commands[2].index("--host") + 1] == "0.0.0.0"
    for index, role in enumerate(("ec_producer", "ec_consumer")):
        config = json.loads(
            commands[index][commands[index].index("--ec-transfer-config") + 1]
        )
        assert config["ec_role"] == role
        assert config["ec_connector"] == "ECExampleConnector"
    assert "--mm-encoder-only" in commands[0]
    assert "--device" in commands[0] and "cpu" in commands[0]
