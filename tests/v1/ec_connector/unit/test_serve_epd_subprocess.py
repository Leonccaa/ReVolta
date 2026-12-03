# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the real EPD process manager with three small Python services."""

import asyncio
import json
import os
import signal
import socket
import sys
from contextlib import suppress

import pytest

STUB = r"""
import json, os, signal, socket, sys
from pathlib import Path
role, host, port, directory = sys.argv[1:]
root = Path(directory)
sock = socket.socket()
sock.bind((host, int(port)))
sock.listen()
def stop(signum, frame):
    (root / (role + '.stopped')).write_text(str(signum))
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
(root / (role + '.json')).write_text(
    json.dumps({'pid': os.getpid(), 'address': sock.getsockname()}))
while True:
    signal.pause()
"""

HARNESS = r"""
import argparse, asyncio, sys
from vllm.entrypoints.cli import serve_epd
stub, directory, encoder_port, engine_port, proxy_port = sys.argv[1:]
spawn = asyncio.create_subprocess_exec
async def start(*cmd, **kwargs):
    role = 'proxy' if 'epd-proxy' in cmd else (
        'encoder' if '--mm-encoder-only' in cmd else 'engine')
    host = cmd[cmd.index('--host') + 1]
    port = cmd[cmd.index('--port') + 1]
    return await spawn(sys.executable, '-u', '-c', stub, role, host, port,
                       directory, **kwargs)
asyncio.create_subprocess_exec = start
args = argparse.Namespace(model='test', host='0.0.0.0', port=int(proxy_port),
    encoder_port=int(encoder_port), engine_port=int(engine_port),
    shared_dir=directory, encoder_args='', engine_args='')
sys.exit(asyncio.run(serve_epd.run(args)))
"""


def free_ports():
    sockets = [socket.socket() for _ in range(3)]
    try:
        for sock in sockets:
            sock.bind(("127.0.0.1", 0))
        return [sock.getsockname()[1] for sock in sockets]
    finally:
        for sock in sockets:
            sock.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("cause", ["encoder", "engine", "proxy", "SIGTERM", "SIGINT"])
async def test_real_processes_stop_together(tmp_path, cause):
    try:
        ports = free_ports()
    except PermissionError:
        pytest.skip("sandbox does not permit loopback bind")
    parent = await asyncio.create_subprocess_exec(
        sys.executable,
        "-u",
        "-c",
        HARNESS,
        STUB,
        str(tmp_path),
        *(str(port) for port in ports),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=True,
    )
    stdout = parent.stdout
    assert stdout is not None
    roles = ("encoder", "engine", "proxy")
    try:

        async def wait_for_ready():
            while not all((tmp_path / f"{role}.json").exists() for role in roles):
                if parent.returncode is not None:
                    raise AssertionError((await stdout.read()).decode())
                await asyncio.sleep(0.02)

        await asyncio.wait_for(wait_for_ready(), 20)
        children = {
            role: json.loads((tmp_path / f"{role}.json").read_text()) for role in roles
        }
        assert [children[role]["address"][0] for role in roles] == [
            "127.0.0.1",
            "127.0.0.1",
            "0.0.0.0",
        ]
        assert [children[role]["address"][1] for role in roles] == ports
        if cause in roles:
            os.kill(children[cause]["pid"], signal.SIGTERM)
        else:
            os.kill(parent.pid, getattr(signal, cause))
        output = await asyncio.wait_for(parent.communicate(), 10)
        assert parent.returncode != 0, output[0].decode()
        for role in roles:
            assert (tmp_path / f"{role}.stopped").read_text() == str(signal.SIGTERM)
            with pytest.raises(ProcessLookupError):
                os.kill(children[role]["pid"], 0)
    finally:
        with suppress(ProcessLookupError):
            os.killpg(parent.pid, signal.SIGKILL)
        await parent.wait()
