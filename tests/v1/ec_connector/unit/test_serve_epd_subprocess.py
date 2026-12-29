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
import json, os, signal, socket, subprocess, sys, time
from pathlib import Path
role, host, port, directory, arguments = sys.argv[1:]
print('x' * 70000)
root = Path(directory)
sock = socket.socket()
sock.bind((host, int(port)))
sock.listen()
grand_code = '''import signal, sys
from pathlib import Path
p = Path(sys.argv[1])
def stop(sig, frame):
    p.with_name(p.name + '.stopped').write_text(str(sig))
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
p.write_text('ready')
signal.pause()
'''
grand_ready = root / (role + '.grand-ready')
grand = subprocess.Popen([sys.executable, '-c', grand_code, str(grand_ready)])
while not grand_ready.exists():
    time.sleep(0.01)
def stop(signum, frame):
    grand.wait()
    (root / (role + '.stopped')).write_text(str(signum))
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
if (root / (role + '.ignore-term')).exists():
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
(root / (role + '.json')).write_text(
    json.dumps({'pid': os.getpid(), 'address': sock.getsockname(),
                'argv': json.loads(arguments)['argv'],
                'inherited': json.loads(arguments)['inherited'],
                'shm': os.environ.get('VLLM_OBJECT_STORAGE_SHM_BUFFER_NAME'),
                'frontend': os.environ.get('VLLM_USE_RUST_FRONTEND'),
                'device': os.environ.get('VLLM_TARGET_DEVICE')}))
while role == "encoder":
    with sock.accept()[0] as conn:
        if conn.recv(1024).startswith(b"GET /health "):
            status = b"503 Unavailable" if (root / "hold").exists() else b"200 OK"
            conn.sendall(b"HTTP/1.0 " + status + b"\r\nContent-Length: 0\r\n\r\n")
            (root / "checked").touch()
while True:
    signal.pause()
"""

HARNESS = r"""
import argparse, asyncio, json, sys
import torch
from vllm import platforms
from vllm.entrypoints.cli import serve_epd
serve_epd._STOP_TIMEOUT_S = 2
stub, directory, encoder_port, engine_port, proxy_port, bf16 = sys.argv[1:]
type(platforms.current_platform).supported_dtypes = property(
    lambda self: [torch.bfloat16, torch.float16] if bf16 == '1' else [torch.float16])
spawn = asyncio.create_subprocess_exec
async def start(*cmd, **kwargs):
    role = 'proxy' if 'serve' not in cmd else (
        'encoder' if '--mm-encoder-only' in cmd else 'engine')
    host = cmd[len(cmd) - 1 - cmd[::-1].index('--host') + 1]
    port = cmd[len(cmd) - 1 - cmd[::-1].index('--port') + 1]
    return await spawn(sys.executable, '-u', '-c', stub, role, host, port,
                       directory, json.dumps({
                           "argv": cmd,
                           "inherited": kwargs.get("stdout") is None
                           and kwargs.get("stderr") is None,
                       }), **kwargs)
asyncio.create_subprocess_exec = start
args = argparse.Namespace(model='test', host='0.0.0.0', port=int(proxy_port),
    encoder_port=int(encoder_port), engine_port=int(engine_port),
    encoder_device='cpu', dtype='auto', router_metrics_port=29000,
    encoder_args='--host 0.0.0.0 --port 1 --dtype float',
    engine_args='--host 0.0.0.0 --port 1 --dtype float --served-model-name test '
        '--mm-processor-kwargs.max_pixels=1024 --trust-remote-code')
sys.exit(asyncio.run(serve_epd.run(args)))
"""


def _option(argv, name):
    """Value of an option written as "name value" or "name=value"."""
    for i, token in enumerate(argv):
        if token == name:
            return argv[i + 1]
        if token.startswith(name + "="):
            return token.split("=", 1)[1]
    raise AssertionError(f"{name} not in {argv}")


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
@pytest.mark.parametrize(
    "cause",
    ["encoder", "engine", "proxy", "SIGTERM", "SIGINT", "stuck-engine", "stop-loading"],
)
async def test_real_processes_stop_together(tmp_path, cause):
    # stuck-engine: the encoder exits and the engine ignores SIGTERM.
    stuck = cause == "stuck-engine"
    if stuck:
        (tmp_path / "engine.ignore-term").touch()
        cause = "encoder"
    try:
        ports = free_ports()
    except PermissionError:
        pytest.skip("sandbox does not permit loopback bind")
    hold = cause in ("SIGTERM", "stop-loading")
    if hold:
        (tmp_path / "hold").touch()
    rust = cause != "SIGINT"
    if rust:
        (tmp_path / "vllm-router").symlink_to(sys.executable)
    parent = await asyncio.create_subprocess_exec(
        sys.executable,
        "-u",
        "-c",
        HARNESS,
        STUB,
        str(tmp_path),
        *(str(port) for port in ports),
        "1" if cause == "SIGINT" else "0",
        env={
            **os.environ,
            "VLLM_USE_RUST_FRONTEND": str(int(rust)),
            "VLLM_ENGINE_READY_TIMEOUT_S": "1800",
            "VLLM_OBJECT_STORAGE_SHM_BUFFER_NAME": "parent-ring",
            "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
        },
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
        start_new_session=True,
    )
    roles = ("encoder", "engine", "proxy")
    try:

        async def wait_for_files(*names):
            while not all((tmp_path / name).exists() for name in names):
                if parent.returncode is not None:
                    raise AssertionError("launcher exited before children were ready")
                await asyncio.sleep(0.02)

        if hold:
            await asyncio.wait_for(wait_for_files("checked", "engine.json"), 20)
            assert not (tmp_path / "proxy.json").exists()
            if cause == "stop-loading":
                parent.terminate()
                await asyncio.wait_for(parent.wait(), 10)
                assert parent.returncode == 0
                assert not (tmp_path / "proxy.json").exists()
                assert (tmp_path / "encoder.stopped").exists()
                assert (tmp_path / "engine.stopped").exists()
                return
            (tmp_path / "hold").unlink()

        await asyncio.wait_for(wait_for_files(*(f"{r}.json" for r in roles)), 20)
        children = {
            role: json.loads((tmp_path / f"{role}.json").read_text()) for role in roles
        }
        assert all(children[role]["inherited"] for role in roles)
        assert [children[role]["address"][0] for role in roles] == [
            "127.0.0.1",
            "127.0.0.1",
            "0.0.0.0",
        ]
        assert [children[role]["address"][1] for role in roles] == ports
        for role, expected_role in (
            ("encoder", "ec_producer"),
            ("engine", "ec_consumer"),
        ):
            argv = children[role]["argv"]
            config = json.loads(argv[argv.index("--ec-transfer-config") + 1])
            assert config["ec_connector"] == "ECExampleConnector"
            assert config["ec_role"] == expected_role
            assert argv[len(argv) - 1 - argv[::-1].index("--dtype") + 1] == (
                "bfloat16" if cause == "SIGINT" else "half"
            )
            assert _option(argv, "--served-model-name") == "test"
        encoder_argv = children["encoder"]["argv"]
        assert json.loads(_option(encoder_argv, "--mm-processor-kwargs")) == {
            "max_pixels": 1024
        }
        assert "--trust-remote-code" in encoder_argv
        assert "--mm-encoder-only" in encoder_argv
        assert children["encoder"]["device"] == "cpu"
        assert children["engine"]["shm"] == "parent-ring"
        assert children["encoder"]["shm"] is None
        assert (
            children["encoder"]["frontend"]
            == children["engine"]["frontend"]
            == str(int(rust))
        )
        proxy = children["proxy"]["argv"]
        if rust:
            assert proxy[0] == str(tmp_path / "vllm-router")
            assert _option(proxy, "--worker-startup-timeout-secs") == "1800"
            assert json.loads(_option(proxy, "--epd-config")) == {
                "encoder_urls": [f"http://127.0.0.1:{ports[0]}"]
            }
            assert _option(proxy, "--worker-urls") == f"http://127.0.0.1:{ports[1]}"
        else:
            assert "epd-proxy" in proxy
        if cause in roles:
            os.kill(children[cause]["pid"], signal.SIGKILL)
        else:
            os.kill(parent.pid, getattr(signal, cause))
        await asyncio.wait_for(parent.communicate(), 10)
        assert parent.returncode == (0 if cause.startswith("SIG") else 1)
        for role in roles:
            killed = role == cause or (stuck and role == "engine")
            if not killed:
                assert (tmp_path / f"{role}.stopped").read_text() == str(signal.SIGTERM)
            assert (tmp_path / f"{role}.stopped").exists() != killed
            if not (stuck and role == "engine"):
                assert (tmp_path / f"{role}.grand-ready.stopped").exists()
            with pytest.raises(ProcessLookupError):
                os.kill(children[role]["pid"], 0)
    finally:
        for role in roles:
            path = tmp_path / f"{role}.json"
            if path.exists():
                with suppress(ProcessLookupError):
                    os.killpg(json.loads(path.read_text())["pid"], signal.SIGKILL)
        with suppress(ProcessLookupError):
            os.killpg(parent.pid, signal.SIGKILL)
        await parent.wait()
