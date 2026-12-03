# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch an encoder, an inference server, and an EPD proxy locally."""

import argparse
import asyncio
import json
import shlex
import signal
import sys
import tempfile
from contextlib import suppress

from vllm.entrypoints.cli.types import CLISubcommand


async def run(args: argparse.Namespace) -> int:
    with tempfile.TemporaryDirectory(prefix="vllm-epd-", dir=args.shared_dir) as shared:

        def ec_config(role):
            return json.dumps(
                {
                    "ec_connector": "ECExampleConnector",
                    "ec_role": role,
                    "ec_connector_extra_config": {"shared_storage_path": shared},
                }
            )

        commands = {
            "encoder": [
                sys.executable,
                "-m",
                "vllm.entrypoints.cli.main",
                "serve",
                args.model,
                "--host",
                "127.0.0.1",
                "--port",
                str(args.encoder_port),
                "--mm-encoder-only",
                "--ec-transfer-config",
                ec_config("ec_producer"),
                *shlex.split(args.encoder_args),
            ],
            "engine": [
                sys.executable,
                "-m",
                "vllm.entrypoints.cli.main",
                "serve",
                args.model,
                "--host",
                "127.0.0.1",
                "--port",
                str(args.engine_port),
                "--ec-transfer-config",
                ec_config("ec_consumer"),
                *shlex.split(args.engine_args),
            ],
            "proxy": [
                sys.executable,
                "-m",
                "vllm.entrypoints.cli.main",
                "epd-proxy",
                "--host",
                args.host,
                "--port",
                str(args.port),
                "--encode-servers-urls",
                f"http://127.0.0.1:{args.encoder_port}",
                "--decode-servers-urls",
                f"http://127.0.0.1:{args.engine_port}",
            ],
        }
        processes = []
        readers = []
        loop = asyncio.get_running_loop()
        stopped = loop.create_future()

        def stop():
            if not stopped.done():
                stopped.set_result(None)

        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, stop)

        async def copy_output(name, stream):
            while line := await stream.readline():
                sys.stdout.buffer.write(f"[{name}] ".encode() + line)
                sys.stdout.buffer.flush()

        try:
            for name, command in commands.items():
                process = await asyncio.create_subprocess_exec(
                    *command,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                )
                processes.append(process)
                readers.append(asyncio.create_task(copy_output(name, process.stdout)))
            waiters = [asyncio.create_task(process.wait()) for process in processes]
            await asyncio.wait([*waiters, stopped], return_when=asyncio.FIRST_COMPLETED)
        finally:
            for process in processes:
                if process.returncode is None:
                    with suppress(ProcessLookupError):
                        process.terminate()
            await asyncio.gather(*(process.wait() for process in processes))
            await asyncio.gather(*readers)
            for sig in (signal.SIGINT, signal.SIGTERM):
                loop.remove_signal_handler(sig)
        return 1


class ServeEPDSubcommand(CLISubcommand):
    name = "serve-epd"

    @staticmethod
    def cmd(args: argparse.Namespace) -> None:
        raise SystemExit(asyncio.run(run(args)))

    def subparser_init(self, subparsers):
        parser = subparsers.add_parser(self.name, help=__doc__)
        parser.add_argument("model", help="Model checkpoint for both backends")
        parser.add_argument("--host", default="0.0.0.0", help="Proxy bind address")
        parser.add_argument("--port", type=int, default=8000, help="Proxy port")
        parser.add_argument("--encoder-port", type=int, default=8001)
        parser.add_argument("--engine-port", type=int, default=8002)
        parser.add_argument("--shared-dir", help="Parent directory for EC data")
        parser.add_argument(
            "--encoder-args", default="", help="Extra encoder arguments"
        )
        parser.add_argument("--engine-args", default="", help="Extra engine arguments")
        return parser


def cmd_init():
    return [ServeEPDSubcommand()]
