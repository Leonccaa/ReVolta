# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch an encoder, an inference server, and an EPD proxy locally."""

import argparse
import asyncio
import json
import logging
import os
import shlex
import signal
import sys
import tempfile
from contextlib import suppress

from vllm.entrypoints.cli.types import CLISubcommand

logger = logging.getLogger(__name__)

# Settings that determine media inputs, processing, or the model configuration.
_MEDIA_OPTIONS = {
    "allowed-local-media-path",
    "allowed-media-domains",
    "code-revision",
    "config-format",
    "enable-mm-embeds",
    "hf-config-path",
    "hf-overrides",
    "interleave-mm-strings",
    "language-model-only",
    "limit-mm-per-prompt",
    "media-io-kwargs",
    "mm-processor-kwargs",
    "model-impl",
    "revision",
    "served-model-name",
    "skip-tokenizer-init",
    "tokenizer",
    "tokenizer-mode",
    "tokenizer-revision",
    "trust-remote-code",
    "trust-request-mm-kwargs",
    "video-pruning-rate",
}


def _serve_parser():
    from vllm.entrypoints.cli.serve import ServeSubcommand
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = FlexibleArgumentParser()
    return ServeSubcommand().subparser_init(parser.add_subparsers())


def _split_options(args: list[str], parser) -> list[tuple[str | None, list[str]]]:
    groups: list[tuple[str | None, list[str]]] = []
    i = 0
    while i < len(args):
        token = args[i]
        key, equal, value = token.partition("=")
        option, dot, suffix = key.partition(".")
        if not option.startswith("--"):
            groups.append((None, [token]))
            i += 1
            continue
        match = parser._parse_optional(option.replace("_", "-"))
        action = match[0] if match else None
        name = action.dest.replace("_", "-") if action else None
        if action is None or name not in _MEDIA_OPTIONS | {"model"}:
            groups.append((None, [token]))
            i += 1
            continue
        canonical = match[1] + dot + suffix + equal + value
        start = i
        i += 1
        if not equal and action.nargs != 0 and i < len(args):
            i += 1
            if action.nargs in ("+", "*"):
                while i < len(args) and not args[i].startswith("-"):
                    i += 1
        groups.append((name, [canonical, *args[start + 1 : i]]))
    return groups


def _backend_args(encoder_args: str, engine_args: str) -> tuple[list[str], list[str]]:
    parser = _serve_parser()
    engine = _split_options(shlex.split(engine_args), parser)
    encoder = _split_options(shlex.split(encoder_args), parser)
    shared = {name for name, _ in engine if name in _MEDIA_OPTIONS}
    conflicts = {name for name, _ in encoder if name in shared}
    if conflicts:
        logger.warning(
            "Encoder arguments overridden by engine arguments: %s",
            ", ".join("--" + name for name in sorted(conflicts)),
        )
    if any(name == "model" for name, _ in encoder + engine):
        logger.warning("Ignoring --model in backend arguments; use the launcher model")
    encoder_tokens = [
        token
        for name, tokens in encoder
        if name not in shared and name != "model"
        for token in tokens
    ]
    encoder_tokens.extend(
        token for name, tokens in engine if name in shared for token in tokens
    )
    engine_tokens = [
        token for name, tokens in engine if name != "model" for token in tokens
    ]
    return encoder_tokens, engine_tokens


async def run(args: argparse.Namespace) -> int:
    encoder_args, engine_args = _backend_args(args.encoder_args, args.engine_args)
    dtype = args.dtype
    if args.encoder_device == "cpu" and dtype == "auto":
        import torch

        from vllm.platforms import current_platform

        dtype = (
            "bfloat16"
            if torch.bfloat16 in current_platform.supported_dtypes
            else "half"
        )
    with tempfile.TemporaryDirectory(prefix="vllm-epd-") as shared:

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
                "--mm-encoder-only",
                "--ec-transfer-config",
                ec_config("ec_producer"),
                *encoder_args,
                "--dtype",
                dtype,
                "--host",
                "127.0.0.1",
                "--port",
                str(args.encoder_port),
            ],
            "engine": [
                sys.executable,
                "-m",
                "vllm.entrypoints.cli.main",
                "serve",
                args.model,
                "--ec-transfer-config",
                ec_config("ec_consumer"),
                *engine_args,
                "--dtype",
                dtype,
                "--host",
                "127.0.0.1",
                "--port",
                str(args.engine_port),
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
        loop = asyncio.get_running_loop()
        stopped = loop.create_future()

        def stop():
            if not stopped.done():
                stopped.set_result(None)

        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, stop)

        try:
            for name, command in commands.items():
                env = os.environ.copy()
                if name == "encoder" and args.encoder_device:
                    env["VLLM_TARGET_DEVICE"] = args.encoder_device
                process = await asyncio.create_subprocess_exec(
                    *command, env=env, start_new_session=True
                )
                processes.append(process)
            waiters = [asyncio.create_task(process.wait()) for process in processes]
            await asyncio.wait([*waiters, stopped], return_when=asyncio.FIRST_COMPLETED)
        finally:
            for process in processes:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
            await asyncio.gather(*(process.wait() for process in processes))
            for sig in (signal.SIGINT, signal.SIGTERM):
                loop.remove_signal_handler(sig)
        return 0 if stopped.done() else 1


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
        parser.add_argument("--encoder-device", choices=("cpu",))
        parser.add_argument(
            "--dtype",
            default="auto",
            help=(
                "Shared dtype; auto with CPU encoder uses bfloat16 if the GPU "
                "supports it, otherwise half"
            ),
        )
        parser.add_argument(
            "--encoder-args", default="", help="Extra encoder arguments"
        )
        parser.add_argument("--engine-args", default="", help="Extra engine arguments")
        return parser


def cmd_init():
    return [ServeEPDSubcommand()]
