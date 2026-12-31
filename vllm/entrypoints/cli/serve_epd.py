# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch EPD locally; set shared media options only in engine arguments."""

import argparse
import asyncio
import json
import logging
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
from contextlib import suppress

import regex as re

from vllm import envs
from vllm.entrypoints.cli.types import CLISubcommand

logger = logging.getLogger(__name__)
# Allow large Host KV mappings to drain and unmap before a 120s container stop.
_STOP_TIMEOUT_S = 105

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


def _backend_args(encoder_args: str, engine_args: str) -> tuple[list[str], list[str]]:
    parser = _serve_parser()
    defaults = parser.parse_args(["placeholder"])
    encoder_tokens = shlex.split(encoder_args)
    engine_tokens = shlex.split(engine_args)

    # Same rule `vllm serve` uses to find a command-line --model; a config
    # file's model stays allowed because the positional MODEL takes priority.
    if any(re.match(r"^--model(=.+|$)", t) for t in encoder_tokens + engine_tokens):
        raise ValueError(
            "Pass the model as the serve-epd MODEL argument, not as --model "
            "in --encoder-args or --engine-args"
        )
    encoder = parser.parse_args(["placeholder", *encoder_tokens])
    engine = parser.parse_args(["placeholder", *engine_tokens])
    conflicts = [
        name
        for name in sorted(_MEDIA_OPTIONS)
        if getattr(encoder, name.replace("-", "_"))
        != getattr(defaults, name.replace("-", "_"))
    ]
    if conflicts:
        raise ValueError(
            "Media options must be set only in --engine-args; serve-epd "
            "automatically forwards them to the encoder: "
            + ", ".join("--" + name for name in conflicts)
        )

    # The consumer normally receives only references. Enforce this limit on
    # the original images, in one encoder request. Keep encoder-only settings.
    limit = engine.mm_max_new_images
    if limit is not None:
        if encoder.mm_max_new_images not in (None, limit):
            raise ValueError("Conflicting --mm-max-new-images limits")
        if limit and int(os.getenv("ENCODER_MAX_BATCH_SIZE", "0")) > 0:
            raise ValueError("--mm-max-new-images requires ENCODER_MAX_BATCH_SIZE=0")
        if encoder.mm_max_new_images is None:
            encoder_tokens.append(f"--mm-max-new-images={limit}")

    for name in sorted(_MEDIA_OPTIONS):
        dest = name.replace("-", "_")
        value = getattr(engine, dest)
        if value == getattr(defaults, dest):
            continue
        # Media booleans default to False, so a changed value is True.
        if isinstance(value, bool):
            encoder_tokens.append("--" + name)
        elif isinstance(value, list) and len(value) > 1:
            encoder_tokens.extend(["--" + name, *map(str, value)])
        else:
            # "--name=value" keeps values such as "-1.0" from reading as options.
            if isinstance(value, list):
                value = value[0]
            elif value is None or isinstance(value, dict):
                value = json.dumps(value)
            encoder_tokens.append(f"--{name}={value}")
    return encoder_tokens, engine_tokens


def _router_command(args: argparse.Namespace, rust: bool) -> list[str]:
    bind = ["--host", args.host, "--port", str(args.port)]
    encoder = f"http://127.0.0.1:{args.encoder_port}"
    engine = f"http://127.0.0.1:{args.engine_port}"
    if rust:
        router = shutil.which("vllm-router")
        if not router:
            raise ValueError("Rust serve-epd requires vllm-router on PATH")
        return [
            router,
            *bind,
            "--worker-urls",
            engine,
            "--epd-config",
            json.dumps({"encoder_urls": [encoder]}),
            "--policy",
            "random",
            "--prometheus-host",
            "127.0.0.1",
            "--prometheus-port",
            str(args.router_metrics_port),
            "--worker-startup-timeout-secs",
            str(envs.VLLM_ENGINE_READY_TIMEOUT_S),
            "--worker-startup-check-interval",
            "1",
        ]
    return [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "epd-proxy",
        *bind,
        "--encode-servers-urls",
        encoder,
        "--decode-servers-urls",
        engine,
    ]


def _use_rust(args: argparse.Namespace, backends: dict[str, list[str]]) -> bool:
    """Choose the router and both frontends together, before any bind."""
    forced = envs.VLLM_USE_RUST_FRONTEND
    if forced is not None:
        return forced

    from vllm.entrypoints.cli.frontend_selection import probe_rust_frontend

    try:
        if args.encoder_device != "cpu":
            raise ValueError("Auto requires a CPU encoder")
        if int(os.getenv("ENCODER_MAX_BATCH_SIZE", "0")):
            raise ValueError("Encoder batch splitting requires the Python proxy")
        router = _router_command(args, True)
        help_text = subprocess.run(
            [router[0], "--help"], capture_output=True, timeout=10, check=True
        ).stdout
        if b"--epd-config" not in help_text:
            raise ValueError("vllm-router lacks HTTP EPD support")
        parser = _serve_parser()
        for role, tokens in backends.items():
            backend = parser.parse_args(tokens)
            backend.model = backend.model_tag
            if (
                backend.headless
                or backend.api_server_count == 0
                or backend.language_model_only
            ):
                raise ValueError("Auto requires two multimodal HTTP servers")
            if backend.mm_encoder_only != (role == "encoder"):
                raise ValueError("Unexpected EPD backend role")
            probe_rust_frontend(backend, automatic=True, epd=True)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        logger.warning("EPD frontend=python mode=auto reason=%s", exc)
        return False
    logger.info("EPD frontend=rust mode=auto")
    return True


async def _wait_for_encoder(port: int, waiters: list[asyncio.Future]) -> None:
    # The HTTP router checks its inference workers but not the EPD encoder.
    import httpx

    async with httpx.AsyncClient(timeout=1, trust_env=False) as client:
        while not any(task.done() for task in waiters):
            with suppress(httpx.TransportError):
                response = await client.get(f"http://127.0.0.1:{port}/health")
                if response.status_code == 200:
                    return
            await asyncio.wait(
                waiters, timeout=0.5, return_when=asyncio.FIRST_COMPLETED
            )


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

        backends = {
            "encoder": [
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
        }
        rust = _use_rust(args, backends)
        commands = {
            role: [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", *tokens]
            for role, tokens in backends.items()
        }
        commands["proxy"] = _router_command(args, rust)
        processes = []
        loop = asyncio.get_running_loop()
        stopped = loop.create_future()
        waiters: list[asyncio.Future] = [stopped]

        def stop():
            if not stopped.done():
                stopped.set_result(None)

        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, stop)

        try:
            for name, command in commands.items():
                if rust and name == "proxy":
                    try:
                        await asyncio.wait_for(
                            _wait_for_encoder(args.encoder_port, waiters),
                            envs.VLLM_ENGINE_READY_TIMEOUT_S,
                        )
                    except TimeoutError:
                        logger.error("Timed out waiting for the EPD encoder")
                        return 1
                    if any(task.done() for task in waiters):
                        break
                env = os.environ.copy()
                env["VLLM_USE_RUST_FRONTEND"] = "1" if rust else "0"
                if name == "encoder":
                    # The probe may have resolved a SHM name in the parent.
                    # The encoder needs its own independent ring.
                    env.pop("VLLM_OBJECT_STORAGE_SHM_BUFFER_NAME", None)
                    if args.encoder_device:
                        env["VLLM_TARGET_DEVICE"] = args.encoder_device
                process = await asyncio.create_subprocess_exec(
                    *command, env=env, start_new_session=True
                )
                processes.append(process)
                waiters.append(asyncio.create_task(process.wait()))
            await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for process in processes:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
            try:
                await asyncio.wait_for(
                    asyncio.gather(*(process.wait() for process in processes)),
                    _STOP_TIMEOUT_S,
                )
            except TimeoutError:
                # A backend can ignore SIGTERM, for example while it loads
                # weights; do not keep the launcher alive behind it.
                for process in processes:
                    if process.returncode is None:
                        logger.warning(
                            "Backend pid %d did not stop within %d s; killing it",
                            process.pid,
                            _STOP_TIMEOUT_S,
                        )
                        with suppress(ProcessLookupError):
                            os.killpg(process.pid, signal.SIGKILL)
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
        parser.add_argument(
            "--router-metrics-port",
            type=int,
            default=29000,
            help="Loopback metrics port for the Rust EPD router",
        )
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
