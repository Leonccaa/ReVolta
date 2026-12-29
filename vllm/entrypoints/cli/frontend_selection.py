# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adapt vLLM's frontend selection to the ReVolta rollout."""

import argparse
import os
from dataclasses import dataclass, field
from importlib.metadata import entry_points

import vllm.envs as envs
from vllm.config import ModelConfig
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.logger import init_logger
from vllm.plugins import DEFAULT_PLUGINS_GROUP, STAT_LOGGER_PLUGINS_GROUP
from vllm.revolta_profiles import get_revolta_model_profile
from vllm.v1.utils import check_rust_frontend, rust_frontend_args

logger = init_logger(__name__)


@dataclass(frozen=True)
class RustFrontend:
    binary: str
    args_json: str = field(repr=False)


def _has_plugin(group: str) -> bool:
    allowed = envs.VLLM_PLUGINS
    return any(
        (allowed is None or plugin.name in allowed)
        and (plugin.dist is None or plugin.dist.name != "revolta")
        for plugin in entry_points(group=group)
    )


def _check_scope(
    args: argparse.Namespace, *, automatic: bool, epd: bool
) -> ModelConfig | None:
    if getattr(args, "grpc", False) or (args.api_server_count or 1) != 1:
        raise ValueError("Rust frontend requires a single HTTP API server")
    if (
        args.data_parallel_size != 1
        or envs.VLLM_DP_SIZE != 1
        or args.data_parallel_size_local not in (None, 1)
        or args.data_parallel_backend == "ray"
        or args.data_parallel_multi_port_external_lb
        or args.data_parallel_external_lb
        or args.data_parallel_hybrid_lb
        or args.data_parallel_rank is not None
        or args.data_parallel_start_rank is not None
    ):
        raise ValueError("Rust frontend requires a single local engine (DP1)")
    if _has_plugin(STAT_LOGGER_PLUGINS_GROUP):
        raise ValueError("Custom stat loggers require Python")
    if not automatic:
        return None
    if not args.language_model_only:
        if not epd and (args.ec_transfer_config is not None or args.mm_encoder_only):
            raise ValueError("Auto requires local encoding")
        # Rust would silently replace the Python LRU with inline media,
        # losing UUID reuse even if the binary accepts the default size.
        if args.mm_processor_cache_type != "shm" and args.mm_processor_cache_gb != 0:
            raise ValueError("Auto requires SHM or a disabled media processor cache")
    encoder = epd and args.mm_encoder_only
    if encoder:
        if (
            args.tensor_parallel_size != 1
            or args.pipeline_parallel_size != 1
            or args.prefill_context_parallel_size != 1
        ):
            raise ValueError("Auto requires a single CPU encoder")
    elif not args.enable_auto_tool_choice:
        raise ValueError("Auto requires automatic tool choice")
    if _has_plugin(DEFAULT_PLUGINS_GROUP):
        raise ValueError("Auto excludes third-party general plugins")
    if any(key.startswith("SAGEMAKER_") for key in os.environ):
        raise ValueError("Auto excludes SageMaker")
    model = AsyncEngineArgs.from_cli_args(args).create_model_config()
    profile = get_revolta_model_profile(model)
    if model.runner_type != "generate" or profile is None:
        raise ValueError("Auto requires a supported generation model")
    if not encoder and not profile.admits_parallel(
        args.tensor_parallel_size, args.decode_context_parallel_size
    ):
        raise ValueError("Auto requires a supported model parallel configuration")
    profile.check_rust_auto(model, args, epd=epd)
    return model


def probe_rust_frontend(
    args: argparse.Namespace, *, automatic: bool, epd: bool = False
) -> RustFrontend:
    """Validate a backend without changing the supervisor's frontend mode."""
    binary = envs.VLLM_RUST_FRONTEND_PATH
    if not binary:
        raise FileNotFoundError("Rust frontend vllm-rs is not installed")
    model = _check_scope(args, automatic=automatic, epd=epd)
    if model is None:
        model = AsyncEngineArgs.from_cli_args(args).create_model_config()
    media_options = None
    if not args.language_model_only:
        from vllm.entrypoints.cli.rust_multimodal import rust_media_options

        if model.is_multimodal_model:
            media_options = rust_media_options(args, model)
    profile = get_revolta_model_profile(model)
    if profile and profile.RUST_STRING_CHAT_FORMAT:
        fmt = args.chat_template_content_format
        if fmt == "string" or (
            fmt == "auto"
            and not (args.chat_template or args.trust_request_chat_template)
        ):
            # Plain Rust string mode interleaves placeholders. An old binary
            # must reject the prefixed form during the startup probe.
            args = argparse.Namespace(**vars(args))
            args.chat_template_content_format = (
                "string_with_media_prefix"
                if media_options and not args.interleave_mm_strings
                else "string"
            )
    payload = rust_frontend_args(
        args,
        media_options=media_options,
        hf_sanitize=bool(profile and profile.RUST_HF_SANITIZE),
    )
    check_rust_frontend(binary, payload)
    return RustFrontend(binary, payload)


def select_frontend(args: argparse.Namespace) -> RustFrontend | None:
    """Choose once before binding HTTP or starting workers. Never replay a request."""
    forced = envs.VLLM_USE_RUST_FRONTEND
    if args.headless or args.api_server_count == 0:
        # A standalone Rust frontend starts a headless engine with forced mode.
        if forced is None:
            os.environ["VLLM_USE_RUST_FRONTEND"] = "0"
        return None
    if forced is False:
        logger.info("Frontend selection: frontend=python mode=forced")
        return None

    try:
        frontend = probe_rust_frontend(args, automatic=forced is None)
    except (OSError, RuntimeError, ValueError) as exc:
        if forced:
            raise
        os.environ["VLLM_USE_RUST_FRONTEND"] = "0"
        logger.warning("Frontend selection: frontend=python mode=auto reason=%s", exc)
        return None

    # Spawned EngineCore processes must see the resolved mode for admission.
    os.environ["VLLM_USE_RUST_FRONTEND"] = "1"
    logger.info(
        "Frontend selection: frontend=rust mode=%s", "forced" if forced else "auto"
    )
    return frontend
