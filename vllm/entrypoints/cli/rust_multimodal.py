# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Image options for the supervised Rust frontend. No engine wire changes."""

import argparse

from vllm import envs
from vllm.config import ModelConfig
from vllm.config.vllm import _apply_default_mm_limits
from vllm.revolta_profiles import get_revolta_model_profile


def rust_image_options(
    args: argparse.Namespace, model: ModelConfig
) -> dict[str, object]:
    """Use the engine's profile and operator limits for an image-only service."""
    profile = get_revolta_model_profile(model)
    mm = model.get_multimodal_config()
    if profile is None or profile.RUST_IMAGE_MAX_PIXELS is None:
        raise ValueError("Rust image input is not enabled for this model")
    # The upstream connector's file reader cannot reserve bytes before I/O.
    if args.allowed_local_media_path:
        raise ValueError("Use Python for --allowed-local-media-path")
    if args.ec_transfer_config is not None or mm.enable_mm_embeds:
        raise ValueError("Use Python for external encoders or embedding inputs")
    if args.mm_max_new_images is not None or args.trust_request_mm_kwargs:
        raise ValueError(
            "Use Python for --mm-max-new-images or --trust-request-mm-kwargs"
        )
    # The real engine resolves these defaults later in VllmConfig. Resolve on
    # the probe model too so omitted limits never turn into upstream defaults.
    _apply_default_mm_limits(model)
    if mm.get_limit_per_prompt("video") != 0:
        raise ValueError("Rust images require video disabled via --limit-mm-per-prompt")
    count = mm.get_limit_per_prompt("image")
    if envs.VLLM_MAX_MEDIA_REQUEST_ITEMS:
        count = min(count, envs.VLLM_MAX_MEDIA_REQUEST_ITEMS)

    kwargs = args.mm_processor_kwargs or {}
    image = kwargs.get("images_kwargs", {})
    if (
        kwargs.keys() - {"max_pixels", "images_kwargs"}
        or not isinstance(image, dict)
        or image.keys() - {"max_pixels"}
    ):
        raise ValueError("Rust images only support the max_pixels processor option")
    pixels = image.get(
        "max_pixels", kwargs.get("max_pixels", profile.RUST_IMAGE_MAX_PIXELS)
    )
    if type(pixels) is not int or pixels <= 0:
        raise ValueError("max_pixels must be a positive integer")

    cache_options = {}
    if mm.mm_processor_cache_type == "shm":
        # Resolve the process-tree name before spawning EngineCore.
        cache_options["mm_shm_cache_buffer_name"] = (
            envs.VLLM_OBJECT_STORAGE_SHM_BUFFER_NAME
        )

    return {
        **cache_options,
        "media_url_allow_redirects": envs.VLLM_MEDIA_URL_ALLOW_REDIRECTS,
        "media_fetch_max_retries": envs.VLLM_MEDIA_FETCH_MAX_RETRIES,
        "media_connector": envs.VLLM_MEDIA_CONNECTOR,
        "limit_mm_per_prompt": {"image": count, "video": 0},
        "mm_processor_kwargs": {"images_kwargs": {"max_pixels": pixels}},
        "image_limits": {
            "max_pixels": envs.VLLM_MAX_IMAGE_PIXELS,
            "encoded_bytes": envs.VLLM_MAX_MEDIA_REQUEST_BYTES,
            "decoded_bytes": envs.VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES,
            "fetch_timeout_secs": envs.VLLM_IMAGE_FETCH_TIMEOUT,
            "download_bytes": envs.VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB * 1024 * 1024,
        },
    }
