# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Media options for the supervised Rust frontend. No engine wire changes."""

import argparse
import shutil

from vllm import envs
from vllm.config import ModelConfig
from vllm.config.vllm import _apply_default_mm_limits
from vllm.revolta_profiles import get_revolta_model_profile


def rust_media_options(
    args: argparse.Namespace, model: ModelConfig
) -> dict[str, object]:
    """Use the engine's profile and operator limits for supervised media inputs."""
    profile = get_revolta_model_profile(model)
    mm = model.get_multimodal_config()
    if profile is None or profile.RUST_IMAGE_MAX_PIXELS is None:
        raise ValueError("Rust image input is not enabled for this model")
    # The upstream connector's file reader cannot reserve bytes before I/O.
    if args.allowed_local_media_path:
        raise ValueError("Use Python for --allowed-local-media-path")
    ec = args.ec_transfer_config
    if ec is not None:
        if args.mm_encoder_only:
            supported = (
                ec.ec_role == "ec_producer" and ec.ec_connector == "ECExampleConnector"
            )
        else:
            supported = ec.ec_role == "ec_consumer" and ec.ec_connector in (
                "ECExampleConnector",
                "ECCPUConnector",
            )
        if not supported:
            raise ValueError("Use Python for this external encoder configuration")
    if mm.enable_mm_embeds:
        raise ValueError("Use Python for embedding tensor inputs")
    if args.trust_request_mm_kwargs:
        raise ValueError("Use Python for --trust-request-mm-kwargs")
    # The real engine resolves these defaults later in VllmConfig. Resolve on
    # the probe model too so omitted limits never turn into upstream defaults.
    _apply_default_mm_limits(model, cpu_encoder_only=args.mm_encoder_only)
    videos = mm.get_limit_per_prompt("video")
    images = mm.get_limit_per_prompt("image")
    if envs.VLLM_MAX_MEDIA_REQUEST_ITEMS:
        images = min(images, envs.VLLM_MAX_MEDIA_REQUEST_ITEMS)
    io = mm.media_io_kwargs
    if io.keys() - {"video"} or io.get("video", {}).keys() - {"num_frames"}:
        raise ValueError("Rust media IO only supports video num_frames")

    kwargs = args.mm_processor_kwargs or {}
    supported = {"max_pixels", "images_kwargs"}
    if videos:
        supported.add("videos_kwargs")
    if kwargs.keys() - supported:
        raise ValueError("Rust media only supports the max_pixels processor option")

    def pixel_options(key: str, default: int) -> dict[str, int]:
        options = kwargs.get(key, {})
        if not isinstance(options, dict) or options.keys() - {"max_pixels"}:
            raise ValueError(f"Only max_pixels is supported in {key}")
        pixels = options.get("max_pixels", kwargs.get("max_pixels", default))
        if type(pixels) is not int or pixels <= 0:
            raise ValueError("max_pixels must be a positive integer")
        return {"max_pixels": pixels}

    processor = {
        "images_kwargs": pixel_options("images_kwargs", profile.RUST_IMAGE_MAX_PIXELS)
    }
    if videos:
        if profile.RUST_VIDEO_MAX_PIXELS is None:
            raise ValueError("Rust video input is not enabled for this model")
        maximum = profile.RUST_VIDEO_MAX_FRAMES
        frames = io.get("video", {}).get(
            "num_frames", profile.MM_VIDEO_NUM_FRAMES or maximum
        )
        if type(frames) is not int or frames <= 0:
            raise ValueError("video num_frames must be a positive integer")
        if maximum is not None and frames > maximum:
            raise ValueError(
                f"Rust video supports at most {maximum} frames for this model"
            )
        if envs.VLLM_MAX_VIDEO_FRAMES and frames > envs.VLLM_MAX_VIDEO_FRAMES:
            raise ValueError("video num_frames exceeds VLLM_MAX_VIDEO_FRAMES")
        # The Rust dry-run probes the selected decoder and ffmpeg itself.
        if not shutil.which("ffprobe"):
            raise ValueError("Rust video requires ffmpeg and ffprobe on PATH")
        processor["videos_kwargs"] = pixel_options(
            "videos_kwargs", profile.RUST_VIDEO_MAX_PIXELS
        )
        processor["videos_kwargs"]["num_frames"] = frames

    # Preserve the logical policy even if the CLI default was omitted.
    cache = mm.mm_processor_cache_type
    size = mm.mm_processor_cache_gb
    share = cache == "shm"
    if cache == "lru" and size > 0:
        # No need to transport tensors to a metadata-only consumer.
        try:
            share = (ec is None or args.mm_encoder_only) and (
                shutil.disk_usage("/dev/shm").free > size * (1 << 30)
            )
        except OSError:
            share = False

    return {
        **({"mm_processor_cache_type": cache} if size > 0 else {}),
        "mm_shm_cache_buffer_name": (
            envs.VLLM_OBJECT_STORAGE_SHM_BUFFER_NAME if share else None
        ),
        "media_url_allow_redirects": envs.VLLM_MEDIA_URL_ALLOW_REDIRECTS,
        "media_fetch_max_retries": envs.VLLM_MEDIA_FETCH_MAX_RETRIES,
        "media_connector": envs.VLLM_MEDIA_CONNECTOR,
        "video_loader_backend": envs.VLLM_VIDEO_LOADER_BACKEND if videos else None,
        "limit_mm_per_prompt": {"image": images, "video": videos},
        "mm_processor_kwargs": processor,
        "media_limits": {
            "max_new_images": args.mm_max_new_images,
            "max_items": envs.VLLM_MAX_MEDIA_REQUEST_ITEMS,
            "video_fetch_timeout_secs": envs.VLLM_VIDEO_FETCH_TIMEOUT,
            "max_pixels": envs.VLLM_MAX_IMAGE_PIXELS,
            "encoded_bytes": envs.VLLM_MAX_MEDIA_REQUEST_BYTES,
            "decoded_bytes": envs.VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES,
            "fetch_timeout_secs": envs.VLLM_IMAGE_FETCH_TIMEOUT,
            "download_bytes": envs.VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB * 1024 * 1024,
        },
    }
