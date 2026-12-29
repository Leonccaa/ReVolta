# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hy4-flash defaults: HYV4FlashForCausalLM, HYV4FlashVLForConditionalGeneration.

Hy4 uses the common all-reduce allocator, not the Qwen kernels, speculation
policy or measured graph sizes. Measurement records: the AWQ and NVFP4
release runs in docs/hy4-flash.md and the commits that introduced each value
(af5006d038, ca3d56b64c, d934a929f7, 033d24cbb8).
"""

import os
from argparse import Namespace
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.revolta_profiles.base import RevoltaModelProfile, RevoltaProfileContext

if TYPE_CHECKING:
    from vllm.config.cache import CacheDType
    from vllm.config.vllm import VllmConfig
    from vllm.engine.arg_utils import EngineArgs

logger = init_logger(__name__)


# Out-of-the-box limits matching Qwen3.8 Flash-Next: a 1024 x 1024 image budget,
# and the 16 frames the video loader samples by default. The checkpoint limits
# (4 MP images, 2048 frames and 61.44 MP per video) would size the startup
# profile for about 124k tokens per video.
DEFAULT_IMAGE_MAX_PIXELS = 1024 * 1024
DEFAULT_VIDEO_MAX_FRAMES = 16
DEFAULT_VIDEO_MAX_PIXELS = 12_582_912


class Hy4FlashProfile(RevoltaModelProfile):
    # TP4 serving environment of the AWQ and NVFP4 acceptance runs, including
    # the release image values that Hy4 reads and whose unset default differs.
    # Applied to the OpenAI API server only, independent of the interconnect.
    # The allocator is set by VllmConfig once the KV connector is known.
    SERVING_ENV_DEFAULTS = {
        # The backend overrides the format switch; an explicit switch wins.
        "VLLM_SM70_QUANT_BACKEND": "turbomind",
        # CUDA graph pool measured for this launch (docs/hy4-flash.md).
        "VLLM_V2_CUDAGRAPH_MEM_MIB": "384",
        # Without it the multiprocessing executor reduces Torch threads to 1.
        "OMP_NUM_THREADS": "4",
        "TOKENIZERS_PARALLELISM": "false",
    }
    # The validated serving configuration (ca3d56b64c), filled only when
    # unset; the token budget only while chunked prefill stays on.
    SERVING_ENABLE_PREFIX_CACHING = True
    SERVING_MAX_NUM_SEQS = 8
    SERVING_MAX_NUM_BATCHED_TOKENS = 2048
    # The recommended serving configuration passes int8_ds_mla (d934a929f7):
    # INT8 latent with FP32 scales, RoPE part FP16. FP16 stays explicit.
    KV_CACHE_DTYPE: "CacheDType" = "int8_ds_mla"
    # Images default to 1 MP each (see the ProcessingInfo); the GPU memory of
    # eight requests at these limits is in docs/hy4-flash.md (033d24cbb8).
    MM_LIMITS = {"image": 16, "video": 1}
    # Match HYV4Renderer for the built-in chat template.
    RUST_STRING_CHAT_FORMAT = True
    RUST_HF_SANITIZE = True
    RUST_IMAGE_MAX_PIXELS = DEFAULT_IMAGE_MAX_PIXELS
    RUST_VIDEO_MAX_PIXELS = DEFAULT_VIDEO_MAX_PIXELS
    RUST_VIDEO_MAX_FRAMES = DEFAULT_VIDEO_MAX_FRAMES

    @classmethod
    def check_rust_auto(cls, model_config: Any, args: Namespace, *, epd: bool) -> None:
        quant = getattr(model_config.hf_config, "quantization_config", None) or {}
        if (
            "HYV4FlashVLForConditionalGeneration" not in model_config.architectures
            or quant.get("quant_method") != "awq"
            or quant.get("bits") != 4
            or quant.get("group_size") != 32
        ):
            raise ValueError("Hy4 auto requires Hy4-flash VL AWQ-g32 serving")
        if epd and args.mm_encoder_only:
            return
        if (
            args.decode_context_parallel_size != 4
            or args.reasoning_parser != "hy_v4"
            or args.tool_call_parser != "hy_v4"
        ):
            raise ValueError("Hy4 auto requires DCP4 and hy_v4 parsers")
        if args.chat_template_content_format == "auto" and (
            args.chat_template or args.trust_request_chat_template
        ):
            raise ValueError(
                "Hy4 auto requires the built-in template or an explicit format"
            )

    @classmethod
    def has_qsa_capability(cls, model_config: Any) -> bool:
        """Recognize Hy4's sparse selector metadata."""
        text = model_config.hf_text_config
        fields = ("index_n_heads", "index_head_dim", "index_topk")
        values = [getattr(text, field, None) for field in fields]
        if all(isinstance(v, int) and v > 0 for v in values) and any(
            kind in ("indexed_attention", "deepseek_sparse_attention")
            for kind in (getattr(text, "layer_types", None) or ())
        ):
            return True
        logger.info_once(
            "Hy4-flash without sparse selector metadata; "
            "ReVolta Hy4 defaults are not applied."
        )
        return False

    @classmethod
    def _apply_env_defaults(cls, model_config: Any, ctx: RevoltaProfileContext):
        from vllm import revolta_profile

        defaults: dict[str, str] = {}
        if ctx.serving:
            defaults.update(cls.SERVING_ENV_DEFAULTS)
            switch = (
                "VLLM_SM70_NVFP4_TURBOMIND"
                if revolta_profile.has_nvfp4_weights(model_config)
                else "VLLM_SM70_AWQ_TURBOMIND"
            )
            if switch in os.environ:
                del defaults["VLLM_SM70_QUANT_BACKEND"]
        if ctx.interconnect_mode == "no_p2p":
            revolta_profile.drop_custom_ar_graph_reserve(defaults)
            revolta_profile.withdraw_custom_ar_defaults()
        else:
            defaults.update(revolta_profile.CUSTOM_AR_DEFAULTS)
        revolta_profile._apply_profile_defaults(defaults)

    @classmethod
    def apply_engine_defaults(
        cls, engine_args: "EngineArgs", model_config: Any, ctx: RevoltaProfileContext
    ) -> None:
        cls._apply_env_defaults(model_config, ctx)
        if not ctx.serving:
            return
        if engine_args.enable_prefix_caching is None:
            engine_args.enable_prefix_caching = cls.SERVING_ENABLE_PREFIX_CACHING
        if engine_args.max_num_seqs is None:
            engine_args.max_num_seqs = cls.SERVING_MAX_NUM_SEQS
        if (
            engine_args.max_num_batched_tokens is None
            and engine_args.enable_chunked_prefill is not False
        ):
            engine_args.max_num_batched_tokens = cls.SERVING_MAX_NUM_BATCHED_TOKENS

    @classmethod
    def refine_config(
        cls, vllm_config: "VllmConfig", ctx: RevoltaProfileContext
    ) -> None:
        cls._apply_env_defaults(vllm_config.model_config, ctx)

    @classmethod
    def kv_cache_dtype_default(cls, vllm_config: "VllmConfig") -> "CacheDType | None":
        if vllm_config.cache_config.cache_dtype != "auto":
            return None
        logger.info_once(
            "Hy4-flash defaults to int8_ds_mla KV cache under the ReVolta "
            "SM70 profile. Pass --kv-cache-dtype float16 for FP16 KV."
        )
        return cls.KV_CACHE_DTYPE

    @classmethod
    def mm_limits_default(cls) -> dict[str, int] | None:
        return cls.MM_LIMITS
