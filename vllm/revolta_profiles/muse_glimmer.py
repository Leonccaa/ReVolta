# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Glimmer defaults: MuseGlimmerForConditionalGeneration and its text model.

A dense decoder without sparse attention. It takes the common all-reduce
allocator and serving limits, not the Qwen kernels or graph sizes.
"""

from typing import TYPE_CHECKING, Any

from vllm.revolta_profiles.base import RevoltaModelProfile, RevoltaProfileContext

if TYPE_CHECKING:
    from vllm.config.vllm import VllmConfig
    from vllm.engine.arg_utils import EngineArgs


class MuseGlimmerProfile(RevoltaModelProfile):
    # Applied to the OpenAI API server only.
    SERVING_ENV_DEFAULTS = {
        # Without it the multiprocessing executor reduces Torch threads to 1.
        "OMP_NUM_THREADS": "4",
        "TOKENIZERS_PARALLELISM": "false",
    }
    # Filled only when unset; the token budget only while chunked prefill
    # stays on.
    SERVING_ENABLE_PREFIX_CACHING = True
    SERVING_MAX_NUM_SEQS = 8
    SERVING_MAX_NUM_BATCHED_TOKENS = 2048
    # Per prompt. Video stays opt-in: the processor accepts 600 frames, so
    # startup would profile the encoder at 76,800 tokens.
    MM_LIMITS = {"image": 16, "video": 0}
    # DFlash2 drafts by running requests: verification costs grow with the
    # rows, and few drafts beyond the seventh are accepted.
    DFLASH2_SCHEDULE = [(1, 2, 7), (3, 4, 4), (5, 8, 3)]
    # Target and draft graphs took 0.79 GiB per GPU with this schedule and
    # 0.85 GiB with one more width (TP4).
    DFLASH2_GRAPH_MEM_MIB = "1000"

    @classmethod
    def admits_parallel(
        cls, tensor_parallel_size: int, decode_context_parallel_size: int
    ) -> bool:
        return tensor_parallel_size in (1, 2, 4) and decode_context_parallel_size == 1

    @classmethod
    def has_qsa_capability(cls, model_config: Any) -> bool:
        """Dense attention: the architecture name is the whole check."""
        return True

    @classmethod
    def _apply_env_defaults(cls, ctx: RevoltaProfileContext) -> None:
        from vllm import revolta_profile

        defaults = dict(cls.SERVING_ENV_DEFAULTS) if ctx.serving else {}
        if ctx.interconnect_mode == "no_p2p":
            revolta_profile.withdraw_custom_ar_defaults()
        elif ctx.tensor_parallel_size > 1:
            defaults.update(revolta_profile.CUSTOM_AR_DEFAULTS)
        revolta_profile._apply_profile_defaults(defaults)

    @classmethod
    def apply_engine_defaults(
        cls, engine_args: "EngineArgs", model_config: Any, ctx: RevoltaProfileContext
    ) -> None:
        from vllm import revolta_profile

        cls._apply_env_defaults(ctx)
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
        spec = engine_args.speculative_config
        if spec and spec.get("method") == "dflash":
            revolta_profile._apply_profile_defaults(
                {"VLLM_V2_CUDAGRAPH_MEM_MIB": cls.DFLASH2_GRAPH_MEM_MIB}
            )
            if "dflash_concurrency_drafts" not in spec and not spec.get("ngram_assist"):
                spec.setdefault(
                    "num_speculative_tokens_per_batch_size", cls.DFLASH2_SCHEDULE
                )

    @classmethod
    def refine_config(
        cls, vllm_config: "VllmConfig", ctx: RevoltaProfileContext
    ) -> None:
        cls._apply_env_defaults(ctx)
        # The DFlash2 draft ranks candidates with the target's LM head, which
        # the NVFP4 checkpoint quantizes.
        spec = vllm_config.speculative_config
        if spec is not None and spec.use_dflash():
            spec.sm70_dflash2.fill_unset("quant_lm_head", True)

    @classmethod
    def mm_limits_default(cls) -> dict[str, int] | None:
        return cls.MM_LIMITS
