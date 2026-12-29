# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Flash-Next defaults: Qwen4ExpForConditionalGeneration, Qwen4ExpForCausalLM.

Takes the shared Qwen QSA tables in qwen_qsa.py; the AWQ QPN tables below
are Flash-Next's alone. Measurement notes sit next to each value.
"""

from argparse import Namespace
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.revolta_profiles import qwen_qsa
from vllm.revolta_profiles.base import (
    RevoltaModelProfile,
    RevoltaProfileContext,
)

if TYPE_CHECKING:
    from vllm.config.vllm import VllmConfig
    from vllm.engine.arg_utils import EngineArgs
    from vllm.revolta_profile import InterconnectMode

logger = init_logger(__name__)


class Qwen38FlashNextProfile(RevoltaModelProfile):
    QWEN_QSA_POLICY = True

    AWQ_DEFAULTS = {
        # Writing QPN_M1 into environ preserves its explicit, fail-closed
        # admission.
        "VLLM_SM70_AWQ_QWEN38_QPN_M1": "1",
        "VLLM_SM70_AWQ_QWEN38_GROUPED_QPN": "1",
        "VLLM_SM70_AWQ_QWEN38_GROUPED_QPN_MAX_TOKENS": "40",
        "VLLM_SM70_AWQ_QWEN38_GROUPED_QPN_SPLIT": "8",
        "VLLM_SM70_AWQ_QWEN38_GROUPED_QPN_PACK_ROWS": "24",
        "VLLM_SM70_AWQ_TUNE_SMALL_SHAPES": "1",
        # Measured for the AWQ TP4 graph pool.
        "VLLM_V2_CUDAGRAPH_MEM_MIB": "700",
    }
    AWQ_MTP_WIDE_VERIFY_DEFAULTS = {
        "VLLM_SM70_MTP_GDN_NATIVE_VERIFY": "1",
        "VLLM_SM70_QWEN38_NATIVE_ROUTER_TOPK": "1",
        "VLLM_SM70_AWQ_QWEN38_GROUPED_QPN_MAX_TOKENS": "48",
    }
    AWQ_DFLASH_DEFAULTS = {"VLLM_QWEN3NEXT_ENABLE_SHARED_MOE_OVERLAP": "1"}
    # Planar KV graph pool of AWQ DFlash2 (see qwen_qsa for the measurements).
    AWQ_DFLASH_PLANAR_KV_DEFAULTS = {"VLLM_V2_CUDAGRAPH_MEM_MIB": "1000"}
    # The same AWQ profile with the mixed-prefill latency target enabled
    # measured 1094/1094/1074/1094 MiB per GPU, above that reserve (800 MiB
    # when the target is 0). The serving profile resolves the target to 0, so
    # this tier applies only when a positive target is set explicitly.
    AWQ_DFLASH_PLANAR_KV_MIXED_PREFILL_DEFAULTS = {"VLLM_V2_CUDAGRAPH_MEM_MIB": "1150"}
    # Images default to 1 MP each (see the ProcessingInfo). A chat that resends
    # its earlier images counts them again; the context bounds a request first.
    MM_LIMITS = {"image": 128, "video": 1}
    # Eight frames, so a video keeps four temporal positions (the encoder
    # pairs frames), each about 0.5 MP by the video pixel default (see the
    # ProcessingInfo): a video still takes at most about 2,048 tokens.
    MM_VIDEO_NUM_FRAMES = 8
    RUST_HF_SANITIZE = True
    RUST_IMAGE_MAX_PIXELS = qwen_qsa.IMAGE_MAX_PIXELS
    RUST_VIDEO_MAX_PIXELS = qwen_qsa.VIDEO_MAX_PIXELS
    # Multimodal encoder outputs are cached in an ECCPUConnector host region.
    EC_CPU_CACHE_DEFAULT = True
    # Dynamic DFlash2 schedule with seven drafts.
    DFLASH2_K7_SCHEDULE = [(1, 3, 7), (4, 4, 3), (5, 8, 4)]

    @classmethod
    def check_rust_auto(cls, model_config: Any, args: Namespace, *, epd: bool) -> None:
        quant = getattr(model_config.hf_config, "quantization_config", None) or {}
        bits, group = quant.get("bits"), quant.get("group_size")
        if model_config.quantization == "awq":
            # Native AWQ prefers the legacy names. AWQ Marlin reads only the
            # standard fields, even when both spellings are present.
            bits = quant.get("w_bit", bits)
            group = quant.get("q_group_size", group)
        awq_g32 = quant.get("quant_method") == "awq" and bits == 4 and group == 32
        if (
            model_config.hf_config.model_type != "qwen4_exp"
            or getattr(model_config.hf_text_config, "num_experts", None) != 512
            or (quant.get("quant_algo") != "NVFP4" and not awq_g32)
        ):
            raise ValueError("Auto requires Flash-Next AWQ-g32 or NVFP4")
        if epd and args.mm_encoder_only:
            return
        if (
            args.decode_context_parallel_size != 2
            or args.reasoning_parser != "qwen3"
            or args.tool_call_parser != "qwen3_coder"
        ):
            raise ValueError("Flash-Next auto requires DCP2 and Qwen3/Coder parsers")

    @classmethod
    def prefill_lane_defaults(cls, ctx: RevoltaProfileContext) -> dict[str, Any]:
        # The largest main-path kernels that need all their CTAs at once, on
        # V100 (cuobjdump of csrc): the cooperative HC kernels (MTP draft HC at
        # 10 rows: 160 CTAs, 8 per SM; M = 1 up/mix push: 160 CTAs, 8 per SM)
        # take 20 SMs; the NVLink HC LL up kernels take at most 13.
        # The PCIe twin limits depend on the resolved KV dtype (below).
        return {
            "enabled": True,
            "main_coresident_sms": 20,
            "chunk_tokens": 8192,
            # Long prompts take turns in the lane (capped at max_num_seqs).
            # Four PCIe V100s, TP4/DCP2 host KV with MTP, sixteen: 69 lane
            # jobs ran with none failed, and every concurrent long prompt
            # retrieved its own code. No limit of the lane's own (max_jobs).
            # Images and video take the lane too.
            "multimodal": True,
            # Only block tables and attention metadata are left after the KV
            # cache (4 MiB per rank at 16 requests of 524288 tokens); see the
            # Qwen4-35B profile.
            "post_kv_reserve_mib": 64,
            # The main path's step: one 1632-token state block beside 16
            # decodes, with room for 7 draft tokens each; see the Qwen4-35B
            # profile.
            "main_step_tokens": 1632 + 16 * 8,
            "min_prompt_tokens": 2 * 1632,
            # Chunks of one and two state blocks run the sequence-parallel
            # view too, as the larger ones do (else the plain model).
            "hc_sp_min_tokens": 1632,
            # Four PCIe V100s, TP4/DCP2 host KV with MTP, 8192-token
            # limits and max_num_seqs 16: the
            # twin runner (and its 756 MiB reserve) takes 0.89 GiB of KV cache
            # per GPU. An idle 32K prompt reached its first token 8.8% sooner
            # and a 124K prompt beside fifteen requests about 14% sooner, with
            # no preemption, OOM or allocator retry. Under that load the mean
            # time per output token of each short request stayed about the
            # same, while the median gap between streamed MTP steps rose by
            # 10-16% and the largest gap fell.
            "twin_pipeline": True,
            "compact_buffers": ctx.interconnect_mode == "pex_p2p",
        }

    @classmethod
    def has_qsa_capability(cls, model_config: Any) -> bool:
        if qwen_qsa.has_qwen_qsa_capability(model_config):
            return True
        logger.info_once(
            "Qwen4Exp without QSA selector metadata; "
            "ReVolta Flash-Next defaults are not applied."
        )
        return False

    @staticmethod
    def has_awq_qpn_shape(model_config: Any, tensor_parallel_size: int) -> bool:
        """The measured native-g32 QPN banks are E512, K=2560, TP shard N=160.

        Missing metadata keeps AWQ's generic admission. Do not turn its
        implicit fallback into an explicit fail-closed QPN request for an
        unknown shape.
        """
        text = getattr(model_config, "hf_text_config", None)
        if tensor_parallel_size != 4 or any(
            getattr(text, name, None) != value
            for name, value in (
                ("hidden_size", 2560),
                ("moe_intermediate_size", 640),
                ("num_experts", 512),
                ("num_experts_per_tok", 10),
            )
        ):
            return False
        for owner in ("hf_config", "hf_text_config", "model_arch_config"):
            quant = getattr(
                getattr(model_config, owner, None), "quantization_config", None
            )
            if quant is not None:
                return (
                    isinstance(quant, dict)
                    and quant.get("q_group_size", quant.get("group_size")) == 32
                    and quant.get("w_bit", quant.get("bits")) == 4
                )
        return False

    @classmethod
    def nvlink_auto_profile(cls, model_config: Any, mode: "InterconnectMode") -> bool:
        from vllm import revolta_profile

        return mode == "nvlink" and (
            getattr(model_config, "quantization", None) == "awq"
            or revolta_profile.has_nvfp4_weights(model_config)
        )

    @classmethod
    def hc_sp_default(cls, model_config: Any, mode: "InterconnectMode | None") -> bool:
        """Also on PCIe, with or without P2P (without P2P it was not
        measured). Figures in docs/getting-started.md (Launch)."""
        return mode in ("pex_p2p", "no_p2p") or super().hc_sp_default(
            model_config, mode
        )

    @classmethod
    def mtp_defaults_to_async_scheduling(
        cls, model_config: Any, mode: "InterconnectMode"
    ) -> bool:
        """GDN state replay needs synchronous scheduling, which puts the
        scheduling and input preparation of the next step between two
        verifier launches. On NVLink that host time is a larger share of the
        step than the replay saves in KV memory."""
        return cls.nvlink_auto_profile(model_config, mode)

    @classmethod
    def env_defaults(
        cls,
        model_config: Any,
        tensor_parallel_size: int,
        *,
        interconnect_mode: "InterconnectMode" = "pex_p2p",
        speculative_method: str | None = None,
        hybrid_serving: bool = False,
        allow_shared_expert_overlap: bool = True,
        kv_cache_dtype: str | None = None,
        num_speculative_tokens_per_batch_size: list[tuple[int, int, int]] | None = None,
        num_speculative_tokens: int | None = None,
        mixed_prefill_step_latency_ms: float = 0,
    ) -> dict[str, str]:
        """Environment defaults of an admitted model, before native imports.

        A later call may refine a value written here (EngineArgs may not
        know the speculative method or the KV dtype that VllmConfig
        resolves). Explicit environment values always win.
        """
        from vllm import envs, revolta_profile

        defaults = dict(qwen_qsa.COMMON_DEFAULTS)
        mtp_planar_kv_defaults = qwen_qsa.mtp_planar_kv_defaults(
            num_speculative_tokens_per_batch_size, num_speculative_tokens
        )
        planar_kv = kv_cache_dtype in qwen_qsa.PLANAR_KV_DTYPES
        quantization = getattr(model_config, "quantization", None)
        if quantization == "awq":
            if cls.has_awq_qpn_shape(model_config, tensor_parallel_size):
                defaults.update(cls.AWQ_DEFAULTS)
                if hybrid_serving and envs.VLLM_SM70_AWQ_MOE_COMPACT_METADATA:
                    defaults["VLLM_SM70_AWQ_MOE_INT4_ZERO"] = "1"
                if speculative_method == "dflash":
                    defaults.update(qwen_qsa.DFLASH_DEFAULTS)
                    if allow_shared_expert_overlap:
                        defaults.update(cls.AWQ_DFLASH_DEFAULTS)
                    if planar_kv:
                        defaults.update(cls.AWQ_DFLASH_PLANAR_KV_DEFAULTS)
                        if mixed_prefill_step_latency_ms > 0:
                            defaults.update(
                                cls.AWQ_DFLASH_PLANAR_KV_MIXED_PREFILL_DEFAULTS
                            )
                elif speculative_method == "mtp" and planar_kv:
                    defaults.update(mtp_planar_kv_defaults)
        elif revolta_profile.has_nvfp4_weights(model_config):
            defaults.update(qwen_qsa.NVFP4_DEFAULTS)
            if speculative_method == "dflash":
                defaults.update(qwen_qsa.DFLASH_DEFAULTS)
                if planar_kv:
                    defaults.update(qwen_qsa.NVFP4_DFLASH_PLANAR_KV_DEFAULTS)
            elif speculative_method == "mtp" and planar_kv:
                defaults.update(mtp_planar_kv_defaults)
        elif quantization == "fp8" and speculative_method == "dflash":
            # Not measured with FP8 weights: the NVFP4 values, since the
            # graphs follow the speculative method rather than the format.
            defaults.update(qwen_qsa.DFLASH_DEFAULTS)
            if planar_kv:
                defaults.update(qwen_qsa.NVFP4_DFLASH_PLANAR_KV_DEFAULTS)
        qwen_qsa.add_interconnect_and_serving_defaults(
            defaults,
            interconnect_mode=interconnect_mode,
            speculative_method=speculative_method,
            nvlink_auto=cls.nvlink_auto_profile(model_config, interconnect_mode),
            hybrid_serving=hybrid_serving,
        )
        return defaults

    @classmethod
    def apply_env_defaults(cls, model_config: Any, *args: Any, **kwargs: Any) -> None:
        from vllm import revolta_profile

        if kwargs.get("interconnect_mode") == "no_p2p":
            revolta_profile.withdraw_custom_ar_defaults()
        revolta_profile._apply_profile_defaults(
            cls.env_defaults(model_config, *args, **kwargs)
        )

    @classmethod
    def apply_engine_defaults(
        cls, engine_args: "EngineArgs", model_config: Any, ctx: RevoltaProfileContext
    ) -> None:
        qwen_qsa.apply_serving_arguments(engine_args, model_config, ctx, qwen4=False)
        cls.apply_env_defaults(
            model_config,
            engine_args.tensor_parallel_size,
            interconnect_mode=ctx.interconnect_mode,
            speculative_method=(engine_args.speculative_config or {}).get("method"),
            hybrid_serving=qwen_qsa.is_hybrid_serving(model_config, ctx),
            allow_shared_expert_overlap=not (
                engine_args.enable_expert_parallel or engine_args.enable_dbo
            ),
        )

    @classmethod
    def speculative_config_defaults(
        cls, engine_args: "EngineArgs", spec: Any, lookup_source: Any
    ) -> dict[str, Any]:
        model_config = spec.target_model_config
        return qwen_qsa.speculative_config_defaults(
            engine_args,
            spec,
            lookup_source,
            nvlink_auto=lambda mode: cls.nvlink_auto_profile(model_config, mode),
            async_mtp=lambda mode: cls.mtp_defaults_to_async_scheduling(
                model_config, mode
            ),
            dflash2_k7_schedule=cls.DFLASH2_K7_SCHEDULE,
        )

    @classmethod
    def refine_config(
        cls, vllm_config: "VllmConfig", ctx: RevoltaProfileContext
    ) -> None:
        parallel = vllm_config.parallel_config
        cls.apply_env_defaults(
            vllm_config.model_config,
            parallel.tensor_parallel_size,
            interconnect_mode=ctx.interconnect_mode,
            speculative_method=getattr(vllm_config.speculative_config, "method", None),
            allow_shared_expert_overlap=not (
                parallel.enable_expert_parallel or parallel.enable_dbo
            ),
            hybrid_serving=ctx.serving,
        )

    @classmethod
    def refine_resolved_config(
        cls, vllm_config: "VllmConfig", ctx: RevoltaProfileContext
    ) -> None:
        parallel = vllm_config.parallel_config
        cls.apply_env_defaults(
            vllm_config.model_config,
            parallel.tensor_parallel_size,
            interconnect_mode=ctx.interconnect_mode,
            speculative_method=getattr(vllm_config.speculative_config, "method", None),
            allow_shared_expert_overlap=not (
                parallel.enable_expert_parallel or parallel.enable_dbo
            ),
            **qwen_qsa.refine_resolved_args(vllm_config),
        )

    @classmethod
    def apply_late_defaults(
        cls, vllm_config: "VllmConfig", topology_mode: "InterconnectMode | None"
    ) -> bool:
        """Finalize the lane after PLE placement, then check the AWQ MTP4 verifier."""
        from vllm import revolta_profile
        from vllm.model_executor.layers.ple_offload_layer import ple_offload_enabled
        from vllm.v1.lane import twin_kv_off_reason

        model = vllm_config.model_config
        spec = vllm_config.speculative_config
        parallel = vllm_config.parallel_config
        # Resolve after QSA has selected its KV dtype. On four PCIe V100s
        # (TP4/DCP2, MTP5) these are three INT8 or six FP16 state blocks.
        # Lower both tiers: the full tier sizes the shared buffers.
        lane = vllm_config.prefill_lane_config
        cache = vllm_config.cache_config
        if (
            parallel.sm70_tp4_pcie
            and lane.enabled
            and lane.twin_pipeline
            and lane.comm_backend == "peer_copy"
            and not lane.main_reserved_sms
            and not lane.cuda_graphs
            and twin_kv_off_reason(vllm_config) is None
            and not (
                getattr(model.hf_text_config, "ple_layer_ids", None)
                and ple_offload_enabled(vllm_config)
            )
        ):
            # Unquantized "auto" uses the model's FP16 dtype.
            size = {"int8": 4896, "float16": 4992, "auto": 4992}.get(cache.cache_dtype)
            if size is not None:
                lane.set_default_chunk_limits(size)

        if (
            topology_mode != "pex_p2p"
            or spec is None
            or not spec.use_qwen4_exp_mtp()
            or spec.num_speculative_tokens != 4
            or not spec.gdn_spec_state_replay
            or model.quantization != "awq"
            or parallel.data_parallel_size != 1
            or parallel.decode_context_parallel_size != 2
            or vllm_config.scheduler_config.async_scheduling
            or vllm_config.kernel_config.long_context_kv.enabled
            or not cls.has_awq_qpn_shape(model, parallel.tensor_parallel_size)
        ):
            return False

        revolta_profile._apply_profile_defaults(cls.AWQ_MTP_WIDE_VERIFY_DEFAULTS)
        return True

    @classmethod
    def kernel_config_defaults(cls, vllm_config: "VllmConfig") -> dict[str, Any]:
        from vllm.config.kernel import Sm70GdnTuningConfig, Sm70PleTuningConfig

        defaults: dict[str, Any] = {
            "sm70_ple_tuning": Sm70PleTuningConfig(),
            "sm70_gdn_tuning": Sm70GdnTuningConfig(),
            **qwen_qsa.sm70_qsa_tuning_defaults(),
        }
        # The paged H6 reader still checks six-head, one-KV-head geometry.
        if vllm_config.parallel_config.decode_context_parallel_size == 1:
            defaults["sm70_qsa_paged_h6_dcp1"] = True
        return defaults

    @classmethod
    def mm_limits_default(cls) -> dict[str, int] | None:
        return cls.MM_LIMITS
