# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen QSA defaults that Flash-Next and Qwen4-35B-A3B both take.

Each model class references these tables and helpers; the values a model
takes alone stay in its class. No profile class inherits from another.
"""

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import vllm.envs as envs
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config.parallel import ParallelConfig
    from vllm.config.vllm import VllmConfig
    from vllm.engine.arg_utils import EngineArgs
    from vllm.revolta_profile import InterconnectMode
    from vllm.revolta_profiles.base import RevoltaProfileContext

logger = init_logger(__name__)

IMAGE_MAX_PIXELS = 1024 * 1024
VIDEO_MAX_PIXELS = 4 * 1024 * 1024

# The shared Qwen QSA switches, with every weight format and method.
COMMON_DEFAULTS = {
    "VLLM_SM70_QWEN38_WIDE_M": "1",
    "VLLM_SM70_PLE_PREFILL_CONV_CHUNK": "1",
    "VLLM_SM70_QWEN38_GDN_NO_PACK": "1",
    "VLLM_SM70_GREEDY_VERIFY": "1",
    "VLLM_SM70_SKIP_REJECTED_BATCH_PACKS": "1",
    "VLLM_SM70_QSA_SHARED_KEY": "1",
    "VLLM_SM70_QSA_REQUEST_SEGMENTS": "1",
    "VLLM_SM70_QSA_COMPACT_TOPK": "1",
    "VLLM_SM70_PLE_NGRAM_BATCH": "1",
    "VLLM_SM70_PLE_INPUT_PREPARE": "1",
    "VLLM_PLE_ASYNC_REQUEST_INDICES": "1",
    "VLLM_EARLY_MODEL_INPUTS": "1",
    "VLLM_SM70_QWEN38_HYBRID_PLE": "0",
    "VLLM_USE_AOT_COMPILE": "0",
    "VLLM_1CAT_DISABLE_SM70_MTP_DEFAULTS": "1",
    "VLLM_QWEN3NEXT_ENABLE_SHARED_MOE_OVERLAP": "0",
    # Freed image buffers go back to the system (see the variable's docs).
    "VLLM_WORKER_MALLOC_MMAP_THRESHOLD": "1048576",
}
NVFP4_DEFAULTS = {
    "VLLM_SM70_MTP_Q8_PREFILL_MMQ": "1",
    "VLLM_SM70_NVFP4_QWEN38_MOE_RAW_SCALE": "1",
    "VLLM_SM70_NVFP4_QWEN38_MOE_RAW_GROUPED_DECODE": "1",
    "VLLM_SM70_NVFP4_QWEN38_MOE_QPN_DYNAMIC_DECODE": "1",
    "VLLM_SM70_NVFP4_MOE_GROUPED_DECODE": "0",
    "VLLM_SM70_NVFP4_TURBOMIND": "1",
    "VLLM_SM70_NVFP4_MOE_GROUPED_PREFILL": "1",
    "VLLM_SM70_NVFP4_TUNE_SMALL_SHAPES": "1",
    "VLLM_V2_CUDAGRAPH_MEM_MIB": "700",
}
# DFlash2 also captures the eight-row verify graphs with their width shapes and
# the drafter's graphs. The single-request verifier tail graphs add about
# 0.3 GiB without a measured speed gain on the AWQ TP4 profile (greedy tokens
# identical, 256K decode unchanged), so DFlash2 leaves them off; the remaining
# pool is about 1.1 GiB. With the MTP figure the excess goes to the KV cache
# and a large mixed step can OOM. The graphs depend on the speculative method,
# not on the weight format, so AWQ and NVFP4 both use these values.
DFLASH_DEFAULTS = {
    "VLLM_V2_CUDAGRAPH_MEM_MIB": "1200",
    "VLLM_SM70_DFLASH2_TAIL_CUDAGRAPHS": "0",
}
HYBRID_SERVING_DEFAULTS = {
    "VLLM_SM70_QSA_GROUPED_LPT": "1",
    "VLLM_SM70_GDN_SKINNY_MPLAN": "1",
}
DFLASH_SERVING_DEFAULTS = {"VLLM_SM70_DFLASH2_FUSED_QKV_PACK": "1"}
# With a planar KV cache (fp8_per_token_head, the QSA auto choice, or int8) the
# graphs are smaller than with the scalar FP8 cache. Measured per GPU on TP4:
# DFlash2 0.92 GiB (AWQ; 1.13 GiB with fp8_e4m3) and 0.95 GiB (NVFP4); MTP4
# 0.53 GiB (AWQ) and 0.51 GiB (NVFP4). The reserves keep about 50 MiB of
# headroom; GPU memory is the limit, so they stay tight. Other KV dtypes keep
# the values above.
NVFP4_DFLASH_PLANAR_KV_DEFAULTS = {"VLLM_V2_CUDAGRAPH_MEM_MIB": "1024"}
MTP_PLANAR_KV_DEFAULTS = {"VLLM_V2_CUDAGRAPH_MEM_MIB": "600"}
# Dynamic MTP captured 0.64 GiB per rank on AWQ TP4 with planar KV.
MTP_DSD_PLANAR_KV_DEFAULTS = {"VLLM_V2_CUDAGRAPH_MEM_MIB": "705"}
# NVFP4 + MTP5 planar DSD captured 0.73 GiB per rank on TP4, above that
# reserve; the width-5 verify graphs need 800 MiB. Widths below 5 measured
# within 705, so only a schedule whose widest captured graph reaches 5 moves.
MTP_DSD_PLANAR_KV_WIDE_DEFAULTS = {"VLLM_V2_CUDAGRAPH_MEM_MIB": "800"}
MTP_DSD_WIDE_MIN_K = 5
PLANAR_KV_DTYPES = ("fp8_per_token_head", "int8")
# The DFlash2 lookup defaults of a seven-draft schedule.
DFLASH2_K7_LOOKUP = {
    "enabled": True,
    "policy": "longest",
    "nmin": 5,
    "nmax": 16,
    "search_window": 65536,
    "gate": "first_token",
    "collect_stats": True,
    "max_requests": 1,
}
# A null upper bound extends the final tier to max_num_seqs.
_MTP_SCHEDULES = json.loads(
    Path(__file__).with_name("mtp_schedules.json").read_text(encoding="utf-8")
)
MTP4_PREFIX_CACHE_SCHEDULE = [tuple(row) for row in _MTP_SCHEDULES["mtp4_prefix_cache"]]
NVLINK_MTP_SCHEDULE = [tuple(row) for row in _MTP_SCHEDULES["nvlink_mtp"]]
# Serving arguments, filled only when unset; the token budget only while
# chunked prefill stays on.
SERVING_ENABLE_PREFIX_CACHING = True
SERVING_MAX_NUM_SEQS = 8
SERVING_MAX_NUM_BATCHED_TOKENS = 8192


def sm70_qsa_tuning_defaults() -> dict[str, Any]:
    """Hardware defaults for both SM70 Qwen QSA profiles."""
    from vllm.config.kernel import Sm70QsaTuningConfig

    return {"sm70_qsa_tuning": Sm70QsaTuningConfig()}


def has_qwen_qsa_capability(model_config: Any) -> bool:
    """Recognize the selector metadata used by Qwen's QSA kernels."""
    text = getattr(model_config, "hf_text_config", None)
    fields = (
        "indexer_n_heads",
        "indexer_kv_heads",
        "indexer_head_dim",
        "indexer_budget",
        "indexer_compress_ratio",
    )
    values = [getattr(text, field, None) for field in fields]
    return all(isinstance(v, int) and v > 0 for v in values) and any(
        kind in ("full_attention", "qwen_sparse_attention", "indexed_attention")
        for kind in (getattr(text, "layer_types", None) or ())
    )


def is_hybrid_serving(model_config: Any, ctx: "RevoltaProfileContext") -> bool:
    """API serving of a hybrid generative model (EngineArgs context)."""
    return (
        ctx.serving
        and model_config.is_hybrid
        and model_config.runner_type == "generate"
    )


def mtp_planar_kv_defaults(
    num_speculative_tokens_per_batch_size: list[tuple[int, int, int]] | None,
    num_speculative_tokens: int | None,
) -> dict[str, str]:
    if num_speculative_tokens_per_batch_size is None:
        return MTP_PLANAR_KV_DEFAULTS
    # The verify graphs are captured up to the global draft count; schedule
    # entries only add narrower widths, so the global count sets the tier.
    return (
        MTP_DSD_PLANAR_KV_WIDE_DEFAULTS
        if (num_speculative_tokens or 0) >= MTP_DSD_WIDE_MIN_K
        else MTP_DSD_PLANAR_KV_DEFAULTS
    )


def add_interconnect_and_serving_defaults(
    defaults: dict[str, str],
    *,
    interconnect_mode: str,
    speculative_method: str | None,
    nvlink_auto: bool,
    hybrid_serving: bool,
) -> None:
    """The defaults after the format and model tiers, in their order."""
    from vllm import revolta_profile

    if interconnect_mode == "no_p2p":
        revolta_profile.drop_custom_ar_graph_reserve(defaults)
    else:
        defaults.update(revolta_profile.CUSTOM_AR_DEFAULTS)
    if speculative_method in ("mtp", "dflash") and nvlink_auto:
        defaults["VLLM_SM70_NVLINK_HC"] = "1"
    if hybrid_serving:
        defaults.update(HYBRID_SERVING_DEFAULTS)
        if speculative_method == "dflash":
            defaults.update(DFLASH_SERVING_DEFAULTS)


def apply_serving_arguments(
    engine_args: "EngineArgs",
    model_config: Any,
    ctx: "RevoltaProfileContext",
    *,
    qwen4: bool,
) -> None:
    if not is_hybrid_serving(model_config, ctx):
        return
    if engine_args.enable_prefix_caching is None:
        engine_args.enable_prefix_caching = SERVING_ENABLE_PREFIX_CACHING
    if engine_args.max_num_seqs is None:
        engine_args.max_num_seqs = SERVING_MAX_NUM_SEQS
    if (
        engine_args.max_num_batched_tokens is None
        and engine_args.enable_chunked_prefill is not False
    ):
        engine_args.max_num_batched_tokens = SERVING_MAX_NUM_BATCHED_TOKENS

    if engine_args.speculative_config is not None:
        return

    from vllm import revolta_profile
    from vllm.revolta_profiles.qwen_mtp import unavailable_reason

    ec = engine_args.ec_transfer_config
    reason: str | None
    if engine_args.mm_encoder_only or (ec is not None and ec.is_encode_only):
        reason = "encoder-only instances do not decode"
    elif engine_args.pipeline_parallel_size != 1:
        reason = "dynamic MTP requires one pipeline stage"
    elif not engine_args.enable_prefix_caching or engine_args.mamba_cache_mode == "all":
        reason = "dynamic MTP requires prefix caching and aligned Mamba state"
    else:
        reason = unavailable_reason(
            model_config, engine_args.kv_cache_dtype, qwen4=qwen4
        )
    if reason:
        logger.info("ReVolta: not enabling MTP automatically: %s", reason)
        return

    k = 3 if qwen4 else 4
    spec: dict[str, Any] = {
        "method": "mtp",
        "revision": model_config.revision,
        "num_speculative_tokens": k,
        "draft_sample_method": "greedy",
        "attention_backend": "FLASH_ATTN_V100",
    }
    if qwen4:
        n = engine_args.max_num_seqs
        spec["num_speculative_tokens_per_batch_size"] = [
            (start, n if end is None else min(end, n), width)
            for start, end, width in _MTP_SCHEDULES["qwen4_mtp3"]
            if start <= n
        ]
        if ctx.tensor_parallel_size == 2 and revolta_profile.has_nvfp4_weights(
            model_config
        ):
            spec["use_local_argmax_reduction"] = False
    engine_args.speculative_config = spec
    logger.info("ReVolta: automatically enabling MTP%d per the serving guide", k)


def speculative_config_defaults(
    engine_args: "EngineArgs",
    spec: Any,
    lookup_source: Any,
    *,
    nvlink_auto: "Callable[[InterconnectMode], bool]",
    async_mtp: "Callable[[InterconnectMode], bool]",
    dflash2_k7_schedule: list[tuple[int, int, int]],
) -> dict[str, Any]:
    """Keys of --speculative-config the user left unset, for hybrid serving.

    nvlink_auto and async_mtp answer for the model on an interconnect mode,
    which is queried only for MTP with the prefix cache.
    """
    from vllm import revolta_profile

    user = engine_args.speculative_config
    assert user is not None
    parallel = spec.target_parallel_config
    defaults: dict[str, Any] = {}
    k = spec.num_speculative_tokens
    dflash2_k7 = (
        k == spec.resolved_dflash2_lookup.draft_tokens == 7 and not spec.ngram_assist
    )
    mtp_with_prefix_cache = spec.method == "mtp" and engine_args.enable_prefix_caching
    nvlink_mtp = False
    async_mtp_default = False
    if mtp_with_prefix_cache:
        mode = parallel.sm70_tp4_topology or revolta_profile.frontend_interconnect_mode(
            tensor_parallel_size=parallel.tensor_parallel_size,
            disable_custom_all_reduce=parallel.disable_custom_all_reduce,
        )
        nvlink_mtp = nvlink_auto(mode)
        async_mtp_default = async_mtp(mode)
    if (
        mtp_with_prefix_cache
        and "gdn_state_replay" not in user
        and (not async_mtp_default or engine_args.async_scheduling is False)
    ):
        defaults["gdn_state_replay"] = True

    schedule_key = "num_speculative_tokens_per_batch_size"
    nvlink_dsd = nvlink_mtp and k in (4, 5)
    if (
        schedule_key not in user
        and "dflash_concurrency_drafts" not in user
        and parallel.pipeline_parallel_size == 1
    ):
        if dflash2_k7:
            defaults[schedule_key] = dflash2_k7_schedule
        elif nvlink_dsd:
            defaults[schedule_key] = NVLINK_MTP_SCHEDULE
        elif k == 4 and mtp_with_prefix_cache:
            defaults[schedule_key] = MTP4_PREFIX_CACHE_SCHEDULE
    if (
        dflash2_k7
        and lookup_source.root == "absent"
        and not (lookup_source.prompt_fields or lookup_source.environment)
    ):
        defaults["dflash2_lookup"] = dict(DFLASH2_K7_LOOKUP)
    if nvlink_dsd:
        logger.info_once(
            "ReVolta %s=%s value_source=%s",
            schedule_key,
            str(defaults.get(schedule_key, spec.num_speculative_tokens_per_batch_size)),
            "profile" if schedule_key in defaults else "explicit",
        )
    return defaults


def refine_resolved_args(vllm_config: "VllmConfig") -> dict[str, Any]:
    """The arguments of the second VllmConfig pass, after KV resolution."""
    spec = vllm_config.speculative_config
    return {
        "kv_cache_dtype": vllm_config.cache_config.cache_dtype,
        "num_speculative_tokens_per_batch_size": getattr(
            spec, "num_speculative_tokens_per_batch_size", None
        ),
        "num_speculative_tokens": getattr(spec, "num_speculative_tokens", None),
        "mixed_prefill_step_latency_ms": (
            vllm_config.scheduler_config.mixed_prefill_step_latency_ms
        ),
    }


def _is_sm70_qwen38_decode_compile_contract(
    model_config: Any,
    speculative_config: Any,
    parallel_config: Any,
) -> bool:
    """Select the FP16 Qwen4Exp lane; each operator validates its own geometry.

    Quantization and KV precision do not describe the unquantized checkpoint
    projections. TP, model dimensions and speculative width are likewise not
    requirements of an M=1 GEMV. Do not gate all operators on one benchmark.
    """
    import torch

    if model_config is None or parallel_config is None:
        return False
    architectures = set(getattr(model_config, "architectures", ()) or ())
    multimodal_config = getattr(model_config, "multimodal_config", None)
    is_multimodal_class = bool(
        architectures
        & {"Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration"}
    )
    supported_architecture = "Qwen4ExpForCausalLM" in architectures or (
        is_multimodal_class
        and multimodal_config is not None
        and getattr(multimodal_config, "language_model_only", False)
    )
    # The lane serves the language model only; the vision tower of the
    # multimodal class runs outside it (ReVolta's validated multimodal deployment).
    if (
        not supported_architecture
        and envs.VLLM_SM70_QWEN38_CONTRACT_MULTIMODAL
        and is_multimodal_class
    ):
        supported_architecture = True
    return bool(
        supported_architecture and getattr(model_config, "dtype", None) == torch.float16
    )


def _apply_sm70_qwen38_decode_defaults(
    cfg: "VllmConfig", *, is_sm70: bool
) -> tuple[str, ...]:
    """Enable shape-checked FP16 routes without coupling them to MoE/KV policy."""
    if not is_sm70 or not _is_sm70_qwen38_decode_compile_contract(
        cfg.model_config, cfg.speculative_config, cfg.parallel_config
    ):
        return ()
    parallel = cfg.parallel_config
    defaults = {
        "VLLM_SM70_QWEN38_FP16_GEMV": "1",
        "VLLM_SM70_QWEN38_FUSED_GDN_INPUT_FP16": "1",
        "VLLM_SM70_QWEN38_FUSED_HC_FP16": "1",
    }
    # These are collective/stream policies, not FP16 projection requirements.
    if not parallel.enable_expert_parallel and not parallel.enable_dbo:
        defaults["VLLM_QWEN3NEXT_ENABLE_SHARED_MOE_OVERLAP"] = "1"
        defaults["VLLM_SM70_MOE_ADD_ALLREDUCE"] = "1"
    if cfg.speculative_config is not None and cfg.speculative_config.method == "mtp":
        # Keep M=1 draft graphs independently of the verifier query width.
        # Otherwise the prepared single-token operators never reach capture.
        defaults["VLLM_SM70_MTP_SPLIT_DRAFT_CUDAGRAPHS"] = "1"
    applied = []
    for name, value in defaults.items():
        if name not in os.environ:
            os.environ[name] = value
            applied.append(name)
    return tuple(applied)


def _apply_sm70_qwen38_hybrid_ple_defaults(
    parallel_config: "ParallelConfig",
) -> None:
    """Enable hybrid PLE and complete its late-bound parallel config."""
    os.environ["VLLM_SM70_QWEN38_HYBRID_PLE"] = "1"
    os.environ["VLLM_PLE_CPU_OFFLOAD"] = "1"
    os.environ["VLLM_PLE_DISK_OFFLOAD"] = "1"
    # ParallelConfig is validated before these model-aware defaults are
    # applied, so initialize the endpoint that its validator would have
    # created for an explicit PLE configuration.
    parallel_config.ensure_ple_offload_ipc_path()
