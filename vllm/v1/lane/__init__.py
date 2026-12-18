# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Execution lanes: a second forward pass running beside the main one.

Everything that must behave differently inside a lane goes through
``vllm.v1.lane.scope``; see that module for the rules.
"""

import vllm.envs as envs
from vllm.v1.lane.jobs import MIN_LANE_CHUNK_TOKENS


def lane_unsupported_reason(vllm_config) -> str | None:
    """Why this configuration cannot run the prefill lane, or None.

    Only conditions the configuration decides. The scheduler, the PLE offload
    lane channel and the worker all use this; the worker adds the checks that
    need the loaded model and the device (model declaration, SM partition).
    """
    long_context = vllm_config.kernel_config.long_context_kv
    host_kv = long_context.enabled and long_context.main_kv_placement == "host"
    if long_context.enabled and not host_kv:
        return "long_context_kv with GPU main K/V is not supported by the lane"
    if host_kv and envs.VLLM_SM70_HOST_KV_STATIC_HOT_POOL:
        # The lane borrows each job's hot slots from the shared hot region.
        return "the host KV static hot pool is not supported by the lane"
    transfer = vllm_config.kv_transfer_config
    # CPU KV offload (and host KV's state and draft transfers) use the
    # OffloadingConnector. The lane takes only requests without external
    # hits; the connector fences the job's blocks and stores them once the
    # request is back on the main path.
    if transfer is not None and transfer.kv_connector != "OffloadingConnector":
        return (
            "KV connectors other than the OffloadingConnector are not "
            "supported by the lane"
        )
    # These pass the shared per-device dequant workspace from traced code, not
    # through the opaque ops that give the lane its own copy.
    visible_dense_mm = vllm_config.kernel_config.sm70_fp8.prefill_visible_dense_mm
    if visible_dense_mm is None:
        visible_dense_mm = envs.VLLM_SM70_FP8_PREFILL_VISIBLE_DENSE_MM
    if visible_dense_mm:
        return "the SM70 FP8 visible dense prefill MM is not supported by the lane"
    if envs.VLLM_SM70_QWEN4_EXP_ONLINE_QPN8:
        return "SM70 Qwen4Exp online QPN8 is not supported by the lane"
    # AWQ g128 exact-dense prefill dequantizes into the per-device workspace
    # held on the layer and multiplies it in traced code (the GEMM stays in
    # the graph), so the lane cannot get its own copy. Resolved for AWQ only.
    awq = vllm_config.kernel_config.sm70_awq
    if (
        awq.enabled
        and awq.prefill_exact_dense
        and getattr(vllm_config.quant_config, "group_size", None) == 128
    ):
        return "SM70 AWQ g128 exact-dense prefill is not supported by the lane"
    if vllm_config.scheduler_config.max_num_seqs < 2:
        # A lane job takes a request slot, so the only one would go to it.
        return "max_num_seqs is under 2 (a lane job takes a request slot)"
    if prefill_lane_chunk_limits(vllm_config)[0] < MIN_LANE_CHUNK_TOKENS:
        return (
            f"lane chunks would be under {MIN_LANE_CHUNK_TOKENS} tokens "
            "(max_num_batched_tokens or prefill_lane_config.chunk_tokens too small)"
        )
    spec = vllm_config.speculative_config
    if spec is None:
        return None
    # The lane prefills only the draft's context: MTP writes its K/V without
    # drafting (KV-only prefill); DFlash projects and stores its context K/V
    # (propose with no speculative tokens).
    if spec.method not in ("mtp", "dflash"):
        return (
            f"draft method {spec.method!r} is not supported by the lane "
            "(MTP and DFlash only)"
        )
    if spec.method == "mtp" and not envs.VLLM_SM70_MTP_KV_ONLY_PREFILL:
        return "the lane needs KV-only MTP draft prefill"
    return None


def twin_kv_off_reason(vllm_config) -> str | None:
    """KV restrictions shared by the model profile and the twin runner."""
    if vllm_config.cache_config.kv_cache_memory_bytes:
        return "a fixed KV cache size"
    long_context = vllm_config.kernel_config.long_context_kv
    if long_context.enabled:
        if envs.VLLM_SM70_HOST_KV_COMPARE_REPLICAS:
            return "host KV replica debug"
        hot_mode = envs.VLLM_SM70_HOST_KV_HOT_MODE or long_context.host_hot_mode
        if hot_mode == "shared":
            # The twin's host KV view follows the lane view's own hot map.
            return "the shared host KV hot map"
    return None


def lane_takes_multimodal(vllm_config) -> bool:
    """Whether prompts with images or video may take the lane. Not with
    DeepStack: the model keeps those features in one buffer that the main path
    fills too. Not when an encoder input must be computed in one step: lane
    chunks do not stop at item boundaries. With an EC connector, only the
    ECCPUConnector and the shared-directory ECExampleConnector load outputs
    into the lane's encoder cache."""
    if not vllm_config.prefill_lane_config.multimodal:
        return False
    vision = getattr(vllm_config.model_config.hf_config, "vision_config", None)
    ec_config = vllm_config.ec_transfer_config
    return (
        not getattr(vision, "deepstack_visual_indexes", None)
        and not vllm_config.scheduler_config.disable_chunked_mm_input
        and (
            ec_config is None
            or ec_config.ec_connector in ("ECCPUConnector", "ECExampleConnector")
        )
    )


def lane_encodes_for_main(vllm_config) -> bool:
    """Whether the lane is the instance's encoder (an EC producer) and the
    main path encodes nothing: the lane runs, takes images and video, and the
    instance is an ECCPUConnector ec_both (a single instance is one without a
    remote peer). Every output the lane encodes goes to the connector's host
    region, from which the main path and the lane's prefill copy each step's
    rows. The main path then keeps no encoder memory and its workers get no
    pixels. Otherwise (lane off or dropped, DeepStack, no chunked multimodal
    input, no EC connector) the main path encodes as before; an EC consumer
    without a producer role never encodes locally."""
    ec_config = vllm_config.ec_transfer_config
    return (
        ec_config is not None
        and ec_config.ec_connector == "ECCPUConnector"
        and ec_config.ec_role == "ec_both"
        and lane_takes_multimodal(vllm_config)
        and vllm_config.prefill_lane_config.enabled
        and lane_unsupported_reason(vllm_config) is None
    )


def prefill_lane_chunk_tokens(vllm_config) -> int:
    """Tokens in the largest prefill-lane chunk (the full tier's), or 0
    while the lane cannot run.

    Lane buffers that must exist before memory profiling (e.g. the PLE
    offload lane channel) are sized from this value.
    """
    config = vllm_config.prefill_lane_config
    if not config.enabled or lane_unsupported_reason(vllm_config) is not None:
        return 0
    return prefill_lane_chunk_limits(vllm_config)[1]


def prefill_lane_chunk_limits(vllm_config) -> tuple[int, int]:
    """Largest lane chunk on a restricted tier and on the full tier.

    Jobs are planned with the restricted one: the full tier only merges
    planned chunks, so the scheduler and the worker must both use it."""
    max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
    config = vllm_config.prefill_lane_config
    chunk = min(config.chunk_tokens or max_tokens, max_tokens)
    return chunk, max(min(config.chunk_tokens_full or max_tokens, max_tokens), chunk)


def compact_lane_buffers(vllm_config) -> bool:
    """Shared configuration checks before profiling and in the KV planner."""
    lane = vllm_config.prefill_lane_config
    if (
        not lane.compact_buffers
        or not lane.enabled
        or not lane.twin_pipeline
        or lane.cuda_graphs
        or lane.main_reserved_sms
    ):
        return False
    import torch

    from vllm.revolta_profile import has_nvfp4_weights
    from vllm.revolta_profiles import Qwen38FlashNextProfile, get_revolta_model_profile

    parallel = vllm_config.parallel_config
    host = vllm_config.kernel_config.long_context_kv
    cache = vllm_config.cache_config
    restricted, full = prefill_lane_chunk_limits(vllm_config)
    dtype = cache.cache_dtype
    if dtype == "auto" and vllm_config.model_config.dtype == torch.float16:
        dtype = "float16"
    limits = {"int8": (3264, 4896, 6528, 8192), "float16": (4160, 4992)}
    return (
        restricted == full
        and full in limits.get(dtype, ())
        and parallel.sm70_tp4_pcie
        and parallel.decode_context_parallel_size == 2
        and parallel.dcp_comm_backend == "a2a"
        and not cache.kv_cache_memory_bytes
        and host.enabled
        and host.staged_writethrough
        and (envs.VLLM_SM70_HOST_KV_HOT_MODE or host.host_hot_mode) == "lend"
        and not envs.VLLM_SM70_HOST_KV_COMPARE_REPLICAS
        and get_revolta_model_profile(vllm_config.model_config)
        is Qwen38FlashNextProfile
        and has_nvfp4_weights(vllm_config.model_config)
    )
