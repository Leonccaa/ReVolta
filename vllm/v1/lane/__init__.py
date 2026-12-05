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
    if vllm_config.kernel_config.long_context_kv.enabled:
        return "host KV (long_context_kv) is not supported by the lane yet"
    if vllm_config.kv_transfer_config is not None:
        return "KV connectors are not supported by the lane"
    if _chunk_limit(vllm_config) < MIN_LANE_CHUNK_TOKENS:
        return (
            f"lane chunks would be under {MIN_LANE_CHUNK_TOKENS} tokens "
            "(max_num_batched_tokens or prefill_lane_config.chunk_tokens too small)"
        )
    spec = vllm_config.speculative_config
    if spec is None:
        return None
    if spec.method != "mtp":
        return f"draft method {spec.method!r} is not supported by the lane (MTP only)"
    if not envs.VLLM_SM70_MTP_KV_ONLY_PREFILL:
        return "the lane needs KV-only MTP draft prefill"
    if spec.gdn_deferred_commit_metadata:
        # The GDN layers are bound to one runner's replay state at a time.
        return "GDN deferred commit metadata is not supported by the lane"
    if envs.VLLM_SM70_MTP_GDN_NATIVE_VERIFY:
        # The fused-norm verify passes its gate input through attributes of
        # the shared GDN layer (_sm70_fused_norm_z); design doc, section 7.
        return "the GDN native MTP verifier is not supported by the lane"
    return None


def prefill_lane_chunk_tokens(vllm_config) -> int:
    """Tokens in the largest prefill-lane chunk (the full-GPU tier's), or 0
    while the lane cannot run.

    Lane buffers that must exist before memory profiling (e.g. the PLE
    offload lane channel) are sized from this value.
    """
    config = vllm_config.prefill_lane_config
    if not config.enabled or lane_unsupported_reason(vllm_config) is not None:
        return 0
    return prefill_lane_chunk_limits(vllm_config)[1]


def prefill_lane_chunk_limits(vllm_config) -> tuple[int, int]:
    """Largest lane chunk on a restricted tier and on the full-GPU tier."""
    max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
    full = vllm_config.prefill_lane_config.chunk_tokens_full
    chunk = _chunk_limit(vllm_config)
    return chunk, max(min(full or max_tokens, max_tokens), chunk)


def _chunk_limit(vllm_config) -> int:
    max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
    chunk = vllm_config.prefill_lane_config.chunk_tokens
    return min(chunk or max_tokens, max_tokens)
