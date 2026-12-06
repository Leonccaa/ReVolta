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
    if transfer is not None:
        connectors = [transfer.kv_connector]
        if transfer.kv_connector == "MultiConnector":
            connectors = [
                c.get("kv_connector")
                for c in transfer.kv_connector_extra_config.get("connectors", [])
            ]
        # Host KV runs with the OffloadingConnector (state and draft
        # transfers); the lane takes only requests without external hits.
        if not host_kv or any(c != "OffloadingConnector" for c in connectors):
            return (
                "KV connectors are not supported by the lane (with host KV, "
                "only the OffloadingConnector)"
            )
    if prefill_lane_chunk_limits(vllm_config)[0] < MIN_LANE_CHUNK_TOKENS:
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
    """Largest lane chunk on a restricted tier and on the full-GPU tier.

    Jobs are planned with the restricted one: the full-GPU tier only merges
    planned chunks, so the scheduler and the worker must both use it."""
    max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
    config = vllm_config.prefill_lane_config
    chunk = min(config.chunk_tokens or max_tokens, max_tokens)
    return chunk, max(min(config.chunk_tokens_full or max_tokens, max_tokens), chunk)
