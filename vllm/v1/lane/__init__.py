# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Execution lanes: a second forward pass running beside the main one.

Everything that must behave differently inside a lane goes through
``vllm.v1.lane.scope``; see that module for the rules.
"""


def prefill_lane_chunk_tokens(vllm_config) -> int:
    """Tokens in one prefill-lane chunk, or 0 while the lane is off.

    Lane buffers that must exist before memory profiling (e.g. the PLE
    offload lane channel) are sized from this value.
    """
    config = getattr(vllm_config, "prefill_lane_config", None)
    if config is None or not config.enabled:
        return 0
    max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
    return min(config.chunk_tokens or max_tokens, max_tokens)
