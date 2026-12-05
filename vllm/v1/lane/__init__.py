# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Execution lanes: a second forward pass running beside the main one.

Everything that must behave differently inside a lane goes through
``vllm.v1.lane.scope``; see that module for the rules.
"""


def prefill_lane_chunk_tokens(vllm_config) -> int:
    """Tokens in one prefill-lane chunk, or 0 while the lane is off.

    Lane buffers that must exist before memory profiling are sized from this
    value. It is not wired to an option yet, so the lane stays off.
    """
    scheduler_config = vllm_config.scheduler_config
    return int(getattr(scheduler_config, "prefill_lane_chunk_tokens", 0) or 0)
