# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The rows of the main path's per-token buffers in the compile-cache hash.

With the prefill lane on, the main path's buffers are smaller than
max_num_batched_tokens, and compiled graphs capture their shapes, so the key
hashes the rows the buffers were sized with when VllmConfig was built. Start-up
may later lower the CUDA graph capture sizes or turn the lane off; the buffers,
and so the key, stay as they were.
"""

import copy

from vllm.config import VllmConfig
from vllm.config.scheduler import SchedulerConfig


def _config() -> VllmConfig:
    return VllmConfig(
        scheduler_config=SchedulerConfig.default_factory(
            max_num_batched_tokens=8192, max_num_seqs=16
        )
    )


def test_buffer_rows_are_kept_from_build_time():
    config = _config()
    rows = config.scheduler_config.main_step_buffer_tokens
    assert rows == config.main_step_max_tokens()
    key = config.scheduler_config.compute_hash()
    # What start-up changes later does not resize the buffers.
    config.prefill_lane_config.enabled = not config.prefill_lane_config.enabled
    config.compilation_config.max_cudagraph_capture_size = 16
    assert config.scheduler_config.main_step_buffer_tokens == rows
    assert config.scheduler_config.compute_hash() == key


def test_different_buffer_rows_get_different_keys():
    config = _config()
    keys = set()
    for rows in (1200, 1201, 8192):
        other = copy.copy(config)
        other.scheduler_config = copy.copy(config.scheduler_config)
        other.scheduler_config.main_step_buffer_tokens = rows
        keys.add(other.compute_hash())
    assert len(keys) == 3
