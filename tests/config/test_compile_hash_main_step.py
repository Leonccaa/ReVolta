# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The main path's step in the compile-cache hash.

With the prefill lane on, the main path sizes its per-token buffers by its own
step (max_num_scheduled_tokens), and compiled graphs capture those shapes. A
cache written with the lane on must not be loaded with it off, or the other way
round: the lane-off instance failed at start-up with
"expected size 8192==1200" after a lane-on instance had used the same cache.
"""

from vllm.config.scheduler import SchedulerConfig


def _hash(scheduled: int | None) -> str:
    config = SchedulerConfig.default_factory(
        max_num_batched_tokens=8192, max_num_seqs=16
    )
    config.max_num_scheduled_tokens = scheduled
    return config.compute_hash()


def test_main_step_separates_lane_on_and_off_caches():
    # Lane on: a 1200-token main step less 8 x 16 draft slots; lane off: the
    # batch less the same slots; no speculative decoding: not set.
    on, off, unset = _hash(1072), _hash(8064), _hash(None)
    assert len({on, off, unset}) == 3
    assert _hash(1072) == on
