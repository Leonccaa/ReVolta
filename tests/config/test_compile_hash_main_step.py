# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The rows of the main path's per-token buffers in the compile-cache key.

With the prefill lane on, the main path's buffers are smaller than
max_num_batched_tokens, and compiled graphs capture their shapes, so the key
hashes the rows the buffers are sized with, fixed when VllmConfig is built.
"""

from vllm.config import VllmConfig
from vllm.config.lane import PrefillLaneConfig
from vllm.config.scheduler import SchedulerConfig
from vllm.models.qwen4_exp.nvidia.model import _make_qwen38_decode_compile_config


def _config(lane_on: bool) -> VllmConfig:
    return VllmConfig(
        scheduler_config=SchedulerConfig.default_factory(
            max_num_batched_tokens=8192, max_num_seqs=16
        ),
        prefill_lane_config=PrefillLaneConfig(
            enabled=lane_on, main_step_tokens=1200 if lane_on else None
        ),
    )


def test_lane_on_and_off_decode_views_get_different_keys():
    on, off = _config(True), _config(False)
    assert (on.main_step_buffer_rows(), off.main_step_buffer_rows()) == (1200, 8192)
    # The FULL decode view a lane-off instance compiles must not find the
    # lane-on one's graphs, and the other way round.
    view_on = _make_qwen38_decode_compile_config(on).scheduler_config
    view_off = _make_qwen38_decode_compile_config(off).scheduler_config
    assert view_on.compute_hash() != view_off.compute_hash()


def test_start_up_changes_keep_the_buffer_rows():
    config = _config(True)
    key = config.scheduler_config.compute_hash()
    # The lane dropped at start-up and smaller capture sizes do not resize the
    # buffers already built.
    config.prefill_lane_config.enabled = False
    config.compilation_config.max_cudagraph_capture_size = 16
    assert config.main_step_buffer_rows() == 1200
    assert config.scheduler_config.compute_hash() == key


def test_lane_comm_backend_is_in_the_key():
    # With peer-copy groups the HC gate mix gathers in place (an op the NCCL
    # communicator cannot run): the two must not share compiled graphs.
    keys = set()
    for backend in ("peer_copy", "nccl"):
        config = _config(True)
        config.prefill_lane_config.comm_backend = backend
        keys.add(config.compute_hash())
    assert len(keys) == 2
