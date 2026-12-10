# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""With the prefill lane on, the main path has a step limit of its own."""

from types import SimpleNamespace

import pytest

from vllm.config import DeviceConfig, SchedulerConfig
from vllm.config.lane import PrefillLaneConfig
from vllm.config.vllm import VllmConfig
from vllm.v1.worker.gpu.model_runner import GPUModelRunner


def _config(enabled, step, batched=8192, scheduled=None, slots=None):
    lane = PrefillLaneConfig(enabled=enabled, main_step_tokens=step)
    config = object.__new__(VllmConfig)
    object.__setattr__(config, "prefill_lane_config", lane)
    object.__setattr__(
        config,
        "scheduler_config",
        SimpleNamespace(
            max_num_batched_tokens=batched,
            max_num_scheduled_tokens=scheduled,
            max_num_seqs=16,
        ),
    )
    spec = None
    if slots is not None:
        spec = SimpleNamespace(max_num_new_target_slots_for_drafting=slots)
    object.__setattr__(config, "speculative_config", spec)
    return config


@pytest.mark.parametrize(
    "enabled, step, batched, scheduled, slots, want",
    [
        # Lane on: the main path's step, not max_num_batched_tokens.
        (True, 4096, 8192, None, None, 4096),
        # A draft method that adds slots: they come on top of the step.
        (True, 4096, 8192, None, 1, 4096 - 16),
        # Lane off: as before.
        (False, 4096, 8192, None, None, None),
        # A step at or above max_num_batched_tokens changes nothing.
        (True, 8192, 8192, None, None, None),
        (True, 4096, 1024, None, None, None),
        # A given max_num_scheduled_tokens wins.
        (True, 4096, 8192, 6000, None, 6000),
    ],
)
def test_main_step_sets_the_scheduler_step(
    enabled, step, batched, scheduled, slots, want
):
    config = _config(enabled, step, batched, scheduled, slots)
    config._set_max_num_scheduled_tokens()
    got = config.scheduler_config.max_num_scheduled_tokens
    if slots is not None and want is None:
        want = batched - slots * 16
    assert got == want


@pytest.mark.parametrize(
    "enabled, scheduled, slots, graph_max, want",
    [
        (True, 4096, None, 0, 4096),
        # The draft slots on top of the scheduled tokens.
        (True, 4080, 1, 0, 4096),
        # A step may run padded to the largest graph: it is profiled.
        (True, 1200, None, 512, 1200),
        (True, 1200, None, 2048, 2048),
        (True, None, None, 0, 8192),
        # Lane off: max_num_batched_tokens, whatever the scheduler's step.
        (False, 4096, None, 0, 8192),
    ],
)
def test_main_profile_runs_the_main_step(enabled, scheduled, slots, graph_max, want):
    from vllm.config import VllmConfig
    from vllm.config.compilation import CUDAGraphMode

    runner = object.__new__(GPUModelRunner)
    spec = None
    if slots is not None:
        spec = SimpleNamespace(max_num_new_target_slots_for_drafting=slots)
    cfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=8192,
            max_num_scheduled_tokens=scheduled,
            max_num_seqs=16,
        ),
        prefill_lane_config=SimpleNamespace(enabled=enabled),
        speculative_config=spec,
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.PIECEWISE if graph_max else CUDAGraphMode.NONE,
            max_cudagraph_capture_size=graph_max,
        ),
    )
    cfg.main_step_max_tokens = lambda: VllmConfig.main_step_max_tokens(cfg)
    runner.vllm_config = cfg
    assert runner.profile_num_tokens == want
    # Fixed at first use: a lane that turns itself off later changes nothing.
    runner.vllm_config.prefill_lane_config.enabled = not enabled
    assert runner.profile_num_tokens == want


def test_profiles_keep_the_default_main_step():
    config = PrefillLaneConfig()
    config.resolve({"enabled": True})
    assert config.main_step_tokens == 4096
    config = PrefillLaneConfig(main_step_tokens=1024)
    config.resolve({"enabled": True})
    assert config.main_step_tokens == 1024


@pytest.mark.parametrize(
    "given, error",
    [
        ({}, None),
        ({"main_step_tokens": 4096, "chunk_tokens": 8192}, None),
        # A step or chunk larger than the buffers fails instead of being lowered.
        ({"main_step_tokens": 16384}, "main_step_tokens=16384"),
        ({"chunk_tokens_full": 16384}, "chunk_tokens_full=16384"),
    ],
)
def test_given_limits_fail_instead_of_being_lowered(given, error):
    config = PrefillLaneConfig(enabled=True, **given)
    assert config.given_limits() == given
    config.resolve({"chunk_tokens": 16384})
    if error is None:
        config.check_given_limits(given, 8192)
    else:
        with pytest.raises(ValueError, match=error):
            config.check_given_limits(given, 8192)


def _vllm_config(**lane):
    return VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        scheduler_config=SchedulerConfig(
            max_num_batched_tokens=1024, max_model_len=8192, is_encoder_decoder=False
        ),
        prefill_lane_config=PrefillLaneConfig(enabled=True, **lane),
    )


def test_second_post_init_keeps_a_default_step_above_the_buffers():
    # The engine core runs __post_init__ again after the handshake, on the
    # resolved config; the default step (4096 here) is not the user's.
    config = _vllm_config()
    assert config.prefill_lane_config.main_step_tokens == 4096
    config.__post_init__()


def test_a_given_step_above_the_buffers_fails_at_construction():
    with pytest.raises(ValueError, match="main_step_tokens=4096"):
        _vllm_config(main_step_tokens=4096)


def test_a_changed_profile_value_is_given():
    config = PrefillLaneConfig(enabled=True)
    config.resolve({"main_step_tokens": 1200})
    config.main_step_tokens = 2048
    assert config.given_limits() == {"main_step_tokens": 2048}


@pytest.mark.parametrize(
    "step, seqs, drafts, want",
    [
        # One 1072-token block beside 16 decodes with 7 drafts: two blocks.
        (1072 + 128, 16, 7, 2144),
        (4096, 16, 3, 2 * (4096 - 64)),
        # Never under the smallest lane chunk.
        (200, 16, 7, 257),
    ],
)
def test_threshold_follows_a_given_main_step(step, seqs, drafts, want):
    config = PrefillLaneConfig(enabled=True, main_step_tokens=step)
    assert config.threshold_for_main_step(seqs, drafts) == want
