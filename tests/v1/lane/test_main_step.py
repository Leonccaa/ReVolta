# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""With the prefill lane on, the main path has a step limit of its own."""

from types import SimpleNamespace

import pytest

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
    "enabled, scheduled, slots, want",
    [
        (True, 4096, None, 4096),
        # The draft slots on top of the scheduled tokens.
        (True, 4080, 1, 4096),
        (True, None, None, 8192),
        # Lane off: max_num_batched_tokens, whatever the scheduler's step.
        (False, 4096, None, 8192),
    ],
)
def test_main_profile_runs_the_main_step(enabled, scheduled, slots, want):
    runner = object.__new__(GPUModelRunner)
    runner.max_num_tokens = 8192
    runner.scheduler_config = SimpleNamespace(
        max_num_scheduled_tokens=scheduled, max_num_seqs=16
    )
    spec = None
    if slots is not None:
        spec = SimpleNamespace(max_num_new_target_slots_for_drafting=slots)
    runner.vllm_config = SimpleNamespace(
        prefill_lane_config=SimpleNamespace(enabled=enabled),
        speculative_config=spec,
    )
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
        ({"chunk_tokens": 4096, "chunk_tokens_full": 2048}, "smaller than"),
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


def test_profiles_set_their_own_steps_and_threshold():
    from vllm.revolta_profiles.qwen4_35b_a3b import Qwen4_35BA3BProfile
    from vllm.revolta_profiles.qwen38_flash_next import Qwen38FlashNextProfile

    ctx = SimpleNamespace(tensor_parallel_size=4, interconnect_mode="pcie")
    q4 = Qwen4_35BA3BProfile.prefill_lane_defaults(ctx)
    qfn = Qwen38FlashNextProfile.prefill_lane_defaults(ctx)
    assert (q4["main_step_tokens"], q4["min_prompt_tokens"]) == (1200, 2144)
    assert (qfn["main_step_tokens"], qfn["min_prompt_tokens"]) == (1760, 3264)
    # The lane's chunks are their own (not the main step's).
    assert q4["chunk_tokens"] == qfn["chunk_tokens"] == 8192
