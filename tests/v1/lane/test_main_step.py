# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""With the prefill lane on, the main path has a step limit of its own."""

from types import SimpleNamespace

import pytest

from vllm.config import DeviceConfig, SchedulerConfig
from vllm.config.lane import PrefillLaneConfig
from vllm.config.vllm import VllmConfig
from vllm.platforms import current_platform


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
def test_main_step_max_tokens(enabled, scheduled, slots, graph_max, want):
    from vllm.config.compilation import CUDAGraphMode

    config = _config(enabled, None, scheduled=scheduled, slots=slots)
    object.__setattr__(
        config,
        "compilation_config",
        SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.PIECEWISE if graph_max else CUDAGraphMode.NONE,
            max_cudagraph_capture_size=graph_max,
        ),
    )
    assert config.main_step_max_tokens() == want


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


@pytest.mark.parametrize("default", [True, False])
@pytest.mark.parametrize("reason", ["max_num_seqs is under 2", None])
def test_unsupported_default_lane_gives_the_step_back(monkeypatch, default, reason):
    # A lane on by the profile's default that the configuration cannot run
    # turns off before any buffer exists and gives the main path its full
    # step. Turned on explicitly, it stays on here (the worker fails start-up
    # with the reason).
    from vllm.v1 import lane as lane_module

    monkeypatch.setattr(lane_module, "lane_unsupported_reason", lambda c: reason)
    config = _config(True, 1200)
    config.prefill_lane_config.enabled_by_default = default
    config._set_max_num_scheduled_tokens()
    config._drop_unsupported_default_lane()
    off = default and reason is not None
    assert config.prefill_lane_config.enabled is not off
    assert config.scheduler_config.max_num_scheduled_tokens == (None if off else 1200)


@pytest.mark.skipif(
    current_platform.is_cuda() and current_platform.device_count() < 4,
    reason="tensor_parallel_size=4 is checked against the visible GPUs",
)
@pytest.mark.parametrize("offload, seqs, on", [(4.0, 16, True), (4.0, 1, False)])
def test_default_lane_is_judged_after_the_kv_connector(offload, seqs, on):
    # --kv-offloading-size names the OffloadingConnector late in
    # VllmConfig.__post_init__; the lane supports it and must stay on. A
    # configuration the lane cannot run still gets the full step.
    from vllm.config import CacheConfig, KVTransferConfig, ParallelConfig

    lane = PrefillLaneConfig(enabled=True, main_step_tokens=1200)
    lane.enabled_by_default = True
    config = VllmConfig(
        cache_config=CacheConfig(
            kv_offloading_backend="native", kv_offloading_size=offload
        ),
        kv_transfer_config=KVTransferConfig(),
        parallel_config=ParallelConfig(tensor_parallel_size=4),
        scheduler_config=SchedulerConfig(
            max_num_seqs=seqs,
            max_num_batched_tokens=8192,
            max_model_len=8192,
            is_encoder_decoder=False,
        ),
        device_config=DeviceConfig(device="cpu"),
        prefill_lane_config=lane,
    )
    assert config.kv_transfer_config.kv_connector == "OffloadingConnector"
    assert config.prefill_lane_config.enabled is on
    assert config.scheduler_config.max_num_scheduled_tokens == (1200 if on else None)
    assert config.scheduler_config.main_step_buffer_tokens == (1200 if on else 8192)


@pytest.mark.parametrize(
    "scheduled, slots, want",
    [
        # The step came from the lane: the main path gets its full step.
        (None, None, None),
        (None, 1, 8192 - 16),
        # A given step stays.
        (6000, None, 6000),
    ],
)
def test_drop_prefill_lane_step(scheduled, slots, want):
    config = _config(True, 1200, scheduled=scheduled, slots=slots)
    config._set_max_num_scheduled_tokens()
    config.drop_prefill_lane_step()
    assert not config.prefill_lane_config.enabled
    assert config.scheduler_config.max_num_scheduled_tokens == want
    assert config.scheduler_config.main_step_buffer_tokens == 8192
    assert not config.prefill_lane_config._scheduled_tokens_from_lane
