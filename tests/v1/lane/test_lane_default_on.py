# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefill lane on by default: it must never keep a configuration that
starts without it from starting. Turned on explicitly, start-up fails where
it cannot run."""

from types import SimpleNamespace

import pytest
import torch

from vllm.config.lane import PrefillLaneConfig


def test_profiles_turn_the_lane_on_and_an_explicit_off_wins():
    config = PrefillLaneConfig()
    config.resolve({"enabled": True})
    assert config.enabled is True and config.enabled_by_default
    # Resolved again (a copied config): still the profile's value.
    config.resolve({"enabled": True})
    assert config.enabled_by_default
    config = PrefillLaneConfig(enabled=False)
    config.resolve({"enabled": True})
    assert config.enabled is False and not config.enabled_by_default
    config = PrefillLaneConfig(enabled=True)
    config.resolve({"enabled": True})
    assert config.enabled is True and not config.enabled_by_default
    # No profile (or a model without one): off.
    config = PrefillLaneConfig()
    config.resolve({})
    assert config.enabled is False and config.multimodal is False


@pytest.mark.parametrize("max_num_seqs, off", [(1, True), (2, False)])
def test_lane_off_with_a_single_request_slot(monkeypatch, max_num_seqs, off):
    from vllm.v1 import lane

    long_context = SimpleNamespace(enabled=False, main_kv_placement="host")
    config = SimpleNamespace(
        kernel_config=SimpleNamespace(
            long_context_kv=long_context,
            sm70_fp8=SimpleNamespace(prefill_visible_dense_mm=False),
            sm70_awq=SimpleNamespace(enabled=False, prefill_exact_dense=False),
        ),
        prefill_lane_config=PrefillLaneConfig(comm_backend="nccl"),
        kv_transfer_config=None,
        quant_config=None,
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=8192, max_num_seqs=max_num_seqs
        ),
        speculative_config=None,
    )
    reason = lane.lane_unsupported_reason(config)
    assert (reason is not None and "max_num_seqs" in reason) is off


class _Executor:
    def __init__(self, freed, running=(True, True)):
        self.freed = freed
        self.running = list(running)
        self.calls: list[str] = []

    def collective_rpc(self, method):
        self.calls.append(method)
        return self.running if method == "prefill_lane_running" else self.freed


@pytest.mark.parametrize(
    "enabled, fixed, freed, ok",
    [
        # The lane gave back enough: the second try fits.
        (True, None, [300, 300], True),
        # Nothing to give back: planned again without the lane, still short.
        (True, None, [0, 0], False),
        # The lane is off by configuration: no RPC, the original error.
        (False, None, [300, 300], False),
        # A fixed KV cache size: planned again without the lane (host KV
        # plans the lane's view inside it), with the same size.
        (True, 1 << 30, [300, 300], False),
    ],
)
def test_kv_cache_configs_drop_the_lane_when_short(
    monkeypatch, enabled, fixed, freed, ok
):
    # On by the model profile's default.
    from vllm.v1.engine import core

    tries: list[list[int]] = []

    def get_kv_cache_configs(vllm_config, specs, available):
        tries.append(list(available))
        if min(available) < 400:
            raise ValueError("not enough KV cache memory\nmore detail")
        return ["kv"] * len(available)

    monkeypatch.setattr(core, "get_kv_cache_configs", get_kv_cache_configs)
    engine = object.__new__(core.EngineCore)
    engine.model_executor = _Executor(freed)
    config = SimpleNamespace(
        prefill_lane_config=SimpleNamespace(enabled=enabled, enabled_by_default=True),
        cache_config=SimpleNamespace(kv_cache_memory_bytes=fixed),
        model_config=SimpleNamespace(max_model_len=1000),
        scheduler_config=SimpleNamespace(max_num_scheduled_tokens=1760),
    )
    run = lambda: engine._kv_cache_configs_without_lane_if_needed(  # noqa: E731
        config, [None, None], [200, 200]
    )
    if ok:
        assert run() == ["kv", "kv"]
        assert tries == [[200, 200], [500, 500]]
        assert engine.model_executor.calls == [
            "prefill_lane_running",
            "drop_prefill_lane",
        ]
        assert engine.available_gpu_memory_for_kv_cache == 500
        # The retry plans without the lane; the main path keeps the step its
        # buffers were built for.
        assert config.prefill_lane_config.enabled is False
        assert config.scheduler_config.max_num_scheduled_tokens == 1760
    else:
        with pytest.raises(ValueError, match="not enough"):
            run()
        assert tries == [[200, 200]] * (2 if enabled else 1)
        calls = ["prefill_lane_running", "drop_prefill_lane"] if enabled else []
        assert engine.model_executor.calls == calls


@pytest.mark.parametrize(
    "fixed, expected",
    [
        (
            None,
            r"takes 1\.0 GiB per rank \(not enough KV cache memory\)\. Raise "
            "gpu_memory_utilization or lower max_model_len",
        ),
        (1 << 30, "Raise kv_cache_memory_bytes or lower max_model_len"),
    ],
)
def test_explicit_lane_fails_start_up_when_the_kv_cache_is_short(
    monkeypatch, fixed, expected
):
    # {"enabled": true}: no second plan without the lane; the error says why
    # and how to change it, the lane's memory included.
    from vllm.v1.engine import core

    tries: list[list[int]] = []

    def get_kv_cache_configs(vllm_config, specs, available):
        tries.append(list(available))
        raise ValueError("not enough KV cache memory\nmore detail")

    monkeypatch.setattr(core, "get_kv_cache_configs", get_kv_cache_configs)
    engine = object.__new__(core.EngineCore)
    engine.model_executor = _Executor([1 << 30, 1 << 29])
    config = SimpleNamespace(
        prefill_lane_config=SimpleNamespace(enabled=True, enabled_by_default=False),
        cache_config=SimpleNamespace(kv_cache_memory_bytes=fixed),
        model_config=SimpleNamespace(max_model_len=1000),
    )
    with pytest.raises(ValueError, match=expected) as info:
        engine._kv_cache_configs_without_lane_if_needed(config, [None, None], [9, 9])
    assert "Prefill lane cannot run" in str(info.value)
    assert """--prefill-lane-config '{"enabled": false}'""" in str(info.value)
    assert tries == [[9, 9]]


def test_lane_missing_on_a_worker_is_dropped_before_planning(monkeypatch):
    # A worker found the lane unsupported (no peer access): the KV cache is
    # planned without it from the start, host KV's lane view included.
    from vllm.v1.engine import core

    seen: list[bool] = []
    config = SimpleNamespace(
        prefill_lane_config=SimpleNamespace(enabled=True, enabled_by_default=True),
        cache_config=SimpleNamespace(kv_cache_memory_bytes=None),
        model_config=SimpleNamespace(max_model_len=1000),
    )

    def get_kv_cache_configs(vllm_config, specs, available):
        seen.append(vllm_config.prefill_lane_config.enabled)
        return ["kv"]

    monkeypatch.setattr(core, "get_kv_cache_configs", get_kv_cache_configs)
    engine = object.__new__(core.EngineCore)
    engine.model_executor = _Executor([0, 0], running=(True, False))
    assert engine._kv_cache_configs_without_lane_if_needed(config, [None], [200]) == [
        "kv"
    ]
    assert seen == [False]
    assert engine.model_executor.calls == ["prefill_lane_running", "drop_prefill_lane"]


@pytest.mark.parametrize(
    "encoder_in_lane, fixed, credit_mib",
    [(False, None, 928), (True, None, 828), (True, 1 << 30, 0)],
)
def test_kv_replan_credits_the_lane_but_keeps_the_main_encoder_reserve(
    monkeypatch, encoder_in_lane, fixed, credit_mib
):
    from vllm.distributed import parallel_state
    from vllm.v1.engine import core
    from vllm.v1.worker import gpu_worker

    MiB = 1 << 20
    free = [100 * MiB]
    monkeypatch.setattr(torch.accelerator, "get_memory_info", lambda d: (free[0], 0))
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    # The lane's communicators (peer-copy staging) are released too.
    monkeypatch.setattr(
        parallel_state,
        "destroy_tp_lane_groups",
        lambda: free.__setitem__(0, free[0] + 128 * MiB),
    )

    class Lane:
        activation_peak = 300 * MiB
        encoder_peak_bytes = 100 * MiB

        def shutdown(self):
            free[0] += 500 * MiB

        def _release_restricted_tiers(self):
            pass

    worker = object.__new__(gpu_worker.Worker)
    worker.device = torch.device("cpu")
    worker.cache_config = SimpleNamespace(kv_cache_memory_bytes=fixed)
    worker.model_runner = SimpleNamespace(profile_encoder_in_lane=encoder_in_lane)
    worker.vllm_config = config = SimpleNamespace(
        prefill_lane_config=SimpleNamespace(enabled=True, enabled_by_default=True),
        cache_config=worker.cache_config,
        model_config=SimpleNamespace(max_model_len=1000),
    )
    worker._prefill_lane = Lane()
    engine = object.__new__(core.EngineCore)
    engine.model_executor = SimpleNamespace(
        collective_rpc=lambda method: [getattr(worker, method)()]
    )
    available = fixed or 200 * MiB
    plans = []

    def get_kv_cache_configs(config, specs, memory):
        plans.append(memory)
        if config.prefill_lane_config.enabled:
            raise ValueError("not enough KV cache memory")
        return ["kv"]

    monkeypatch.setattr(core, "get_kv_cache_configs", get_kv_cache_configs)
    assert engine._kv_cache_configs_without_lane_if_needed(
        config, [None], [available]
    ) == ["kv"]
    assert plans == [[available], [available + credit_mib * MiB]]
    assert worker._prefill_lane is None
    assert worker.vllm_config.prefill_lane_config.enabled is False
    # Without a lane: nothing to give back.
    assert worker.drop_prefill_lane() == 0


@pytest.mark.parametrize(
    "fixed, free_mib, encoder_mib, skip, fits",
    [
        (False, 0, 300, False, True),
        (False, 0, 301, False, False),
        (True, 400, 300, False, True),
        (True, 399, 300, False, False),
        (False, 0, 0, True, False),
    ],
)
def test_main_path_takes_the_encoder_when_the_lane_stops_late(
    monkeypatch, fixed, free_mib, encoder_mib, skip, fits
):
    """The lane stops after the KV cache was sized without the main path's
    encoder memory (it was to encode for the main path). The main path then
    encodes; the worker goes on when its encoder peak, which holds its
    encoder cache, fits in what the lane's activation peak kept out of the
    KV cache, or with a fixed KV cache size in what is free beyond the main
    path's headroom; and is no longer profiled as encoding in the lane.
    Else, or with no encoder peak measured (skip_mm_profiling), start-up
    fails."""
    from vllm.v1.lane import prefill
    from vllm.v1.lane.prefill import PrefillLane
    from vllm.v1.worker import gpu_worker

    MiB = 1 << 20
    monkeypatch.setattr(prefill, "_any_rank", lambda flag: flag)
    monkeypatch.setattr(
        torch.accelerator, "get_memory_info", lambda d: (free_mib * MiB, 0)
    )
    monkeypatch.setattr(torch.accelerator, "memory_reserved", lambda d: 0)
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda d: 0)
    lane = object.__new__(PrefillLane)
    lane.activation_peak = 300 * MiB
    lane.main_headroom = 100 * MiB
    lane.encoder_peak_bytes = encoder_mib * MiB
    lane.main = SimpleNamespace(
        device=torch.device("cpu"),
        model_config=SimpleNamespace(
            multimodal_config=SimpleNamespace(skip_mm_profiling=skip)
        ),
        vllm_config=SimpleNamespace(
            cache_config=SimpleNamespace(kv_cache_memory_bytes=fixed and 1 << 30)
        ),
    )
    worker = object.__new__(gpu_worker.Worker)
    worker.model_runner = SimpleNamespace(profile_encoder_in_lane=True)
    worker._prefill_lane = lane

    if fits:
        worker.prefill_lane_left_out()
        assert worker.model_runner.profile_encoder_in_lane is False
    else:
        with pytest.raises(RuntimeError, match="encoder"):
            worker.prefill_lane_left_out()
    # The main path was profiled with its encoder memory: nothing to check.
    worker.model_runner.profile_encoder_in_lane = False
    lane.activation_peak = 0
    worker.prefill_lane_left_out()
