# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefill lane on by default: it must never keep a configuration that
starts without it from starting."""

from types import SimpleNamespace

import pytest
import torch

from vllm.config.lane import PrefillLaneConfig


def test_profiles_turn_the_lane_on_and_an_explicit_off_wins():
    config = PrefillLaneConfig()
    config.resolve({"enabled": True})
    assert config.enabled is True
    config = PrefillLaneConfig(enabled=False)
    config.resolve({"enabled": True})
    assert config.enabled is False
    # No profile (or a model without one): off.
    config = PrefillLaneConfig()
    config.resolve({})
    assert config.enabled is False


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
        # A fixed KV cache size does not take the lane's memory: no RPC.
        (True, 1 << 30, [300, 300], False),
    ],
)
def test_kv_cache_configs_drop_the_lane_when_short(
    monkeypatch, enabled, fixed, freed, ok
):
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
        prefill_lane_config=SimpleNamespace(enabled=enabled),
        cache_config=SimpleNamespace(kv_cache_memory_bytes=fixed),
        model_config=SimpleNamespace(max_model_len=1000),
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
        # The retry plans without the lane.
        assert config.prefill_lane_config.enabled is False
    else:
        with pytest.raises(ValueError, match="not enough"):
            run()
        retried = enabled and not fixed
        assert tries == [[200, 200]] * (2 if retried else 1)
        calls = ["prefill_lane_running"] if enabled else []
        if enabled and not fixed:
            calls.append("drop_prefill_lane")
        assert engine.model_executor.calls == calls


def test_lane_missing_on_a_worker_is_dropped_before_planning(monkeypatch):
    # A worker found the lane unsupported (no peer access): the KV cache is
    # planned without it from the start, host KV's lane view included.
    from vllm.v1.engine import core

    seen: list[bool] = []
    config = SimpleNamespace(
        prefill_lane_config=SimpleNamespace(enabled=True),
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


def test_dropping_the_lane_gives_back_what_it_held_and_its_peak(monkeypatch):
    from vllm.distributed import parallel_state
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

        def shutdown(self):
            free[0] += 500 * MiB

        def _release_restricted_tiers(self):
            pass

    worker = object.__new__(gpu_worker.Worker)
    worker.device = torch.device("cpu")
    worker.vllm_config = SimpleNamespace(
        prefill_lane_config=SimpleNamespace(enabled=True)
    )
    worker._prefill_lane = Lane()
    assert worker.drop_prefill_lane() == (500 + 128 + 300) * MiB
    assert worker._prefill_lane is None
    assert worker.vllm_config.prefill_lane_config.enabled is False
    # Without a lane: nothing to give back.
    assert worker.drop_prefill_lane() == 0
