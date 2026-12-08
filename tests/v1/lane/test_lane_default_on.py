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
    def __init__(self, freed):
        self.freed = freed
        self.calls: list[str] = []

    def collective_rpc(self, method):
        self.calls.append(method)
        return self.freed


@pytest.mark.parametrize(
    "enabled, fixed, freed, ok",
    [
        # The lane gave back enough: the second try fits.
        (True, None, [300, 300], True),
        # No lane on any worker: the original error.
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
    )
    run = lambda: engine._kv_cache_configs_without_lane_if_needed(  # noqa: E731
        config, [None, None], [200, 200]
    )
    if ok:
        assert run() == ["kv", "kv"]
        assert tries == [[200, 200], [500, 500]]
        assert engine.model_executor.calls == ["drop_prefill_lane"]
        assert engine.available_gpu_memory_for_kv_cache == 500
    else:
        with pytest.raises(ValueError, match="not enough"):
            run()
        assert tries == [[200, 200]]
        rpc = enabled and not fixed
        assert engine.model_executor.calls == (["drop_prefill_lane"] if rpc else [])


def test_dropping_the_lane_gives_back_what_it_held_and_its_peak(monkeypatch):
    from vllm.v1.worker import gpu_worker

    MiB = 1 << 20
    held = [900 * MiB]
    steps: list[str] = []
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda d: held[0])
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: steps.append("empty"))

    class Lane:
        activation_peak = 300 * MiB

        def shutdown(self):
            steps.append("shutdown")
            held[0] -= 500 * MiB

        def _release_restricted_tiers(self):
            steps.append("tiers")

    worker = object.__new__(gpu_worker.Worker)
    worker.device = torch.device("cpu")
    worker._prefill_lane = Lane()
    assert worker.drop_prefill_lane() == 800 * MiB
    assert worker._prefill_lane is None
    # Without a lane: nothing to give back.
    assert worker.drop_prefill_lane() == 0
