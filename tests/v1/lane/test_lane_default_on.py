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
    def __init__(self, without_lane, running=(True, True), step=1760):
        # What drop_prefill_lane returns: each rank's KV cache memory without
        # the lane, profiled again.
        self.without_lane = without_lane
        # What prefill_lane_running returns: each rank's lane and main step.
        self.running = [(r, step) for r in running]
        self.calls: list[str] = []

    def collective_rpc(self, method):
        self.calls.append(method)
        if method == "prefill_lane_running":
            return self.running
        return self.without_lane


@pytest.mark.parametrize(
    "enabled, fixed, without_lane, ok",
    [
        # Profiled again without the lane, enough: the second try fits.
        (True, None, [500, 500], True),
        # The lane took nothing: planned again without it, still short.
        (True, None, [200, 200], False),
        # The lane is off by configuration: no RPC, the original error.
        (False, None, [500, 500], False),
        # A fixed KV cache size: planned again without the lane (host KV
        # plans the lane's view inside it), with the same size.
        (True, 1 << 30, [200, 200], False),
    ],
)
def test_kv_cache_configs_drop_the_lane_when_short(
    monkeypatch, enabled, fixed, without_lane, ok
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
    engine.model_executor = _Executor(without_lane)
    config = SimpleNamespace(
        prefill_lane_config=SimpleNamespace(
            enabled=enabled, enabled_by_default=True, _scheduled_tokens_from_lane=True
        ),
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
    "by_default, from_lane, fixed, dp, outcome",
    [
        # The main step came from the lane: restart the workers without it.
        (True, True, None, 1, "restart"),
        # A given max_num_scheduled_tokens: the step stays, no restart.
        (True, False, None, 1, "in_place"),
        # A fixed GPU KV cache size stays the same without the lane: no
        # restart.
        (True, True, 1 << 30, 1, "in_place"),
        # In a fixed host KV size the lane's view took room: restart.
        (True, True, (1 << 30, "host"), 1, "restart"),
        # Other data-parallel ranks would not restart with this engine.
        (True, True, None, 2, "in_place"),
        # Turned on explicitly: start-up fails, nothing restarts.
        (False, True, None, 1, "error"),
    ],
)
def test_default_lane_short_restarts_multiproc_workers(
    monkeypatch, by_default, from_lane, fixed, dp, outcome
):
    from vllm.v1.engine import core
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor

    tries: list[list[int]] = []

    def get_kv_cache_configs(vllm_config, specs, available):
        tries.append(list(available))
        if min(available) < 400:
            raise ValueError("not enough KV cache memory")
        return ["kv"] * len(available)

    class Workers(_Executor, MultiprocExecutor):
        def __init__(self, without_lane):
            _Executor.__init__(self, without_lane)

        def shutdown(self):
            self.calls.append("shutdown")

        def get_kv_cache_specs(self):
            return ["spec", "spec"]

        def determine_available_memory(self):
            self.calls.append("determine_available_memory")
            return [600, 600]

    placement = "gpu"
    if isinstance(fixed, tuple):
        fixed, placement = fixed
    monkeypatch.setattr(core, "get_kv_cache_configs", get_kv_cache_configs)
    engine = object.__new__(core.EngineCore)
    engine.model_executor = old = Workers([fixed or 500] * 2)
    lane = SimpleNamespace(
        enabled=True,
        enabled_by_default=by_default,
        _scheduled_tokens_from_lane=from_lane,
        chunk_tokens=2048,
        chunk_tokens_full=None,
    )
    config = SimpleNamespace(
        prefill_lane_config=lane,
        cache_config=SimpleNamespace(kv_cache_memory_bytes=fixed),
        model_config=SimpleNamespace(max_model_len=1000),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=8192, max_num_scheduled_tokens=1760
        ),
        parallel_config=SimpleNamespace(data_parallel_size=dp, nnodes=1),
        kernel_config=SimpleNamespace(
            long_context_kv=SimpleNamespace(
                enabled=placement == "host", main_kv_placement=placement
            )
        ),
    )

    def drop_prefill_lane_step():
        lane.enabled = False
        config.scheduler_config.max_num_scheduled_tokens = 8192

    config.drop_prefill_lane_step = drop_prefill_lane_step
    made = []

    def make_executor(cls):
        made.append(cls)
        return Workers([0, 0])

    engine._make_executor = make_executor
    run = lambda: engine._kv_cache_configs_without_lane_if_needed(  # noqa: E731
        config, [None, None], [200, 200]
    )
    if outcome == "error":
        with pytest.raises(ValueError, match="Prefill lane cannot run"):
            run()
        assert made == []
        return
    assert run() == ["kv", "kv"]
    assert lane.enabled is False
    if outcome == "restart":
        assert old.calls == ["prefill_lane_running", "shutdown"]
        assert made == [Workers]
        assert engine.model_executor.calls == ["determine_available_memory"]
        assert tries == [[200, 200], [600, 600]]
        assert engine.available_gpu_memory_for_kv_cache == 600
        assert config.scheduler_config.max_num_scheduled_tokens == 8192
    else:
        assert old.calls == ["prefill_lane_running", "drop_prefill_lane"]
        assert made == []
        assert tries == [[200, 200], [fixed or 500] * 2]
        assert config.scheduler_config.max_num_scheduled_tokens == 1760


@pytest.mark.parametrize(
    "fixed, expected",
    [
        (
            None,
            r"with the lane \(cannot hold: \(1\) pool A short \(2\) pool B "
            r"short\)\. With the lane off, the KV cache profiled again would be "
            r"up to 1\.0 GiB larger on a rank\. Raise --gpu-memory-utilization, "
            "lower --max-model-len, lower chunk_tokens and chunk_tokens_full in "
            r"--prefill-lane-config \(now 2048 and 8192; smaller chunks",
        ),
        (
            1 << 30,
            r"on \(cannot hold: \(1\) pool A short \(2\) pool B short\)\. Raise "
            r"--kv-cache-memory-bytes or lower --max-model-len\. With Host KV "
            "the lane's view takes room in it too: lower chunk_tokens",
        ),
    ],
)
def test_explicit_lane_fails_start_up_when_the_kv_cache_is_short(
    monkeypatch, fixed, expected
):
    _check_explicit_lane_error(
        monkeypatch,
        fixed,
        expected,
        ValueError("cannot hold:\n  - pool A short.\n  - pool B short."),
    )


def test_explicit_lane_error_keeps_an_empty_planning_error(monkeypatch):
    # A planning error without text still names itself in the reason.
    _check_explicit_lane_error(
        monkeypatch, None, r"with the lane \(ValueError\)\.", ValueError()
    )


def _check_explicit_lane_error(monkeypatch, fixed, expected, error):
    # {"enabled": true}: no second plan without the lane; the error says why
    # and how to change it, the lane's memory included.
    from vllm.v1.engine import core

    tries: list[list[int]] = []

    def get_kv_cache_configs(vllm_config, specs, available):
        tries.append(list(available))
        raise error

    monkeypatch.setattr(core, "get_kv_cache_configs", get_kv_cache_configs)
    engine = object.__new__(core.EngineCore)
    engine.model_executor = _Executor([(1 << 30) + 9, (1 << 29) + 9])
    config = SimpleNamespace(
        prefill_lane_config=SimpleNamespace(
            enabled=True,
            enabled_by_default=False,
            chunk_tokens=2048,
            chunk_tokens_full=None,
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=8192, max_num_scheduled_tokens=1760
        ),
        cache_config=SimpleNamespace(kv_cache_memory_bytes=fixed),
        model_config=SimpleNamespace(max_model_len=1000),
    )
    with pytest.raises(ValueError, match=expected) as info:
        engine._kv_cache_configs_without_lane_if_needed(config, [None, None], [9, 9])
    assert "Prefill lane cannot run" in str(info.value)
    assert """--prefill-lane-config '{"enabled": false}'""" in str(info.value)
    assert tries == [[9, 9]]


def test_lane_missing_on_a_worker_is_dropped_before_planning(monkeypatch):
    # The workers found the lane unsupported (no peer access; every rank
    # decides alike): the KV cache is planned without it from the start, host
    # KV's lane view included, with the memory profiled before.
    from vllm.v1.engine import core

    seen: list[bool] = []
    budgets: list[list[int]] = []
    config = SimpleNamespace(
        prefill_lane_config=SimpleNamespace(
            enabled=True, enabled_by_default=True, _scheduled_tokens_from_lane=True
        ),
        scheduler_config=SimpleNamespace(max_num_scheduled_tokens=1760),
        cache_config=SimpleNamespace(kv_cache_memory_bytes=None),
        model_config=SimpleNamespace(max_model_len=1000),
    )

    def get_kv_cache_configs(vllm_config, specs, available):
        seen.append(vllm_config.prefill_lane_config.enabled)
        budgets.append(available)
        return ["kv"]

    monkeypatch.setattr(core, "get_kv_cache_configs", get_kv_cache_configs)
    engine = object.__new__(core.EngineCore)
    engine.model_executor = _Executor([None, None], running=(False, False))
    assert engine._kv_cache_configs_without_lane_if_needed(
        config, [None, None], [200, 200]
    ) == ["kv"]
    assert seen == [False]
    assert budgets == [[200, 200]]
    assert engine.model_executor.calls == ["prefill_lane_running", "drop_prefill_lane"]


@pytest.mark.parametrize("encoder_in_lane", [False, True])
@pytest.mark.parametrize("fixed", [None, 1 << 30])
def test_kv_replan_profiles_the_main_path_again_as_if_lane_off(
    monkeypatch, encoder_in_lane, fixed
):
    # The KV cache after the lane turned itself off is what a server started
    # with the lane off gets: the lane and its communicators are freed first,
    # then the main path is profiled again, its encoder included.
    from vllm.distributed import parallel_state
    from vllm.v1.engine import core
    from vllm.v1.worker import gpu_worker

    MiB = 1 << 20
    events: list[str] = []
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(
        parallel_state,
        "destroy_tp_lane_groups",
        lambda: events.append("communicators freed"),
    )

    class Lane:
        def shutdown(self):
            events.append("lane freed")

        def _release_restricted_tiers(self):
            events.append("tiers released")

    worker = object.__new__(gpu_worker.Worker)
    worker.device = torch.device("cpu")
    worker.cache_config = SimpleNamespace(kv_cache_memory_bytes=fixed)
    worker.model_runner = runner = SimpleNamespace(
        profile_encoder_in_lane=encoder_in_lane
    )
    worker.vllm_config = config = SimpleNamespace(
        prefill_lane_config=SimpleNamespace(
            enabled=True, enabled_by_default=True, _scheduled_tokens_from_lane=True
        ),
        scheduler_config=SimpleNamespace(max_num_scheduled_tokens=1760),
        cache_config=worker.cache_config,
        model_config=SimpleNamespace(max_model_len=1000),
    )
    worker._prefill_lane = Lane()
    worker.available_kv_cache_memory_bytes = 200 * MiB

    def profile():
        # Profiled with the lane gone and the main path encoding again.
        assert worker._prefill_lane is None
        assert runner.profile_encoder_in_lane is False
        assert not config.prefill_lane_config.enabled
        events.append("profiled")
        return 640 * MiB

    worker._profile_available_memory = profile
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
    warnings: list[str] = []
    monkeypatch.setattr(
        core.logger, "warning", lambda msg, *args: warnings.append(msg % args)
    )
    assert engine._kv_cache_configs_without_lane_if_needed(
        config, [None], [available]
    ) == ["kv"]
    # The docs quote this line's start; the reason comes from the plan.
    # The lane turned off after the buffers were sized: the main path keeps
    # its step, and the second line says how to get the full one.
    warning, kept = warnings
    assert "keeps the prefill lane's step of 1760" in kept
    assert warning.startswith("Prefill lane disabled: ")
    assert "(not enough KV cache memory)" in warning
    assert "--max-model-len request" in warning
    if not fixed:
        assert "up to 0.43 GiB larger on a rank" in warning
    freed = ["lane freed", "tiers released", "communicators freed"]
    if fixed:
        # A fixed size is kept: no second profile.
        assert plans == [[fixed], [fixed]]
        assert events == freed
    else:
        assert plans == [[available], [640 * MiB]]
        assert events == [*freed, "profiled"]
    assert worker._prefill_lane is None
    assert engine.available_gpu_memory_for_kv_cache == (fixed or 640 * MiB)


def test_drop_without_a_lane_profiles_nothing(monkeypatch):
    # No rank started the lane: nothing to free and no rank profiles again.
    # An encoder-only instance gets here with no KV budget profiled at all.
    from vllm.v1.worker import gpu_worker

    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)

    worker = object.__new__(gpu_worker.Worker)
    worker.cache_config = SimpleNamespace(kv_cache_memory_bytes=None)
    worker.model_runner = SimpleNamespace(profile_encoder_in_lane=False)
    worker.vllm_config = SimpleNamespace(
        prefill_lane_config=SimpleNamespace(enabled=True)
    )
    worker._prefill_lane = None

    def profile():
        raise AssertionError("profiled without a lane to drop")

    worker._profile_available_memory = profile
    assert worker.drop_prefill_lane() is None
    assert worker.vllm_config.prefill_lane_config.enabled is False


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


@pytest.mark.parametrize("reachable", [False, True])
def test_lane_peer_access_is_asked_before_the_buffers(monkeypatch, reachable):
    # No peer access: a profile-default lane turns off and gives the main
    # path its step back before the runner sizes its buffers. Peer access:
    # nothing changes; create gets the answer.
    from vllm.v1.lane import prefill

    monkeypatch.setattr(
        prefill, "_peer_access", lambda device, timeout: (reachable, None)
    )
    drops: list[bool] = []
    lane = PrefillLaneConfig(enabled=True, comm_backend="peer_copy")
    lane.enabled_by_default = True
    config = SimpleNamespace(
        prefill_lane_config=lane,
        parallel_config=SimpleNamespace(cpu_distributed_timeout_seconds=None),
        drop_prefill_lane_step=lambda: drops.append(True),
    )
    got = prefill.check_lane_peer_access(config, torch.device("cpu"))
    assert got == (reachable, None)
    assert drops == ([] if reachable else [True])


def test_one_gpu_always_has_peer_access(monkeypatch):
    # TP1 has no peer edge to probe: the real _peer_access answers reachable
    # without starting the probe process, so a one-GPU lane never turns off.
    from vllm.distributed import parallel_state
    from vllm.distributed.device_communicators import all_reduce_utils
    from vllm.v1.lane import prefill

    def no_probe(*args, **kwargs):
        raise AssertionError("TP1 started the probe process")

    monkeypatch.setattr(all_reduce_utils.subprocess, "Popen", no_probe)
    monkeypatch.setattr(
        parallel_state,
        "get_tp_group",
        lambda: SimpleNamespace(
            device_communicator=SimpleNamespace(ca_comm=None),
            world_size=1,
            rank_in_group=0,
            cpu_group=None,
        ),
    )

    def gather(out, obj, group=None):
        out[0] = obj

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    drops: list[bool] = []
    lane = PrefillLaneConfig(enabled=True, comm_backend="peer_copy")
    lane.enabled_by_default = True
    config = SimpleNamespace(
        prefill_lane_config=lane,
        parallel_config=SimpleNamespace(cpu_distributed_timeout_seconds=None),
        drop_prefill_lane_step=lambda: drops.append(True),
    )
    reachable, _ = prefill.check_lane_peer_access(config, torch.device("cpu", 0))
    assert reachable
    assert lane.enabled and drops == []


def test_explicit_lane_without_peer_access_fails_before_the_buffers(monkeypatch):
    from vllm.v1.lane import prefill

    monkeypatch.setattr(prefill, "_peer_access", lambda device, timeout: (False, None))
    config = SimpleNamespace(
        prefill_lane_config=PrefillLaneConfig(enabled=True, comm_backend="peer_copy"),
        parallel_config=SimpleNamespace(cpu_distributed_timeout_seconds=None),
    )
    with pytest.raises(RuntimeError, match="no peer-to-peer access"):
        prefill.check_lane_peer_access(config, torch.device("cpu"))


@pytest.mark.parametrize("step, kept", [(8192, False), (1760, True)])
def test_core_schedules_the_workers_step_without_the_lane(monkeypatch, step, kept):
    # Workers that turned the lane off before sizing their buffers report the
    # full step: the scheduler takes it. Workers that dropped it later keep
    # the lane's step, and the log says how to get the full one.
    from vllm.v1.engine import core

    warnings: list[str] = []
    monkeypatch.setattr(
        core.logger, "warning", lambda msg, *args: warnings.append(msg % args)
    )
    config = SimpleNamespace(
        prefill_lane_config=SimpleNamespace(
            enabled=True, enabled_by_default=True, _scheduled_tokens_from_lane=True
        ),
        scheduler_config=SimpleNamespace(max_num_scheduled_tokens=1760),
        cache_config=SimpleNamespace(kv_cache_memory_bytes=None),
        model_config=SimpleNamespace(max_model_len=1000),
    )
    monkeypatch.setattr(core, "get_kv_cache_configs", lambda *args: ["kv"])
    engine = object.__new__(core.EngineCore)
    engine.model_executor = _Executor([None, None], running=(False, False), step=step)
    assert engine._kv_cache_configs_without_lane_if_needed(
        config, [None, None], [200, 200]
    ) == ["kv"]
    assert config.scheduler_config.max_num_scheduled_tokens == step
    assert ["keeps the prefill lane's step of 1760" in w for w in warnings] == (
        [True] if kept else []
    )
