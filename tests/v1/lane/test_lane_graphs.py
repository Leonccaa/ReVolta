# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill lane: the full tier's piecewise CUDA graphs (CPU checks)."""

import contextlib
import functools
import logging
import random
from types import SimpleNamespace

import pytest
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.config.lane import PrefillLaneConfig
from vllm.distributed import parallel_state as ps
from vllm.forward_context import BatchDescriptor
from vllm.v1.lane import prefill
from vllm.v1.lane.jobs import (
    MIN_LANE_CHUNK_TOKENS,
    LaneJob,
    full_tier_chunk_sizes,
    next_chunk_end,
    plan_chunks,
)
from vllm.v1.lane.prefill import PrefillLane, PrefillLaneRunner

MiB = 1 << 20
PW, NONE = CUDAGraphMode.PIECEWISE, CUDAGraphMode.NONE


@pytest.fixture
def should_do_global_cleanup_after_test() -> bool:
    return False  # CPU-only tests


@pytest.mark.parametrize(
    "full, limit, block, sizes",
    [
        # Qwen4: both tiers 8192, state block 1072.
        (8192, 8192, 1072, [1072 * k for k in range(1, 8)]),
        # Restricted tier under one block: it plans half blocks, which the
        # full tier merges into odd multiples of 536 too.
        (8192, 1000, 1072, [536 * k for k in range(1, 16)]),
        # QFN: 4896 restricted, 8192 full, state block 1632.
        (8192, 4896, 1632, [1632 * k for k in range(1, 6)]),
    ],
)
def test_full_tier_chunk_sizes(full, limit, block, sizes):
    assert full_tier_chunk_sizes(full, limit, block) == sizes


@pytest.mark.parametrize("block", [1072, 1632])
def test_unplannable_state_blocks_capture_nothing(caplog_vllm, block):
    # chunk_tokens=257: a state block cut into equal parts of at most 257
    # tokens leaves parts under the lane's minimum.
    assert full_tier_chunk_sizes(8192, 257, block) == []
    main = _main()
    main.vllm_config.cache_config.mamba_block_size = block
    with caplog_vllm.at_level(logging.INFO):
        assert prefill._full_tier_graph_sizes(main, (257, 8192)) == []
    assert "no CUDA graphs" in caplog_vllm.text


@pytest.mark.parametrize("full, limit, block", [(8192, 8192, 1072), (8192, 1000, 1072)])
def test_full_tier_forwards_are_all_captured_sizes(full, limit, block):
    # Jobs from and to state checkpoints, tiers changing between forwards
    # as _run_job does: every full-tier forward has a captured size.
    sizes = set(full_tier_chunk_sizes(full, limit, block))
    rng = random.Random(0)
    for _ in range(200):
        start = rng.randrange(0, 20) * block
        end = start + rng.randrange(1, 60) * block
        chunks = plan_chunks(start, end, limit=limit, state_block_size=block)
        i = 0
        while i < len(chunks):
            on_full = rng.random() < 0.5
            j = next_chunk_end(chunks, i, full if on_full else limit)
            if on_full:
                assert chunks[j - 1][1] - chunks[i][0] in sizes
            i = j


def _main(cuda_graphs=True, backend="peer_copy", tp=4, sp=True, align=True):
    return SimpleNamespace(
        vllm_config=SimpleNamespace(
            prefill_lane_config=SimpleNamespace(
                cuda_graphs=cuda_graphs, comm_backend=backend
            ),
            parallel_config=SimpleNamespace(tensor_parallel_size=tp),
            cache_config=SimpleNamespace(
                mamba_cache_mode="align" if align else "none",
                mamba_block_size=1072 if align else None,
            ),
        ),
        _hc_sp_enabled=sp,
        model=SimpleNamespace(prepare_hc_sp_lane_model=None),
    )


@pytest.mark.parametrize(
    "kwargs, reason",
    [
        ({"backend": "nccl"}, "comm_backend is nccl"),
        ({"tp": 2}, "TP is not 4"),
        ({"sp": False}, "sequence-parallel view"),
        ({"align": False}, "no state blocks"),
    ],
)
def test_graphs_off_where_they_cannot_run(caplog_vllm, kwargs, reason):
    with caplog_vllm.at_level(logging.INFO):
        assert prefill._full_tier_graph_sizes(_main(**kwargs), (8192, 8192)) == []
    assert "no CUDA graphs" in caplog_vllm.text and reason in caplog_vllm.text


def test_graph_sizes_when_on(caplog_vllm):
    with caplog_vllm.at_level(logging.INFO):
        assert prefill._full_tier_graph_sizes(_main(), (8192, 8192)) == [
            1072 * k for k in range(1, 8)
        ]
        assert prefill._full_tier_graph_sizes(_main(False), (8192, 8192)) == []
    assert "no CUDA graphs" not in caplog_vllm.text


@pytest.mark.parametrize(
    "arch, method, algo, layers, shapes, shared, expected_mib",
    [
        ("Qwen4Moe", "modelopt_fp4", None, 40, 7, False, 184),
        ("Qwen4Moe", "modelopt_mixed", "NVFP4", 40, 7, False, 184),
        ("Qwen4Moe", "modelopt_mixed", "FP8", 40, 7, False, 98),
        ("Qwen4Moe", "fp8", None, 40, 7, False, 98),
        ("Qwen4Moe", "modelopt_fp4", None, 40, 11, True, 290),
        ("Qwen4Exp", "modelopt_fp4", None, 48, 5, False, 84),
        ("Qwen4Exp", "modelopt_fp4", None, 48, 8, True, 253),
        ("Other", "modelopt_fp4", None, 40, 7, False, 98),
    ],
)
def test_capture_budget_outside_the_graph_pool(
    arch, method, algo, layers, shapes, shared, expected_mib
):
    # Seven NVFP4 captures on TP4 needed 782.63 MiB in all. With 590 MiB
    # for the pool and 64 MiB extra, the old 98 MiB estimate fell short.
    config = _main().vllm_config
    config.model_config = SimpleNamespace(
        architectures=[f"{arch}ForConditionalGeneration"],
        quantization=method,
        hf_config=SimpleNamespace(quantization_config={"quant_algo": algo}),
        get_num_layers=lambda parallel: layers,
    )
    assert prefill._graph_nodes_mib(config, shapes, shared=shared) == expected_mib


def _context(num_tokens):
    return SimpleNamespace(
        additional_kwargs={"qsa_has_prefill": False},
        batch_descriptor=BatchDescriptor(num_tokens=num_tokens),
        cudagraph_runtime_mode=NONE,
    )


@pytest.mark.parametrize(
    "tier_mode, tokens, mode, prefill_capture",
    [
        # Full tier, a captured size: capture or replay.
        (PW, 2144, PW, True),
        # Full tier, a size never captured: eager.
        (PW, 2000, NONE, True),
        # The full tier's eager warm-ups.
        (NONE, 2144, NONE, True),
        # Restricted tiers, or no graphs (their warm-ups' dummy batches too):
        # prefill semantics, no capture.
        (None, 2144, NONE, False),
    ],
)
def test_forward_context_of_lane_forwards(tier_mode, tokens, mode, prefill_capture):
    runner = object.__new__(PrefillLaneRunner)
    runner.graph_sizes = frozenset([1072, 2144])
    runner.full_tier_mode = tier_mode
    ctx = _context(tokens)
    runner._prepare_forward_context(ctx)
    assert ctx.cudagraph_runtime_mode == mode
    assert ctx.batch_descriptor == BatchDescriptor(num_tokens=tokens)
    assert ctx.additional_kwargs["qsa_has_prefill"] is True
    assert ctx.additional_kwargs.get("prefill_capture", False) is prefill_capture


def test_restricted_graph_has_a_distinct_key():
    runner = object.__new__(PrefillLaneRunner)
    runner.graph_sizes = frozenset([8160])
    runner.full_tier_mode = PW
    keys = []
    for tier in (0, 1, 2, 0):
        runner.graph_tier = tier
        ctx = _context(8160)
        runner._prepare_forward_context(ctx)
        assert ctx.cudagraph_runtime_mode == PW
        assert ctx.additional_kwargs["qsa_has_prefill"]
        keys.append(ctx.batch_descriptor)
    assert keys[0] == keys[3]
    assert len(set(keys)) == 3


def test_full_tier_forwards_take_the_sp_view_at_any_size():
    runner = object.__new__(PrefillLaneRunner)
    runner._hc_sp_enabled = True
    runner.vllm_config = SimpleNamespace(
        prefill_lane_config=SimpleNamespace(hc_sp_min_tokens=1632)
    )
    assert runner.hc_sp_min_tokens == 1632
    runner.full_tier_mode = PW
    assert runner.hc_sp_min_tokens == MIN_LANE_CHUNK_TOKENS
    runner.full_tier_mode = NONE
    assert runner.hc_sp_min_tokens == MIN_LANE_CHUNK_TOKENS


@pytest.mark.parametrize(
    "capturing, kwargs, expected",
    [
        (False, {"qsa_has_prefill": True}, True),
        (False, {"qsa_has_prefill": False}, False),
        # Other captures (the main path's) record decode semantics.
        (True, {"qsa_has_prefill": True}, False),
        # The lane's captures of prefill chunks.
        (True, {"qsa_has_prefill": True, "prefill_capture": True}, True),
    ],
)
def test_batch_has_prefill_in_captures(monkeypatch, capturing, kwargs, expected):
    from vllm.models.qwen4_exp.nvidia import sm70_fp16_hc as hc

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(hc, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        hc, "get_forward_context", lambda: SimpleNamespace(additional_kwargs=kwargs)
    )
    assert bool(hc._batch_has_prefill()) is expected


class _Stream:
    def wait_stream(self, other):
        pass

    def synchronize(self):
        pass


def test_restricted_graph_plan_respects_defaults_and_chunk_limit():
    lane = object.__new__(PrefillLane)
    lane.tiers = [SimpleNamespace(sms=n) for n in (80, 64, 56, 48)]
    lane.chunk_limit = 6528
    sizes = full_tier_chunk_sizes(8192, 6528, 1632)
    defaults = PrefillLaneConfig()
    defaults.resolve({})
    lane._plan_restricted_graphs(defaults.graph_sm_tiers, sizes)
    assert not lane.graph_tiers
    config = PrefillLaneConfig(graph_sm_tiers=[48, 64])
    config.resolve({"graph_sm_tiers": [56]})
    lane._plan_restricted_graphs(config.graph_sm_tiers, sizes)
    assert lane.graph_tiers == (1, 3)
    assert lane.restricted_graph_sizes == (4896, 6528)
    lane.chunk_limit = 3264
    lane._plan_restricted_graphs(config.graph_sm_tiers, sizes)
    assert not lane.graph_tiers


@pytest.mark.parametrize("shared", [False, True])
def test_jobs_select_only_captured_tiers_and_sizes(monkeypatch, shared):
    # Two decodes select the second restricted tier. Leave the first eager.
    loads = [0, 1, 2, 0, 2] if shared else [0, 1, 0, 0]
    tiers = [
        SimpleNamespace(sms=80, stream=_Stream()),
        SimpleNamespace(sms=48, stream=_Stream()),
        SimpleNamespace(sms=32, stream=_Stream()),
    ]
    lane = object.__new__(PrefillLane)
    lane.tiers = tiers
    lane._comm_timer = None
    lane.scope = SimpleNamespace(stream=tiers[0].stream)
    lane.full_chunk_limit = 8192
    lane.chunk_limit = 8192 if shared else 2144
    config = PrefillLaneConfig()
    config.resolve({"graph_sm_tiers": [32]} if shared else {})
    lane._plan_restricted_graphs(
        config.graph_sm_tiers, full_tier_chunk_sizes(8192, lane.chunk_limit, 1072)
    )
    lane.main_load = loads[0]
    seen = []

    def run_chunk(new_req, lo, hi, fresh=False):
        seen.append((hi - lo, lane.runner.full_tier_mode, lane.runner.graph_tier))
        lane.main_load = loads[min(len(seen), len(loads) - 1)]

    lane.runner = SimpleNamespace(
        host_history=None,
        state_block_size=1072,
        graph_sizes=frozenset(full_tier_chunk_sizes(8192, lane.chunk_limit, 1072)),
        full_tier_mode=None,
        run_chunk=run_chunk,
        enter_job=lambda job_id, hot_ids, job=None: None,
        end_job=lambda job_id: None,
        hold_encoder_outputs=lambda job: None,
        load_encoder_outputs=lambda job_id, hi: None,
        save_encoder_outputs=lambda job_id: None,
        free_encoder_outputs=lambda job_id, before=None: None,
        _remove_request=lambda req_id: True,
    )
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(ps, "get_tp_group", lambda: SimpleNamespace(world_size=1))
    job = LaneJob(
        job_id=0,
        new_req=SimpleNamespace(req_id="L", num_computed_tokens=0),
        end=1072 * (29 if shared else 17),
    )
    for _ in lane._run_job(job):
        pass
    if shared:
        assert seen == [
            (7504, PW, 0),
            (7504, None, 0),
            (7504, PW, 2),
            (7504, PW, 0),
            (1072, None, 0),
        ]
    else:
        assert seen == [
            (7504, PW, 0),
            (2144, None, 0),
            (7504, PW, 0),
            (1072, PW, 0),
        ]


@pytest.mark.parametrize(
    "replay_peak_mib, overlap_mib, ready",
    [(1000, 0, True), (1100, 0, False), (1000, 13, False)],
)
def test_startup_warms_up_then_captures_into_its_own_pool(
    monkeypatch, replay_peak_mib, overlap_mib, ready
):
    # Eager warm-ups of every size to capture (prefill semantics, the SP
    # view), the restricted tier's, then freeze, then the captures, largest
    # first, into the lane's pool, then a first replay of each; kept counts
    # what the device lost, the peak includes the first replays'.
    monkeypatch.setattr(torch.accelerator, "get_memory_info", lambda d: (1 << 40, 0))
    monkeypatch.setattr(torch.accelerator, "memory_reserved", lambda d: 0)
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda d: 0)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(prefill, "_any_rank", lambda flag, config: flag)
    monkeypatch.setattr(prefill, "_max_rank", lambda value, config: value)
    used = iter([1000 * MiB, 1300 * MiB])
    monkeypatch.setattr(prefill, "_device_used", lambda d: next(used))
    events: list = []

    def own_pool(config):
        events.append(("pool", config))
        return 3

    monkeypatch.setattr(prefill, "_use_own_graph_pool", own_pool)
    stream = _Stream()
    lane = object.__new__(PrefillLane)
    lane.tiers = [
        SimpleNamespace(sms=80, total_sms=80, stream=stream),
        SimpleNamespace(sms=48, total_sms=80, stream=stream),
    ]
    lane._comm_timer = None
    lane.main = SimpleNamespace(
        device=torch.device("cpu"),
        host_history=None,
        vllm_config=SimpleNamespace(
            prefill_lane_config=SimpleNamespace(enabled_by_default=True)
        ),
    )
    lane.post_kv_reserve = 512
    lane.graphs_mib = 0
    lane.prebuilt_bytes = 0
    lane.tiers_ran_before_kv = False
    lane.activation_peak = 800 * MiB
    lane._encoder_overlap = overlap_mib * MiB
    lane.main_headroom = 0
    lane.hang_timeout_s = 0
    lane.comm_timing = False
    lane.chunk_limit = lane.full_chunk_limit = 8192
    lane._post_kv_placeholder = torch.empty(1)
    lane.scope = SimpleNamespace(
        stream=stream,
        reserved_bytes=lambda: 0,
        freeze=lambda: events.append("freeze"),
    )
    lane.workspace = SimpleNamespace(lock=lambda: events.append("lock"))
    runner = SimpleNamespace(
        state_block_size=1072,
        graph_sizes=frozenset([1072, 2144, 3216]),
        graph_compilation="lane config",
        full_tier_mode=None,
        init_kv_cache_from_main=lambda n: None,
    )

    def warmup(num_tokens, profile):
        events.append(("eager", num_tokens, runner.full_tier_mode))
        return 900 * MiB

    runner.warmup = warmup

    def chunk(num_tokens, profile):
        events.append(("chunk", num_tokens, runner.full_tier_mode))
        return 900 * MiB

    runner._warmup_chunk = chunk
    graph_runs: set[int] = set()

    def run_graphs(num_tokens):
        replay = num_tokens in graph_runs
        graph_runs.add(num_tokens)
        events.append(("replay" if replay else "capture", num_tokens))
        return replay_peak_mib * MiB if replay and num_tokens == 2144 else 0

    runner.run_graphs = run_graphs
    lane.runner = runner
    lane.runtime = SimpleNamespace(call=lambda fn: fn(), serve=lambda: None)
    shut = []
    lane.shutdown = lambda: shut.append(True)
    # 300 kept + (replay peak + held outputs - 800 profiled) against 512 MiB.
    assert lane.finish_setup() is ready
    assert shut == ([] if ready else [True])
    restricted = [("chunk", 1072 * k, None) for k in range(1, 8)]
    assert events == [
        ("eager", 8192, NONE),
        ("chunk", 1072, NONE),
        ("chunk", 2144, NONE),
        ("chunk", 3216, NONE),
        ("eager", 8192, None),
        *restricted,
        "freeze",
        "lock",
        ("pool", "lane config"),
        ("capture", 3216),
        ("capture", 2144),
        ("capture", 1072),
        ("replay", 1072),
        ("replay", 2144),
        ("replay", 3216),
    ]
    assert runner.full_tier_mode is None


def test_lane_graphs_get_their_own_pool(monkeypatch):
    from vllm.compilation.cuda_graph import CUDAGraphWrapper
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "graph_pool_handle", lambda: "lane pool")
    lane_config, main_config = object(), object()
    wrappers = []
    for config in (lane_config, lane_config, main_config):
        wrapper = object.__new__(CUDAGraphWrapper)
        wrapper.compilation_config = config
        wrapper.graph_pool = "global pool"
        CUDAGraphWrapper._all_instances.add(wrapper)
        wrappers.append(wrapper)
    assert prefill._use_own_graph_pool(lane_config) == 2
    assert [w.graph_pool for w in wrappers] == ["lane pool", "lane pool", "global pool"]


@pytest.mark.parametrize("sizes", [(), (2144, 1072)])
def test_lane_view_built_with_the_graph_sizes(monkeypatch, sizes):
    calls: list[tuple] = []

    def prepare(*args):
        calls.append(args)
        return "lane config"

    runner = object.__new__(PrefillLaneRunner)
    runner.main = SimpleNamespace(
        model=SimpleNamespace(prepare_hc_sp_lane_model=prepare),
        _hc_sp_enabled=True,
        _ple_offload_connector=None,
    )
    runner.graph_sizes = frozenset(sizes)
    runner.speculator = None
    runner.vllm_config = runner.encoder_cache = None
    runner.device = torch.device("cpu")
    monkeypatch.setattr(prefill, "init_model_state", lambda *a: SimpleNamespace())
    runner.load_model()
    assert calls == [(sorted(sizes),)]
    assert runner.graph_compilation == "lane config"


def test_lane_shutdown_frees_its_graphs(monkeypatch):
    # A lane that captured and then stops (e.g. over its reserve) clears the
    # graphs of its view's wrappers once its thread has exited; the main
    # path's stay.
    import threading

    from vllm.compilation.cuda_graph import CUDAGraphWrapper

    monkeypatch.setattr(ps, "abort_tp_lane_collectives", lambda: None)
    order: list = []
    lane_config, main_config = object(), object()
    wrappers = []
    for i, config in enumerate((lane_config, lane_config, main_config)):
        wrapper = object.__new__(CUDAGraphWrapper)
        wrapper.compilation_config = config
        wrapper.clear_graphs = functools.partial(order.append, ("clear", i))
        CUDAGraphWrapper._all_instances.add(wrapper)
        wrappers.append(wrapper)
    lane = object.__new__(PrefillLane)
    lane.tiers = []
    lane.runtime = SimpleNamespace(shutdown=lambda stop_jobs: order.append("join"))
    lane._watchdog_stop = threading.Event()
    lane._switch_interval_before = None
    lane.runner = SimpleNamespace(
        host_history=None, _hc_sp_enabled=False, graph_compilation=lane_config
    )
    lane.scope = SimpleNamespace(state=SimpleNamespace(clear=lambda: None))

    class Pool:
        def __del__(self):
            order.append("release")

    lane.shared_pool = Pool()
    lane.shutdown()
    assert order[0] == "join"
    assert sorted(order[1:-1]) == [("clear", 0), ("clear", 1)]
    assert order[-1] == "release"


def test_restricted_capture_warms_then_captures_largest_first(monkeypatch):
    from vllm.utils import mem_utils
    from vllm.v1.lane import graph_pool

    events: list[object] = []
    lane = object.__new__(PrefillLane)
    lane.tiers = [SimpleNamespace(sms=n, stream=_Stream()) for n in (80, 56, 48)]
    lane.restricted_graph_sizes = (4896, 6528)
    lane.graph_tiers = (2,)
    lane.graph_seed_bytes = 40 * MiB
    limit = "max_split_size_mb:512"
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", limit)
    monkeypatch.setattr(mem_utils.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(torch._C, "_accelerator_setAllocatorSettings", events.append)

    def seed(streams, size):
        events.append("seed")
        return SimpleNamespace(id=(1, 2))

    def warm(n, profile):
        events.append(("warm", n))
        return 10

    def run_graphs(n):
        events.append((lane.runner.graph_tier, n))
        return 20

    lane.runner = SimpleNamespace(
        graph_tier=0,
        graph_compilation=object(),
        graph_sizes=frozenset(lane.restricted_graph_sizes),
        _warmup_chunk=warm,
        run_graphs=run_graphs,
    )
    monkeypatch.setattr(graph_pool, "shared_graph_pool", seed)
    monkeypatch.setattr(prefill, "_use_own_graph_pool", lambda config, pool: 3)
    monkeypatch.setattr(ps, "set_tp_lane_concurrent", events.append)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    assert lane._capture_graphs() == 20
    assert lane.runner.graph_tier == 0
    assert events == [
        "",
        "seed",
        (0, 6528),
        (0, 4896),
        limit,
        (0, 4896),
        (0, 6528),
        False,
        ("warm", 4896),
        ("warm", 6528),
        "",
        (2, 6528),
        (2, 4896),
        limit,
        (2, 4896),
        (2, 6528),
        True,
    ]

    def fail_capture(n):
        raise RuntimeError("capture failed")

    lane.runner.run_graphs = fail_capture
    with pytest.raises(RuntimeError, match="capture failed"):
        lane._capture_restricted(2)
    assert events[-3:] == ["", limit, True]
    assert lane.runner.graph_tier == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_shared_graph_pool_aliases_only_lane_scratch():
    from vllm.v1.lane import graph_pool, partition

    device = torch.device("cuda", torch.accelerator.current_device_index())
    ok, reason = partition.partition_status(
        torch.cuda.get_device_capability(device), partition.driver_version()
    )
    if not ok:
        pytest.skip(reason)
    full = partition.full_partition(device, 0).stream
    part = partition.create_partition(device, 48).stream
    size = 40 * MiB
    pool = graph_pool.shared_graph_pool([full, part], size)
    with torch.cuda.use_mem_pool(pool):
        with torch.cuda.stream(full):
            a = torch.full((size,), 3, device=device, dtype=torch.uint8)
        full.synchronize()
        with torch.cuda.stream(part):
            b = torch.empty_like(a)
            assert a.data_ptr() != b.data_ptr()
            assert b[0].item() == b[-1].item() == 3
            b.fill_(4)
        part.synchronize()
        assert a[0].item() == a[-1].item() == 4
        del a, b
