# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MRV2 warmup must match the scheduler's KV block reservation."""

import os
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from tests.utils import set_lazy_env
from vllm.config.speculative import SpeculativeConfig
from vllm.config.vllm import VllmConfig
from vllm.triton_utils import HAS_TRITON
from vllm.utils.math_utils import cdiv, next_power_of_2
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    FullAttentionSpec,
    MambaSpec,
    MLAAttentionSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.kv_offload.host.device.history import HostHistoryShape
from vllm.v1.kv_offload.host.device.planning import history_groups
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
    PREPARE_DFLASH_INPUTS_TILE_CAP,
    DFlashSpeculator,
)
from vllm.v1.worker.gpu.spec_decode.dflash2.sparse_rejection import _TARGET_TOP_K
from vllm.v1.worker.gpu.warmup import (
    _dflash_warmup_profiles,
    _host_kv_warmup_profiles,
    _kernel_prefill_warmup_token_counts,
    _reserved_block_count,
    warmup_kernels,
)

BLOCK_SIZE = 16
MAX_MODEL_LEN = 1024
NUM_SPEC_TOKENS = 7


def test_kernel_prefill_warmup_profiles_are_capability_advertised() -> None:
    runner = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=128),
        max_model_len=64,
        compilation_config=SimpleNamespace(
            static_forward_context={
                "plain": object(),
                "qsa_0": SimpleNamespace(
                    kernel_warmup_prefill_token_counts=(33, 257, True, -1)
                ),
                "qsa_1": SimpleNamespace(kernel_warmup_prefill_token_counts=(33,)),
            }
        ),
    )

    assert _kernel_prefill_warmup_token_counts(runner, 6) == (6, 33)


def test_kernel_prefill_warmup_runs_default_batch_and_extra_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector_states: list[bool] = []
    attention_spec = _full_attention_spec()
    runner = SimpleNamespace(
        dcp_size=1,
        num_speculative_steps=4,
        scheduler_config=SimpleNamespace(
            max_num_seqs=4,
            max_num_batched_tokens=128,
        ),
        profile_num_tokens=128,
        max_model_len=64,
        compilation_config=SimpleNamespace(
            static_forward_context={
                "profile": SimpleNamespace(kernel_warmup_prefill_token_counts=(33,))
            }
        ),
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(kv_cache_spec=attention_spec)],
            num_blocks=64,
        ),
        vllm_config=SimpleNamespace(num_lookahead_tokens=4),
        model_state=SimpleNamespace(max_encoder_len=0),
        is_encoder_only=False,
        is_pooling_model=False,
        is_last_pp_rank=True,
        model_config=SimpleNamespace(get_vocab_size=lambda: 64),
        kv_connector=SimpleNamespace(
            set_disabled=lambda disabled: connector_states.append(disabled)
        ),
    )
    executions: list[Any] = []
    samples: list[Any] = []
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)

    warmup_kernels(runner, executions.append, samples.append)

    assert [output.total_num_scheduled_tokens for output in executions] == [
        24,
        20,
        0,
        33,
        5,
        0,
        # Mixed decode-prefill profile: 12 + 6 prefill (6 of 12 chunked),
        # then 5 decode + 6 prefill.
        18,
        11,
        0,
    ]
    assert [o.num_spec_tokens_to_schedule for o in executions] == [4, 4, 0] * 3
    assert connector_states == [True, False]
    assert len(samples) == 6


def _speculative_config(method: str) -> SpeculativeConfig:
    config = object.__new__(SpeculativeConfig)
    object.__setattr__(config, "method", method)
    object.__setattr__(config, "num_speculative_tokens", NUM_SPEC_TOKENS)
    object.__setattr__(config, "ddtree_disable_tree_verify", False)
    object.__setattr__(config, "ddtree_budget", 24)
    return config


class _Config:
    speculative_config: SpeculativeConfig | None = None
    diffusion_config = None
    num_speculative_tokens = VllmConfig.num_speculative_tokens
    num_lookahead_tokens = VllmConfig.num_lookahead_tokens


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("dflash", NUM_SPEC_TOKENS + 1),
        ("dflash_ddtree", 25),
        ("eagle3", NUM_SPEC_TOKENS),
        ("mtp", NUM_SPEC_TOKENS),
        ("dspark", NUM_SPEC_TOKENS),
        ("draft_model", NUM_SPEC_TOKENS),
        ("ngram", 0),
    ],
)
def test_num_lookahead_tokens_per_method(method: str, expected: int) -> None:
    config = _Config()
    config.speculative_config = _speculative_config(method)

    assert config.num_lookahead_tokens == expected


def test_num_lookahead_tokens_without_speculation() -> None:
    assert _Config().num_lookahead_tokens == 0


def _full_attention_spec() -> FullAttentionSpec:
    return FullAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float16,
    )


@pytest.mark.parametrize(("dcp_size", "sharded_prefill"), [(1, 8), (2, 4)])
def test_long_warmup_reserves_global_dcp_blocks(
    monkeypatch: pytest.MonkeyPatch, dcp_size: int, sharded_prefill: int
) -> None:
    groups = []
    for sharded in (True, False):
        spec = FullAttentionSpec(
            block_size=1024,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float16,
            dcp_sharded=sharded,
        )
        group_spec = UniformTypeKVCacheSpecs.from_specs({"attention": spec}, dcp_size)
        assert group_spec is not None
        groups.append(SimpleNamespace(kv_cache_spec=group_spec))
    runner = SimpleNamespace(
        dcp_size=dcp_size,
        num_speculative_steps=0,
        hc_sp_min_tokens=1,
        scheduler_config=SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=8192),
        profile_num_tokens=8192,
        max_model_len=16384,
        compilation_config=SimpleNamespace(static_forward_context={}),
        kv_cache_config=SimpleNamespace(kv_cache_groups=groups, num_blocks=32),
        vllm_config=SimpleNamespace(num_lookahead_tokens=0),
        model_state=SimpleNamespace(),
        is_encoder_only=False,
        is_pooling_model=False,
        is_last_pp_rank=False,
        kv_connector=SimpleNamespace(set_disabled=lambda disabled: None),
    )
    executions: list[Any] = []
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    warmup_kernels(runner, executions.append, lambda *_: None)

    prefill, decode, _ = executions[-3:]
    assert prefill.total_num_scheduled_tokens == 8192
    assert decode.scheduled_cached_reqs.num_computed_tokens == [8192]
    assert decode.total_num_scheduled_tokens == 1
    assert [len(ids) for ids in prefill.scheduled_new_reqs[0].block_ids] == [
        sharded_prefill,
        8,
    ]
    assert tuple(map(len, decode.scheduled_cached_reqs.new_block_ids[0])) == (1, 1)


def test_reserved_block_count_production_page_geometry() -> None:
    # 1600-token global page at DCP2: main KV shards over DCP (800 rows per
    # rank), the index group shards over the TP4 group (400 rows per rank).
    # Production puts both in one mixed-type group, main first.
    main = FullAttentionSpec(
        block_size=800, num_kv_heads=1, head_size=1, dtype=torch.float16
    )
    index = MLAAttentionSpec(
        block_size=400,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float16,
        shard_world=4,
    )
    group = UniformTypeKVCacheSpecs.from_specs({"main": main, "index": index}, 2)
    assert group is not None
    assert group.global_block_size(2) == 1600
    assert (
        _reserved_block_count(
            8192,
            group,
            dcp_size=2,
            num_lookahead_tokens=0,
            max_model_len=16384,
            max_encoder_len=0,
        )
        == 6
    )
    # The per-rank block size of the main member would reserve 11 blocks.
    assert cdiv(8192, main.block_size) == 11


def _mamba_spec(mode: str) -> MambaSpec:
    return MambaSpec(
        block_size=BLOCK_SIZE,
        shapes=((1,),),
        dtypes=(torch.float16,),
        mamba_cache_mode=mode,
        num_speculative_blocks=NUM_SPEC_TOKENS,
    )


def _circular_spec() -> CircularBufferSpec:
    return CircularBufferSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float16,
    )


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        (_full_attention_spec(), 2),
        (_circular_spec(), 1),
        (
            UniformTypeKVCacheSpecs(
                block_size=4, kv_cache_specs={"compressor_state": _circular_spec()}
            ),
            1,
        ),
        (_mamba_spec("align"), 8),
        (_mamba_spec("none"), 9),
        (_mamba_spec("all"), 9),
    ],
)
def test_reserved_block_count_matches_speculative_tail(spec, expected) -> None:
    # 14 scheduled tokens plus DFlash's eight lookahead positions crosses the
    # second attention block. Align-mode Mamba excludes lookahead from its
    # token range but always retains seven speculative state blocks.
    assert (
        _reserved_block_count(
            14,
            spec,
            dcp_size=1,
            num_lookahead_tokens=NUM_SPEC_TOKENS + 1,
            max_model_len=MAX_MODEL_LEN,
            max_encoder_len=0,
        )
        == expected
    )


def test_warmup_numbers_block_ids_per_block_space(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Long-context mode: the state and history spaces number their blocks
    independently, so warmup must keep each group's IDs inside its space and
    size the batch by the tighter space."""
    from vllm.v1.kv_cache_interface import KVBlockSegments

    attention_spec = _full_attention_spec()
    mamba_spec = _mamba_spec("align")
    # Space 0 (state) holds 2 requests' worst-case states, space 1 is roomy.
    # A decode step of the default 6-token prompt with 4 speculative tokens.
    per_request_states = _reserved_block_count(
        6 + 1 + 4,
        mamba_spec,
        dcp_size=1,
        num_lookahead_tokens=4,
        max_model_len=64,
        max_encoder_len=0,
    )
    segments = KVBlockSegments(
        names=("state", "history"),
        num_blocks=(2 * per_request_states + 1, 64),
        group_segments=(1, 0),
        primary=1,
    )
    runner = SimpleNamespace(
        dcp_size=1,
        num_speculative_steps=4,
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=128),
        profile_num_tokens=128,
        max_model_len=64,
        compilation_config=SimpleNamespace(static_forward_context={}),
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(kv_cache_spec=attention_spec),
                SimpleNamespace(kv_cache_spec=mamba_spec),
            ],
            num_blocks=64,
            block_segments=segments,
        ),
        vllm_config=SimpleNamespace(num_lookahead_tokens=4),
        model_state=SimpleNamespace(max_encoder_len=0),
        is_encoder_only=False,
        is_pooling_model=False,
        is_last_pp_rank=True,
        model_config=SimpleNamespace(get_vocab_size=lambda: 64),
        kv_connector=SimpleNamespace(set_disabled=lambda disabled: None),
    )
    executions: list[Any] = []
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    warmup_kernels(runner, executions.append, lambda _: None)

    prefill = executions[0]
    assert len(prefill.scheduled_new_reqs) == 2  # limited by the state space
    ids: list[list[int]] = [[], []]
    for req in prefill.scheduled_new_reqs:
        for group_id, block_ids in enumerate(req.block_ids):
            ids[group_id].extend(block_ids)
    decode = executions[1].scheduled_cached_reqs
    for new in decode.new_block_ids:
        for group_id, block_ids in enumerate(new or ()):
            ids[group_id].extend(block_ids)
    for group_id, space in enumerate(segments.group_segments):
        assert ids[group_id]
        assert len(set(ids[group_id])) == len(ids[group_id])
        assert (
            min(ids[group_id]) > 0 and max(ids[group_id]) < (segments.num_blocks[space])
        )
    # Both spaces start at block 1: the IDs overlap across groups.
    assert set(ids[0]) & set(ids[1])


def _host_kv_shape(slots_per_block: int) -> HostHistoryShape:
    return HostHistoryShape(
        num_blocks=64,
        kernel_blocks_per_block=1,
        kernel_block_tokens=8,
        num_layers=1,
        kv_heads=1,
        head_dim=8,
        dtype=torch.float16,
        hot_slots=256,
        max_requests=4,
        selection_width=8,
        max_write_rows=256,
        dcp_world_size=2,
        interleave=1,
        decode_rows=5,
        slots_per_block=slots_per_block,
        staged_writethrough=True,
        prefill_gather="union",
    )


@pytest.mark.parametrize("gather", ["passes", "union"])
def test_host_kv_lane_chunk_matches_main_plan(gather: str) -> None:
    from vllm.v1.kv_offload.host.device.history import UnionStepInfo
    from vllm.v1.kv_offload.host.page_table import HostKVStep
    from vllm.v1.lane.prefill import PrefillLaneRunner
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    # Rank-local length 81, hence 21 groups. The lane has only 32 slots.
    shape = replace(_host_kv_shape(8), prefill_gather=gather, read_rows=8)
    store = SimpleNamespace(shape=shape, available_slots=32, set_step_plan=Mock())
    runner = SimpleNamespace(host_history=store)
    batch = SimpleNamespace(
        req_ids=["r"],
        num_tokens=17,
        num_scheduled_tokens=np.array([17]),
        num_computed_tokens_np=np.array([145]),
    )
    step = HostKVStep(1, [], [], hot_slots=32, requests={"r": (17, 21, 1)})
    output = SimpleNamespace(host_kv=step)
    GPUModelRunner._set_host_kv_plan(runner, output, batch)  # type: ignore[arg-type]
    if gather == "union":
        store.set_step_plan.assert_called_once_with(
            32, None, UnionStepInfo(32, (17,), (21,), (False,))
        )
    else:
        store.set_step_plan.assert_called_once_with(32, [(0, 8), (8, 16), (16, 17)])
    expected = store.set_step_plan.call_args
    store.set_step_plan.reset_mock()
    PrefillLaneRunner._set_host_kv_plan(runner, output, batch)  # type: ignore[arg-type]
    assert store.set_step_plan.call_args == expected
    assert output.host_kv is step


def _host_kv_runner(
    slots_per_block: int = 8, max_captured_tokens: int = 64
) -> tuple[Any, list[Any]]:
    """Warmup runner fixture for long-context host KV mode."""
    attention_spec = _full_attention_spec()
    store = SimpleNamespace(
        shape=_host_kv_shape(slots_per_block),
        host=torch.zeros(64, 4),
        hot_metrics=None,
    )
    runner = SimpleNamespace(
        dcp_size=1,
        num_speculative_steps=4,
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=256),
        profile_num_tokens=256,
        max_model_len=256,
        compilation_config=SimpleNamespace(
            static_forward_context={
                "qsa_0": SimpleNamespace(kernel_warmup_prefill_token_counts=(33,))
            }
        ),
        cudagraph_manager=SimpleNamespace(max_captured_tokens=max_captured_tokens),
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(kv_cache_spec=attention_spec, layer_names=["qsa.0"])
            ],
            num_blocks=64,
            block_segments=None,
            host_kv_layers=["qsa.0"],
        ),
        vllm_config=SimpleNamespace(num_lookahead_tokens=0, speculative_config=None),
        model_state=SimpleNamespace(max_encoder_len=0),
        is_encoder_only=False,
        is_pooling_model=False,
        is_last_pp_rank=True,
        model_config=SimpleNamespace(get_vocab_size=lambda: 64),
        kv_connector=SimpleNamespace(set_disabled=lambda disabled: None),
        host_history=store,
    )
    return runner, []


def test_host_kv_warmup_profiles_start_at_first_eager_size() -> None:
    runner, _ = _host_kv_runner()
    # First size dispatch() cannot route to a captured graph (64), above
    # the advertised profile 33.
    assert _host_kv_warmup_profiles(runner, (6, 33)) == [(65, 1), (65, 2)]
    assert _host_kv_warmup_profiles(runner, (6, 33, 128)) == [(65, 1), (65, 2)]
    assert _host_kv_warmup_profiles(runner, (6, 33, 65)) == [(65, 1), (65, 2)]
    runner, _ = _host_kv_runner(max_captured_tokens=256)
    assert _host_kv_warmup_profiles(runner, (6, 33)) == []


def test_host_kv_warmup_runs_host_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every warmup iteration carries scheduler-side host KV metadata, so the
    step-head role kernels, the union plan and the staged write plan run
    before serving; eager profiles cover both staged write plan kinds."""
    runner, executions_holder = _host_kv_runner()
    executions = executions_holder

    def execute(output: Any) -> None:
        executions.append(output)

    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    warmup_kernels(runner, execute, lambda _: None)

    # 4 x 6 prefill, 4 x 5 decode, cleanup, 33/1, 65/1 eager, 65/2 eager.
    assert [o.total_num_scheduled_tokens for o in executions] == [
        24,
        20,
        0,
        33,
        5,
        0,
        65,
        5,
        0,
        130,
        10,
        0,
        18,
        11,
        0,
    ]
    assert [o.num_spec_tokens_to_schedule for o in executions] == [4, 4, 0] * 5

    shape = runner.host_history.shape
    prefill = executions[6]  # eager single-request prefill
    step = prefill.host_kv
    req_ids = list(prefill.num_scheduled_tokens)
    assert len(req_ids) == 1
    rows, groups, kind = step.requests[req_ids[0]]
    assert (rows, kind) == (65, 1)
    assert groups == history_groups(
        65, shape.dcp_world_size, shape.interleave, shape.group_tokens
    )
    claim = list(prefill.scheduled_new_reqs[0].block_ids[0])
    assert step.claim == claim
    assert step.bindings == [(hid, hid) for hid in claim]
    assert prefill.new_block_ids_to_zero == claim

    decode = executions[7]
    decode_step = decode.host_kv
    for req_id in decode.num_scheduled_tokens:
        rows, groups, kind = decode_step.requests[req_id]
        assert (rows, kind) == (5, 0)
        assert groups == history_groups(
            70, shape.dcp_world_size, shape.interleave, shape.group_tokens
        )

    cleanup = executions[8]
    assert sorted(cleanup.host_kv.donate) == sorted(claim)
    assert cleanup.host_kv.requests == {}

    # The eager multi-request profile cannot use the single-request runs
    # plan: its step still claims and binds its history blocks.
    multi = executions[9]
    assert multi.host_kv.claim
    assert len(multi.host_kv.requests) == 2

    # Serving must still perform its own first-step reset.
    assert runner._host_history_live is False


def test_host_h4_warmup_covers_small_and_large_decode(monkeypatch) -> None:
    runner, executions = _host_kv_runner(max_captured_tokens=256)
    runner.scheduler_config.max_num_seqs = 17
    runner.num_speculative_steps = 3
    layer = runner.compilation_config.static_forward_context["qsa_0"]
    layer.kernel_warmup_prefill_token_counts = ()
    layer.sm70_qsa_host_history = True
    layer.host_history = runner.host_history
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)

    warmup_kernels(runner, executions.append, lambda _: None)

    assert [o.total_num_scheduled_tokens for o in executions] == [
        85,
        68,
        0,
        5,
        4,
        0,
        15,
        9,
        0,
    ]


def test_mtp_int8_host_kv_warmup_adds_divisible_prefill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.kv_offload.host.device import history_kernels
    from vllm.v1.kv_offload.host.device.history import HostHistoryStore
    from vllm.v1.kv_offload.host.device.staged_write import prefill_slots
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    # The store runs real Triton kernels: on CPU only under the interpreter,
    # otherwise on an SM70 device, which has the native INT8 encode kernel.
    # vLLM turns Triton off on a host without a GPU driver unless
    # CUDA_VISIBLE_DEVICES is set (even to empty).
    if not HAS_TRITON:
        pytest.skip("Host KV history kernels need Triton, which vLLM disabled here")
    if os.environ.get("TRITON_INTERPRET") == "1":
        device = torch.device("cpu")
        # Interpreted kernels finish before they return; nothing to wait for.
        monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    elif torch.cuda.is_available() and torch.cuda.get_device_capability() == (7, 0):
        device = torch.device("cuda")
    else:
        pytest.skip("Host KV history kernels need SM70 or TRITON_INTERPRET=1")
    runner, executions = _host_kv_runner(slots_per_block=0)
    runner.num_speculative_steps = 5
    runner.vllm_config.speculative_config = SimpleNamespace(method="mtp")
    shape = replace(
        runner.host_history.shape,
        dtype=torch.int8,
        head_dim=256,
        hot_slots=1024,
        layout_cache_dtype="int8",
    )
    store = HostHistoryStore(shape, ["qsa.0"], device=device)
    runner.host_history = store
    runner._host_write_group = 0
    tables = {0: list(range(1, 17))}
    runner.block_tables = SimpleNamespace(
        cpu_mirrors=[tables], group_cp=lambda _: (2, 0), cp_interleave=1
    )
    store.bind_pages([(i, i) for i in range(1, 17)])
    calls: list[int] = []
    kernel = history_kernels.write_slots_vector

    class VectorKernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                calls.append(args[9])
                return kernel[grid](*args, **kwargs)

            return launch

    monkeypatch.setattr(history_kernels, "write_slots_vector", VectorKernel())

    def execute(output: Any) -> None:
        executions.append(output)
        if output.scheduled_new_reqs and output.total_num_scheduled_tokens == 80:
            batch = SimpleNamespace(
                idx_mapping_np=np.array([0]),
                num_scheduled_tokens=np.array([80]),
                num_computed_prefill_tokens_np=np.array([0]),
                is_prefilling_np=np.array([True]),
                num_tokens_after_padding=80,
            )
            GPUModelRunner._set_host_write_plan(runner, batch, CUDAGraphMode.NONE)
            slots = torch.tensor(
                prefill_slots(tables, [0], [80], [0], [True], 80, 8, 2, 0, 1),
                dtype=torch.int64,
                device=device,
            )
            key = torch.ones((80, 1, 256), dtype=torch.float16, device=device)
            scale = torch.ones(1, device=device)
            store.layers[0].write(key, key, slots, "int8", scale, scale)

    try:
        warmup_kernels(runner, execute, lambda _: None)
        assert calls == [80]
        assert executions[-3].host_kv is not None
    finally:
        store.close()


def test_mtp_grouped_gdn_warmup_uses_sequence_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.model_states import mamba_hybrid

    state = object.__new__(mamba_hybrid.MambaHybridModelState)
    state._use_dflash2_fused_gdn_metadata = False
    state._use_mtp4_fused_gdn_metadata = True
    state._use_dflash2_grouped_smallq_metadata = False
    state._align_mode = True
    state.device = torch.device("cpu")
    state.num_accepted_tokens_gpu = torch.ones(4, dtype=torch.int32)
    state.vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            num_speculative_tokens=5, num_speculative_state_tokens=lambda: 5
        )
    )
    state._get_dflash2_gdn_builders = lambda groups: groups
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        mamba_hybrid,
        "prepare_dflash2_gdn_group_metadata",
        lambda **kw: calls.append(kw),
    )
    set_lazy_env(monkeypatch, "VLLM_SM70_AUX_KERNEL_WARMUP", "1")
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.model_runner.current_platform.is_device_capability",
        lambda _: True,
    )
    runner = SimpleNamespace(
        model_state=state,
        cudagraph_manager=SimpleNamespace(
            cudagraph_mode=SimpleNamespace(has_full_cudagraphs=lambda: True)
        ),
        block_tables=SimpleNamespace(
            get_dummy_block_tables=lambda _: (torch.zeros(1),)
        ),
        attn_groups=[],
    )

    GPUModelRunner._warmup_dflash2_grouped_metadata(runner)

    assert len(calls) == 1
    call = calls[0]
    assert call["enable_mtp4"] is True
    assert call["num_actual_tokens"] == 6
    assert call["common_gdn_metadata"].num_spec_decode_tokens == 6
    assert call["state_start_indices"] is None
    assert call["req_index_mapping"] is None
    assert call["seq_lens"].tolist() == [6]
    assert call["seq_lens"].dtype == torch.int32


def test_host_kv_warmup_static_pool_has_no_roles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, executions = _host_kv_runner(slots_per_block=0)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    warmup_kernels(runner, executions.append, lambda _: None)

    prefill = next(
        o for o in executions if o.host_kv is not None and o.scheduled_new_reqs
    )
    assert prefill.host_kv.claim == []
    assert prefill.host_kv.bindings  # pages are still bound for staged writes
    cleanup = next(o for o in executions if o.total_num_scheduled_tokens == 0)
    assert cleanup.host_kv is None


def test_warmup_without_host_kv_attaches_no_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attention_spec = _full_attention_spec()
    runner = SimpleNamespace(
        dcp_size=1,
        num_speculative_steps=4,
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=128),
        profile_num_tokens=128,
        max_model_len=64,
        compilation_config=SimpleNamespace(static_forward_context={}),
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(kv_cache_spec=attention_spec, layer_names=[])
            ],
            num_blocks=64,
            block_segments=None,
            host_kv_layers=[],
        ),
        vllm_config=SimpleNamespace(num_lookahead_tokens=4),
        model_state=SimpleNamespace(max_encoder_len=0),
        is_encoder_only=False,
        is_pooling_model=False,
        is_last_pp_rank=True,
        model_config=SimpleNamespace(get_vocab_size=lambda: 64),
        kv_connector=SimpleNamespace(set_disabled=lambda disabled: None),
    )
    executions: list[Any] = []
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    warmup_kernels(runner, executions.append, lambda _: None)

    assert all(output.host_kv is None for output in executions)
    assert all(output.new_block_ids_to_zero is None for output in executions)


def _dflash_speculator(num_query_per_req: int) -> DFlashSpeculator:
    # Bypass the GPU-heavy __init__; warmup only reads the draft width.
    speculator = object.__new__(DFlashSpeculator)
    speculator.num_query_per_req = num_query_per_req
    return speculator


def _dflash_runner(
    num_query_per_req: int = 8,
    max_num_batched_tokens: int = 256,
    sm70_greedy_verify: bool = False,
) -> Any:
    attention_spec = _full_attention_spec()
    return SimpleNamespace(
        dcp_size=1,
        num_speculative_steps=num_query_per_req - 1,
        speculator=_dflash_speculator(num_query_per_req),
        scheduler_config=SimpleNamespace(
            max_num_seqs=4,
            max_num_batched_tokens=max_num_batched_tokens,
        ),
        profile_num_tokens=max_num_batched_tokens,
        max_model_len=256,
        compilation_config=SimpleNamespace(static_forward_context={}),
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(kv_cache_spec=attention_spec)],
            num_blocks=256,
        ),
        vllm_config=SimpleNamespace(
            num_lookahead_tokens=num_query_per_req,
            kernel_config=SimpleNamespace(sm70_greedy_verify=sm70_greedy_verify),
        ),
        model_state=SimpleNamespace(max_encoder_len=0),
        is_encoder_only=False,
        is_pooling_model=False,
        is_last_pp_rank=True,
        model_config=SimpleNamespace(get_vocab_size=lambda: 64),
        kv_connector=SimpleNamespace(set_disabled=lambda disabled: None),
    )


# default prompt (1 + 7 spec + 1) -> span 17 (tile 32); the capped tile 256
# starts at span 129, i.e. a per-request prefill query of exactly 121 tokens.
_DFLASH_CAPPED_TILE_PROMPT = PREPARE_DFLASH_INPUTS_TILE_CAP // 2 + 1 - 8
_DFLASH_HALF_CAP_TILE_PROMPT = PREPARE_DFLASH_INPUTS_TILE_CAP // 4 + 1 - 8


def test_dflash_warmup_profiles_reach_largest_tile_buckets() -> None:
    runner = _dflash_runner(num_query_per_req=8)
    profiles = _dflash_warmup_profiles(runner, [9, 33, 1 + 7])
    assert profiles == [
        (_DFLASH_HALF_CAP_TILE_PROMPT, 1),
        (_DFLASH_CAPPED_TILE_PROMPT, 1),
    ]
    spans = [prompt + runner.speculator.num_query_per_req for prompt, _ in profiles]
    assert [next_power_of_2(span) for span in spans] == [
        PREPARE_DFLASH_INPUTS_TILE_CAP // 2,
        PREPARE_DFLASH_INPUTS_TILE_CAP,
    ]


def test_dflash_warmup_profile_skipped_when_covered_or_unreachable() -> None:
    # A longer prefill warms the capped bucket only.
    runner = _dflash_runner(num_query_per_req=8)
    assert _dflash_warmup_profiles(runner, [9, 4097]) == [
        (_DFLASH_HALF_CAP_TILE_PROMPT, 1)
    ]
    assert (
        _dflash_warmup_profiles(
            runner, [9, _DFLASH_HALF_CAP_TILE_PROMPT, _DFLASH_CAPPED_TILE_PROMPT]
        )
        == []
    )
    # The token budget can only reach the 128-token tile.
    runner = _dflash_runner(num_query_per_req=8, max_num_batched_tokens=120)
    assert _dflash_warmup_profiles(runner, [9]) == [(_DFLASH_HALF_CAP_TILE_PROMPT, 1)]
    # Not a DFlash speculative config: unchanged behavior.
    plain = _dflash_runner()
    plain.speculator = None
    assert _dflash_warmup_profiles(plain, [9]) == []


def test_warmup_dflash_profiles_compile_largest_tiles_before_serving(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _dflash_runner(num_query_per_req=8)
    executions: list[Any] = []
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)

    warmup_kernels(runner, executions.append, lambda _: None)

    prefill_totals = [
        o.total_num_scheduled_tokens for o in executions if o.scheduled_new_reqs
    ]
    assert prefill_totals == [
        9 * 4,
        _DFLASH_HALF_CAP_TILE_PROMPT,
        _DFLASH_CAPPED_TILE_PROMPT,
        18 + 9,  # Mixed decode-prefill profile.
    ]


def test_warmup_greedy_profile_reaches_sm70_verify_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the SM70 greedy verification switch on, warmup runs one extra
    all-greedy prefill+draft-decode pair: the fast path compiles
    ``_greedy_verify_kernel`` only for a draft-carrying decode whose every
    request is plain greedy without any sampler feature."""
    set_lazy_env(monkeypatch, "VLLM_SM70_GREEDY_VERIFY", "1")
    runner = _dflash_runner(num_query_per_req=8)
    executions: list[Any] = []
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)

    warmup_kernels(runner, executions.append, lambda _: None)

    # Profiles run prefill, then a draft-carrying decode, then cleanup.
    greedy_prefill = executions[-3]
    assert greedy_prefill.scheduled_new_reqs
    for req in greedy_prefill.scheduled_new_reqs:
        params = req.sampling_params
        assert params is not None
        assert params.temperature == 0.0
        assert params.logprobs is None
        assert params.prompt_logprobs is None
        assert params.frequency_penalty == 0.0
        assert params.presence_penalty == 0.0
        assert params.repetition_penalty == 1.0
        assert not params.logit_bias
        assert not params._bad_words_token_ids
    greedy_decode = executions[-2]
    drafts = greedy_decode.scheduled_spec_decode_tokens
    assert drafts and all(len(v) == 7 for v in drafts.values())
    assert set(greedy_decode.num_scheduled_tokens.values()) == {8}
    assert executions[-1].total_num_scheduled_tokens == 0
    # The ordinary profiles keep the all-features sampler-warmup parameters.
    assert executions[0].scheduled_new_reqs[0].sampling_params.logprobs == 5


def test_warmup_skips_greedy_profile_without_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    set_lazy_env(monkeypatch, "VLLM_SM70_GREEDY_VERIFY", None)
    runner = _dflash_runner(num_query_per_req=8)
    executions: list[Any] = []
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)

    warmup_kernels(runner, executions.append, lambda _: None)

    prefill_totals = [
        o.total_num_scheduled_tokens for o in executions if o.scheduled_new_reqs
    ]
    # The default batch and the two input-tile profiles use sampler warmup.
    assert prefill_totals == [
        9 * 4,
        _DFLASH_HALF_CAP_TILE_PROMPT,
        _DFLASH_CAPPED_TILE_PROMPT,
        18 + 9,  # Mixed decode-prefill profile.
    ]
    for output in executions:
        for req in output.scheduled_new_reqs:
            assert req.sampling_params.temperature != 0.0


def _mtp_runner(sm70_sparse_target_sampling: bool | str, method: str = "mtp") -> Any:
    attention_spec = _full_attention_spec()
    return SimpleNamespace(
        dcp_size=1,
        num_speculative_steps=4,
        scheduler_config=SimpleNamespace(
            max_num_seqs=4,
            max_num_batched_tokens=128,
        ),
        profile_num_tokens=128,
        max_model_len=128,
        compilation_config=SimpleNamespace(static_forward_context={}),
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(kv_cache_spec=attention_spec)],
            num_blocks=64,
        ),
        vllm_config=SimpleNamespace(
            num_lookahead_tokens=4,
            speculative_config=SimpleNamespace(method=method),
            kernel_config=SimpleNamespace(
                sm70_greedy_verify=False,
                sm70_sparse_target_sampling=sm70_sparse_target_sampling,
                compact_window=64,
            ),
        ),
        model_state=SimpleNamespace(max_encoder_len=0),
        is_encoder_only=False,
        is_pooling_model=False,
        is_last_pp_rank=True,
        model_config=SimpleNamespace(get_vocab_size=lambda: 64),
        kv_connector=SimpleNamespace(set_disabled=lambda disabled: None),
    )


@pytest.mark.parametrize(("sampling", "window"), [("device_top64", 64), (True, 16)])
def test_warmup_compact_profile_passes_the_device_top64_gate(
    monkeypatch: pytest.MonkeyPatch, sampling: bool | str, window: int
) -> None:
    """With compact sampling on (both values select it), warmup runs one extra
    single-request prefill plus draft-carrying decode with the parameters the
    compact target route gates on, so its Top64 sort and greedy-draft rejection
    kernels compile at startup instead of on the first qualifying request."""
    runner = _mtp_runner(sampling)
    runner.vllm_config.kernel_config.compact_window = window
    executions: list[Any] = []
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)

    warmup_kernels(runner, executions.append, lambda _: None)

    # 4 x 6 tokens of the ordinary profile, then the single-request one.
    prefill, decode = executions[-3], executions[-2]
    assert prefill.scheduled_new_reqs and len(prefill.scheduled_new_reqs) == 1
    assert prefill.total_num_scheduled_tokens == 6
    assert executions[0].total_num_scheduled_tokens == 24

    params = prefill.scheduled_new_reqs[0].sampling_params
    assert params is not None
    # A temperature other than 1 compiles the window temperature kernel.
    assert params.temperature == 0.9
    assert params.top_p == 0.95
    # The route takes a top-k within the window; a narrow window still
    # compiles its kernels at startup.
    assert params.top_k == min(_TARGET_TOP_K, window)
    assert params.min_p == 0.0
    assert params.logprobs is None
    assert params.prompt_logprobs is None
    assert params.logprob_token_ids is None
    assert params.min_tokens == 0
    assert params.frequency_penalty == 0.0
    assert params.presence_penalty == 0.0
    assert params.repetition_penalty == 1.0
    assert not params.logit_bias
    assert not params._bad_words_token_ids

    # The route runs on the following draft-carrying uniform decode step.
    (req_id,) = list(prefill.num_scheduled_tokens)
    assert list(decode.num_scheduled_tokens) == [req_id]
    assert decode.num_spec_tokens_to_schedule == runner.num_speculative_steps
    assert decode.scheduled_spec_decode_tokens == {
        req_id: [0] * runner.num_speculative_steps
    }
    assert decode.num_scheduled_tokens[req_id] == 1 + runner.num_speculative_steps
    # The ordinary profile keeps the all-features sampler-warmup parameters.
    assert executions[0].scheduled_new_reqs[0].sampling_params.logprobs == 5


def test_warmup_compiles_the_reasoning_masks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Warmup requests do not reason, so the dense reasoning EOS mask and the
    compact route's window mask are compiled directly, with the vocabulary
    and the configured window."""
    runner = _mtp_runner("device_top64")
    runner.vocab_size = 64
    reasoning_eos = SimpleNamespace(warmup=Mock(), warmup_window=Mock())
    runner.sampler = SimpleNamespace(reasoning_eos=reasoning_eos)
    runner.rejection_sampler = SimpleNamespace(compact_window=48)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)

    warmup_kernels(runner, lambda _: None, lambda _: None)

    reasoning_eos.warmup.assert_called_once_with(64)
    reasoning_eos.warmup_window.assert_called_once_with(48)


@pytest.mark.parametrize(
    ("sampling", "method"),
    [
        # Switch off.
        (False, "mtp"),
        # No compact route without MTP.
        ("device_top64", "dflash"),
    ],
)
def test_warmup_skips_compact_profile_when_the_route_is_inactive(
    monkeypatch: pytest.MonkeyPatch,
    sampling: bool | str,
    method: str,
) -> None:
    runner = _mtp_runner(sampling, method)
    executions: list[Any] = []
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)

    warmup_kernels(runner, executions.append, lambda _: None)

    # The ordinary and the mixed decode-prefill profiles: prefill, draft
    # decode, cleanup each.
    assert len(executions) == 6
    assert executions[0].total_num_scheduled_tokens == 24
    for output in executions:
        for req in output.scheduled_new_reqs:
            assert req.sampling_params.temperature == 0.9


def test_warmup_runs_a_decode_next_to_a_prefill_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Serving batches a new request's prefill with speculative decodes; the
    mixed profile builds that step from a request prefilled in two chunks."""
    runner = _mtp_runner(False)
    executions: list[Any] = []
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)

    warmup_kernels(runner, executions.append, lambda _: None)

    steps = runner.num_speculative_steps
    prompt = 2 * (2 + steps)
    prefill, mixed, cleanup = executions[-3:]
    first, second = (req.req_id for req in prefill.scheduled_new_reqs)
    assert prefill.num_scheduled_tokens == {first: prompt, second: prompt // 2}
    cached = mixed.scheduled_cached_reqs
    assert cached.req_ids == [first, second]
    assert cached.num_computed_tokens == [prompt, prompt // 2]
    assert cached.num_output_tokens == [1, 0]
    assert mixed.num_scheduled_tokens == {first: 1 + steps, second: prompt // 2}
    assert mixed.scheduled_spec_decode_tokens == {first: [0] * steps}
    assert cleanup.finished_req_ids == {first, second}


@pytest.mark.parametrize(
    ("max_model_len", "budget", "mixed"),
    [
        # Prompt 12, then 1 + 4 verifier inputs and one output: 18 tokens.
        (18, 24, True),
        (17, 24, False),
        # The largest step is the first prompt and half of the second: 18.
        (64, 18, True),
        (64, 17, False),
    ],
)
def test_mixed_warmup_fits_the_model_length_and_the_profiled_step(
    monkeypatch: pytest.MonkeyPatch, max_model_len: int, budget: int, mixed: bool
) -> None:
    runner = _mtp_runner(False)
    runner.max_model_len = max_model_len
    # The main path's profiled step bounds the warm-ups; the batch budget stays
    # at the fixture's 128, so a check against it would admit every case.
    runner.profile_num_tokens = budget
    executions: list[Any] = []
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)

    warmup_kernels(runner, executions.append, lambda _: None)

    chunked = [o for o in executions if 0 in o.scheduled_cached_reqs.num_output_tokens]
    assert bool(chunked) is mixed
