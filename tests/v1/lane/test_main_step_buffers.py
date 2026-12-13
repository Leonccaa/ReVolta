# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The main path's per-token buffers have a row for each token of its largest
step (VllmConfig.main_step_max_tokens); a prefill lane's, for each token of
its largest chunk (CPU only)."""

import contextlib
import logging
import threading
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.config.compilation import CUDAGraphMode
from vllm.config.lane import PrefillLaneConfig
from vllm.config.vllm import VllmConfig
from vllm.distributed import parallel_state as ps
from vllm.models.qwen4_exp.nvidia import model as qwen4_exp_model
from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAAttention
from vllm.v1.lane import scope as ls
from vllm.v1.worker import workspace as ws
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.model_states import default as default_state
from vllm.v1.worker.gpu.spec_decode.eagle import speculator as eagle_speculator

pytestmark = pytest.mark.skip_global_cleanup

BATCHED = 8192
SEQS = 16
# One 1632-token state block beside 16 decodes with room for 8 tokens each,
# as the Flash-Next profile; the MTP draft adds one slot per request.
STEP = 1632 + 16 * 8
SLOTS = 1
GRAPH_MAX = 512
LANE_CHUNK = 8192
HIDDEN, HC, WIDTH, HEADS, HEAD_DIM = 16, 2, 11, 4, 16


@pytest.fixture
def should_do_global_cleanup_after_test() -> bool:
    return False


def _vllm_config(enabled: bool) -> VllmConfig:
    text = SimpleNamespace(
        vocab_size=32,
        hidden_size=HIDDEN,
        hc_count=HC,
        hc_lowrank=None,
        rms_norm_eps=1e-6,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        indexer_n_heads=4,
        indexer_budget=8,
        indexer_compress_ratio=4,
        num_attention_heads=8,
        head_dim=HEAD_DIM,
    )
    draft = SimpleNamespace(
        hf_config=SimpleNamespace(hc_mult=HC),
        get_hidden_size=lambda: HIDDEN,
        get_vocab_size=lambda: 32,
    )
    values = dict(
        prefill_lane_config=PrefillLaneConfig(enabled=enabled, main_step_tokens=STEP),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=BATCHED,
            max_num_scheduled_tokens=None,
            max_num_seqs=SEQS,
        ),
        speculative_config=SimpleNamespace(
            method="mtp",
            num_speculative_tokens=SLOTS,
            max_num_new_target_slots_for_drafting=SLOTS,
            draft_model_config=draft,
            use_local_argmax_reduction=False,
            draft_sample_method="greedy",
        ),
        compilation_config=SimpleNamespace(
            mode=0,
            cudagraph_mode=CUDAGraphMode.PIECEWISE,
            max_cudagraph_capture_size=GRAPH_MAX,
        ),
        model_config=SimpleNamespace(
            hf_text_config=text,
            dtype=torch.float16,
            max_model_len=4096,
            use_fp64_gumbel=False,
            get_inputs_embeds_size=lambda: HIDDEN,
        ),
        parallel_config=SimpleNamespace(
            eplb_config=SimpleNamespace(num_redundant_experts=0),
            decode_context_parallel_size=2,
            tensor_parallel_size=4,
            data_parallel_size=1,
            data_parallel_rank=0,
        ),
        cache_config=SimpleNamespace(cache_dtype="float16"),
        kernel_config=SimpleNamespace(sm70_hc_moe_dual_partial=False),
        # No --cpu-offload-params: the input embedding stays on the GPU.
        offload_config=SimpleNamespace(uva=SimpleNamespace(cpu_offload_params=set())),
    )
    config = object.__new__(VllmConfig)
    for name, value in values.items():
        object.__setattr__(config, name, value)
    config._set_max_num_scheduled_tokens()
    return config


@pytest.fixture
def fakes(monkeypatch):
    """The model's layers and modules that need a GPU or a full config."""

    class Fake(nn.Module):
        def __init__(self, *_args, **_kwargs) -> None:
            super().__init__()

    def make_layers(num_layers, get_layer, prefix):
        return 0, num_layers, nn.ModuleList(Fake() for _ in range(num_layers))

    for name in ("VocabParallelEmbedding", "Qwen4ExpDecoderLayer", "GatedResidual"):
        monkeypatch.setattr(qwen4_exp_model, name, Fake)
    monkeypatch.setattr(qwen4_exp_model, "make_layers", make_layers)
    monkeypatch.setattr(
        qwen4_exp_model, "make_empty_intermediate_tensors_factory", lambda *a: None
    )
    monkeypatch.setattr(
        qwen4_exp_model, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True)
    )
    monkeypatch.setattr(
        qwen4_exp_model, "prefill_lane_chunk_tokens", lambda config: LANE_CHUNK
    )
    monkeypatch.setattr(
        eagle_speculator.MULTIMODAL_REGISTRY,
        "supports_multimodal_inputs",
        lambda config: True,
    )
    monkeypatch.setattr(default_state, "get_rope_state", lambda *a, **k: None)
    monkeypatch.setattr(default_state, "uses_host_encoder_cache", lambda c: False)


def _runner_parts(config: VllmConfig):
    """What a runner builds from the configuration: the step it keeps, the
    model's scratch, the speculator and the encoder runner."""
    cpu = torch.device("cpu")
    model = qwen4_exp_model.Qwen4ExpModel(vllm_config=config)
    spec = eagle_speculator.EagleSpeculator(config, cpu)
    state = default_state.DefaultModelState(config, nn.Module(), object(), cpu)
    runner = object.__new__(GPUModelRunner)
    runner.main_step_tokens = config.main_step_max_tokens()
    runner.max_step_tokens = ls.scoped_max_tokens(runner.main_step_tokens)
    runner.max_num_tokens = BATCHED
    runner.model = model
    runner.speculator = spec
    runner.model_state = state
    return runner


def _rows(runner) -> dict[str, int]:
    model, spec = runner.model, runner.speculator
    encoder = runner.model_state.encoder_runner
    return {
        "topk": model.topk_indices_buffer.shape[0],
        "dcp_local": model.dcp_local_indices_buffer.shape[0],
        "dcp_output": model.dcp_partial_output_buffer.shape[0],
        "dcp_lse": model.dcp_partial_lse_buffer.shape[0],
        "mtp_hidden": model._mtp_hidden_buffer.shape[0],
        "spec_hidden": spec.hidden_states.shape[0],
        "spec_embeds": spec.inputs_embeds.shape[0],
        "encoder_embeds": encoder.inputs_embeds.shape[0],
    }


class _FakeGroup:
    unique_name = "tp:0"


@pytest.fixture
def tp_groups():
    prev = ps._TP, ps._TP_LANE
    ps._TP, ps._TP_LANE = _FakeGroup(), _FakeGroup()
    yield
    ps._TP, ps._TP_LANE = prev


def _in_lane(fn):
    """Run ``fn`` on a lane thread, as PrefillLane builds its runner."""
    scope = ls.RunnerScope(name="prefill_lane", max_tokens=LANE_CHUNK)
    workspace = ws.WorkspaceManager(torch.device("cpu"), release_on_grow=False)
    out = {}

    def run():
        try:
            with ls.lane_scope(scope, workspace_manager=workspace):
                out["value"] = fn()
        except BaseException as e:  # noqa: BLE001
            out["error"] = e

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    if "error" in out:
        raise out["error"]
    return out["value"]


@pytest.mark.parametrize("scenario", ["lane_on", "lane_dropped", "lane_off"])
def test_buffers_follow_the_main_step(
    scenario, fakes, tp_groups, caplog_vllm, monkeypatch
):
    config = _vllm_config(enabled=scenario != "lane_off")
    # Lane on: the scheduler's step plus the draft slots (the largest graph
    # is smaller). Lane off: max_num_batched_tokens, as before.
    want = STEP if scenario != "lane_off" else BATCHED
    assert config.main_step_max_tokens() == want
    runner = _runner_parts(config)
    assert runner.profile_num_tokens == want
    assert set(_rows(runner).values()) == {want}

    with caplog_vllm.at_level(logging.INFO, logger="vllm"):
        runner._log_main_step()
    assert f"Main path step: up to {want} tokens" in caplog_vllm.text
    assert caplog_vllm.text.count("Main path step") == 1

    if scenario == "lane_dropped":
        # The lane turned itself off at start-up (drop_prefill_lane): the main
        # path keeps the step it was profiled and built for.
        config.prefill_lane_config.enabled = False
        assert runner.profile_num_tokens == want
        assert set(_rows(runner).values()) == {want}
        return
    if scenario == "lane_off":
        return

    # The lane's runner and its copies of the model's scratch: a row for each
    # token of its largest chunk, not the main path's step.
    def lane_rows():
        lane = _runner_parts(config)
        model = runner.model
        attention = SimpleNamespace(
            _topk_indices_buffer=model.topk_indices_buffer,
            _dcp_local_indices_buffer=model.dcp_local_indices_buffer,
            _dcp_partial_output_buffer=model.dcp_partial_output_buffer,
            _dcp_partial_lse_buffer=model.dcp_partial_lse_buffer,
        )
        hidden = torch.zeros(LANE_CHUNK, HC * HIDDEN, dtype=torch.float16)
        qwen4_exp_model.qwen4exp_store_mtp_hidden(model._mtp_hidden_buffer, hidden)
        causal_lm = SimpleNamespace(model=model)
        return lane, {
            "topk": Qwen4ExpQSAAttention.topk_indices_buffer.fget(attention),
            "dcp_local": Qwen4ExpQSAAttention.dcp_local_indices_buffer.fget(attention),
            "dcp_output": Qwen4ExpQSAAttention.dcp_partial_output_buffer.fget(
                attention
            ),
            "dcp_lse": Qwen4ExpQSAAttention.dcp_partial_lse_buffer.fget(attention),
            "mtp_hidden": qwen4_exp_model.Qwen4ExpForCausalLM.get_mtp_target_hidden_states(  # noqa: E501
                causal_lm
            ),
        }

    lane, copies = _in_lane(lane_rows)
    assert lane.max_step_tokens == LANE_CHUNK
    assert lane.speculator.hidden_states.shape[0] == LANE_CHUNK
    assert lane.speculator.inputs_embeds.shape[0] == LANE_CHUNK
    assert lane.model_state.encoder_runner.inputs_embeds.shape[0] == LANE_CHUNK
    model = runner.model
    for name, copy in copies.items():
        assert copy.shape[0] == LANE_CHUNK, name
    assert copies["topk"].shape[1:] == model.topk_indices_buffer.shape[1:]
    assert copies["dcp_output"].shape[1:] == (HEADS, HEAD_DIM)
    assert copies["mtp_hidden"].shape[1:] == (HC * HIDDEN,)
    assert copies["mtp_hidden"].data_ptr() != model._mtp_hidden_buffer.data_ptr()
    # The main path still gets its own buffers.
    assert set(_rows(runner).values()) == {STEP}


def test_a_step_over_the_limit_fails_before_writing():
    runner = object.__new__(GPUModelRunner)
    runner.max_step_tokens = STEP
    runner._check_step_tokens(STEP)
    with pytest.raises(ValueError, match=f"step of {STEP + 1} tokens"):
        runner._check_step_tokens(STEP + 1)


def test_the_shared_topk_buffer_is_checked_against_the_main_step():
    layer = SimpleNamespace(indexer=SimpleNamespace(output_width=WIDTH))
    buf = torch.empty(STEP, WIDTH, dtype=torch.int32)
    Qwen4ExpQSAAttention._set_topk_indices_buffer(
        layer, max_tokens=STEP, topk_indices_buffer=buf
    )
    assert layer._topk_indices_buffer is buf
    with pytest.raises(ValueError, match="top-k buffer"):
        Qwen4ExpQSAAttention._set_topk_indices_buffer(
            layer, max_tokens=STEP + 1, topk_indices_buffer=buf
        )


def test_the_lane_speculator_reads_the_target_hidden_store(
    fakes, tp_groups, monkeypatch
):
    from vllm.v1.lane import prefill

    config = _vllm_config(enabled=True)
    cpu = torch.device("cpu")
    model = qwen4_exp_model.Qwen4ExpModel(vllm_config=config)
    target = SimpleNamespace(model=model)
    target.get_mtp_target_hidden_states = lambda: (
        qwen4_exp_model.Qwen4ExpForCausalLM.get_mtp_target_hidden_states(target)
    )
    main_spec = eagle_speculator.EagleSpeculator(config, cpu)
    main_spec.model = SimpleNamespace()
    main_spec.draft_attn_layer_names = []
    main = SimpleNamespace(
        model=target,
        _hc_sp_enabled=False,
        speculator=main_spec,
        _ple_offload_connector=None,
    )
    monkeypatch.setattr(prefill, "init_model_state", lambda *a: SimpleNamespace())
    read = {}

    def forward_kv_only(input_ids, positions, hidden_states):
        read["hidden"] = hidden_states

    def lane():
        runner = object.__new__(prefill.PrefillLaneRunner)
        runner.main = main
        runner.vllm_config = config
        runner.encoder_cache = None
        runner.device = cpu
        runner.speculator = eagle_speculator.EagleSpeculator(config, cpu)
        runner.load_model()
        spec = runner.speculator
        monkeypatch.setattr(
            eagle_speculator,
            "set_forward_context",
            lambda *a, **k: contextlib.nullcontext(),
        )
        spec.model = SimpleNamespace(forward_kv_only=forward_kv_only)
        # The target's forward stores its hidden state; the KV-only prefill
        # reads what it stored.
        written = torch.randn(64, HC * HIDDEN).to(torch.float16)
        qwen4_exp_model.qwen4exp_store_mtp_hidden(model._mtp_hidden_buffer, written)
        spec.run_kv_only_prefill(64, {}, {}, None)
        read["written"] = written
        return spec, target.get_mtp_target_hidden_states()

    spec, store = _in_lane(lane)
    # One buffer: the lane's copy of the target's store, with a row for each
    # token of the lane's largest chunk; the main path keeps its own.
    assert spec.hidden_states is store
    assert store.shape == (LANE_CHUNK, HC * HIDDEN)
    assert store.data_ptr() != model._mtp_hidden_buffer.data_ptr()
    assert read["hidden"].data_ptr() == store.data_ptr()
    assert torch.equal(read["hidden"], read["written"])
    assert main_spec.hidden_states.shape == (STEP, HC * HIDDEN)


def _qsa_layer(name, dcp, host_passes):
    from vllm.v1.attention.ops import dcp_alltoall

    layer = object.__new__(Qwen4ExpQSAAttention)
    nn.Module.__init__(layer)
    layer.layer_name = name
    layer._topk_indices_buffer = torch.empty(4, WIDTH, dtype=torch.int32)
    layer._dcp_local_indices_buffer = torch.empty(4, 2051) if dcp else None
    layer._dcp_partial_output_buffer = torch.empty(4, 12, 256) if dcp else None
    layer._dcp_partial_lse_buffer = torch.empty(4, 12) if dcp else None
    layer.qsa_dcp_sharded = dcp
    layer.sm70_qsa_prefill_page4 = False
    layer._qsa_host_passes = host_passes
    layer._qsa_unflagged_rows = 48
    layer.kv_cache_dtype = "float16"
    layer.num_heads = 4
    layer.sm70_qsa_tuning = None
    layer.indexer = SimpleNamespace(token_topk=2048, compress_ratio=4)
    layer.cp_kv_cache_interleave_size = 1
    layer.impl = SimpleNamespace(
        dcp_combine=dcp_alltoall.dcp_a2a_lse_reduce, dcp_world_size=2
    )
    return layer


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize(
    "dcp, host_passes, draft_dcp, draft_on_host",
    # GPU KV (the MTP draft's K/V unsharded); DCP2 with Host KV prefill in
    # passes, the draft's K/V on the host or left on the GPU. Passes give the
    # host layers' readers a pass (at most READ_ROWS rows) at a time, the
    # all-to-all the whole step; a layer on the GPU reads the whole step.
    [
        (False, False, False, False),
        (True, True, True, True),
        (True, True, True, False),
    ],
)
def test_profiling_reserves_the_main_attention_workspaces_for_its_step(
    monkeypatch, enabled, dcp, host_passes, draft_dcp, draft_on_host
):
    # Memory profiling skips attention: the readers' workspaces, which grow on
    # first use, are made before its forward, for the main path's step, for
    # the target and the main speculator's draft.
    from vllm.models.qwen4_exp.nvidia import qsa as qsa_layer
    from vllm.models.qwen4_exp.nvidia.host_kv.budget import READ_ROWS
    from vllm.v1.attention.ops import dcp_alltoall
    from vllm.v1.worker.gpu import model_runner

    seen: list[tuple] = []
    monkeypatch.setattr(
        qsa_layer,
        "reserve_qsa_prefill_workspaces",
        lambda rows, heads, kv_dtype, out_dtype, device, *, dcp, **kw: seen.append(
            ("readers", rows)
        ),
    )
    monkeypatch.setattr(
        dcp_alltoall,
        "reserve_dcp_a2a_workspace",
        lambda tokens, *a: seen.append(("a2a", tokens)),
    )
    target = _qsa_layer("model.layers.3.self_attn", dcp, host_passes)
    draft = _qsa_layer("mtp.layers.48.self_attn", draft_dcp, host_passes)

    config = _vllm_config(enabled)
    config.kernel_config.long_context_kv = SimpleNamespace(enabled=host_passes)
    host_layers = {target.layer_name} | ({draft.layer_name} if draft_on_host else set())
    monkeypatch.setattr(
        model_runner,
        "long_context_host_kv_layers",
        lambda vllm_config, specs: host_layers if host_passes else set(),
    )
    step = config.main_step_max_tokens()
    assert step == (STEP if enabled else BATCHED)
    runner = object.__new__(GPUModelRunner)
    runner.vllm_config = config
    runner._uncaptured_warmup_sizes = list  # nothing past the captured sizes
    runner.get_kv_cache_spec = lambda: {}
    runner.main_step_tokens = step
    runner.model = nn.Sequential(target)
    runner.speculator = SimpleNamespace(model=nn.Sequential(draft))
    runner.is_encoder_only = False
    runner.profile_encoder_in_lane = True
    runner._hc_sp_enabled = False
    runner.is_last_pp_rank = False
    runner.encoder_cache = None
    runner.device = torch.device("cpu")

    def dummy_run(num_tokens, **kwargs):
        seen.append(("forward", num_tokens))
        return None, None

    runner._dummy_run = dummy_run
    for name in ("reset_peak_memory_stats", "synchronize"):
        monkeypatch.setattr(torch.accelerator, name, lambda *a: None)
    for name in ("memory_allocated", "max_memory_allocated"):
        monkeypatch.setattr(torch.accelerator, name, lambda *a: 0)
    runner.profile_run()

    def want(layer_dcp, passes):
        readers = min(step, READ_ROWS) if passes else step
        return [("readers", readers)] + ([("a2a", step)] if layer_dcp else [])

    assert seen == [
        *want(dcp, host_passes),
        *want(draft_dcp, host_passes and draft_on_host),
        ("forward", step),
    ]


@pytest.mark.parametrize(
    "warmup, main_rows",
    [
        # No uncaptured compile size: decode steps and captured sizes only.
        ([], 48),
        # compile_sizes=[512]: warmed up after the KV cache without the
        # prefill flag; a size beyond the step runs as the step.
        ([512], 512),
        ([512, 1 << 20], STEP),
    ],
)
def test_main_reserve_covers_the_compile_warmups_and_the_lane_does_not(
    monkeypatch, warmup, main_rows
):
    from vllm.models.qwen4_exp.nvidia import qsa as qsa_layer
    from vllm.v1.attention.ops import dcp_alltoall

    seen: list[int] = []
    monkeypatch.setattr(
        qsa_layer,
        "reserve_qsa_prefill_workspaces",
        lambda *a, unflagged_rows, **kw: seen.append(unflagged_rows),
    )
    monkeypatch.setattr(dcp_alltoall, "reserve_dcp_a2a_workspace", lambda *a: None)
    layer = _qsa_layer("model.layers.3.self_attn", True, False)
    layer.reserve_main_step_workspaces(STEP, False, warmup_sizes=list(warmup))
    layer.reserve_lane_buffers(STEP)
    assert seen == [main_rows, 48]


def test_uncaptured_warmup_sizes_are_what_the_worker_warms_up():
    from vllm.config.compilation import (
        CompilationConfig,
        CompilationMode,
        CUDAGraphMode,
    )

    config = CompilationConfig()
    config.mode = CompilationMode.VLLM_COMPILE
    config.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
    config.cudagraph_capture_sizes = [6, 12, 48]
    config.compile_ranges_endpoints = [8192]
    config.compile_sizes = []
    # A captured size covers the compile range.
    assert config.uncaptured_warmup_sizes() == []
    config.compile_sizes = [512, 48]
    assert config.uncaptured_warmup_sizes() == [512]
    # Without graphs, nothing is captured: the compile sizes, and the end of
    # a range none of them falls in.
    config.cudagraph_mode = CUDAGraphMode.NONE
    config.compile_ranges_endpoints = [8192, 16384]
    assert config.uncaptured_warmup_sizes() == [512, 48, 16384]
    config.mode = CompilationMode.NONE
    assert config.uncaptured_warmup_sizes() == []


@pytest.mark.parametrize(
    "widths, sizes, endpoints, expected",
    [
        # QFN: MTP5 (query width 6), captures of whole widths.
        ((6, 6, 1), [6, 12, 18, 24, 30, 36, 42, 48], [8192], []),
        # MTP5 with a largest size of 64: rounded to 66, past the largest, it
        # is dropped at the KV cache's start, leaving (48, 8192] to warm up.
        ((6, 6, 1), [6, 12, 18, 24, 30, 36, 42, 48, 64], [48, 8192], [8192]),
        # DFlash's graph manager rounds to its query width (here 8).
        ((1, 1, 8), [8, 16, 32, 64, 68], [64, 8192], [8192]),
    ],
)
def test_profiling_sees_the_warmups_after_the_capture_sizes_are_rounded(
    widths, sizes, endpoints, expected
):
    from vllm.config.compilation import (
        CompilationConfig,
        CompilationMode,
        CUDAGraphMode,
    )

    uniform, decode, dflash = widths
    config = CompilationConfig()
    config.mode = CompilationMode.VLLM_COMPILE
    config.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
    config.cudagraph_capture_sizes = list(sizes)
    config.max_cudagraph_capture_size = sizes[-1]
    config.compile_ranges_endpoints = list(endpoints)
    config.compile_sizes = []
    runner = object.__new__(GPUModelRunner)
    runner.vllm_config = SimpleNamespace(speculative_config=None)
    runner.compilation_config = config
    runner.parallel_config = SimpleNamespace(tensor_parallel_size=4)
    runner.uniform_decode_query_len = uniform
    runner.decode_query_len = decode
    runner.speculator = SimpleNamespace(num_query_per_req=dflash)
    # Profiling, before the KV cache: the config is left as it is.
    assert runner._uncaptured_warmup_sizes() == expected
    assert config.cudagraph_capture_sizes == sizes
    # The KV cache's start rounds the shared config (resolve, then the graph
    # managers); the worker then warms up what profiling counted.
    for width in widths:
        config.adjust_cudagraph_sizes_for_spec_decode(width, 4)
    assert config.uncaptured_warmup_sizes() == expected


def test_the_lane_graph_managers_leave_the_main_capture_sizes(monkeypatch):
    # A graph manager rounds the capture sizes of the config it is given to
    # its query width (adjust_cudagraph_sizes_for_spec_decode). The lane's,
    # at a width of its own (here 12 against the main path's 8), must not
    # round the main path's: its warm-ups after the KV cache, and the reserve
    # profiling made for them, read those.
    from vllm.config.compilation import (
        CompilationConfig,
        CompilationMode,
        CUDAGraphMode,
    )
    from vllm.v1.lane import prefill

    config = CompilationConfig()
    config.mode = CompilationMode.VLLM_COMPILE
    config.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
    config.cudagraph_capture_sizes = [12, 24, 36, 48, 60, 84]
    config.max_cudagraph_capture_size = 84
    config.compile_ranges_endpoints = [48, 8192]
    config.compile_sizes = []
    vllm_config = SimpleNamespace(compilation_config=config, speculative_config=None)
    main = object.__new__(GPUModelRunner)
    main.vllm_config = vllm_config
    main.compilation_config = config
    main.parallel_config = SimpleNamespace(tensor_parallel_size=1)
    main.uniform_decode_query_len = main.decode_query_len = 12
    main.speculator = None
    main.kv_cache_config = SimpleNamespace(kv_cache_groups=[])
    main.block_table_kwargs = {}
    main.kv_caches = []
    main.host_history = None
    profiled = main._uncaptured_warmup_sizes()

    def manager(vllm_config, device, mode, decode_query_len):
        vllm_config.compilation_config.adjust_cudagraph_sizes_for_spec_decode(
            decode_query_len, 1
        )

    monkeypatch.setattr(prefill, "ModelCudaGraphManager", manager)
    monkeypatch.setattr(prefill, "init_attn_backend", lambda *a: ([], None, []))
    monkeypatch.setattr(prefill, "BlockTables", lambda **kw: None)
    lane = object.__new__(prefill.PrefillLaneRunner)
    lane.main = main
    lane.vllm_config = vllm_config
    lane.compilation_config = config
    lane.device = torch.device("cpu")
    lane.decode_query_len = 8
    lane.speculator = None
    lane.cache_config = SimpleNamespace(mamba_cache_mode="none")
    lane.init_kv_cache_from_main(LANE_CHUNK)
    assert config.cudagraph_capture_sizes == [12, 24, 36, 48, 60, 84]
    # The main path's own rounding at the KV cache's start, then the worker.
    config.adjust_cudagraph_sizes_for_spec_decode(12, 1)
    assert config.uncaptured_warmup_sizes() == profiled
