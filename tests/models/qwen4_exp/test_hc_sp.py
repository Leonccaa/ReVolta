# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from itertools import accumulate
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from vllm.config import CUDAGraphMode
from vllm.models.common.ops import sequence_parallel as sp
from vllm.models.qwen4_exp.nvidia import model, ple_layer
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.v1.worker.gpu import model_runner

TP = 4
PLE_CASES = [((5624,), 8192), ((7, 3, 7), 22), ((4000, 4190), 8190)]


def set_tp(monkeypatch, rank, tp_size=TP):
    monkeypatch.setattr(sp, "get_tensor_model_parallel_world_size", lambda: tp_size)
    monkeypatch.setattr(sp, "get_tensor_model_parallel_rank", lambda: rank)
    monkeypatch.setattr(sp, "_custom_collective", lambda *_: None)


def make_ple_case(lengths, physical, device, width=8):
    torch.manual_seed(29)
    actual = sum(lengths)
    dtype = torch.float16 if device == "cuda" else torch.float32
    x = torch.randn(physical, width, dtype=dtype, device=device)
    x[actual:].fill_(101)
    state = torch.randn(len(lengths) + 1, width, 9, dtype=dtype, device=device)
    weights = torch.randn(width, 4, dtype=dtype, device=device) / 8
    qsl = torch.tensor(list(accumulate(lengths, initial=0)), device=device)
    context = qsl.new_zeros(len(lengths), 2)
    meta = SimpleNamespace(
        num_prefills=len(lengths),
        num_decodes=0,
        num_decode_tokens=0,
        num_prefill_tokens=actual,
        num_actual_tokens=actual,
        spec_sequence_masks=None,
        non_spec_query_start_loc=qsl,
        state_indices_tensor=torch.arange(1, len(lengths) + 1, device=device),
        has_initial_states_p=torch.arange(len(lengths), device=device) % 2 == 0,
        max_prefill_query_len=max(lengths),
    )
    return x, state, weights, qsl, context, meta


def make_ple_lookup(monkeypatch, x, placement, qsl, context):
    layer = ple_layer.Qwen4ExpPLELayer.__new__(ple_layer.Qwen4ExpPLELayer)
    nn.Module.__init__(layer)
    layer.prefix = "test_ple"
    layer.conv_state_len = 9
    layer.short_conv_dilation = 3

    # Exercise the real forward/offload placement dispatch. Fixture outputs at
    # the embedding boundary are complete, with each row tied to its input ID.
    lookup = ple_layer.Qwen4ExpNGramEmbedding.__new__(ple_layer.Qwen4ExpNGramEmbedding)
    nn.Module.__init__(lookup)
    lookup._is_cpu_offloaded = placement in ("process", "disk", "cascade")
    lookup._keeps_local_tables = placement == "cascade"
    lookup.ngram_heads = 1
    lookup.layer_name = "test_lookup"
    lookup.ngram_embedding = lambda ids, **_: x[ids]
    lookup.wait_offloaded_output = lambda hidden, count, io=None: x[:count]
    monkeypatch.setattr(ple_layer, "is_offload_process", lambda: False)

    def write_ids(ids, starts, ngram, out, prefix):
        assert starts is qsl and ngram is context
        out[:, 0].copy_(ids)

    monkeypatch.setattr(torch.ops.vllm, "qwen4_exp_compute_ple_ngram_ids", write_ids)
    layer.ple_embedding = lookup
    layer._dequantize_embeddings = lambda value, _: value
    layer.key_proj = lambda value: (value, None)
    layer.value_proj = lambda value: (value, None)
    layer._gate_norm = lambda hidden, key, value: (hidden + value, key)
    return layer


def run_ple_case(monkeypatch, lengths, physical, device, placement, width=8):
    x, state, weights, qsl, context, meta = make_ple_case(
        lengths, physical, device, width
    )
    layer = make_ple_lookup(monkeypatch, x, placement, qsl, context)
    ids = torch.arange(physical, device=device)
    working_state = state.clone()

    def short_conv(inputs, output, prefix):
        assert inputs.shape[0] == physical
        result = layer._short_conv_dilated_dispatch(
            inputs, meta, working_state, weights
        )
        output[: result.shape[0]].copy_(result)

    monkeypatch.setattr(torch.ops.vllm, "qwen4_exp_ple_short_conv", short_conv)
    expected = layer(x, ids, qsl, context)
    expected_state = working_state.clone()
    shards = []
    for rank in range(TP):
        set_tp(monkeypatch, rank)
        working_state.copy_(state)

        def gather(local):
            torch.testing.assert_close(local, sp.sp_shard(x), rtol=0, atol=0)
            return torch.nn.functional.pad(x, (0, 0, 0, (-physical) % TP))

        monkeypatch.setattr(ple_layer, "sp_all_gather", gather)
        shards.append(layer(sp.sp_shard(x), ids, qsl, context, hc_sp=True))
        torch.testing.assert_close(working_state, expected_state, rtol=0, atol=0)
    torch.testing.assert_close(torch.cat(shards)[:physical], expected, rtol=0, atol=0)


@pytest.mark.parametrize("lengths,physical", PLE_CASES)
def test_ple_padding_regressions(monkeypatch, lengths, physical):
    run_ple_case(monkeypatch, lengths, physical, "cpu", "resident")


@pytest.mark.parametrize(
    "placement", ["pinned", "hybrid", "process", "disk", "cascade", "nvfp4"]
)
def test_ple_placement_uses_completed_rows(monkeypatch, placement):
    run_ple_case(monkeypatch, (7, 3, 7), 22, "cpu", placement)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("lengths,physical", PLE_CASES)
def test_ple_cuda(monkeypatch, lengths, physical):
    run_ple_case(monkeypatch, lengths, physical, "cuda", "resident")


@pytest.mark.parametrize("draft", ["none", "mtp", "dflash"])
@pytest.mark.parametrize("vision", [False, True])
def test_target_restores_global_outputs(monkeypatch, draft, vision):
    rows, width = 17, 4
    pp = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    monkeypatch.setattr(model, "get_pp_group", lambda: pp)
    backbone = model.Qwen4ExpModel.__new__(model.Qwen4ExpModel)
    nn.Module.__init__(backbone)
    backbone.config = SimpleNamespace(hc_count=2, hidden_size=width)
    backbone.start_layer = 0
    backbone.end_layer = 1
    backbone.aux_hidden_state_layers = (0, 1) if draft == "dflash" else ()
    backbone._aux_hidden_state_final = draft == "dflash"
    backbone.aux_hidden_state_dtype = torch.float16
    backbone._mtp_hidden_buffer = (
        torch.full((rows + 3, width * 2), -1.0) if draft == "mtp" else None
    )
    # No prefill lane: the MTP hidden rows are stored in place.
    backbone._mtp_hidden_store_op = False
    x = torch.arange(rows * width, dtype=torch.float32).reshape(rows, width)
    ids = torch.arange(rows)
    positions = ids.expand(3, -1) if vision else ids
    deepstack = (
        IntermediateTensors({"deepstack_input_embeds_0": x / 2}) if vision else None
    )

    class Block(nn.Module):
        def forward(self, hidden_states, aux_hidden_states=None, **kwargs):
            assert kwargs["input_ids"] is ids and kwargs["positions"] is positions
            if aux_hidden_states is not None:
                aux_hidden_states.append(model.hc_stream_mean(hidden_states, 2))
            return hidden_states, None, None

    block = Block()
    block.mlp_hyper_connection = SimpleNamespace(combine=lambda h, *_, **kw: h)
    backbone.layers = nn.ModuleList([block])
    backbone.embed_input_ids = lambda _: x
    backbone.hyper_connection_mixer = SimpleNamespace(
        combine_and_mix=lambda h, *_, **kw: (h, h[:, :width] * 2, None)
    )
    kwargs = dict(inputs_embeds=x if vision else None, deepstack_input_embeds=deepstack)
    expected = backbone.forward(ids, positions, **kwargs)
    sample, taps = expected if draft == "dflash" else (expected, [])
    base_buffer = backbone._mtp_hidden_buffer
    full_outputs = [sample, *taps]
    if base_buffer is not None:
        full_outputs = [torch.cat((sample, base_buffer[:rows]), dim=-1)]

    for rank in range(TP):
        set_tp(monkeypatch, rank)
        remaining = iter(full_outputs)

        def gather(local, remaining=remaining):
            full = next(remaining)
            torch.testing.assert_close(local, sp.sp_shard(full), atol=0, rtol=0)
            return torch.nn.functional.pad(full, (0, 0, 0, (-rows) % TP))

        monkeypatch.setattr(model, "sp_all_gather", gather)
        if base_buffer is not None:
            backbone._mtp_hidden_buffer = torch.full_like(base_buffer, -1.0)
        actual = backbone._forward_layout(ids, positions, hc_sp=True, **kwargs)
        assert next(remaining, None) is None
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if base_buffer is not None:
            torch.testing.assert_close(backbone._mtp_hidden_buffer, base_buffer)
        actual_sample = actual[0] if draft == "dflash" else actual
        torch.testing.assert_close(actual_sample[[0, 6, 9, 16]], sample[[0, 6, 9, 16]])


@pytest.mark.parametrize("attention", ["linear_attention", "full_attention"])
@pytest.mark.parametrize("partial_moe", [False, True])
def test_decoder_reduces_only_partial_outputs(monkeypatch, attention, partial_moe):
    set_tp(monkeypatch, 3)
    rows = 17
    x = torch.arange(rows, dtype=torch.float32).unsqueeze(-1)
    layer = model.Qwen4ExpDecoderLayer.__new__(model.Qwen4ExpDecoderLayer)
    nn.Module.__init__(layer)
    layer.ple = None
    layer.aux_hidden_state_tap = False
    layer.layer_type = attention
    layer._sm70_hc_ll = layer._sm70_hc_ll_attn_partial = True
    # The HC modules return the block input all-gathered (padded) when asked.
    gathered = torch.nn.functional.pad(x, (0, 0, 0, 3))

    def mix(h, *, hc_sp, gather):
        assert hc_sp and gather
        return h, gathered, h

    layer.attn_hyper_connection = SimpleNamespace(
        mix=mix, _sm70_hc_prefill_gathers=False
    )

    def combine(h, block, injection, *, hc_sp, gather):
        assert hc_sp and gather
        torch.testing.assert_close(block, sp.sp_shard(2 * x))
        return h, gathered, injection

    layer.mlp_hyper_connection = SimpleNamespace(
        combine_and_mix=combine, _sm70_hc_prefill_gathers=False
    )

    def gdn(hidden_states, output, *, defer_tp_reduce):
        assert defer_tp_reduce and torch.equal(hidden_states, x)
        output.copy_(x / 2)

    def qsa(hidden_states, positions, output, *, reduce_results):
        assert not reduce_results and output is None and torch.equal(hidden_states, x)
        return x / 2

    layer.linear_attn = gdn
    layer.self_attn = qsa
    moe = model.Qwen4ExpSparseMoeBlock.__new__(model.Qwen4ExpSparseMoeBlock)
    nn.Module.__init__(moe)
    runner = model.MoERunner.__new__(model.MoERunner)
    runner.can_defer_tp_reduce = lambda: partial_moe
    moe.experts = SimpleNamespace(runner=runner)

    def moe_forward(hidden_states, *, reduce_results=True):
        assert reduce_results != partial_moe and torch.equal(hidden_states, x)
        return x * (3 if reduce_results else 0.75)

    moe.forward = moe_forward
    layer.mlp = moe
    reductions = []

    def reduce(value, dim):
        assert dim == 0 and value.shape[0] == 20
        reductions.append(value)
        return value.chunk(TP)[3] * TP

    monkeypatch.setattr(sp, "tensor_model_parallel_reduce_scatter", reduce)
    _, output, _ = layer(
        sp.sp_shard(x),
        None,
        None,
        torch.arange(rows),
        input_ids=None,
        query_start_loc=None,
        ngram_context=None,
        hc_sp=True,
    )
    torch.testing.assert_close(output, sp.sp_shard(3 * x))
    assert len(reductions) == 1 + partial_moe


@pytest.mark.parametrize(
    "rows,cmax,prefill,drafts,mode,skip,profile,expected",
    [
        (4095, 512, [True], 0, CUDAGraphMode.NONE, False, False, False),
        (4096, 512, [True], 0, CUDAGraphMode.NONE, False, False, True),
        (4096, 8192, [True], 0, CUDAGraphMode.NONE, False, False, False),
        (8191, 8192, [True], 0, CUDAGraphMode.NONE, False, False, False),
        (8192, 8192, [True], 0, CUDAGraphMode.NONE, False, False, False),
        (8193, 8192, [True], 0, CUDAGraphMode.NONE, False, False, True),
        (8193, 512, [True, False], 0, CUDAGraphMode.NONE, False, False, False),
        (8193, 512, [False], 0, CUDAGraphMode.NONE, False, False, False),
        (8193, 512, [True], 1, CUDAGraphMode.NONE, False, False, False),
        (8193, 512, [True], 0, CUDAGraphMode.PIECEWISE, False, False, False),
        (8193, 512, [True], 0, CUDAGraphMode.FULL, False, False, False),
        (8193, 512, [True], 0, CUDAGraphMode.NONE, True, False, False),
        (8193, 512, [False], 0, CUDAGraphMode.NONE, False, True, True),
    ],
)
def test_runner_admission(rows, cmax, prefill, drafts, mode, skip, profile, expected):
    input_batch = SimpleNamespace(
        num_tokens=rows,
        num_tokens_after_padding=12288,
        num_draft_tokens=drafts,
        is_prefilling_np=np.asarray(prefill),
    )
    runner = SimpleNamespace(
        _hc_sp_enabled=True,
        cudagraph_manager=SimpleNamespace(max_captured_tokens=cmax),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=2048),
    )
    min_tokens = model_runner.GPUModelRunner.hc_sp_min_tokens.fget(runner)
    assert (
        bool(
            model_runner._should_use_hc_sp(
                input_batch,
                mode,
                min_tokens,
                skip_compiled=skip,
                profile_hc_sp=profile,
            )
        )
        == expected
    )


@pytest.mark.parametrize("tp_size", [2, 4])
def test_compiled_sharding_keeps_symbolic_tail(monkeypatch, tp_size):
    set_tp(monkeypatch, tp_size - 1, tp_size)
    traced = []

    def backend(graph, _):
        traced.append(graph)
        return graph.forward

    def reduce(x, dim):
        assert dim == 0 and x.shape[0] % tp_size == 0
        return x.chunk(tp_size)[-1] * tp_size

    monkeypatch.setattr(sp, "tensor_model_parallel_reduce_scatter", reduce)

    def run(x):
        return sp.sp_shard(x, dynamic_pad=True), sp.sp_reduce_scatter(
            x, dynamic_pad=True
        )

    torch._dynamo.reset()
    compiled = torch.compile(
        run,
        backend=backend,
        fullgraph=True,
        dynamic=True,
        options={"guard_filter_fn": lambda guards: [False for _ in guards]},
    )
    for rows in (8192, 8190, 8191, 8193, 8194, 8195):
        x = torch.arange(rows * 4).reshape(rows, 4)
        torch.testing.assert_close(compiled(x), run(x), rtol=0, atol=0)
    assert len(traced) == 1


def test_row_parallel_projection_reduction_override(monkeypatch):
    from vllm.model_executor.layers import linear

    projection = linear.RowParallelLinear.__new__(linear.RowParallelLinear)
    nn.Module.__init__(projection)
    projection.input_is_parallel = True
    projection.tp_size = 4
    projection.tp_rank = 0
    projection.bias = None
    projection.skip_bias_add = False
    projection.return_bias = True
    projection.reduce_results = True
    projection.quant_method = SimpleNamespace(apply=lambda _, x, bias: x * 2)
    for name in (
        "_maybe_sm70_awq_mlp_down_tile_gemm_reduce",
        "_maybe_sm70_dense_forward",
        "_maybe_sm70_awq_mlp_down_tile_all_reduce",
    ):
        monkeypatch.setattr(linear, name, lambda *_: None)
    monkeypatch.setattr(linear, "tensor_model_parallel_all_reduce", lambda x: x * TP)

    x = torch.arange(12).reshape(3, 4)
    torch.testing.assert_close(projection(x, reduce_results=False)[0], x * 2)
    torch.testing.assert_close(projection(x)[0], x * 2 * TP)
    assert projection.reduce_results


@pytest.mark.skipif(
    current_platform.dispatch_key == "CUDA" and not torch.cuda.is_available(),
    reason="CUDA GDN operator requires a visible GPU",
)
def test_gdn_opaque_output_contract(monkeypatch):
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn
    from vllm.utils.torch_utils import _encode_layer_name

    layer = gdn.QwenGatedDeltaNetAttention.__new__(gdn.QwenGatedDeltaNetAttention)
    nn.Module.__init__(layer)
    layer.prefix = "test_gdn"
    layer.forward_cuda = (
        lambda x, output, *, defer_tp_reduce: x * 2
        if output is None
        else output.copy_(x * 2)
    )
    layer._output_projection = lambda x, z, output, n, defer_tp_reduce: output.copy_(
        x * (2 if defer_tp_reduce else TP * 2)
    )
    x = torch.arange(
        12, dtype=torch.float32, device=current_platform.dispatch_key.lower()
    ).reshape(3, 4)
    out = torch.empty_like(x)
    cache = x.new_empty(0)
    name = _encode_layer_name(layer.prefix)
    with override_forward_context(ForwardContext({layer.prefix: layer}, None, {})):
        direct = torch.ops.vllm.qwen_gdn_full_forward_direct(
            x, cache, cache, name, True
        )
        torch.testing.assert_close(direct, x * 2)
        torch.ops.vllm.qwen_gdn_full_forward(x, out, cache, cache, name, True)
        torch.testing.assert_close(out, x * 2)
        torch.ops.vllm.qwen_gdn_output_projection(x, x, out, 3, name, True)
        torch.testing.assert_close(out, x * 2)
        torch.ops.vllm.qwen_gdn_output_projection(x, x, out, 3, name)
        torch.testing.assert_close(out, x * 2 * TP)


def test_aux_gather_preserves_fp8_bytes(monkeypatch):
    set_tp(monkeypatch, 3)
    full = torch.arange(68, dtype=torch.uint8).reshape(17, 4)
    padded = torch.nn.functional.pad(full, (0, 0, 0, 3))
    local = sp.sp_shard(full)

    def gather(value):
        assert value.dtype == torch.uint8
        torch.testing.assert_close(value, local)
        return padded

    monkeypatch.setattr(model, "sp_all_gather", gather)
    result = model._gather_aux_hidden_state(local.view(torch.float8_e4m3fn), 17)
    assert result.dtype == torch.float8_e4m3fn
    torch.testing.assert_close(result.view(torch.uint8), full)


def test_compiled_backbone_signature_has_no_layout_argument():
    # AOT compilation binds keyword-only parameters without their defaults,
    # so the compiled entry points must keep the pre-SP signature.
    import inspect

    for cls in (
        model.Qwen4ExpModel,
        model._Qwen4ExpHcSpModel,
        model._Qwen4ExpHcSpLaneModel,
    ):
        params = inspect.signature(cls.forward).parameters
        assert "hc_sp" not in params
        assert all(p.kind is not p.KEYWORD_ONLY for p in params.values())


@pytest.mark.parametrize("lane", [False, True])
def test_prefill_lane_runs_its_own_sp_view(monkeypatch, lane):
    # The main path's SP view may bake in the HC prefill peer path; inside the
    # prefill lane the model runs the lane's view instead (traced there with
    # generic collectives), and the plain model is untouched either way.
    import vllm.v1.lane.scope as scope

    monkeypatch.setattr(scope, "in_lane", lambda: lane)
    monkeypatch.setattr(model, "get_tp_hc_prefill_peer", lambda: None)
    lm = object.__new__(model.Qwen4ExpForCausalLM)
    for name, tag in (
        ("model", "plain"),
        ("_hc_sp_model", "main sp"),
        ("_hc_sp_lane_model", "lane sp"),
    ):
        object.__setattr__(lm, name, lambda *a, _tag=tag, **k: _tag)
    positions = torch.zeros(1, dtype=torch.long)
    assert lm.forward(None, positions, hc_sp=True) == ("lane sp" if lane else "main sp")
    assert lm.forward(None, positions) == "plain"


def test_prefill_lane_sees_no_hc_prefill_peer(monkeypatch):
    # The lane's SP view is traced inside the lane scope: the HC peer the main
    # TP communicator owns must not leak into it, so its trace keeps the
    # generic collectives.
    from vllm.distributed import parallel_state
    from vllm.models.qwen4_exp.nvidia import sm70_hc_prefill_peer as peer

    owner = object()
    monkeypatch.setattr(
        parallel_state,
        "_TP",
        SimpleNamespace(
            unique_name="tp:0",
            device_communicator=SimpleNamespace(sm70_hc_prefill_peer=owner),
        ),
    )
    monkeypatch.setattr(parallel_state, "_PP", SimpleNamespace())
    monkeypatch.setattr(
        parallel_state,
        "_TP_LANE",
        SimpleNamespace(device_communicator=SimpleNamespace()),
    )
    assert peer.get_tp_hc_prefill_peer() is owner
    with parallel_state.use_tp_lane():
        assert peer.get_tp_hc_prefill_peer() is None
        assert not peer.hc_prefill_peer_active()


def test_lane_sp_view_release_removes_its_compile_hook():
    # The view's bytecode hook would keep it (and its compiled code) alive
    # after the lane stops.
    cleaned: list[bool] = []

    def compiled(seconds):
        compilation = SimpleNamespace(compilation_time=seconds)
        return SimpleNamespace(compilation_config=compilation)

    lm = object.__new__(model.Qwen4ExpForCausalLM)
    view = SimpleNamespace(
        cleanup=lambda: cleaned.append(True), vllm_config=compiled(3.0)
    )
    object.__setattr__(lm, "_hc_sp_model", SimpleNamespace(vllm_config=compiled(5.0)))
    object.__setattr__(lm, "_hc_sp_lane_model", view)
    lm.release_hc_sp_lane_model()
    assert cleaned == [True] and "_hc_sp_lane_model" not in lm.__dict__
    # The lane view's compile time stays in the total.
    assert lm.get_specialized_compilation_time() == 8.0
    lm.release_hc_sp_lane_model()
    assert cleaned == [True]


def test_main_and_lane_sp_views_swap_their_own_forward():
    # The compile wrapper runs a view by swapping its compiled code into its
    # class's forward. The main path and the lane run their views at the same
    # time: running one must leave the other's forward alone, and their AOT
    # cache keys (made from the forward) must differ.
    from vllm.compilation.decorators import _model_hash_key

    main_view, lane_view = model._Qwen4ExpHcSpModel, model._Qwen4ExpHcSpLaneModel
    main_code, lane_code = main_view.forward.__code__, lane_view.forward.__code__
    assert main_code is not lane_code
    assert _model_hash_key(main_view.forward) != _model_hash_key(lane_view.forward)
    view = object.__new__(lane_view)
    compiled = (lambda: None).__code__
    object.__setattr__(view, "_original_code", lane_code)
    object.__setattr__(view, "_compiled_bytecode", compiled)
    with view._dispatch_to_compiled_code():
        assert lane_view.forward.__code__ is compiled
        assert main_view.forward.__code__ is main_code
    assert lane_view.forward.__code__ is lane_code


@pytest.mark.parametrize("graph_sizes", [(), (2144, 1072)])
def test_lane_sp_view_graph_config_is_its_own(monkeypatch, graph_sizes):
    # Piecewise graphs change only the lane view's compile configuration:
    # the main configuration and the main path's SP view keep theirs.
    from contextlib import nullcontext

    from vllm.config import CompilationConfig

    built = []

    def view(*, target_model, vllm_config):
        built.append(vllm_config)
        return SimpleNamespace(vllm_config=vllm_config)

    monkeypatch.setattr(model, "_Qwen4ExpHcSpLaneModel", view)
    monkeypatch.setattr(model, "set_current_vllm_config", lambda _: nullcontext())
    main_ops = ["vllm::unified_attention_with_output", "vllm::all_reduce"]
    main = CompilationConfig(
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        splitting_ops=list(main_ops),
        cudagraph_capture_sizes=[4, 8],
        max_cudagraph_capture_size=8,
    )
    lm = object.__new__(model.Qwen4ExpForCausalLM)
    object.__setattr__(lm, "model", None)
    object.__setattr__(lm, "vllm_config", SimpleNamespace(compilation_config=main))
    object.__setattr__(
        lm, "scheduler_config", SimpleNamespace(max_num_batched_tokens=8192)
    )
    lm.prepare_hc_sp_lane_model(graph_sizes)
    lane = built[0].compilation_config
    main_view = lm._hc_sp_compile_config().compilation_config
    assert main.splitting_ops == main_ops and main_view.splitting_ops == main_ops
    assert main.cudagraph_mode == CUDAGraphMode.FULL_AND_PIECEWISE
    assert main.cudagraph_capture_sizes == [4, 8]
    assert main_view.cudagraph_mode == CUDAGraphMode.NONE
    if not graph_sizes:
        assert lane.cudagraph_mode == CUDAGraphMode.NONE
        assert lane.splitting_ops == main_ops
        assert lane.cudagraph_capture_sizes == []
        return
    assert lane.cudagraph_mode == CUDAGraphMode.PIECEWISE
    assert lane.splitting_ops == [
        *CompilationConfig._attention_ops,
        "vllm::all_reduce_out",
        "vllm::reduce_scatter_out",
        "vllm::all_gather_out",
    ]
    assert lane.cudagraph_capture_sizes == [1072, 2144]
    assert lane.max_cudagraph_capture_size == 2144
