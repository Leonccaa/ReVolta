# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from torch import nn

from vllm.config import CompilationConfig, CUDAGraphMode
from vllm.config.kernel import KernelConfig
from vllm.config.offload import OffloadConfig
from vllm.distributed import parallel_state
from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.model_executor.layers.utils import dispatch_cpu_unquantized_gemm
from vllm.models.qwen4_exp.nvidia import hyperconnection as hc
from vllm.models.qwen4_exp.nvidia import model, sm70_hcx
from vllm.v1.attention.ops import sm70_e4m3_long
from vllm.v1.worker.gpu import cudagraph_utils as cg
from vllm.v1.worker.gpu.model_runner import GPUModelRunner


def _seam_inputs(rows):
    g = torch.Generator().manual_seed(42)
    return tuple(
        torch.randn(rows, width, generator=g, dtype=torch.float16).mul_(0.1)
        for width in (2560, 10240, 4)
    )


@pytest.fixture
def seam(monkeypatch):
    return _build_seam(monkeypatch, 2560, 320)


def _build_seam(monkeypatch, hidden_size, hc_lowrank):
    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(rank_in_group=1, world_size=4)
    )
    module = hc.GatedResidual(
        hc.HyperConnectionConfig(
            hidden_size=hidden_size,
            hc_lowrank=hc_lowrank,
            params_dtype=torch.float16,
            hc_per_branch_norm=True,
        )
    )
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for param in module.parameters():
            param.normal_(0, 0.02, generator=g)
    for linear in (
        module.input_mix_weight_down_block_inject,
        module.input_mix_weight_up,
    ):
        dispatch_cpu_unquantized_gemm(linear, remove_weight=False)
    layer = model.Qwen4ExpDecoderLayer.__new__(model.Qwen4ExpDecoderLayer)
    nn.Module.__init__(layer)
    layer._sm70_hc_ll_attn_partial = True
    layer.layer_idx = 1
    layer.mlp_hyper_connection = module

    config = SimpleNamespace(
        kernel_config=KernelConfig(sm70_hcx=True),
        compilation_config=CompilationConfig(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY
        ),
        offload_config=OffloadConfig(),
    )
    device = torch.device("cpu")
    group = object()
    owner = SimpleNamespace(device=device, rank=1, hcx=None)
    monkeypatch.setattr(model, "get_tp_hc_ll", lambda: owner)
    monkeypatch.setattr(hc, "get_tp_hc_ll", lambda: owner)
    monkeypatch.setattr(model, "get_tp_group", lambda: SimpleNamespace(cpu_group=group))

    monkeypatch.setattr(sm70_hcx.dist, "barrier", lambda *, group: None)
    monkeypatch.setattr(torch.accelerator, "device_index", lambda _: nullcontext())
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    pointers = [0x100000 * i for i in range(1, 5)]
    allocate = Mock(return_value=pointers)
    monkeypatch.setattr(CustomAllreduce, "create_shared_buffer", allocate)
    native = Mock()
    monkeypatch.setattr(torch.ops._C, "sm70_hcx_out", native, raising=False)
    return SimpleNamespace(
        layer=layer,
        module=module,
        config=config,
        owner=owner,
        native=native,
        group=group,
        allocate=allocate,
        pointers=pointers,
    )


def test_request_only_and_graph_identity():
    config = KernelConfig()
    base = config.compute_hash()
    assert not config.sm70_hcx and not config.sm70_hcx_active
    config.sm70_hcx = True
    assert config.compute_hash() == base
    config.sm70_hcx_active = True
    assert config.compute_hash() != base


@pytest.mark.parametrize("case", ["no_mesh", "mode"])
def test_no_ipc_without_mesh_or_full_decode_graph(monkeypatch, seam, case):
    if case == "no_mesh":
        monkeypatch.setattr(model, "get_tp_hc_ll", lambda: None)
    else:
        seam.config.compilation_config.cudagraph_mode = CUDAGraphMode.PIECEWISE
    model._prepare_sm70_hcx(seam.config, [seam.layer])
    assert not seam.config.kernel_config.sm70_hcx_active
    assert seam.module._sm70_hcx_name is None
    assert not seam.config.compilation_config.static_forward_context
    seam.allocate.assert_not_called()
    seam.native.assert_not_called()


@pytest.mark.skipif(
    torch.cuda.is_available(),
    reason="drives the dispatch with CPU tensors; on a CUDA host the custom "
    "operators register for CUDA only",
)
@pytest.mark.parametrize("enabled", [False, True])
def test_mrv2_mtp_decoder_load_and_dispatch(monkeypatch, seam, enabled):
    """Use the normal checkpoint hook and the decoder's actual partial producer."""
    monkeypatch.setattr(
        model, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True)
    )
    monkeypatch.setattr(cg, "get_pp_group", Mock())
    monkeypatch.setattr(cg.current_platform, "get_global_graph_pool", lambda: None)
    monkeypatch.setattr(cg, "_worker_device_is_pre_ampere", lambda: False)
    monkeypatch.setattr(sm70_e4m3_long, "long_attention_enabled", lambda: False)
    seam.config.kernel_config.sm70_hcx = enabled
    seam.config.scheduler_config = SimpleNamespace(max_num_seqs=8)
    seam.config.parallel_config = SimpleNamespace(
        tensor_parallel_size=4, data_parallel_size=1
    )
    seam.config.compilation_config.cudagraph_capture_sizes = [6, 12]
    seam.config.compilation_config.max_cudagraph_capture_size = 12
    seam.config.speculative_config = SimpleNamespace(
        method="mtp",
        ngram_assist=False,
        num_speculative_tokens=5,
        num_speculative_tokens_per_batch_size=None,
    )

    backbone = model.Qwen4ExpModel.__new__(model.Qwen4ExpModel)
    nn.Module.__init__(backbone)
    backbone.vllm_config = seam.config
    backbone.config = SimpleNamespace(num_experts=0)
    backbone._qsa_layer_ids = frozenset()
    backbone.layers = nn.ModuleList([seam.layer])
    name = "layers.0.mlp_hyper_connection.hc_norm.weight"
    expected_norm = torch.full_like(seam.module.hc_norm.weight, 0.125)
    assert backbone.load_weights([(name, expected_norm)]) == {name}
    assert torch.equal(seam.module.hc_norm.weight, expected_norm)
    assert seam.config.kernel_config.sm70_hcx_active is enabled

    manager = cg.ModelCudaGraphManager(
        seam.config, torch.device("cpu"), CUDAGraphMode.FULL_DECODE_ONLY, 6
    )
    manager._graphs_captured = True
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.req_states = SimpleNamespace(
        req_id_to_index={str(i): i for i in range(2)},
        num_computed_prefill_tokens=np.full(2, 800),
        prefill_len=SimpleNamespace(np=np.full(2, 800)),
    )
    layer = seam.layer
    layer.ple = None
    layer.aux_hidden_state_tap = False
    layer.layer_type = "full_attention"
    layer.attn_hyper_connection = SimpleNamespace(
        mix=lambda x: (x, x[:, :2560], x[:, :4].contiguous())
    )
    layer.self_attn = lambda hidden_states, **kwargs: hidden_states.contiguous()
    layer.mlp = nn.Identity()
    seam.owner.combine_norm = Mock(
        side_effect=lambda p, r, i, w, e, s=None: hc.hc_combine_norm(
            r, p * 4, i, w, e, 4
        )
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    def native(*args):
        args[8].copy_(args[2])
        args[9].copy_(args[0])
        args[10].copy_(args[3])

    seam.native.side_effect = native
    for count in (1, 2):
        schedule = SimpleNamespace(
            num_scheduled_tokens=dict.fromkeys(map(str, range(count)), 6),
            total_num_scheduled_tokens=count * 6,
        )
        uniform = runner._get_uniform_decode_token_count(schedule, False)
        desc = manager.dispatch(count, count * 6, uniform)
        assert (desc.cg_mode, desc.uniform_token_count) == (CUDAGraphMode.FULL, 6)
        ctx = ForwardContext(
            seam.config.compilation_config.static_forward_context,
            {},
            {},
            is_uniform_decode=desc.uniform_token_count is not None,
        )
        _, residual, _ = _seam_inputs(desc.num_tokens)
        with torch.no_grad(), override_forward_context(ctx):
            hidden, mlp, injection = layer(
                residual,
                None,
                None,
                torch.arange(desc.num_tokens),
                input_ids=None,
                query_start_loc=None,
                ngram_context=None,
            )
        if enabled and count == 1:
            assert torch.equal(hidden, residual)
            assert torch.equal(mlp, residual[:, :2560])
            assert torch.equal(injection, residual[:, :4])
        assert torch.isfinite(mlp).all()
    assert seam.native.call_count == int(enabled)
    assert seam.owner.combine_norm.call_count == 2 - int(enabled)


def test_native_pack_indices_and_padding():
    g = torch.Generator().manual_seed(17)
    down = torch.randn((336, 10240), dtype=torch.float16, generator=g)
    up = torch.randn((10240, 320), dtype=torch.float16, generator=g)
    for rank in range(4):
        wd = sm70_hcx.pack_down(down, rank)
        wu = sm70_hcx.pack_up(up, rank)
        assert wd.shape == (80, 6, 4, 2, 32, 8) and wd.is_contiguous()
        assert wu.shape == (80, 5, 4, 2, 32, 8) and wu.is_contiguous()
        # Last CTA, stream 3, down row 83 (true injection only on rank 3).
        expected = down[323, 10232:] if rank == 3 else torch.zeros(8, dtype=wd.dtype)
        torch.testing.assert_close(wd[79, 5, 3, 1, 11], expected, rtol=0, atol=0)
        torch.testing.assert_close(
            wd[0, 0, 0, 0, 0], down[80 * rank, :8], rtol=0, atol=0
        )
        torch.testing.assert_close(
            wu[79, 4, 3, 1, 31], up[7680 + rank * 640 + 639, 312:], rtol=0, atol=0
        )


@pytest.mark.skipif(
    torch.cuda.is_available(),
    reason="drives the dispatch with CPU tensors; on a CUDA host the custom "
    "operators register for CUDA only",
)
def test_attention_partial_dispatch_and_dynamic_compile(monkeypatch, seam):
    model._prepare_sm70_hcx(seam.config, [seam.layer])
    assert seam.config.kernel_config.sm70_hcx_active
    assert seam.allocate.call_count == 1
    rt = seam.owner.hcx
    ctx = ForwardContext(seam.config.compilation_config.static_forward_context, {}, {})
    capture = Mock(return_value=False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", capture)

    def base(partial, residual, injection, weight, eps, secondary=None):
        return hc.hc_combine_norm(residual, partial * 4, injection, weight, eps, 4)

    seam.owner.combine_norm = Mock(side_effect=base)
    ar = Mock(side_effect=lambda p: p * 4)
    monkeypatch.setattr(hc, "tensor_model_parallel_all_reduce", ar)

    def native(*args):
        (
            p,
            p1,
            res,
            inj,
            norm,
            eps,
            down,
            up,
            h_out,
            b_out,
            i_out,
            xn,
            sq,
            dpart,
            bar,
            seq,
            ar_ptrs,
            lora,
            hb,
            rank,
            dbg,
            full,
            schedule,
        ) = args
        assert p1 is dbg is None and (rank, full, schedule) == (1, 1, True)
        assert (ar_ptrs, lora, hb) == (rt.ar, rt.lora, rt.hb)
        assert ar_ptrs == seam.pointers
        assert lora == [p + 655360 for p in seam.pointers]
        assert hb == [p + 655360 + 21504 for p in seam.pointers]
        assert (xn.shape, sq.numel(), dpart.numel()) == ((8, 10240), 2560, 245760)
        assert bar.numel() == 4 and seq.numel() == 1
        assert down is seam.module._hcx_down and up is seam.module._hcx_up
        # This is a dispatcher stub, not a simulation of CUDA HCX arithmetic.
        h_out.copy_(res + 1)
        b_out.copy_(p + 2)
        i_out.copy_(inj + 3)

    seam.native.side_effect = native

    def call(p, residual, inj):
        return seam.module.combine_and_mix(residual, hc.HCTensorParallelPartial(p), inj)

    def baseline(p, residual, inj):
        h, xn = base(p, residual, inj, seam.module.hc_norm.weight, 1e-6)
        b, i = seam.module._project(xn)
        return h, b, i

    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    compiled = torch.compile(call, backend=backend, fullgraph=True, dynamic=True)
    # Compile at M65 (explicit all-reduce), use the same graph at M6 and M12,
    # then return to M6. Mode differences are decided at runtime in the op.
    with torch.no_grad(), override_forward_context(ctx):
        for m, uniform, capturing, hcx in [
            (65, False, False, False),
            (6, False, True, False),
            (6, True, False, False),
            (6, True, True, True),
            (12, True, True, False),
            (8, True, True, True),
            (6, True, True, True),
        ]:
            p, r, i = _seam_inputs(m)
            ctx.is_uniform_decode = uniform
            capture.return_value = capturing
            expected = (r + 1, p + 2, i + 3) if hcx else baseline(p, r, i)
            for out, ref in zip(compiled(p, r, i), expected, strict=True):
                assert out.is_contiguous()
                torch.testing.assert_close(out, ref, rtol=0, atol=0)
        ctx.cudagraph_runtime_mode = CUDAGraphMode.PIECEWISE
        for out, ref in zip(compiled(p, r, i), baseline(p, r, i), strict=True):
            torch.testing.assert_close(out, ref, rtol=0, atol=0)
        assert len(graphs) == 1
    assert seam.native.call_count == 3
    assert seam.owner.combine_norm.call_count == 4
    assert ar.call_count == 1


def test_moe_partial_seam_on_next_attention(monkeypatch, seam):
    producer = model.Qwen4ExpDecoderLayer.__new__(model.Qwen4ExpDecoderLayer)
    nn.Module.__init__(producer)
    producer.layer_idx = 1
    producer._sm70_hc_ll = True
    producer._sm70_hc_ll_attn_partial = False
    moe = model.Qwen4ExpSparseMoeBlock.__new__(model.Qwen4ExpSparseMoeBlock)
    nn.Module.__init__(moe)
    moe.experts = SimpleNamespace(
        runner=SimpleNamespace(can_defer_tp_reduce=lambda: True)
    )
    producer.mlp = moe
    consumer = seam.layer
    consumer.layer_idx = 2
    consumer._sm70_hc_ll_attn_partial = False
    consumer.ple = None
    consumer.attn_hyper_connection = seam.module

    model._prepare_sm70_hcx(seam.config, [producer, consumer])

    assert seam.module._sm70_hcx_name == "qwen4exp.hcx.moe.1"
    assert seam.owner.hcx is not None and not seam.owner.hcx.top1_enabled
    assert seam.config.kernel_config.sm70_hcx_active


def test_top1x_uses_the_hcx_peer_mailbox(monkeypatch, seam, caplog):
    from vllm.model_executor.layers import logits_processor as lp

    seam.config.kernel_config = KernelConfig(sm70_hcx=False, sm70_top1x=True)
    model._prepare_sm70_hcx(seam.config, [seam.layer])
    runtime = seam.owner.hcx
    assert runtime.top1_enabled and not seam.config.kernel_config.sm70_hcx_active
    assert seam.module._sm70_hcx_name is None
    assert "SM70 HCX prepared" not in caplog.text
    assert "SM70 Top1X prepared" in caplog.text

    calls = []

    def top1x(out, pairs, buffers, seq, rank):
        calls.append((buffers, rank))
        out.fill_(7)

    monkeypatch.setattr(torch.ops._C, "sm70_top1x_out", top1x, raising=False)
    monkeypatch.setattr(
        "vllm.distributed.device_communicators.sm70_hc_ll.get_tp_hc_ll",
        lambda: seam.owner,
    )
    processor = lp.LogitsProcessor(248320)
    tokens = processor._maybe_sm70_top1x(torch.zeros(3, 2))
    assert tokens.tolist() == [7, 7, 7]
    assert calls[0][1] == 1 and len(calls[0][0]) == 4
    assert processor._maybe_sm70_top1x(torch.zeros(65, 2)) is None
    runtime.top1_enabled = False
    assert processor._maybe_sm70_top1x(torch.zeros(3, 2)) is None


def test_top1x_switch_does_not_change_compile_hash():
    assert KernelConfig().compute_hash() == KernelConfig(sm70_top1x=True).compute_hash()


@pytest.mark.skipif(
    torch.cuda.is_available(),
    reason="drives the dispatch with CPU tensors; on a CUDA host the custom "
    "operators register for CUDA only",
)
def test_dual_moe_partials_reach_hc_or_are_summed(monkeypatch, seam):
    routed = torch.randn(3, 2560, dtype=torch.float16)
    shared = torch.randn(3, 2560, dtype=torch.float16)
    calls = []

    class Runner(model.MoERunner):
        shared_experts = object()

        def __init__(self):
            pass

        def can_defer_tp_reduce(self):
            return True

        def forward_tp_partials(self, hidden_states, router_logits):
            calls.append(router_logits)
            return shared, routed

    moe = model.Qwen4ExpSparseMoeBlock.__new__(model.Qwen4ExpSparseMoeBlock)
    nn.Module.__init__(moe)
    moe.experts = SimpleNamespace(runner=Runner())
    moe._prepare_expert_inputs = lambda x: (x, "logits")
    layer = seam.layer
    layer.mlp = moe
    out = layer._forward_mlp(routed, defer_tp_reduce=True, dual_moe_partials=True)
    assert isinstance(out, hc.HCTensorParallelPartial)
    assert out.value is shared and out.secondary is routed and calls == ["logits"]

    # Without an HC LL owner the pair is summed before the TP all-reduce.
    monkeypatch.setattr(hc, "get_tp_hc_ll", lambda: None)
    monkeypatch.setattr(hc, "tensor_model_parallel_all_reduce", lambda x: x)
    residual = torch.randn(3, 10240, dtype=torch.float16)
    injection = torch.randn(3, 4, dtype=torch.float16)
    weight = torch.ones(10240, dtype=torch.float16)
    pair = hc._hc_ll_combine_norm(shared, residual, injection, weight, 1e-6, 4, routed)
    single = hc._hc_ll_combine_norm(
        shared + routed, residual, injection, weight, 1e-6, 4
    )
    assert all(torch.equal(a, b) for a, b in zip(pair, single))


# ---------------------------------------------------------------------------
# Qwen4-35B-A3B (hidden 2048, rank 256): partials from the TP4 push route.
# ---------------------------------------------------------------------------
@pytest.fixture
def qwen4_seam(monkeypatch):
    return _build_seam(monkeypatch, 2048, 256)


def test_qwen4_pack_layout_and_rank_order():
    g = torch.Generator().manual_seed(23)
    down = torch.randn((272, 8192), dtype=torch.float16, generator=g)
    up = torch.randn((8192, 256), dtype=torch.float16, generator=g)
    lane_r = [(lane & 3) + (4 if lane & 16 else 0) for lane in range(32)]
    lane_q = [(lane >> 2) & 3 for lane in range(32)]
    for rank in range(4):
        wd = sm70_hcx.pack_down(down, rank)
        wu = sm70_hcx.pack_up(up, rank)
        assert wd.shape == (64, 6, 4, 2, 32, 8) and wd.is_contiguous()
        assert wu.shape == (64, 4, 4, 2, 32, 8) and wu.is_contiguous()
        for i, warp, s, hl, lane in [
            (0, 0, 0, 0, 0),
            (63, 5, 3, 1, 31),
            (17, 2, 1, 0, 9),
        ]:
            n = (warp >> 1) * 32 + lane_q[lane] * 8 + lane_r[lane]
            kl = ((warp & 1) * 4 + s) * 16 + hl * 8
            k = (kl // 32) * 2048 + 32 * i + kl % 32
            if n < 64:
                expected = down[rank * 64 + n, k : k + 8]
            elif rank == 3 and n < 68:
                expected = down[256 + n - 64, k : k + 8]
            else:
                expected = torch.zeros(8, dtype=torch.float16)
            torch.testing.assert_close(
                wd[i, warp, s, hl, lane], expected, rtol=0, atol=0
            )
        for i, warp, s, hl, lane in [
            (0, 0, 0, 0, 0),
            (63, 3, 3, 1, 31),
            (5, 1, 2, 1, 6),
        ]:
            row = lane_q[lane] * 2048 + 512 * rank + 8 * i + lane_r[lane]
            k = (warp * 4 + s) * 16 + hl * 8
            torch.testing.assert_close(
                wu[i, warp, s, hl, lane], up[row, k : k + 8], rtol=0, atol=0
            )


def _qwen4_producer(config, layer_idx, defer=True):
    producer = model.Qwen4ExpDecoderLayer.__new__(model.Qwen4ExpDecoderLayer)
    nn.Module.__init__(producer)
    producer.layer_idx = layer_idx
    producer._sm70_hc_ar = True
    producer.ple = None
    producer.mlp_hyper_connection = hc.GatedResidual(config)
    moe = model.Qwen4ExpSparseMoeBlock.__new__(model.Qwen4ExpSparseMoeBlock)
    nn.Module.__init__(moe)
    moe.experts = SimpleNamespace(
        runner=SimpleNamespace(can_defer_tp_reduce=lambda: defer)
    )
    producer.mlp = moe
    return producer


@pytest.mark.parametrize("enabled", [False, True])
def test_qwen4_push_route_seams(qwen4_seam, enabled):
    qwen4_seam.config.kernel_config.sm70_hcx = enabled
    producer = _qwen4_producer(qwen4_seam.module.config, 1)
    consumer = qwen4_seam.layer
    consumer.layer_idx = 2
    consumer._sm70_hc_ll_attn_partial = False
    consumer._sm70_hc_ar = True
    consumer.ple = None
    attn_hc = hc.GatedResidual(qwen4_seam.module.config)
    consumer.attn_hyper_connection = attn_hc

    model._prepare_sm70_hcx(qwen4_seam.config, [producer, consumer])

    static = qwen4_seam.config.compilation_config.static_forward_context
    assert qwen4_seam.config.kernel_config.sm70_hcx_active is enabled
    if not enabled:
        assert attn_hc._sm70_hcx_name is None
        assert qwen4_seam.module._sm70_hcx_name is None
        assert not static
        qwen4_seam.allocate.assert_not_called()
        return
    assert attn_hc._sm70_hcx_name == "qwen4exp.hcx.moe.1"
    assert qwen4_seam.module._sm70_hcx_name == "qwen4exp.hcx.attn.2"
    assert producer.mlp_hyper_connection._sm70_hcx_name == "qwen4exp.hcx.attn.1"
    assert set(static) == {
        "qwen4exp.hcx.attn.1",
        "qwen4exp.hcx.moe.1",
        "qwen4exp.hcx.attn.2",
    }
    for module in (attn_hc, qwen4_seam.module):
        assert module._hcx_down.shape == (64, 6, 4, 2, 32, 8)
        assert module._hcx_up.shape == (64, 4, 4, 2, 32, 8)
    assert qwen4_seam.allocate.call_count == 1


def test_qwen4_no_moe_seam_without_deferred_reduce(qwen4_seam):
    consumer = qwen4_seam.layer
    consumer.layer_idx = 2
    consumer._sm70_hc_ll_attn_partial = False
    consumer._sm70_hc_ar = False
    consumer.ple = None
    consumer.attn_hyper_connection = qwen4_seam.module
    producer = _qwen4_producer(qwen4_seam.module.config, 1, defer=False)
    model._prepare_sm70_hcx(qwen4_seam.config, [producer, consumer])
    # The producer's MoE output is reduced in place: no partial, no seam.
    assert qwen4_seam.module._sm70_hcx_name is None
    static = qwen4_seam.config.compilation_config.static_forward_context
    assert set(static) == {"qwen4exp.hcx.attn.1"}


@pytest.mark.skipif(
    torch.cuda.is_available(),
    reason="CPU-tensor routing test; the HCX kernel is covered by "
    "tests/kernels/test_sm70_hcx_h2048.py",
)
def test_qwen4_partial_has_one_consumer_across_m8_m9(monkeypatch, qwen4_seam):
    model._prepare_sm70_hcx(qwen4_seam.config, [qwen4_seam.layer])
    module = qwen4_seam.module
    assert module._sm70_hcx_name == "qwen4exp.hcx.attn.1"
    ctx = ForwardContext(
        qwen4_seam.config.compilation_config.static_forward_context,
        {},
        {},
        is_uniform_decode=True,
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    def push(p, secondary, r, i, w, e):
        return hc.hc_combine_norm(r, p * 4, i, w, e, 4)

    ca = SimpleNamespace(try_sm70_push_allreduce_hc_combine_norm=Mock(side_effect=push))
    monkeypatch.setattr(
        hc,
        "get_tp_group",
        lambda: SimpleNamespace(device_communicator=SimpleNamespace(ca_comm=ca)),
    )
    ar = Mock(side_effect=lambda p: p * 4)
    monkeypatch.setattr(hc, "tensor_model_parallel_all_reduce", ar)

    def native(*args):
        p, res, inj = args[0], args[2], args[3]
        h_out, b_out, i_out = args[8:11]
        assert (h_out.shape, b_out.shape) == ((p.shape[0], 8192), (p.shape[0], 2048))
        assert args[6] is module._hcx_down and args[7] is module._hcx_up
        h_out.copy_(res + 1)
        b_out.copy_(p + 2)
        i_out.copy_(inj + 3)

    qwen4_seam.native.side_effect = native
    # Run the op bodies: the registered ops have no CPU kernel on CUDA hosts.
    from vllm.models.qwen4_exp.nvidia import sm70_fp16_hc
    from vllm.models.qwen4_exp.nvidia.ops import hc as hc_ops

    for name, body in (
        ("qwen4exp_sm70_hcx_combine_and_mix", hc._hc_hcx_combine_and_mix),
        ("qwen4exp_sm70_hc_ll_combine_norm", hc._hc_ll_combine_norm),
        ("qwen4_exp_hc_silu", hc_ops._hc_silu),
        ("qwen4_exp_hc_gate_mix", hc_ops._hc_gate_mix),
        ("qwen4_exp_hc_combine", hc_ops._hc_combine),
        ("qwen4_exp_hc_combine_norm", hc_ops._hc_combine_norm),
        ("qwen38_sm70_fp16_fused_hc", sm70_fp16_hc._qwen38_sm70_fp16_fused_hc),
    ):
        monkeypatch.setattr(torch.ops.vllm, name, body, raising=False)
    g = torch.Generator().manual_seed(5)
    with torch.no_grad(), override_forward_context(ctx):
        for rows, hcx_hit in [(1, True), (8, True), (9, False), (8, True)]:
            p, r, i = (
                torch.randn(rows, w, generator=g, dtype=torch.float16).mul_(0.1)
                for w in (2048, 8192, 4)
            )
            native_calls = qwen4_seam.native.call_count
            push_calls = ca.try_sm70_push_allreduce_hc_combine_norm.call_count
            out = module.combine_and_mix(r, hc.HCTensorParallelPartial(p), i)
            # Exactly one of HCX and the push combine consumes the partial.
            assert qwen4_seam.native.call_count - native_calls == int(hcx_hit)
            assert (
                ca.try_sm70_push_allreduce_hc_combine_norm.call_count - push_calls
                == int(not hcx_hit)
            )
            if hcx_hit:
                for got, ref in zip(out, (r + 1, p + 2, i + 3), strict=True):
                    torch.testing.assert_close(got, ref, rtol=0, atol=0)
            else:
                h, xn = push(p, None, r, i, module.hc_norm.weight, 1e-6)
                b, inj = module._project(xn)
                for got, ref in zip(out, (h, b, inj), strict=True):
                    torch.testing.assert_close(got, ref, rtol=0, atol=0)
    ar.assert_not_called()


def test_qwen4_fake_output_width():
    partial = torch.empty(3, 2048, dtype=torch.float16, device="meta")
    residual = torch.empty(3, 8192, dtype=torch.float16, device="meta")
    injection = torch.empty(3, 4, dtype=torch.float16, device="meta")
    hidden, block, inject = hc._hc_hcx_combine_and_mix_fake(
        partial, residual, injection, "qwen4exp.hcx.attn.1"
    )
    assert (hidden.shape, block.shape, inject.shape) == (
        (3, 8192),
        (3, 2048),
        (3, 4),
    )
