# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import parallel_state
from vllm.model_executor.layers.fused_moe.experts.skinny_sm70_moe import (
    Nvfp4SkinnySm70Experts,
    _ScaleCaches,
)
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.fp8_sm70_moe import Fp8SM70MoEMethod
from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4FusedMoE
from vllm.models.qwen4_exp.nvidia import sm70_moe_decode as moe
from vllm.v1.worker.workspace import WorkspaceManager


@pytest.mark.parametrize(
    "quant,tp,hidden,skinny,sm70,expected",
    [
        ("modelopt_fp4", 4, 2048, True, True, True),
        ("modelopt_mixed", 4, 2048, True, True, True),
        ("fp8", 4, 2048, True, True, False),
        ("modelopt_fp4", 4, 2560, True, True, False),
        ("modelopt_fp4", 2, 2048, True, True, False),
        ("modelopt_fp4", 4, 2048, False, True, False),
        ("modelopt_fp4", 4, 2048, True, False, False),
    ],
)
def test_qwen4_block_candidate(monkeypatch, quant, tp, hidden, skinny, sm70, expected):
    monkeypatch.setattr(moe.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(moe.current_platform, "is_device_capability", lambda _: sm70)
    method = ModelOptNvFp4FusedMoE.__new__(ModelOptNvFp4FusedMoE)
    method.experts_cls = Nvfp4SkinnySm70Experts
    block = SimpleNamespace(
        tp_size=tp,
        n_routed_experts=256,
        experts=SimpleNamespace(
            quant_method=method,
            moe_config=SimpleNamespace(
                dp_size=1,
                ep_size=1,
                pcp_size=1,
                hidden_dim=hidden,
                intermediate_size_per_partition=128,
                experts_per_token=8,
            ),
        ),
        shared_expert=SimpleNamespace(
            gate_up_proj=SimpleNamespace(
                weight=torch.empty(256, 2048, device="meta"),
                quant_method=UnquantizedLinearMethod(),
            ),
            down_proj=SimpleNamespace(
                weight=torch.empty(2048, 128, device="meta"),
                quant_method=UnquantizedLinearMethod(),
            ),
        ),
    )
    config = SimpleNamespace(
        kernel_config=SimpleNamespace(sm70_skinny_moe=skinny),
        model_config=SimpleNamespace(quantization=quant, dtype=torch.float16),
        lora_config=None,
    )
    assert moe.is_candidate(block, config) is expected


def test_qwen4_q8_draft_opt_in_preserves_qpn8_fallback(monkeypatch):
    monkeypatch.setattr(moe.current_platform, "is_device_capability", lambda _: True)
    monkeypatch.setattr(moe, "_standard_decode_enabled", lambda: True)
    for name in (
        "qwen38_router_shared_up_batch_fp32_sm70_out",
        "qwen38_shared_down_gated_sm70_out",
    ):
        monkeypatch.setattr(torch.ops._C, name, object(), raising=False)
    monkeypatch.setattr(moe.envs, "VLLM_SM70_QWEN4_FP8_MOE_FUSED_DECODE", False)

    block = torch.nn.Module()
    block.tp_size, block.n_routed_experts = 4, 256
    block.gate = SimpleNamespace(prefix="mtp.layers.40.mlp.gate")
    method = moe.MTPQ80MoEMethod.__new__(moe.MTPQ80MoEMethod)
    runner = moe.MoERunner.__new__(moe.MoERunner)
    torch.nn.Module.__init__(runner)
    runner.can_defer_tp_reduce = lambda: True
    runner.routed_scaling_factor = 1.0
    runner.router = moe.FusedTopKRouter(top_k=8, global_num_experts=256)
    block.experts = SimpleNamespace(
        runner=runner,
        quant_method=method,
        moe_config=SimpleNamespace(
            dp_size=1,
            ep_size=1,
            pcp_size=1,
            hidden_dim=2048,
            intermediate_size_per_partition=128,
        ),
    )
    up = torch.empty(256, 2048, dtype=torch.float16, device="meta")
    down = torch.empty(2048, 128, dtype=torch.float16, device="meta")
    block.shared_expert = SimpleNamespace(
        gate_up_proj=SimpleNamespace(weight=up, quant_method=UnquantizedLinearMethod()),
        down_proj=SimpleNamespace(weight=down, quant_method=UnquantizedLinearMethod()),
    )
    config = SimpleNamespace(
        kernel_config=SimpleNamespace(sm70_skinny_moe=False),
        model_config=SimpleNamespace(dtype=torch.float16),
        lora_config=None,
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    moe.register_q8_draft(block, config)
    assert not config.compilation_config.static_forward_context

    config.kernel_config.sm70_skinny_moe = True
    moe.register_q8_draft(block, config)
    moe.prepare_q8_draft_shared(block)
    assert block._sm70_q8_draft_shared_up.shape == (8, 128, 2, 32, 8)
    assert block._sm70_q8_draft_shared_down.dtype == torch.float16
    block.shared_expert.gate_up_proj.weight = up.to(torch.int8)
    block.shared_expert.down_proj.weight = down.to(torch.int8)
    assert block._sm70_q8_draft_shared_up.dtype == torch.float16
    assert block._sm70_q8_draft_shared_down.dtype == torch.float16

    name = block._sm70_moe_decode_name
    ctx = SimpleNamespace(
        no_compile_layers=config.compilation_config.static_forward_context,
        additional_kwargs={"sm70_qsa_draft_decode": True},
    )
    monkeypatch.setattr(moe, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(moe, "_q8_draft_output", lambda *_: "fused")
    monkeypatch.setattr(
        moe.Qwen3NextSparseMoeBlock, "forward", lambda *_, **__: "original"
    )
    for rows in (1, 4, 5, 9, 16):
        x = torch.empty(rows, 2048, device="meta", dtype=torch.float16)
        assert moe._forward(x, name) == "fused"
    x = torch.empty(17, 2048, device="meta", dtype=torch.float16)
    assert moe._forward(x, name) == "original"
    ctx.additional_kwargs.clear()
    assert moe._forward(x[:4], name) == "original"


@pytest.mark.parametrize(
    "clamp,corrected,expected",
    [(None, False, True), (7.0, False, False), (None, True, False)],
)
def test_loaded_experts_admission(clamp, corrected, expected):
    runner = moe.MoERunner.__new__(moe.MoERunner)
    torch.nn.Module.__init__(runner)
    runner.can_defer_tp_reduce = lambda: True
    runner.routed_scaling_factor = 1.0
    runner.router = (
        SimpleNamespace(e_score_correction_bias=torch.ones(256))
        if corrected
        else moe.FusedTopKRouter(top_k=8, global_num_experts=256)
    )
    experts = Nvfp4SkinnySm70Experts.__new__(Nvfp4SkinnySm70Experts)
    experts.quant_config = SimpleNamespace(gemm1_clamp_limit=clamp)
    layer = SimpleNamespace(
        runner=runner,
        quant_method=SimpleNamespace(moe_kernel=SimpleNamespace(fused_experts=experts)),
        activation=moe.MoEActivation.SILU,
        w13_weight=torch.empty(256, 256, 1024, dtype=torch.uint8, device="meta"),
        w2_weight=torch.empty(256, 2048, 64, dtype=torch.uint8, device="meta"),
    )
    assert moe._loaded_experts(SimpleNamespace(experts=layer)) is (
        experts if expected else None
    )


@pytest.mark.parametrize(
    "rows,uniform,prefill,enabled,loaded,expected",
    [
        (4, True, None, True, True, True),
        (8, True, None, True, True, True),
        (12, False, False, True, True, True),
        (40, True, None, True, True, True),
        (65, True, None, True, True, False),
        (4, False, True, True, True, False),
        (4, False, None, True, True, False),
        (4, True, None, False, True, False),
        (4, True, None, True, False, False),
    ],
)
def test_qwen4_forward_or_original(
    monkeypatch, rows, uniform, prefill, enabled, loaded, expected
):
    name = "layers.0.mlp"
    x = torch.empty(rows, 2048, dtype=torch.float16)
    local, reduced, fallback = (torch.empty_like(x) for _ in range(3))
    runner = moe.MoERunner.__new__(moe.MoERunner)
    torch.nn.Module.__init__(runner)
    runner._encode_layer_name = lambda: "from_forward_context"
    block = SimpleNamespace(experts=SimpleNamespace(runner=runner))
    context = SimpleNamespace(
        no_compile_layers={name: block},
        is_uniform_decode=uniform,
        additional_kwargs={} if prefill is None else {"qsa_has_prefill": prefill},
    )
    calls = []

    def consume(name):
        assert name == "from_forward_context"
        calls.append("layer")

    def run(input_, block_, experts):
        assert input_ is x and block_ is block and experts is loaded
        calls.append("local")
        return local

    def reduce(input_, width):
        assert input_ is local and width == 2048
        calls.append("tp")
        return reduced

    def original(block_, input_, reduce_results=True):
        assert block_ is block and input_ is x and reduce_results
        calls.append("original")
        return fallback

    monkeypatch.setattr(moe, "get_forward_context", lambda: context)
    monkeypatch.setattr(moe, "get_layer_from_name", consume)
    monkeypatch.setattr(moe, "_enabled", lambda: enabled)
    monkeypatch.setattr(moe, "_loaded_experts", lambda _: loaded or None)
    monkeypatch.setattr(moe, "_local_output", run)
    monkeypatch.setattr(runner, "_maybe_reduce_final_output", reduce)
    monkeypatch.setattr(moe.Qwen3NextSparseMoeBlock, "forward", original)
    assert moe._forward(x, name) is (reduced if expected else fallback)
    assert calls == (["layer", "local", "tp"] if expected else ["original"])


@pytest.mark.parametrize(
    "rows,fused_projection,first",
    [
        (1, True, ["joint"]),
        (4, True, ["joint"]),
        (5, True, ["joint"]),
        (8, True, ["joint"]),
        (10, True, ["joint"]),
        (12, True, ["joint"]),
        (15, True, ["joint"]),
        (16, True, ["joint"]),
        (17, True, ["joint"]),
        (24, True, ["joint"]),
        (32, True, ["joint"]),
        (40, True, ["joint"]),
        (48, True, ["joint"]),
        (64, True, ["joint"]),
    ],
)
def test_qwen4_native_stage_order(monkeypatch, rows, fused_projection, first):
    manager = WorkspaceManager(torch.device("cpu"))
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(moe, "current_workspace_manager", lambda: manager)
    reserved = moe._workspace(moe.MAX_ROWS)
    manager.lock()
    calls = []
    # A stand-in namespace: on a host with the built extension the real
    # operators would otherwise answer for the ones this test leaves out.
    native = SimpleNamespace()
    monkeypatch.setattr(torch.ops, "_C", native, raising=False)
    for name, label in (
        ("qwen38_dense_batch_sm70_out", "router"),
        ("qwen38_shared_up_batch_fp32_sm70_out", "shared_up"),
        ("silu_and_mul", "silu"),
    ):
        monkeypatch.setattr(
            native, name, lambda *args, label=label: calls.append(label), raising=False
        )
    joint = "qwen38_router_shared_up_batch_fp32_sm70_out"
    if fused_projection:
        monkeypatch.setattr(
            native, joint, lambda *args: calls.append("joint"), raising=False
        )

    def plan(weights, perm, gids, goff, logits):
        assert logits.shape == (rows, 256)
        assert weights.dtype == torch.float32 and weights.shape == (rows, 8)
        assert all(t.dtype == torch.int32 for t in (perm, gids, goff))
        assert (perm.numel(), gids.numel(), goff.numel()) == (
            8 * rows,
            8 * rows,
            8 * rows + 1,
        )
        assert logits.data_ptr() == reserved[0].data_ptr()
        calls.append("plan")

    def w13(*args):
        assert args[7] == 8 and args[8].shape == (8 * rows, 128)
        assert args[9:] == (
            rows,
            4
            if 20 <= rows <= 28 or rows >= 53
            else 8
            if 6 <= rows <= 12 or 29 <= rows <= 52
            else 16,
            0,
        )
        calls.append("w13_silu")

    def w2(out, inter, *args):
        assert out.shape == (rows, 2048) and inter.shape == (8 * rows, 128)
        assert args[-4].shape == (rows, 128)
        assert args[-3].shape == (2048, 128) and args[-2].shape == (1, 2048)
        calls.append("w2_reduce_shared")

    def w2_f32(*args):
        assert args[9].shape == (rows, 2048)
        assert args[9].data_ptr() == reserved[7].data_ptr()
        calls.append("w2_reduce_f32")

    def shared_f32(out, x, act, down, gate, scratch):
        assert scratch.data_ptr() == reserved[7].data_ptr()
        calls.append("shared_add")

    monkeypatch.setattr(
        native, "skinny_moe_qpn_w2_reduce_f32_sm70", w2_f32, raising=False
    )
    monkeypatch.setattr(
        native, "qwen38_shared_down_gated_add_f32_sm70_out", shared_f32, raising=False
    )
    monkeypatch.setattr(
        torch.ops.vllm_sm70_router, "select_and_plan_e256_k8", plan, raising=False
    )
    monkeypatch.setattr(native, "skinny_moe_qpn_w13_silu_sm70", w13, raising=False)
    monkeypatch.setattr(
        native, "skinny_moe_qpn_w2_reduce_shared_sm70", w2, raising=False
    )
    x = torch.zeros(rows, 2048, dtype=torch.float16)
    fp16 = dict(dtype=torch.float16)
    block = SimpleNamespace(
        gate=SimpleNamespace(weight=torch.zeros((256, 2048), **fp16)),
        shared_expert_gate=SimpleNamespace(weight=torch.empty((1, 2048), **fp16)),
        shared_expert=SimpleNamespace(
            gate_up_proj=SimpleNamespace(weight=torch.zeros((256, 2048), **fp16)),
            down_proj=SimpleNamespace(weight=torch.empty((2048, 128), **fp16)),
        ),
        experts=SimpleNamespace(w13_weight=None, w2_weight=None),
        _sm70_moe_shared_up=None,
    )
    experts = Nvfp4SkinnySm70Experts.__new__(Nvfp4SkinnySm70Experts)
    experts._scale_mode = 0
    experts._scale_caches = _ScaleCaches(
        [], [], torch.empty(0), torch.empty(0), torch.empty(0), torch.empty(0)
    )
    assert moe._local_output(x, block, experts).shape == x.shape
    final = ["w2_reduce_shared"] if rows <= 40 else ["w2_reduce_f32", "shared_add"]
    assert calls == [*first, "plan", "w13_silu", *final]
    packed = block._sm70_moe_shared_up
    assert packed.shape == (8, 128, 2, 32, 8)
    block.shared_expert.gate_up_proj.weight.fill_(1)
    moe.refresh_shared_up(block)
    assert block._sm70_moe_shared_up is packed
    assert torch.all(packed == 1)


@pytest.mark.parametrize("rows", [17, 24, 32, 48, 64])
def test_qwen4_project_joint_covers_64_rows(monkeypatch, rows):
    calls = []
    native = SimpleNamespace(
        qwen38_router_shared_up_batch_fp32_sm70_out=lambda logits, act, x, *_: (
            calls.append((logits.shape, act.shape, x.shape))
        )
    )
    monkeypatch.setattr(torch.ops, "_C", native, raising=False)
    x = torch.zeros(rows, 2048, dtype=torch.float16)
    logits = torch.empty(rows, 256, dtype=torch.float16)
    act = torch.empty(rows, 128, dtype=torch.float16)
    moe._project(x, None, None, None, logits, act, None, None)
    assert calls == [((rows, 256), (rows, 128), (rows, 2048))]


@pytest.fixture
def fp8_block():
    runner = moe.MoERunner.__new__(moe.MoERunner)
    torch.nn.Module.__init__(runner)
    runner.can_defer_tp_reduce = lambda: True
    runner.routed_scaling_factor = 1.0
    runner.router = moe.FusedTopKRouter(top_k=8, global_num_experts=256)
    runner._encode_layer_name = lambda: "from_forward_context"
    return SimpleNamespace(
        tp_size=4,
        experts=SimpleNamespace(
            moe_config=SimpleNamespace(dp_size=1, ep_size=1, pcp_size=1),
            quant_method=Fp8SM70MoEMethod.__new__(Fp8SM70MoEMethod),
            sm70_fp8_fused_decode=True,
            runner=runner,
            activation=moe.MoEActivation.SILU,
            swiglu_limit=None,
            w13_strided_ptrs_w=object(),
            w13_strided_ptrs_s=object(),
            sm70_fp8_moe_batched_w13_per_expert_dispatch=False,
            w2_tm_weight=object(),
            w2_tm_scales=object(),
        ),
        gate=SimpleNamespace(weight=torch.empty(256, 2048, device="meta")),
        shared_expert_gate=SimpleNamespace(weight=torch.empty(1, 2048, device="meta")),
        shared_expert=SimpleNamespace(
            gate_up_proj=SimpleNamespace(
                weight=torch.empty(256, 2048, device="meta"),
                quant_method=UnquantizedLinearMethod(),
                _sm70_mtp_shared_packed=torch.empty(8, 128, 2, 32, 8, device="meta"),
            ),
            down_proj=SimpleNamespace(
                weight=torch.empty(2048, 128, device="meta"),
                quant_method=UnquantizedLinearMethod(),
            ),
        ),
    )


def test_qwen4_fp8_block_candidate_requires_loaded_layout_and_new_ops(
    monkeypatch, fp8_block
):
    monkeypatch.setattr(moe.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(moe.current_platform, "is_device_capability", lambda _: True)
    monkeypatch.setattr(moe, "_standard_decode_enabled", lambda: True)
    monkeypatch.setattr(moe, "_sm70_native_router_available", lambda: True)
    monkeypatch.setattr(moe.envs, "VLLM_SM70_QWEN4_FP8_MOE_FUSED_DECODE", True)
    native = SimpleNamespace()
    monkeypatch.setattr(torch.ops, "_C", native, raising=False)
    for name in (
        "fp8_moe_indexed_gated_w13_sm70_out",
        "qwen38_dense_batch_sm70_out",
        "qwen38_shared_up_batch_fp32_sm70_out",
    ):
        monkeypatch.setattr(native, name, object(), raising=False)
    monkeypatch.setattr(
        torch.ops.vllm_sm70_router,
        "select_and_plan_e256_k8_dense",
        object(),
        raising=False,
    )
    shared_w2 = "fp8_moe_w2_batch_reduce_shared_sm70_out"
    config = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.float16),
        lora_config=None,
        is_speculative_draft=False,
    )
    assert not moe.is_fp8_candidate(fp8_block, config)
    monkeypatch.setattr(native, shared_w2, object(), raising=False)
    assert moe.is_fp8_candidate(fp8_block, config)
    monkeypatch.setattr(moe.envs, "VLLM_SM70_QWEN4_FP8_MOE_FUSED_DECODE", False)
    assert not moe.is_fp8_candidate(fp8_block, config)
    monkeypatch.setattr(moe.envs, "VLLM_SM70_QWEN4_FP8_MOE_FUSED_DECODE", True)
    fp8_block.experts.sm70_fp8_fused_decode = False
    assert not moe.is_fp8_candidate(fp8_block, config)


@pytest.mark.parametrize("rows", [1, 4, 16])
def test_qwen4_fp8_stage_order_and_workspace(monkeypatch, fp8_block, rows):
    manager = WorkspaceManager(torch.device("cpu"))
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(moe, "current_workspace_manager", lambda: manager)
    monkeypatch.setattr(moe, "_fp8_enabled", lambda: True)
    tuned: list[object] = []
    monkeypatch.setattr(moe, "_tune_fp8_indexed_w13", tuned.append)
    moe.reserve_capture_workspace(fp8_block)
    assert tuned == [fp8_block]
    manager.lock()
    moe._fp8_workspace(64)

    calls = []
    native = SimpleNamespace()
    monkeypatch.setattr(torch.ops, "_C", native, raising=False)
    for label, name in (
        ("joint", "qwen38_router_shared_up_batch_fp32_sm70_out"),
        ("router", "qwen38_dense_batch_sm70_out"),
        ("up", "qwen38_shared_up_batch_fp32_sm70_out"),
    ):
        monkeypatch.setattr(
            native, name, lambda *args, label=label: calls.append(label), raising=False
        )

    def plan(weights, offsets, input_rows, inverse, logits):
        assert weights.shape == (rows, 8) and weights.dtype == torch.float32
        assert logits.shape == (rows, 256)
        assert offsets.shape == (257,)
        assert input_rows.shape == inverse.shape == (rows * 8,)
        assert all(t.dtype == torch.int32 for t in (offsets, input_rows, inverse))
        calls.append("plan")

    def w13(inter, x, input_rows, offsets, *weight_args):
        assert inter.shape == (rows * 8, 128) and x.shape == (rows, 2048)
        assert input_rows.shape == (rows * 8,) and offsets.shape == (257,)
        assert weight_args[-1] is False
        calls.append("w13")

    def w2(out, inter, w, scales, offsets, inverse, weights, x, act, down, gate):
        assert out.shape == x.shape == (rows, 2048)
        assert act.shape == (rows, 128) and inter.shape == (rows * 8, 128)
        assert down is fp8_block.shared_expert.down_proj.weight
        assert gate is fp8_block.shared_expert_gate.weight
        calls.append("w2_shared")

    monkeypatch.setattr(
        torch.ops.vllm_sm70_router,
        "select_and_plan_e256_k8_dense",
        plan,
        raising=False,
    )
    monkeypatch.setattr(
        native, "fp8_moe_indexed_gated_w13_sm70_out", w13, raising=False
    )
    monkeypatch.setattr(
        native, "fp8_moe_w2_batch_reduce_shared_sm70_out", w2, raising=False
    )
    assert moe._fp8_local_output(
        torch.empty(rows, 2048, dtype=torch.float16), fp8_block
    ).shape == (rows, 2048)
    first = ["joint"]
    assert calls == [*first, "plan", "w13", "w2_shared"]


def test_qwen4_fp8_w13_is_measured_for_every_decode_width(monkeypatch, fp8_block):
    fp8_block.gate = SimpleNamespace(weight=torch.empty(256, 2048))
    monkeypatch.setattr(moe, "_fp8_w13_tuned_devices", set())
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda *args: None)
    seen: list[int] = []

    def w13(inter, x, input_rows, offsets, ptrs_w, ptrs_s, per_expert):
        rows = x.shape[0]
        slots = rows * 8
        assert inter.shape == (slots, 128) and input_rows.shape == (slots,)
        assert input_rows.dtype == offsets.dtype == torch.int32
        assert offsets[0] == 0 and offsets[-1] == slots
        # Grouped by expert; each token's eight slots go to distinct experts.
        experts = torch.repeat_interleave(torch.arange(256), offsets.diff())
        pairs = set(zip(input_rows.tolist(), experts.tolist()))
        assert len(pairs) == slots and int(input_rows.max()) == rows - 1
        assert ptrs_w is fp8_block.experts.w13_strided_ptrs_w and per_expert is False
        seen.append(rows)

    native = SimpleNamespace(fp8_moe_indexed_gated_w13_sm70_out=w13)
    monkeypatch.setattr(torch.ops, "_C", native, raising=False)
    monkeypatch.setattr(
        parallel_state, "get_tp_group", lambda: SimpleNamespace(world_size=1)
    )
    moe._tune_fp8_indexed_w13(fp8_block)
    moe._tune_fp8_indexed_w13(fp8_block)  # once per device
    assert seen == list(range(1, moe.MAX_ROWS + 1))


@pytest.mark.parametrize("rank,payload", [(0, b"lut"), (1, b"lut"), (1, None)])
def test_qwen4_fp8_w13_followers_import_the_leader_plan(
    monkeypatch, fp8_block, rank, payload
):
    from vllm.model_executor.warmup import awq_sm70_warmup as warmup

    fp8_block.gate = SimpleNamespace(weight=torch.empty(256, 2048))
    monkeypatch.setattr(moe, "_fp8_w13_tuned_devices", set())
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda *args: None)
    events: list[object] = []

    def export(device):
        events.append("export")
        return payload, 1

    native = SimpleNamespace(
        fp8_moe_indexed_gated_w13_sm70_out=lambda *args: events.append("measure")
    )
    monkeypatch.setattr(torch.ops, "_C", native, raising=False)
    monkeypatch.setattr(warmup, "_export_lut_bytes", export)
    monkeypatch.setattr(
        warmup,
        "_import_lut_bytes",
        lambda device, data: events.append(("import", data)),
    )

    def broadcast(obj, src):
        assert src == 0
        events.append("broadcast")
        return payload

    group = SimpleNamespace(
        world_size=4,
        rank_in_group=rank,
        broadcast_object=broadcast,
        barrier=lambda: events.append("barrier"),
    )
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: group)
    moe._tune_fp8_indexed_w13(fp8_block)
    measured: list[object] = ["measure"] * moe.MAX_ROWS
    expected: list[object]
    if rank == 0:
        expected = [*measured, "export", "broadcast", "barrier"]
    elif payload is None:
        expected = ["broadcast", *measured, "barrier"]
    else:
        expected = ["broadcast", ("import", payload), "barrier"]
    assert events == expected


@pytest.mark.parametrize(
    "rows,mode,uniform,prefill,expected",
    [
        (4, CUDAGraphMode.FULL, True, None, True),
        (16, CUDAGraphMode.NONE, False, False, True),
        (17, CUDAGraphMode.FULL, True, None, True),
        (24, CUDAGraphMode.FULL, True, None, True),
        (32, CUDAGraphMode.FULL, True, None, True),
        (48, CUDAGraphMode.FULL, True, None, True),
        (64, CUDAGraphMode.FULL, True, None, True),
        (65, CUDAGraphMode.NONE, False, False, False),
        (4, CUDAGraphMode.NONE, False, True, False),
        (4, CUDAGraphMode.PIECEWISE, False, False, False),
    ],
)
def test_qwen4_fp8_forward_or_original(
    monkeypatch, fp8_block, rows, mode, uniform, prefill, expected
):
    calls = []
    runner = fp8_block.experts.runner
    monkeypatch.setattr(
        moe,
        "get_forward_context",
        lambda: SimpleNamespace(
            no_compile_layers={"mlp": fp8_block},
            cudagraph_runtime_mode=mode,
            is_uniform_decode=uniform,
            additional_kwargs={} if prefill is None else {"qsa_has_prefill": prefill},
        ),
    )
    monkeypatch.setattr(moe, "_enabled", lambda: False)
    monkeypatch.setattr(moe, "_fp8_enabled", lambda: True)
    monkeypatch.setattr(moe, "get_layer_from_name", lambda _: calls.append("layer"))

    def local(x, block):
        assert x.shape == (rows, 2048)
        calls.append("local")
        return x

    def reduce(x, width):
        assert width == 2048
        calls.append("tp")
        return x

    def original(block, x, reduce_results=True):
        assert reduce_results
        calls.append("original")
        return x

    monkeypatch.setattr(moe, "_fp8_local_output", local)
    monkeypatch.setattr(runner, "_maybe_reduce_final_output", reduce)
    monkeypatch.setattr(moe.Qwen3NextSparseMoeBlock, "forward", original)
    x = torch.empty(rows, 2048, dtype=torch.float16)
    assert moe._forward(x, "mlp") is x
    assert calls == (["layer", "local", "tp"] if expected else ["original"])


def test_qwen4_fp8_rejects_clamp_and_corrected_router(fp8_block):
    layer = fp8_block.experts
    assert moe._fp8_runner(fp8_block) is layer.runner
    layer.swiglu_limit = 7.0
    assert moe._fp8_runner(fp8_block) is None
    layer.swiglu_limit = None
    layer.runner.router = SimpleNamespace(e_score_correction_bias=torch.ones(256))
    assert moe._fp8_runner(fp8_block) is None


@pytest.mark.parametrize("rows", [17, 24, 32, 48, 64])
def test_qwen4_wide_decode_runs_once(monkeypatch, fp8_block, rows):
    runner = fp8_block.experts.runner
    ctx = SimpleNamespace(
        no_compile_layers={"mlp": fp8_block},
        cudagraph_runtime_mode=CUDAGraphMode.FULL,
        is_uniform_decode=True,
        additional_kwargs={},
    )
    monkeypatch.setattr(moe, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(moe, "get_layer_from_name", lambda _: None)
    monkeypatch.setattr(moe, "_enabled", lambda: True)
    monkeypatch.setattr(moe, "_loaded_experts", lambda _: object())
    calls = []

    def run(x, block, experts):
        calls.append(x.shape[0])
        return x + 1

    monkeypatch.setattr(moe, "_local_output", run)
    reductions = []

    def reduce(x, _):
        reductions.append(1)
        return x

    monkeypatch.setattr(runner, "_maybe_reduce_final_output", reduce)
    x = torch.arange(rows * 2048, dtype=torch.float32).reshape(rows, 2048).half()
    result = moe._forward(x, "mlp")
    assert torch.equal(result, x + 1)
    assert calls == [rows]
    assert reductions == [1]
