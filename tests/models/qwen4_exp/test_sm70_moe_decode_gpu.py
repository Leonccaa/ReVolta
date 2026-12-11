# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.skinny_sm70_moe import (
    Nvfp4SkinnySm70Experts,
    _ScaleCaches,
    qpn_prepack,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    break_fp4_bytes,
)
from vllm.models.qwen4_exp.nvidia import sm70_moe_decode as moe
from vllm.v1.worker.workspace import WorkspaceManager

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
    reason="Requires SM70 native MoE",
)


@pytest.fixture
def fp32_reductions():
    # A property outside the instance __dict__: assign it, do not monkeypatch.
    matmul = torch.backends.cuda.matmul
    previous = matmul.allow_fp16_reduced_precision_reduction
    matmul.allow_fp16_reduced_precision_reduction = False
    yield
    matmul.allow_fp16_reduced_precision_reduction = previous


@torch.inference_mode()
@pytest.mark.parametrize("rows", [4, 8, 16, 17, 24, 25, 32, 40, 41, 48, 64])
def test_qwen4_block_matches_stepwise_skinny(monkeypatch, fp32_reductions, rows):
    assert moe._enabled()
    device = torch.device("cuda")
    manager = WorkspaceManager(device)
    monkeypatch.setattr(moe, "current_workspace_manager", lambda: manager)
    moe._workspace(moe.MAX_ROWS, 128)
    manager.lock()
    gen = torch.Generator(device=device).manual_seed(43)

    def fp16(shape, std):
        return torch.randn(shape, generator=gen, device=device).mul_(std).half()

    def codes(shape):
        # Generate directly in the fragment layout consumed by both arms.
        return torch.randint(
            256, shape, generator=gen, device=device, dtype=torch.uint8
        )

    def scales(shape):
        return torch.randint(
            53, 59, shape, generator=gen, device=device, dtype=torch.uint8
        )

    w13 = codes((256, 256, 1024))
    w2 = codes((256, 2048, 64))
    router_w = fp16((256, 2048), 0.03)
    up_w = fp16((256, 2048), 0.03)
    down_w = fp16((2048, 128), 0.03)
    gate_w = fp16((1, 2048), 0.03)
    shared = SimpleNamespace(
        gate_up_proj=SimpleNamespace(weight=up_w),
        down_proj=SimpleNamespace(weight=down_w),
    )
    block = SimpleNamespace(
        gate=SimpleNamespace(weight=router_w),
        shared_expert_gate=SimpleNamespace(weight=gate_w),
        shared_expert=shared,
        experts=SimpleNamespace(w13_weight=w13, w2_weight=w2),
        _sm70_moe_shared_up=None,
    )
    moe._packed_shared_up(block, shared)
    experts = Nvfp4SkinnySm70Experts.__new__(Nvfp4SkinnySm70Experts)
    experts.quant_config = SimpleNamespace(gemm1_clamp_limit=None)
    experts._scale_mode = 0
    experts._scale_caches = _ScaleCaches(
        [],
        [],
        torch.full((256,), 2**-6, device=device, dtype=torch.float32),
        torch.full((256,), 2**-5, device=device, dtype=torch.float32),
        scales((256, 256, 128)),
        scales((256, 2048, 8)),
    )

    def ordinary_skinny(x):
        weights, ids, _ = fused_topk(x, F.linear(x, router_w), 8, True)
        routed = torch.empty_like(x)
        experts._apply_grouped(
            routed, x, w13, w2, weights, ids, MoEActivation.SILU, None, False
        )
        gate, up = F.linear(x, up_w).chunk(2, dim=-1)
        shared_output = F.linear(F.silu(gate) * up, down_w)
        return routed + shared_output * F.linear(x, gate_w).sigmoid()

    runner = moe.MoERunner.__new__(moe.MoERunner)
    torch.nn.Module.__init__(runner)
    runner._encode_layer_name = lambda: "mlp"
    block.experts.runner = runner
    monkeypatch.setattr(moe, "_loaded_experts", lambda _: experts)
    monkeypatch.setattr(moe, "get_layer_from_name", lambda _: None)
    monkeypatch.setattr(
        moe,
        "get_forward_context",
        lambda: SimpleNamespace(
            no_compile_layers={"mlp": block},
            is_uniform_decode=True,
            additional_kwargs={},
        ),
    )
    x = fp16((rows, 2048), 0.5)
    expected = ordinary_skinny(x)
    actual = moe._forward(x, "mlp", reduce_results=False)
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=1e-2)
    if rows == 4:
        padded = moe._local_output(torch.cat((x, x[:1])), block, experts)
        # Five rows select the original W13 epilogue with the same split-K.
        torch.testing.assert_close(actual, padded[:rows], atol=0, rtol=0)
    graph = torch.cuda.CUDAGraph()
    torch.accelerator.synchronize()
    with torch.cuda.graph(graph):
        captured = moe._forward(x, "mlp", reduce_results=False)
    x.mul_(0.875)
    graph.replay()
    torch.testing.assert_close(captured, ordinary_skinny(x), atol=2e-3, rtol=1e-2)


@torch.inference_mode()
@pytest.mark.parametrize("rows", [8, 16, 17, 24, 25, 32, 40, 41, 48, 64])
def test_w2_shared_matches_torch_and_graph(fp32_reductions, rows):
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(42)
    codes = torch.randint(
        256, (2048, 64), device=device, dtype=torch.uint8, generator=gen
    )
    scales = torch.randint(
        53, 59, (2048, 8), device=device, dtype=torch.uint8, generator=gen
    )
    weight = (
        break_fp4_bytes(codes, torch.float32)
        * scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=1)
        * 2**-5
    )
    packed, packed_scales = qpn_prepack(codes, scales)
    global_scale = torch.tensor([2**-5], device=device)
    inter = torch.randn((rows * 8, 128), device=device, generator=gen).half() * 0.1
    x = torch.randn((rows, 2048), device=device, generator=gen).half() * 0.1
    act = torch.randn((rows, 128), device=device, generator=gen).half() * 0.1
    down = torch.randn((2048, 128), device=device, generator=gen).half() * 0.03
    gate = torch.randn((1, 2048), device=device, generator=gen).half() * 0.03
    weights = torch.rand((rows, 8), device=device, generator=gen)
    weights /= weights.sum(dim=1, keepdim=True)
    perm = torch.arange(rows * 8, device=device, dtype=torch.int32)
    gids = torch.zeros(rows * 8, device=device, dtype=torch.int32)
    goff = torch.full((rows * 8 + 1,), rows * 8, device=device, dtype=torch.int32)
    goff[0] = 0
    out = torch.empty_like(x)
    split_out = torch.empty_like(x)
    routed_f32 = torch.zeros_like(x, dtype=torch.float32)

    def run_split():
        torch.ops._C.skinny_moe_qpn_w2_reduce_f32_sm70(
            inter,
            packed,
            packed_scales,
            global_scale,
            perm,
            gids,
            goff,
            weights,
            8,
            routed_f32,
            rows,
            0,
        )
        torch.ops._C.qwen38_shared_down_gated_add_f32_sm70_out(
            split_out, x, act, down, gate, routed_f32
        )

    def run():
        torch.ops._C.skinny_moe_qpn_w2_reduce_shared_sm70(
            out,
            inter,
            packed,
            packed_scales,
            global_scale,
            weights,
            perm,
            gids,
            goff,
            x,
            act,
            down,
            gate,
            0,
        )

    def reference():
        routed = (inter.float() @ weight.T).half().float().view(rows, 8, 2048)
        routed = (routed * weights[:, :, None]).sum(dim=1).half()
        shared = (act.float() @ down.float().T).half()
        gate_value = (x.float() @ gate.float().T).half().float().sigmoid().half()
        return (routed.float() + (shared * gate_value).float()).half()

    run()
    run_split()
    torch.testing.assert_close(out, reference(), atol=2e-3, rtol=1e-2)
    torch.testing.assert_close(split_out, reference(), atol=2e-3, rtol=1e-2)
    torch.testing.assert_close(split_out, out, atol=2e-3, rtol=1e-2)
    graph = torch.cuda.CUDAGraph()
    torch.accelerator.synchronize()
    with torch.cuda.graph(graph):
        run()
        run_split()
    inter.mul_(0.875)
    graph.replay()
    torch.testing.assert_close(out, reference(), atol=2e-3, rtol=1e-2)
    torch.testing.assert_close(split_out, reference(), atol=2e-3, rtol=1e-2)
    torch.testing.assert_close(split_out, out, atol=2e-3, rtol=1e-2)


@torch.inference_mode()
@pytest.mark.parametrize(
    "inter,rows",
    [(128, rows) for rows in (8, 16, 17, 24, 32, 40, 41, 48, 64)]
    + [(256, rows) for rows in (1, 8, 16, 17, 24, 32, 40, 41, 48, 64)],
)
def test_full_nvfp4_moe_matches_torch(monkeypatch, fp32_reductions, inter, rows):
    device = torch.device("cuda")
    manager = WorkspaceManager(device)
    monkeypatch.setattr(moe, "current_workspace_manager", lambda: manager)
    moe._workspace(moe.MAX_ROWS, inter)
    manager.lock()
    gen = torch.Generator(device=device).manual_seed(73)

    def random_half(shape, scale):
        return (torch.randn(shape, device=device, generator=gen) * scale).half()

    def expert_weight(n, k, global_scale):
        codes = torch.randint(
            256, (n, k // 2), device=device, dtype=torch.uint8, generator=gen
        )
        scales = torch.randint(
            53, 59, (n, k // 16), device=device, dtype=torch.uint8, generator=gen
        )
        decoded = (
            break_fp4_bytes(codes, torch.float32)
            * scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=1)
            * global_scale
        )
        packed, packed_scales = qpn_prepack(codes, scales)
        return (
            decoded,
            packed.view(n, k // 2).repeat(256, 1, 1),
            packed_scales.view(n, k // 16).repeat(256, 1, 1),
        )

    w13_ref, w13, s13 = expert_weight(2 * inter, 2048, 2**-6)
    w2_ref, w2, s2 = expert_weight(2048, inter, 2**-5)
    router = random_half((256, 2048), 0.03)
    up = random_half((2 * inter, 2048), 0.03)
    down = random_half((2048, inter), 0.03)
    gate = random_half((1, 2048), 0.03)
    block = SimpleNamespace(
        gate=SimpleNamespace(weight=router),
        shared_expert_gate=SimpleNamespace(weight=gate),
        shared_expert=SimpleNamespace(
            gate_up_proj=SimpleNamespace(weight=up),
            down_proj=SimpleNamespace(weight=down),
        ),
        experts=SimpleNamespace(w13_weight=w13, w2_weight=w2),
        _sm70_moe_shared_up=None,
    )
    moe._packed_shared_up(block, block.shared_expert)
    experts = Nvfp4SkinnySm70Experts.__new__(Nvfp4SkinnySm70Experts)
    experts._scale_mode = 0
    experts._scale_caches = _ScaleCaches(
        [],
        [],
        torch.full((256,), 2**-6, device=device),
        torch.full((256,), 2**-5, device=device),
        s13,
        s2,
    )
    x = random_half((rows, 2048), 0.1)

    def reference():
        proj = (x.float() @ w13_ref.T).half()
        gate_part, up_part = proj.chunk(2, dim=-1)
        act = (F.silu(gate_part.float()) * up_part.float()).half()
        routed = (act.float() @ w2_ref.T).half()
        shared_gate, shared_up = F.linear(x, up).chunk(2, dim=-1)
        shared = F.linear(F.silu(shared_gate) * shared_up, down)
        return routed + shared * F.linear(x, gate).sigmoid()

    expected = reference()
    actual = moe._local_output(x, block, experts)
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=1e-2)
    graph = torch.cuda.CUDAGraph()
    torch.accelerator.synchronize()
    with torch.cuda.graph(graph):
        actual = moe._local_output(x, block, experts)
    x.mul_(0.875)
    graph.replay()
    torch.testing.assert_close(actual, reference(), atol=2e-3, rtol=1e-2)
