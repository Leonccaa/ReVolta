# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Skinny QPN MoE (moe_backend="sm70_skinny") for NVFP4 and MXFP4."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts import skinny_sm70_moe as skinny
from vllm.model_executor.layers.fused_moe.experts.skinny_sm70_moe import (
    Mxfp4SkinnySm70Experts,
    Nvfp4SkinnySm70Experts,
    _ScaleCaches,
    grouped_splitk,
    nvfp4_skinny_scale_reason,
    qpn_prepack,
    rebase_e8m0_for_fp16,
    use_qwen4_skinny_decode,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    _get_priority_backends,
    map_mxfp4_backend,
)
from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
    NvFp4MoeBackend,
    map_nvfp4_backend,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    break_fp4_bytes,
)
from vllm.platforms import current_platform


def _pow2(e8m0: torch.Tensor) -> torch.Tensor:
    return torch.pow(2.0, e8m0.to(torch.float64) - 127)


# ---------------------------------------------------------------------------
# Host-side preparation
# ---------------------------------------------------------------------------


def test_rebase_reproduces_every_scale_exactly():
    generator = torch.Generator().manual_seed(0)
    low = torch.randint(95, 108, (4, 1, 1), generator=generator)
    offsets = torch.randint(0, 20, (4, 8, 6), generator=generator)
    scales = (low + offsets).to(torch.uint8)

    rebased = scales.clone()
    global_scale = rebase_e8m0_for_fp16(rebased)

    assert int(rebased.min()) >= 113 and int(rebased.max()) <= 142
    restored = _pow2(rebased) * global_scale.to(torch.float64).view(-1, 1, 1)
    assert torch.equal(restored, _pow2(scales))


def test_rebase_dry_run_preserves_checkpoint_bytes():
    scales = torch.tensor([[[100, 110, 119]]], dtype=torch.uint8)
    before = scales.clone()
    expected = rebase_e8m0_for_fp16(scales, dry_run=True)
    assert torch.equal(scales, before)
    assert torch.equal(rebase_e8m0_for_fp16(scales), expected)


def test_scale_conversion_checks_both_projections_before_mutating():
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        convert_weight_to_mxfp4_moe_kernel_format,
    )

    layer = nn.Module()
    s13 = torch.full((1, 32, 8), 100, dtype=torch.uint8)
    s2 = torch.full((1, 32, 8), 255, dtype=torch.uint8)
    before = s13.clone()
    with pytest.raises(ValueError, match="NaN"):
        convert_weight_to_mxfp4_moe_kernel_format(
            Mxfp4MoeBackend.SM70_SKINNY,
            layer,
            torch.zeros(1, 32, 128, dtype=torch.uint8),
            torch.zeros(1, 32, 128, dtype=torch.uint8),
            s13,
            s2,
        )
    assert torch.equal(s13, before)
    assert not list(layer.parameters())


def test_rebase_keeps_the_global_scale_inside_fp16():
    # All scales high: lifting the smallest to 113 would need a negative
    # shift whose global scale times 2^14 overflows fp16.
    scales = torch.full((1, 4, 4), 124, dtype=torch.uint8)
    scales[0, 0, 0] = 128

    rebased = scales.clone()
    global_scale = rebase_e8m0_for_fp16(rebased)

    assert float(global_scale) * 2**14 <= 2**15
    restored = _pow2(rebased) * float(global_scale)
    assert torch.equal(restored, _pow2(scales))


@pytest.mark.parametrize(
    ("low", "high", "message"),
    [
        (100, 255, "NaN"),
        (95, 125, "span"),
        (80, 90, "outside"),
    ],
)
def test_rebase_refuses_scales_the_kernels_cannot_represent(low, high, message):
    scales = torch.full((1, 2, 2), low, dtype=torch.uint8)
    scales[0, 1, 1] = high

    untouched = scales.clone()

    with pytest.raises(ValueError, match=message):
        rebase_e8m0_for_fp16(scales)
    assert torch.equal(scales, untouched)


def _experts_with_rasters(cls, w1_scales, w2_scales):
    experts = cls.__new__(cls)
    experts._w1_block_scales = w1_scales
    experts._w2_block_scales = w2_scales
    return experts


def test_nvfp4_rasters_keep_16_or_fold_to_32():
    # fp8-e4m3 bytes with zero mantissa are powers of two; duplicated pairs
    # are an MXFP4 raster in NVFP4 form.
    duplicated = torch.tensor([[[0x38, 0x38, 0x40, 0x40]]], dtype=torch.uint8)
    distinct = torch.tensor([[[0x38, 0x40, 0x40, 0x48]]], dtype=torch.uint8)
    layer = nn.Module()

    kept = _experts_with_rasters(Nvfp4SkinnySm70Experts, distinct, distinct.clone())
    folded = _experts_with_rasters(
        Nvfp4SkinnySm70Experts, duplicated, duplicated.clone()
    )

    assert kept._scale_rasters(layer)[2] == 16
    s13, _, group = folded._scale_rasters(layer)
    assert group == 32
    assert s13.tolist() == [[[0x38 // 8 + 120, 0x40 // 8 + 120]]]


def test_mxfp4_rasters_pass_through_at_32():
    scales = torch.full((2, 4, 2), 120, dtype=torch.uint8)
    experts = _experts_with_rasters(Mxfp4SkinnySm70Experts, scales, scales.clone())

    s13, s2, group = experts._scale_rasters(nn.Module())

    assert group == 32
    assert s13 is not None and torch.equal(s13, scales)
    assert torch.equal(s2, scales)


def test_zero_nvfp4_scales_are_not_folded_into_nonzero_mxfp4():
    scales = torch.tensor([[[0, 0, 0x38, 0x38]]], dtype=torch.uint8)
    experts = _experts_with_rasters(Nvfp4SkinnySm70Experts, scales, scales.clone())
    s13, s2, group = experts._scale_rasters(nn.Module())
    assert group == 16
    assert torch.equal(s13, scales) and torch.equal(s2, scales)


@pytest.mark.parametrize("value", [0.0, 0.001, 0.37, 3.99])
def test_nvfp4_global_scales_admit_finite_rebias(value):
    scales = torch.full((4,), value)
    assert nvfp4_skinny_scale_reason(scales, scales) is None


@pytest.mark.parametrize("value", [4.0, 100.0, float("inf"), float("nan"), -1.0])
def test_nvfp4_global_scales_reject_invalid_or_overflowing_rebias(value):
    scales = torch.full((4,), value)
    assert nvfp4_skinny_scale_reason(scales, scales) is not None


def test_nvfp4_gate_and_up_require_the_same_global_factor():
    g1 = torch.tensor([[0.25, 0.5], [0.5, 0.5]])
    assert "shared factor" in nvfp4_skinny_scale_reason(g1, torch.ones(2))


@pytest.mark.parametrize("scale_group", [16, 32])
def test_qpn_prepack_only_permutes_the_checkpoint_bytes(scale_group):
    generator = torch.Generator().manual_seed(2)
    codes = torch.randint(0, 256, (64, 128), generator=generator).to(torch.uint8)
    scales = torch.randint(0, 256, (64, 256 // scale_group), generator=generator).to(
        torch.uint8
    )

    qc, qs = qpn_prepack(codes, scales, scale_group)

    nibbles = torch.cat([codes & 0xF, codes >> 4]).flatten()
    packed_nibbles = torch.cat([qc & 0xF, qc >> 4])
    assert torch.equal(torch.sort(packed_nibbles).values, torch.sort(nibbles).values)
    assert torch.equal(torch.sort(qs).values, torch.sort(scales.flatten()).values)


def test_qpn_prepack_refuses_shapes_the_kernels_do_not_tile():
    with pytest.raises(ValueError, match="N % 32"):
        qpn_prepack(
            torch.zeros(48, 64, dtype=torch.uint8),
            torch.zeros(48, 8, dtype=torch.uint8),
        )


def test_backend_is_registered_for_automatic_selection():
    assert map_nvfp4_backend("sm70_skinny") == NvFp4MoeBackend.SM70_SKINNY
    assert map_mxfp4_backend("sm70_skinny") == [Mxfp4MoeBackend.SM70_SKINNY]
    assert Mxfp4MoeBackend.SM70_SKINNY in _get_priority_backends()


@pytest.mark.parametrize("k", [128, 256, 320, 512, 640, 1024, 4096, 5120])
def test_grouped_launch_uses_actual_alignment(k):
    split = grouped_splitk(k, 16)
    assert (k // 16) % split == 0


@pytest.mark.parametrize("k", [0, 64, 192, 319])
def test_grouped_launch_rejects_unsupported_alignment(k):
    with pytest.raises(ValueError):
        grouped_splitk(k, 16)


@pytest.mark.parametrize(
    "rows,splitk", [(1, 16), (4, 16), (5, 16), (10, 8), (15, 16), (16, 16)]
)
def test_qwen4_skinny_decode_runs_the_native_stages(monkeypatch, rows, splitk):
    from vllm import _custom_ops as ops

    experts = Nvfp4SkinnySm70Experts.__new__(Nvfp4SkinnySm70Experts)
    experts.quant_config = SimpleNamespace(gemm1_clamp_limit=None)
    experts._scale_mode = 0
    experts._scale_caches = _ScaleCaches(
        g1=[],
        g2=[],
        g1_t=torch.empty(0),
        g2_t=torch.empty(0),
        w1_scales_u8=torch.empty(0),
        w2_scales_u8=torch.empty(0),
    )
    perm = torch.empty(rows * 8, dtype=torch.int32)
    gids = torch.empty_like(perm)
    goff = torch.empty(rows * 8 + 1, dtype=torch.int32)
    calls = []

    def plan(topk_ids, num_experts):
        assert topk_ids.shape == (rows, 8) and num_experts == 256
        calls.append("plan")
        return perm, gids, goff

    def w13(*args):
        assert args[4:7] == (perm, gids, goff)
        assert args[7] == 8 and args[8].shape == (rows * 8, 128)
        assert args[9:] == (rows, splitk, 0)
        calls.append("w13")

    def w2(*args):
        assert args[0].shape == (rows * 8, 128)
        assert args[9:] == (True, rows, 1, 1, 0)
        calls.append("w2")

    def reduce(output, y2, weights):
        assert y2.shape == (rows, 8, 2048)
        calls.append("reduce")
        return True

    monkeypatch.setattr(current_platform, "is_device_capability", lambda _: True)
    monkeypatch.setattr(ops, "try_native_plan_skinny_routes_e256", plan)
    monkeypatch.setattr(ops, "try_native_skinny_weighted_reduce", reduce)
    monkeypatch.setattr(
        torch.ops._C, "skinny_moe_qpn_w13_silu_sm70", w13, raising=False
    )
    monkeypatch.setattr(torch.ops._C, "skinny_moe_qpn_sm70", w2, raising=False)

    x = torch.empty(rows, 2048, dtype=torch.float16)
    experts._apply_grouped(
        torch.empty_like(x),
        x,
        torch.empty(256, 256, 1024, dtype=torch.uint8, device="meta"),
        torch.empty(256, 2048, 64, dtype=torch.uint8, device="meta"),
        torch.empty(rows, 8),
        torch.empty(rows, 8, dtype=torch.int32),
        MoEActivation.SILU,
        None,
        False,
    )
    assert calls == ["plan", "w13", "w2", "reduce"]
    assert not use_qwen4_skinny_decode(rows, 2560, 160, 512, 10)


def test_qwen4_skinny_prefill_plan(monkeypatch):
    def align(ids, block_size, num_experts):
        assert (block_size, num_experts) == (1, 256)
        ordered, perm = ids.flatten().sort()
        return perm.int(), ordered, torch.tensor([ids.numel()])

    monkeypatch.setattr(skinny, "moe_align_block_size", align)
    # Compiled Triton reads device memory only; the CPU run uses its interpreter.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = torch.arange(2144, dtype=torch.int32, device=device).unsqueeze(1)
    ids = (rows * 3 + torch.arange(8, dtype=torch.int32, device=device)) % 251
    perm, gids, offsets = (t.cpu() for t in skinny._plan_skinny_prefill(ids))
    ids = ids.cpu()
    counts = torch.bincount(ids.flatten().long(), minlength=256)
    expected_offsets = torch.cat((torch.zeros(1), counts.cumsum(0))).int()
    assert torch.equal(offsets[:257], expected_offsets)
    assert torch.all(offsets[257:] == ids.numel())
    assert torch.equal(gids[:256], torch.arange(256, dtype=torch.int32))
    assert torch.equal(perm.sort().values, torch.arange(ids.numel(), dtype=torch.int32))
    assert torch.equal(
        ids.flatten()[perm.long()],
        torch.arange(256, dtype=torch.int32).repeat_interleave(counts),
    )


@pytest.mark.parametrize(
    "rows,hidden,intermediate,experts_count,topk,prefill,expected",
    [
        (2144, 2048, 128, 256, 8, True, True),
        (2144, 2048, 256, 256, 8, True, True),  # TP2 shard
        (2144, 2048, 128, 256, 8, False, False),
        (16, 2048, 128, 256, 8, True, False),
        (2144, 2560, 160, 512, 10, True, False),
    ],
)
def test_qwen4_skinny_prefill_admission(
    monkeypatch, rows, hidden, intermediate, experts_count, topk, prefill, expected
):
    experts = Nvfp4SkinnySm70Experts.__new__(Nvfp4SkinnySm70Experts)
    experts.quant_config = SimpleNamespace(gemm1_clamp_limit=None)
    monkeypatch.setattr(current_platform, "is_device_capability", lambda _: True)
    monkeypatch.setattr(skinny, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        skinny,
        "get_forward_context",
        lambda: SimpleNamespace(additional_kwargs={"qsa_has_prefill": prefill}),
    )
    assert (
        experts._use_qwen4_prefill(
            torch.empty(rows, hidden, device="meta"),
            torch.empty(experts_count, 2 * intermediate, hidden // 2, device="meta"),
            torch.empty(rows, topk, device="meta"),
            MoEActivation.SILU,
        )
        is expected
    )


@pytest.mark.parametrize(
    "rows,has_native,expected_chunks",
    [(2144, True, []), (2144, False, [1310, 834]), (1023, True, [1023])],
)
def test_qwen4_skinny_prefill_dispatch(monkeypatch, rows, has_native, expected_chunks):
    device = torch.device("meta")
    x = torch.empty(rows, 2048, dtype=torch.float16, device=device)
    w13 = torch.empty(256, 256, 1024, dtype=torch.uint8, device=device)
    w2 = torch.empty(256, 2048, 64, dtype=torch.uint8, device=device)
    ids = torch.empty(8, rows, dtype=torch.int64, device=device).T
    weights = torch.empty(rows, 8, device=device)
    global_scales = torch.empty(256)
    experts = _skinny_experts(device, w13, w13, w2, w2, global_scales, global_scales)
    caches = experts._get_scale_caches()
    chunks = []
    native_rows = []

    def native(output, hidden_states, topk_ids, topk_weights, *args):
        assert hidden_states is x and topk_weights is weights
        assert output.shape == x.shape
        assert topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()
        assert args == (w13, w13, caches.g1_t, w2, w2, caches.g2_t, 0)
        native_rows.append(hidden_states.size(0))

    native_ops = SimpleNamespace()
    if has_native:
        native_ops.qwen4_skinny_m64_prefill_sm70_out = native
    monkeypatch.setattr(torch.ops, "_C", native_ops)
    monkeypatch.setattr(current_platform, "is_device_capability", lambda _: True)
    monkeypatch.setattr(skinny, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        skinny,
        "get_forward_context",
        lambda: SimpleNamespace(additional_kwargs={"qsa_has_prefill": True}),
    )
    monkeypatch.setattr(
        experts, "_apply_grouped", lambda out, x, *args: chunks.append(x.size(0))
    )
    experts.apply(
        torch.empty_like(x),
        x,
        w13,
        w2,
        weights,
        ids,
        MoEActivation.SILU,
        256,
        None,
        None,
        None,
        None,
        None,
        None,
        False,
    )
    assert chunks == expected_chunks
    assert native_rows == ([] if expected_chunks else [rows])


@pytest.mark.parametrize("scale_mode", [0, 1])
def test_large_batches_keep_the_scale_format_and_device_routing(scale_mode):
    experts = Nvfp4SkinnySm70Experts.__new__(Nvfp4SkinnySm70Experts)
    experts._scale_mode = scale_mode
    experts._sm70_skinny_pf_prefill = False
    calls = []

    def grouped(output, hidden_states, *args):
        calls.append((hidden_states.shape[0], experts._scale_mode))
        output.copy_(hidden_states)

    experts._apply_grouped = grouped
    x = torch.arange(513 * 128, dtype=torch.float32).reshape(513, 128)
    out = torch.empty_like(x)
    experts.apply(
        out,
        x,
        torch.empty(4, 256, 64),
        torch.empty(4, 128, 64),
        torch.ones(513, 128),
        torch.zeros(513, 128, dtype=torch.int64),
        MoEActivation.SILU,
        4,
        None,
        None,
        None,
        None,
        None,
        None,
        False,
    )
    assert torch.equal(out, x)
    assert len(calls) > 1
    assert sum(rows for rows, _ in calls) == 513
    assert all(rows * 128 <= 65535 and mode == scale_mode for rows, mode in calls)


@pytest.mark.parametrize(
    "change,reason",
    [
        ({}, None),
        ({"hidden_dim": 320, "intermediate_size_per_partition": 640}, None),
        ({"hidden_dim": 192}, "hidden dimension"),
        ({"intermediate_size_per_partition": 64}, "intermediate dimension"),
        ({"in_dtype": torch.bfloat16}, "FP16"),
        ({"has_bias": True}, "expert bias"),
        ({"swiglu_limit": 7.0}, None),
        ({"experts_per_token": 0}, "routing width"),
        ({"ep_size": 2}, "expert-parallel"),
        ({"enable_eplb": True}, "load balancing"),
        ({"is_lora_enabled": True}, "LoRA"),
        ({"apply_router_weight_on_input": True}, "input-side"),
        ({"enabled": False}, "disabled"),
    ],
)
def test_kernel_admission_reports_real_constraints(monkeypatch, change, reason):
    import vllm.config
    import vllm.model_executor.layers.fused_moe.modular_kernel as mk
    from vllm.config.kernel import KernelConfig

    kernel = KernelConfig(sm70_skinny_moe=change.get("enabled", True))
    monkeypatch.setattr(
        vllm.config,
        "get_current_vllm_config",
        lambda: SimpleNamespace(kernel_config=kernel),
    )
    monkeypatch.setattr(
        Nvfp4SkinnySm70Experts, "_supports_current_device", lambda: True
    )
    monkeypatch.setattr(torch.ops._C, "skinny_moe_qpn_sm70", object(), raising=False)
    monkeypatch.setattr(
        mk.FusedMoEExperts, "is_supported_config", lambda *args: (True, None)
    )
    config = SimpleNamespace(
        hidden_dim=change.get("hidden_dim", 256),
        intermediate_size_per_partition=change.get(
            "intermediate_size_per_partition", 128
        ),
        in_dtype=change.get("in_dtype", torch.float16),
        has_bias=change.get("has_bias", False),
        is_lora_enabled=change.get("is_lora_enabled", False),
        apply_router_weight_on_input=change.get("apply_router_weight_on_input", False),
        swiglu_limit=change.get("swiglu_limit"),
        experts_per_token=change.get("experts_per_token", 3),
        moe_parallel_config=SimpleNamespace(
            ep_size=change.get("ep_size", 1),
            enable_eplb=change.get("enable_eplb", False),
        ),
    )
    supported, actual = Nvfp4SkinnySm70Experts.is_supported_config(
        Nvfp4SkinnySm70Experts, config, None, None, mk.FusedMoEActivationFormat.Standard
    )
    assert kernel.sm70_skinny_moe_applicable
    assert supported == (reason is None)
    if reason is not None:
        assert reason in actual


# ---------------------------------------------------------------------------
# Kernels, on SM70 and SM75
# ---------------------------------------------------------------------------


def _devices(capability: tuple[int, int]) -> list[int]:
    if not current_platform.is_cuda():
        return []
    return [
        i
        for i in range(torch.accelerator.device_count())
        if current_platform.get_device_capability(i) == capability
    ]


@pytest.fixture(params=[(7, 0), (7, 5)], ids=["sm70", "sm75"])
def device(request) -> torch.device:
    devices = _devices(request.param)
    if not devices:
        pytest.skip(f"no GPU with capability {request.param}")
    torch.accelerator.set_device_index(devices[0])
    return torch.device("cuda", devices[0])


def _nvfp4_expert(generator, rows, cols):
    codes = torch.randint(0, 256, (rows, cols // 2), generator=generator)
    scales = (torch.rand(rows, cols // 16, generator=generator) * 1.5 + 0.25).to(
        torch.float8_e4m3fn
    )
    return codes.to(torch.uint8), scales.view(torch.uint8)


def _nvfp4_weight(codes, scales, global_scale):
    values = break_fp4_bytes(codes, torch.float32)
    block = scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=1)
    return values * block * global_scale


@pytest.mark.parametrize("m", [1, 5, 8, 12, 16])
def test_qpn_gemm_matches_the_dequantized_weights(device, m):
    generator = torch.Generator().manual_seed(3)
    rows, cols, global_scale = 128, 512, 0.37
    codes, scales = _nvfp4_expert(generator, rows, cols)
    x = torch.randn(m, cols, generator=generator).to(torch.float16) * 0.1
    reference = x.float() @ _nvfp4_weight(codes, scales, global_scale).T

    qc, qs = qpn_prepack(codes.to(device), scales.to(device))
    out = torch.ops._C.skinny_qpn_gemm_sm70(x.to(device), qc, qs, global_scale, rows)

    torch.testing.assert_close(out.float().cpu(), reference, rtol=2e-2, atol=2e-3)


def test_moe_qpn_mxfp4_mode_matches_the_checkpoint_scales(device):
    generator = torch.Generator().manual_seed(1)
    experts, rows, cols, tokens = 2, 64, 256, 5
    codes = torch.randint(0, 256, (experts, rows, cols // 2), generator=generator)
    codes = codes.to(torch.uint8)
    scales = (
        torch.randint(0, 8, (experts, rows, cols // 32), generator=generator) + 112
    ).to(torch.uint8)
    hidden = torch.randn(tokens, cols, generator=generator).to(torch.float16)

    reference = []
    for e in range(experts):
        values = break_fp4_bytes(codes[e], torch.float32)
        weight = values * _pow2(scales[e]).repeat_interleave(32, dim=1).float()
        reference.append(hidden.float() @ weight.T)

    rebased = scales.clone()
    global_scale = rebase_e8m0_for_fp16(rebased)
    w = codes.to(device)
    s = rebased.to(device)
    for e in range(experts):
        qc, qs = qpn_prepack(w[e], s[e], 32)
        w[e].view(-1).copy_(qc)
        s[e].view(-1).copy_(qs)

    x = hidden.to(device)
    for e in range(experts):
        perm = torch.arange(tokens, dtype=torch.int32, device=device)
        gids = torch.full((tokens,), e, dtype=torch.int32, device=device)
        goff = torch.full((tokens + 1,), tokens, dtype=torch.int32, device=device)
        goff[0] = 0
        out = torch.empty((tokens, rows), dtype=torch.float16, device=device)
        torch.ops._C.skinny_moe_qpn_sm70(
            x,
            w,
            s,
            global_scale.to(device),
            perm,
            gids,
            goff,
            1,
            out,
            False,
            tokens,
            16,
            1,
            1,
        )
        torch.testing.assert_close(
            out.float().cpu(), reference[e], rtol=2e-2, atol=2e-2
        )


def _nvfp4_moe(generator, num_experts, hidden_size, intermediate):
    w13, s13, w2, s2 = [], [], [], []
    for _ in range(num_experts):
        c, s = _nvfp4_expert(generator, 2 * intermediate, hidden_size)
        w13.append(c)
        s13.append(s)
        c, s = _nvfp4_expert(generator, hidden_size, intermediate)
        w2.append(c)
        s2.append(s)
    g1 = torch.rand(num_experts, generator=generator) * 0.2 + 0.05
    g2 = torch.rand(num_experts, generator=generator) * 0.2 + 0.05
    return torch.stack(w13), torch.stack(s13), torch.stack(w2), torch.stack(s2), g1, g2


def _reference_moe(x, w13, s13, w2, s2, g1, g2, topk_weights, topk_ids):
    out = torch.zeros(x.size(0), w2.size(1))
    for t in range(x.size(0)):
        for j in range(topk_ids.size(1)):
            e = int(topk_ids[t, j])
            h = x[t].float() @ _nvfp4_weight(w13[e], s13[e], float(g1[e])).T
            gate, up = h.chunk(2)
            h = torch.nn.functional.silu(gate) * up
            y = h @ _nvfp4_weight(w2[e], s2[e], float(g2[e])).T
            out[t] += float(topk_weights[t, j]) * y
    return out


def _skinny_experts(device, w13, s13, w2, s2, g1, g2):
    experts = Nvfp4SkinnySm70Experts.__new__(Nvfp4SkinnySm70Experts)
    experts.quant_config = SimpleNamespace(gemm1_clamp_limit=None)
    experts._scale_mode = 0
    experts._sm70_skinny_pf_prefill = False
    experts._w1_block_scales = s13
    experts._w2_block_scales = s2
    experts._scale_caches = _ScaleCaches(
        g1=g1.tolist(),
        g2=g2.tolist(),
        g1_t=g1.to(device),
        g2_t=g2.to(device),
        w1_scales_u8=s13,
        w2_scales_u8=s2,
    )
    return experts


@pytest.mark.parametrize("scale_mode", [0, 1])
def test_qwen4_skinny_m64_prefill_matches_grouped(scale_mode):
    devices = _devices((7, 0))
    if not devices:
        pytest.skip("requires SM70")
    device = torch.device("cuda", devices[0])
    generator = torch.Generator(device=device).manual_seed(5)
    group = 16 if scale_mode == 0 else 32

    def weights(n, k):
        codes = torch.randint(
            0,
            256,
            (256 * n, k // 2),
            dtype=torch.uint8,
            device=device,
            generator=generator,
        )
        low, high = (32, 64) if scale_mode == 0 else (116, 122)
        scales = torch.randint(
            low,
            high,
            (256 * n, k // group),
            dtype=torch.uint8,
            device=device,
            generator=generator,
        )
        packed, packed_scales = qpn_prepack(codes, scales, group)
        return packed.view(256, n, k // 2), packed_scales.view(256, n, k // group)

    w13, s13 = weights(256, 2048)
    w2, s2 = weights(2048, 128)
    g1 = torch.linspace(0.04, 0.16, 256, device=device)
    g2 = torch.linspace(0.12, 0.06, 256, device=device)
    experts = _skinny_experts(device, w13, s13, w2, s2, g1, g2)
    experts._scale_mode = scale_mode
    rows = 2144
    x = (
        torch.randn(rows, 2048, device=device, dtype=torch.float16, generator=generator)
        * 0.1
    )
    token = torch.arange(rows, device=device, dtype=torch.int32).unsqueeze(1)
    picks = torch.arange(8, device=device, dtype=torch.int32)
    ids = (token * 3 + picks) % 251 + 5
    scores = torch.rand(rows, 8, device=device, generator=generator)
    scores /= scores.sum(dim=1, keepdim=True)
    reference = torch.empty_like(x)
    experts._apply_grouped(
        reference, x, w13, w2, scores, ids, MoEActivation.SILU, None, False
    )
    output = torch.empty_like(x)
    torch.ops._C.qwen4_skinny_m64_prefill_sm70_out(
        output, x, ids, scores, w13, s13, g1, w2, s2, g2, scale_mode
    )
    # The two routes accumulate split-K partials and routed experts in a
    # different order. The E8M0 case yields outputs in the FP16 subnormal
    # range, where one step (2**-24) exceeds the relative bound.
    torch.testing.assert_close(
        output,
        reference,
        rtol=0,
        atol=max(3e-3 * reference.abs().max().item(), 2 * 2.0**-24),
    )


@pytest.mark.parametrize("path", ["grouped", "dispatch"])
@pytest.mark.parametrize("num_tokens", [1, 6, 40])
def test_both_serving_paths_match_the_reference(device, path, num_tokens):
    generator = torch.Generator().manual_seed(4)
    num_experts, hidden_size, intermediate, top_k = 8, 256, 128, 3
    w13, s13, w2, s2, g1, g2 = _nvfp4_moe(
        generator, num_experts, hidden_size, intermediate
    )
    x = torch.randn(num_tokens, hidden_size, generator=generator).to(torch.float16)
    x = x * 0.1
    topk_ids = torch.stack(
        [torch.randperm(num_experts, generator=generator)[:top_k] for _ in x]
    )
    topk_weights = torch.rand(num_tokens, top_k, generator=generator)
    reference = _reference_moe(x, w13, s13, w2, s2, g1, g2, topk_weights, topk_ids)

    w13_d, s13_d, w2_d, s2_d = (t.to(device) for t in (w13, s13, w2, s2))
    for e in range(num_experts):
        for w, s in ((w13_d, s13_d), (w2_d, s2_d)):
            qc, qs = qpn_prepack(w[e], s[e])
            w[e].view(-1).copy_(qc)
            s[e].view(-1).copy_(qs)
    experts = _skinny_experts(device, w13_d, s13_d, w2_d, s2_d, g1, g2)
    output = torch.empty(num_tokens, hidden_size, dtype=torch.float16, device=device)
    args = dict(
        output=output,
        hidden_states=x.to(device),
        w1=w13_d,
        w2=w2_d,
        topk_weights=topk_weights.to(device),
        topk_ids=topk_ids.to(device),
        activation=MoEActivation.SILU,
        expert_map=None,
        apply_router_weight_on_input=False,
    )
    if path == "grouped":
        experts._apply_grouped(**args)
    else:
        experts.apply(
            **args,
            global_num_experts=num_experts,
            a1q_scale=None,
            a2_scale=None,
            workspace13=None,
            workspace2=None,
            expert_tokens_meta=None,
        )

    # fp16 is handed between the GEMMs and the activation; the largest error
    # measured against this fp32 reference is about 0.1% of the output
    # scale on both cards and both paths.
    scale = reference.abs().max().item()
    torch.testing.assert_close(
        output.float().cpu(), reference, rtol=0, atol=3e-3 * scale
    )


def test_large_mxfp4_dispatch_matches_reference(device):
    generator = torch.Generator().manual_seed(42)
    tokens, experts_count, hidden, intermediate, top_k = 513, 4, 256, 128, 2
    w13 = torch.randint(
        0,
        256,
        (experts_count, 2 * intermediate, hidden // 2),
        generator=generator,
        dtype=torch.uint8,
    )
    w2 = torch.randint(
        0,
        256,
        (experts_count, hidden, intermediate // 2),
        generator=generator,
        dtype=torch.uint8,
    )
    s13 = torch.randint(
        120,
        124,
        (experts_count, 2 * intermediate, hidden // 32),
        generator=generator,
        dtype=torch.uint8,
    )
    s2 = torch.randint(
        120,
        124,
        (experts_count, hidden, intermediate // 32),
        generator=generator,
        dtype=torch.uint8,
    )
    nv_s13 = (
        _pow2(s13).repeat_interleave(2, -1).to(torch.float8_e4m3fn).view(torch.uint8)
    )
    nv_s2 = _pow2(s2).repeat_interleave(2, -1).to(torch.float8_e4m3fn).view(torch.uint8)
    global_scales = torch.ones(experts_count)
    x = (torch.randn(tokens, hidden, generator=generator) * 0.1).half()
    ids = torch.randint(experts_count, (tokens, top_k), generator=generator)
    weights = torch.rand(tokens, top_k, generator=generator)
    reference = _reference_moe(
        x, w13, nv_s13, w2, nv_s2, global_scales, global_scales, weights, ids
    )
    w13, s13, w2, s2 = (t.to(device) for t in (w13, s13, w2, s2))
    for e in range(experts_count):
        for w, s in ((w13, s13), (w2, s2)):
            qc, qs = qpn_prepack(w[e], s[e], 32)
            w[e].view(-1).copy_(qc)
            s[e].view(-1).copy_(qs)
    experts = _skinny_experts(device, w13, s13, w2, s2, global_scales, global_scales)
    experts._scale_mode = 1
    output = torch.empty_like(x, device=device)
    experts.apply(
        output,
        x.to(device),
        w13,
        w2,
        weights.to(device),
        ids.to(device),
        MoEActivation.SILU,
        experts_count,
        None,
        None,
        None,
        None,
        None,
        None,
        False,
    )
    torch.testing.assert_close(
        output.float().cpu(),
        reference,
        rtol=0,
        atol=3e-3 * reference.abs().max().item(),
    )


@pytest.mark.parametrize("rows", [65, 128, 256, 257, 1024, 1536, 4096, 8192])
def test_qpn_prefill_matches_m64_and_torch(rows):
    devices = _devices((7, 0))
    if not devices:
        pytest.skip("requires SM70")
    device = torch.device("cuda", devices[0])
    generator = torch.Generator(device=device).manual_seed(17)

    def weights(n, k):
        codes = torch.randint(
            0,
            256,
            (256, n, k // 2),
            dtype=torch.uint8,
            device=device,
            generator=generator,
        )
        scales = torch.randint(
            32,
            64,
            (256, n, k // 16),
            dtype=torch.uint8,
            device=device,
            generator=generator,
        )
        packed, packed_scales = qpn_prepack(
            codes.view(256 * n, k // 2), scales.view(256 * n, k // 16), 16
        )
        return (packed.view_as(codes), packed_scales.view_as(scales), codes, scales)

    w13, s13, raw13, raw_s13 = weights(256, 2048)
    w2, s2, raw2, raw_s2 = weights(2048, 128)
    g1 = torch.full((256,), 0.04, device=device)
    g2 = torch.full((256,), 0.06, device=device)
    experts = _skinny_experts(device, w13, s13, w2, s2, g1, g2)
    x = (
        torch.randn(rows, 2048, device=device, dtype=torch.float16, generator=generator)
        * 0.1
    )
    ids = (
        torch.arange(rows, device=device, dtype=torch.int32)[:, None] * 3
        + torch.arange(8, device=device, dtype=torch.int32)
    ) % 256
    scores = torch.rand(rows, 8, device=device, generator=generator)
    scores /= scores.sum(dim=1, keepdim=True)
    expected = torch.empty_like(x)
    torch.ops._C.qwen4_skinny_m64_prefill_sm70_out(
        expected, x, ids, scores, w13, s13, g1, w2, s2, g2, 0
    )
    result = torch.empty_like(x)
    experts._apply_prefill(result, x, w13, w2, scores, ids, 128)
    tolerance = max(3e-3 * expected.abs().max().item(), 2 * 2.0**-24)
    torch.testing.assert_close(result, expected, rtol=0, atol=tolerance)

    first = torch.zeros(2048)
    for j in range(8):
        w1_ref = _nvfp4_weight(raw13[j].cpu(), raw_s13[j].cpu(), 0.04)
        w2_ref = _nvfp4_weight(raw2[j].cpu(), raw_s2[j].cpu(), 0.06)
        gate, up = (x[0].float().cpu() @ w1_ref.T).chunk(2)
        first += scores[0, j].item() * (
            (torch.nn.functional.silu(gate) * up) @ w2_ref.T
        )
    torch.testing.assert_close(
        result[0].float().cpu(),
        first,
        rtol=0,
        atol=max(3e-3 * first.abs().max().item(), 2 * 2.0**-24),
    )

    if rows in (65, 128, 256, 257):
        shared = torch.randn(x.shape, device=device, dtype=x.dtype, generator=generator)
        logits = torch.randn(rows, device=device, dtype=x.dtype, generator=generator)
        prestaged = rows == 257
        shared_result = x.new_empty((260, 2048)) if prestaged else result
        experts._apply_prefill(
            shared_result,
            x,
            w13,
            w2,
            scores,
            ids,
            128,
            shared_out=shared,
            shared_gate_logits=logits,
            scale_0125=prestaged,
        )
        reference = (
            expected.float() + shared.float() * logits.float().sigmoid()[:, None]
        )
        actual = shared_result[:rows].float() * (8 if prestaged else 1)
        torch.testing.assert_close(actual, reference, rtol=1e-3, atol=2e-3)
        if prestaged:
            assert torch.count_nonzero(shared_result[rows:]).item() == 0


@pytest.mark.parametrize(
    "rows,enabled,capturing",
    [
        (65, True, False),
        (1024, True, False),
        (1024, False, False),
        (1024, True, True),
    ],
)
def test_qpn_prefill_dispatch(monkeypatch, rows, enabled, capturing):
    device = torch.device("meta")
    x = torch.empty(rows, 2048, dtype=torch.float16, device=device)
    w13 = torch.empty(256, 256, 1024, dtype=torch.uint8, device=device)
    w2 = torch.empty(256, 2048, 64, dtype=torch.uint8, device=device)
    ids = torch.empty(rows, 8, dtype=torch.int32, device=device)
    weights = torch.empty(rows, 8, device=device)
    scales = torch.ones(256)
    experts = _skinny_experts(device, w13, w13, w2, w2, scales, scales)
    experts._sm70_skinny_pf_prefill = enabled
    called = []
    native_ops = SimpleNamespace(
        skinny_moe_qpn_prefill_sm70=lambda *args: None,
        qwen4_skinny_m64_prefill_sm70_out=lambda *args: called.append("m64"),
    )
    monkeypatch.setattr(torch.ops, "_C", native_ops, raising=False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(current_platform, "is_device_capability", lambda _: True)
    monkeypatch.setattr(skinny, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        skinny,
        "get_forward_context",
        lambda: SimpleNamespace(additional_kwargs={"qsa_has_prefill": True}),
    )
    monkeypatch.setattr(experts, "_apply_prefill", lambda *args: called.append("qpn"))
    experts.apply(
        torch.empty_like(x),
        x,
        w13,
        w2,
        weights,
        ids,
        MoEActivation.SILU,
        256,
        None,
        None,
        None,
        None,
        None,
        None,
        False,
    )
    assert called == (["qpn"] if enabled and not capturing else ["m64"])


@pytest.mark.parametrize("rows,capturing", [(65, False), (4096, False), (4096, True)])
def test_qpn_prefill_dispatch_tp2(monkeypatch, rows, capturing):
    # The M64 kernel is built for the TP4 shard: TP2 prefill takes the QPN
    # prefill without the opt-in, and never the M64 kernel.
    device = torch.device("meta")
    x = torch.empty(rows, 2048, dtype=torch.float16, device=device)
    w13 = torch.empty(256, 512, 1024, dtype=torch.uint8, device=device)
    w2 = torch.empty(256, 2048, 128, dtype=torch.uint8, device=device)
    ids = torch.empty(rows, 8, dtype=torch.int32, device=device)
    weights = torch.empty(rows, 8, device=device)
    scales = torch.ones(256)
    experts = _skinny_experts(device, w13, w13, w2, w2, scales, scales)
    called = []
    native_ops = SimpleNamespace(
        skinny_moe_qpn_prefill_sm70=lambda *args: None,
        qwen4_skinny_m64_prefill_sm70_out=lambda *args: called.append("m64"),
    )
    monkeypatch.setattr(torch.ops, "_C", native_ops, raising=False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(current_platform, "is_device_capability", lambda _: True)
    monkeypatch.setattr(skinny, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        skinny,
        "get_forward_context",
        lambda: SimpleNamespace(additional_kwargs={"qsa_has_prefill": True}),
    )
    monkeypatch.setattr(experts, "_apply_prefill", lambda *args: called.append("qpn"))
    monkeypatch.setattr(
        experts, "_apply_grouped", lambda *args: called.append("grouped")
    )
    experts.apply(
        torch.empty_like(x),
        x,
        w13,
        w2,
        weights,
        ids,
        MoEActivation.SILU,
        256,
        None,
        None,
        None,
        None,
        None,
        None,
        False,
    )
    if capturing:
        # The grouped path chunks the rows itself.
        assert called and set(called) == {"grouped"}
    else:
        assert called == ["qpn"]


@pytest.mark.parametrize("rows", [65, 1024, 2893])
def test_qpn_prefill_tp2_matches_grouped_and_torch(rows):
    # TP2 shard (intermediate 256 per rank): the QPN prefill against the
    # grouped decode kernels it replaces, and against a dequantized reference.
    devices = _devices((7, 0))
    if not devices:
        pytest.skip("requires SM70")
    device = torch.device("cuda", devices[0])
    generator = torch.Generator(device=device).manual_seed(29)

    def weights(n, k):
        codes = torch.randint(
            0,
            256,
            (256, n, k // 2),
            dtype=torch.uint8,
            device=device,
            generator=generator,
        )
        scales = torch.randint(
            32,
            64,
            (256, n, k // 16),
            dtype=torch.uint8,
            device=device,
            generator=generator,
        )
        packed, packed_scales = qpn_prepack(
            codes.view(256 * n, k // 2), scales.view(256 * n, k // 16), 16
        )
        return (packed.view_as(codes), packed_scales.view_as(scales), codes, scales)

    w13, s13, raw13, raw_s13 = weights(512, 2048)
    w2, s2, raw2, raw_s2 = weights(2048, 256)
    g1 = torch.full((256,), 0.04, device=device)
    g2 = torch.full((256,), 0.06, device=device)
    experts = _skinny_experts(device, w13, s13, w2, s2, g1, g2)
    x = (
        torch.randn(rows, 2048, device=device, dtype=torch.float16, generator=generator)
        * 0.1
    )
    ids = (
        torch.arange(rows, device=device, dtype=torch.int32)[:, None] * 3
        + torch.arange(8, device=device, dtype=torch.int32)
    ) % 256
    scores = torch.rand(rows, 8, device=device, generator=generator)
    scores /= scores.sum(dim=1, keepdim=True)
    expected = torch.empty_like(x)
    experts._apply_grouped(
        expected, x, w13, w2, scores, ids, MoEActivation.SILU, None, False
    )
    result = torch.empty_like(x)
    experts._apply_prefill(result, x, w13, w2, scores, ids, 256)
    tolerance = max(3e-3 * expected.abs().max().item(), 2 * 2.0**-24)
    torch.testing.assert_close(result, expected, rtol=0, atol=tolerance)

    first = torch.zeros(2048)
    for j in range(8):
        w1_ref = _nvfp4_weight(raw13[j].cpu(), raw_s13[j].cpu(), 0.04)
        w2_ref = _nvfp4_weight(raw2[j].cpu(), raw_s2[j].cpu(), 0.06)
        gate, up = (x[0].float().cpu() @ w1_ref.T).chunk(2)
        first += scores[0, j].item() * (
            (torch.nn.functional.silu(gate) * up) @ w2_ref.T
        )
    torch.testing.assert_close(
        result[0].float().cpu(),
        first,
        rtol=0,
        atol=max(3e-3 * first.abs().max().item(), 2 * 2.0**-24),
    )
