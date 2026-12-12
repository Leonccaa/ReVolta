# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One rank of Hy4 TP4 on a V100: pytest -sv tests/kernels/test_sm70_hy4_moe.py.

Compare the production methods on identical packed checkpoint fixtures. Report
CUDA graph replay times; timing and numerical agreement are separate checks.
"""

from statistics import median
from types import SimpleNamespace as NS

import pytest
import torch

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.skinny_sm70_moe import (
    Nvfp4SkinnySm70Experts,
)
from vllm.model_executor.layers.quantization.awq_sm70_moe import (
    AWQSM70MoEMethod,
    _hy4_grouped_chunks,
)
from vllm.model_executor.layers.quantization.nvfp4_sm70_moe import (
    ModelOptNvFp4SM70MoEMethod,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
    reason="requires an SM70 GPU",
)

EXPERTS, HIDDEN, INTER, TOPK = 512, 1536, 384, 16
ROWS = (1, 6, 12, 24, 32, 48, 64)


def _layer():
    layer = torch.nn.Module()
    layer.moe_config = NS(
        tp_size=4,
        dp_size=1,
        pcp_size=1,
        experts_per_token=TOPK,
        num_experts=EXPERTS,
        hidden_dim=HIDDEN,
        intermediate_size_per_partition=INTER,
        has_bias=False,
        moe_parallel_config=NS(use_all2all_kernels=False),
    )
    layer.swiglu_limit = 10.0
    layer.activation = MoEActivation.SILU
    layer.global_num_experts = layer.local_num_experts = EXPERTS
    layer.apply_router_weight_on_input = False
    layer.expert_map = None
    return layer


@pytest.fixture(scope="module")
def awq_layer():
    layer = _layer()
    method = AWQSM70MoEMethod(4, 32, True, layer)
    with torch.device("cuda"):
        method.create_weights(layer, EXPERTS, HIDDEN, INTER, torch.float16)
    rng = torch.Generator(device="cuda").manual_seed(62)
    for param in layer.parameters():
        if param.dtype == torch.int32:
            param.random_(-(2**31), 2**31, generator=rng)
        else:
            param.uniform_(0.01, 0.04, generator=rng)
    with set_current_vllm_config(VllmConfig()):
        method.process_weights_after_loading(layer)
    assert layer.sm70_awq_hy4_grouped_decode
    return method, layer


@pytest.fixture(scope="module")
def nvfp4_layers():
    layer, skinny_layer = _layer(), _layer()
    rng = torch.Generator(device="cuda").manual_seed(42)
    for projection, n, k in (("w13", 2 * INTER, HIDDEN), ("w2", HIDDEN, INTER)):
        codes = torch.randint(
            256, (EXPERTS, n, k // 2), dtype=torch.uint8, device="cuda", generator=rng
        )
        scales = (
            torch.rand(EXPERTS, n, k // 16, device="cuda", generator=rng) + 0.5
        ).to(torch.float8_e4m3fn)
        global_scale = torch.full((EXPERTS,), 0.05, device="cuda")
        for name, value in (
            (f"{projection}_weight", codes),
            (f"{projection}_weight_scale", scales),
            (f"{projection}_input_scale", torch.ones_like(global_scale)),
            (
                f"{projection}_weight_scale_2",
                global_scale[:, None].repeat(1, 2)
                if projection == "w13"
                else global_scale,
            ),
        ):
            layer.register_parameter(
                name, torch.nn.Parameter(value, requires_grad=False)
            )
            skinny_layer.register_parameter(
                name, torch.nn.Parameter(value.clone(), requires_grad=False)
            )

    method = ModelOptNvFp4SM70MoEMethod(NS(quant_method="NVFP4"), layer.moe_config)
    method.process_weights_after_loading(layer)
    skinny = Nvfp4SkinnySm70Experts.__new__(Nvfp4SkinnySm70Experts)
    skinny.quant_config = NS(
        gemm1_clamp_limit=10.0,
        g1_alphas=skinny_layer.w13_weight_scale_2[:, 0],
        g2_alphas=skinny_layer.w2_weight_scale_2,
    )
    skinny._w1_block_scales = skinny_layer.w13_weight_scale
    skinny._w2_block_scales = skinny_layer.w2_weight_scale
    skinny._sm70_skinny_pf_prefill = False
    skinny._scale_mode = 0
    skinny._scale_caches = None
    skinny.process_weights_after_loading(skinny_layer)
    return (method, layer), (skinny, skinny_layer)


def _inputs(m):
    rng = torch.Generator(device="cuda").manual_seed(20 + m)
    x = torch.randn(m, HIDDEN, dtype=torch.float16, device="cuda", generator=rng) * 0.5
    router = torch.rand(m, EXPERTS, device="cuda", generator=rng)
    router[:, 0] = 1.0  # Also exercise an expert that spans every row block.
    weights, ids = router.topk(TOPK)
    return x, weights / weights.sum(-1, keepdim=True), ids.int()


def _time_pair(first, second):
    # The full expert banks exceed L2. Capture batches of calls, then alternate
    # the two routes in the same window with only one sync per measurement.
    repeats = 200
    graphs = []
    for call in (first, second):
        call()
        torch.accelerator.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(repeats):
                call()
        graphs.append(graph)
    times: list[list[float]] = [[], []]
    for _ in range(5):
        for graph, samples in zip(graphs, times):
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) * 1000 / repeats)
    return tuple(median(samples) for samples in times)


def _compare(a, b):
    # The split-K and router reduction order differ. Use the same layer-scale
    # error bound as the existing SM70 AWQ grouped-decode comparison.
    difference = (a.float() - b.float()).abs().max().item()
    scale = b.float().abs().max().item()
    assert difference <= 1e-2 * scale + 2**-24
    return difference


@pytest.mark.parametrize("m", ROWS)
def test_awq_grouped_vs_turbomind(awq_layer, m):
    method, layer = awq_layer
    x, weights, ids = _inputs(m)
    assert _hy4_grouped_chunks(
        x, weights, ids, layer.sm70_grouped_moe_tuning.hy4_max_chunks
    )

    def grouped():
        layer.sm70_awq_hy4_grouped_decode = True
        return method.apply(layer, x, weights, ids, None, None)

    def turbomind():
        layer.sm70_awq_hy4_grouped_decode = False
        return method.apply(layer, x, weights, ids, None, None)

    baseline = turbomind().clone()
    candidate = grouped().clone()
    error = _compare(candidate, baseline)
    # Compare the same row in isolation and the same chunks outside apply's
    # chunking. Batch size and chunk boundaries must not change the row bits.
    row = m - 1
    single = method.apply(layer, x[row:], weights[row:], ids[row:], None, None)
    assert torch.equal(candidate[row:], single)
    if m > 32:
        mid = (m + 1) // 2
        for start, end in ((0, mid), (mid, m)):
            chunk = method.apply(
                layer, x[start:end], weights[start:end], ids[start:end], None, None
            )
            assert torch.equal(candidate[start:end], chunk)

    grouped_us, tm_us = _time_pair(grouped, turbomind)
    layer.sm70_awq_hy4_grouped_decode = True
    print(
        f"AWQ M={m} grouped_us={grouped_us:.2f} tm_us={tm_us:.2f} max_abs={error:.6g}"
    )


def test_awq_changed_weight_byte_changes_output(awq_layer):
    method, layer = awq_layer
    x, weights, ids = _inputs(6)
    baseline = method.apply(layer, x, weights, ids, None, None).clone()
    # Expert 0 is active on every row. Change one packed W2 byte on the bank
    # actually read by the kernel; restore it for the other tests.
    byte = layer.w2_tm_weight[0].view(torch.uint8).flatten()[:1]
    byte.bitwise_xor_(255)
    try:
        changed = method.apply(layer, x, weights, ids, None, None)
        assert not torch.equal(changed, baseline)
    finally:
        byte.bitwise_xor_(255)


@pytest.mark.parametrize("m", ROWS)
def test_nvfp4_turbomind_vs_skinny(nvfp4_layers, m):
    (method, layer), (skinny, skinny_layer) = nvfp4_layers
    x, weights, ids = _inputs(m)
    out = torch.empty_like(x)

    def turbomind():
        return method.apply(layer, x, weights, ids, None, None)

    def previous():
        skinny.apply(
            out,
            x,
            skinny_layer.w13_weight,
            skinny_layer.w2_weight,
            weights,
            ids,
            MoEActivation.SILU,
            EXPERTS,
            None,
            None,
            None,
            None,
            None,
            None,
            False,
        )
        return out

    error = _compare(turbomind(), previous())
    tm_us, skinny_us = _time_pair(turbomind, previous)
    print(
        f"NVFP4 M={m} tm_us={tm_us:.2f} skinny_us={skinny_us:.2f} max_abs={error:.6g}"
    )
