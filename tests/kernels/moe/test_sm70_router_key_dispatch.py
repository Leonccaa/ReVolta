# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU route guards for the lossless FP16 E512/K10 sort-key specialization."""

from unittest.mock import Mock

import pytest
import torch

from vllm.model_executor.layers.fused_moe.router import fused_topk_router as mod


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("rows", [1, 2, 5, 10, 16, 17])
def test_packed_half_key_preserves_dtype_and_batch_guards(monkeypatch, dtype, rows):
    calls = []

    class Kernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                calls.append((grid, kwargs))

            return launch

    monkeypatch.setattr(mod, "_sm70_qwen38_router_topk_kernel", Kernel())
    x = torch.empty(rows, 512, dtype=dtype)
    weights = torch.empty(rows, 10, dtype=torch.float32)
    ids = torch.empty(rows, 10, dtype=torch.int32)
    mod._sm70_qwen38_router_topk(weights, ids, torch.empty_like(ids), x)
    assert len(calls) == 1
    grid, kwargs = calls[0]
    assert grid == (rows,)
    assert kwargs["PACKED_HALF_KEY"] == (rows <= 16 and dtype == torch.float16)
    assert kwargs["num_warps"] == 8  # Keep the FP32 normalization reduction.


def test_qwen4_35b_packed_top8_dispatch(monkeypatch):
    calls = []

    class Kernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                calls.append((grid, kwargs))

            return launch

    generic = Mock(side_effect=lambda weights, ids, *args: (weights, ids))
    monkeypatch.setattr(mod, "_sm70_qwen38_router_topk_kernel", Kernel())
    monkeypatch.setattr(mod, "dispatch_topk_softmax_func", lambda **_: generic)
    monkeypatch.setattr(mod.current_platform, "is_device_capability", lambda _: True)
    monkeypatch.setattr(mod.envs, "VLLM_SM70_QWEN38_ROUTER_TOPK", True)
    monkeypatch.setattr(mod.envs, "VLLM_SM70_MTP_ROUTER_TOP16", True)

    for rows in (4, 8, 16):
        args = (
            torch.empty(rows, 2048, dtype=torch.float16),
            torch.empty(rows, 256, dtype=torch.float16),
            8,
            True,
        )
        mod.fused_topk(*args)
        grid, kwargs = calls.pop()
        assert grid == (rows,)
        assert (kwargs["E"], kwargs["K"], kwargs["BLOCK_E"]) == (256, 8, 256)
        assert kwargs["PACKED_HALF_KEY"] and kwargs["SELECT_TOP16"]

    monkeypatch.setattr(mod.envs, "VLLM_SM70_QWEN38_ROUTER_TOPK", False)
    mod.fused_topk(*args)
    assert calls == []
    generic.assert_called_once()


@pytest.mark.parametrize(
    "rows,enabled",
    [
        (16, True),
        (17, True),
        (20, True),
        (21, True),
        (64, True),
        (65, True),
        (21, False),
    ],
)
def test_native_router_wide_dispatch(monkeypatch, rows, enabled):
    monkeypatch.setattr(mod.envs, "VLLM_SM70_QWEN38_ROUTER_TOPK", False)
    monkeypatch.setattr(mod.envs, "VLLM_SM70_QWEN38_NATIVE_ROUTER_TOPK", enabled)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(mod.current_platform, "is_device_capability", lambda _: True)
    monkeypatch.setattr(mod, "_sm70_native_router_available", lambda: True)
    calls = []

    def native(name):
        def run(*args):
            calls.append(name)

        return run

    monkeypatch.setattr(
        torch.ops.vllm_sm70_router, "top10", native("top10"), raising=False
    )
    monkeypatch.setattr(
        torch.ops.vllm_sm70_router, "top10_batch", native("top10_batch"), raising=False
    )

    def generic(weights, ids, source, logits, renormalize):
        calls.append("generic")
        return weights, ids

    monkeypatch.setattr(mod, "dispatch_topk_softmax_func", lambda **_: generic)
    mod.fused_topk(
        torch.empty(rows, 2560), torch.empty(rows, 512, dtype=torch.float16), 10, True
    )
    expected = "generic"
    if enabled and 17 <= rows <= 64:
        expected = "top10" if rows <= 20 else "top10_batch"
    assert calls == [expected]


@pytest.mark.parametrize(
    "rows,enabled,expected",
    [
        (1, True, "native"),
        (8, True, "native"),
        (9, True, "native"),
        (64, True, "native"),
        (65, True, "generic"),
        (16, False, "generic"),
    ],
)
def test_native_e256_router_dispatch(monkeypatch, rows, enabled, expected):
    monkeypatch.setattr(mod.envs, "VLLM_SM70_QWEN38_NATIVE_ROUTER_TOPK", enabled)
    # The packed selector has its own cases; keep it out of this dispatch.
    monkeypatch.setattr(mod.envs, "VLLM_SM70_QWEN38_ROUTER_TOPK", False)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(mod.current_platform, "is_device_capability", lambda _: True)
    monkeypatch.setattr(mod, "_sm70_native_router_available", lambda: True)
    calls = []

    def native(weights, ids, source, logits):
        assert weights.shape == ids.shape == source.shape == (rows, 8)
        assert logits.shape == (rows, 256)
        calls.append("native")

    def generic(weights, ids, source, logits, renormalize):
        calls.append("generic")
        return weights, ids

    monkeypatch.setattr(
        torch.ops.vllm_sm70_router, "top8_e256_batch", native, raising=False
    )
    monkeypatch.setattr(mod, "dispatch_topk_softmax_func", lambda **_: generic)
    mod.fused_topk(
        torch.empty(rows, 2048), torch.empty(rows, 256, dtype=torch.float16), 8, True
    )
    assert calls == [expected]


@pytest.mark.parametrize("rows", [5, 10])
@pytest.mark.parametrize("select_top16", [False, True])
def test_mtp_public_route_preserves_graph_weights_ids_and_source_rows(
    monkeypatch, rows, select_top16
):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("SM70 required")
    monkeypatch.setenv("VLLM_SM70_QWEN38_ROUTER_TOPK", "1")
    monkeypatch.setattr(mod.envs, "VLLM_SM70_MTP_ROUTER_TOP16", select_top16)
    x = torch.zeros(rows, 512, device="cuda", dtype=torch.float16)
    hidden = torch.zeros(rows, 2560, device="cuda", dtype=torch.float16)
    ref = (
        torch.empty(rows, 10, device="cuda", dtype=torch.float32),
        torch.empty(rows, 10, device="cuda", dtype=torch.int32),
        torch.empty(rows, 10, device="cuda", dtype=torch.int32),
    )

    def control():
        mod._sm70_qwen38_router_topk_kernel[(rows,)](
            x,
            *ref,
            E=512,
            K=10,
            M=rows,
            BLOCK_E=512,
            PACKED_HALF_KEY=False,
            num_warps=8,
        )

    def candidate():
        return mod.fused_topk(hidden, x, 10, True)

    for _ in range(3):
        control()
        candidate()
    torch.accelerator.synchronize()
    graphs = [torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()]
    with torch.cuda.graph(graphs[0]):
        control()
    with torch.cuda.graph(graphs[1]):
        actual = candidate()
    for replay in range(12):
        x.normal_(0, (0.001, 0.1, 1.0, 30.0)[replay % 4])
        if replay == 0:
            x.zero_()
            x[:, ::2] = -0.0
        elif replay == 1:
            x.copy_((torch.arange(512, device="cuda") % 7).half())
        elif replay == 2:
            x[:, 0] = float("nan")
        elif replay == 3:
            x.fill_(-float("inf"))
        for result in actual:
            result.fill_(-777)
        for graph in graphs:
            graph.replay()
        for got, expected in zip(actual, ref):
            assert torch.equal(got.view(torch.int32), expected.view(torch.int32))
