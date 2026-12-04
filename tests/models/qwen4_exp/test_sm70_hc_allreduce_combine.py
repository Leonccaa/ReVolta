# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Admission and fallback of the Qwen4 push all-reduce + HC combine+norm."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.distributed.device_communicators import custom_all_reduce as car
from vllm.models.qwen4_exp.nvidia import hyperconnection as hc
from vllm.models.qwen4_exp.nvidia import sm70_moe_decode as moe


def _inputs(rows: int, width: int = 2048):
    return (
        torch.randn((rows, width), dtype=torch.float16),
        torch.randn((rows, 4 * width), dtype=torch.float16),
        torch.zeros((rows, 4), dtype=torch.float16),
        torch.zeros(4 * width, dtype=torch.float16),
    )


def _communicator(monkeypatch, capturing=True):
    ca = car.CustomAllreduce.__new__(car.CustomAllreduce)
    ca.disabled = False
    ca.world_size = 4
    ca.fully_connected = True
    ca.sm70_tp4_push_buffer_ptrs = [0, 0, 0, 0]
    ca._ptr = 7
    native = Mock()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(
        car.ops, "supports_sm70_push_allreduce_hc_combine_norm", lambda: True
    )
    monkeypatch.setattr(
        car.ops, "sm70_push_allreduce_hc_combine_norm", native, raising=False
    )
    return ca, native


@pytest.mark.parametrize(
    "rows,width,capturing,secondary,expected",
    [
        (1, 2048, True, False, True),
        (4, 2048, True, False, True),
        (16, 2048, True, True, True),
        (17, 2048, True, False, True),
        (24, 2048, True, True, True),
        (32, 2048, True, False, True),
        (48, 2048, True, True, True),
        (64, 2048, True, False, True),
        (65, 2048, True, False, False),
        (4, 2560, True, False, False),
        (4, 2048, False, False, False),
    ],
)
def test_push_combine_admission(
    monkeypatch, rows, width, capturing, secondary, expected
):
    ca, native = _communicator(monkeypatch, capturing)
    partial, residual, injection, weight = _inputs(rows, width)
    second = torch.randn_like(partial) if secondary else None
    result = ca.try_sm70_push_allreduce_hc_combine_norm(
        partial, second, residual, injection, weight, 1e-6
    )
    ca._ptr = 0  # nothing to dispose
    assert (result is not None) is expected
    assert native.call_count == int(expected)
    if expected:
        args = native.call_args.args
        assert args[0] == 7 and args[1] is partial and args[2] is second
        assert args[3] is residual and args[5] is weight and args[6] == 1e-6
        hidden, norm = result
        assert args[7] is hidden and args[8] is norm
        assert hidden.shape == norm.shape == residual.shape


def _baseline(res, block, inject, w, eps, hc_count):
    return res + block.repeat(1, hc_count), res - 1


@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("secondary", [False, True])
def test_qwen4_partial_prefers_push_combine(monkeypatch, fused, secondary):
    partial, residual, injection, weight = _inputs(4)
    second = torch.randn_like(partial) if secondary else None
    out = (torch.empty_like(residual), torch.empty_like(residual))
    try_fused = Mock(return_value=out if fused else None)
    ca = SimpleNamespace(try_sm70_push_allreduce_hc_combine_norm=try_fused)
    reduce = Mock(side_effect=lambda block: block * 4)
    ll = Mock()
    monkeypatch.setattr(
        hc,
        "get_tp_group",
        lambda: SimpleNamespace(device_communicator=SimpleNamespace(ca_comm=ca)),
    )
    monkeypatch.setattr(hc, "get_tp_hc_ll", ll)
    monkeypatch.setattr(hc, "tensor_model_parallel_all_reduce", reduce)
    monkeypatch.setattr(hc, "hc_combine_norm", _baseline)
    result = hc._hc_ll_combine_norm(
        partial, residual, injection, weight, 1e-6, 4, second
    )
    try_fused.assert_called_once_with(
        partial, second, residual, injection, weight, 1e-6
    )
    ll.assert_not_called()
    if fused:
        assert result is out
        reduce.assert_not_called()
    else:
        block = (partial if second is None else partial + second) * 4
        ref = _baseline(residual, block, injection, weight, 1e-6, 4)
        for output, expected in zip(result, ref):
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
        assert reduce.call_count == 1


def test_flash_next_partial_keeps_hc_ll(monkeypatch):
    partial, residual, injection, weight = _inputs(4, 2560)
    out = (torch.empty_like(residual), torch.empty_like(residual))
    ll = SimpleNamespace(combine_norm=Mock(return_value=out))
    group = Mock()
    monkeypatch.setattr(hc, "get_tp_group", group)
    monkeypatch.setattr(hc, "get_tp_hc_ll", lambda: ll)
    result = hc._hc_ll_combine_norm(partial, residual, injection, weight, 1e-6, 4)
    assert result is out
    group.assert_not_called()


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("reduce_results", [True, False])
def test_block_moe_decode_returns_unreduced_partial(monkeypatch, fp8, reduce_results):
    x = torch.empty(4, 2048, dtype=torch.float16)
    local, reduced = torch.empty_like(x), torch.empty_like(x)
    runner = moe.MoERunner.__new__(moe.MoERunner)
    torch.nn.Module.__init__(runner)
    runner._encode_layer_name = lambda: "layer"
    runner._maybe_reduce_final_output = Mock(return_value=reduced)
    block = SimpleNamespace(experts=SimpleNamespace(runner=runner))
    monkeypatch.setattr(
        moe,
        "get_forward_context",
        lambda: SimpleNamespace(
            no_compile_layers={"mlp": block},
            is_uniform_decode=True,
            additional_kwargs={},
            cudagraph_runtime_mode=moe.CUDAGraphMode.FULL,
        ),
    )
    monkeypatch.setattr(moe, "get_layer_from_name", lambda _: None)
    monkeypatch.setattr(moe, "_enabled", lambda: not fp8)
    monkeypatch.setattr(moe, "_fp8_enabled", lambda: fp8)
    monkeypatch.setattr(moe, "_loaded_experts", lambda _: object())
    monkeypatch.setattr(moe, "_fp8_runner", lambda _: runner)
    monkeypatch.setattr(moe, "_local_output", lambda *_: local)
    monkeypatch.setattr(moe, "_fp8_local_output", lambda *_: local)
    result = moe._forward(x, "mlp", reduce_results)
    assert result is (reduced if reduce_results else local)
    assert runner._maybe_reduce_final_output.call_count == int(reduce_results)


def test_block_moe_fallback_keeps_reduce_flag(monkeypatch):
    x = torch.empty(64, 2048, dtype=torch.float16)
    original = Mock(return_value=x)
    monkeypatch.setattr(
        moe,
        "get_forward_context",
        lambda: SimpleNamespace(
            no_compile_layers={"mlp": object()},
            is_uniform_decode=False,
            additional_kwargs={},
        ),
    )
    monkeypatch.setattr(moe.Qwen3NextSparseMoeBlock, "forward", original)
    assert moe._forward(x, "mlp", False) is x
    assert original.call_args.kwargs == {"reduce_results": False}


def _rank_sum(parts: list[torch.Tensor]) -> torch.Tensor:
    # Rank-order FP32 sum of the FP16 rank partials, as the push protocol.
    total = parts[0].float()
    for part in parts[1:]:
        total = total + part.float()
    return total.half()


def _reference(partials, secondaries, residual, injection, weight, eps):
    local = [
        p if s is None else p + s for p, s in zip(partials, secondaries, strict=True)
    ]
    block = _rank_sum(local).float()
    rows = residual.shape[0]
    res = residual.view(rows, 4, 2048).float()
    gain = 2.0 * torch.sigmoid(injection.float() / 4)
    hidden = (res + block[:, None, :] * gain[:, :, None]).half()
    x = hidden.float()
    rrms = torch.rsqrt(x.square().sum(-1, keepdim=True) / 2048 + eps)
    y = x * rrms
    y = (y + y * weight.view(4, 2048).float()).half()
    return hidden.view(rows, -1), y.view(rows, -1)


def _tp4_worker(rank: int, rendezvous: str) -> None:
    from datetime import timedelta

    import torch.distributed as dist

    torch.accelerator.set_device_index(rank)
    dist.init_process_group(
        backend="gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=60),
    )
    nccl = dist.new_group(backend="nccl", timeout=timedelta(seconds=60))
    group = dist.group.WORLD
    assert group is not None
    ca = car.CustomAllreduce(group, rank)
    try:
        if ca.sm70_tp4_push_buffer_ptrs is None:
            return
        dist.all_reduce(torch.zeros(1, device="cuda"), group=nccl)
        torch.accelerator.synchronize()
        eps = 1e-6
        fixtures = {}
        for rows, dual in (
            (1, False),
            (4, False),
            (9, True),
            (16, True),
            (17, False),
            (24, True),
            (32, False),
            (48, True),
            (64, True),
        ):
            partial = torch.zeros((rows, 2048), dtype=torch.float16, device="cuda")
            second = torch.zeros_like(partial) if dual else None
            residual = torch.zeros((rows, 8192), dtype=torch.float16, device="cuda")
            injection = torch.zeros((rows, 4), dtype=torch.float16, device="cuda")
            weight = torch.zeros(8192, dtype=torch.float16, device="cuda")
            plain = torch.zeros_like(partial[:16])
            graph = torch.cuda.CUDAGraph()
            with ca.capture(), torch.cuda.graph(graph):
                before = ca.custom_all_reduce(plain)
                fused = ca.try_sm70_push_allreduce_hc_combine_norm(
                    partial, second, residual, injection, weight, eps
                )
                after = ca.custom_all_reduce(plain)
            assert fused is not None
            fixtures[rows] = (
                (partial, second, residual, injection, weight, plain),
                (before, fused, after),
                graph,
            )
        # Shrink and growth between generations reuse the shared epoch words.
        for step, rows in enumerate((4, 16, 64, 1, 17, 48, 24, 9, 32, 64, 16, 4, 1)):
            inputs, outputs, graph = fixtures[rows]
            partial, second, residual, injection, weight, plain = inputs
            gen = torch.Generator(device="cuda").manual_seed(1000 * step + rank)
            for t in (partial, residual, injection, weight, plain):
                t.copy_(torch.randn(t.shape, generator=gen, device="cuda"))
            if second is not None:
                second.copy_(torch.randn(second.shape, generator=gen, device="cuda"))
            graph.replay()
            before, (hidden, norm), after = outputs
            gathered = []
            for t in (partial, second, plain):
                if t is None:
                    gathered.append([None] * 4)
                    continue
                parts = [torch.empty_like(t) for _ in range(4)]
                dist.all_gather(parts, t, group=nccl)
                gathered.append(parts)
            ref_hidden, ref_norm = _reference(
                gathered[0], gathered[1], residual, injection, weight, eps
            )
            ref_plain = _rank_sum(gathered[2])
            assert torch.equal(before, ref_plain) and torch.equal(after, ref_plain)
            # sigmoid/rsqrt approximations and the sum-of-squares order.
            torch.testing.assert_close(hidden, ref_hidden, rtol=2e-3, atol=2e-3)
            torch.testing.assert_close(norm, ref_norm, rtol=4e-3, atol=4e-3)
    finally:
        ca.close()
        dist.destroy_process_group()


@pytest.mark.skipif(torch.accelerator.device_count() < 4, reason="needs four SM70 GPUs")
def test_tp4_push_combine_graph_matches_reference(tmp_path) -> None:
    if any(torch.cuda.get_device_capability(i) != (7, 0) for i in range(4)):
        pytest.skip("needs SM70 GPUs")
    if not car.ops.supports_sm70_push_allreduce_hc_combine_norm():
        pytest.skip("needs the native push combine op")
    torch.multiprocessing.spawn(
        _tp4_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=4
    )
