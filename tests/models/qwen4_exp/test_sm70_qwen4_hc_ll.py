# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4-35B-A3B (H2048/R256) HC LL admission, packs and routing on CPU."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.config.kernel import KernelConfig
from vllm.distributed import parallel_state
from vllm.model_executor import parameter
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.models.qwen4_exp.nvidia import hyperconnection as hc
from vllm.models.qwen4_exp.nvidia import sm70_fp16_hc
from vllm.models.qwen4_exp.nvidia.sm70_fp16_gemv import Qwen38SM70FP16LinearMethod

_WIDTH = 8192


def _unpack_down(packed):
    return packed.permute(0, 3, 1, 2, 4).reshape(96, _WIDTH)


def _unpack_up(packed):
    # (tile, g, half, stream, n, k) -> (stream, tile * 8 + n, g * 16 + half * 8 + k)
    return packed.permute(3, 0, 4, 1, 2, 5).reshape(4, 512, 256)


@pytest.mark.parametrize("rows", [272, 256])
def test_shard_packs_keep_rank_rows_and_columns(rows):
    down = torch.randn((rows, _WIDTH)).half()
    up = torch.randn((_WIDTH, 256)).half()
    full_down = torch.nn.functional.pad(down, (0, 0, 0, 272 - rows))
    lora_rows, injection = [], None
    for rank in range(4):
        d = sm70_fp16_hc._pack_qwen4_hc_ll_weight(down, "down", rank)
        u = sm70_fp16_hc._pack_qwen4_hc_ll_weight(up, "up", rank)
        assert d.shape == (3, 512, 2, 32, 8) and u.shape == (64, 16, 2, 4, 8, 8)
        local = _unpack_down(d)
        assert torch.equal(local[:72], full_down[64 * rank : 64 * rank + 72])
        assert not local[72:].count_nonzero()
        lora_rows.append(local[:64])
        if rank == 3:
            injection = local[64:68]
        shard = up.reshape(4, 2048, 256)[:, 512 * rank : 512 * (rank + 1)]
        assert torch.equal(_unpack_up(u), shard)
    assert torch.equal(torch.cat(lora_rows), full_down[:256])
    assert torch.equal(injection, full_down[256:260])


@pytest.fixture
def fp32_partials():
    # The SM70 worker keeps FP32 partial reductions.
    matmul = torch.backends.cuda.matmul
    old = matmul.allow_fp16_reduced_precision_reduction
    matmul.allow_fp16_reduced_precision_reduction = False
    yield
    matmul.allow_fp16_reduced_precision_reduction = old


def _tp_group(monkeypatch, ca=None):
    monkeypatch.setattr(
        parallel_state,
        "get_tp_group",
        lambda: SimpleNamespace(
            rank_in_group=2, device_communicator=SimpleNamespace(ca_comm=ca)
        ),
    )
    monkeypatch.setattr(
        ops, "supports_sm70_qwen38_hc_replicated", lambda: True, raising=False
    )
    monkeypatch.setattr(ops, "supports_sm70_qwen38_hc_batch", lambda: True)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))


@pytest.mark.parametrize("ll", [False, True])
def test_one_switch_point_selects_the_pack(monkeypatch, fp32_partials, ll):
    monkeypatch.setenv("VLLM_SM70_QWEN38_HC_PREFER_REPLICATED", "1")
    _tp_group(monkeypatch)
    monkeypatch.setattr(
        sm70_fp16_hc, "get_tp_hc_ll", lambda: SimpleNamespace() if ll else None
    )
    assert sm70_fp16_hc._use_replicated_hc_batch() is not ll
    shapes = {}
    for role, shape in (("down", (272, _WIDTH)), ("up", (_WIDTH, 256))):
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(
            torch.randn(shape).half(), requires_grad=False
        )
        layer._sm70_qwen38_hc_batch_role = role
        sm70_fp16_hc._prepare_hc_batch_weight(layer)
        shapes[role] = layer._sm70_qwen38_hc_batch_packed.shape
        if ll:
            assert torch.equal(
                layer._sm70_qwen38_hc_batch_packed,
                sm70_fp16_hc._pack_qwen4_hc_ll_weight(layer.weight, role, 2),
            )
    if ll:
        assert shapes == {"down": (3, 512, 2, 32, 8), "up": (64, 16, 2, 4, 8, 8)}
    else:
        assert shapes == {"down": (9, 512, 2, 32, 8), "up": (256, 16, 2, 4, 8, 8)}


def _linear(monkeypatch):
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_world_size", lambda: 1)
    return ReplicatedLinear(
        16, 16, bias=False, params_dtype=torch.float16, disable_tp=True
    )


def _qwen4_modules(monkeypatch):
    model = torch.nn.Module()
    for name, combined in (("mix", True), ("final", False)):
        child = torch.nn.Module()
        child.hidden_size, child.lora_rank, child.hc_count = 2048, 256, 4
        child.use_combine = combined
        down = (
            "input_mix_weight_down_block_inject"
            if combined
            else ("input_mix_weight_down")
        )
        setattr(child, down, _linear(monkeypatch))
        child.input_mix_weight_up = _linear(monkeypatch)
        setattr(model, name, child)
    return model


@pytest.mark.parametrize(
    "ll,fused,replicated",
    [
        (True, False, False),
        (True, True, False),
        (False, True, True),
        (False, False, True),
    ],
)
def test_qwen4_admission_follows_hc_ll(monkeypatch, ll, fused, replicated):
    monkeypatch.setenv("VLLM_SM70_QWEN38_FUSED_HC_FP16", "1" if fused else "0")
    monkeypatch.setattr(
        sm70_fp16_hc, "get_tp_hc_ll", lambda: SimpleNamespace() if ll else None
    )
    monkeypatch.setattr(
        sm70_fp16_hc,
        "current_platform",
        SimpleNamespace(is_device_capability=lambda _: True),
    )
    monkeypatch.setattr(sm70_fp16_hc, "_exact_runtime_contract", lambda _: True)
    monkeypatch.setattr(sm70_fp16_hc, "_batch_runtime_contract", lambda _: True)
    monkeypatch.setattr(sm70_fp16_hc, "_use_replicated_hc_batch", lambda: replicated)
    workspace = Mock()
    monkeypatch.setattr(sm70_fp16_hc, "_qwen4_replicated_hc_workspace", workspace)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=4),
        speculative_config=None,
        kernel_config=KernelConfig(sm70_hc_down_fixed_order=True),
    )
    model = _qwen4_modules(monkeypatch)
    sm70_fp16_hc.enable_qwen38_sm70_fp16_fused_hc(model, torch.float16, config)

    mix, final = model.mix, model.final
    down = mix.input_mix_weight_down_block_inject
    marked = ll or fused
    assert getattr(mix, "_sm70_qwen38_fp16_fused_hc", False) is marked
    assert getattr(down, "_sm70_hc_ll_enabled", False) is ll
    assert getattr(final, "_sm70_qwen38_fp16_fused_hc_no_combine", False) is marked
    for layer in (down, final.input_mix_weight_down, final.input_mix_weight_up):
        assert getattr(layer, "_sm70_qwen38_hc_batch_role", None) == (
            None
            if not marked
            else ("up" if layer is final.input_mix_weight_up else "down")
        )
        assert isinstance(layer.quant_method, Qwen38SM70FP16LinearMethod) is marked
    # Only the replicated route reserves its wide-batch workspace.
    assert workspace.called is (marked and not ll)


def _mock_ll(monkeypatch, rows):
    project = Mock(
        return_value=(torch.ones((rows, 2048)).half(), torch.ones((rows, 4)).half())
    )
    monkeypatch.setattr(
        sm70_fp16_hc, "get_tp_hc_ll", lambda: SimpleNamespace(project=project)
    )
    return project


# Routing tests on CPU tensors: the HC bodies launch Triton kernels, which run
# under the interpreter on CPU hosts but need device tensors on CUDA hosts. The
# device kernels are covered by tests/kernels/test_sm70_hc_ll_h2048.py and
# tests/kernels/test_sm70_hcx_h2048.py.
_cpu_routing_only = pytest.mark.skipif(
    torch.cuda.is_available(), reason="CPU-tensor routing test"
)


def _run_hc_op_bodies(monkeypatch):
    # The HC custom ops have no CPU kernel on hosts with CUDA; run their
    # bodies so these CPU-tensor tests hold there too.
    from vllm.models.qwen4_exp.nvidia.ops import hc as hc_ops

    for name in ("silu", "gate_mix", "combine", "combine_norm"):
        monkeypatch.setattr(
            torch.ops.vllm,
            f"qwen4_exp_hc_{name}",
            getattr(hc_ops, f"_hc_{name}"),
            raising=False,
        )
    for name in ("qwen38_sm70_fp16_fused_hc", "qwen38_sm70_fp16_fused_hc_no_combine"):
        monkeypatch.setattr(
            torch.ops.vllm, name, getattr(sm70_fp16_hc, f"_{name}"), raising=False
        )


@pytest.mark.parametrize("rows", [1, 2, 8, 9, 16, 17, 32, 40, 41, 64])
def test_combined_projection_uses_ll_for_every_row_count(monkeypatch, rows):
    x = torch.randn((rows, _WIDTH)).half()
    down = torch.zeros((272, _WIDTH), dtype=torch.float16)
    up = torch.zeros((_WIDTH, 256), dtype=torch.float16)
    packs = [
        sm70_fp16_hc._pack_qwen4_hc_ll_weight(w, r, 0)
        for w, r in ((down, "down"), (up, "up"))
    ]
    project = _mock_ll(monkeypatch, rows)
    # The op body: the registered op has no CPU kernel on hosts with CUDA.
    run = sm70_fp16_hc._qwen38_sm70_fp16_fused_hc
    block, injection = run(x, down, up, *packs, False, False, True)
    project.assert_called_once()
    assert torch.equal(project.call_args.args[0], x)
    assert project.call_args.args[1:] == tuple(packs)
    assert torch.equal(block, project.return_value[0])


@_cpu_routing_only
def test_projection_without_ll_admission_keeps_the_old_route(monkeypatch):
    _run_hc_op_bodies(monkeypatch)
    x = torch.randn((8, _WIDTH)).half()
    down = torch.zeros((272, _WIDTH), dtype=torch.float16)
    up = torch.zeros((_WIDTH, 256), dtype=torch.float16)
    project = _mock_ll(monkeypatch, 8)
    run = sm70_fp16_hc._qwen38_sm70_fp16_fused_hc
    block, injection = run(x, down, up, None, None, False, False, False)
    project.assert_not_called()
    assert block.shape == (8, 2048) and injection.shape == (8, 4)


@_cpu_routing_only
@pytest.mark.parametrize("rows,use_ll", [(1, True), (64, True), (65, False)])
def test_final_mixer_uses_ll_up_to_64_rows(monkeypatch, rows, use_ll):
    _run_hc_op_bodies(monkeypatch)
    x = torch.randn((rows, _WIDTH)).half()
    down = (torch.randn((256, _WIDTH)) * 0.01).half()
    up = (torch.randn((_WIDTH, 256)) * 0.01).half()
    packs = [
        sm70_fp16_hc._pack_qwen4_hc_ll_weight(w, r, 0)
        for w, r in ((down, "down"), (up, "up"))
    ]
    project = _mock_ll(monkeypatch, rows)
    block = sm70_fp16_hc._qwen38_sm70_fp16_fused_hc_no_combine(x, down, up, *packs)
    if use_ll:
        project.assert_called_once()
        assert torch.equal(block, project.return_value[0])
        return
    project.assert_not_called()
    lora = hc.hc_silu(torch.nn.functional.linear(x, down), 4)
    expected = hc.hc_gate_mix(x, torch.nn.functional.linear(lora, up), 4)
    torch.testing.assert_close(block, expected, rtol=0, atol=0)


def test_communicator_output_width_follows_input(monkeypatch):
    from vllm.distributed.device_communicators import sm70_hc_ll

    calls = []
    ll = SimpleNamespace(
        partial=None,
        down_counter=None,
        up_counter=None,
        down_ptrs=None,
        up_ptrs=None,
        down_seq=None,
        up_seq=None,
        rank=0,
        empty=None,
    )
    monkeypatch.setattr(
        sm70_hc_ll,
        "ops",
        SimpleNamespace(sm70_hc_ll_fused_down_up_out=lambda *a: calls.append(a)),
    )
    for width in (8192, 10240):
        x = torch.zeros((3, width), dtype=torch.float16)
        out, injection = sm70_hc_ll.Sm70HcLLCommunicator.project(ll, x, None, None)
        assert out.shape == (3, width // 4) and injection.shape == (3, 4)
    assert len(calls) == 2
