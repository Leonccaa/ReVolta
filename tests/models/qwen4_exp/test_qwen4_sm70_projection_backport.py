# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from vllm.config import KernelConfig
from vllm.models.qwen4_exp.nvidia import qsa
from vllm.models.qwen4_exp.nvidia import sm70_fp16_gemv as gemv

_BATCH = "VLLM_SM70_QWEN38_BATCH_FASTPATH"
_NO_PACK = "VLLM_SM70_QWEN38_GDN_NO_PACK"
_VERIFY_ROWS = (4, 5, 8, 10, 12, 15, 16)


class _Linear(nn.Module):
    def __init__(self, role, shape):
        super().__init__()
        self.prefix = f"model.layers.0{role}"
        self.weight = nn.Parameter(torch.empty(shape, dtype=torch.float16))
        self.quant_method = gemv.UnquantizedLinearMethod()
        self.bias = None


@pytest.fixture
def sm70(monkeypatch):
    gemv.envs.disable_envs_cache()
    monkeypatch.setattr(gemv, "LinearBase", _Linear)
    monkeypatch.setattr(gemv.current_platform, "is_device_capability", lambda *_: True)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    monkeypatch.setattr(
        torch.backends.cuda,
        "matmul",
        NS(allow_fp16_accumulation=False, allow_fp16_reduced_precision_reduction=False),
    )
    monkeypatch.setenv("VLLM_SM70_QWEN38_FP16_GEMV", "1")
    monkeypatch.setenv("VLLM_SM70_QWEN38_FUSED_GDN_INPUT_FP16", "1")
    monkeypatch.setenv("VLLM_SM70_QWEN38_DUAL_COMPILE", "1")
    monkeypatch.setenv("VLLM_SM70_MTP_ROUTER_BATCH", "1")
    monkeypatch.setenv("VLLM_SM70_MTP_SHARED_BATCH", "1")
    monkeypatch.setenv(_NO_PACK, "0")
    monkeypatch.setenv(_BATCH, "1")
    yield
    gemv.envs.disable_envs_cache()


@pytest.mark.parametrize("quantization", ("fp8", "modelopt_mixed"))
@pytest.mark.parametrize("method", ("mtp", "dflash"))
@pytest.mark.parametrize("cache_dtype", ("int8", "float16"))
def test_target_projection_loader_admits_both_checkpoint_formats(
    sm70, monkeypatch, quantization, method, cache_dtype
):
    class TargetQSA(nn.Module):
        sm70_qsa_device_history = False

    monkeypatch.setattr(qsa, "Qwen4ExpQSAAttention", TargetQSA)
    config = NS(
        model_config=NS(
            architectures=["Qwen4ExpForCausalLM"],
            dtype=torch.float16,
            quantization=quantization,
        ),
        parallel_config=NS(tensor_parallel_size=4),
        cache_config=NS(cache_dtype=cache_dtype),
        speculative_config=NS(method=method),
        kernel_config=KernelConfig(sm70_qsa_input_batch=True),
    )
    for enabled in (False, True):
        monkeypatch.setenv(_NO_PACK, "0" if enabled else "1")
        target = TargetQSA()
        target.qkv_proj = _Linear(gemv._QSA_QKV_SUFFIX, (2560, 2048))
        target.indexer = nn.Module()
        target.indexer.index_qk_proj = _Linear(gemv._QSA_INDEX_SUFFIX, (640, 2048))
        target.in_proj_qkvz = _Linear(gemv._GDN_QKVZ_SUFFIX, (3072, 2048))
        target.in_proj_ba = _Linear(gemv._GDN_BA_SUFFIX, (16, 2048))
        target.gqa_interleaved_layout = target.disable_tp_for_ba_proj = False
        target.o_proj = _Linear(gemv._QSA_OUT_SUFFIX, (2048, 1024))
        target.shared_up = _Linear(gemv._SHARED_UP_SUFFIX, (256, 2048))
        target.quantized_qsa = TargetQSA()
        target.quantized_qsa.qkv_proj = NS(quant_method=object())
        quantized_index = _Linear(gemv._QSA_INDEX_SUFFIX, (640, 2048))
        target.quantized_qsa.indexer = nn.Module()
        target.quantized_qsa.indexer.index_qk_proj = quantized_index
        gemv.enable_qwen38_sm70_fp16_gemv(
            target, torch.float16, config, target_qsa=True
        )
        assert target.qkv_proj._sm70_prepare_qsa_input_batch
        assert target.indexer.index_qk_proj._sm70_prepare_qsa_input_batch
        assert target.sm70_qwen38_fp16_fused_input
        assert (
            getattr(target.in_proj_qkvz, "_sm70_qwen38_prepare_gdn_batch", False)
            == enabled
        )
        assert (
            getattr(target.in_proj_ba, "_sm70_qwen38_prepare_gdn_batch", False)
            == enabled
        )
        assert target.o_proj._sm70_qwen38_dense_batch
        assert target.shared_up._sm70_qwen4_prepare_router_shared
        assert not hasattr(quantized_index, "_sm70_prepare_qsa_input_batch")


@pytest.mark.parametrize(
    ("shape", "method", "expected"),
    [
        # Qwen4-35B-A3B: the batch kernels cover every verify width.
        ((256, 2048), "mtp", True),
        ((256, 2048), "dflash", True),
        ((256, 2048), None, False),
        # Flash-Next keeps its MTP-only admission.
        ((320, 2560), "mtp", True),
        ((320, 2560), "dflash", False),
        ((320, 2560), None, False),
    ],
)
def test_shared_expert_batch_admission_by_geometry(sm70, shape, method, expected):
    config = NS(
        model_config=NS(
            architectures=["Qwen4ExpForCausalLM"],
            dtype=torch.float16,
            quantization="fp8",
        ),
        parallel_config=NS(tensor_parallel_size=4),
        speculative_config=None if method is None else NS(method=method),
        kernel_config=KernelConfig(),
    )
    owner = nn.Module()
    owner.shared_up = _Linear(gemv._SHARED_UP_SUFFIX, shape)
    gemv.enable_qwen38_sm70_fp16_gemv(owner, torch.float16, config)
    shared_up = owner.shared_up
    assert getattr(shared_up, "_sm70_mtp_prepare_shared_batch", False) == expected
    assert hasattr(shared_up, "forward_fused_silu_and_mul") == expected


def test_gdn_qwen4_pack_and_dispatch(sm70, monkeypatch):
    qkvz = torch.empty(3072, 2048, dtype=torch.float16)
    raw_ba = torch.arange(16 * 2048, dtype=torch.int16).reshape(16, 2048)
    ba = raw_ba.view(torch.float16)
    packed = tuple(gemv._pack_gdn_input_weight(weight) for weight in (qkvz, ba))
    assert [p.shape for p in packed] == [(96, 128, 2, 32, 8), (1, 128, 2, 32, 8)]
    restored_ba = packed[1].permute(0, 3, 1, 2, 4).reshape(32, 2048)
    assert torch.equal(restored_ba[:16].view(torch.int16), raw_ba)
    assert not torch.count_nonzero(restored_ba[16:])
    native, row_major = Mock(), Mock()
    monkeypatch.setattr(gemv.ops, "qwen4_gdn_input_splitk4_sm70_out", native)
    monkeypatch.setattr(gemv, "gdn_input_rowmajor", row_major)
    for m in (*_VERIFY_ROWS, 24):
        x = torch.empty(m, 2048, dtype=torch.float16)
        native.reset_mock()
        out = gemv._qwen38_sm70_fp16_gdn_input(x, qkvz, ba, *packed)
        assert [t.shape for t in out] == [(m, n) for n in (2048, 1024, 8, 8)]
        native.assert_called_once_with(*out, x, *packed)
    for m, no_pack in ((25, "0"), (4, "1")):
        x = torch.empty(m, 2048, dtype=torch.float16)
        monkeypatch.setenv(_NO_PACK, no_pack)
        native.reset_mock()
        row_major.reset_mock()
        assert (
            gemv._qwen38_sm70_fp16_gdn_input(x, qkvz, ba, *packed)
            is row_major.return_value
        )
        row_major.assert_called_once_with(x, qkvz, ba, use_k4=False)
        native.assert_not_called()


def test_qsa_qwen4_splitk_and_packed_dispatch(sm70, monkeypatch):
    qkv = torch.empty(2560, 2048, dtype=torch.float16)
    index = torch.empty(640, 2048, dtype=torch.float16)
    packed = tuple(gemv._pack_qsa_input_weight(weight) for weight in (qkv, index))
    assert [p.shape for p in packed] == [(80, 128, 2, 32, 8), (20, 128, 2, 32, 8)]
    native, four_warp = Mock(), Mock()
    monkeypatch.setattr(gemv.ops, "qwen4_qsa_input_splitk4_sm70_out", native)
    monkeypatch.setattr(gemv.ops, "qwen4_qsa_input_packed_sm70_out", four_warp)
    for m in (*_VERIFY_ROWS, 32, 33, 40, 64):
        x = torch.empty(m, 2048, dtype=torch.float16)
        native.reset_mock()
        four_warp.reset_mock()
        out = gemv._qwen38_sm70_fp16_qsa_input(x, qkv, index, *packed)
        assert [t.shape for t in out] == [(m, 2560), (m, 640)]
        expected = native if m <= 32 else four_warp
        expected.assert_called_once_with(*out, x, *packed)
    monkeypatch.delenv(_BATCH)
    native.reset_mock()
    four_warp.reset_mock()
    x = torch.empty(4, 2048, dtype=torch.float16)
    out = gemv._qwen38_sm70_fp16_qsa_input(x, qkv, index, *packed)
    four_warp.assert_called_once_with(*out, x, *packed)
    native.assert_not_called()


def test_output_projection_candidate_and_gdn_fallback(sm70, monkeypatch):
    weight = torch.empty(2048, 1024, dtype=torch.float16)
    native, legacy = Mock(), Mock()
    monkeypatch.setattr(gemv.ops, "qwen4_dense_batch_out_sm70_out", native)
    monkeypatch.setattr(
        torch.ops._C, "qwen38_dense_batch_sm70_out", legacy, raising=False
    )
    for role in (gemv._GDN_OUT_SUFFIX, gemv._QSA_OUT_SUFFIX):
        for m in (2, *_VERIFY_ROWS, 40):
            native.reset_mock()
            x = torch.empty(m, 1024, dtype=torch.float16)
            out = gemv._qwen38_sm70_fp16_gemv(x, weight, role, dense_batch=True)
            native.assert_called_once_with(out, x, weight)
            assert out.shape == (m, 2048)
    legacy.assert_not_called()
    monkeypatch.delenv(_BATCH)
    native.reset_mock()
    x = torch.empty(4, 1024, dtype=torch.float16)
    out = gemv._qwen38_sm70_fp16_gemv(x, weight, gemv._GDN_OUT_SUFFIX, dense_batch=True)
    legacy.assert_called_once_with(out, x, weight)
    native.assert_not_called()


@pytest.mark.parametrize("history", (False, True))
def test_h4_qsa_output_uses_device_history_opt_in(sm70, monkeypatch, history):
    monkeypatch.delenv(_BATCH)
    monkeypatch.setattr(gemv, "_exact_runtime_contract", lambda _: True)
    monkeypatch.setattr(gemv, "_batch_runtime_contract", lambda _: True)
    config = NS(speculative_config=NS())
    owner = qsa.Qwen4ExpQSAAttention.__new__(qsa.Qwen4ExpQSAAttention)
    nn.Module.__init__(owner)
    owner.sm70_qsa_device_history = history
    owner.o_proj = _Linear(gemv._QSA_OUT_SUFFIX, (2048, 1024))
    gemv.enable_qwen38_sm70_fp16_gemv(owner, torch.float16, config)
    assert owner.o_proj._sm70_qwen38_dense_batch is history

    native = Mock()
    monkeypatch.setattr(gemv.ops, "qwen4_dense_batch_out_sm70_out", native)
    for rows in (4, 41):
        native.reset_mock()
        x = torch.empty(rows, 1024, dtype=torch.float16)
        out = gemv._qwen38_sm70_fp16_gemv(
            x,
            owner.o_proj.weight,
            owner.o_proj.prefix,
            dense_batch=owner.o_proj._sm70_qwen38_dense_batch,
        )
        assert out.shape == (rows, 2048)
        if history and rows == 4:
            native.assert_called_once_with(out, x, owner.o_proj.weight)
        else:
            native.assert_not_called()


def test_router_shared_joint_projection_uses_m1_to_m8(sm70, monkeypatch):
    router = _Linear(gemv._ROUTER_SUFFIX, (256, 2048))
    router.quant_method = gemv.Qwen38SM70FP16LinearMethod()
    shared_up = _Linear(gemv._SHARED_UP_SUFFIX, (256, 2048))
    shared_up._sm70_qwen4_prepare_router_shared = True
    shared_up._sm70_mtp_shared_packed = gemv._pack_shared_up_weight(
        shared_up.weight
    ).contiguous()
    native = Mock()
    monkeypatch.setattr(gemv.ops, "qwen38_router_shared_up_batch_fp32_sm70_out", native)
    monkeypatch.setattr(gemv, "use_sm70_decode_graph_semantics", lambda: True)
    for m in (1, 4, 5, 8):
        native.reset_mock()
        x = torch.empty(m, 2048, dtype=torch.float16)
        out = gemv.try_qwen4_router_shared_up(x, router, shared_up)
        assert [t.shape for t in out] == [(m, 256), (m, 128)]
        native.assert_called_once_with(
            *out, x, router.weight, shared_up._sm70_mtp_shared_packed
        )
    native.reset_mock()
    assert (
        gemv.try_qwen4_router_shared_up(
            torch.empty(9, 2048, dtype=torch.float16), router, shared_up
        )
        is None
    )
    native.assert_not_called()
