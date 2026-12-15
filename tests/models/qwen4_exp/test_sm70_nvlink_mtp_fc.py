# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from vllm import envs
from vllm.compilation.sm70_decode_graph import sm70_decode_graph_compilation
from vllm.distributed import communication_op
from vllm.distributed.device_communicators import sm70_hc_ll as hc_ll


def assert_bits(actual, expected):
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )


@pytest.mark.skipif(
    torch.cuda.is_available(),
    reason="drives the dispatch with CPU tensors; on a CUDA host the custom "
    "operators register for CUDA only",
)
@torch.inference_mode()
@pytest.mark.parametrize("rows", [1, 64, 65])
def test_mtp_fc_peer_runtime_rows_and_fallback(rows, monkeypatch):
    pytest.importorskip("torchvision")
    from vllm.models.qwen4_exp.nvidia import mtp

    monkeypatch.setattr(envs, "VLLM_SM70_QWEN38_DUAL_COMPILE", True)

    def gather(shard, dim=-1):
        return torch.cat(tuple(shard + rank for rank in range(4)), dim=dim)

    monkeypatch.setattr(
        communication_op, "get_tp_group", lambda: SimpleNamespace(all_gather=gather)
    )
    peer = Mock(side_effect=lambda e, h: gather(e.unsqueeze(-2) + h).flatten(-2))
    monkeypatch.setattr(
        hc_ll, "get_tp_hc_ll", lambda: SimpleNamespace(add_all_gather_fc=peer)
    )
    e = torch.randn(rows, 640, dtype=torch.float16)
    h = torch.randn(rows, 4, 640, dtype=torch.float16)
    expected = gather(e.unsqueeze(-2) + h).flatten(-2)
    predictor = SimpleNamespace(
        hc_count=4,
        hidden_size=2560,
        _sm70_nvlink_mtp_fc_peer=True,
        _sm70_mtp_pre_fc_norms=False,
        pre_fc_norm_embedding=nn.Identity(),
        pre_fc_norm_hidden=nn.Identity(),
        fc_embedding=lambda x: x[..., :640].contiguous(),
        fc_hidden=lambda x: x[..., :640].contiguous(),
    )
    project = mtp.Qwen4ExpMultiTokenPredictor._project_inputs
    embeds = F.pad(e, (0, 1920))
    hidden = F.pad(h, (0, 1920)).flatten(-2)
    assert_bits(project(predictor, embeds, hidden), expected)
    assert not peer.called
    with sm70_decode_graph_compilation():
        result = project(predictor, embeds, hidden)
    assert peer.call_count == int(rows <= 64)
    assert_bits(result, expected)


@pytest.mark.parametrize("rows", [9, 12, 16, 17, 24, 32, 48, 64])
def test_qwen4_pre_fc_norm_wide_draft_dispatch(rows, monkeypatch):
    from vllm.models.qwen4_exp.nvidia import mtp

    e = torch.zeros(rows, 2048, dtype=torch.float16)
    h = torch.zeros(rows, 8192, dtype=torch.float16)
    norm = SimpleNamespace(weight=torch.ones(1), variance_epsilon=1e-6)
    fused = Mock(return_value=(e, h))
    monkeypatch.setattr(torch.ops.vllm, "qwen4_mtp_pre_fc_norms", fused)
    monkeypatch.setattr(mtp, "tensor_model_parallel_all_gather", lambda x: x)
    predictor = SimpleNamespace(
        hc_count=4,
        hidden_size=2048,
        _sm70_nvlink_mtp_fc_peer=False,
        _sm70_mtp_pre_fc_norms=True,
        pre_fc_norm_embedding=norm,
        pre_fc_norm_hidden=norm,
        fc_embedding=lambda x: x[:, :512],
        fc_hidden=lambda x: x[:, :, :512],
    )
    with sm70_decode_graph_compilation():
        result = mtp.Qwen4ExpMultiTokenPredictor._project_inputs(predictor, e, h)
    fused.assert_called_once()
    assert result.shape == (rows, 2048)


@pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1",
    reason="requires the Triton interpreter",
)
@pytest.mark.parametrize("rows", [1, 4, 5, 9, 12, 16, 17, 24, 32, 48, 64])
@pytest.mark.parametrize("width", [2048, 2560])
def test_qwen4_fused_pre_fc_norms(rows, width):
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm
    from vllm.models.qwen4_exp.nvidia import mtp

    torch.manual_seed(15)
    e = torch.randn(rows, width, dtype=torch.float16)
    h = torch.randn(rows, 4 * width, dtype=torch.float16)
    # Make the difference between the two epsilons visible in FP16.
    e[0] *= 0.01
    h[0] *= 0.01
    ew = torch.randn(width, dtype=torch.float16)
    hw = torch.randn(4 * width, dtype=torch.float16)
    eps_e, eps_h = 1e-6, 1e-5
    en, hn = mtp._qwen4_mtp_pre_fc_norms(e, h, ew, hw, eps_e, eps_h)
    torch.testing.assert_close(
        en,
        GemmaRMSNorm._forward_static_no_residual(ew, eps_e, e),
        atol=2e-3,
        rtol=2e-3,
    )
    torch.testing.assert_close(
        hn,
        GemmaRMSNorm._forward_static_no_residual(hw, eps_h, h),
        atol=2e-3,
        rtol=2e-3,
    )


@pytest.mark.parametrize("width", [2048, 2560])
def test_kv_only_prefill_norms(monkeypatch, width):
    from vllm.models.qwen4_exp.nvidia import mtp

    rows = 96
    e = torch.zeros(rows, width, dtype=torch.float16)
    h = torch.zeros(rows, 4 * width, dtype=torch.float16)
    fused = Mock(return_value=(e, h))
    monkeypatch.setattr(torch.ops.vllm, "qwen4_mtp_pre_fc_norms", fused)
    monkeypatch.setattr(mtp, "tensor_model_parallel_all_gather", lambda x: x)

    predictor = mtp.Qwen4ExpMultiTokenPredictor.__new__(mtp.Qwen4ExpMultiTokenPredictor)
    nn.Module.__init__(predictor)
    predictor.hc_count = 4
    predictor.hidden_size = width
    predictor._sm70_mtp_pre_fc_norms = False
    predictor._sm70_prefill_norms = True
    predictor._sm70_nvlink_mtp_fc_peer = False
    predictor.layers = [Mock()]
    predictor.layers[0].attn_hyper_connection.mix.return_value = (None, h, None)
    predictor.embed_input_ids = lambda ids: e
    predictor.pre_fc_norm_embedding = predictor.pre_fc_norm_hidden = Mock(
        weight=torch.ones(1), variance_epsilon=1e-6, side_effect=lambda x: x
    )
    predictor.fc_embedding = predictor.fc_hidden = nn.Identity()
    predictor._project_inputs(e, h)
    fused.assert_not_called()
    ids = torch.arange(rows)
    predictor.forward_kv_only(ids, ids, h)
    fused.assert_called_once()
    predictor._sm70_prefill_norms = False
    predictor.forward_kv_only(ids, ids, h)
    fused.assert_called_once()
