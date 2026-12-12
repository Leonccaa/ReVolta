# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.config.kernel import KernelConfig, Sm70HeadConfig
from vllm.model_executor.layers import logits_processor as lp
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from vllm.models.qwen4_exp.nvidia import sm70_bounded_target_head as bth
from vllm.models.qwen4_exp.nvidia import sm70_mtp_head


def _head(rows=64, width=2560, start=64, padding=0):
    head = VocabParallelEmbedding.__new__(VocabParallelEmbedding)
    nn.Module.__init__(head)
    head.quant_method = UnquantizedEmbeddingMethod()
    torch.manual_seed(7)
    head.weight = nn.Parameter(
        torch.randn(rows, width).mul_(0.02).half(), requires_grad=False
    )
    head.shard_indices = SimpleNamespace(
        org_vocab_start_index=start,
        num_org_vocab_padding=padding,
        num_added_elements=0,
    )
    return head


def _config(tp=4, method="mtp", draft="greedy", flag=True, tuning=None):
    kernel = KernelConfig(sm70_mtp_bounded_target_head=flag)
    if tuning is not None:
        kernel.sm70_head = tuning
    return SimpleNamespace(
        speculative_config=SimpleNamespace(method=method, draft_sample_method=draft),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp),
        kernel_config=kernel,
        lora_config=None,
    )


@pytest.fixture
def sm70(monkeypatch):
    monkeypatch.setattr(
        bth,
        "current_platform",
        SimpleNamespace(is_device_capability=lambda cap: cap == 70),
    )
    # Keep the pre-pack INT8 codes and scales visible to the emulated GEMM.
    monkeypatch.setattr(
        bth.sm70_ops, "fp8_qpn8_prepare_sm70", lambda q, s: (q, s), raising=False
    )


@pytest.mark.parametrize(
    ("kwargs", "head_kwargs", "admitted"),
    [
        ({}, {}, True),
        ({"tp": 1}, {}, False),
        ({"method": "dflash"}, {}, False),
        ({"draft": "probabilistic"}, {}, False),
        ({}, {"padding": 32}, False),
        ({}, {"width": 2048}, False),
        ({}, {"rows": 48}, False),
    ],
)
def test_admission(sm70, kwargs, head_kwargs, admitted):
    head = _head(**head_kwargs)
    prepared = bth.prepare_mtp_bounded_target_head(head, _config(**kwargs))
    assert (prepared is not None) is admitted


def test_model_prepare_respects_flag_and_routes_top_tokens(sm70):
    # The full model module needs the multimodal stack (torchvision).
    qmodel = pytest.importorskip("vllm.models.qwen4_exp.nvidia.model")
    head = _head()
    for flag, expect in ((False, False), (True, True)):
        target = qmodel.Qwen4ExpForCausalLM.__new__(qmodel.Qwen4ExpForCausalLM)
        nn.Module.__init__(target)
        object.__setattr__(target, "_sm70_target_head", None)
        target.vllm_config = _config(flag=flag)
        target.lm_head = head
        seen: list[nn.Module] = []

        def top_tokens(h, x, seen=seen):
            seen.append(h)
            return x

        target.logits_processor = SimpleNamespace(get_top_tokens=top_tokens)
        target.prepare_sm70_bounded_target_head()
        assert (target._sm70_target_head is not None) is expect
        target.get_top_tokens(torch.zeros(1))
        assert (seen[0] is not head) is expect


def test_shared_int8_codes(sm70, monkeypatch):
    head = _head()
    head.weight.data[3].zero_()
    prepared = bth.prepare_mtp_bounded_target_head(head, _config())
    draft = sm70_mtp_head.MTPQPN8LogitsProcessor(248320, head.weight)
    assert draft.codes is prepared.codes and draft.scales is prepared.scales
    assert draft.codes.dtype == torch.int8
    independent_codes, independent_scales = sm70_mtp_head.prepare_mtp_draft_qpn8_weight(
        head.weight
    )
    assert torch.equal(draft.codes, independent_codes)
    assert torch.equal(draft.scales, independent_scales)
    unshared = sm70_mtp_head.MTPQPN8LogitsProcessor(248320, head.weight.detach())
    assert unshared.codes.dtype == torch.int8
    assert torch.equal(unshared.codes, draft.codes)
    assert torch.equal(unshared.scales, draft.scales)


@pytest.mark.parametrize("limit", [None, 2])
def test_local_pair_routing(sm70, monkeypatch, limit):
    processor = lp.LogitsProcessor(256)
    tuning = None if limit is None else Sm70HeadConfig(mtp_bounded_max_rows=limit)
    original = _head()
    original.cpu_linear = torch.nn.functional.linear
    head = bth.prepare_mtp_bounded_target_head(original, _config(tuning=tuning))
    sentinel = torch.tensor([[1.0, 2.0]])
    monkeypatch.setattr(bth, "_bounded_pair", lambda *a: sentinel)
    monkeypatch.setattr(original, "maybe_get_sm70_lm_head_top1", lambda *a: None)
    limit = 12 if limit is None else limit
    x = torch.randn(limit + 1, 2560, dtype=torch.float16)
    assert processor._get_local_top1_pair(head, x[:limit], None) is sentinel
    values, indices = torch.nn.functional.linear(x, original.weight).max(dim=-1)
    expected = torch.stack([values.float(), (indices + head.start).float()], dim=-1)
    torch.testing.assert_close(processor._get_local_top1_pair(head, x, None), expected)


def _emulate_native(monkeypatch, dense_calls):
    def gemm(out, x, codes, scales, split_k, nacc, fast, prefetch):
        assert codes.dtype == torch.int8
        assert (nacc, fast, prefetch) == (2, True, False)
        represented = (codes.half() * scales.half()).half().float()
        out.copy_((x.float() @ represented.t()).half())

    def candidate_scores(scores, x, weight, ids, tiled):
        rows = weight.float()[ids.long()]
        scores.copy_(torch.einsum("rk,rck->rc", x.float(), rows).half())

    def masked_head(scores, x, weight, flags, tiled):
        dense_calls.append(int((flags == 0).sum()))
        dense = (x.float() @ weight.float().t()).half()
        keep = (flags != 0).view(-1, 1)
        scores.copy_(torch.where(keep, scores, dense))

    monkeypatch.setattr(bth.sm70_ops, "fp8_qpn8_gemm_sm70_out", gemm, raising=False)
    monkeypatch.setattr(
        torch.ops._C, "sm70_fp16_candidate_scores_out", candidate_scores, raising=False
    )
    monkeypatch.setattr(
        torch.ops._C, "sm70_fp16_masked_head_out", masked_head, raising=False
    )
    monkeypatch.setattr(bth, "_gather_bounded_packet", lambda packet: packet)


# The score kernel runs compiled on CUDA. The Triton 3.6 interpreter cannot run
# its bitwise not on uint32 with NumPy 2, so there is no CPU variant.
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("weak_bound", [False, True])
def test_bounded_pair_matches_dense_argmax(sm70, monkeypatch, weak_bound):
    pytest.importorskip("triton")
    dense_calls: list[int] = []
    _emulate_native(monkeypatch, dense_calls)
    vocab, width, start = 2048, 2560, 4096
    head = _head(rows=vocab, width=width, start=start)
    # A few clear winners keep the bound conclusive for the first rows.
    head.weight.data[17].mul_(8)
    head.weight.data[1500].mul_(8)
    head.weight.data = head.weight.data.cuda()
    prepared = bth.prepare_mtp_bounded_target_head(head, _config())
    if weak_bound:
        prepared.coefficients = prepared.coefficients.clone()
        prepared.coefficients[:, 0] = 1e4
    torch.manual_seed(3)
    x = torch.randn(3, width).half().cuda()
    x[0] = head.weight[17].float().mul(400).half()
    x[1] = head.weight[1500].float().mul(400).half()
    pairs = prepared.maybe_get_sm70_lm_head_top1_pair(x)
    reference = (x.float() @ head.weight.float().t()).half().float()
    assert pairs[:, 1].long().tolist() == (reference.argmax(-1) + start).tolist()
    assert torch.equal(pairs[:, 0], reference.max(-1).values)
    if weak_bound:
        assert dense_calls == [3]
    else:
        assert dense_calls[0] < 3
