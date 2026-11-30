# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.config import SpeculativeConfig
from vllm.model_executor.layers import logits_processor as lp
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from vllm.models.qwen4_exp.nvidia import mtp, sm70_mtp_head
from vllm.v1.worker.gpu.spec_decode.eagle import speculator as eagle


@pytest.mark.parametrize("enabled", [False, True])
def test_qpn8_draft_head_config_defaults_on(enabled):
    config = SpeculativeConfig(
        method="ngram", num_speculative_tokens=4, draft_qpn8_head=enabled
    )
    assert config.draft_qpn8_head is enabled
    assert (
        SpeculativeConfig(method="ngram", num_speculative_tokens=4).draft_qpn8_head
        is True
    )


def _make_admitted_draft(tp_size=4, sample_method="greedy", local_argmax=True):
    spec = SimpleNamespace(
        draft_qpn8_head=True,
        method="mtp",
        num_speculative_tokens=5,
        draft_sample_method=sample_method,
        rejection_sample_method="standard",
        use_local_argmax_reduction=local_argmax,
        parallel_drafting=False,
    )
    config = SimpleNamespace(
        speculative_config=spec,
        parallel_config=SimpleNamespace(tensor_parallel_size=tp_size),
    )
    head = VocabParallelEmbedding.__new__(VocabParallelEmbedding)
    nn.Module.__init__(head)
    head.quant_method = UnquantizedEmbeddingMethod()
    head.num_embeddings = head.org_vocab_size = 248320
    head.weight = SimpleNamespace(
        shape=(62080, 2560),
        dtype=torch.float16,
        _sm70_shared_qpn8=(torch.empty(1, dtype=torch.uint8), torch.ones(1)),
    )
    head.shard_indices = SimpleNamespace(
        num_org_elements=62080,
        org_vocab_start_index=62080,
        num_org_vocab_padding=0,
    )
    draft = mtp.Qwen4ExpMTP.__new__(mtp.Qwen4ExpMTP)
    nn.Module.__init__(draft)
    draft.vllm_config = config
    draft.config = SimpleNamespace(vocab_size=248320)
    draft.model = nn.Module()
    draft.lm_head = head
    draft.logits_processor = lp.LogitsProcessor(248320)
    return draft


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setattr(
        mtp,
        "current_platform",
        SimpleNamespace(is_device_capability=lambda cap: cap == 70),
    )

    def prepare(weight):
        assert weight.shape == (62080, 2560)
        return torch.empty(1, dtype=torch.int8), torch.ones(1, dtype=torch.float16)

    def gemm(logits, hidden, codes, scales, *params):
        assert hidden.is_contiguous() and params == (8, 2, True)
        assert codes.dtype == torch.int8
        logits.fill_(0)

    calls = []

    def top1(pairs, partial, logits, valid, start):
        assert valid == 62080 and start == 62080
        assert partial.shape == (len(pairs), 122, 2)
        pairs[:, 0] = 6
        pairs[:, 1] = start + 7
        calls.append(pairs)

    monkeypatch.setattr(
        torch.ops._C, "qwen38_mtp_local_top1_sm70_out", top1, raising=False
    )
    monkeypatch.setattr(sm70_mtp_head, "prepare_channel_int8_qpn8_weight", prepare)
    monkeypatch.setattr(sm70_mtp_head._sm70_ops, "fp8_qpn8_gemm_sm70_out", gemm)
    return calls


@pytest.mark.parametrize(
    ("rows", "tp_size", "sample_method", "local_argmax", "packed"),
    [
        (1, 4, "greedy", True, True),
        (8, 4, "greedy", True, True),
        (1, 1, "greedy", True, False),
        (1, 4, "greedy", False, False),
        (1, 4, "probabilistic", False, False),
    ],
)
def test_mrv2_load_draft_head_route(
    monkeypatch, native, rows, tp_size, sample_method, local_argmax, packed
):
    draft = _make_admitted_draft(tp_size, sample_method, local_argmax)
    original_processor = draft.logits_processor
    shared_head = draft.lm_head
    target = SimpleNamespace(lm_head=shared_head)
    draft.lm_head = None

    def share(target_model, config):
        draft.lm_head = target_model.lm_head
        return draft

    monkeypatch.setattr(eagle, "load_eagle_model", share)
    monkeypatch.setattr(eagle, "get_layers_from_vllm_config", lambda *a: {})
    spec = draft.vllm_config.speculative_config
    runner = SimpleNamespace(
        vllm_config=draft.vllm_config,
        speculative_config=spec,
        draft_model_config=SimpleNamespace(hf_config=SimpleNamespace()),
        method="mtp",
        use_local_argmax_reduction=local_argmax,
        _static_draft_vocab=None,
        _maybe_initialize_static_draft_vocab=lambda: None,
    )
    runner._validate_local_argmax_reduction = (
        lambda: eagle.EagleSpeculator._validate_local_argmax_reduction(runner)
    )
    monkeypatch.setattr(lp, "get_tensor_model_parallel_world_size", lambda: tp_size)
    monkeypatch.setattr(
        lp.LogitsProcessor, "_maybe_custom_top1_argmax", lambda *a: None
    )

    def gather(pair, *, dim):
        assert pair is native[-1] and dim == -1
        assert pair.dtype == torch.float32 and pair.stride() == (2, 1)
        return torch.cat([pair * 0, pair, pair * 0, pair * 0], dim=-1)

    monkeypatch.setattr(lp, "tensor_model_parallel_all_gather", gather)
    eagle.EagleSpeculator.load_model(runner, target)
    assert target.lm_head is draft.lm_head is shared_head
    if not packed:
        assert draft.logits_processor is original_processor
        return
    assert draft.logits_processor is not original_processor
    assert shared_head.weight._sm70_shared_qpn8[0].dtype == torch.uint8
    hidden = torch.zeros((rows, 2560), dtype=torch.float16)
    actual = eagle.EagleSpeculator._sample_draft(
        runner, hidden, torch.zeros(1), torch.zeros(1), torch.zeros(1), None
    )
    assert actual.dtype == torch.int64 and actual.tolist() == [62087] * rows
    assert len(native) == 1


def test_unaligned_head_is_not_repacked(native):
    draft = _make_admitted_draft()
    original = draft.logits_processor
    draft.lm_head.weight.shape = (62080, 2559)
    draft.prepare_sm70_mtp_draft_head()
    assert draft.logits_processor is original


def test_more_than_eight_rows_use_the_fp16_head(monkeypatch, native):
    draft = _make_admitted_draft()
    draft.prepare_sm70_mtp_draft_head()
    processor = draft.logits_processor
    hidden = torch.zeros((9, 2560), dtype=torch.float16)
    monkeypatch.setattr(draft.lm_head, "maybe_get_sm70_lm_head_top1", lambda *a: None)
    monkeypatch.setattr(
        draft.lm_head.quant_method,
        "apply",
        lambda *a, **kw: torch.tensor([[0, 9, 1]], dtype=torch.float16).repeat(9, 1),
    )
    pairs = processor._get_local_top1_pair(draft.lm_head, hidden, None)
    assert pairs.tolist() == [[9, 62081]] * 9 and not native
