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
    head.weight = SimpleNamespace(shape=(62080, 2560), dtype=torch.float16)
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
    monkeypatch.setattr(sm70_mtp_head, "prepare_mtp_draft_qpn8_weight", prepare)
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
        _draft_vocab_tail=None,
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


def test_static_draft_vocabulary_uses_the_qpn8_head(monkeypatch):
    # Qwen4-35B-A3B: hidden 2048, 65,536-entry static draft vocabulary at TP4.
    monkeypatch.setattr(
        mtp,
        "current_platform",
        SimpleNamespace(is_device_capability=lambda cap: cap == 70),
    )
    monkeypatch.setattr(
        sm70_mtp_head,
        "prepare_mtp_draft_qpn8_weight",
        lambda weight: (torch.empty(1, dtype=torch.int8), torch.ones(1)),
    )
    monkeypatch.setattr(
        sm70_mtp_head._sm70_ops,
        "fp8_qpn8_gemm_sm70_out",
        lambda logits, *a: logits.fill_(0),
    )

    def top1(pairs, partial, logits, valid, start):
        assert logits.shape[1] == valid == 16384 and start == 16384
        pairs[:, 0] = 6
        pairs[:, 1] = start + 7

    # A stand-in namespace: this case covers the route without the hot
    # top-1 operator, which a host with the built extension would provide.
    monkeypatch.setattr(
        torch.ops,
        "_C",
        SimpleNamespace(qwen38_mtp_local_top1_sm70_out=top1),
        raising=False,
    )
    draft = _make_admitted_draft()
    original = draft.logits_processor
    reduced = VocabParallelEmbedding.__new__(VocabParallelEmbedding)
    nn.Module.__init__(reduced)
    reduced.weight = SimpleNamespace(shape=(16384, 2048), dtype=torch.float16)
    reduced.shard_indices = SimpleNamespace(
        num_org_elements=16384, org_vocab_start_index=16384
    )
    runtime = SimpleNamespace(
        lm_head=reduced,
        logits_processor=lp.LogitsProcessor(65536),
        token_id_map=torch.arange(65536) * 3,
    )
    draft.prepare_sm70_mtp_draft_head(runtime)
    assert draft.logits_processor is original
    assert isinstance(runtime.logits_processor, sm70_mtp_head.MTPQPN8LogitsProcessor)

    monkeypatch.setattr(lp, "get_tensor_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(
        lp.LogitsProcessor, "_maybe_custom_top1_argmax", lambda *a: None
    )
    monkeypatch.setattr(
        lp,
        "tensor_model_parallel_all_gather",
        lambda pair, *, dim: torch.cat([pair * 0, pair, pair * 0, pair * 0], dim=-1),
    )
    runner = SimpleNamespace(
        _static_draft_vocab=runtime,
        _draft_vocab_tail=None,
        use_local_argmax_reduction=True,
    )
    actual = eagle.EagleSpeculator._sample_draft(
        runner,
        torch.zeros((1, 2048), dtype=torch.float16),
        torch.zeros(1),
        torch.zeros(1),
        torch.zeros(1),
        None,
    )
    assert actual.tolist() == [(16384 + 7) * 3]


@pytest.mark.parametrize(
    ("rows", "split_k"), [(1, 8), (12, 8), (16, 8), (20, 16), (33, None)]
)
def test_static_vocabulary_hot_top1_covers_multi_request_prefill(
    monkeypatch, rows, split_k
):
    # Qwen4-35B-A3B: built-in 147,456-entry vocabulary, 36,864 rows per TP4 rank.
    monkeypatch.setattr(
        sm70_mtp_head,
        "prepare_mtp_draft_qpn8_weight",
        lambda weight: (torch.empty(1, dtype=torch.int8), torch.ones(1)),
    )
    gemms = []

    def gemm(logits, hidden, codes, scales, *params):
        gemms.append(params)
        logits.fill_(0)

    def hot_top1(pairs, logits, hot_ids):
        assert logits.shape == (rows, 36864) and hot_ids.dtype == torch.int32
        assert hot_ids[0].item() == 73728 and hot_ids[-1].item() == 73728 + 36863
        pairs[:, 0] = 6
        pairs[:, 1] = hot_ids[7].float()

    monkeypatch.setattr(sm70_mtp_head._sm70_ops, "fp8_qpn8_gemm_sm70_out", gemm)
    monkeypatch.setattr(
        torch.ops._C, "sm70_mtp_hot_local_top1_out", hot_top1, raising=False
    )
    weight = SimpleNamespace(shape=(36864, 2048), device=torch.device("cpu"))
    processor = sm70_mtp_head.MTPQPN8LogitsProcessor(36864, weight, hot_start=73728)
    head = SimpleNamespace(weight=weight)
    hidden = torch.zeros((rows, 2048), dtype=torch.float16)
    if split_k is None:
        fallback = torch.zeros((rows, 2))
        monkeypatch.setattr(
            lp.LogitsProcessor, "_get_local_top1_pair", lambda *a: fallback
        )
        assert processor._get_local_top1_pair(head, hidden, None) is fallback
        assert not gemms
        return
    pairs = processor._get_local_top1_pair(head, hidden, None)
    assert gemms == [(split_k, 2, True)]
    assert pairs.tolist() == [[6, 73735]] * rows
