# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dense fallback must reuse one projection and retain exact sampling logits."""

import os
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm.model_executor.layers import logits_processor as logits_module
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.v1.worker.gpu.sample.states import SamplingStates
from vllm.v1.worker.gpu.spec_decode.dflash2 import sparse_rejection


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("scale,soft_cap", [(1.0, None), (0.5, None), (0.5, 3.0)])
@pytest.mark.parametrize("padding", [0, 3])
def test_cached_fallback_matches_full_logits(
    monkeypatch, dtype, scale, soft_cap, padding
):
    torch.manual_seed(21)
    local = torch.randn(8, 64, dtype=dtype)
    project = Mock(side_effect=lambda *args, **kwargs: local.clone())
    head = SimpleNamespace(
        quant_method=SimpleNamespace(apply=project),
        maybe_get_sm70_dflash2_top20=lambda *args: None,
        shard_indices=SimpleNamespace(
            num_org_vocab_padding=padding, org_vocab_start_index=0
        ),
    )
    processor = LogitsProcessor(
        64, org_vocab_size=64 - padding, scale=scale, soft_cap=soft_cap
    )
    monkeypatch.setattr(
        logits_module, "get_tensor_model_parallel_world_size", lambda: 1
    )
    gather = Mock(side_effect=lambda logits: logits)
    monkeypatch.setattr(processor, "_gather_logits", gather)
    hidden = torch.empty(8, 4, dtype=dtype)
    expected = processor.forward(head, hidden)
    expected_ids = expected.argsort(dim=-1, descending=True, stable=True)[:, :21]
    expected_values = expected.gather(1, expected_ids).float()
    project.reset_mock()
    gather.reset_mock()

    ids, values, fallback = processor.get_topk_tokens_and_logits_with_fallback(
        head, hidden, 21
    )
    assert fallback is not None
    assert torch.equal(ids, expected_ids)
    assert torch.equal(values, expected_values)
    gather.assert_not_called()
    actual = fallback()
    assert torch.equal(actual, expected)
    project.assert_called_once()
    gather.assert_called_once()


def test_fused_candidates_do_not_require_dense_logits(monkeypatch):
    ids = torch.arange(21).reshape(1, 21)
    values = torch.arange(21, dtype=torch.float32).reshape(1, 21)
    head = SimpleNamespace(
        maybe_get_sm70_dflash2_top20=lambda *args: (values, ids),
        quant_method=SimpleNamespace(apply=Mock(side_effect=AssertionError("dense"))),
        weight=torch.empty(64, 4),
    )
    monkeypatch.setattr(
        logits_module, "get_tensor_model_parallel_world_size", lambda: 1
    )
    result = LogitsProcessor(64).get_topk_tokens_and_logits(head, torch.empty(1, 4), 21)
    assert torch.equal(result[0], ids)


def test_local_window_ties_and_value_bits():
    if os.environ.get("TRITON_INTERPRET") == "1":
        device = "cpu"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        pytest.skip("CUDA or CPU Triton interpreter required")
    scores = torch.full((4, 16403), -float("inf"), device=device)
    # The cutoff tie needs IDs on both sides of the first scan tile.
    scores[0, 8190:8210:2] = -0.0
    scores[0, 8191:8210:2] = 0.0
    scores[0, 16365:16400] = 0.0
    scores[0, 16380:16390] = 0.5
    scores[1].fill_(-2.0)
    scores[2, 4098] = -0.0
    scores[2, 16401] = 0.0
    # The previous selector ranks every NaN first and preserves its payload.
    scores[3, 20] = 1.0
    scores[3, 2048:2070] = float("nan")
    scores[3].view(torch.int32)[2048] = -4194303

    def check(values, ids):
        ordered = scores.masked_fill(scores.isnan(), float("inf"))
        ordered.masked_fill_(ordered == 0, 0.0)
        order = ordered.argsort(dim=-1, descending=True, stable=True)[:, :21]
        assert torch.equal(ids, order)
        assert torch.equal(
            values.view(torch.int32), scores.gather(1, order).view(torch.int32)
        )

    check(*logits_module.select_topk_by_score_and_id(scores, 21))
    if device == "cuda":
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            values, ids = logits_module.select_topk_by_score_and_id(scores, 21)
        scores[1, 16376:16400] = 2.0
        graph.replay()
        check(values, ids)


@pytest.mark.parametrize("tp", [1, 2, 4])
@pytest.mark.parametrize("window", [21, 24, 64])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
def test_target_window_matches_full_vocab_order(monkeypatch, tp, window, device):
    vocab = 248320
    shard_width = vocab // tp
    logits = torch.full((3, vocab), -14.0, device=device)
    logits[0, :1024] = 24.0
    logits[0, 4200:4218] = 24.125
    for rank in range(tp):
        start = rank * shard_width
        # Both the high group and the window-spanning zero tie cross TP ranks.
        logits[1, start : start + 6] = 24.125
        logits[1, start + 6 : start + 134 : 2] = -0.0
        logits[1, start + 7 : start + 134 : 2] = 0.0
    # Negative FP32 ordering, -inf and preservation of the original values.
    logits[2].fill_(-float("inf"))
    logits[2, 4:8] = logits.new_tensor([-2.0, -0.5, -2.0, -0.125])

    processor = LogitsProcessor(vocab)
    hidden = torch.empty(3, 4, device=device)

    def select_shard(rank):
        local = logits[:, rank * shard_width : (rank + 1) * shard_width]
        head = SimpleNamespace(
            quant_method=SimpleNamespace(apply=lambda *_args, **_kwargs: local),
            maybe_get_sm70_dflash2_top20=Mock(
                side_effect=AssertionError("approximate support")
            ),
            shard_indices=SimpleNamespace(
                num_org_vocab_padding=0, org_vocab_start_index=rank * shard_width
            ),
        )
        result = processor.get_topk_tokens_and_logits_with_fallback(
            head, hidden, window
        )
        head.maybe_get_sm70_dflash2_top20.assert_not_called()
        assert result[2] is not None
        return result[:2]

    monkeypatch.setattr(
        logits_module, "get_tensor_model_parallel_world_size", lambda: 1
    )
    if tp > 1:
        shards = [select_shard(rank) for rank in range(tp)]
        ids, values = zip(*shards)
        monkeypatch.setattr(
            logits_module, "get_tensor_model_parallel_world_size", lambda: tp
        )
        monkeypatch.setattr(
            logits_module,
            "tensor_model_parallel_all_gather",
            Mock(side_effect=[torch.cat(values, dim=-1), torch.cat(ids, dim=-1)]),
        )
    actual_ids, actual_values = select_shard(0)
    expected_ids = logits.argsort(dim=-1, descending=True, stable=True)[:, :window]
    expected_values = logits.gather(-1, expected_ids)
    assert torch.equal(actual_ids, expected_ids)
    assert torch.equal(
        actual_values.view(torch.int32), expected_values.view(torch.int32)
    )
    assert actual_ids[0, 18:20].tolist() == [0, 1]


@pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1", reason="CPU Triton interpreter required"
)
@pytest.mark.parametrize("gather_rank", [False, True])
@pytest.mark.parametrize(
    "temperature, width, needs_dense",
    [(1.6, 24, False), (0.7, 24, True), (1.0, 21, False)],
)
def test_single_request_cutoff_on_every_rank(
    monkeypatch, gather_rank, temperature, width, needs_dense
):
    class Speculator:
        def get_sparse_draft_logits(self):
            return None, None

    monkeypatch.setattr(sparse_rejection, "DFlash2Speculator", Speculator)
    monkeypatch.setattr(
        sparse_rejection.envs, "VLLM_SM70_DFLASH2_SPARSE_TARGET_REJECTION", True
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (7, 0))
    monkeypatch.setattr(
        sparse_rejection, "_supports_sparse_sampling_contract", lambda *args: True
    )
    vocab_size = 32768
    logits = torch.randn(8, vocab_size) if gather_rank else None
    fallback = Mock(return_value=logits)
    probe_ids = torch.arange(24).repeat(8, 1)
    scores = torch.arange(24, 0, -1, dtype=torch.float32).repeat(8, 1)
    expected_ids = probe_ids[:, :20].clone()
    if temperature == 1.6:
        # Only scaling ties ranks 20-23. ID 1000 must displace ID 2000.
        probe_ids[3, 19:23] = torch.tensor([2000, 1000, 1001, 1002])
        scores[3, 19] = 1.600000262260437
        scores[3, 20:23] = 1.6000001430511475
        expected_ids[3, 19] = 1000
    else:
        scores[3, 19:] = scores[3, 19].item()

    def probe(_, k):
        assert k == width
        return probe_ids[:, :k], scores[:, :k], fallback

    compact = Mock(return_value=(torch.zeros(1, 8), torch.tensor([1])))
    monkeypatch.setattr(
        sparse_rejection, "dflash2_sparse_topk_rejection_sample", compact
    )
    model = SimpleNamespace(
        get_topk_tokens_and_logits=Mock(side_effect=AssertionError("legacy call")),
        get_topk_tokens_and_logits_with_fallback=probe,
    )
    states = SimpleNamespace(
        vocab_size=vocab_size,
        temperature=SimpleNamespace(
            np=np.array([temperature]), gpu=torch.tensor([temperature])
        ),
        top_p=SimpleNamespace(gpu=torch.tensor([0.8])),
        seeds=SimpleNamespace(gpu=torch.tensor([42])),
    )
    states.apply_temperature = lambda x, mapping, idx: SamplingStates.apply_temperature(
        states, x, mapping, idx
    )
    batch = SimpleNamespace(
        has_structured_output_reqs=False,
        num_reqs=1,
        num_tokens=8,
        positions=torch.arange(8),
        input_ids=torch.arange(8),
        idx_mapping=torch.tensor([0]),
        cu_num_logits=torch.tensor([0, 8]),
        idx_mapping_np=np.array([0]),
        is_prefilling_np=np.zeros(1, dtype=bool),
        cu_num_logits_np=np.array([0, 8]),
        expanded_idx_mapping=torch.zeros(8, dtype=torch.int32),
    )
    result = sparse_rejection.try_dflash2_sparse_target_rejection(
        model,
        Speculator(),
        SimpleNamespace(
            sampler=SimpleNamespace(
                sampling_states=states, reasoning_eos=None, use_fp64_gumbel=False
            ),
            num_speculative_steps=7,
            compact_window=64,
        ),
        SimpleNamespace(device=SimpleNamespace(type="cuda")),
        batch,
        None,
    )
    if needs_dense:
        compact.assert_not_called()
        assert isinstance(result, sparse_rejection.DFlash2LogitsFallback)
        assert result.logits is logits
        fallback.assert_called_once()
    else:
        fallback.assert_not_called()
        compact.assert_called_once()
        ids, values = compact.call_args.args[:2]
        torch.testing.assert_close(ids, expected_ids)
        torch.testing.assert_close(values, scores[:, :20] / temperature)
