# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Built-in Qwen4 BPE + special-token static MTP draft vocabulary."""

from types import SimpleNamespace

import torch

import vllm.distributed.parallel_state as parallel_state
import vllm.model_executor.layers.vocab_parallel_embedding as vpe
from vllm.v1.spec_decode import static_draft_vocab as sdv

_VOCAB = 248320


def test_qwen4_ranking_keeps_top_bpe_ids_and_every_special_token():
    ranking = sdv.qwen4_bpe_special_ranking(sdv.QWEN4_BPE_SPECIAL_DEFAULT_SIZE)
    assert ranking.numel() == 147456 == ranking.unique().numel()
    assert torch.equal(ranking[:147423], torch.arange(147423))
    assert torch.equal(ranking[-33:], torch.arange(248044, 248077))


def test_qwen4_ranking_balances_tp4_rows():
    ranking = sdv.qwen4_bpe_special_ranking(147456)
    ranges = tuple((r * 62080, (r + 1) * 62080) for r in range(4))
    plan = sdv.build_static_draft_vocab_tp_plan(ranking.tolist(), ranges, 147456)
    assert [len(ids) for ids in plan.destination_token_ids] == [36864] * 4
    assert set(plan.gathered_token_ids) == set(ranking.tolist())


def test_builtin_name_needs_no_ranking_file(monkeypatch):
    monkeypatch.setattr(
        parallel_state,
        "get_tp_group",
        lambda: SimpleNamespace(world_size=1, rank_in_group=0),
    )

    class Head(torch.nn.Module):
        def __init__(self, num_embeddings, embedding_dim, **kwargs):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.empty(num_embeddings, embedding_dim, dtype=torch.float16),
                requires_grad=False,
            )
            self.quant_method = SimpleNamespace(
                process_weights_after_loading=lambda layer: None
            )

    monkeypatch.setattr(vpe, "ParallelLMHead", Head)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda device: None)
    weight = torch.arange(_VOCAB, dtype=torch.float16).view(-1, 1).repeat(1, 8)
    target = SimpleNamespace(
        weight=weight,
        num_embeddings_padded=_VOCAB,
        num_added_embeddings=0,
        num_embeddings_per_partition=_VOCAB,
        embedding_dim=8,
        shard_indices=SimpleNamespace(num_org_vocab_padding=0),
    )
    runtime = sdv.initialize_static_draft_vocab(
        target, sdv.QWEN4_BPE_SPECIAL_RANKING, 0, torch.device("cpu")
    )
    assert runtime.shortlist_size == 147456 and runtime.full_vocab_size == _VOCAB
    ids = runtime.token_id_map
    assert ids[-1].item() == 248076
    assert torch.equal(runtime.lm_head.weight[:, 0], weight[ids, 0])
