# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The TP merge preserves the score/ID ordering and original value bits."""

import os

import pytest
import torch

from vllm.model_executor.layers.logits_processor import (
    _select_topk_score_id_keys,
    select_topk_by_score_and_id,
)


@pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1" and not torch.cuda.is_available(),
    reason="CUDA or CPU Triton interpreter required",
)
@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("k", [20, 22, 64])
@pytest.mark.parametrize("rows", [1, 5, 16])
@pytest.mark.parametrize("seed", [1, 17, 425])
def test_tp_merge_matches_reference(tp, k, rows, seed):
    device = "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda"
    generator = torch.Generator().manual_seed(seed)
    scores = torch.randn(rows, tp * k, generator=generator).to(device)
    ids = torch.stack(
        [torch.randperm(tp * k, generator=generator) for _ in range(rows)]
    ).to(device)
    # Ties both within and across shards, with distinct NaN payloads.
    for rank in range(tp):
        start = rank * k
        scores[:, start : start + 2] = 1.0
        scores[:, start + 2 : start + 4] = 0.0
        scores[:, start + 2] = -0.0
        scores[:, start + 4] = -float("inf")
        scores[:, start + 5] = float("nan")
        scores[:, start + 6].view(torch.int32).fill_(-4194303)
    scores[0].fill_(-float("inf"))
    for rank in range(tp):
        start = rank * k
        scores[0, start : start + 2] = 0.0
        scores[0, start] = -0.0
        scores[0, start + 2] = float("nan")
        scores[0, start + 3].view(torch.int32).fill_(-4194303)
    expected_values, expected_ids = _select_topk_score_id_keys(scores, k, ids)
    values, actual_ids = select_topk_by_score_and_id(scores, k, ids)
    assert torch.equal(actual_ids, expected_ids)
    assert torch.equal(values.view(torch.int32), expected_values.view(torch.int32))
