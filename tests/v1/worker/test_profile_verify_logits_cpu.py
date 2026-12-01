# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU check for the MRV2 speculative verification profile shape."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm.v1.sample.ops import topk_topp_sampler
from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

pytestmark = pytest.mark.skip_global_cleanup


@pytest.mark.parametrize(
    "max_num_reqs,max_num_tokens,widths",
    [(1, 4, [4]), (2, 11, [6, 5]), (16, 8192, [6] * 16)],
)
def test_dummy_sampler_profiles_verify_logits(
    monkeypatch, max_num_reqs, max_num_tokens, widths
):
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.max_num_reqs = max_num_reqs
    runner.max_num_tokens = max_num_tokens
    runner.decode_query_len = 6
    runner.input_buffers = InputBuffers(
        max_num_reqs, max_num_tokens, torch.device("cpu")
    )
    runner.vllm_config = None
    runner.model = SimpleNamespace(
        compute_logits=lambda hidden: torch.zeros(hidden.shape[0], 32)
    )
    runner.sampler = Mock()
    runner.rejection_sampler = Mock()
    runner.speculator = SimpleNamespace(draft_logits=None)
    monkeypatch.setattr(topk_topp_sampler, "warmup_top_k_top_p", lambda *args: None)

    runner._dummy_sampler_run(torch.zeros(max_num_reqs, 8))

    logits, batch, draft_logits = runner.rejection_sampler.call_args.args
    assert logits.shape == (sum(widths), 32)
    assert batch.num_reqs == len(widths)
    offsets = np.cumsum([0, *widths])
    np.testing.assert_array_equal(batch.cu_num_logits_np, offsets)
    assert batch.cu_num_logits.tolist() == offsets.tolist()
    assert batch.logits_indices.tolist() == list(range(sum(widths)))
    assert (
        batch.expanded_idx_mapping.tolist()
        == np.repeat(np.arange(len(widths)), widths).tolist()
    )
    assert batch.expanded_local_pos.tolist() == [
        pos for width in widths for pos in range(width)
    ]
    assert draft_logits is None
