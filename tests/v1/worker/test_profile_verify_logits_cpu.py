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


def test_dummy_sampler_profiles_verify_logits(monkeypatch):
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.max_num_reqs = 16
    runner.max_num_tokens = 8192
    runner.decode_query_len = 6
    runner.input_buffers = InputBuffers(16, 8192, torch.device("cpu"))
    runner.vllm_config = None
    runner.model = SimpleNamespace(
        compute_logits=lambda hidden: torch.zeros(hidden.shape[0], 32)
    )
    runner.sampler = Mock()
    runner.rejection_sampler = Mock()
    runner.speculator = SimpleNamespace(draft_logits=None)
    monkeypatch.setattr(topk_topp_sampler, "warmup_top_k_top_p", lambda *args: None)

    runner._dummy_sampler_run(torch.zeros(16, 8))

    logits, batch, draft_logits = runner.rejection_sampler.call_args.args
    assert logits.shape == (96, 32)
    assert batch.num_reqs == 16
    np.testing.assert_array_equal(batch.cu_num_logits_np, np.arange(17) * 6)
    assert batch.logits_indices.tolist() == list(range(96))
    assert batch.expanded_idx_mapping.tolist() == np.repeat(np.arange(16), 6).tolist()
    assert batch.expanded_local_pos.tolist() == list(range(6)) * 16
    assert draft_logits is None
