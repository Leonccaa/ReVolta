# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the ReVolta project
"""CPU interpreter: the small-batch PLE n-gram kernel matches the CPU path.

The request count is a runtime argument of the kernel, so the counts below
cross every BLOCK_R bucket up to the default ngram_max_requests (32).
"""

import os
import random

import pytest
import torch

from vllm.model_executor.kernels.ple.ngram import sm70_ple_ngram_ids
from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpNGramEmbedding

if os.environ.get("TRITON_INTERPRET") != "1":
    pytest.skip("CPU requires TRITON_INTERPRET=1", allow_module_level=True)

EOS = 248044


def _embedding():
    layer = object.__new__(Qwen4ExpNGramEmbedding)
    torch.nn.Module.__init__(layer)
    layer.eos_token_id = EOS
    layer.layer_multipliers = torch.tensor(
        [-7046029254386353131, -4658895280553007687, -7723592293110705685]
    )
    layer.ngram_heads_vocab_sizes = torch.arange(20000101, 20000117)
    layer.ngram_heads_offsets = torch.arange(16) * 20000117
    return layer


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("requests", [1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32])
@pytest.mark.parametrize("decode", [True, False])
def test_kernel_matches_cpu_reference(dtype, requests, decode):
    rng = random.Random(requests * 2 + decode)
    if decode:
        lengths = [1] * requests
    else:
        # Zero-length requests produce duplicate starts.
        lengths = [rng.choice([0, 1, 2, 3, 5]) for _ in range(requests)]
        lengths[-1] += max(0, 2 - sum(lengths))
    starts = [0]
    for length in lengths:
        starts.append(starts[-1] + length)
    tokens = starts[-1]
    ids = torch.tensor([rng.randrange(248320) for _ in range(tokens)], dtype=dtype)
    ids[::4] = EOS
    query_start_loc = torch.tensor(starts, dtype=dtype)
    context = torch.tensor(
        [
            [rng.choice([EOS, rng.randrange(248320)]) for _ in range(2)]
            for _ in range(requests)
        ],
        dtype=dtype,
    )
    layer = _embedding()

    actual = sm70_ple_ngram_ids(
        ids,
        query_start_loc,
        context,
        layer.layer_multipliers,
        layer.ngram_heads_vocab_sizes,
        layer.ngram_heads_offsets,
        EOS,
    )
    expected = layer._compute_ngram_ids_cpu_small(ids, query_start_loc, context)
    assert torch.equal(actual, expected)
