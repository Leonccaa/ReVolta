# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os

import pytest
import torch

from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import prepare_dflash_inputs


def test_dflash_query_slots_at_context_limit():
    if os.getenv("TRITON_INTERPRET") == "1":
        device = torch.device("cpu")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        pytest.skip("Requires CUDA or the Triton interpreter")

    with device:
        batch = InputBatch.make_dummy(1, 4, InputBuffers(1, 4, device))
        batch.positions.copy_(torch.arange(124, 128))
        slots = torch.empty(3, dtype=torch.int64)
        prepare_dflash_inputs(
            input_buffers=InputBuffers(1, 3, device),
            query_slot_mapping=slots,
            context_positions=torch.empty(4, dtype=torch.int64),
            context_slot_mapping=torch.empty(4, dtype=torch.int64),
            sample_indices=torch.empty(2, dtype=torch.int32),
            sample_pos=torch.empty(2, dtype=torch.int64),
            sample_idx_mapping=torch.empty(2, dtype=torch.int32),
            temperature=torch.empty(1),
            seeds=torch.empty(1, dtype=torch.int64),
            input_batch=batch,
            num_sampled=torch.tensor([1]),
            num_rejected=torch.tensor([2]),
            last_sampled=torch.tensor([42]),
            next_prefill_tokens=torch.tensor([0]),
            input_temperature=torch.ones(1),
            input_seeds=torch.tensor([0]),
            block_table=torch.arange(9, 41, dtype=torch.int32).view(1, -1),
            block_size=4,
            cp_rank=0,
            cp_size=1,
            cp_interleave=1,
            parallel_drafting_token_id=0,
            num_query_per_req=3,
            num_speculative_steps=2,
            max_num_reqs=1,
            max_num_tokens=3,
            max_model_len=128,
        )

    # Two rejected tokens put the queries at 126, 127 and 128. The last
    # query must not reuse slot 160, which holds position 124.
    assert slots.tolist() == [162, 163, PAD_SLOT_ID]
