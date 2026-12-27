# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import msgspec
import numpy as np
import pytest

from vllm import SamplingParams
from vllm.v1.engine import (
    EngineCoreOutput,
    EngineCoreOutputs,
    EngineCoreRequest,
    FinishReason,
)
from vllm.v1.engine.core_client import _with_packed_prompt
from vllm.v1.engine.output_processor import OutputProcessor
from vllm.v1.outputs import LogprobsLists
from vllm.v1.request import Request
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder


def _request(ids: list[int]) -> EngineCoreRequest:
    return EngineCoreRequest(
        request_id="test",
        external_req_id="test",
        prompt_token_ids=ids,
        mm_features=None,
        sampling_params=SamplingParams(logprobs=0, detokenize=False),
        pooling_params=None,
        arrival_time=1.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )


@pytest.mark.parametrize("size", [3, 64])
@pytest.mark.parametrize("rust", [False, True])
def test_packed_prompt(size: int, rust: bool):
    ids = list(range(size))
    original = _request(ids)
    # Rust sends unsigned token IDs, Python uses signed int32.
    if rust:
        packed = msgspec.structs.replace(
            original, prompt_token_ids=np.array(ids, dtype=np.uint32)
        )
    else:
        packed = _with_packed_prompt(original)
    wire = MsgpackEncoder(size_threshold=128).encode(packed)
    assert len(wire) == (1 if size == 3 else 2)
    decoded = MsgpackDecoder(EngineCoreRequest).decode(wire)
    request = Request.from_engine_core_request(decoded, block_hasher=None)
    assert request.prompt_token_ids == ids
    request.prompt_token_ids.append(42)
    assert original.prompt_token_ids is ids
    assert len(ids) == size


def test_batch_slots_and_chunk_offset():
    # The model runner emitted two tokens for request 0 and three for
    # request 1. Reorder them, omit a row after stop, and skip one output.
    source = LogprobsLists(
        np.arange(10, 15, dtype=np.int32).reshape(-1, 1),
        np.full((5, 1), -0.5, dtype=np.float32),
        np.ones(5, dtype=np.int32),
        [0, 2],
    )
    batch = EngineCoreOutputs(
        outputs=[
            EngineCoreOutput("other", [12, 13]),
            EngineCoreOutput("no-logprobs", [42]),
            EngineCoreOutput("test", [10, 11], finish_reason=FinishReason.LENGTH),
        ],
        packed_logprobs=source.gather_requests([(0, 1, 2), (2, 0, 2)], 3),
    )
    wire = MsgpackEncoder().encode(batch)
    raw = msgspec.msgpack.decode(wire[0])
    assert raw[1][2][4] == FinishReason.LENGTH
    assert raw[8] is None
    assert raw[9][3] == [0, 2, 2]
    decoded = MsgpackDecoder(EngineCoreOutputs).decode(wire)
    packed = decoded.packed_logprobs
    assert packed is not None
    assert packed.slice_request(0).logprob_token_ids.tolist() == [[12], [13]]
    assert len(packed.slice_request(1).logprobs) == 0
    processor = OutputProcessor(tokenizer=None, log_stats=False)
    processor.add_request(_request([1]), prompt=None)
    result = processor.process_outputs(
        decoded.outputs[2:], packed_logprobs=packed, output_offset=2
    )
    choice = result.request_outputs[0].outputs[0]
    assert [list(row) for row in choice.logprobs] == [[10], [11]]
