# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import dataclasses
import functools
from concurrent.futures import Future
from unittest.mock import MagicMock, Mock

import msgspec
import pytest
import safetensors.torch
import torch

from vllm.config import (
    CacheConfig,
    ECTransferConfig,
    KVTransferConfig,
    ModelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.config.multimodal import MultiModalConfig
from vllm.distributed.ec_transfer.ec_connector.cpu.common import ECCPUWorkerMetadata
from vllm.distributed.ec_transfer.ec_connector.cpu.protocol import XferAck, XferStatus
from vllm.distributed.ec_transfer.ec_connector.cpu.scheduler import ECCPUScheduler
from vllm.distributed.ec_transfer.ec_connector.cpu.session import (
    ConsumerSession,
    ConsumerSessionResults,
)
from vllm.distributed.ec_transfer.ec_connector.utils import PlaceholderMetadataResolver
from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.sampling_params import (
    RepetitionDetectionParams,
    SamplingParams,
    StructuredOutputsParams,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import FinishReason
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.outputs import (
    DraftTokenIds,
    ECConnectorOutput,
    KVConnectorOutput,
    ModelRunnerOutput,
    make_empty_encoder_model_runner_output,
)
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputGrammar, StructuredOutputManager

from .utils import EOS_TOKEN_ID, create_requests, create_scheduler, mock_kv

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize(
    "num_computed_tokens,expected_attention_ids",
    [
        (0, []),
        (1, [10]),
        (16, [10]),
        (17, [10, 11]),
        (64, [10, 11, 12, 13]),
    ],
)
def test_block_ids_for_computed_tokens_exclude_attention_lookahead(
    num_computed_tokens: int,
    expected_attention_ids: list[int],
):
    """Only attention blocks beyond the computed-token frontier are clipped.

    Non-attention state groups retain their allocator-defined block table.
    """
    manager = object.__new__(KVCacheManager)
    attention_spec = FullAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
    )
    manager.kv_cache_config = Mock(
        kv_cache_groups=[
            Mock(kv_cache_spec=attention_spec),
            Mock(kv_cache_spec=object()),
        ]
    )
    manager.get_block_ids = Mock(return_value=([10, 11, 12, 13], [20, 21, 22]))

    block_ids = manager.get_block_ids_for_computed_tokens(
        "request", num_computed_tokens
    )

    assert block_ids == (expected_attention_ids, [20, 21, 22])


def test_add_requests():
    scheduler = create_scheduler()
    requests = create_requests(num_requests=10)

    for i, request in enumerate(requests):
        scheduler.add_request(request)
        assert request.request_id in scheduler.requests
        assert len(scheduler.waiting) == i + 1


def test_finish_request():
    scheduler = create_scheduler()
    requests = create_requests(num_requests=10)
    for request in requests:
        scheduler.add_request(request)

    for i, request in enumerate(requests):
        scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
        assert request.request_id not in scheduler.requests
        assert len(scheduler.waiting) == 9 - i


def test_get_num_unfinished_requests():
    scheduler = create_scheduler()
    requests = create_requests(num_requests=10)
    for request in requests:
        scheduler.add_request(request)

    for i, request in enumerate(requests):
        scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_STOPPED)
        assert scheduler.get_num_unfinished_requests() == len(requests) - i - 1


@pytest.mark.parametrize(
    "enable_prefix_caching, prompt_logprobs",
    [
        (False, None),
        (True, 5),
    ],
)
def test_schedule(enable_prefix_caching: bool, prompt_logprobs: int | None):
    """Test scheduling.
    Two cases: default APC/no prompt logprobs; APC=True + prompt logprobs
    """
    scheduler = create_scheduler(enable_prefix_caching=enable_prefix_caching)
    requests = create_requests(num_requests=10, prompt_logprobs=prompt_logprobs)
    for request in requests:
        scheduler.add_request(request)

    # Test initial scheduling
    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == len(requests)
    assert output.scheduled_cached_reqs.num_reqs == 0
    assert len(output.finished_req_ids) == 0
    # Verify all requests are scheduled.
    for req_id, num_tokens in output.num_scheduled_tokens.items():
        assert num_tokens == len(requests[int(req_id)].prompt_token_ids)

    # Verify requests moved from waiting to running
    assert len(scheduler.waiting) == 0
    assert len(scheduler.running) == len(requests)
    for i, request in enumerate(requests):
        assert scheduler.running[i] == request


@pytest.mark.parametrize("running", [False, True])
def test_ec_admission_defers_multimodal_request(running):
    scheduler = create_scheduler(
        max_num_batched_tokens=32,
        max_model_len=128,
        use_ec_connector=True,
        ec_role="ec_consumer",
    )
    request = _make_encoder_instance_request(
        scheduler, text_prefix=32 if running else 0, image_tokens=32, text_suffix=64
    )
    connector = scheduler.ec_connector
    if running:
        assert scheduler.schedule().num_scheduled_tokens[request.request_id] == 32
    computed_tokens = request.num_computed_tokens
    connector.ensure_cache_available = Mock(return_value=False)
    output = scheduler.schedule()
    assert request.request_id not in output.num_scheduled_tokens
    assert request.num_computed_tokens == computed_tokens
    _assert_right_encoder_cache_allocated(scheduler, expected_total_allocated=0)
    connector.ensure_cache_available.assert_called_once_with(request, computed_tokens)
    connector.ensure_cache_available.return_value = True
    connector.has_cache_item = Mock(return_value=True)
    output = scheduler.schedule()
    assert request.request_id in output.num_scheduled_tokens
    _assert_right_encoder_cache_allocated(scheduler, requests=[request])
    assert not output.scheduled_encoder_inputs.get(request.request_id)


@pytest.mark.parametrize("running", [False, True])
def test_unavailable_encoder_input_fails_the_request_as_retryable(running):
    scheduler = create_scheduler(
        max_num_batched_tokens=32,
        max_model_len=128,
        use_ec_connector=True,
        ec_role="ec_consumer",
    )
    request = _make_encoder_instance_request(
        scheduler, text_prefix=32, image_tokens=32, text_suffix=32
    )
    connector = scheduler.ec_connector
    if running:
        first_output = scheduler.schedule()
        assert first_output.num_scheduled_tokens == {request.request_id: 32}
        scheduler.update_from_output(
            first_output, make_empty_encoder_model_runner_output(first_output)
        )

    connector.ensure_cache_available = Mock(return_value=False)
    connector.take_unavailable_requests = Mock(return_value={request.request_id})
    scheduler_output = scheduler.schedule()
    assert not scheduler_output.num_scheduled_tokens
    outputs = scheduler.update_from_output(
        scheduler_output, ModelRunnerOutput(req_ids=[], req_id_to_index={})
    )

    assert request.status == RequestStatus.FINISHED_ERROR
    assert request.request_id not in scheduler.requests
    assert not scheduler.running
    assert not scheduler.waiting
    assert not scheduler.skipped_waiting
    (output,) = outputs[request.client_index].outputs
    assert output.request_id == request.request_id
    assert output.finish_reason == FinishReason.ERROR


@pytest.mark.parametrize("has_pixels", [False, True])
def test_ec_connector_cache_miss_fails_metadata_only_item(has_pixels):
    """An item with only placeholder metadata cannot be encoded locally.

    On an EC miss the request must finish with an error rather than hand the
    vision encoder an item with no pixels. An item with pixels still encodes.
    """
    scheduler = create_scheduler(
        max_num_batched_tokens=64,
        max_model_len=128,
        use_ec_connector=True,
        ec_role="ec_consumer",
    )
    mm_config = MultiModalConfig()
    mm_config.allow_missing_mm_embeddings = True
    scheduler.vllm_config.model_config.multimodal_config = mm_config
    request = _make_encoder_instance_request(
        scheduler, text_prefix=8, image_tokens=16, text_suffix=4
    )
    data = {
        "image_grid_thw": MultiModalFieldElem(
            data=torch.tensor([1, 8, 8]), field=MultiModalBatchedField()
        )
    }
    if has_pixels:
        data["pixel_values"] = MultiModalFieldElem(
            data=torch.ones(64, 4), field=MultiModalBatchedField()
        )
    request.mm_features[0].data = MultiModalKwargsItem(data)
    resolver = PlaceholderMetadataResolver(scheduler.vllm_config.model_config)
    resolver._cache["image"] = {"image_grid_thw"}
    scheduler._ec_metadata_resolver = resolver
    scheduler.ec_connector.has_cache_item = Mock(return_value=False)

    output = scheduler.schedule()
    if has_pixels:
        assert output.scheduled_encoder_inputs[request.request_id] == [0]
        return
    assert request.request_id not in output.num_scheduled_tokens
    assert not output.scheduled_encoder_inputs

    outputs = scheduler.update_from_output(
        output, make_empty_encoder_model_runner_output(output)
    )
    assert request.status == RequestStatus.FINISHED_ERROR
    (error,) = outputs[request.client_index].outputs
    assert error.request_id == request.request_id
    assert error.finish_reason == FinishReason.ERROR
    assert request.request_id not in scheduler.requests


@pytest.mark.parametrize(
    "cache", ["compatible", "mismatch", "missing_metadata", "missing"]
)
def test_example_connector_consumer_cache_admission(tmp_path, cache):
    config = ECTransferConfig(
        ec_connector="ECExampleConnector",
        ec_role="ec_consumer",
        ec_connector_extra_config={"shared_storage_path": str(tmp_path)},
    )
    scheduler = create_scheduler(
        max_num_batched_tokens=128, max_model_len=128, use_ec_connector=config
    )
    connector = scheduler.ec_connector
    connector._requires_remote = True
    request = _make_encoder_instance_request(
        scheduler, text_prefix=0, image_tokens=32, text_suffix=32
    )
    identifier = request.mm_features[0].identifier
    filename = connector._generate_filename_debug(identifier)
    if cache != "missing":
        metadata = (
            None
            if cache == "missing_metadata"
            else {
                "compatibility_hash": connector._compat_hash
                if cache == "compatible"
                else "other"
            }
        )
        safetensors.torch.save_file({"ec_cache": torch.ones(32, 8)}, filename, metadata)
    output = scheduler.schedule()
    if cache == "compatible":
        assert request.request_id in output.num_scheduled_tokens
        assert not output.scheduled_encoder_inputs.get(request.request_id)
        return
    assert request.request_id not in output.num_scheduled_tokens
    results = scheduler.update_from_output(
        output, ModelRunnerOutput(req_ids=[], req_id_to_index={})
    )
    assert request.status == RequestStatus.FINISHED_ERROR
    assert results[request.client_index].outputs[0].finish_reason == FinishReason.ERROR
    text_request = create_requests(num_requests=1, num_tokens=8)[0]
    text_request.request_id = "next-text"
    scheduler.add_request(text_request)
    assert text_request.request_id in scheduler.schedule().num_scheduled_tokens


def test_example_connector_local_encoder_on_missing_cache(tmp_path):
    config = ECTransferConfig(
        ec_connector="ECExampleConnector",
        ec_role="ec_consumer",
        ec_connector_extra_config={"shared_storage_path": str(tmp_path)},
    )
    scheduler = create_scheduler(
        max_num_batched_tokens=128, max_model_len=128, use_ec_connector=config
    )
    request = _make_encoder_instance_request(
        scheduler, text_prefix=0, image_tokens=32, text_suffix=32
    )
    output = scheduler.schedule()
    assert output.scheduled_encoder_inputs[request.request_id] == [0]


def test_schedule_multimodal_requests():
    scheduler = create_scheduler(model="llava-hf/llava-1.5-7b-hf")
    mm_positions = [[PlaceholderRange(offset=i, length=100)] for i in range(10)]
    requests = create_requests(
        num_requests=10,
        num_tokens=200,
        mm_positions=mm_positions,
    )
    for request in requests:
        scheduler.add_request(request)

    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == len(requests)
    assert output.scheduled_cached_reqs.num_reqs == 0
    assert len(output.finished_req_ids) == 0
    for req_id, num_tokens in output.num_scheduled_tokens.items():
        assert num_tokens == len(requests[int(req_id)].prompt_token_ids)
    assert len(output.scheduled_encoder_inputs) == 10
    for req_id, encoder_input in output.scheduled_encoder_inputs.items():
        assert len(encoder_input) == 1


def test_async_scheduling_pp_allows_rescheduling_with_output_placeholders():
    """Async scheduling + PP: allow multi-step in-flight scheduling per request"""
    scheduler = create_scheduler(async_scheduling=True, pipeline_parallel_size=2)
    (req,) = create_requests(num_requests=1, num_tokens=8)
    scheduler.add_request(req)

    _ = scheduler.schedule()
    assert req.num_output_placeholders > 0

    # before any update_from_output, we still expect the request can be
    # scheduled again (multi-step in-flight).
    output = scheduler.schedule()
    assert req.request_id in output.num_scheduled_tokens


def test_schedule_partial_requests():
    """Test scheduling behavior with partial requests.

    This test verifies that:
    1. The scheduler can handle multiple partial requests in a single step when
       constrained by encoder budget.
    2. A request in RUNNING state may be unscheduled in subsequent steps if
       there is insufficient encoder budget.
    """
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_num_batched_tokens=1024,
    )
    # Mixed prefill pacing runs only on CUDA hosts; this case expects the
    # token counts of the plain scheduler on every host.
    scheduler.mixed_prefill_enabled = False
    mm_positions = [[PlaceholderRange(offset=100, length=600)] for _ in range(3)]
    requests = create_requests(
        num_requests=3,
        num_tokens=800,
        mm_positions=mm_positions,
    )
    for request in requests:
        scheduler.add_request(request)

    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 3
    assert output.scheduled_cached_reqs.num_reqs == 0
    assert len(output.finished_req_ids) == 0

    assert scheduler.max_num_encoder_input_tokens == 1024
    # The first request is scheduled fully.
    assert output.num_scheduled_tokens[requests[0].request_id] == 800
    # The second request is scheduled partially.
    # The <img> tokens are not scheduled because of the encoder budget.
    assert output.num_scheduled_tokens[requests[1].request_id] == 100
    # The third request is also scheduled partially.
    # The <img> tokens are not scheduled because of the encoder budget.
    assert output.num_scheduled_tokens[requests[2].request_id] == 100
    req_to_index = {request.request_id: i for i, request in enumerate(requests)}
    model_runner_output = ModelRunnerOutput(
        req_ids=[request.request_id for request in requests],
        req_id_to_index=req_to_index,
        # Only the first request has a sampled token id because
        # the rest requests are still being prefilled.
        sampled_token_ids=[[0], [], []],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output, model_runner_output)

    # Schedule the next step.
    # Only the first and second requests are scheduled.
    # The third request is in the RUNNING state but not scheduled in this step
    # because of the encoder budget.
    output = scheduler.schedule()
    assert len(scheduler.running) == 3
    assert len(output.scheduled_new_reqs) == 0
    assert output.scheduled_cached_reqs.num_reqs == 2
    assert len(output.finished_req_ids) == 0
    assert output.num_scheduled_tokens[requests[0].request_id] == 1
    assert output.num_scheduled_tokens[requests[1].request_id] == 700
    assert requests[2].request_id not in output.num_scheduled_tokens


def test_no_mm_input_chunking():
    # Disable multimodal input chunking.
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_num_batched_tokens=1024,
        disable_chunked_mm_input=True,
        max_model_len=2048,
    )
    mm_positions = [[PlaceholderRange(offset=400, length=800)]]
    requests = create_requests(
        num_requests=1, num_tokens=1200, mm_positions=mm_positions
    )
    for request in requests:
        scheduler.add_request(request)

    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 1
    assert output.scheduled_cached_reqs.num_reqs == 0
    assert len(output.finished_req_ids) == 0
    # We want to only see the 400 text tokens at the start scheduled
    assert output.num_scheduled_tokens[requests[0].request_id] == 400

    req_to_index = {request.request_id: i for i, request in enumerate(requests)}
    model_runner_output = ModelRunnerOutput(
        req_ids=[request.request_id for request in requests],
        req_id_to_index=req_to_index,
        sampled_token_ids=[[] for _ in range(len(requests))],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output, model_runner_output)

    output = scheduler.schedule()
    assert len(scheduler.running) == 1
    assert len(output.scheduled_new_reqs) == 0
    assert output.scheduled_cached_reqs.num_reqs == 1
    assert len(output.finished_req_ids) == 0
    assert output.num_scheduled_tokens[requests[0].request_id] == 800

    # Test that we fail if we disable chunked mm input and use too small
    # of a max_num_batched_tokens for the mm input.
    with pytest.raises(ValueError):
        _ = create_scheduler(
            model="llava-hf/llava-1.5-7b-hf",
            max_num_batched_tokens=100,
            disable_chunked_mm_input=True,
        )


@pytest.mark.parametrize("enable_prefix_caching", [True, False])
def test_schedule_concurrent_partial_requests(enable_prefix_caching: bool):
    """Test scheduling behavior with concurrent partial requests.

    This test verifies that: there are multiple long prefill requests in the
    RUNNING state, and we can schedule them together.

    """
    scheduler = create_scheduler(
        model="facebook/opt-125m",
        max_num_batched_tokens=1024,
        long_prefill_token_threshold=400,
        enable_prefix_caching=enable_prefix_caching,
    )
    requests = create_requests(
        num_requests=3,
        num_tokens=800,
    )
    for request in requests:
        scheduler.add_request(request)

    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 3
    assert output.scheduled_cached_reqs.num_reqs == 0
    assert len(output.finished_req_ids) == 0

    # The first request is scheduled partially - 400.
    assert output.num_scheduled_tokens[requests[0].request_id] == 400
    # The second request is scheduled partially - 400.
    assert output.num_scheduled_tokens[requests[1].request_id] == 400
    # The third request is also scheduled partially - 1024 - 400 - 400 = 224.
    assert output.num_scheduled_tokens[requests[2].request_id] == 224
    req_to_index = {request.request_id: i for i, request in enumerate(requests)}
    model_runner_output = ModelRunnerOutput(
        req_ids=[request.request_id for request in requests],
        req_id_to_index=req_to_index,
        sampled_token_ids=[[] for _ in range(len(requests))],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output, model_runner_output)

    # Schedule the next step. All three requests are running.
    # Processed the remaining prefills of the first and second requests.
    output1 = scheduler.schedule()
    assert len(scheduler.running) == 3
    assert len(output1.scheduled_new_reqs) == 0
    assert output1.scheduled_cached_reqs.num_reqs == 3
    assert len(output1.finished_req_ids) == 0
    assert output1.num_scheduled_tokens[requests[0].request_id] == 400
    assert output1.num_scheduled_tokens[requests[1].request_id] == 400
    assert output1.num_scheduled_tokens[requests[2].request_id] == 224

    # Schedule the third step. All three requests are running.
    # First and second requests are in the decode stage.
    # All the remaining tokens in the third request are processed.
    model_runner_output = ModelRunnerOutput(
        req_ids=[request.request_id for request in requests],
        req_id_to_index=req_to_index,
        sampled_token_ids=[[0], [0]] + [[] for _ in range(len(requests) - 2)],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output1, model_runner_output)
    output2 = scheduler.schedule()
    assert len(scheduler.running) == 3
    assert len(output2.scheduled_new_reqs) == 0
    assert output2.scheduled_cached_reqs.num_reqs == 3
    assert len(output2.finished_req_ids) == 0
    assert output2.num_scheduled_tokens[requests[0].request_id] == 1
    assert output2.num_scheduled_tokens[requests[1].request_id] == 1
    assert output2.num_scheduled_tokens[requests[2].request_id] == 800 - 224 - 224


def test_long_prefill_threshold_ignored_when_alone():
    """A lone long prefill is not capped by the threshold: it has no other
    request to starve."""
    scheduler = create_scheduler(
        max_num_batched_tokens=1024,
        long_prefill_token_threshold=400,
    )
    request = create_requests(num_requests=1, num_tokens=2000)[0]
    scheduler.add_request(request)

    output = scheduler.schedule()
    assert output.num_scheduled_tokens[request.request_id] == 1024


def test_long_prefill_threshold_applies_with_other_requests():
    """The threshold caps the prefill as soon as another request is queued."""
    scheduler = create_scheduler(
        max_num_batched_tokens=1024,
        long_prefill_token_threshold=400,
    )
    long_req = create_requests(num_requests=1, num_tokens=2000)[0]
    short_req = create_requests(num_requests=1, num_tokens=10, req_ids=["short"])[0]
    for request in [long_req, short_req]:
        scheduler.add_request(request)

    output = scheduler.schedule()
    assert output.num_scheduled_tokens[long_req.request_id] == 400
    assert output.num_scheduled_tokens[short_req.request_id] == 10


def test_long_prefill_threshold_caps_running_prefill_when_request_arrives():
    """A running prefill uses the whole budget while alone and is capped on
    the step a new request arrives, which is then scheduled in that step."""
    scheduler = create_scheduler(
        max_num_batched_tokens=1024,
        long_prefill_token_threshold=400,
    )
    long_req = create_requests(num_requests=1, num_tokens=4000)[0]
    scheduler.add_request(long_req)

    output = scheduler.schedule()
    assert output.num_scheduled_tokens[long_req.request_id] == 1024
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=[long_req.request_id],
            req_id_to_index={long_req.request_id: 0},
            sampled_token_ids=[[]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )

    short_req = create_requests(num_requests=1, num_tokens=600, req_ids=["short"])[0]
    scheduler.add_request(short_req)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens[long_req.request_id] == 400
    assert output.num_scheduled_tokens[short_req.request_id] == 400


def test_long_prefill_threshold_floored_by_fair_share():
    """With the adaptive flag, the effective threshold never falls below the
    fair share of the token budget: max_num_batched_tokens / num queued +
    running requests."""
    scheduler = create_scheduler(
        max_num_batched_tokens=1024,
        long_prefill_token_threshold=100,
        long_prefill_token_threshold_adaptive=True,
    )
    long_req = create_requests(num_requests=1, num_tokens=2000)[0]
    short_req = create_requests(num_requests=1, num_tokens=10, req_ids=["short"])[0]
    for request in [long_req, short_req]:
        scheduler.add_request(request)

    output = scheduler.schedule()
    # 100 is below the fair share (1024 // 2 = 512), so the floor binds.
    assert output.num_scheduled_tokens[long_req.request_id] == 512
    assert output.num_scheduled_tokens[short_req.request_id] == 10


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_batch_append_hashes_all_completed_blocks_once(monkeypatch, async_scheduling):
    scheduler = create_scheduler(async_scheduling=async_scheduling)
    req, reference = create_requests(2, num_tokens=3, block_size=4, same_prompt=True)
    tokens = [10, 11, 12, 13, 14]
    for token in tokens:
        reference.append_output_token_ids(token)

    if async_scheduling:
        req.num_output_placeholders = len(tokens)
    update = Mock(wraps=req.update_block_hashes)
    monkeypatch.setattr(req, "update_block_hashes", update)
    assert scheduler._update_request_with_output(req, tokens) == (tokens, False)
    update.assert_called_once_with()
    assert req.num_output_placeholders == 0
    assert len(req.block_hashes) == 2
    assert req.block_hashes == reference.block_hashes


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize(
    "tokens,expected,status",
    [
        ([EOS_TOKEN_ID, 11, EOS_TOKEN_ID, 12], 3, RequestStatus.FINISHED_STOPPED),
        ([10, 99, 12], 2, RequestStatus.FINISHED_STOPPED),
        ([10, 11, 12, 13, 14], 4, RequestStatus.FINISHED_LENGTH_CAPPED),
        ([10, 10, 11], 2, RequestStatus.FINISHED_REPETITION),
    ],
)
def test_multi_token_stop(async_scheduling, tokens, expected, status):
    scheduler = create_scheduler(async_scheduling=async_scheduling)
    (req,) = create_requests(1, max_tokens=4)
    params = req.sampling_params
    assert params is not None
    params.min_tokens = 2
    params.stop_token_ids = [99]
    if status == RequestStatus.FINISHED_REPETITION:
        params.repetition_detection = RepetitionDetectionParams(
            max_pattern_size=2, min_count=2
        )
    if async_scheduling:
        req.num_output_placeholders = len(tokens)
    kept, stopped = scheduler._update_request_with_output(req, tokens.copy())
    assert stopped and req.status == status
    assert kept == list(req.output_token_ids) == tokens[:expected]
    if async_scheduling:
        assert req.num_output_placeholders == len(tokens) - expected


def test_stop_via_update_from_output():
    """Test stopping behavior through update_from_output"""
    scheduler = create_scheduler(num_speculative_tokens=1)

    # Test case 1: Stop on EOS token
    requests = create_requests(num_requests=2, max_tokens=10)
    for req in requests:
        req.num_computed_tokens = req.num_tokens
        scheduler.requests[req.request_id] = req
        scheduler.running.append(req)
        req.status = RequestStatus.RUNNING

    scheduler_output = SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={requests[0].request_id: 1, requests[1].request_id: 2},
        total_num_scheduled_tokens=3,
        scheduled_encoder_inputs={},
        scheduled_spec_decode_tokens={
            requests[0].request_id: [],
            requests[1].request_id: [10],
        },
        num_common_prefix_blocks=[],
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )

    model_output = ModelRunnerOutput(
        req_ids=[req.request_id for req in requests],
        req_id_to_index={req.request_id: i for i, req in enumerate(requests)},
        sampled_token_ids=[
            [EOS_TOKEN_ID],
            [10, 11],
        ],  # First request hits EOS, second continues
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )

    scheduler.update_from_output(scheduler_output, model_output)

    # Verify first request stopped, second continues
    assert len(scheduler.running) == 1
    assert scheduler.running[0].request_id == requests[1].request_id
    assert requests[0].status == RequestStatus.FINISHED_STOPPED
    assert requests[0].request_id in scheduler.finished_req_ids
    assert list(requests[0].output_token_ids) == [EOS_TOKEN_ID]
    assert list(requests[1].output_token_ids) == [10, 11]

    # Test case 2: Stop on custom stop token
    scheduler = create_scheduler(num_speculative_tokens=2)
    requests = create_requests(num_requests=2, max_tokens=10, stop_token_ids=[42, 43])
    for req in requests:
        req.num_computed_tokens = req.num_tokens
        scheduler.requests[req.request_id] = req
        scheduler.running.append(req)
        req.status = RequestStatus.RUNNING

    scheduler_output = SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={requests[0].request_id: 3, requests[1].request_id: 2},
        total_num_scheduled_tokens=5,
        scheduled_encoder_inputs={},
        scheduled_spec_decode_tokens={
            requests[0].request_id: [10, 42],
            requests[1].request_id: [13],
        },
        num_common_prefix_blocks=[],
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )

    model_output = ModelRunnerOutput(
        req_ids=[req.request_id for req in requests],
        req_id_to_index={req.request_id: i for i, req in enumerate(requests)},
        sampled_token_ids=[[10, 42, 12], [13, 14]],  # First request hits stop token
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )

    scheduler.update_from_output(scheduler_output, model_output)

    # Verify first request stopped on custom token
    assert len(scheduler.running) == 1
    assert scheduler.running[0].request_id == requests[1].request_id
    assert requests[0].status == RequestStatus.FINISHED_STOPPED
    assert requests[0].stop_reason == 42
    assert requests[0].request_id in scheduler.finished_req_ids
    assert list(requests[0].output_token_ids) == [10, 42]
    assert list(requests[1].output_token_ids) == [13, 14]

    # Test case 3: Stop on max tokens
    scheduler = create_scheduler(num_speculative_tokens=2)
    requests = create_requests(num_requests=2, max_tokens=2)
    for req in requests:
        req.num_computed_tokens = req.num_tokens
        scheduler.requests[req.request_id] = req
        scheduler.running.append(req)
        req.status = RequestStatus.RUNNING

    scheduler_output = SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={requests[0].request_id: 3, requests[1].request_id: 1},
        total_num_scheduled_tokens=4,
        scheduled_encoder_inputs={},
        scheduled_spec_decode_tokens={
            requests[0].request_id: [10, 11],
            requests[1].request_id: [],
        },
        num_common_prefix_blocks=[],
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )

    model_output = ModelRunnerOutput(
        req_ids=[req.request_id for req in requests],
        req_id_to_index={req.request_id: i for i, req in enumerate(requests)},
        sampled_token_ids=[[10, 11, 12], [13]],  # First request exceeds max_tokens
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )

    scheduler.update_from_output(scheduler_output, model_output)

    # Verify first request stopped due to length
    assert len(scheduler.running) == 1
    assert scheduler.running[0].request_id == requests[1].request_id
    assert requests[0].status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert requests[0].request_id in scheduler.finished_req_ids
    assert list(requests[0].output_token_ids) == [10, 11]  # Truncated to max_tokens
    assert list(requests[1].output_token_ids) == [13]

    # Test case 4: Ignore EOS flag
    scheduler = create_scheduler(num_speculative_tokens=2)
    requests = create_requests(num_requests=1, max_tokens=10, ignore_eos=True)
    requests[0].num_computed_tokens = requests[0].num_tokens
    scheduler.requests[requests[0].request_id] = requests[0]
    scheduler.running.append(requests[0])

    scheduler_output = SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={requests[0].request_id: 3},
        total_num_scheduled_tokens=3,
        scheduled_encoder_inputs={},
        scheduled_spec_decode_tokens={requests[0].request_id: [EOS_TOKEN_ID, 10]},
        num_common_prefix_blocks=[],
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )

    model_output = ModelRunnerOutput(
        req_ids=[requests[0].request_id],
        req_id_to_index={requests[0].request_id: 0},
        sampled_token_ids=[[EOS_TOKEN_ID, 10, 11]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )

    scheduler.update_from_output(scheduler_output, model_output)

    # Verify request continues past EOS
    assert len(scheduler.running) == 1
    assert not requests[0].is_finished()
    assert list(requests[0].output_token_ids) == [EOS_TOKEN_ID, 10, 11]


def test_check_stop_min_tokens():
    """Test that requests don't stop when min_tokens requirement isn't met."""
    from vllm.v1.core.sched.utils import check_stop

    # Test case 1: num_output_tokens < min_tokens
    # Should return False (don't stop)
    sampling_params = SamplingParams(
        ignore_eos=False,
        max_tokens=20,
        min_tokens=5,
    )
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
    request = Request(
        request_id="0",
        prompt_token_ids=[0, 1, 2],
        sampling_params=sampling_params,
        pooling_params=None,
    )
    # Simulate having generated 3 output tokens (less than min_tokens=5)
    request.append_output_token_ids([10, 11, EOS_TOKEN_ID])  # EOS token present

    result = check_stop(request, max_model_len=100)
    assert result is False, "Should not stop when num_output_tokens<min_tokens"

    # Test case 2: num_output_tokens >= min_tokens
    # Should follow normal stopping logic (stop on EOS)
    request.append_output_token_ids(
        [
            10,
            11,
            12,
            13,
            14,
            EOS_TOKEN_ID,
        ]
    )  # 6 tokens > min_tokens

    result = check_stop(request, max_model_len=100)
    assert result is True, "Should stop on EOS when min_tokens met"
    assert request.status == RequestStatus.FINISHED_STOPPED

    # Test case 3: min_tokens = 0, should follow normal stopping logic
    sampling_params_no_min = SamplingParams(
        ignore_eos=False,
        max_tokens=20,
        min_tokens=0,
    )
    sampling_params_no_min.update_from_generation_config({}, EOS_TOKEN_ID)
    request_no_min = Request(
        request_id="1",
        prompt_token_ids=[0, 1, 2],
        sampling_params=sampling_params_no_min,
        pooling_params=None,
    )
    request_no_min.append_output_token_ids([10, EOS_TOKEN_ID])

    result = check_stop(request_no_min, max_model_len=100)
    assert result is True, "Should stop on EOS when min_tokens=0"
    assert request_no_min.status == RequestStatus.FINISHED_STOPPED

    # Test case 4: min_tokens > 0 with stop token (not EOS)
    sampling_params_stop = SamplingParams(
        ignore_eos=False,
        max_tokens=20,
        min_tokens=5,
        stop_token_ids=[42],
    )
    sampling_params_stop.update_from_generation_config({}, EOS_TOKEN_ID)
    request_stop = Request(
        request_id="2",
        prompt_token_ids=[0, 1, 2],
        sampling_params=sampling_params_stop,
        pooling_params=None,
    )
    # Only 3 output tokens, less than min_tokens=5, but has stop token
    request_stop.append_output_token_ids([10, 11, 42])
    result = check_stop(request_stop, max_model_len=100)
    assert result is False, "Should not stop when num_output_tokens<min_tokens"

    # Test case 5: min_tokens met, should stop on stop token
    request_stop.append_output_token_ids(
        [10, 11, 12, 13, 14, 42]
    )  # 6 tokens >= min_tokens=5

    result = check_stop(request_stop, max_model_len=100)
    assert result is True, "Should stop on stop token when min_tokens met"
    assert request_stop.status == RequestStatus.FINISHED_STOPPED
    assert request_stop.stop_reason == 42


@pytest.mark.parametrize(
    "enable_prefix_caching, prompt_logprobs",
    [
        (False, None),
        (True, 5),
    ],
)
def test_schedule_concurrent_batches(
    enable_prefix_caching: bool, prompt_logprobs: int | None
):
    scheduler = create_scheduler(
        max_num_batched_tokens=1024,
        max_num_seqs=2,
        enable_prefix_caching=enable_prefix_caching,
    )
    requests = create_requests(
        num_requests=2,
        num_tokens=512,
        prompt_logprobs=prompt_logprobs,
    )

    # Schedule the first request.
    scheduler.add_request(requests[0])
    scheduler_output0 = scheduler.schedule()
    assert len(scheduler_output0.scheduled_new_reqs) == 1
    assert scheduler_output0.num_scheduled_tokens[requests[0].request_id] == 512

    # The first request is still running, so only schedule the second request.
    scheduler.add_request(requests[1])
    scheduler_output1 = scheduler.schedule()
    assert len(scheduler_output1.scheduled_new_reqs) == 1
    assert scheduler_output1.num_scheduled_tokens[requests[1].request_id] == 512

    # Model output of the first request.
    model_runner_output = ModelRunnerOutput(
        req_ids=[requests[0].request_id],
        req_id_to_index={requests[0].request_id: 0},
        sampled_token_ids=[[0]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(scheduler_output0, model_runner_output)

    # Schedule the next step.
    # The first request can be scheduled again while the second
    # request is still running.
    scheduler_output2 = scheduler.schedule()
    assert scheduler_output2.num_scheduled_tokens[requests[0].request_id] == 1

    # Model output of the second request.
    model_runner_output = ModelRunnerOutput(
        req_ids=[requests[1].request_id],
        req_id_to_index={requests[1].request_id: 0},
        sampled_token_ids=[[0]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(scheduler_output1, model_runner_output)


@pytest.mark.parametrize("enable_chunked_prefill", [True, False])
def test_schedule_order(enable_chunked_prefill: bool):
    scheduler = create_scheduler(
        max_num_batched_tokens=1024,
        max_num_seqs=3,
        enable_chunked_prefill=enable_chunked_prefill,
    )

    # long requests
    requests = create_requests(num_requests=2, num_tokens=800, req_ids=["1", "2"])
    # short requests
    requests += create_requests(num_requests=2, num_tokens=10, req_ids=["3", "4"])

    for request in requests:
        scheduler.add_request(request)

    scheduler_output1 = scheduler.schedule()

    if enable_chunked_prefill:
        # When enable chunked prefill, long requests will be chunked.
        assert len(scheduler_output1.scheduled_new_reqs) == 2
    else:
        # When disable chunked prefill, should not skip the long requests,
        # and scheduling subsequent short requests in advance,
        # even though there is still token budgets remaining.
        assert len(scheduler_output1.scheduled_new_reqs) == 1


def test_preempt_during_execution():
    # NOTE(woosuk): The actual number of available blocks is 10 instead of 11
    # because block 0 is reserved as the null block.
    scheduler = create_scheduler(
        max_num_batched_tokens=100,
        block_size=16,
        num_blocks=11,
        enable_prefix_caching=False,
    )
    requests = create_requests(num_requests=2, num_tokens=80, block_size=16)

    # Schedule the first request.
    scheduler.add_request(requests[0])
    scheduler_output0 = scheduler.schedule()
    assert len(scheduler_output0.num_scheduled_tokens) == 1
    assert len(scheduler_output0.scheduled_new_reqs[0].block_ids[0]) == 5

    # Schedule the second request while the first request is still running.
    # This scenario can occur in certain cases, when max_concurrent_batches > 1
    # (e.g., when pipeline parallelism is used).
    scheduler.add_request(requests[1])
    scheduler_output1 = scheduler.schedule()
    assert len(scheduler_output1.num_scheduled_tokens) == 1
    assert len(scheduler_output1.scheduled_new_reqs[0].block_ids[0]) == 5

    # Get the output of the first request.
    model_runner_output0 = ModelRunnerOutput(
        req_ids=[requests[0].request_id],
        req_id_to_index={requests[0].request_id: 0},
        sampled_token_ids=[[0]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(scheduler_output0, model_runner_output0)

    # Schedule the first request again. This will cause the preemption
    # of the second request because the KV cache is full.
    _ = scheduler.schedule()
    assert len(scheduler.running) == 1
    assert scheduler.running[0] == requests[0]
    assert requests[1].status == RequestStatus.PREEMPTED

    model_runner_output1 = ModelRunnerOutput(
        req_ids=[requests[1].request_id],
        req_id_to_index={requests[1].request_id: 0},
        sampled_token_ids=[[42]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(scheduler_output1, model_runner_output1)

    # The second request (that is preempted) should be updated with the
    # sampled token id.
    assert len(requests[1].output_token_ids) == 1
    assert requests[1].output_token_ids[0] == 42


def test_scheduler_reset_prefix_cache():
    scheduler = create_scheduler(enable_prefix_caching=True)
    requests = create_requests(num_requests=10)
    for request in requests:
        scheduler.add_request(request)

    # Initial scheduling, requests should be at the running state now
    _ = scheduler.schedule()

    # Verify requests moved from waiting to running
    assert len(scheduler.waiting) == 0
    assert len(scheduler.running) == len(requests)
    for i, request in enumerate(requests):
        assert scheduler.running[i] == request

    # Reset prefix cache should fail since there are still running requests
    # and they are taking KV cache
    assert not scheduler.reset_prefix_cache()

    # Reset prefix cache with reset_running_requests=True. All running requests
    # Should be pushed back to the waiting queue and kv cache should be freed
    assert scheduler.reset_prefix_cache(reset_running_requests=True)

    # Verify requests moved from running to waiting
    assert len(scheduler.waiting) == len(requests)
    assert len(scheduler.running) == 0

    for i, request in enumerate(requests):
        assert scheduler.waiting[i] == request


def test_reset_connector_cache_no_connector_is_no_op_success():
    """``reset_connector_cache`` must return True when no connector is
    configured.

    Without this, ``reset_prefix_cache(reset_connector=True)`` returns
    ``False`` on every engine that doesn't have a KV connector configured —
    even when the local prefix cache reset succeeded — and any caller that
    interprets the return value as "did the reset I asked for succeed?"
    sees a spurious failure.
    """
    scheduler = create_scheduler(enable_prefix_caching=True)
    assert scheduler.connector is None

    # No-connector reset is treated as success.
    assert scheduler.reset_connector_cache() is True

    # End-to-end: reset_prefix_cache(reset_connector=True) on an idle
    # scheduler succeeds with or without a connector.
    assert scheduler.reset_prefix_cache(reset_connector=True) is True


# Note - these test cases mirror some of those in test_rejection_sampler.py
@pytest.mark.parametrize(
    "spec_tokens,output_tokens,expected",
    [
        ([[1, 2, 3]], [[1, 2, 3, 4]], (1, 3, 3, [1, 1, 1])),  # perfect match
        ([[1, 2, 3]], [[1, 5]], (1, 3, 1, [1, 0, 0])),  # early mismatch
        ([[1, 2], [3]], [[1, 2, 5], [3, 4]], (2, 3, 3, [2, 1])),  # multiple sequences
        ([[1]], [[1, 2]], (1, 1, 1, [1])),  # single token sequence
        ([[]], [[5]], (0, 0, 0, [0])),  # empty sequence
        (
            [[1, 2, 3], [4, 5, 6]],
            [[1, 2, 7], [4, 8]],
            (2, 6, 3, [2, 1, 0]),
        ),  # multiple mismatches
    ],
)
def test_schedule_spec_decoding_stats(spec_tokens, output_tokens, expected):
    """Test scheduling behavior with speculative decoding.

    This test verifies that:
    1. Speculated tokens get scheduled correctly
    2. Spec decoding stats properly count number of draft and accepted tokens
    """
    num_spec_tokens = max(1, max(len(t) for t in spec_tokens))
    scheduler = create_scheduler(num_speculative_tokens=num_spec_tokens)
    requests = create_requests(num_requests=len(spec_tokens), num_tokens=1)
    req_ids = []
    req_to_index = {}
    for i, request in enumerate(requests):
        scheduler.add_request(request)
        req_ids.append(request.request_id)
        req_to_index[request.request_id] = i

    # Schedule a decode, which will also draft speculative tokens
    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == len(requests)
    assert output.total_num_scheduled_tokens == len(requests)
    for i in range(len(requests)):
        req_id = requests[i].request_id
        assert output.num_scheduled_tokens[req_id] == 1
        assert req_id not in output.scheduled_spec_decode_tokens

    model_runner_output = ModelRunnerOutput(
        req_ids=req_ids,
        req_id_to_index=req_to_index,
        sampled_token_ids=[[0] for _ in range(len(requests))],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    engine_core_outputs = scheduler.update_from_output(output, model_runner_output)
    draft_token_ids = DraftTokenIds(req_ids, spec_tokens)
    scheduler.update_draft_token_ids(draft_token_ids)

    for i in range(len(requests)):
        running_req = scheduler.running[i]
        # The prompt token
        assert running_req.num_computed_tokens == 1
        # The prompt token and the sampled token
        assert running_req.num_tokens == 2
        # The prompt token, the sampled token, and the speculated tokens
        assert running_req.num_tokens_with_spec == 2 + len(spec_tokens[i])

    # No draft or accepted tokens counted yet
    assert not engine_core_outputs or (
        engine_core_outputs[0].scheduler_stats.spec_decoding_stats is None
    )

    # Schedule the speculated tokens for validation
    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 0
    # The sampled token and speculated tokens
    assert output.total_num_scheduled_tokens == len(requests) + sum(
        len(ids) for ids in spec_tokens
    )
    for i in range(len(requests)):
        req_id = requests[i].request_id
        assert output.num_scheduled_tokens[req_id] == 1 + len(spec_tokens[i])
        if spec_tokens[i]:
            assert len(output.scheduled_spec_decode_tokens[req_id]) == len(
                spec_tokens[i]
            )
        else:
            assert req_id not in output.scheduled_spec_decode_tokens

    model_runner_output = ModelRunnerOutput(
        req_ids=req_ids,
        req_id_to_index=req_to_index,
        sampled_token_ids=output_tokens,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    engine_core_outputs = scheduler.update_from_output(output, model_runner_output)

    scheduler_stats = (
        engine_core_outputs[0].scheduler_stats if engine_core_outputs else None
    )
    if expected[0] == 0:
        assert scheduler_stats is not None
        assert scheduler_stats.spec_decoding_stats is None
    else:
        assert scheduler_stats is not None
        assert scheduler_stats.spec_decoding_stats is not None
        stats = scheduler_stats.spec_decoding_stats
        assert stats.num_drafts == expected[0]
        assert stats.num_draft_tokens == expected[1]
        assert stats.num_accepted_tokens == expected[2]
        assert stats.num_accepted_tokens_per_pos == expected[3]
        positions = [
            sum(len(row) > i for row in spec_tokens)
            for i in range(stats.num_spec_tokens)
        ]
        assert stats.num_verified_tokens == expected[1]
        assert stats.num_verified_tokens_per_pos == positions
        assert stats.num_draft_tokens_per_pos == positions


def test_spec_decoding_stats_empty_output():
    """Test that spec decoding stats handle empty output tokens gracefully.

    This is a regression test for a bug where empty sampled_token_ids
    would cause num_accepted = len([]) - 1 = -1, leading to a
    ValueError when incrementing a Prometheus counter with a negative value.
    """
    num_spec_tokens = 3
    scheduler = create_scheduler(num_speculative_tokens=num_spec_tokens)
    requests = create_requests(num_requests=1, num_tokens=1)
    request = requests[0]
    req_id = request.request_id

    scheduler.add_request(request)

    # Initial schedule (prefill)
    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 1

    # Complete the prefill with a sampled token
    model_runner_output = ModelRunnerOutput(
        req_ids=[req_id],
        req_id_to_index={req_id: 0},
        sampled_token_ids=[[0]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output, model_runner_output)

    # Add draft tokens for speculation
    draft_token_ids = DraftTokenIds([req_id], [[1, 2, 3]])
    scheduler.update_draft_token_ids(draft_token_ids)

    # Schedule the speculated tokens for validation
    output = scheduler.schedule()
    assert req_id in output.scheduled_spec_decode_tokens
    assert len(output.scheduled_spec_decode_tokens[req_id]) == 3

    # Simulate empty output tokens (e.g., due to request abortion or error)
    # This would previously cause num_accepted = -1 and crash
    model_runner_output = ModelRunnerOutput(
        req_ids=[req_id],
        req_id_to_index={req_id: 0},
        sampled_token_ids=[[]],  # Empty output tokens
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )

    # This should not raise an error
    engine_core_outputs = scheduler.update_from_output(output, model_runner_output)

    # Spec decoding stats should be None since no tokens were generated
    scheduler_stats = (
        engine_core_outputs[0].scheduler_stats if engine_core_outputs else None
    )
    assert scheduler_stats is None or scheduler_stats.spec_decoding_stats is None


def test_no_spec_tokens_scheduled_for_prefill_chunks():
    """Test that draft tokens are ignored for prefill chunk requests.

    When a request is being prefilled in chunks (chunked prefill), draft tokens
    from `update_draft_token_ids` should be ignored until the prefill is complete.

    The bug manifests when:
    - A prefill chunk is scheduled
    - Draft tokens are provided via update_draft_token_ids
    - The next schedule has enough budget to include spec tokens

    Without the fix, spec tokens would incorrectly be scheduled with the
    remaining prefill tokens. With the fix, draft tokens are ignored for
    prefill chunks.
    """
    num_spec_tokens = 3
    # Use budget of 50, with 80 token prompt:
    # - First chunk: 50 tokens
    # - Second chunk: 30 remaining + potentially 3 spec tokens = 33
    # Without fix: num_scheduled_spec_tokens = 33 + 50 - 80 = 3 (BUG!)
    # With fix: spec_token_ids cleared, so no spec tokens scheduled
    scheduler = create_scheduler(
        num_speculative_tokens=num_spec_tokens,
        max_num_batched_tokens=50,
        enable_chunked_prefill=True,
    )
    requests = create_requests(num_requests=1, num_tokens=80)
    req = requests[0]
    scheduler.add_request(req)

    # First schedule - prefill chunk (50 of 80 tokens)
    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 1
    assert output.num_scheduled_tokens[req.request_id] == 50

    # Update from output (no sampled token since still prefilling)
    req_to_index = {req.request_id: 0}
    model_runner_output = ModelRunnerOutput(
        req_ids=[req.request_id],
        req_id_to_index=req_to_index,
        sampled_token_ids=[[]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output, model_runner_output)

    # Provide draft tokens while request is still in prefill.
    # The fix ensures these are ignored for prefill chunks.
    draft_token_ids = DraftTokenIds([req.request_id], [[1, 2, 3]])
    scheduler.update_draft_token_ids(draft_token_ids)

    # Second schedule - remaining 30 tokens of prefill
    output = scheduler.schedule()
    # KEY ASSERTION: Should schedule exactly the remaining 30 prefill tokens,
    # NOT 33 (30 + 3 spec). Without the fix, this would be 33.
    assert output.num_scheduled_tokens[req.request_id] == 30, (
        f"Expected 30 tokens (remaining prefill only), "
        f"got {output.num_scheduled_tokens[req.request_id]}. "
        "Spec tokens should not be scheduled with prefill chunks."
    )
    # No spec tokens should be in the output
    assert req.request_id not in output.scheduled_spec_decode_tokens, (
        "Spec tokens should not be scheduled with prefill chunks"
    )

    # Update from output with a sampled token (prefill complete)
    model_runner_output = ModelRunnerOutput(
        req_ids=[req.request_id],
        req_id_to_index=req_to_index,
        sampled_token_ids=[[42]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output, model_runner_output)

    # Now provide draft tokens - should be accepted since prefill is complete
    draft_token_ids = DraftTokenIds([req.request_id], [[1, 2, 3]])
    scheduler.update_draft_token_ids(draft_token_ids)

    # spec_token_ids SHOULD be set after prefill is complete
    assert req.spec_token_ids == [1, 2, 3], (
        f"spec_token_ids should be set after prefill, got {req.spec_token_ids}"
    )

    # Third schedule - decode phase with spec tokens
    output = scheduler.schedule()
    # 1 new token + 3 spec tokens = 4
    assert output.num_scheduled_tokens[req.request_id] == 4
    assert req.request_id in output.scheduled_spec_decode_tokens
    assert len(output.scheduled_spec_decode_tokens[req.request_id]) == num_spec_tokens


def test_scheduler_stats_waiting_queues():
    """Test that scheduler stats correctly report waiting and skipped_waiting queues."""
    # Create scheduler with limited capacity so we can have waiting requests
    scheduler = create_scheduler(max_num_batched_tokens=100)

    # Create requests: some will be scheduled, some will wait on capacity,
    # and some will be blocked by constraints
    all_requests = create_requests(num_requests=5, num_tokens=50)

    # Add 3 requests - only 2 can be scheduled (2 * 50 = 100 tokens)
    # The 3rd will remain in waiting queue (capacity constraint)
    for request in all_requests[:3]:
        scheduler.add_request(request)

    # Manually add 2 more to skipped_waiting to simulate constraint-blocked
    for request in all_requests[3:]:
        request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
        scheduler.skipped_waiting.add_request(request)

    # Schedule - this will schedule 2 requests, leaving 1 in waiting
    output = scheduler.schedule()

    # Verify: 2 scheduled, 1 still waiting on capacity, 2 blocked by constraints
    assert len(output.scheduled_new_reqs) == 2
    assert len(scheduler.waiting) == 1
    assert len(scheduler.skipped_waiting) == 2

    # Call update_from_output() to get frontend-facing stat
    scheduled_req_ids = list(output.num_scheduled_tokens.keys())
    model_runner_output = ModelRunnerOutput(
        req_ids=scheduled_req_ids,
        req_id_to_index={req_id: i for i, req_id in enumerate(scheduled_req_ids)},
        sampled_token_ids=[[1]] * len(scheduled_req_ids),
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    engine_core_outputs = scheduler.update_from_output(output, model_runner_output)
    assert engine_core_outputs and len(engine_core_outputs) > 0
    stats = engine_core_outputs[0].scheduler_stats
    assert stats is not None

    # Verify stats match queue lengths after scheduling
    assert stats.num_running_reqs == 2  # 2 were scheduled
    assert stats.num_waiting_reqs == 1  # 1 waiting on capacity
    assert stats.num_skipped_waiting_reqs == 2  # 2 blocked by constraints


def _assert_right_scheduler_output(
    output: SchedulerOutput,
    num_requests: int,
    expected_num_scheduled_tokens: int,
):
    """Check if SchedulerOutput is correct after remote KV cache hit."""

    # We should inject the kv_connector_metadata.
    assert len(output.kv_connector_metadata.requests) == num_requests

    # Only num_tokens - matched_num_new_tokens should be scheduled.
    for _, num_scheduled_tokens in output.num_scheduled_tokens.items():
        assert num_scheduled_tokens == expected_num_scheduled_tokens


def _assert_right_kv_cache_manager(
    scheduler: Scheduler,
    requests: list[Request],
    num_tokens: int,
    block_size: int,
    num_requests: int,
    num_total_blocks: int,
):
    """Check whether KVCacheManager is correct after allocate."""

    # Make sure the request stats are right.
    EXPECTED_TOTAL_BLOCKS = num_tokens // block_size
    for req in requests:
        blocks = scheduler.kv_cache_manager.coordinator.single_type_managers[
            0
        ].req_to_blocks[req.request_id]
        hashes = req.block_hashes
        assert (
            scheduler.kv_cache_manager.coordinator.single_type_managers[
                0
            ].num_cached_block[req.request_id]
            == EXPECTED_TOTAL_BLOCKS
        )
        assert len(blocks) == EXPECTED_TOTAL_BLOCKS
        assert len(hashes) == EXPECTED_TOTAL_BLOCKS

    # Make sure we actually touched all the blocks.
    BLOCKS_PER_REQ = num_tokens / block_size
    assert (
        scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
        == num_total_blocks - num_requests * BLOCKS_PER_REQ
    )


def _step_until_done(
    scheduler: Scheduler,
    output: SchedulerOutput,
    model_runner_output: ModelRunnerOutput,
):
    """Loop over schedule(), update_from_output() until finished."""

    all_finished = False
    _ = scheduler.update_from_output(output, model_runner_output)
    while not all_finished:
        # Schedule + a few iterations until stopping.
        output = scheduler.schedule()
        assert len(scheduler.running)
        for _, num_scheduled_tokens in output.num_scheduled_tokens.items():
            # We should be in the decode phase now.
            assert num_scheduled_tokens == 1
        if scheduler.connector is not None:
            assert len(output.kv_connector_metadata.requests) == 0
        if scheduler.ec_connector is not None:
            assert len(output.ec_connector_metadata.mm_datas) == 0
        ecos = scheduler.update_from_output(output, model_runner_output)[0]
        all_done = True
        for eco in ecos.outputs:
            if eco.finish_reason is None:
                all_done = False
        all_finished = all_done


def _num_waiting_requests(scheduler: Scheduler) -> int:
    return len(scheduler.waiting) + len(scheduler.skipped_waiting)


def _step_until_kv_transfer_finished(scheduler: Scheduler, req_ids: list[str]):
    """Cycle requests through a KV transfer cycle."""

    # Requests should first transition to WAITING_FOR_REMOTE_KVS
    output = scheduler.schedule()
    assert _num_waiting_requests(scheduler) == len(req_ids)
    assert len(scheduler.running) == 0
    assert len(output.scheduled_new_reqs) == 0
    for req in scheduler.requests.values():
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    # No model execution yet
    EMPTY_OUTPUT = ModelRunnerOutput(
        req_ids=[],
        req_id_to_index={},
        sampled_token_ids=[],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    initial_ecos = scheduler.update_from_output(output, EMPTY_OUTPUT)

    # Simulate KV transfer completion using KVConnectorOutput.finished_recving
    output = scheduler.schedule()
    assert _num_waiting_requests(scheduler) == len(req_ids)
    assert len(scheduler.running) == 0

    MODEL_RUNNER_OUTPUT = ModelRunnerOutput(
        req_ids=[],
        req_id_to_index={},
        sampled_token_ids=[],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
        kv_connector_output=KVConnectorOutput(finished_recving=req_ids),
    )
    scheduler.update_from_output(output, MODEL_RUNNER_OUTPUT)
    for req_id in req_ids:
        assert req_id in scheduler.finished_recving_kv_req_ids

    return initial_ecos


@pytest.mark.parametrize("is_async", [False, True])
def test_kv_connector_basic(is_async: bool):
    """
    Test whether Scheduler with KVConnector schedules tokens, allocates
    memory, and cleans up requests as expected under normal operation.
    """

    # Setup Scheduler.
    BLOCK_SIZE = 16
    NUM_MATCHED_NEW_TOKENS = BLOCK_SIZE * 2
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        use_kv_connector=mock_kv(
            matched_tokens=NUM_MATCHED_NEW_TOKENS, is_async=is_async
        ),
        block_size=BLOCK_SIZE,
    )
    NUM_TOTAL_BLOCKS = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()

    ######################################################
    # FIRST SET OF REQUESTS - External Hit Only
    NUM_REQUESTS = 2
    NUM_TOKENS = NUM_MATCHED_NEW_TOKENS * 2
    MAX_TOKENS = 3
    requests = create_requests(
        num_requests=NUM_REQUESTS,
        num_tokens=NUM_TOKENS,
        max_tokens=MAX_TOKENS,
        block_size=BLOCK_SIZE,
    )
    req_ids = []
    req_to_index = {}
    for i, request in enumerate(requests):
        scheduler.add_request(request)
        req_ids.append(request.request_id)
        req_to_index[request.request_id] = i

    if is_async:
        _step_until_kv_transfer_finished(scheduler, req_ids)

    MODEL_RUNNER_OUTPUT = ModelRunnerOutput(
        req_ids=req_ids,
        req_id_to_index=req_to_index,
        sampled_token_ids=[[1000]] * len(req_ids),
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )

    # Ensure ScheduleOutput is correct.
    output = scheduler.schedule()
    _assert_right_scheduler_output(
        output=output,
        num_requests=NUM_REQUESTS,
        # Just the incremental tokens should be scheduled.
        expected_num_scheduled_tokens=NUM_TOKENS - NUM_MATCHED_NEW_TOKENS,
    )

    # Ensure KVCacheManager is correct.
    _assert_right_kv_cache_manager(
        scheduler, requests, NUM_TOKENS, BLOCK_SIZE, NUM_REQUESTS, NUM_TOTAL_BLOCKS
    )

    # Continue Generation until done.
    _step_until_done(scheduler, output, MODEL_RUNNER_OUTPUT)
    _ = scheduler.schedule()
    # Confirm we clean up the memory properly.
    assert (
        scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == NUM_TOTAL_BLOCKS
    )

    ######################################################
    # SECOND SET OF REQUESTS - Local And External Hit
    NUM_TOKENS_PREFIX = NUM_TOKENS
    # We will get a local prefix cache hit for the first
    # NUM_TOKENS_PREFIX tokens since they are used above.
    NUM_TOKENS = NUM_TOKENS_PREFIX * 2
    requests = create_requests(
        num_requests=NUM_REQUESTS,
        num_tokens=NUM_TOKENS,
        max_tokens=MAX_TOKENS,
        block_size=BLOCK_SIZE,
    )
    req_ids = []
    req_to_index = {}
    for i, request in enumerate(requests):
        scheduler.add_request(request)
        req_ids.append(request.request_id)
        req_to_index[request.request_id] = i

    if is_async:
        _step_until_kv_transfer_finished(scheduler, req_ids)

    MODEL_RUNNER_OUTPUT = ModelRunnerOutput(
        req_ids=req_ids,
        req_id_to_index=req_to_index,
        sampled_token_ids=[[1000]] * len(req_ids),
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )

    # We should get a local cache hit of NUM_TOKENS_PREFIX and
    # a remote KV cache hit of NUM_MATCHED_NEW_TOKENS.
    output = scheduler.schedule()
    _assert_right_scheduler_output(
        output=output,
        num_requests=NUM_REQUESTS,
        # Just the incremental tokens after local + remote cache hit.
        expected_num_scheduled_tokens=(
            NUM_TOKENS - NUM_TOKENS_PREFIX - NUM_MATCHED_NEW_TOKENS
        ),
    )

    # Ensure KVCacheManager is correct.
    _assert_right_kv_cache_manager(
        scheduler, requests, NUM_TOKENS, BLOCK_SIZE, NUM_REQUESTS, NUM_TOTAL_BLOCKS
    )

    # Continue Generation until done.
    _step_until_done(scheduler, output, MODEL_RUNNER_OUTPUT)
    _ = scheduler.schedule()
    # Confirm we clean up the memory properly.
    assert (
        scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == NUM_TOTAL_BLOCKS
    )


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("local_cache_hits", [False, True])
def test_external_prefix_cache_metrics(is_async: bool, local_cache_hits: bool):
    """
    Verify connector prefix cache metrics are updated
    correctly when the scheduler processes requests with KV connector hits.
    """

    BLOCK_SIZE = 16
    if local_cache_hits:
        NUM_MATCHED_NEW_TOKENS = BLOCK_SIZE * 2  # 32 tokens
        NUM_LOCAL_HITS = NUM_MATCHED_NEW_TOKENS * 2  # 64 tokens
        NUM_REQUESTS = 1
        NUM_TOKENS = NUM_LOCAL_HITS * 2  # 128 tokens
    else:
        NUM_MATCHED_NEW_TOKENS = 4
        NUM_LOCAL_HITS = 0
        NUM_REQUESTS = 2
        NUM_TOKENS = 8  # 8 tokens

    # Setup Scheduler.
    scheduler = create_scheduler(
        enable_prefix_caching=local_cache_hits,
        use_kv_connector=mock_kv(
            matched_tokens=NUM_MATCHED_NEW_TOKENS, is_async=is_async
        ),
        block_size=BLOCK_SIZE,
    )

    if local_cache_hits:
        # First, establish local cache by running a request to completion
        requests = create_requests(
            num_requests=1,
            num_tokens=NUM_LOCAL_HITS,
            max_tokens=2,
            block_size=BLOCK_SIZE,
        )
        req_ids = []
        req_to_index = {}
        for i, request in enumerate(requests):
            scheduler.add_request(request)
            req_ids.append(request.request_id)
            req_to_index[request.request_id] = i

        if is_async:
            _step_until_kv_transfer_finished(scheduler, req_ids)

        # Run first request to completion to establish local cache
        output = scheduler.schedule()
        MODEL_RUNNER_OUTPUT = ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index=req_to_index,
            sampled_token_ids=[[1000]] * len(req_ids),
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        )
        _step_until_done(scheduler, output, MODEL_RUNNER_OUTPUT)
        _ = scheduler.schedule()

    # --- Prepare test requests ---
    MAX_TOKENS = 2
    requests = create_requests(
        num_requests=NUM_REQUESTS,
        num_tokens=NUM_TOKENS,
        max_tokens=MAX_TOKENS,
        block_size=BLOCK_SIZE,
    )
    req_ids = []
    req_to_index = {}
    for i, request in enumerate(requests):
        scheduler.add_request(request)
        req_ids.append(request.request_id)
        req_to_index[request.request_id] = i

    initial_ecos = None
    if is_async:
        initial_ecos = _step_until_kv_transfer_finished(scheduler, req_ids)

    # --- Trigger scheduling and simulate model output ---
    output = scheduler.schedule()
    MODEL_RUNNER_OUTPUT = ModelRunnerOutput(
        req_ids=[r.request_id for r in requests],
        req_id_to_index={r.request_id: i for i, r in enumerate(requests)},
        sampled_token_ids=[[1000]] * NUM_REQUESTS,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )

    # Update scheduler stats
    ecos = scheduler.update_from_output(output, MODEL_RUNNER_OUTPUT)

    # --- Assertions ---
    assert ecos is not None and len(ecos) > 0
    assert ecos[0].scheduler_stats is not None

    if local_cache_hits:
        # For async, local cache stats come from the first step
        if initial_ecos:
            local_stats = initial_ecos[0].scheduler_stats.prefix_cache_stats
        else:
            local_stats = ecos[0].scheduler_stats.prefix_cache_stats
        assert local_stats is not None
        assert local_stats.queries == NUM_TOKENS * NUM_REQUESTS
        assert local_stats.hits == NUM_LOCAL_HITS * NUM_REQUESTS

    if initial_ecos:
        external_stats = initial_ecos[0].scheduler_stats.connector_prefix_cache_stats
    else:
        external_stats = ecos[0].scheduler_stats.connector_prefix_cache_stats
    assert external_stats is not None

    assert external_stats.queries == (NUM_TOKENS - NUM_LOCAL_HITS) * NUM_REQUESTS
    assert external_stats.hits == NUM_MATCHED_NEW_TOKENS * NUM_REQUESTS
    assert external_stats.requests == NUM_REQUESTS
    assert external_stats.preempted_requests == 0


@pytest.mark.parametrize(
    "use_ec_connector, ec_role", [(False, None), (True, "ec_consumer")]
)
def test_kv_connector_unable_to_allocate(use_ec_connector, ec_role):
    """
    Test whether scheduler with KVConnector is able to handle
    unable to allocate (run out of blocks in allocate_slots().
    """

    # Setup Scheduler With Mock External Cache Hit.
    BLOCK_SIZE = 4
    NUM_BLOCKS = 10
    NUM_MATCHED_NEW_TOKENS = BLOCK_SIZE * 2
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        use_kv_connector=mock_kv(matched_tokens=NUM_MATCHED_NEW_TOKENS, is_async=False),
        block_size=BLOCK_SIZE,
        num_blocks=NUM_BLOCKS,
        # encoder connector should not affect test results
        use_ec_connector=use_ec_connector,
        ec_role=ec_role,
    )

    # Create two requests. The second request will not be able to
    # allocate slots because it will not have enough blocks.
    NUM_REQUESTS = 2
    NUM_TOKENS = (NUM_BLOCKS // 2 + 1) * BLOCK_SIZE
    MAX_TOKENS = 2
    requests = create_requests(
        num_requests=NUM_REQUESTS,
        num_tokens=NUM_TOKENS,
        max_tokens=MAX_TOKENS,
        block_size=BLOCK_SIZE,
    )
    req_ids = []
    req_to_index = {}
    for i, request in enumerate(requests):
        scheduler.add_request(request)
        req_ids.append(request.request_id)
        req_to_index[request.request_id] = i

    MODEL_RUNNER_OUTPUT = ModelRunnerOutput(
        req_ids=req_ids,
        req_id_to_index=req_to_index,
        sampled_token_ids=[[1000]] * len(req_ids),
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )

    # Just one request should be running.
    output = scheduler.schedule()
    _assert_right_scheduler_output(
        output,
        num_requests=1,
        expected_num_scheduled_tokens=NUM_TOKENS - NUM_MATCHED_NEW_TOKENS,
    )
    assert len(scheduler.running) == 1
    assert len(scheduler.waiting) == 1

    # All memory should be freed, with one request waiting.
    _step_until_done(scheduler, output, MODEL_RUNNER_OUTPUT)
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == NUM_BLOCKS - 1
    assert len(scheduler.running) == 0
    assert len(scheduler.waiting) == 1

    # Just one request should be running.
    output = scheduler.schedule()
    _assert_right_scheduler_output(
        output,
        num_requests=1,
        expected_num_scheduled_tokens=NUM_TOKENS - NUM_MATCHED_NEW_TOKENS,
    )
    assert len(scheduler.running) == 1
    assert len(scheduler.waiting) == 0

    # All memory should be freed, with no requests waiting / running.
    _step_until_done(scheduler, output, MODEL_RUNNER_OUTPUT)
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == NUM_BLOCKS - 1
    assert len(scheduler.running) == 0
    assert len(scheduler.waiting) == 0


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize(
    "use_ec_connector, ec_role", [(False, None), (True, "ec_consumer")]
)
def test_kv_connector_handles_preemption(is_async, use_ec_connector, ec_role):
    """
    Test whether scheduler with KVConnector is able to handle
    unable to allocate (run out of blocks in allocate_slots().
    """

    # Setup Scheduler With Mock External Cache Hit.
    BLOCK_SIZE = 2
    # NOTE: there is 1 null block, so this is 6 blocks.
    NUM_BLOCKS = 7
    NUM_MATCHED_NEW_TOKENS = BLOCK_SIZE
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        use_kv_connector=mock_kv(
            matched_tokens=NUM_MATCHED_NEW_TOKENS, is_async=is_async
        ),
        block_size=BLOCK_SIZE,
        num_blocks=NUM_BLOCKS,
        # encoder connector should not affect test results
        use_ec_connector=use_ec_connector,
        ec_role=ec_role,
    )

    # Create two requests.
    # Both can be scheduled at first, but the second request
    # will be preempted and re-scheduled.
    NUM_REQUESTS = 2
    NUM_TOKENS = BLOCK_SIZE * 2 + 1
    MAX_TOKENS = BLOCK_SIZE * 2
    requests = create_requests(
        num_requests=NUM_REQUESTS,
        num_tokens=NUM_TOKENS,
        max_tokens=MAX_TOKENS,
        block_size=BLOCK_SIZE,
    )
    req_ids = []
    req_to_index = {}
    for i, request in enumerate(requests):
        scheduler.add_request(request)
        req_ids.append(request.request_id)
        req_to_index[request.request_id] = i

    MODEL_RUNNER_OUTPUT = ModelRunnerOutput(
        req_ids=req_ids,
        req_id_to_index=req_to_index,
        sampled_token_ids=[[1000]] * len(req_ids),
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )

    # All can be scheduled - 1st token.
    output = scheduler.schedule()
    if is_async:
        assert _num_waiting_requests(scheduler) == 2
        assert scheduler.running == []
        _step_until_kv_transfer_finished(scheduler, req_ids)
        output = scheduler.schedule()

    _assert_right_scheduler_output(
        output,
        # 2 remote kv cache hits.
        num_requests=2,
        expected_num_scheduled_tokens=NUM_TOKENS - NUM_MATCHED_NEW_TOKENS,
    )
    assert len(scheduler.running) == 2
    _ = scheduler.update_from_output(output, MODEL_RUNNER_OUTPUT)

    # All can be scheduled - 2nd token.
    output = scheduler.schedule()
    _assert_right_scheduler_output(
        output,
        # no connector_metadata
        num_requests=0,
        expected_num_scheduled_tokens=1,
    )
    assert len(scheduler.running) == 2
    _ = scheduler.update_from_output(output, MODEL_RUNNER_OUTPUT)

    # This will generate a new block and cause a preemption - 3rd token.
    output = scheduler.schedule()
    _assert_right_scheduler_output(
        output,
        # no connector_metadata
        num_requests=0,
        expected_num_scheduled_tokens=1,
    )
    assert len(scheduler.running) == 1
    assert len(scheduler.waiting) == 1
    _ = scheduler.update_from_output(output, MODEL_RUNNER_OUTPUT)
    assert len(scheduler.running) == 1
    assert len(scheduler.waiting) == 1

    # Only 1 can be scheduled - 4th (and last token).
    output = scheduler.schedule()
    _assert_right_scheduler_output(
        output,
        # no connector_metadata
        num_requests=0,
        expected_num_scheduled_tokens=1,
    )
    assert len(scheduler.waiting) == 1
    assert len(scheduler.running) == 1
    _ = scheduler.update_from_output(output, MODEL_RUNNER_OUTPUT)
    assert len(scheduler.running) == 0
    # All memory should be freed since nothing is running.
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == NUM_BLOCKS - 1

    # Restarts the preempted request - generate 3rd token.
    # This will have a local and remote cache hit.
    output = scheduler.schedule()
    if is_async:
        waiting_req_ids = [
            req.request_id
            for req in scheduler.skipped_waiting
            if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        ]
        assert len(waiting_req_ids) == 1
        _step_until_kv_transfer_finished(scheduler, waiting_req_ids)
        output = scheduler.schedule()

    _assert_right_scheduler_output(
        output,
        # 1 remote kv_cache hit!
        num_requests=1,
        # Only 1 block was preempted and there is a single
        # remote hit. So only single new token is scheduled.
        expected_num_scheduled_tokens=1,
    )
    assert len(scheduler.running) == 1
    assert len(scheduler.waiting) == 0
    assert output.scheduled_cached_reqs.num_reqs == 1
    assert output.scheduled_new_reqs == []
    _ = scheduler.update_from_output(output, MODEL_RUNNER_OUTPUT)
    assert len(scheduler.running) == 1
    assert len(scheduler.waiting) == 0

    # Only 1 can be scheduled - 4th (and last token).
    output = scheduler.schedule()
    _assert_right_scheduler_output(
        output,
        # no connector_metadata
        num_requests=0,
        expected_num_scheduled_tokens=1,
    )
    assert output.scheduled_cached_reqs.num_reqs == 1
    assert output.scheduled_new_reqs == []
    assert len(scheduler.running) == 1
    _ = scheduler.update_from_output(output, MODEL_RUNNER_OUTPUT)
    assert len(scheduler.running) == 0
    # All memory should be freed since nothing is running.
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == NUM_BLOCKS - 1


def make_output(scheduler: Scheduler):
    return ModelRunnerOutput(
        req_ids=[req.request_id for req in scheduler.running],
        req_id_to_index={req.request_id: i for i, req in enumerate(scheduler.running)},
        sampled_token_ids=[[1000]] * len(scheduler.running),
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def assert_scheduler_empty(scheduler: Scheduler):
    """Confirm the scheduler is "empty" - i.e. no leaks."""
    # Scheduler Metadata.
    assert len(scheduler.requests) == 0
    assert len(scheduler.waiting) == 0
    assert len(scheduler.running) == 0
    assert len(scheduler.finished_req_ids) == 0

    # EncoderCacheManager.
    assert len(scheduler.encoder_cache_manager.freed) == 0
    assert len(scheduler.encoder_cache_manager.cached) == 0

    # KVCache Manager.
    assert (
        len(
            scheduler.kv_cache_manager.coordinator.single_type_managers[0].req_to_blocks
        )
        == 0
    )
    assert (
        len(
            scheduler.kv_cache_manager.coordinator.single_type_managers[
                0
            ].num_cached_block
        )
        == 0
    )
    num_free_blocks = (
        scheduler.kv_cache_manager.block_pool.free_block_queue.num_free_blocks
    )
    assert num_free_blocks == (scheduler.kv_cache_manager.block_pool.num_gpu_blocks - 1)

    # NOTE(rob): just the ref count on blocks will be 0. The hash
    # value, etc will remain since we lazily evict for prefix cache.
    for block in scheduler.kv_cache_manager.block_pool.blocks:
        assert block.ref_cnt == 0
        # assert block._block_hash is None
    # assert (
    #     len(scheduler.kv_cache_manager.block_pool.cached_block_hash_to_block
    #           ) == 0)


def test_memory_leak():
    """Test that we do not have a memory leak."""

    scheduler = create_scheduler(enable_prefix_caching=True)

    NUM_REQUESTS = 5
    NUM_TOKENS = 10
    MAX_TOKENS = 10
    requests = create_requests(
        num_requests=NUM_REQUESTS, num_tokens=NUM_TOKENS, max_tokens=MAX_TOKENS
    )

    # Add each request.
    for request in requests:
        scheduler.add_request(request)
        scheduler_output = scheduler.schedule()
        model_runner_output = make_output(scheduler)
        scheduler.update_from_output(scheduler_output, model_runner_output)

    # Iterate until done.
    while True:
        scheduler_output = scheduler.schedule()
        if len(scheduler.running) == 0:
            break
        model_runner_output = make_output(scheduler)
        scheduler.update_from_output(scheduler_output, model_runner_output)

    # Confirm no memory leak.
    assert_scheduler_empty(scheduler)


def create_scheduler_with_priority(
    model: str = "facebook/opt-125m",
    max_num_seqs: int = 16,
    max_num_batched_tokens: int = 8192,
    enable_prefix_caching: bool = False,
    long_prefill_token_threshold: int = 0,
    disable_chunked_mm_input: bool = False,
    use_kv_connector: bool = False,
    num_blocks: int = 10000,
    block_size: int = 16,
    max_model_len: int | None = None,
    num_speculative_tokens: int | None = None,
    use_ec_connector: bool = False,
    ec_role: str | None = None,
) -> Scheduler:
    """Create scheduler with priority policy enabled.

    Args:
      model: model under test
      max_num_seqs: max sequences to schedule
      max_num_batch_tokens: max num tokens to batch
      enable_prefix_caching: optionally force APC config
                             (True/False) or use default
                             (False)

    Returns:
      {class}`Scheduler` instance with priority scheduling
    """
    model_config = ModelConfig(
        model=model,
        trust_remote_code=True,
        dtype="float16",
        seed=42,
    )
    if max_model_len is None:
        max_model_len = max_num_batched_tokens
    scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=max_model_len,
        long_prefill_token_threshold=long_prefill_token_threshold,
        disable_chunked_mm_input=disable_chunked_mm_input,
        enable_chunked_prefill=True,
        is_encoder_decoder=model_config.is_encoder_decoder,
        policy="priority",  # Enable priority scheduling
    )
    # Cache config, optionally force APC
    cache_config = CacheConfig(
        block_size=block_size,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=enable_prefix_caching,
    )
    kv_transfer_config = (
        KVTransferConfig(
            kv_connector="ExampleConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"shared_storage_path": "local_storage"},
        )
        if use_kv_connector
        else None
    )

    speculative_config: SpeculativeConfig | None = None
    if num_speculative_tokens is not None:
        speculative_config = SpeculativeConfig(
            model="ngram", num_speculative_tokens=num_speculative_tokens
        )

    ec_transfer_config = (
        ECTransferConfig(
            ec_connector="ECExampleConnector",
            ec_role=ec_role,
            ec_connector_extra_config={"shared_storage_path": "/tmp/ec_test"},
        )
        if use_ec_connector
        else None
    )

    vllm_config = VllmConfig(
        scheduler_config=scheduler_config,
        model_config=model_config,
        cache_config=cache_config,
        kv_transfer_config=kv_transfer_config,
        speculative_config=speculative_config,
        ec_transfer_config=ec_transfer_config,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,  # A large number of blocks to hold all requests
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            )
        ],
    )
    cache_config.num_gpu_blocks = num_blocks
    return Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        log_stats=True,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=block_size,
        hash_block_size=block_size,
    )


_none_hash_initialized = False


def create_requests_with_priority(
    num_requests: int,
    priorities: list[int],
    arrival_times: list[float] | None = None,
    num_tokens: int = 10,
    mm_hashes_list: list[list[str]] | None = None,
    mm_positions: list[list[PlaceholderRange]] | None = None,
    max_tokens: int = 16,
    stop_token_ids: list[int] | None = None,
    prompt_logprobs: int | None = None,
    starting_idx: int = 0,
    same_prompt: bool = False,
    block_size: int = 16,
    req_ids: list[str] | None = None,
):
    """Create requests with specified priorities and arrival times."""
    assert len(priorities) == num_requests
    if arrival_times is not None:
        assert len(arrival_times) == num_requests
    else:
        arrival_times = [float(i) for i in range(num_requests)]

    global _none_hash_initialized
    if not _none_hash_initialized:
        init_none_hash(sha256)
        _none_hash_initialized = True

    block_hasher = get_request_block_hasher(block_size, sha256)
    sampling_params = SamplingParams(
        ignore_eos=False,
        max_tokens=max_tokens,
        stop_token_ids=stop_token_ids,
        prompt_logprobs=prompt_logprobs,
    )
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
    requests = []

    if mm_hashes_list is not None:
        # NOTE: allow manual input; some mm items can have the same identifier
        # no. of mm_hashes and mm_positions for each request should be identical
        assert mm_positions is not None, (
            "mm_positions must be provided when mm_hashes_list is provided"
        )
        assert len(mm_hashes_list) == len(mm_positions) == num_requests
        assert [len(h) for h in mm_hashes_list] == [len(p) for p in mm_positions]

        # Since same identifier would imply they are identical encoder output
        # Verify mm items with identical identifier are having mm_position.length
        seen_hashes: dict[str, int] = {}

    if req_ids:
        assert len(req_ids) == num_requests
    else:
        req_ids = [f"{i + starting_idx}" for i in range(num_requests)]

    for i in range(num_requests):
        mm_features = []

        for j, position in enumerate(
            mm_positions[i] if mm_positions is not None else []
        ):
            if mm_hashes_list is not None:
                identifier = mm_hashes_list[i][j]

                # Verify if position length is identical
                position_length = position.length
                if identifier in seen_hashes:
                    assert seen_hashes[identifier] == position_length, (
                        f"mm_hash '{identifier}' has inconsistent position lengths: "
                        f"previously {seen_hashes[identifier]}, now {position_length} "
                        f"at request {i}, position {j}"
                    )
                else:
                    seen_hashes[identifier] = position_length
            else:
                # Unique dummy hash for each mm item
                identifier = f"hash{i}_{j}"
            mm_feature = MultiModalFeatureSpec(
                data=MultiModalKwargsItem.dummy(),
                mm_position=position,
                identifier=identifier,
                modality="image",
            )
            mm_features.append(mm_feature)

        prompt_token_ids = (
            [starting_idx] * num_tokens
            if same_prompt
            else [i + starting_idx] * num_tokens
        )
        request = Request(
            request_id=req_ids[i],
            prompt_token_ids=prompt_token_ids,
            sampling_params=sampling_params,
            pooling_params=None,
            mm_features=mm_features if mm_features else None,
            arrival_time=arrival_times[i],
            priority=priorities[i],
            block_hasher=block_hasher,
        )
        requests.append(request)
    return requests


def test_priority_scheduling_basic_ordering():
    """Test that requests are scheduled in priority order
    (lower value = higher priority)."""
    scheduler = create_scheduler_with_priority()

    # Create requests with different priorities
    # Priority 0 (highest), 1, 2 (lowest)
    priorities = [2, 0, 1]  # Add in non-priority order
    arrival_times = [1.0, 2.0, 3.0]  # All different arrival times
    requests = create_requests_with_priority(
        num_requests=3, priorities=priorities, arrival_times=arrival_times
    )

    # Add requests in non-priority order
    for request in requests:
        scheduler.add_request(request)

    # Schedule and verify priority order
    output = scheduler.schedule()

    # Should schedule all requests since they fit in budget
    assert len(output.scheduled_new_reqs) == 3

    # Verify they are scheduled in priority order:
    # req_1 (priority 0), req_2 (priority 1), req_0 (priority 2)
    scheduled_req_ids = [req.req_id for req in output.scheduled_new_reqs]
    assert scheduled_req_ids == ["1", "2", "0"]


def test_priority_scheduling_arrival_time_tiebreaker():
    """Test that arrival time is used
    as tiebreaker when priorities are equal."""
    scheduler = create_scheduler_with_priority()

    # Create requests with same priority but different arrival times
    priorities = [1, 1, 1]  # All same priority
    arrival_times = [3.0, 1.0, 2.0]  # Different arrival times
    requests = create_requests_with_priority(
        num_requests=3, priorities=priorities, arrival_times=arrival_times
    )

    # Add requests in non-arrival order
    for request in requests:
        scheduler.add_request(request)

    # Schedule and verify arrival time order
    output = scheduler.schedule()

    # Should schedule all requests since they fit in budget
    assert len(output.scheduled_new_reqs) == 3

    # Verify they are scheduled in arrival time order:
    # req_1 (1.0), req_2 (2.0), req_0 (3.0)
    scheduled_req_ids = [req.req_id for req in output.scheduled_new_reqs]
    assert scheduled_req_ids == ["1", "2", "0"]


def test_priority_scheduling_mixed_priority_and_arrival():
    """Test priority scheduling with mixed priorities and arrival times."""
    scheduler = create_scheduler_with_priority()

    # Create requests with mixed priorities and arrival times
    priorities = [2, 1, 1, 0]  # Mixed priorities
    arrival_times = [1.0, 3.0, 2.0, 4.0]  # Mixed arrival times
    requests = create_requests_with_priority(
        num_requests=4, priorities=priorities, arrival_times=arrival_times
    )

    # Add requests
    for request in requests:
        scheduler.add_request(request)

    # Schedule and verify order
    output = scheduler.schedule()

    # Should schedule all requests since they fit in budget
    assert len(output.scheduled_new_reqs) == 4

    # Expected order:
    # 1. req_3 (priority 0, arrival 4.0)
    # 2. req_2 (priority 1, arrival 2.0) - earlier arrival than req_1
    # 3. req_1 (priority 1, arrival 3.0)
    # 4. req_0 (priority 2, arrival 1.0)
    scheduled_req_ids = [req.req_id for req in output.scheduled_new_reqs]
    assert scheduled_req_ids == ["3", "2", "1", "0"]


def test_priority_scheduling_preemption():
    """Test that under KV block pressure the scheduler preempts the
    lowest-priority *running* request, not the highest-priority one.

    A low-priority request starts running first. Then a high-priority
    request arrives and is admitted to running.  When block pressure
    builds, the scheduler preempts the low-priority running request
    while keeping the high-priority one.

    Block math
    ----------
    block_size = 16, num_blocks = 6 (1 null → 5 usable).

    Phase 1: lo1 (priority 5, 32 tokens) → 2 blocks.  3 free.
             Decode → lo1 has 33 tokens (needs 3rd block on next schedule).
    Phase 2: hi1 (priority 0, 32 tokens) arrives.
             schedule() allocates lo1's 3rd block (3 used) and admits
             hi1 (2 blocks) → 5 used, 0 free. Both running.
             Decode → lo1 34 tokens, hi1 33 tokens.
    Phase 3: schedule() → hi1 needs 3rd block, 0 free → preemption.
             lo1 (priority 5) is preempted, hi1 (priority 0) survives.
    """
    block_size = 16
    num_blocks = 6  # 1 null block → 5 usable
    num_tokens = block_size * 2  # 32 tokens = exactly 2 blocks

    scheduler = create_scheduler_with_priority(
        max_num_seqs=3,
        max_num_batched_tokens=200,
        num_blocks=num_blocks,
        block_size=block_size,
    )

    # --- Phase 1: low-priority request starts running ---
    lo1 = create_requests_with_priority(
        num_requests=1,
        priorities=[5],
        arrival_times=[1.0],
        num_tokens=num_tokens,
        req_ids=["lo1"],
    )[0]
    scheduler.add_request(lo1)

    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 1

    # Decode: lo1 now has 33 tokens (crosses 32-token boundary).
    model_output = ModelRunnerOutput(
        req_ids=["lo1"],
        req_id_to_index={"lo1": 0},
        sampled_token_ids=[[100]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output, model_output)

    # --- Phase 2: high-priority request arrives AFTER lo1 is running ---
    hi1 = create_requests_with_priority(
        num_requests=1,
        priorities=[0],
        arrival_times=[2.0],
        num_tokens=num_tokens,
        req_ids=["hi1"],
    )[0]
    scheduler.add_request(hi1)

    # schedule(): lo1 gets its 3rd block (3 used), hi1 admitted (5 used,
    # 0 free).  Both are now running.
    output = scheduler.schedule()
    assert any(r.req_id == "hi1" for r in output.scheduled_new_reqs)
    assert len(scheduler.running) == 2

    # Decode: lo1 → 34 tokens, hi1 → 33 tokens.
    model_output = ModelRunnerOutput(
        req_ids=["lo1", "hi1"],
        req_id_to_index={"lo1": 0, "hi1": 1},
        sampled_token_ids=[[101], [100]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output, model_output)

    # --- Phase 3: preemption with mixed-priority running requests ---
    # hi1 needs a 3rd block but 0 are free.  The scheduler picks the
    # lowest-priority running request to preempt:
    #   max(running, key=(priority, arrival_time)) → lo1 (5 > 0).
    output = scheduler.schedule()

    lo1_req = scheduler.requests["lo1"]
    assert lo1_req.status == RequestStatus.PREEMPTED, (
        "Expected low-priority 'lo1' to be preempted"
    )
    assert any(req.request_id == "hi1" for req in scheduler.running), (
        "High-priority 'hi1' should still be running"
    )


def test_priority_scheduling_no_preemption_when_space_available():
    """Test that preemption doesn't happen
    when there's space for new requests."""
    scheduler = create_scheduler_with_priority(
        max_num_seqs=3,  # Allow 3 concurrent requests
        max_num_batched_tokens=200,  # Sufficient token budget
    )

    # Add two low-priority running requests
    low_priority_requests = create_requests_with_priority(
        num_requests=2,
        priorities=[5, 5],
        arrival_times=[1.0, 2.0],
        num_tokens=30,
        req_ids=["lo1", "lo2"],
    )

    for request in low_priority_requests:
        scheduler.add_request(request)

    output = scheduler.schedule()
    model_output = ModelRunnerOutput(
        req_ids=[req.request_id for req in low_priority_requests],
        req_id_to_index={
            req.request_id: i for i, req in enumerate(low_priority_requests)
        },
        sampled_token_ids=[[100] for _ in low_priority_requests],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output, model_output)

    # Add high-priority request
    high_priority_request = create_requests_with_priority(
        num_requests=1,
        priorities=[0],
        arrival_times=[3.0],
        num_tokens=30,
        req_ids=["hi1"],
    )[0]

    scheduler.add_request(high_priority_request)

    # Schedule - should not preempt since there's space
    output = scheduler.schedule()

    # Should schedule the new request without preemption
    assert len(output.scheduled_new_reqs) == 1
    assert len(scheduler.running) == 3  # All three requests running
    assert len(scheduler.waiting) == 0  # No requests waiting


def test_priority_scheduling_preemption_victim_selection():
    """Test that the correct victim is selected for
    preemption based on priority and arrival time."""
    # This test verifies the priority-based victim selection logic
    # by checking the waiting queue order after adding requests with different
    # priorities
    scheduler = create_scheduler_with_priority(
        max_num_seqs=1,  # Force sequential processing to test priority order
    )

    # Create requests with different priorities
    requests = create_requests_with_priority(
        num_requests=3,
        priorities=[3, 2, 0],  # Different priorities: low, medium, high
        arrival_times=[1.0, 2.0, 3.0],
        num_tokens=10,
    )

    # Add all requests
    for request in requests:
        scheduler.add_request(request)

    # Schedule - should only schedule the highest priority request
    # (req_2, priority 0)
    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 1
    assert output.scheduled_new_reqs[0].req_id == "2"  # Highest priority

    # Verify the waiting queue has the remaining requests in priority order
    assert len(scheduler.waiting) == 2

    # Extract waiting requests and verify priority order
    waiting_requests = list(scheduler.waiting)

    waiting_priorities = [req.priority for req in waiting_requests]
    waiting_req_ids = [req.request_id for req in waiting_requests]

    # Should be req_1 (priority 2) then req_0 (priority 3)
    assert waiting_priorities == [2, 3]
    assert waiting_req_ids == ["1", "0"]


def test_priority_scheduling_equal_priority_preemption():
    """Test arrival time tiebreaker when requests have equal priority."""
    # This test verifies that arrival time is used as a tiebreaker for equal
    # priorities
    scheduler = create_scheduler_with_priority(
        max_num_seqs=1,  # Force sequential processing
    )

    # Create requests with same priority but different arrival times
    requests = create_requests_with_priority(
        num_requests=3,
        priorities=[2, 2, 2],  # Same priority
        arrival_times=[3.0, 1.0, 2.0],  # Different arrival times
        num_tokens=10,
    )

    # Add all requests
    for request in requests:
        scheduler.add_request(request)

    # Schedule - should schedule the request with earliest arrival time
    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 1
    assert output.scheduled_new_reqs[0].req_id == "1"  # Earliest arrival (1.0)

    # Verify the waiting queue has remaining requests in arrival time order
    assert len(scheduler.waiting) == 2

    # Extract waiting requests and verify arrival time order
    waiting_requests = list(scheduler.waiting)

    waiting_arrival_times = [req.arrival_time for req in waiting_requests]
    waiting_req_ids = [req.request_id for req in waiting_requests]

    # Should be req_2 (arrival 2.0) then req_0 (arrival 3.0)
    assert waiting_arrival_times == [2.0, 3.0]
    assert waiting_req_ids == ["2", "0"]


def test_priority_scheduling_waiting_queue_order():
    """Test that the waiting queue maintains priority order."""
    scheduler = create_scheduler_with_priority(
        max_num_seqs=1,  # Only one request can run at a time
    )

    # Create multiple requests with different priorities
    requests = create_requests_with_priority(
        num_requests=4,
        priorities=[3, 1, 2, 0],  # Mixed priorities
        arrival_times=[1.0, 2.0, 3.0, 4.0],
        num_tokens=10,
    )

    # Add all requests
    for request in requests:
        scheduler.add_request(request)

    # Schedule - should only schedule the highest priority request
    # (req_3, priority 0)
    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 1
    assert output.scheduled_new_reqs[0].req_id == "3"

    # Verify waiting queue has remaining requests in priority order
    assert len(scheduler.waiting) == 3

    # Extract requests from waiting queue
    # (it's a heap, so we need to pop to see order)
    waiting_requests = list(scheduler.waiting)

    waiting_priorities = [req.priority for req in waiting_requests]
    waiting_req_ids = [req.request_id for req in waiting_requests]

    # Should be ordered by priority: req_1 (1), req_2 (2), req_0 (3)
    assert waiting_req_ids == ["1", "2", "0"]
    assert waiting_priorities == [1, 2, 3]


def test_priority_scheduling_fcfs_fallback():
    """Test that FCFS behavior is maintained when all
    requests have same priority."""
    scheduler = create_scheduler_with_priority()

    # Create requests with same priority but different arrival times
    priorities = [1, 1, 1, 1]  # All same priority
    arrival_times = [4.0, 1.0, 3.0, 2.0]  # Different arrival times
    requests = create_requests_with_priority(
        num_requests=4, priorities=priorities, arrival_times=arrival_times
    )

    # Add requests
    for request in requests:
        scheduler.add_request(request)

    # Schedule
    output = scheduler.schedule()

    # Should schedule all requests in arrival time order
    assert len(output.scheduled_new_reqs) == 4
    scheduled_req_ids = [req.req_id for req in output.scheduled_new_reqs]

    # Expected order by arrival time:
    # req_1 (1.0), req_3 (2.0), req_2 (3.0), req_0 (4.0)
    assert scheduled_req_ids == ["1", "3", "2", "0"]


def test_priority_scheduling_with_limited_slots():
    """Test priority scheduling when max_num_seqs limits concurrent requests."""
    scheduler = create_scheduler_with_priority(
        max_num_seqs=2,  # Only allow 2 concurrent requests
        max_num_batched_tokens=1000,  # Plenty of token budget
    )

    # Create requests with different priorities
    requests = create_requests_with_priority(
        num_requests=4,
        priorities=[3, 1, 2, 0],  # Mixed priorities
        arrival_times=[1.0, 2.0, 3.0, 4.0],
        num_tokens=10,
    )

    # Add all requests
    for request in requests:
        scheduler.add_request(request)

    # Schedule - should only schedule the 2 highest priority requests
    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 2

    # Should schedule req_3 (priority 0) and req_1 (priority 1)
    scheduled_req_ids = [req.req_id for req in output.scheduled_new_reqs]
    assert "3" in scheduled_req_ids  # Priority 0
    assert "1" in scheduled_req_ids  # Priority 1

    # Remaining requests should be in waiting queue in priority order
    assert len(scheduler.waiting) == 2

    # Extract waiting requests and verify order
    waiting_requests = list(scheduler.waiting)
    waiting_priorities = [req.priority for req in waiting_requests]
    waiting_req_ids = [req.request_id for req in waiting_requests]

    # Should be req_2 (priority 2) then req_0 (priority 3)
    assert waiting_priorities == [2, 3]
    assert waiting_req_ids == ["2", "0"]


def test_priority_scheduling_heap_property():
    """Test that the waiting queue maintains heap
    property for priority scheduling."""
    scheduler = create_scheduler_with_priority(
        max_num_seqs=1,  # Only one request can run at a time
    )

    # Add requests in random priority order
    priorities = [5, 1, 8, 3, 2, 7, 4, 6]
    arrival_times = [float(i) for i in range(len(priorities))]
    requests = create_requests_with_priority(
        num_requests=len(priorities),
        priorities=priorities,
        arrival_times=arrival_times,
        num_tokens=10,
    )

    # Add all requests
    for request in requests:
        scheduler.add_request(request)

    # Schedule one request at a time and verify priority order
    scheduled_priorities = []

    while scheduler.waiting:
        output = scheduler.schedule()
        if output.scheduled_new_reqs:
            req = output.scheduled_new_reqs[0]
            scheduled_priorities.append(requests[int(req.req_id)].priority)

            # Simulate completion to make room for next request
            model_output = ModelRunnerOutput(
                req_ids=[req.req_id],
                req_id_to_index={req.req_id: 0},
                sampled_token_ids=[[100]],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
            )
            scheduler.update_from_output(output, model_output)

            # Finish the request to make room for the next one
            scheduler.finish_requests(req.req_id, RequestStatus.FINISHED_STOPPED)

    # Verify requests were scheduled in priority order (lowest value first)
    expected_priorities = sorted(priorities)
    assert scheduled_priorities == expected_priorities


def test_schedule_skip_tokenizer_init():
    scheduler = create_scheduler(skip_tokenizer_init=True)
    requests = create_requests(num_requests=5)
    for request in requests:
        scheduler.add_request(request)
    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == len(requests)


def test_schedule_skip_tokenizer_init_structured_output_request():
    scheduler = create_scheduler(skip_tokenizer_init=True)
    structured_outputs_params = StructuredOutputsParams(regex="[0-9]+")
    sampling_params = SamplingParams(
        ignore_eos=False,
        max_tokens=16,
        structured_outputs=structured_outputs_params,
    )
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
    request = Request(
        request_id="0",
        prompt_token_ids=[0, 1],
        mm_features=None,
        sampling_params=sampling_params,
        pooling_params=None,
    )
    scheduler.add_request(request)
    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 0
    assert len(scheduler.running) == 0
    assert len(scheduler.waiting) == 0
    assert len(scheduler.skipped_waiting) == 1


@pytest.mark.parametrize("async_grammar", [True, False])
def test_grammar_compile_error_finishes_only_request(async_grammar: bool):
    scheduler = create_scheduler()
    manager = scheduler.structured_output_manager
    manager.backend = Mock()
    manager.backend.compile_grammar.side_effect = RuntimeError(
        "forced FSM compilation error"
    )
    manager._use_async_grammar_compilation = async_grammar

    sampling_params = SamplingParams(
        max_tokens=16,
        structured_outputs=StructuredOutputsParams(json='{"type": "object"}'),
    )
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
    request = Request(
        request_id="grammar-error",
        prompt_token_ids=[0, 1],
        sampling_params=sampling_params,
        pooling_params=None,
    )

    manager.grammar_init(request)
    assert request.structured_output_request is not None
    grammar_future = request.structured_output_request._grammar
    assert isinstance(grammar_future, Future)
    assert isinstance(grammar_future.exception(timeout=5), RuntimeError)

    scheduler.add_request(request)
    scheduler_output = scheduler.schedule()
    assert not scheduler_output.num_scheduled_tokens

    engine_core_outputs = scheduler.update_from_output(
        scheduler_output,
        ModelRunnerOutput(req_ids=[], req_id_to_index={}),
    )

    assert request.status == RequestStatus.FINISHED_ERROR
    assert request.request_id not in scheduler.requests
    output = engine_core_outputs[0].outputs[0]
    assert output.request_id == request.request_id
    assert output.finish_reason == FinishReason.ERROR
    assert output.stop_reason is None
    assert output.error is not None
    assert output.error.code == "validation_error"
    assert not scheduler.grammar_compile_error_reqs

    healthy_request = create_requests(num_requests=1, req_ids=["healthy-request"])[0]
    scheduler.add_request(healthy_request)
    next_output = scheduler.schedule()
    assert [req.req_id for req in next_output.scheduled_new_reqs] == [
        healthy_request.request_id
    ]


def test_abort_request_when_structured_output_fsm_cannot_advance():
    scheduler = create_scheduler(skip_tokenizer_init=True)
    sampling_params = SamplingParams(ignore_eos=True, max_tokens=4)
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)

    request = Request(
        request_id="0",
        prompt_token_ids=[0, 1],
        mm_features=None,
        sampling_params=sampling_params,
        pooling_params=None,
    )
    request.structured_output_request = Mock()
    request.structured_output_request.grammar = Mock(spec=StructuredOutputGrammar)
    request.structured_output_request.grammar.accept_tokens.return_value = False
    scheduler.add_request(request)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {request.request_id: 2}

    manager = scheduler.structured_output_manager
    manager.should_advance = Mock(return_value=True)
    # The scheduler strips reasoning tokens before handing them to the grammar;
    # pass them through so this test still checks what reaches accept_tokens.
    manager.trim_reasoning_for_advance = Mock(
        side_effect=lambda _request, token_ids: token_ids
    )
    scheduler._free_request = Mock(wraps=scheduler._free_request)

    model_runner_output = ModelRunnerOutput(
        req_ids=[request.request_id],
        req_id_to_index={request.request_id: 0},
        sampled_token_ids=[[123]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    engine_core_outputs = scheduler.update_from_output(output, model_runner_output)

    request.structured_output_request.grammar.accept_tokens.assert_called_once_with(
        request.request_id, [123]
    )
    assert request.resumable is False
    assert request.status == RequestStatus.FINISHED_ERROR
    assert request.request_id not in scheduler.requests
    assert not scheduler.running
    scheduler._free_request.assert_called_once_with(request)
    assert len(engine_core_outputs[0].outputs) == 1
    engine_core_output = engine_core_outputs[0].outputs[0]
    assert engine_core_output.request_id == request.request_id
    assert engine_core_output.new_token_ids == [123]
    assert engine_core_output.finish_reason == FinishReason.ERROR


@pytest.mark.parametrize(
    "use_ec_connector, ec_role", [(False, None), (True, "ec_consumer")]
)
def test_priority_scheduling_preemption_and_resumption_when_out_of_kv(
    use_ec_connector, ec_role
):
    """Test that priority scheduling preempts lower priority requests
    when out of KV cache space."""
    # Create scheduler with very limited memory to force preemption
    scheduler = create_scheduler_with_priority(
        max_num_seqs=2,  # Allow multiple requests
        max_num_batched_tokens=200,
        num_blocks=5,  # Can hold 64 tokens (first block is null)
        block_size=16,  # Standard block size
        use_kv_connector=True,
        # encoder connector should not affect test results
        use_ec_connector=use_ec_connector,
        ec_role=ec_role,
    )

    # Create a request and schedule it
    request_low = create_requests_with_priority(
        num_requests=1,
        priorities=[1],
        arrival_times=[0.0],
        num_tokens=30,
        starting_idx=0,
    )[0]
    scheduler.add_request(request_low)
    # 1st schedule
    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 1
    assert len(scheduler.waiting) == 0
    assert len(scheduler.running) == 1

    # Simulate model execution - 1st decode
    model_output = ModelRunnerOutput(
        req_ids=[request_low.request_id],
        req_id_to_index={request_low.request_id: 0},
        sampled_token_ids=[[100]],
        # spec_token_ids=None,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output, model_output)

    # Create a high priority request and schedule it
    request_high = create_requests_with_priority(
        num_requests=1,
        priorities=[0],
        arrival_times=[1.0],
        num_tokens=32,
        starting_idx=1,
    )[0]
    scheduler.add_request(request_high)
    # 2nd schedule
    output = scheduler.schedule()
    # KV cache should be full at this point
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == 0
    assert len(output.scheduled_new_reqs) == 1
    assert output.scheduled_cached_reqs.num_reqs == 1
    assert len(scheduler.waiting) == 0
    assert len(scheduler.running) == 2

    # Simulate model execution - 2nd decode
    requests = [request_low, request_high]
    model_output = ModelRunnerOutput(
        req_ids=[req.request_id for req in requests],
        req_id_to_index={req.request_id: i for i, req in enumerate(requests)},
        sampled_token_ids=[[100] for _ in requests],
        # spec_token_ids=None,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output, model_output)

    # 3rd schedule - this should trigger preemption
    # req_low needs 32 tokens = 2 blocks
    # req_high needs 33 tokens = 3 blocks
    # so doesn't fit in 4 blocks.
    output = scheduler.schedule()

    # Should have preempted req_low
    assert len(output.scheduled_new_reqs) == 0
    assert output.scheduled_cached_reqs.num_reqs == 1
    assert output.scheduled_cached_reqs.req_ids[0] == request_high.request_id
    assert scheduler.requests[request_low.request_id].status == RequestStatus.PREEMPTED
    assert len(scheduler.waiting) == 1
    assert len(scheduler.running) == 1

    # Simulate model execution - 3rd decode
    model_output = ModelRunnerOutput(
        req_ids=[req.request_id for req in requests],
        req_id_to_index={req.request_id: i for i, req in enumerate(requests)},
        sampled_token_ids=[[], [100]],
        # spec_token_ids=None,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    # Finish the requests to make room for the preempted requests to resume
    scheduler.update_from_output(output, model_output)
    scheduler.finish_requests(request_high.request_id, RequestStatus.FINISHED_STOPPED)

    # 4th Schedule - this should trigger the resumption
    output = scheduler.schedule()
    scheduled_cached_reqs = output.scheduled_cached_reqs

    assert len(output.scheduled_new_reqs) == 0
    assert scheduled_cached_reqs.num_reqs == 1
    assert len(scheduler.waiting) == 0
    assert len(scheduler.running) == 1

    # Preempted request resumed in scheduled_cached_reqs
    assert len(scheduled_cached_reqs.resumed_req_ids) == 1
    assert len(scheduled_cached_reqs.all_token_ids) == 1
    assert scheduled_cached_reqs.req_ids[0] == request_low.request_id
    assert request_low.request_id in scheduled_cached_reqs.resumed_req_ids
    assert request_low.request_id in scheduled_cached_reqs.all_token_ids
    # Resumed tokens include 30 prompt tokens and 2 decoded tokens
    assert len(scheduled_cached_reqs.all_token_ids[request_low.request_id]) == 32
    assert scheduled_cached_reqs.all_token_ids[request_low.request_id][31] == 100


@pytest.mark.parametrize(
    ("enable_chunked_prefill", "is_encoder_decoder", "expect_enabled"),
    [
        (True, False, True),
        (False, False, False),
        # Encoder-decoder models should always have it disabled
        (False, True, False),
        (True, True, False),
    ],
)
def test_chunked_prefill_disabled_for_encoder_decoder(
    enable_chunked_prefill: bool, is_encoder_decoder: bool, expect_enabled: bool
) -> None:
    """Validate that chunked prefill is appropriately disabled for
    encoder-decoder models."""
    scheduler_config = SchedulerConfig(
        enable_chunked_prefill=enable_chunked_prefill,
        is_encoder_decoder=is_encoder_decoder,
        # Must <= max_num_batched_tokens if chunked prefill is disabled
        max_model_len=SchedulerConfig.DEFAULT_MAX_NUM_BATCHED_TOKENS,
    )

    # `is_encoder_decoder` should only be used during construction
    # of the config, and otherwise stored in the model config.
    assert "is_encoder_decoder" not in vars(scheduler_config)
    assert "is_encoder_decoder" not in [
        f.name for f in dataclasses.fields(scheduler_config)
    ]
    _validate_chunked_prefill_settings_for_encoder_decoder(
        scheduler_config, is_encoder_decoder, expect_enabled
    )

    # Ensure it is retained in VllmConfig, even after its post-init.
    vllm_config = VllmConfig(scheduler_config=scheduler_config)
    _validate_chunked_prefill_settings_for_encoder_decoder(
        vllm_config.scheduler_config, is_encoder_decoder, expect_enabled
    )


def _validate_chunked_prefill_settings_for_encoder_decoder(
    scheduler_config: SchedulerConfig, is_encoder_decoder: bool, expect_enabled: bool
) -> None:
    """Validate chunked prefill settings in the scheduler config for
    encoder-decoder models."""
    assert scheduler_config.enable_chunked_prefill is expect_enabled
    if is_encoder_decoder:
        # Encoder-decoder models should automatically disable chunked multimodal
        # inputs as well
        assert scheduler_config.disable_chunked_mm_input is not expect_enabled
    if is_encoder_decoder and not expect_enabled:
        assert scheduler_config.long_prefill_token_threshold == 0


# ==============================================================================
# EPD (Encoder-Prefill-Decode) Encoder-cache-specific tests start
# NOTE: In E->P->D disagg case, both KV and EC Connector works in P instance
# Unless specify, the existence of KV Connector should not affect any test results
# ==============================================================================


def _assert_right_encoder_cache_allocated(
    scheduler: Scheduler,
    hashes_to_check: list[str] | None = None,
    requests: list[Request] | None = None,
    expected_total_allocated: int | None = None,
):
    """Check whether encoder cache is allocated correctly."""
    encoder_cache_manager = scheduler.encoder_cache_manager

    # Verify encoder cache manager exists
    assert encoder_cache_manager is not None, "Encoder cache manager should exist"

    # Verify number of cache
    if expected_total_allocated is not None:
        assert len(encoder_cache_manager.cached) == expected_total_allocated
        if expected_total_allocated == 0:
            return

    # Verify each request with MM data is in cache
    cached_hashes = set(encoder_cache_manager.cached.keys())

    if hashes_to_check:
        missed_hashes = set(hashes_to_check) - cached_hashes
        assert not missed_hashes, (
            f"Miss hashes: {missed_hashes} "
            f"Existing encoder cache: {encoder_cache_manager.cached}"
        )

    for req in requests if requests is not None else []:
        if req.mm_features:
            mm_hashes = [f.identifier for f in req.mm_features]
            req_hashes = set(mm_hashes)  # unique hashes set
            missed_hashes = req_hashes - cached_hashes
            assert not missed_hashes, (
                f"Miss hashes in cache for request {req.request_id}: {missed_hashes} "
                f"Existing encoder cache: {encoder_cache_manager.cached}"
            )


def _assert_right_ec_connector_metadata(
    output: SchedulerOutput,
    mm_features_list: list[MultiModalFeatureSpec],
):
    """Verify that ECConnector metadata EXACTLY matches the input MM data"""
    # Get the connector metadata
    metadata = output.ec_connector_metadata

    # Create lookup dictionaries for efficient access
    metadata_dict = {mm_data.mm_hash: mm_data for mm_data in metadata.mm_datas}

    # Check all required identifiers exist in metadata; and no extra
    # In ECExampleConnector format
    # NOTE: even having same identifier, the mm_features can be different
    # since their mm_position can be in different offsets, etc
    identifiers_dict = {f.identifier for f in mm_features_list}
    assert set(metadata_dict.keys()) == identifiers_dict

    # Verify the info matches
    for i, mm_feature in enumerate(mm_features_list):
        identifier = mm_feature.identifier
        assert metadata_dict[identifier].mm_hash == identifier
        assert metadata_dict[identifier].num_token == mm_feature.mm_position.length


def _assert_right_encoder_inputs(
    output: SchedulerOutput,
    check_exist: bool | None = True,
    requests: list[Request] | None = None,
    expected_encoder_inputs: list[list[int]] | None = None,
    expected_total_reqs: int | None = None,
):
    """Verify that requests/mm_hashes should (not) in scheduled encoder input
    If check_exist is False, this function returns True
    if requests are NOT in encoder inputs"""

    # Get the scheduled encoder inputs
    # NOTE: scheduled_encoder_inputs is a dictionary with request id as key
    scheduled_encoder_inputs = output.scheduled_encoder_inputs

    # Check if scheduled_encoder_inputs is empty as expected
    if expected_total_reqs is not None:
        assert len(scheduled_encoder_inputs) == expected_total_reqs
        if expected_total_reqs == 0:
            return

    # Number of expected encoder inputs should match number of requests
    if expected_encoder_inputs:
        assert check_exist and requests is not None  # only support expect input exist
        assert len(requests) == len(expected_encoder_inputs)

    # Check request (not) exist as expected
    for i, request in enumerate(requests if requests is not None else []):
        assert (request.request_id in scheduled_encoder_inputs) is check_exist, (
            f"Request {request.id} presence mismatch: expected {check_exist}, "
            f"got {request.id in scheduled_encoder_inputs}"
        )
        if expected_encoder_inputs:
            scheduled_encoder_input = scheduled_encoder_inputs[request.request_id]
            assert scheduled_encoder_input == expected_encoder_inputs[i]


def test_scheduler_no_ec_connector_by_default():
    """Test scheduler doesn't have EC connector by default."""
    scheduler = create_scheduler()
    assert scheduler.ec_connector is None


@pytest.mark.parametrize("use_kv_connector", [False, True])
def test_ec_connector_text_only_request(use_kv_connector):
    """Test text-only requests don't allocate encoder cache."""
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        use_kv_connector=use_kv_connector,
        use_ec_connector=True,
        ec_role="ec_consumer",
    )

    NUM_PROMPT_TOKENS = 100

    # Create text-only request (no mm_positions)
    requests = create_requests(
        num_requests=1,
        num_tokens=NUM_PROMPT_TOKENS,
    )
    assert not requests[0].mm_features  # No MM data

    scheduler.add_request(requests[0])
    output = scheduler.schedule()

    # Should schedule
    assert len(output.scheduled_new_reqs) == 1

    # Scheduled tokens should equal prompt tokens exactly
    scheduled = output.num_scheduled_tokens[requests[0].request_id]
    assert scheduled == NUM_PROMPT_TOKENS, (
        f"Text-only should schedule {NUM_PROMPT_TOKENS}, got {scheduled}"
    )

    # Encoder cache should be empty
    _assert_right_encoder_cache_allocated(scheduler, expected_total_allocated=0)

    # ECConnector should carry no metadata
    _assert_right_ec_connector_metadata(output, mm_features_list=[])

    # Scheduled encoder input should be empty; no mm to compute
    _assert_right_encoder_inputs(output, expected_total_reqs=0)


@pytest.mark.parametrize("use_kv_connector", [False, True])
def test_ec_connector_cache_hit_external_load(use_kv_connector):
    """Test ec_consumer loads from external cache when hit.
    A normal basic operation for EPD disaggrgation"""
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        enable_prefix_caching=True,
        # kv connector should not effect test results
        use_kv_connector=use_kv_connector,
        use_ec_connector=True,
        ec_role="ec_consumer",
    )

    # Create MM request
    NUM_TOKENS = 200  # NOTE: includes mm tokens
    NUM_ENCODER_TOKENS = 100
    mm_hashes_list = [["hash_test1"]]
    mm_positions = [[PlaceholderRange(offset=0, length=NUM_ENCODER_TOKENS)]]

    request = create_requests(
        num_requests=1,
        num_tokens=NUM_TOKENS,
        mm_hashes_list=mm_hashes_list,
        mm_positions=mm_positions,
    )[0]

    # Mock cache hit - encoder cache has_exists externally
    scheduler.ec_connector.has_cache_item = Mock(return_value=True)
    scheduler.ec_connector.update_state_after_alloc = Mock(
        wraps=scheduler.ec_connector.update_state_after_alloc
    )

    scheduler.add_request(request)
    output = scheduler.schedule()
    # Should schedule prompt tokens
    scheduled_tokens = output.num_scheduled_tokens[request.request_id]
    assert scheduled_tokens == NUM_TOKENS

    # Should called update_state_after_alloc for external load
    scheduler.ec_connector.update_state_after_alloc.assert_called_with(request, 0)

    # Encoder cache should contain mm items from request
    _assert_right_encoder_cache_allocated(scheduler, requests=[request])

    # ECConnector should carry metadata of request
    _assert_right_ec_connector_metadata(output, mm_features_list=request.mm_features)

    # Scheduled encoder input should be empty; no mm to compute
    _assert_right_encoder_inputs(output, expected_total_reqs=0)


@pytest.mark.parametrize("use_kv_connector", [False, True])
def test_ec_connector_cache_miss_computes_locally(use_kv_connector):
    """Test consumer can compute encoder locally when cache miss (fallback)."""
    # encoder cache itself if it doesn't receive it from external storage

    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        enable_prefix_caching=True,
        use_kv_connector=use_kv_connector,
        use_ec_connector=True,
        ec_role="ec_consumer",
    )

    # Verify consumer role
    assert scheduler.ec_connector is not None
    assert not scheduler.ec_connector.is_producer

    # Create MM request
    request_mm_missed = create_requests(
        num_requests=1,
        num_tokens=200,  # Total (including 100 MM)
        mm_positions=[[PlaceholderRange(offset=0, length=100)]],  # 100 MM tokens
    )[0]

    # Mock cache miss - encoder cache doesn't exist externally
    scheduler.ec_connector.has_cache_item = Mock(return_value=False)

    scheduler.add_request(request_mm_missed)
    output = scheduler.schedule()

    # SCHEDULER should decide to compute encoder locally (fallback)
    assert len(output.scheduled_new_reqs) == 1

    # Should schedule full prompt tokens
    scheduled_tokens = output.num_scheduled_tokens[request_mm_missed.request_id]
    assert scheduled_tokens == 200, (
        f"Expected 200 tokens on cache miss, got {scheduled_tokens}"
    )

    # Encoder cache should contain mm items from request
    _assert_right_encoder_cache_allocated(scheduler, requests=[request_mm_missed])

    # ECConnector should carry no metadata (missed cache)
    _assert_right_ec_connector_metadata(output, mm_features_list=[])

    # Scheduled encoder input contain mm for request_mm_missed
    _assert_right_encoder_inputs(
        output,
        requests=[request_mm_missed],
        expected_encoder_inputs=[[0]],  # index 0 of the mm item
        expected_total_reqs=1,
    )

    # Then MODEL_RUNNER will execute the encoder and cache the result


@pytest.mark.parametrize("use_kv_connector", [False, True])
def test_ec_connector_with_partial_cache_hit_multi_round(use_kv_connector):
    """Test consumer with partial cache hit (local & connector) with 2 requests."""
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        enable_prefix_caching=True,
        use_kv_connector=use_kv_connector,
        use_ec_connector=True,
        ec_role="ec_consumer",
    )

    # Create MM request
    NUM_TOKENS_1 = 300  # NOTE: includes mm tokens
    NUM_ENCODER_TOKENS_1 = 50
    mm_hashes_list_1 = [["hash1_A", "hash1_B", "hash1_A", "hash1_F"]]
    mm_positions_1 = [
        [
            PlaceholderRange(offset=0, length=NUM_ENCODER_TOKENS_1),
            PlaceholderRange(offset=100, length=NUM_ENCODER_TOKENS_1),
            PlaceholderRange(offset=200, length=NUM_ENCODER_TOKENS_1),
            PlaceholderRange(offset=250, length=NUM_ENCODER_TOKENS_1),
        ]
    ]
    has_cache_item_result_map_1 = {"hash1_A": False, "hash1_B": True, "hash1_F": True}
    # Create request with 4 MM items, with 2 identical items
    request1 = create_requests(
        num_requests=1,
        num_tokens=NUM_TOKENS_1,
        mm_hashes_list=mm_hashes_list_1,
        mm_positions=mm_positions_1,
        max_tokens=1,  # For simplicity
    )[0]

    # Mock partial cache hit: 1st and 3rd missing, 2nd and 4th exist
    scheduler.ec_connector.has_cache_item = Mock(
        side_effect=lambda hash_val: has_cache_item_result_map_1[hash_val]
    )
    scheduler.ec_connector.update_state_after_alloc = Mock(
        wraps=scheduler.ec_connector.update_state_after_alloc
    )

    scheduler.add_request(request1)
    output = scheduler.schedule()

    # Should schedule all tokens
    scheduled_tokens = output.num_scheduled_tokens[request1.request_id]
    assert scheduled_tokens == NUM_TOKENS_1

    # Encoder cache should contain all mm items from request
    _assert_right_encoder_cache_allocated(scheduler, requests=[request1])

    # Should have called update_state_after_alloc for external load
    scheduler.ec_connector.update_state_after_alloc.assert_called()
    scheduler.ec_connector.update_state_after_alloc.reset_mock()

    # ECConnector should carry metadata for 2nd and 4th mm item
    _assert_right_ec_connector_metadata(
        output, mm_features_list=[request1.mm_features[1], request1.mm_features[3]]
    )

    # Should schedule ONLY 1 encoder input (index 0), no repeat for identical items
    _assert_right_encoder_inputs(
        output,
        requests=[request1],
        expected_encoder_inputs=[[0]],  # index 0 of the mm item ONLY
        expected_total_reqs=1,
    )

    # Simulate model execution 1 step
    model_output = ModelRunnerOutput(
        req_ids=[request1.request_id],
        req_id_to_index={request1.request_id: 0},
        sampled_token_ids=[[100]],
        # spec_token_ids=None,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output, model_output)

    # request1 is finished after outputting 1 token
    # Finish request
    scheduler.finish_requests(request1.request_id, RequestStatus.FINISHED_LENGTH_CAPPED)

    # Create another request with 4 MM items
    NUM_TOKENS_2 = 400
    NUM_ENCODER_TOKENS_2 = 50
    mm_hashes_list_2 = [["hash1_C", "hash1_D", "hash1_E", "hash1_A"]]
    mm_positions_2 = [
        [
            PlaceholderRange(offset=0, length=NUM_ENCODER_TOKENS_2),
            PlaceholderRange(offset=100, length=NUM_ENCODER_TOKENS_2),
            PlaceholderRange(offset=200, length=NUM_ENCODER_TOKENS_2),
            PlaceholderRange(offset=250, length=NUM_ENCODER_TOKENS_2),
        ]
    ]
    has_cache_item_result_map_2 = {
        "hash1_C": True,
        "hash1_D": False,
        "hash1_E": False,
        "hash1_A": True,
    }
    request2 = create_requests(
        num_requests=1,
        num_tokens=NUM_TOKENS_2,
        mm_hashes_list=mm_hashes_list_2,
        mm_positions=mm_positions_2,
        max_tokens=1,  # For simplicity
    )[0]

    # Mock partial cache hit: only hash1_A and hash1_C exist in connector
    scheduler.ec_connector.has_cache_item = Mock(
        side_effect=lambda hash_val: has_cache_item_result_map_2[hash_val]
    )

    scheduler.add_request(request2)
    output = scheduler.schedule()

    # Check
    # Should schedule all tokens
    scheduled_tokens = output.num_scheduled_tokens[request2.request_id]
    assert scheduled_tokens == 400

    # Encoder cache should contain all mm items from request2
    _assert_right_encoder_cache_allocated(scheduler, requests=[request2])

    # hash1_A should not be loaded from connector
    # since it's computed in last request & exist in local cache
    # Order of getting encoder cache should be: local cache -> connector-> compute
    # update_state_after_alloc is called for all paths:
    #   index 0 (hash1_C): connector hit → queued for load
    #   index 1 (hash1_D): cache miss → no-op inside connector
    #   index 2 (hash1_E): cache miss → no-op inside connector
    scheduler.ec_connector.update_state_after_alloc.assert_any_call(request2, 0)
    scheduler.ec_connector.update_state_after_alloc.assert_any_call(request2, 1)
    scheduler.ec_connector.update_state_after_alloc.assert_any_call(request2, 2)

    scheduler.ec_connector.update_state_after_alloc.reset_mock()

    # ECConnector should carry metadata for hash1_C only (index 0)
    _assert_right_ec_connector_metadata(
        output, mm_features_list=[request2.mm_features[0]]
    )

    # Should schedule 2 encoder input hash1_D and hash1_E (index 1, 2)
    _assert_right_encoder_inputs(
        output,
        requests=[request2],
        expected_encoder_inputs=[[1, 2]],
        expected_total_reqs=1,
    )


@pytest.mark.parametrize("cache_exist", ["local", "connector_only", "no_where"])
@pytest.mark.parametrize("use_kv_connector", [False, True])
def test_ec_connector_schedule_multiple_requests(cache_exist, use_kv_connector):
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_num_seqs=10,  # allow multiple requests
        max_num_batched_tokens=2048,
        enable_prefix_caching=True,
        use_kv_connector=use_kv_connector,
        use_ec_connector=True,
        ec_role="ec_consumer",
    )
    mm_hashes_list = [[f"hash_{i}"] for i in range(10)]
    mm_positions = [[PlaceholderRange(offset=i, length=100)] for i in range(10)]
    requests = create_requests(
        num_requests=10,
        num_tokens=200,
        mm_hashes_list=mm_hashes_list,
        mm_positions=mm_positions,
    )
    for request in requests:
        scheduler.add_request(request)

    # Set up to test different encoder cache existence scenario after preemption
    # Order of getting encoder cache should be: local cache -> connector-> compute
    scheduler.ec_connector.update_state_after_alloc = Mock(
        wraps=scheduler.ec_connector.update_state_after_alloc
    )

    if cache_exist == "local":
        # Allocate cache to cache manager manually to mimic
        for req in requests:
            scheduler.encoder_cache_manager.allocate(req, 0)
    else:
        # Make sure local encoder cache empty
        scheduler.encoder_cache_manager.cached = {}

    if cache_exist == "connector_only":
        # Cache exist in ec_connector
        scheduler.ec_connector.has_cache_item = Mock(return_value=True)
    elif cache_exist == "no_where":
        scheduler.ec_connector.has_cache_item = Mock(return_value=False)

    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == len(requests)
    assert output.scheduled_cached_reqs.num_reqs == 0
    assert len(output.finished_req_ids) == 0
    for req_id, num_tokens in output.num_scheduled_tokens.items():
        assert num_tokens == len(requests[int(req_id)].prompt_token_ids)

    ## Encoder-cache-specific checks:
    # mm_hashes of requests exist in cache after scheduling for all scenario
    _assert_right_encoder_cache_allocated(scheduler, requests=requests)

    if cache_exist == "connector_only":
        scheduler.ec_connector.update_state_after_alloc.assert_called_with(
            requests[-1], 0
        )

        # Concat mm_features for the 10 requests together
        mm_features_list = [feature for req in requests for feature in req.mm_features]

        # Check metadata should contain mm data for all 10 requests
        _assert_right_ec_connector_metadata(output, mm_features_list=mm_features_list)
    elif cache_exist == "local":
        # Local cache hit: items never reach update_state_after_alloc
        scheduler.ec_connector.update_state_after_alloc.assert_not_called()
        _assert_right_ec_connector_metadata(output, mm_features_list=[])
    else:
        # no_where: called from encoder_inputs_to_schedule but no-op
        # inside connector (has_cache_item returns False)
        assert cache_exist == "no_where"
        scheduler.ec_connector.update_state_after_alloc.assert_called()
        _assert_right_ec_connector_metadata(output, mm_features_list=[])

    scheduler.ec_connector.update_state_after_alloc.reset_mock()

    # Should only schedule encoder input when cache is not found anywhere
    if cache_exist == "no_where":
        _assert_right_encoder_inputs(
            output,
            requests=requests,
            expected_encoder_inputs=[[0] for _ in range(10)],
            expected_total_reqs=10,
        )
    else:
        _assert_right_encoder_inputs(output, expected_total_reqs=0)


@pytest.mark.parametrize("use_kv_connector", [False, True])
def test_ec_connector_unable_to_allocate(use_kv_connector):
    """
    Test whether scheduler with ECConnector is able to handle
    unable to allocate (run out of blocks).
    """

    # Setup Scheduler With Mock External Cache Hit.
    BLOCK_SIZE = 4
    NUM_BLOCKS = 10
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        enable_prefix_caching=True,
        use_kv_connector=use_kv_connector,
        block_size=BLOCK_SIZE,
        num_blocks=NUM_BLOCKS,
        use_ec_connector=True,
        ec_role="ec_consumer",
    )

    # Mock ec_connector load external cache behavior
    scheduler.ec_connector.has_cache_item = Mock(return_value=True)
    scheduler.ec_connector.update_state_after_alloc = Mock(
        wraps=scheduler.ec_connector.update_state_after_alloc
    )

    # Create two requests. The second request will not be able to
    # allocate slots because it will not have enough blocks.
    NUM_REQUESTS = 2
    NUM_TOKENS = (NUM_BLOCKS // 2 + 1) * BLOCK_SIZE
    MAX_TOKENS = 2
    requests = create_requests(
        num_requests=NUM_REQUESTS,
        num_tokens=NUM_TOKENS,
        mm_hashes_list=[["hash_1"], ["hash_2"]],
        mm_positions=[
            [PlaceholderRange(offset=1, length=10)] for _ in range(NUM_REQUESTS)
        ],
        max_tokens=MAX_TOKENS,
        block_size=BLOCK_SIZE,
    )
    req_ids = []
    req_to_index = {}
    for i, request in enumerate(requests):
        scheduler.add_request(request)
        req_ids.append(request.request_id)
        req_to_index[request.request_id] = i

    # Setup MODEL_RUNNER_OUTPUT to be run in _step_until_done later
    MODEL_RUNNER_OUTPUT = ModelRunnerOutput(
        req_ids=req_ids,
        req_id_to_index=req_to_index,
        sampled_token_ids=[[1000]] * len(req_ids),
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )

    # Just one request should be running.
    output = scheduler.schedule()
    scheduled_tokens = output.num_scheduled_tokens[scheduler.running[0].request_id]
    assert scheduled_tokens == NUM_TOKENS
    assert len(scheduler.running) == 1
    assert len(scheduler.waiting) == 1

    # Should have called update_state_after_alloc for external load
    scheduler.ec_connector.update_state_after_alloc.assert_called_with(
        scheduler.running[0], 0
    )
    scheduler.ec_connector.update_state_after_alloc.reset_mock()

    # All memory should be freed, with one request waiting.
    _step_until_done(scheduler, output, MODEL_RUNNER_OUTPUT)
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == NUM_BLOCKS - 1
    assert len(scheduler.running) == 0
    assert len(scheduler.waiting) == 1

    # Just one request should be running.
    output = scheduler.schedule()
    scheduled_tokens = output.num_scheduled_tokens[scheduler.running[0].request_id]
    assert scheduled_tokens == NUM_TOKENS
    assert len(scheduler.running) == 1
    assert len(scheduler.waiting) == 0

    # update_state_after_alloc should be called for loading external cache
    scheduler.ec_connector.update_state_after_alloc.assert_called_with(
        scheduler.running[0], 0
    )
    scheduler.ec_connector.update_state_after_alloc.reset_mock()

    # All memory should be freed, with no requests waiting / running.
    _step_until_done(scheduler, output, MODEL_RUNNER_OUTPUT)
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == NUM_BLOCKS - 1
    assert len(scheduler.running) == 0
    assert len(scheduler.waiting) == 0


@pytest.mark.parametrize("cache_exist", ["local", "connector_only", "no_where"])
@pytest.mark.parametrize("use_kv_connector", [False, True])
def test_priority_scheduling_ec_connector_preemption_and_resumption(
    cache_exist, use_kv_connector
):
    """Test that priority scheduling preempts lower priority requests
    when out of KV cache space."""
    # Create scheduler with very limited memory to force preemption
    scheduler = create_scheduler_with_priority(
        model="llava-hf/llava-1.5-7b-hf",
        enable_prefix_caching=True,
        max_num_seqs=2,  # allow multiple requests
        # kv connector should not effect test results
        use_kv_connector=use_kv_connector,
        num_blocks=15,  # can hold 244 tokens with 14 blocks (first block is null)
        block_size=16,  # standard block size
        use_ec_connector=True,
        ec_role="ec_consumer",
    )

    # Mock cache hit: Both cache exist in connector (at E->PD initially)
    scheduler.ec_connector.has_cache_item = Mock(return_value=True)
    scheduler.ec_connector.update_state_after_alloc = Mock(
        wraps=scheduler.ec_connector.update_state_after_alloc
    )

    # Create a request and schedule it (and to be preempted)
    request_low = create_requests_with_priority(
        num_requests=1,
        priorities=[1],
        arrival_times=[0.0],
        num_tokens=94,
        mm_hashes_list=[["hash_low"]],
        # NOTE: this test only preempt the last block.
        # Setting mm_position at the last block can force to recompute encoding
        mm_positions=[[PlaceholderRange(offset=82, length=10)]],
        starting_idx=0,
    )[0]
    scheduler.add_request(request_low)
    # 1st schedule
    output = scheduler.schedule()

    assert len(output.scheduled_new_reqs) == 1
    scheduled_tokens = output.num_scheduled_tokens[request_low.request_id]
    assert scheduled_tokens == 94
    assert len(scheduler.waiting) == 0
    assert len(scheduler.running) == 1

    ## Encoder-cache-specific checks:
    # Encoder cache should contain mm items from request
    _assert_right_encoder_cache_allocated(scheduler, requests=[request_low])

    # Verify update_state_after_alloc called (external load)
    scheduler.ec_connector.update_state_after_alloc.assert_called_with(request_low, 0)
    scheduler.ec_connector.update_state_after_alloc.reset_mock()

    # ECConnector should carry metadata of request
    _assert_right_ec_connector_metadata(
        output, mm_features_list=request_low.mm_features
    )

    # Scheduled encoder input should be empty; no mm to compute
    _assert_right_encoder_inputs(output, expected_total_reqs=0)

    # Simulate model execution - 1st decode
    model_output = ModelRunnerOutput(
        req_ids=[request_low.request_id],
        req_id_to_index={request_low.request_id: 0},
        sampled_token_ids=[[100]],
        # spec_token_ids=None,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output, model_output)

    # Create a high priority request and schedule it
    request_high = create_requests_with_priority(
        num_requests=1,
        priorities=[0],
        arrival_times=[1.0],
        num_tokens=128,
        mm_hashes_list=[["hash_high"]],
        mm_positions=[[PlaceholderRange(offset=1, length=10)]],
        max_tokens=2,
        starting_idx=1,
    )[0]
    scheduler.add_request(request_high)
    # 2nd schedule
    output = scheduler.schedule()

    # KV cache should be full at this point
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == 0
    assert len(output.scheduled_new_reqs) == 1
    assert output.scheduled_cached_reqs.num_reqs == 1
    assert len(scheduler.waiting) == 0
    assert len(scheduler.running) == 2

    ## Encoder-cache-specific checks:
    # Encoder cache should contain mm items from request
    _assert_right_encoder_cache_allocated(scheduler, requests=[request_high])

    # Verify update_state_after_alloc called (external load)
    scheduler.ec_connector.update_state_after_alloc.assert_called_with(request_high, 0)
    scheduler.ec_connector.update_state_after_alloc.reset_mock()

    # ECConnector should carry metadata of request
    _assert_right_ec_connector_metadata(
        output, mm_features_list=request_high.mm_features
    )

    # Scheduled encoder input should be empty; no mm to compute
    _assert_right_encoder_inputs(output, expected_total_reqs=0)

    # Simulate model execution - 2nd decode
    requests = [request_low, request_high]
    model_output = ModelRunnerOutput(
        req_ids=[req.request_id for req in requests],
        req_id_to_index={req.request_id: i for i, req in enumerate(requests)},
        sampled_token_ids=[[100] for _ in requests],
        # spec_token_ids=None,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output, model_output)

    # 3rd schedule - - this should trigger preemption
    # req_low needs 96 tokens = 6 blocks
    # req_high needs 129 tokens = 9 blocks
    # so doesn't fit in 14 blocks.
    output = scheduler.schedule()

    # Should have preempted req_low
    assert len(output.scheduled_new_reqs) == 0
    assert output.scheduled_cached_reqs.num_reqs == 1
    assert output.scheduled_cached_reqs.req_ids[0] == request_high.request_id
    assert scheduler.requests[request_low.request_id].status == RequestStatus.PREEMPTED
    assert len(scheduler.waiting) == 1
    assert len(scheduler.running) == 1

    ## Encoder-cache-specific checks:
    # request_high is in decode phase now
    # ECConnector should carry no metadata
    _assert_right_ec_connector_metadata(output, mm_features_list=[])

    # Scheduled encoder input should be empty; no mm to compute
    _assert_right_encoder_inputs(output, expected_total_reqs=0)

    # Simulate model execution - 3rd decode, after req_low was preempted
    requests = [request_low, request_high]
    model_output = ModelRunnerOutput(
        req_ids=[req.request_id for req in requests],
        req_id_to_index={req.request_id: i for i, req in enumerate(requests)},
        sampled_token_ids=[[100], [100, 200]],
        # spec_token_ids=None,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    # Finish the requests to make room for the preempted requests to resume
    # req_high is finished after outputting 2 tokens
    scheduler.update_from_output(output, model_output)
    scheduler.finish_requests(
        request_high.request_id, RequestStatus.FINISHED_LENGTH_CAPPED
    )

    # Set up to test different encoder cache existence scenario after preemption
    # Order of getting encoder cache should be: local cache -> connector-> compute
    # By default, the cache should still exist in local in this test case
    if cache_exist != "local":
        # Make local encoder cache empty
        scheduler.encoder_cache_manager.cached = {}

    if cache_exist == "connector_only":
        # Cache exist in ec_connector
        scheduler.ec_connector.has_cache_item = Mock(return_value=True)
    elif cache_exist == "no_where":
        scheduler.ec_connector.has_cache_item = Mock(return_value=False)

    # 4th Schedule - this should trigger req_low resumption from waiting
    output = scheduler.schedule()
    scheduled_cached_reqs = output.scheduled_cached_reqs

    assert len(output.scheduled_new_reqs) == 0
    assert scheduled_cached_reqs.num_reqs == 1
    assert len(scheduler.waiting) == 0
    assert len(scheduler.running) == 1

    # Preempted request resumed in scheduled_cached_reqs
    assert len(scheduled_cached_reqs.resumed_req_ids) == 1
    assert len(scheduled_cached_reqs.all_token_ids) == 1
    assert scheduled_cached_reqs.req_ids[0] == request_low.request_id
    assert request_low.request_id in scheduled_cached_reqs.resumed_req_ids
    assert request_low.request_id in scheduled_cached_reqs.all_token_ids
    ## Resumed tokens include 94 prompt tokens and 2 decoded tokens
    assert len(scheduled_cached_reqs.all_token_ids[request_low.request_id]) == 96
    assert scheduled_cached_reqs.all_token_ids[request_low.request_id][95] == 100
    assert scheduler.running[0].request_id == request_low.request_id
    assert request_high.request_id in output.finished_req_ids

    ## Encoder-cache-specific checks:
    # mm_hash of request_low exists in cache after scheduling for all scenario
    _assert_right_encoder_cache_allocated(scheduler, requests=[request_low])

    if cache_exist == "connector_only":
        scheduler.ec_connector.update_state_after_alloc.assert_called_with(
            request_low, 0
        )
        _assert_right_ec_connector_metadata(
            output, mm_features_list=request_low.mm_features
        )
    elif cache_exist == "local":
        scheduler.ec_connector.update_state_after_alloc.assert_not_called()
        _assert_right_ec_connector_metadata(output, mm_features_list=[])
    else:
        assert cache_exist == "no_where"
        scheduler.ec_connector.update_state_after_alloc.assert_called_with(
            request_low, 0
        )
        _assert_right_ec_connector_metadata(output, mm_features_list=[])

    scheduler.ec_connector.update_state_after_alloc.reset_mock()

    # Should only schedule encoder input when cache is not found anywhere
    if cache_exist == "no_where":
        _assert_right_encoder_inputs(
            output,
            requests=[request_low],
            expected_encoder_inputs=[[0]],
            expected_total_reqs=1,
        )
    else:
        _assert_right_encoder_inputs(output, expected_total_reqs=0)


@pytest.mark.parametrize("use_kv_connector", [False, True])
def test_ec_connector_allocate_encoder_tokens_with_external_load(use_kv_connector):
    """
    Scenario:
      - Encoder cache size: 32
      - Request A: 1 feature (12 tokens) → NOT cached remotely.
      - Request B: 3 features (3 x 10 tokens) → ALL cached remotely.

    Steps:
      1. Schedule Request A (locally uses 12 tokens).
      2. Schedule Request B (remote cache) - only schedule 1st and 2nd
      3. Free A's cache, then schedule B again (continuation) - schedule 3rd image
    """
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_num_batched_tokens=1024,
        enable_prefix_caching=True,
        use_kv_connector=use_kv_connector,
        block_size=16,
        num_blocks=11,  # Can hold 160 tokens (first block is null)
        use_ec_connector=True,
        ec_role="ec_consumer",
    )

    # Limit the number of available slots of EncoderCacheManager
    scheduler.encoder_cache_manager = EncoderCacheManager(cache_size=32)

    # Create MM request1
    NUM_TOKENS_1 = 50  # NOTE: includes mm tokens
    NUM_ENCODER_TOKENS_1 = 12
    mm_hashes_list_1 = [["hash1_1"]]
    mm_positions_1 = [[PlaceholderRange(offset=0, length=NUM_ENCODER_TOKENS_1)]]

    request1 = create_requests(
        num_requests=1,
        num_tokens=NUM_TOKENS_1,
        mm_hashes_list=mm_hashes_list_1,
        mm_positions=mm_positions_1,
        max_tokens=1,  # For simplicity
        req_ids=["req1"],
    )[0]

    # Create MM request1 with 3 MM items
    NUM_TOKENS_2 = 40
    NUM_ENCODER_TOKENS_2 = 10
    mm_hashes_list_2 = [["hash2_1", "hash2_2", "hash2_3"]]
    mm_positions_2 = [
        [
            PlaceholderRange(offset=0, length=NUM_ENCODER_TOKENS_2),
            PlaceholderRange(offset=12, length=NUM_ENCODER_TOKENS_2),
            PlaceholderRange(offset=24, length=NUM_ENCODER_TOKENS_2),
        ]
    ]

    request2 = create_requests(
        num_requests=1,
        num_tokens=NUM_TOKENS_2,
        mm_hashes_list=mm_hashes_list_2,
        mm_positions=mm_positions_2,
        max_tokens=10,
        req_ids=["req2"],
    )[0]

    # Mock cache hit: MM of request1 NOT cached remotely, request2 cached remotely
    scheduler.ec_connector.has_cache_item = Mock(
        side_effect=lambda hash_value: hash_value in mm_hashes_list_2[0]
    )
    scheduler.ec_connector.update_state_after_alloc = Mock(
        wraps=scheduler.ec_connector.update_state_after_alloc
    )

    scheduler.add_request(request1)
    scheduler.add_request(request2)
    output = scheduler.schedule()

    # Now, since encoder cache manager can only store 32 tokens
    # It should allocated mm item hash1_1, hash2_1 and hash2_2
    scheduled_tokens = output.num_scheduled_tokens[request1.request_id]
    assert scheduled_tokens == NUM_TOKENS_1
    assert scheduler.get_num_unfinished_requests() == 2

    # Encoder cache should contain mm item from request1
    _assert_right_encoder_cache_allocated(
        scheduler, hashes_to_check=["hash1_1", "hash2_1", "hash2_2"]
    )

    # request2's 2nd mm item is the last call of update_state_after_alloc
    scheduler.ec_connector.update_state_after_alloc.assert_called_with(request2, 1)
    scheduler.ec_connector.update_state_after_alloc.reset_mock()

    # ECConnector should carry metadata of hash2_1 and hash2_2 ONLY
    _assert_right_ec_connector_metadata(
        output, mm_features_list=[request2.mm_features[0], request2.mm_features[1]]
    )

    # Should schedule ONLY 1 encoder input
    _assert_right_encoder_inputs(
        output,
        requests=[request1],
        expected_encoder_inputs=[[0]],  # index 0 of the mm item of request1
        expected_total_reqs=1,
    )

    # Simulate model execution 1 step
    model_output = ModelRunnerOutput(
        req_ids=[request1.request_id, request2.request_id],
        req_id_to_index={request1.request_id: 0, request2.request_id: 1},
        sampled_token_ids=[[100], [121]],
        # spec_token_ids=None,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output, model_output)

    # request1 is finished after outputting 1 token
    # Finish request
    scheduler.finish_requests(request1.request_id, RequestStatus.FINISHED_LENGTH_CAPPED)
    assert scheduler.get_num_unfinished_requests() == 1

    # Schedule again; Now request1's encoder cache should be freed
    # -> hash2_3 can be scheduled and allocated
    output = scheduler.schedule()

    # Check
    # Should schedule all tokens
    scheduled_tokens = output.num_scheduled_tokens[request2.request_id]
    print(f"Hero: scheduled_tokens for req2: {scheduled_tokens}")
    print(f"hero: num_scheduled_tokens 2: {output.num_scheduled_tokens}")

    # Encoder cache should contain all mm items from request2
    _assert_right_encoder_cache_allocated(scheduler, requests=[request2])

    # request2's 3rd mm item is the ONLY call of update_state_after_alloc
    scheduler.ec_connector.update_state_after_alloc.assert_called_with(request2, 2)
    scheduler.ec_connector.update_state_after_alloc.assert_called_once()

    scheduler.ec_connector.update_state_after_alloc.reset_mock()

    # ECConnector should carry metadata for hash2_3 ONLY
    _assert_right_ec_connector_metadata(
        output, mm_features_list=[request2.mm_features[2]]
    )

    # Should schedule no encoder input
    _assert_right_encoder_inputs(
        output,
        expected_total_reqs=0,
    )


# ==============================================================================
# EPD (Encoder-Prefill-Decode) Encoder-cache-specific tests end
# ==============================================================================


def test_prepend_skipped_requests_order():
    scheduler = create_scheduler(max_num_seqs=1, use_kv_connector=True)
    requests = create_requests(num_requests=4)
    for request in requests:
        scheduler.add_request(request)

    # 4 requests waiting, capture their order
    expected_waiting_reqs = list(scheduler.waiting)

    # simulate first 2 waiting requests are waiting for remote KVs
    for req in expected_waiting_reqs[:2]:
        req.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    scheduler.waiting.remove_requests(expected_waiting_reqs[:2])
    for req in expected_waiting_reqs[:2]:
        scheduler.skipped_waiting.add_request(req)

    # schedule step
    # expect the first 2 waiting to be skipped, the third running,
    # and the fourth waiting
    scheduler.schedule()

    # pop the third request which is expected to be running
    expected_waiting_reqs.pop(2)

    # verify waiting order is preserved
    waiting_reqs = list(scheduler.skipped_waiting) + list(scheduler.waiting)
    assert waiting_reqs == expected_waiting_reqs


def test_remote_kv_promotion_keeps_fcfs_with_grammar_prefix():
    scheduler = create_scheduler(max_num_seqs=1)
    scheduler.connector = Mock()
    scheduler.connector.get_num_new_matched_tokens.return_value = (0, False)

    requests = create_requests(num_requests=4)
    for request in requests:
        scheduler.add_request(request)

    req_grammar_1, req_grammar_2, req_remote, req_tail = list(scheduler.waiting)

    # simulate two structured-output grammar requests at the waiting head
    # that become ready now.
    req_grammar_1.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
    req_grammar_1.structured_output_request = Mock(grammar=object())
    req_grammar_2.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
    req_grammar_2.structured_output_request = Mock(grammar=object())

    # simulate a remote-KV request that is ready to be promoted now.
    req_remote.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    scheduler.waiting.remove_requests([req_grammar_1, req_grammar_2, req_remote])
    scheduler.skipped_waiting.add_request(req_grammar_1)
    scheduler.skipped_waiting.add_request(req_grammar_2)
    scheduler.skipped_waiting.add_request(req_remote)
    scheduler.finished_recving_kv_req_ids.add(req_remote.request_id)
    scheduler._update_waiting_for_remote_kv = Mock()

    output = scheduler.schedule()

    assert output.scheduled_new_reqs
    assert output.scheduled_new_reqs[0].req_id == req_grammar_1.request_id
    waiting_req_ids = [
        req.request_id
        for req in list(scheduler.skipped_waiting) + list(scheduler.waiting)
    ]
    assert waiting_req_ids == [
        req_grammar_2.request_id,
        req_remote.request_id,
        req_tail.request_id,
    ]


def test_fcfs_mixed_skipped_waiting_types_keep_order():
    scheduler = create_scheduler(max_num_batched_tokens=20)
    scheduler._update_waiting_for_remote_kv = Mock()

    mk_req = lambda req_id, num_tokens=1: create_requests(  # noqa: E731
        num_requests=1, num_tokens=num_tokens, req_ids=[req_id]
    )[0]
    req_grammar, req_remote, req_stream = (
        mk_req("grammar"),
        mk_req("remote"),
        mk_req("stream"),
    )
    req_regular, req_tail = mk_req("regular", 20), mk_req("tail")
    req_grammar.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
    req_grammar.structured_output_request = Mock(grammar=None)
    req_remote.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    req_stream.status = RequestStatus.WAITING_FOR_STREAMING_REQ

    for req in (req_grammar, req_remote, req_stream, req_regular, req_tail):
        scheduler.add_request(req)
    scheduler.schedule()
    assert list(scheduler.skipped_waiting) == [req_grammar, req_remote, req_stream]

    scheduler.finish_requests(req_regular.request_id, RequestStatus.FINISHED_ABORTED)
    assert not scheduler.running

    req_grammar.structured_output_request = Mock(grammar=object())
    scheduler.finished_recving_kv_req_ids.add(req_remote.request_id)
    req_stream.status = RequestStatus.WAITING

    second_output = scheduler.schedule()
    expected_order = [
        req_grammar.request_id,
        req_remote.request_id,
        req_stream.request_id,
        req_tail.request_id,
    ]
    assert [req.req_id for req in second_output.scheduled_new_reqs] == expected_order
    assert [req.request_id for req in scheduler.running] == expected_order
    scheduler._update_waiting_for_remote_kv.assert_called_once_with(req_remote)


def test_abort_request_waiting_for_remote_kvs():
    scheduler = create_scheduler(use_kv_connector=True)

    # add a single request
    request = create_requests(num_requests=1)[0]
    scheduler.add_request(request)

    # set request to waiting for remote KVs, and abort it
    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    scheduler.finish_requests((request.request_id,), RequestStatus.FINISHED_ABORTED)
    assert request.status == RequestStatus.FINISHED_ABORTED

    # verify request is not deleted
    assert request.request_id in scheduler.requests

    # finish recving request
    scheduler_output = scheduler.schedule()
    model_runner_output = ModelRunnerOutput(
        req_ids=[],
        req_id_to_index={},
        kv_connector_output=KVConnectorOutput(finished_recving={request.request_id}),
    )
    scheduler.update_from_output(scheduler_output, model_runner_output)

    # assert request is deleted
    assert request.request_id not in scheduler.requests
    assert not scheduler.finished_recving_kv_req_ids


def test_abort_request_finished_recving():
    scheduler = create_scheduler(use_kv_connector=True)

    # add a single request
    request = create_requests(num_requests=1)[0]
    scheduler.add_request(request)

    # set request to waiting for remote KVs, finished but not yet updated
    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    scheduler.finished_recving_kv_req_ids.add(request.request_id)

    # abort request
    scheduler.finish_requests((request.request_id,), RequestStatus.FINISHED_ABORTED)
    assert request.status == RequestStatus.FINISHED_ABORTED

    # verify request is deleted
    assert request.request_id not in scheduler.requests
    assert not scheduler.finished_recving_kv_req_ids


def test_delayed_kv_connector_free_keeps_scheduler_active():
    scheduler = create_scheduler(use_kv_connector=True)
    queued_request, request = create_requests(
        num_requests=2, req_ids=["queued", "finished"]
    )
    scheduler.add_request(queued_request)

    assert not scheduler.has_finished_requests()

    request.status = RequestStatus.FINISHED_STOPPED
    scheduler.requests[request.request_id] = request
    scheduler.finished_req_ids = set()

    assert scheduler.has_finished_requests()
    assert scheduler.has_requests()

    scheduler_output = SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={},
        total_num_scheduled_tokens=0,
        scheduled_encoder_inputs={},
        scheduled_spec_decode_tokens={},
        num_common_prefix_blocks=[],
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )
    model_runner_output = ModelRunnerOutput(
        req_ids=[],
        req_id_to_index={},
        kv_connector_output=KVConnectorOutput(finished_sending={request.request_id}),
    )

    scheduler.update_from_output(scheduler_output, model_runner_output)

    assert request.request_id not in scheduler.requests
    assert not scheduler.has_finished_requests()


# ==============================================================================
# Variable-length encoder cross-attention block allocation tests
# ==============================================================================


def _create_encoder_decoder_scheduler(
    block_size: int = 16,
    num_blocks: int = 10000,
    max_num_batched_tokens: int = 8192,
    max_num_seqs: int = 16,
) -> Scheduler:
    """Create a scheduler configured for encoder-decoder cross-attention
    block allocation testing.

    Constructs a scheduler with both FullAttentionSpec (self-attention) and
    CrossAttentionSpec (cross-attention) KV cache groups, then patches it
    to behave as an encoder-decoder model.
    """
    from vllm.v1.core.encoder_cache_manager import EncoderDecoderCacheManager
    from vllm.v1.kv_cache_interface import CrossAttentionSpec

    model_config = ModelConfig(
        model="facebook/opt-125m",
        trust_remote_code=True,
        dtype="float16",
        seed=42,
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=max_num_batched_tokens,
        # is_encoder_decoder disables chunked prefill and prefix caching
        is_encoder_decoder=True,
    )
    cache_config = CacheConfig(
        block_size=block_size,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=False,
    )
    cache_config.num_gpu_blocks = num_blocks

    vllm_config = VllmConfig(
        scheduler_config=scheduler_config,
        model_config=model_config,
        cache_config=cache_config,
    )

    # KV cache config with both self-attention and cross-attention groups,
    # mirroring an encoder-decoder model like Whisper.
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["self_attn_layer"],
                FullAttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            KVCacheGroupSpec(
                ["cross_attn_layer"],
                CrossAttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
        ],
    )

    # Construct the scheduler. Since opt-125m is not truly encoder-decoder,
    # the __init__ won't set up encoder-decoder internals. We patch them
    # after construction.
    scheduler = Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=block_size,
        hash_block_size=block_size,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )

    # Patch to enable encoder-decoder behavior in the scheduling loop.
    scheduler.is_encoder_decoder = True
    scheduler.max_num_encoder_input_tokens = max_num_batched_tokens
    scheduler.encoder_cache_manager = EncoderDecoderCacheManager(
        cache_size=max_num_batched_tokens
    )

    return scheduler


def _get_num_cross_attn_blocks(scheduler: Scheduler, request_id: str) -> int:
    """Get the number of cross-attention blocks allocated for a request."""
    from vllm.v1.core.single_type_kv_cache_manager import CrossAttentionManager

    coordinator = scheduler.kv_cache_manager.coordinator
    for manager in coordinator.single_type_managers:
        if isinstance(manager, CrossAttentionManager):
            blocks = manager.req_to_blocks.get(request_id, [])
            return len(blocks)
    raise AssertionError("No CrossAttentionManager found in coordinator")


def test_variable_length_cross_attn_block_allocation():
    """Test that cross-attention blocks are allocated per-request based on
    actual encoder input length, not a fixed maximum.

    Fixed max-encoder-length allocation would assign
    `ceil(max_encoder_tokens / block_size)` blocks to
    every request whereas with dynamic allocation, exactly
    `ceil(actual_encoder_tokens / block_size)` blocks are assigned
    to each request.
    """
    block_size = 16
    scheduler = _create_encoder_decoder_scheduler(block_size=block_size)

    # Create requests with distinctly different encoder input lengths,
    # simulating variable-length audio inputs to a model like Whisper.
    encoder_lengths = [500, 1000, 200]
    num_prompt_tokens = 100  # Decoder prompt tokens

    requests = []
    for i, enc_len in enumerate(encoder_lengths):
        req = create_requests(
            num_requests=1,
            num_tokens=num_prompt_tokens,
            mm_hashes_list=[[f"enc_hash_{i}"]],
            mm_positions=[[PlaceholderRange(offset=0, length=enc_len)]],
            req_ids=[f"req_{i}"],
        )[0]
        requests.append(req)

    # Add and schedule all requests.
    for req in requests:
        scheduler.add_request(req)

    output = scheduler.schedule()

    # All requests should be scheduled.
    assert len(output.scheduled_new_reqs) == len(requests)

    # Verify cross-attention blocks per request match the actual encoder length.
    from math import ceil

    for req, enc_len in zip(requests, encoder_lengths):
        expected_blocks = ceil(enc_len / block_size)
        actual_blocks = _get_num_cross_attn_blocks(scheduler, req.request_id)

        assert actual_blocks == expected_blocks, (
            f"Request {req.request_id} with {enc_len} encoder tokens: "
            f"expected {expected_blocks} cross-attn blocks, "
            f"got {actual_blocks}"
        )

    # Verify that different encoder lengths produce different block counts,
    # confirming variable-length (not fixed-max) allocation.
    block_counts = [
        _get_num_cross_attn_blocks(scheduler, req.request_id) for req in requests
    ]
    assert len(set(block_counts)) > 1, (
        "All requests have the same number of cross-attn blocks, "
        "suggesting static max-based allocation instead of per-request"
    )


def test_cross_attn_blocks_not_over_allocated():
    """Test that cross-attention blocks are not over-allocated compared to
    what each request actually needs."""
    from math import ceil

    block_size = 16
    max_encoder_tokens = 1500  # e.g., Whisper's max mel-spectrogram length
    scheduler = _create_encoder_decoder_scheduler(block_size=block_size)

    # Request with a small encoder input (much less than the max).
    small_enc_len = 200
    request = create_requests(
        num_requests=1,
        num_tokens=100,
        mm_hashes_list=[["enc_small"]],
        mm_positions=[[PlaceholderRange(offset=0, length=small_enc_len)]],
        req_ids=["req_small"],
    )[0]

    scheduler.add_request(request)
    output = scheduler.schedule()

    assert len(output.scheduled_new_reqs) == 1

    actual_blocks = _get_num_cross_attn_blocks(scheduler, request.request_id)
    expected_blocks = ceil(small_enc_len / block_size)
    max_blocks = ceil(max_encoder_tokens / block_size)

    # Blocks should match the actual encoder length.
    assert actual_blocks == expected_blocks, (
        f"Expected {expected_blocks} blocks for {small_enc_len} encoder tokens, "
        f"got {actual_blocks}"
    )

    # Blocks should be strictly less than what max-based allocation would give.
    assert actual_blocks < max_blocks, (
        f"Cross-attn blocks ({actual_blocks}) should be less than max "
        f"({max_blocks}), indicating no over-allocation"
    )


def test_cross_attn_blocks_not_under_allocated():
    """Test that cross-attention blocks are sufficient for each request's
    actual encoder input length. Every encoder token must have a slot.

    Tests various edge cases including exact block boundaries, off-by-one,
    and the minimum/maximum encoder input sizes.
    """
    from math import ceil

    block_size = 16

    # Test various encoder lengths including edge cases around block boundaries.
    test_cases = [
        1,  # Minimum: single encoder token
        block_size - 1,  # Just under one full block
        block_size,  # Exactly one full block
        block_size + 1,  # Just over one block (needs 2 blocks)
        block_size * 10,  # Exact multiple of block size
        block_size * 10 + 1,  # One over exact multiple
        1500,  # Whisper's typical max
    ]

    for enc_len in test_cases:
        scheduler = _create_encoder_decoder_scheduler(block_size=block_size)

        request = create_requests(
            num_requests=1,
            num_tokens=100,
            mm_hashes_list=[[f"enc_{enc_len}"]],
            mm_positions=[[PlaceholderRange(offset=0, length=enc_len)]],
            req_ids=[f"req_{enc_len}"],
        )[0]

        scheduler.add_request(request)
        output = scheduler.schedule()

        assert len(output.scheduled_new_reqs) == 1

        actual_blocks = _get_num_cross_attn_blocks(scheduler, request.request_id)
        expected_blocks = ceil(enc_len / block_size)

        # Number of blocks must be exactly ceil(enc_len / block_size).
        assert actual_blocks == expected_blocks, (
            f"Encoder length {enc_len}: expected {expected_blocks} blocks, "
            f"got {actual_blocks}"
        )

        # Total available slots must be >= encoder tokens (no under-allocation).
        total_slots = actual_blocks * block_size
        assert total_slots >= enc_len, (
            f"Encoder length {enc_len}: total slots {total_slots} < "
            f"needed {enc_len} (under-allocation)"
        )


def test_cross_attn_zero_blocks_without_encoder_inputs():
    """Test that requests without encoder inputs get zero cross-attention
    blocks, even when the scheduler is configured for encoder-decoder."""
    block_size = 16
    scheduler = _create_encoder_decoder_scheduler(block_size=block_size)

    # Create a text-only request (no mm_features).
    request = create_requests(
        num_requests=1,
        num_tokens=100,
        req_ids=["req_text_only"],
    )[0]

    # Text-only request has no encoder inputs.
    assert not request.has_encoder_inputs

    scheduler.add_request(request)
    output = scheduler.schedule()

    assert len(output.scheduled_new_reqs) == 1

    # No cross-attention blocks should be allocated.
    actual_blocks = _get_num_cross_attn_blocks(scheduler, request.request_id)
    assert actual_blocks == 0, (
        f"Text-only request should have 0 cross-attn blocks, got {actual_blocks}"
    )


def test_eagle3_mm_encoder_cache_with_shift():
    """Test EAGLE3 encoder scheduling accounts for shift_computed_tokens.

    Regression test for issue #32469: When EAGLE3 is enabled with
    disable_chunked_mm_input=True, ensure encoder inputs are scheduled
    when tokens overlap the MM range, properly accounting for
    shift_computed_tokens in the boundary calculation.

    Without the fix, the scheduler would fail to schedule encoder inputs
    at the boundary, causing "Encoder cache miss" errors.
    """
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_num_batched_tokens=1024,
        disable_chunked_mm_input=True,
        max_model_len=2048,
        num_speculative_tokens=4,  # This enables EAGLE with shift=1
    )

    mm_start_pos = 100
    mm_length = 576

    mm_positions = [
        [PlaceholderRange(offset=mm_start_pos, length=mm_length)],
    ]

    requests = create_requests(
        num_requests=1,
        num_tokens=mm_start_pos + mm_length + 100,
        mm_positions=mm_positions,
    )

    # Start with some tokens already computed to simulate decoding
    request = requests[0]
    request.num_computed_tokens = 0

    scheduler.add_request(request)
    output = scheduler.schedule()

    assert output is not None
    shift_computed_tokens = 1
    req_id = request.request_id

    assert req_id in output.num_scheduled_tokens
    num_scheduled = output.num_scheduled_tokens[req_id]

    mm_feature = request.mm_features[0]
    start_pos = mm_feature.mm_position.offset
    tokens_end = request.num_computed_tokens + num_scheduled
    scheduled_end_with_shift = tokens_end + shift_computed_tokens

    # Assert that we scheduled into the MM range (test setup verification)
    assert scheduled_end_with_shift > start_pos, (
        f"Test setup error: expected to schedule into MM range. "
        f"scheduled_end_with_shift={scheduled_end_with_shift}, "
        f"start_pos={start_pos}"
    )

    # The key assertion: when scheduled tokens overlap MM range
    # (accounting for EAGLE's shift), encoder MUST be scheduled.
    # Without the fix, this would fail at the boundary case.
    assert req_id in output.scheduled_encoder_inputs, (
        f"Encoder input missing: scheduled {num_scheduled} tokens "
        f"(computed={request.num_computed_tokens}, end={tokens_end}, "
        f"shifted_end={scheduled_end_with_shift}) overlapping MM at "
        f"{start_pos}. The fix must schedule encoder inputs."
    )


def test_kv_connector_honors_skip_reading_prefix_cache():
    """A request that must score every prompt row takes no external hit."""
    BLOCK_SIZE = 16
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        use_kv_connector=mock_kv(matched_tokens=BLOCK_SIZE * 2, is_async=False),
        block_size=BLOCK_SIZE,
    )
    plain, scoring = create_requests(num_requests=2, num_tokens=BLOCK_SIZE * 4)
    scoring.sampling_params.prompt_logprobs = 1
    scoring.skip_reading_prefix_cache = True
    scheduler.add_request(plain)
    scheduler.add_request(scoring)

    output = scheduler.schedule()
    assert output.num_scheduled_tokens[plain.request_id] == BLOCK_SIZE * 2
    assert output.num_scheduled_tokens[scoring.request_id] == BLOCK_SIZE * 4


def _skip_drafts_per_step(
    num_requests: int, num_tokens: int, max_tokens: int, num_steps: int = 2
) -> list[bool]:
    """SchedulerOutput.skip_drafts for each step, with 64-token chunks."""
    scheduler = create_scheduler(num_speculative_tokens=2, max_num_batched_tokens=64)
    # As for a drafter on the V2 model runner (the ngram config reserves no
    # lookahead slots, which disables the check).
    scheduler.can_skip_drafts = True
    for request in create_requests(num_requests, num_tokens, max_tokens=max_tokens):
        scheduler.add_request(request)
    skip_drafts = []
    for _ in range(num_steps):
        output = scheduler.schedule()
        skip_drafts.append(output.skip_drafts)
        req_ids = list(output.num_scheduled_tokens)
        requests = [scheduler.requests[req_id] for req_id in req_ids]
        model_runner_output = ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={req_id: i for i, req_id in enumerate(req_ids)},
            sampled_token_ids=[
                [] if r.num_computed_tokens < r.num_tokens else [100] for r in requests
            ],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        )
        scheduler.update_from_output(output, model_runner_output)
    return skip_drafts


def test_skip_drafts_only_when_no_request_can_use_them():
    # A non-final chunk drafts nothing; a final chunk that samples the last of
    # max_tokens finishes the request.
    assert _skip_drafts_per_step(1, num_tokens=100, max_tokens=1) == [True, True]
    # The final chunk's drafts are verified by the next decode step.
    assert _skip_drafts_per_step(1, num_tokens=100, max_tokens=2) == [True, False]
    # One request finishes its prompt next to the other's non-final chunk.
    assert _skip_drafts_per_step(2, num_tokens=40, max_tokens=2, num_steps=1) == [False]


def test_drafts_unused_with_async_placeholders():
    """The predicate must assume that all in-flight drafts are rejected."""
    scheduler = create_scheduler(num_speculative_tokens=2)
    (request,) = create_requests(num_requests=1, num_tokens=16, max_tokens=3)

    # Non-final prefill chunk: no sample, drafts unusable.
    assert scheduler._drafts_unused(request, 0, 8)
    # Final prefill chunk with max_tokens=3: drafts usable.
    assert not scheduler._drafts_unused(request, 0, 16)

    # Sync decode: 2 of 3 output tokens verified; this step must finish.
    request.append_output_token_ids(100)
    request.append_output_token_ids(101)
    assert scheduler._drafts_unused(request, 17, 1)
    # Only 1 verified output: this step may or may not finish.
    (request,) = create_requests(num_requests=1, num_tokens=16, max_tokens=3)
    request.append_output_token_ids(100)
    assert not scheduler._drafts_unused(request, 16, 1)

    # Async decode, 1 verified output and one in-flight step (1 sample +
    # 1 draft placeholder): worst case still reaches 3 = max_tokens.
    request.num_output_placeholders = 2
    assert scheduler._drafts_unused(request, 18, 3)
    # 0 verified outputs: worst case gives only 2 tokens, not guaranteed.
    (request,) = create_requests(num_requests=1, num_tokens=16, max_tokens=3)
    request.num_output_placeholders = 2
    assert not scheduler._drafts_unused(request, 17, 3)


def _make_encoder_instance_request(
    scheduler, text_prefix=8, image_tokens=16, text_suffix=4
):
    # The scheduler fixture has no processor. Supply an encoder budget for
    # the real scheduler's admission and cache accounting.
    capacity = scheduler.scheduler_config.max_num_batched_tokens
    scheduler.encoder_cache_manager = EncoderCacheManager(cache_size=capacity)
    scheduler.max_num_encoder_input_tokens = capacity

    (request,) = create_requests(
        num_requests=1,
        num_tokens=text_prefix + image_tokens + text_suffix,
        max_tokens=16,
        mm_hashes_list=[["img-hash-0"]],
        mm_positions=[[PlaceholderRange(offset=text_prefix, length=image_tokens)]],
    )
    scheduler.add_request(request)
    return request


def test_encoder_instance_starts_with_prefix_caching_enabled():
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        use_ec_connector=True,
        ec_role="ec_producer",
        num_blocks=1,
    )

    assert not scheduler.kv_cache_config.kv_cache_groups
    assert not scheduler.kv_cache_manager.enable_caching


@pytest.fixture
def make_ec_cpu_scheduler(monkeypatch):
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    schedulers = []

    def setup_nixl(delegate, config):
        # Keep the real CPU allocator and admission logic, without a transport.
        delegate._peer_host, delegate._peer_port = "localhost", 5601
        delegate._transport = Mock(poll=lambda: {}, poll_dead=lambda: [])

    monkeypatch.setattr(ECCPUScheduler, "_setup_nixl", setup_nixl)

    def make(ec_role, cpu_blocks, *, nixl=False, runner_slots=8, **kwargs):
        config = ECTransferConfig(
            ec_connector="ECCPUConnector",
            ec_role=ec_role,
            ec_connector_extra_config={
                # One block per fp16 encoder row for the OPT fixture.
                "ec_cpu_bytes": cpu_blocks * 768 * 2,
                "ec_enable_nixl": nixl,
            },
        )
        config.mm_encoder_output_widths = {"image": 768}
        kwargs.setdefault("max_num_seqs", 1)
        scheduler = create_scheduler(use_ec_connector=config, **kwargs)
        schedulers.append(scheduler)
        manager = scheduler.encoder_cache_manager
        manager.cache_size = runner_slots
        manager.reset()
        scheduler.max_num_encoder_input_tokens = runner_slots
        return scheduler, scheduler.ec_connector.connector_scheduler

    yield make

    for scheduler in schedulers:
        scheduler.shutdown()


@pytest.mark.parametrize("ec_role", ["ec_producer", "ec_both"])
def test_ec_producer_republishes_runner_hit_after_cpu_eviction(
    make_ec_cpu_scheduler, ec_role
):
    scheduler, delegate = make_ec_cpu_scheduler(ec_role, cpu_blocks=2, nixl=True)
    original, replacement, repeat, hot_repeat = create_requests(
        num_requests=4,
        num_tokens=8,
        mm_hashes_list=[["image"], ["replacement"], ["image"], ["image"]],
        mm_positions=[[PlaceholderRange(offset=0, length=n)] for n in (1, 2, 1, 1)],
    )

    def finish(output):
        worker_output = make_empty_encoder_model_runner_output(output)
        if ec_role == "ec_both":
            worker_output.sampled_token_ids = [[EOS_TOKEN_ID]]
        worker_output.ec_connector_output = ECConnectorOutput(
            ec_connector_worker_meta=ECCPUWorkerMetadata(
                completed_saves=list(output.ec_connector_metadata.saves)
            )
        )
        return scheduler.update_from_output(output, worker_output)[0].outputs[0]

    for request in (original, replacement):
        scheduler.add_request(request)
        output = scheduler.schedule()
        assert output.scheduled_encoder_inputs == {request.request_id: [0]}
        assert finish(output).finish_reason == FinishReason.STOP

    assert delegate._cache.get("image") is None
    assert scheduler.encoder_cache_manager.get_cached_num_encoder_embeds(repeat, 0) == 1
    scheduler.add_request(repeat)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {repeat.request_id: repeat.num_prompt_tokens}
    assert output.scheduled_encoder_inputs == {}
    assert output.ec_connector_metadata.loads == {}
    assert output.ec_connector_metadata.saves.keys() == {"image"}
    entry = delegate._cache.get("image")
    assert entry is not None and not entry.ready
    result = finish(output)
    assert result.finish_reason == FinishReason.STOP
    assert result.ec_transfer_params["image"]["peer_host"] == "localhost"
    assert entry.ready

    scheduler.add_request(hot_repeat)
    output = scheduler.schedule()
    assert output.scheduled_encoder_inputs == {}
    assert output.ec_connector_metadata.saves == {}
    assert output.ec_connector_metadata.loads == {}


@pytest.mark.parametrize("cpu_blocks", [1, 2])
def test_ec_republish_preserves_selected_cpu_load(make_ec_cpu_scheduler, cpu_blocks):
    scheduler, delegate = make_ec_cpu_scheduler("ec_both", cpu_blocks)
    (request,) = create_requests(
        num_requests=1,
        num_tokens=8,
        mm_hashes_list=[["cpu-only", "runner-only"]],
        mm_positions=[[PlaceholderRange(offset=i, length=1) for i in range(2)]],
    )
    for hash_ in ("cpu-only", "evictable")[:cpu_blocks]:
        assert delegate._cache.alloc(hash_, 1, (1, 768)) is not None
        delegate._cache.mark_ready(hash_)
    manager = scheduler.encoder_cache_manager
    manager.allocate(request, 1)
    manager.free(request)
    scheduler.add_request(request)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {request.request_id: 8}
    assert output.scheduled_encoder_inputs == {}
    assert output.ec_connector_metadata.loads.keys() == {"cpu-only"}
    assert output.ec_connector_metadata.saves.keys() == (
        {"runner-only"} if cpu_blocks == 2 else set()
    )


@pytest.mark.parametrize("running", [False, True])
def test_ec_local_save_keeps_same_request_cpu_load(make_ec_cpu_scheduler, running):
    # The runner reserves a slot for the CPU hit and expects its load. Saving
    # the request's local encode must not evict the hit before it is pinned.
    # The region holds both outputs, as the startup floor ensures.
    scheduler, delegate = make_ec_cpu_scheduler(
        "ec_both", 2, max_num_batched_tokens=4 if running else 8
    )
    (request,) = create_requests(
        num_requests=1,
        num_tokens=8,
        mm_hashes_list=[["local", "cpu-hit"]],
        mm_positions=[[PlaceholderRange(offset=4 + i, length=1) for i in range(2)]],
    )
    # The hit is the oldest CPU entry, so FIFO eviction would take it first.
    for hash_ in ("cpu-hit", "newer"):
        assert delegate._cache.alloc(hash_, 1, (1, 768)) is not None
        delegate._cache.mark_ready(hash_)
    scheduler.add_request(request)
    if running:
        first = scheduler.schedule()
        assert first.num_scheduled_tokens == {request.request_id: 4}
        assert first.scheduled_encoder_inputs == {}

    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {request.request_id: 4 if running else 8}
    assert output.scheduled_encoder_inputs == {request.request_id: [0]}
    assert output.ec_connector_metadata.loads.keys() == {"cpu-hit"}
    assert output.ec_connector_metadata.saves.keys() == {"local"}


@pytest.mark.parametrize("masked_prefix", [False, True])
def test_ec_republish_waits_for_chunk_with_embeddings(
    make_ec_cpu_scheduler, masked_prefix
):
    scheduler, _ = make_ec_cpu_scheduler(
        "ec_both", cpu_blocks=4, max_num_batched_tokens=4, max_model_len=64
    )
    position = (
        PlaceholderRange(
            offset=2, length=4, is_embed=torch.tensor([False, False, True, True])
        )
        if masked_prefix
        else PlaceholderRange(offset=4, length=2)
    )
    (request,) = create_requests(
        num_requests=1,
        num_tokens=8,
        mm_hashes_list=[["image"]],
        mm_positions=[[position]],
    )
    manager = scheduler.encoder_cache_manager
    manager.allocate(request, 0)
    manager.free(request)
    scheduler.add_request(request)

    first = scheduler.schedule()
    assert first.num_scheduled_tokens == {request.request_id: 4}
    assert first.scheduled_encoder_inputs == {}
    assert first.ec_connector_metadata.saves == {}

    second = scheduler.schedule()
    assert second.num_scheduled_tokens == {request.request_id: 4}
    assert second.scheduled_encoder_inputs == {}
    assert second.ec_connector_metadata.loads == {}
    assert second.ec_connector_metadata.saves.keys() == {"image"}


@pytest.mark.parametrize("running", [False, True])
def test_ec_consumer_reuses_runner_hit_after_cpu_eviction(
    make_ec_cpu_scheduler, monkeypatch, running
):
    scheduler, delegate = make_ec_cpu_scheduler(
        "ec_consumer",
        cpu_blocks=1,
        nixl=True,
        max_num_batched_tokens=4 if running else 8,
    )
    original, repeat = create_requests(
        num_requests=2,
        num_tokens=8,
        mm_hashes_list=[["image"], ["image"]],
        mm_positions=[[PlaceholderRange(offset=4, length=1)]] * 2,
    )
    cache = delegate._cache
    assert cache.alloc("image", 1) is not None
    cache.mark_ready("image")
    scheduler.encoder_cache_manager.allocate(original, 0)
    scheduler.encoder_cache_manager.free(original)
    assert cache.alloc("replacement", 1) is not None
    assert cache.get("image") is None

    repeat.mm_features[0].data = None
    repeat.ec_transfer_params = {
        "image": {
            "peer_host": "localhost",
            "peer_port": 5601,
            "size_bytes": 1536,
            "shape": [1, 768],
        }
    }
    start_read = Mock(return_value=True)
    monkeypatch.setattr(delegate, "_start_xfer", start_read)
    # Exercise admission both before reaching the media and in a running step.
    scheduler.add_request(repeat)
    if running:
        first = scheduler.schedule()
        assert first.num_scheduled_tokens == {repeat.request_id: 4}
        assert not scheduler.encoder_cache_manager.cached["image"]
        assert first.scheduled_encoder_inputs == {}

    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {repeat.request_id: 4 if running else 8}
    assert output.scheduled_encoder_inputs == {}
    assert output.ec_connector_metadata.loads == {}
    assert scheduler.encoder_cache_manager.cached["image"] == {repeat.request_id}
    start_read.assert_not_called()


@pytest.mark.parametrize("source", ["remote", "cpu", "local"])
def test_ec_consumer_schedules_evicted_local_runner_hit(
    make_ec_cpu_scheduler, monkeypatch, source
):
    scheduler, delegate = make_ec_cpu_scheduler(
        "ec_both" if source == "local" else "ec_consumer",
        cpu_blocks=2,
        nixl=source != "local",
        runner_slots=2,
    )
    (request,) = create_requests(
        num_requests=1,
        num_tokens=8,
        mm_hashes_list=[["new", "image"]],
        mm_positions=[[PlaceholderRange(offset=i, length=1) for i in (0, 1)]],
    )
    (other,) = create_requests(
        num_requests=1,
        mm_hashes_list=[["other"]],
        mm_positions=[[PlaceholderRange(offset=0, length=1)]],
        req_ids=["other"],
    )
    manager = scheduler.encoder_cache_manager
    manager.allocate(request, 1)
    manager.free(request)
    manager.allocate(other, 0)
    manager.free(other)
    request.ec_transfer_params = {"new": {}}
    if source != "local":
        request.mm_features[1].data = None
        request.ec_transfer_params["image"] = {
            "peer_host": "localhost",
            "peer_port": 5601,
            "size_bytes": 1536,
            "shape": [1, 768],
        }
        for hash_ in ("new", "image") if source == "cpu" else ("new",):
            assert delegate._cache.alloc(hash_, 1, (1, 768)) is not None
            delegate._cache.mark_ready(hash_)

    def allocate_read(hash_, info, blocks, shape):
        assert delegate._cache.alloc(hash_, blocks, shape) is not None
        return True

    start_read = Mock(side_effect=allocate_read)
    monkeypatch.setattr(delegate, "_start_xfer", start_read)
    scheduler.add_request(request)

    first = scheduler.schedule()
    assert first.free_encoder_mm_hashes == (
        ["image"] if source == "remote" else ["other"]
    )
    assert first.num_scheduled_tokens == {
        request.request_id: 1 if source == "remote" else 8
    }
    assert first.scheduled_encoder_inputs == (
        {request.request_id: [0, 1]} if source == "local" else {}
    )
    expected_loads = {"remote": {"new"}, "cpu": {"new", "image"}, "local": set()}
    assert first.ec_connector_metadata.loads.keys() == expected_loads[source]
    start_read.assert_not_called()

    if source == "remote":
        worker_output = make_empty_encoder_model_runner_output(first)
        worker_output.ec_connector_output = ECConnectorOutput(
            ec_connector_worker_meta=ECCPUWorkerMetadata(
                completed_loads=[first.ec_connector_metadata.loads["new"][0]]
            )
        )
        scheduler.update_from_output(first, worker_output)
        second = scheduler.schedule()
        assert second.num_scheduled_tokens == {}
        start_read.assert_called_once_with(
            "image", request.ec_transfer_params["image"], 1, (1, 768)
        )
        results = ConsumerSessionResults(
            completed={"image"},
            tombstoned=set(),
            quarantined=set(),
            retryable=set(),
            settled=[],
        )
        delegate._process_session_results(
            ("localhost", 5601), Mock(take_results=lambda: results)
        )
        third = scheduler.schedule()
        assert third.num_scheduled_tokens == {request.request_id: 7}
        assert third.scheduled_encoder_inputs == {}
        assert third.ec_connector_metadata.loads.keys() == {"image"}


def test_prefill_schedules_placeholder_tokens_without_encoder_embeddings():
    scheduler = create_scheduler(max_num_batched_tokens=48)
    (request,) = create_requests(
        num_requests=1,
        num_tokens=128,
        mm_positions=[
            [
                PlaceholderRange(
                    offset=32,
                    length=32,
                    is_embed=torch.tensor([False] * 16 + [True] * 16),
                ),
            ]
        ],
    )
    scheduler.add_request(request)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {request.request_id: 48}
    assert output.scheduled_encoder_inputs == {}


def test_encoder_instance_defers_stop_until_prompt_is_consumed(monkeypatch):
    """A queued step may still be encoding the image when an earlier step ends."""
    scheduler = create_scheduler(
        max_num_seqs=8,
        max_num_batched_tokens=1024,
        use_ec_connector=True,
        ec_role="ec_producer",
        async_scheduling=True,
    )
    request = _make_encoder_instance_request(scheduler)
    req_id = request.request_id

    # Encoder budget is exhausted for the first step.
    with monkeypatch.context() as m:
        m.setattr(scheduler.encoder_cache_manager, "can_allocate", lambda *_: False)
        first = scheduler.schedule()
    assert first.num_scheduled_tokens[req_id] == 8
    assert not first.scheduled_encoder_inputs.get(req_id)

    second = scheduler.schedule()
    assert second.scheduled_encoder_inputs[req_id] == [0]
    assert request.num_computed_tokens == request.num_prompt_tokens
    assert request.num_output_placeholders == 0

    scheduler.update_from_output(first, make_empty_encoder_model_runner_output(first))
    assert not request.is_finished()
    assert request.num_output_tokens == 0

    scheduler.update_from_output(second, make_empty_encoder_model_runner_output(second))
    assert request.status == RequestStatus.FINISHED_STOPPED
    assert request.num_output_tokens == 0


def test_encoder_instance_finishes_request_once_prompt_is_consumed():
    """An unblocked encoder request finishes in one step with no sampled token."""
    scheduler = create_scheduler(
        max_num_seqs=8,
        max_num_batched_tokens=1024,
        use_ec_connector=True,
        ec_role="ec_producer",
    )
    request = _make_encoder_instance_request(scheduler)
    req_id = request.request_id

    output = scheduler.schedule()
    assert output.scheduled_encoder_inputs[req_id] == [0]
    assert output.num_scheduled_tokens[req_id] == request.num_prompt_tokens

    scheduler.update_from_output(output, make_empty_encoder_model_runner_output(output))
    assert request.status == RequestStatus.FINISHED_STOPPED
    assert request.num_output_tokens == 0


@pytest.mark.parametrize("ec_role", ["ec_producer", "ec_consumer"])
def test_encoder_input_skipped_when_connector_already_has_the_item(
    ec_role, monkeypatch
):
    scheduler = create_scheduler(
        max_num_seqs=8,
        max_num_batched_tokens=1024,
        use_ec_connector=True,
        ec_role=ec_role,
    )
    request = _make_encoder_instance_request(scheduler)
    monkeypatch.setattr(scheduler.ec_connector, "has_cache_item", lambda _: True)

    output = scheduler.schedule()

    assert output.num_scheduled_tokens[request.request_id] > 0
    assert not output.scheduled_encoder_inputs.get(request.request_id)


def test_encoder_only_prompt_longer_than_budget_is_chunked():
    scheduler = create_scheduler(
        max_num_batched_tokens=768,
        max_model_len=2048,
        use_ec_connector=True,
        ec_role="ec_producer",
    )
    # EngineCore disables chunked prefill for models without KV cache.
    scheduler.scheduler_config.enable_chunked_prefill = False
    request = _make_encoder_instance_request(
        scheduler, text_prefix=100, image_tokens=600, text_suffix=1200
    )
    req_id = request.request_id
    for expected_tokens, expected_encoder_inputs in [
        (768, [0]),
        (768, []),
        (364, []),
    ]:
        output = scheduler.schedule()
        assert output.num_scheduled_tokens[req_id] == expected_tokens
        assert (
            output.scheduled_encoder_inputs.get(req_id, []) == expected_encoder_inputs
        )
        scheduler.update_from_output(
            output, make_empty_encoder_model_runner_output(output)
        )

    assert request.status == RequestStatus.FINISHED_STOPPED


def test_ec_idle_nixl_producer_exits_on_shutdown(make_ec_cpu_scheduler):
    from vllm.v1.engine.core import EngineCoreProc, EngineShutdownState

    scheduler, _ = make_ec_cpu_scheduler("ec_producer", cpu_blocks=2, nixl=True)
    core = object.__new__(EngineCoreProc)
    core.scheduler = scheduler
    core.vllm_config = scheduler.vllm_config
    core.shutdown_state = EngineShutdownState.RUNNING
    core.engines_running = False
    core.batch_queue = None

    assert core.has_work()
    core.request_shutdown()
    assert not core._handle_shutdown()


def _ec_media_request(request_id, *images, peer="encoder"):
    (request,) = create_requests(
        num_requests=1,
        req_ids=[request_id],
        num_tokens=8,
        mm_hashes_list=[list(images)],
        mm_positions=[
            [PlaceholderRange(offset=i, length=1) for i in range(len(images))]
        ],
    )
    request.ec_transfer_params = {
        image: {
            "peer_host": peer,
            "peer_port": 1,
            "size_bytes": 1536,
            "shape": [1, 768],
        }
        for image in images
    }
    return request


def _ec_test_sessions(delegate, *hosts):
    data = Mock()
    data.add_remote_peer.return_value = "producer"
    data.check_xfer_state.return_value = "DONE"
    data.xfer_in_flight.return_value = False
    data.region_in_use.return_value = False
    delegate._data = data
    delegate._compat_hash = "compat"
    delegate._ack_timeout_s = 30
    delegate._requires_remote = True
    delegate._transport.poll = Mock(return_value={})
    for host in hosts:
        addr = (host, 1)
        delegate._sessions[addr] = ConsumerSession(
            addr, MagicMock(), delegate._transport, data, "compat"
        )


def _ec_ack(delegate, host, image, status=XferStatus.OK):
    addr = (host, 1)
    transfer = delegate._sessions[addr]._xfers[image]
    delegate._transport.poll.return_value = {
        addr: [
            msgspec.msgpack.encode(
                XferAck(
                    mm_hash=image,
                    status=status,
                    session_id=transfer.consumer_session_id,
                    src_block_indices=[0],
                    agent_metadata=b"agent",
                    mem_descriptor=b"desc",
                )
            )
        ]
    }


def _ec_update(scheduler, output):
    return scheduler.update_from_output(
        output, make_empty_encoder_model_runner_output(output)
    )


@pytest.mark.parametrize("nixl", [False, True], ids=["mmap", "nixl"])
def test_ec_consumer_missing_embedding_fails_only_that_request(
    make_ec_cpu_scheduler, monkeypatch, nixl
):
    # The scheduler fixture uses OPT. Model a consumer without a vision tower.
    monkeypatch.setattr(
        "vllm.distributed.ec_transfer.ec_connector.cpu.scheduler."
        "consumer_cannot_encode_locally",
        lambda config: True,
    )
    scheduler, _ = make_ec_cpu_scheduler(
        "ec_consumer", 2, nixl=nixl, async_scheduling=True
    )
    image_request = _ec_media_request("missing", "image")
    image_request.ec_transfer_params = None
    (text_request,) = create_requests(1, num_tokens=4, max_tokens=1, req_ids=["text"])
    scheduler.add_request(image_request)
    scheduler.add_request(text_request)

    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"text": 4}
    assert not output.scheduled_encoder_inputs
    assert not output.ec_connector_metadata.loads

    outputs = scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=["text"], req_id_to_index={"text": 0}, sampled_token_ids=[[42]]
        ),
    )
    by_request = {result.request_id: result for result in outputs[0].outputs}
    assert by_request["missing"].finish_reason == FinishReason.ERROR
    assert by_request["missing"].stop_reason == (
        "Required multimodal encoder embeddings are unavailable."
    )
    assert by_request["text"].finish_reason == FinishReason.LENGTH
    assert by_request["text"].new_token_ids == [42]
    assert not scheduler.requests


def test_ec_post_read_failure_finishes_only_that_request(make_ec_cpu_scheduler):
    scheduler, delegate = make_ec_cpu_scheduler("ec_consumer", 2, nixl=True)
    _ec_test_sessions(delegate, "encoder")
    request = _ec_media_request("read", "image")
    scheduler.add_request(request)
    first = scheduler.schedule()
    assert not first.num_scheduled_tokens
    _ec_update(scheduler, first)

    _ec_ack(delegate, "encoder", "image")
    delegate._data.post_read.side_effect = RuntimeError("peer disconnected before POST")
    output = scheduler.schedule()
    assert not output.num_scheduled_tokens
    assert (
        _ec_update(scheduler, output)[0].outputs[0].finish_reason == FinishReason.ERROR
    )
    assert not delegate._cache.has_held_entries()
    (text_request,) = create_requests(num_requests=1, num_tokens=4, req_ids=["text"])
    scheduler.add_request(text_request)
    assert scheduler.schedule().num_scheduled_tokens == {"text": 4}


def test_ec_missing_address_after_runner_eviction_fails_request(make_ec_cpu_scheduler):
    scheduler, delegate = make_ec_cpu_scheduler(
        "ec_consumer", 2, nixl=True, runner_slots=2, async_scheduling=True
    )
    free_kv_blocks = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    delegate._requires_remote = True
    request = _ec_media_request("read", "from-cpu", "runner-hit")
    request.ec_transfer_params = None
    filler = _ec_media_request("filler", "filler")
    manager = scheduler.encoder_cache_manager
    manager.allocate(request, 1)
    manager.free(request)
    manager.allocate(filler, 0)
    manager.free(filler)
    assert delegate._cache.alloc("from-cpu", 1, (1, 768)) is not None
    delegate._cache.mark_ready("from-cpu")

    scheduler.add_request(request)
    first = scheduler.schedule()
    assert not first.scheduled_encoder_inputs
    assert first.ec_connector_metadata.loads.keys() == {"from-cpu"}
    assert first.num_scheduled_tokens == {"read": 1}
    # Async scheduling queues the next step before collecting the previous one.
    second = scheduler.schedule()
    assert not second.scheduled_encoder_inputs
    assert not second.num_scheduled_tokens
    results = [
        result
        for output in (first, second)
        for engine_outputs in _ec_update(scheduler, output).values()
        for result in engine_outputs.outputs
    ]
    assert [result.finish_reason for result in results] == [FinishReason.ERROR]
    assert not scheduler.requests
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == (
        free_kv_blocks
    )
    assert not any(manager.cached.values())


def test_ec_late_nack_does_not_fail_another_peers_request(make_ec_cpu_scheduler):
    scheduler, delegate = make_ec_cpu_scheduler("ec_consumer", 2, nixl=True)
    _ec_test_sessions(delegate, "encoder-one", "encoder-two")
    cancelled = _ec_media_request("cancelled", "image", peer="encoder-one")
    healthy = _ec_media_request("healthy", "image", peer="encoder-two")
    scheduler.add_request(cancelled)
    _ec_update(scheduler, scheduler.schedule())
    scheduler.finish_requests(cancelled.request_id, RequestStatus.FINISHED_ABORTED)

    scheduler.add_request(healthy)
    _ec_ack(delegate, "encoder-one", "image", XferStatus.NACK_MISSING)
    second = scheduler.schedule()
    assert not second.num_scheduled_tokens
    assert all(not result.outputs for result in _ec_update(scheduler, second).values())
    delegate._sessions[("encoder-two", 1)]._zmq.send.assert_called_once()

    _ec_ack(delegate, "encoder-two", "image")
    third = scheduler.schedule()
    assert third.num_scheduled_tokens == {"healthy": healthy.num_prompt_tokens}
    assert not third.scheduled_encoder_inputs
    assert third.ec_connector_metadata.loads.keys() == {"image"}


def test_ec_oversized_producer_item_fails_request(make_ec_cpu_scheduler):
    # ec_both admits a request only once the region holds its outputs, and
    # the startup floor sizes the region for one request
    # (test_host_ec_region_holds_one_request).
    scheduler, delegate = make_ec_cpu_scheduler("ec_producer", 1, nixl=True)
    scheduler.vllm_config.ec_transfer_config.mm_encoder_output_widths["image"] = 1536
    (request,) = create_requests(
        num_requests=1,
        num_tokens=8,
        mm_hashes_list=[["large-image"]],
        mm_positions=[[PlaceholderRange(offset=0, length=1)]],
    )
    scheduler.add_request(request)
    output = scheduler.schedule()
    assert not output.scheduled_encoder_inputs
    (result,) = _ec_update(scheduler, output)[0].outputs
    assert result.finish_reason == FinishReason.ERROR
    # Only consumer-only instances report missing embeddings.
    assert result.stop_reason is None
    assert not delegate._cache.has_held_entries()


def test_ec_consumer_cannot_admit_two_images_over_cpu_capacity(make_ec_cpu_scheduler):
    # The region holds the request's three blocks, but one is being written.
    scheduler, delegate = make_ec_cpu_scheduler(
        "ec_consumer", 3, nixl=True, max_num_batched_tokens=1
    )
    _ec_test_sessions(delegate, "encoder")
    assert delegate._cache.alloc("other", 1, (1, 768)) is not None
    request = _ec_media_request("both", "image-a", "image-b")
    request.ec_transfer_params["image-a"].update(size_bytes=3072, shape=[1, 1536])
    scheduler.add_request(request)
    send = delegate._sessions[("encoder", 1)]._zmq.send

    # The request waits without starting a read or holding a block.
    output = scheduler.schedule()
    assert not output.num_scheduled_tokens
    assert all(not result.outputs for result in _ec_update(scheduler, output).values())
    send.assert_not_called()
    assert delegate._cache.num_held_entries() == 1

    # Once the other entry is ready to evict, both reads start.
    delegate._cache.mark_ready("other")
    output = scheduler.schedule()
    assert all(not result.outputs for result in _ec_update(scheduler, output).values())
    assert send.call_count == 2
    assert delegate._cache.get("other") is None


def _ec_image_request(request_id, image, rows, text_before=0, text_after=4):
    (request,) = create_requests(
        num_requests=1,
        req_ids=[request_id],
        num_tokens=text_before + rows + text_after,
        mm_hashes_list=[[image]],
        mm_positions=[[PlaceholderRange(offset=text_before, length=rows)]],
    )
    return request


def _ec_fill_runner_cache(scheduler, rows):
    """Hold ``rows`` slots of the main encoder cache, as a running request's
    input would: a request's image that does not fit waits there, and the
    request computes only its text before it."""
    holder = _ec_image_request("holder", "holder", rows)
    scheduler.encoder_cache_manager.allocate(holder, 0)
    return holder


@pytest.mark.parametrize("cpu_blocks, admitted", [(7, False), (4 + 16, True)])
def test_ec_region_at_the_floor_admits_two_new_videos(
    make_ec_cpu_scheduler, cpu_blocks, admitted
):
    # Image limit 1, video limit 2 and a 4-row encoder cache; the profile
    # took 1 row per item, but a video that is not resized has 4. A floor
    # from the profile, 4 + 1 + 2 x 1 = 7 blocks, leaves a request of two
    # different videos waiting for ever once the hot item X, loaded and done
    # with, stays pinned until the encoder cache evicts it. The startup
    # check asks for the cache plus the context, 4 + 16.
    scheduler, delegate = make_ec_cpu_scheduler(
        "ec_both", cpu_blocks, runner_slots=4, max_model_len=16
    )
    assert delegate._cache.alloc("X", 4, (4, 768)) is not None
    delegate._cache.mark_ready("X")
    hot = _ec_image_request("hot", "X", 4)
    scheduler.add_request(hot)
    output = scheduler.schedule()
    assert output.ec_connector_metadata.loads.keys() == {"X"}
    runner_output = make_empty_encoder_model_runner_output(output)
    runner_output.sampled_token_ids = [[EOS_TOKEN_ID]]
    scheduler.update_from_output(output, runner_output)
    assert not scheduler.requests and "X" in delegate._resident

    (request,) = create_requests(
        num_requests=1,
        req_ids=["next"],
        num_tokens=12,
        mm_hashes_list=[["Y", "Z"]],
        mm_positions=[[PlaceholderRange(offset=i, length=4) for i in (0, 4)]],
    )
    scheduler.add_request(request)
    for _ in range(3):
        output = scheduler.schedule()
        if output.num_scheduled_tokens:
            break
        _ec_update(scheduler, output)
    if admitted:
        assert output.num_scheduled_tokens == {"next": 4}
        assert output.scheduled_encoder_inputs == {"next": [0]}
        assert output.ec_connector_metadata.saves.keys() == {"Y"}
    else:
        assert not output.num_scheduled_tokens


def test_ec_host_hit_is_not_held_back_by_a_reservation(make_ec_cpu_scheduler):
    # 20 blocks: 8 being written, and a ready 4-block entry B hits. A arrives
    # first and needs 12; its image waits for the encoder cache, so A only
    # computes its text and keeps its reservation. B needs no new blocks and
    # loads its hit in the same step.
    scheduler, delegate = make_ec_cpu_scheduler(
        "ec_both", 20, runner_slots=16, max_num_seqs=2
    )
    assert delegate._cache.alloc("writing", 8, (8, 768)) is not None
    assert delegate._cache.alloc("hit", 4, (4, 768)) is not None
    delegate._cache.mark_ready("hit")
    _ec_fill_runner_cache(scheduler, 12)
    first = _ec_image_request("A", "image-a", 12, text_before=4)
    hit = _ec_image_request("B", "hit", 4)
    scheduler.add_request(first)
    scheduler.add_request(hit)

    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"A": 4, "B": 8}
    assert output.scheduled_encoder_inputs == {}
    assert output.ec_connector_metadata.loads.keys() == {"hit"}


def test_ec_preempted_request_keeps_its_place_for_host_blocks(
    make_ec_cpu_scheduler,
):
    # 20 blocks, 8 of them being written. A arrives first and needs 12; its
    # image waits for the encoder cache, so A computes only its text. B
    # arrives later, needs 8, and waits beside the queue. A reset preempts A
    # back to the waiting queue; the blocks it was admitted for go to A, not
    # to B, which was skipped earlier.
    scheduler, delegate = make_ec_cpu_scheduler(
        "ec_both", 20, runner_slots=12, max_num_seqs=2
    )
    assert delegate._cache.alloc("writing", 8, (8, 768)) is not None
    holder = _ec_fill_runner_cache(scheduler, 12)
    first = _ec_image_request("A", "image-a", 12, text_before=4)
    later = _ec_image_request("B", "image-b", 8)
    first.arrival_time, later.arrival_time = 1.0, 2.0
    scheduler.add_request(first)
    scheduler.add_request(later)

    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"A": 4}
    assert scheduler.skipped_waiting.peek_request() is later
    _ec_update(scheduler, output)

    assert scheduler.reset_prefix_cache(reset_running_requests=True)
    assert scheduler.waiting.peek_request() is first
    scheduler.encoder_cache_manager.free(holder)

    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"A": 20}
    assert output.scheduled_encoder_inputs == {"A": [0]}
    assert output.ec_connector_metadata.saves.keys() == {"image-a"}


def test_ec_text_head_does_not_let_a_later_request_take_host_blocks(
    make_ec_cpu_scheduler,
):
    # 36 blocks, 24 of them being written. Text T and image request A arrive
    # first; A computes only its text before the image, and B, later, waits
    # beside the queue. A reset puts T and A back in the waiting queue: T
    # goes first, then A takes the 12 free blocks, not B.
    scheduler, delegate = make_ec_cpu_scheduler(
        "ec_both", 36, runner_slots=12, max_num_seqs=3
    )
    assert delegate._cache.alloc("writing", 24, (24, 768)) is not None
    holder = _ec_fill_runner_cache(scheduler, 12)
    (text,) = create_requests(num_requests=1, req_ids=["T"], num_tokens=8)
    first = _ec_image_request("A", "image-a", 12, text_before=4)
    later = _ec_image_request("B", "image-b", 8)
    text.arrival_time, first.arrival_time, later.arrival_time = 1.0, 2.0, 3.0
    for request in (text, first, later):
        scheduler.add_request(request)

    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"T": 8, "A": 4}
    assert scheduler.skipped_waiting.peek_request() is later
    _ec_update(scheduler, output)

    assert scheduler.reset_prefix_cache(reset_running_requests=True)
    assert scheduler.waiting.peek_request() is text
    scheduler.encoder_cache_manager.free(holder)

    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"T": 8, "A": 20}
    assert output.ec_connector_metadata.saves.keys() == {"image-a"}


def test_ec_text_head_lets_a_settled_lane_request_finish(make_ec_cpu_scheduler):
    # 31 free KV blocks of 16 tokens. Text T arrives first and holds 11; R's
    # 320-token prompt is prefilled by the lane into 20. T's decode needs a
    # 12th block and is preempted. T heads the waiting queue by arrival and
    # does not fit; R, settled with its blocks, finishes first, then T runs.
    from vllm.config import PrefillLaneConfig
    from vllm.v1.core.sched.lane import PrefillLaneScheduler
    from vllm.v1.lane.jobs import LaneReport

    scheduler, _ = make_ec_cpu_scheduler(
        "ec_both",
        1000,
        max_num_seqs=2,
        num_blocks=32,
        max_model_len=400,
        enable_prefix_caching=True,
    )
    config = PrefillLaneConfig(enabled=True, min_prompt_tokens=300, multimodal=True)
    config.resolve({})
    scheduler.vllm_config.prefill_lane_config = config
    scheduler.lane = PrefillLaneScheduler(
        scheduler.vllm_config,
        mamba_align=False,
        mamba_state_block_size=16,
        use_eagle=False,
    )
    scheduler.lane.ec_connector = scheduler.ec_connector
    scheduler.lane.encoder_cache_manager = scheduler.encoder_cache_manager
    (text,) = create_requests(1, 175, req_ids=["T"], max_tokens=10)
    (_, lane_request) = create_requests(
        2,
        320,
        req_ids=["unused", "R"],
        max_tokens=1,
        mm_hashes_list=[["unused-image"], ["image"]],
        mm_positions=[[PlaceholderRange(offset=100, length=4)]] * 2,
    )
    text.arrival_time, lane_request.arrival_time = 1.0, 2.0
    scheduler.add_request(text)

    scheduled = []
    for step in range(5):
        if step == 1:
            scheduler.add_request(lane_request)
        output = scheduler.schedule()
        scheduled.append(dict(output.num_scheduled_tokens))
        worker_output = make_empty_encoder_model_runner_output(output)
        # A copy: an empty step returns the shared empty output.
        worker_output = dataclasses.replace(
            worker_output, sampled_token_ids=[[7] for _ in worker_output.req_ids]
        )
        if step == 1:
            (job,) = output.lane_jobs
        if step == 2:
            assert scheduler.waiting.peek_request() is text
            worker_output.lane_report = LaneReport(finished={job.job_id})
            worker_output.ec_connector_output = ECConnectorOutput(
                ec_connector_worker_meta=ECCPUWorkerMetadata(completed_saves=["image"])
            )
        scheduler.update_from_output(output, worker_output)

    assert scheduled == [{"T": 175}, {"T": 1}, {}, {"R": 1}, {"T": 1}]


def _ec_state_aligned_lane(make_ec_cpu_scheduler, ec_role, **kwargs):
    # 31 free KV blocks of 16 tokens, a 32-token state boundary for the lane
    # and --no-scheduler-reserve-full-isl.
    from vllm.config import PrefillLaneConfig
    from vllm.v1.core.sched.lane import PrefillLaneScheduler
    from vllm.v1.lane import lane_encodes_for_main

    scheduler, delegate = make_ec_cpu_scheduler(
        ec_role,
        408,
        max_num_seqs=3,
        num_blocks=32,
        max_model_len=400,
        enable_prefix_caching=True,
        **kwargs,
    )
    config = PrefillLaneConfig(enabled=True, min_prompt_tokens=300, multimodal=True)
    config.resolve({})
    scheduler.vllm_config.prefill_lane_config = config
    scheduler.lane = PrefillLaneScheduler(
        scheduler.vllm_config,
        mamba_align=True,
        mamba_state_block_size=32,
        use_eagle=False,
    )
    # As the scheduler wires its own lane.
    scheduler.lane.ec_connector = scheduler.ec_connector
    scheduler.lane.encodes_to_host = lane_encodes_for_main(scheduler.vllm_config)
    scheduler.scheduler_reserve_full_isl = False
    return scheduler, delegate


def _ec_lane_step(scheduler, finished=(), saves=()):
    from vllm.v1.lane.jobs import LaneReport

    output = scheduler.schedule()
    worker_output = make_empty_encoder_model_runner_output(output)
    # A copy: an empty step returns the shared empty output.
    worker_output = dataclasses.replace(
        worker_output, sampled_token_ids=[[7] for _ in worker_output.req_ids]
    )
    if finished:
        worker_output.lane_report = LaneReport(finished=set(finished))
    if saves:
        worker_output.ec_connector_output = ECConnectorOutput(
            ec_connector_worker_meta=ECCPUWorkerMetadata(completed_saves=list(saves))
        )
    scheduler.update_from_output(output, worker_output)
    return output


def test_ec_encode_only_lane_request_is_not_a_kv_holder(make_ec_cpu_scheduler):
    # T holds 11 blocks and is preempted. E (prompt logprobs) is only encoded
    # by the lane and holds no KV; R is prefilled by the lane into 20 blocks.
    # Only R counts as a holder: it finishes first, then T and E run.
    scheduler, _ = _ec_state_aligned_lane(make_ec_cpu_scheduler, "ec_both")
    scheduler.lane.multimodal_max_jobs = 2
    (text,) = create_requests(1, 175, req_ids=["T"], max_tokens=10)
    (_, lane_request) = create_requests(
        2,
        336,
        req_ids=["unused", "R"],
        max_tokens=1,
        mm_hashes_list=[["unused-image"], ["image"]],
        mm_positions=[[PlaceholderRange(offset=100, length=1)]] * 2,
    )
    encode = create_requests(
        3,
        176,
        req_ids=["unused", "also-unused", "E"],
        max_tokens=1,
        prompt_logprobs=1,
        mm_hashes_list=[["u"], ["v"], ["encode"]],
        mm_positions=[[PlaceholderRange(offset=100, length=1)]] * 3,
    )[2]
    text.arrival_time, encode.arrival_time, lane_request.arrival_time = 1, 2, 3
    scheduler.add_request(text)
    assert _ec_lane_step(scheduler).num_scheduled_tokens == {"T": 175}
    scheduler.add_request(encode)
    scheduler.add_request(lane_request)
    jobs = _ec_lane_step(scheduler).lane_jobs
    assert [job.end for job in jobs] == [0, 320]
    assert encode not in scheduler._inflight_prefills
    _ec_lane_step(
        scheduler, finished=[job.job_id for job in jobs], saves=["encode", "image"]
    )
    assert scheduler.lane.settled(encode) and scheduler.lane.settled(lane_request)
    # Preempted T released its blocks; it holds none until it runs again.
    assert text.status == RequestStatus.PREEMPTED
    assert not scheduler.kv_cache_manager.holds_blocks("T")
    assert not scheduler.kv_cache_manager.holds_blocks("E")
    assert scheduler.kv_cache_manager.holds_blocks("R")
    assert _ec_lane_step(scheduler).num_scheduled_tokens == {"R": 16}
    assert _ec_lane_step(scheduler).num_scheduled_tokens == {"T": 17, "E": 176}


def test_ec_requeued_lane_prefill_stays_a_kv_holder(make_ec_cpu_scheduler):
    # Consumer R is prefilled by the lane to 320 of 336 tokens while T decodes.
    # A's chunked prefill uses the step's prefill-pressure budget, so R goes
    # back to WAITING with its 20 blocks. It runs before C, which arrived later.
    scheduler, delegate = _ec_state_aligned_lane(
        make_ec_cpu_scheduler,
        "ec_consumer",
        nixl=True,
        prefill_pressure_token_budget=32,
    )
    assert delegate._cache.alloc("tail", 1, (1, 768)) is not None
    delegate._cache.mark_ready("tail")

    (text,) = create_requests(1, 30, req_ids=["T"], max_tokens=10)
    prefill = create_requests(3, 96, req_ids=["u", "v", "A"], max_tokens=10)[2]
    (_, lane_request) = create_requests(
        2,
        336,
        req_ids=["unused", "R"],
        max_tokens=1,
        mm_hashes_list=[["unrelated"], ["tail"]],
        mm_positions=[[PlaceholderRange(offset=330, length=1)]] * 2,
    )
    later = create_requests(4, 64, req_ids=["u", "v", "w", "C"], max_tokens=10)[3]
    text.arrival_time, prefill.arrival_time = 1, 2
    lane_request.arrival_time, later.arrival_time = 3, 4
    scheduler.add_request(text)
    assert _ec_lane_step(scheduler).num_scheduled_tokens == {"T": 30}
    scheduler.add_request(prefill)
    scheduler.add_request(lane_request)
    output = _ec_lane_step(scheduler)
    assert output.num_scheduled_tokens == {"T": 1, "A": 32}
    (job,) = output.lane_jobs
    assert job.end == 320
    _ec_lane_step(scheduler, finished=[job.job_id])
    scheduler.add_request(later)
    assert _ec_lane_step(scheduler).num_scheduled_tokens == {"T": 1, "A": 32}
    assert lane_request.status == RequestStatus.WAITING
    assert lane_request.num_computed_tokens == 320
    assert scheduler.kv_cache_manager.holds_blocks("R")
    scheduled = _ec_lane_step(scheduler).num_scheduled_tokens
    assert scheduled["R"] == 16 and "C" not in scheduled
    assert "C" in _ec_lane_step(scheduler).num_scheduled_tokens


def test_ec_resumed_streaming_session_is_a_kv_holder(make_ec_cpu_scheduler):
    # 31 blocks. Text streaming session S holds 11 blocks between turns. T,
    # which arrived before R, waits for a remote read while the lane prefills
    # R into 20 blocks. Nothing is free once T's read lands: S resumes on its
    # own blocks first, then R finishes and T runs.
    from vllm.config import PrefillLaneConfig
    from vllm.v1.core.sched.lane import PrefillLaneScheduler

    scheduler, delegate = make_ec_cpu_scheduler(
        "ec_consumer",
        408,
        nixl=True,
        max_num_seqs=3,
        num_blocks=32,
        max_model_len=400,
        enable_prefix_caching=True,
    )
    config = PrefillLaneConfig(enabled=True, min_prompt_tokens=300)
    config.resolve({})
    scheduler.vllm_config.prefill_lane_config = config
    scheduler.lane = PrefillLaneScheduler(
        scheduler.vllm_config,
        mamba_align=False,
        mamba_state_block_size=16,
        use_eagle=False,
    )
    scheduler.lane.ec_connector = scheduler.ec_connector
    assert scheduler.kv_cache_manager.admission_ledger is None
    _ec_test_sessions(delegate, "encoder")
    (session,) = create_requests(1, 159, req_ids=["S"], max_tokens=3)
    session.resumable = True
    (_, text) = create_requests(
        2,
        192,
        req_ids=["unused", "T"],
        max_tokens=1,
        mm_hashes_list=[[], ["cold"]],
        mm_positions=[[], [PlaceholderRange(offset=100, length=1)]],
    )
    text.ec_transfer_params = _ec_media_request("meta-t", "cold").ec_transfer_params
    (_, _, lane_request) = create_requests(
        3, 321, req_ids=["unused", "unused2", "R"], max_tokens=1
    )
    session.arrival_time, text.arrival_time, lane_request.arrival_time = 1, 2, 3

    scheduler.add_request(session)
    assert _ec_lane_step(scheduler).num_scheduled_tokens == {"S": 159}
    scheduler.add_request(text)
    scheduler.add_request(lane_request)
    output = _ec_lane_step(scheduler)
    assert output.num_scheduled_tokens == {"S": 1}
    (job,) = output.lane_jobs
    assert job.end == 320
    output = _ec_lane_step(scheduler, finished=[job.job_id])
    assert output.num_scheduled_tokens == {"S": 1}
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    assert session.num_computed_tokens == 161
    assert session not in scheduler._inflight_prefills
    assert scheduler.kv_cache_manager.holds_blocks("S")
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == 0
    _ec_ack(delegate, "encoder", "cold")
    (update,) = create_requests(1, 1, req_ids=["S"], max_tokens=3)
    update.arrival_time = 4
    update.resumable = True
    scheduler.add_request(update)
    (end,) = create_requests(1, 1, req_ids=["S"], max_tokens=1)
    scheduler.add_request(end)
    steps = [_ec_lane_step(scheduler).num_scheduled_tokens for _ in range(5)]
    assert steps == [{"S": 1}] * 3 + [{"R": 1}, {"T": 192}]


def _ec_lane_scheduler(make_ec_cpu_scheduler, ec_role, **lane):
    from vllm.config import PrefillLaneConfig
    from vllm.v1.core.sched.lane import PrefillLaneScheduler
    from vllm.v1.lane import lane_encodes_for_main

    scheduler, delegate = make_ec_cpu_scheduler(ec_role, cpu_blocks=8)
    config = PrefillLaneConfig(
        enabled=True, min_prompt_tokens=300, multimodal=True, **lane
    )
    config.resolve({})
    scheduler.vllm_config.prefill_lane_config = config
    # A lane job takes a request slot of its own.
    scheduler.vllm_config.scheduler_config.max_num_seqs = 3
    scheduler.max_num_running_reqs = 3
    scheduler.lane = PrefillLaneScheduler(
        scheduler.vllm_config,
        mamba_align=False,
        mamba_state_block_size=16,
        use_eagle=False,
    )
    # As the scheduler wires its own lane.
    scheduler.lane.ec_connector = scheduler.ec_connector
    scheduler.lane.encodes_to_host = lane_encodes_for_main(scheduler.vllm_config)
    return scheduler, delegate


def _lane_step(scheduler):
    output = scheduler.schedule()
    scheduler.update_from_output(
        output, ModelRunnerOutput(req_ids=[], req_id_to_index={})
    )
    return output


def _lane_report_step(scheduler, job_id, completed_saves=(), completed_loads=()):
    """A step whose worker output reports the lane job finished on every
    rank and the CPU saves and loads that have landed."""
    from vllm.v1.lane.jobs import LaneReport

    output = scheduler.schedule()
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=[],
            req_id_to_index={},
            lane_report=LaneReport(finished={job_id}),
            ec_connector_output=ECConnectorOutput(
                ec_connector_worker_meta=ECCPUWorkerMetadata(
                    completed_saves=list(completed_saves),
                    completed_loads=list(completed_loads),
                )
            ),
        ),
    )
    return output


def _main_step(scheduler, request, loads=()):
    """A main-path step for ``request``: it encodes and saves nothing, and
    loads ``loads`` from the host region."""
    output = scheduler.schedule()
    assert request.request_id in output.num_scheduled_tokens
    assert not output.scheduled_encoder_inputs
    assert set(output.ec_connector_metadata.loads) == set(loads)
    assert not output.ec_connector_metadata.saves
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=[request.request_id],
            req_id_to_index={request.request_id: 0},
            sampled_token_ids=[[7]],
        ),
    )
    manager = scheduler.encoder_cache_manager
    assert 0 <= manager.num_free_slots <= manager.cache_size


def test_ec_both_lane_writes_what_it_encodes_to_the_host_region(
    make_ec_cpu_scheduler,
):
    """On an ec_both instance the lane is the instance's encoder. A job gets
    CPU blocks for the outputs it encodes, each once, and hands nothing over.
    The request goes back to the main path only once the saves have landed
    (every rank's job report covers only the lane's compute); the main path
    then loads the output it still needs from the host region, encodes and
    saves nothing, and the request lets go of its pin once it has computed
    the output (the main path's load keeps its own)."""
    scheduler, delegate = _ec_lane_scheduler(make_ec_cpu_scheduler, "ec_both")
    assert scheduler.lane.encodes_to_host
    (request,) = create_requests(
        num_requests=1,
        num_tokens=1000,
        max_tokens=2,
        mm_hashes_list=[["lane", "main"]],
        mm_positions=[
            [PlaceholderRange(offset=100, length=4), PlaceholderRange(996, 4)]
        ],
    )
    scheduler.add_request(request)

    output = _lane_step(scheduler)
    (job,) = output.lane_jobs
    assert job.handover == ()
    assert set(job.ec_metadata.saves) == {"lane", "main"}
    assert not job.ec_metadata.loads
    assert not output.scheduled_encoder_inputs
    assert not output.ec_connector_metadata.saves
    # Saved once: another job for the same outputs saves (and loads) none.
    assert delegate.build_lane_meta(request, 0, 999) is None

    # Every rank reported the job; the D2H copies have not landed yet.
    _lane_report_step(scheduler, job.job_id)
    output = _lane_step(scheduler)
    assert request.request_id not in output.num_scheduled_tokens
    assert not output.lane_jobs

    scheduler.update_from_output(
        scheduler.schedule(),
        ModelRunnerOutput(
            req_ids=[],
            req_id_to_index={},
            ec_connector_output=ECConnectorOutput(
                ec_connector_worker_meta=ECCPUWorkerMetadata(
                    completed_saves=["lane", "main"]
                )
            ),
        ),
    )
    _main_step(scheduler, request, loads={"main"})
    assert delegate.has_cache_item("lane") and delegate.has_cache_item("main")
    assert not delegate._request_pins[request.request_id]
    assert not delegate._cache.get("main").evictable
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    assert request.request_id not in delegate._request_pins


def test_ec_lane_confirmed_prefix_unpins_what_the_request_no_longer_reads(
    make_ec_cpu_scheduler,
):
    """With NIXL, a request whose outputs the host region already has pins
    them at admission, before its lane job reads them. Back on the main path,
    it lets go at once of those the job computed past: they no longer hold
    room the region admits other requests with while the main path runs the
    rest. It keeps the pin of the output it still reads."""
    scheduler, delegate = _ec_lane_scheduler(
        functools.partial(make_ec_cpu_scheduler, nixl=True), "ec_both"
    )
    for mm_hash in ("lane", "main"):
        delegate._cache.alloc(mm_hash, 4, (4, 768))
        delegate._cache.mark_ready(mm_hash)
    (request,) = create_requests(
        num_requests=1,
        num_tokens=1000,
        max_tokens=2,
        mm_hashes_list=[["lane", "main"]],
        mm_positions=[
            [PlaceholderRange(offset=100, length=4), PlaceholderRange(996, 4)]
        ],
    )
    request.ec_transfer_params = {"lane": {}, "main": {}}
    scheduler.add_request(request)
    (job,) = _lane_step(scheduler).lane_jobs
    assert 104 <= job.end < 1000  # past "lane", short of the end of "main"
    assert delegate._request_pins[request.request_id] == {"lane", "main"}
    loads = job.ec_metadata.loads
    assert set(loads) == {"lane", "main"}
    _lane_report_step(
        scheduler, job.job_id, completed_loads=[load[0] for load in loads.values()]
    )

    # The step that returns it to the main path, before it confirms a token.
    output = scheduler.schedule()
    assert request.request_id in output.num_scheduled_tokens
    assert delegate._request_pins[request.request_id] == {"main"}
    assert delegate._cache.get("lane").evictable
    assert not delegate._cache.get("main").evictable
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)


def test_ec_both_main_path_loads_what_the_host_region_has(make_ec_cpu_scheduler):
    """A prompt the lane does not prefill (prompt logprobs) on an ec_both
    instance whose host region has its output: no job, the main path loads
    it and encodes nothing."""
    scheduler, delegate = _ec_lane_scheduler(make_ec_cpu_scheduler, "ec_both")
    delegate._cache.alloc("image", 4, (4, 768))
    delegate._cache.mark_ready("image")
    (request,) = create_requests(
        num_requests=1,
        num_tokens=200,
        max_tokens=1,
        prompt_logprobs=1,
        mm_hashes_list=[["image"]],
        mm_positions=[[PlaceholderRange(offset=100, length=4)]],
    )
    scheduler.add_request(request)

    _main_step(scheduler, request, loads={"image"})
    assert request.is_finished()
    assert request.request_id not in delegate._request_pins


def test_ec_both_main_path_waits_for_a_job_that_only_encodes(make_ec_cpu_scheduler):
    """The same prompt with its output missing: a job that only encodes it
    (a budget at a time on the lane) writes it to the host region; the main
    path then loads it."""
    scheduler, delegate = _ec_lane_scheduler(make_ec_cpu_scheduler, "ec_both")
    (request,) = create_requests(
        num_requests=1,
        num_tokens=200,
        max_tokens=1,
        prompt_logprobs=1,
        mm_hashes_list=[["image"]],
        mm_positions=[[PlaceholderRange(offset=100, length=4)]],
    )
    scheduler.add_request(request)

    output = _lane_step(scheduler)
    (job,) = output.lane_jobs
    assert job.end == 0 and job.handover == (0,)
    assert set(job.ec_metadata.saves) == {"image"} and not job.ec_metadata.loads
    assert not output.num_scheduled_tokens and not output.scheduled_encoder_inputs

    _lane_report_step(scheduler, job.job_id, completed_saves=["image"])
    _main_step(scheduler, request, loads={"image"})


def test_ec_both_lane_writes_a_precomputed_embedding_of_an_unmeasured_modality(
    make_ec_cpu_scheduler,
):
    """``--enable-mm-embeds`` with image=0: startup measures no image width,
    so the width comes from the embedding the request carries. The job that
    only encodes it saves it to the host region once, and the main path
    loads it."""
    scheduler, delegate = _ec_lane_scheduler(make_ec_cpu_scheduler, "ec_both")
    scheduler.vllm_config.ec_transfer_config.mm_encoder_output_widths = {"video": 768}
    (request,) = create_requests(
        num_requests=1,
        num_tokens=200,
        max_tokens=1,
        prompt_logprobs=1,
        mm_hashes_list=[["image"]],
        mm_positions=[[PlaceholderRange(offset=100, length=4)]],
    )
    request.mm_features[0].data = MultiModalKwargsItem(
        {
            "image_embeds": MultiModalFieldElem(
                data=torch.zeros(4, 768), field=MultiModalBatchedField()
            )
        }
    )
    scheduler.add_request(request)

    output = _lane_step(scheduler)
    (job,) = output.lane_jobs
    assert job.handover == (0,)
    assert set(job.ec_metadata.saves) == {"image"}
    assert delegate._cache.get("image").shape == (4, 768)

    _lane_report_step(scheduler, job.job_id, completed_saves=["image"])
    _main_step(scheduler, request, loads={"image"})
    assert request.is_finished()


@pytest.mark.parametrize(
    "offset, prompt_logprobs, reads_end_input, lane_job, scheduled",
    [
        (100, None, True, False, False),  # the lane reads it
        (100, 1, True, False, True),  # prompt logprobs: the main path
        (999, None, True, False, False),  # at the lane's end, the drafter's
        (999, None, False, True, True),  # at the end, no drafter lookahead
    ],
)
def test_ec_fetch_spared_by_a_main_cache_hit_only_on_the_main_path(
    tmp_path, monkeypatch, offset, prompt_logprobs, reads_end_input, lane_job, scheduled
):
    """A consumer that cannot encode, its image in the main encoder cache but
    gone from the shared directory: an image a lane job reads (with an
    encoder cache of its own; the one at its end only for a drafter that
    reads images ahead) fails the request as any missing input; the main
    path's (prompt logprobs keep the request there) the hit serves."""
    config = ECTransferConfig(
        ec_connector="ECExampleConnector",
        ec_role="ec_consumer",
        ec_connector_extra_config={"shared_storage_path": str(tmp_path)},
    )

    def make(ec_role, cpu_blocks):
        scheduler = create_scheduler(use_ec_connector=config, max_num_seqs=1)
        scheduler.ec_connector._requires_remote = True
        return scheduler, scheduler.ec_connector

    scheduler, _ = _ec_lane_scheduler(make, "ec_consumer")
    assert scheduler.lane is not None
    scheduler.lane.reads_end_input = reads_end_input
    (request,) = create_requests(
        num_requests=1,
        num_tokens=1000,
        prompt_logprobs=prompt_logprobs,
        mm_hashes_list=[["image"]],
        mm_positions=[[PlaceholderRange(offset=offset, length=1)]],
    )
    monkeypatch.setattr(
        scheduler.encoder_cache_manager,
        "get_cached_num_encoder_embeds",
        lambda request, input_id: 1,
    )
    scheduler.add_request(request)

    output = scheduler.schedule()

    assert bool(output.lane_jobs) is lane_job
    taken = lane_job or request.request_id in output.num_scheduled_tokens
    assert taken is scheduled


@pytest.mark.parametrize("ec_role", ["ec_consumer", "ec_both"])
def test_ec_prompt_waiting_for_the_lane_fetches_nothing_yet(
    make_ec_cpu_scheduler, ec_role, monkeypatch
):
    """A prompt with an image that waits for a lane slot does not ask the
    connector for its outputs until it can take the slot."""
    scheduler, delegate = _ec_lane_scheduler(make_ec_cpu_scheduler, ec_role, max_jobs=1)
    first, image = create_requests(
        num_requests=2,
        num_tokens=1000,
        mm_hashes_list=[["first"], ["image"]],
        mm_positions=[[PlaceholderRange(offset=100, length=4)]] * 2,
    )
    asked = []
    ensure = scheduler.ec_connector.ensure_cache_available

    def ensure_cache_available(request, *args):
        asked.append(request.request_id)
        return ensure(request, *args)

    monkeypatch.setattr(
        scheduler.ec_connector, "ensure_cache_available", ensure_cache_available
    )
    scheduler.add_request(first)
    (job,) = _lane_step(scheduler).lane_jobs
    scheduler.add_request(image)
    asked.clear()

    assert not _lane_step(scheduler).lane_jobs
    assert asked == []
    # Once the lane can take it, the connector is asked for its outputs.
    scheduler.lane.max_jobs = 2
    scheduler.lane.jobs[job.job_id].encodes = False
    _lane_step(scheduler)
    assert image.request_id in asked


@pytest.mark.parametrize("ec_role", ["ec_consumer", "ec_both"])
def test_ec_lane_job_loads_its_own_pins_while_the_main_path_idles(
    make_ec_cpu_scheduler, ec_role
):
    """A prompt with an image takes the prefill lane while nothing runs on
    the main path. The lane job carries its own loads of what the CPU cache
    holds, pinned apart from the main runner's; the engine keeps stepping for
    the request in the lane, and the idle steps' worker reports release the
    pins."""
    scheduler, delegate = _ec_lane_scheduler(make_ec_cpu_scheduler, ec_role)
    delegate._cache.alloc("image", 4, (4, 768))
    delegate._cache.mark_ready("image")
    (request,) = create_requests(
        num_requests=1,
        num_tokens=1000,
        mm_hashes_list=[["image"]],
        mm_positions=[[PlaceholderRange(offset=100, length=4)]],
    )
    scheduler.add_request(request)

    output = scheduler.schedule()
    assert not output.num_scheduled_tokens
    (job,) = output.lane_jobs
    ((transfer_id, block_ids, shape),) = job.ec_metadata.loads.values()
    assert job.ec_metadata.loads.keys() == {"image"}
    assert tuple(block_ids) == delegate._cache.get("image").block_ids
    # Not the main runner's: its step loads nothing, and it holds nothing.
    assert output.ec_connector_metadata.loads == {}
    assert "image" not in delegate._resident
    assert not delegate._cache.get("image").evictable

    def idle_step(completed_loads):
        output = scheduler.schedule()
        assert not output.num_scheduled_tokens
        worker_output = ModelRunnerOutput(
            req_ids=[],
            req_id_to_index={},
            ec_connector_output=ECConnectorOutput(
                ec_connector_worker_meta=ECCPUWorkerMetadata(
                    completed_loads=completed_loads
                )
            ),
        )
        scheduler.update_from_output(output, worker_output)

    # The request in the lane keeps the engine stepping.
    assert scheduler.has_requests()
    idle_step([])
    assert not delegate._cache.get("image").evictable
    # The lane runner's load (ec_both) or release (host resident) completes;
    # the main runner's next worker metadata reports it.
    idle_step([transfer_id])
    assert delegate._cache.get("image").evictable
    assert not delegate._load_acks
