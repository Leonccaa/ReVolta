# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import subprocess

import msgspec
import numpy as np
import pytest

from vllm import SamplingParams, envs
from vllm.entrypoints.openai.cli_args import make_arg_parser
from vllm.sampling_params import RequestOutputKind
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.v1.engine import (
    EngineCoreOutput,
    EngineCoreOutputs,
    EngineCoreRequest,
    FinishReason,
)
from vllm.v1.engine.core_client import _with_packed_prompt
from vllm.v1.engine.output_processor import (
    OutputProcessor,
    RequestOutputCollector,
    StreamingInputOutputCollector,
)
from vllm.v1.outputs import LogprobsLists, ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder
from vllm.v1.utils import check_rust_frontend, rust_frontend_args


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


def test_rust_serve_defaults(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_SKIP_MODEL_NAME_VALIDATION", True)
    monkeypatch.setattr(envs, "VLLM_MAX_N_SEQUENCES", 1)
    monkeypatch.setattr(envs, "VLLM_SERVER_DEV_MODE", True)
    monkeypatch.setattr(envs, "VLLM_ENABLE_RESPONSES_API_STORE", True)
    parser = make_arg_parser(FlexibleArgumentParser())
    args = parser.parse_args(["example"])
    payload = json.loads(rust_frontend_args(args))
    assert payload["model_tag"] == "example"
    assert payload["skip_model_name_validation"] is True
    assert payload["max_n_sequences"] == 1
    assert payload["server_dev_mode"] is True
    assert payload["enable_responses_api_store"] is True
    assert payload["default_chat_template_kwargs"] == {"enable_thinking": False}
    args.default_chat_template_kwargs = {}
    assert json.loads(rust_frontend_args(args))["default_chat_template_kwargs"] == {}
    for option in (["--enable-lora"], ["--lora-modules", "adapter=unused"]):
        with pytest.raises(ValueError, match=option[0]):
            rust_frontend_args(parser.parse_args(["example", *option]))
    options = ["example", "--sanitize-control-tokens"]
    for mode in ([], ["--tokenizer-mode", "hf"]):
        with pytest.raises(ValueError, match="--sanitize-control-tokens"):
            rust_frontend_args(parser.parse_args(options + mode))
    native = parser.parse_args([*options, "--tokenizer-mode", "qwen4"])
    assert json.loads(rust_frontend_args(native))["tokenizer_mode"] == "qwen4"


def test_rust_dry_run_timeout(monkeypatch):
    def timeout(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", timeout)
    with pytest.raises(RuntimeError, match="dry-run timed out after 120") as exc:
        check_rust_frontend("vllm-rs", "private-serve-args")
    assert "private-serve-args" not in str(exc.value)


def test_logprobs_belong_to_finished_streaming_turn():
    from tests.v1.core.utils import create_requests, create_scheduler

    scheduler = create_scheduler()
    (request,) = create_requests(1, req_ids=["turn"], max_tokens=1)
    (update,) = create_requests(1, req_ids=["turn"], max_tokens=2)
    request.resumable = update.resumable = True
    assert request.sampling_params is not None
    request.sampling_params.logprobs = 0
    scheduler.add_request(request)
    scheduled = scheduler.schedule()
    # The queued turn does not request logprobs. Resuming it must not
    # discard the final sample of the previous turn.
    scheduler.add_request(update)
    model_output = ModelRunnerOutput(
        req_ids=["turn"],
        req_id_to_index={"turn": 0},
        sampled_token_ids=[[42]],
        logprobs=LogprobsLists(
            np.array([[42]], dtype=np.int32),
            np.array([[-0.5]], dtype=np.float32),
            np.array([1], dtype=np.int32),
        ),
    )
    batch = scheduler.update_from_output(scheduled, model_output)[0]
    assert request.sampling_params.logprobs is None
    assert batch.packed_logprobs is not None
    assert batch.packed_logprobs.slice_request(0).logprob_token_ids.tolist() == [[42]]


@pytest.mark.parametrize(
    "field,value",
    [
        ("kv_hints", {"actions": []}),
        ("block_hashes", [b"hash"]),
    ],
)
def test_unsupported_extensions_fail_only_their_request(field, value):
    import queue
    from unittest.mock import Mock

    import zmq

    from vllm.v1.engine import EngineCoreRequestType
    from vllm.v1.engine.core import EngineCoreProc

    core = object.__new__(EngineCoreProc)
    core.mm_receiver_cache = None
    core.request_block_hasher = None
    core.output_queue = queue.Queue()
    core.input_queue = queue.Queue()
    sock = Mock()
    decoder = MsgpackDecoder(EngineCoreRequest)
    for req in (
        msgspec.structs.replace(_request([1]), client_index=2, **{field: value}),
        msgspec.structs.replace(_request([2]), session_id="metadata"),
    ):
        data = MsgpackEncoder().encode(_with_packed_prompt(req))
        sock.recv_multipart.return_value = [
            zmq.Frame(EngineCoreRequestType.ADD.value),
            *map(zmq.Frame, data),
        ]
        core._read_input(sock, None, decoder, MsgpackDecoder())
    client, failed = core.output_queue.get_nowait()
    assert client == 2
    encoded = MsgpackEncoder().encode(failed)
    raw = msgspec.msgpack.decode(encoded[0])
    assert raw[1][0][4] == FinishReason.ERROR
    assert raw[1][0][17]["code"] == "validation_error"
    result = MsgpackDecoder(EngineCoreOutputs).decode(encoded)
    assert result.finished_requests == {"test"}
    assert field in result.outputs[0].error.message
    _, (accepted, _) = core.input_queue.get_nowait()
    assert accepted.prompt_token_ids == [2]


def test_forward_probe_utility():
    from unittest.mock import Mock

    from vllm.v1.engine import UtilityOutput
    from vllm.v1.engine.core import EngineCoreProc

    engine = Mock()
    engine.vllm_config.lora_config = None
    engine.vllm_config.parallel_config.data_parallel_size = 1
    rpc = engine.model_executor.collective_rpc
    engine.is_sleeping.return_value = True
    assert EngineCoreProc.check_health_generate(engine) == "sleeping"
    engine.is_sleeping.return_value = False
    engine.has_work.return_value = True
    assert EngineCoreProc.check_health_generate(engine) == "busy"
    rpc.assert_not_called()
    engine.has_work.return_value = False
    for errors in ([None, "RuntimeError"], [None, None]):
        rpc.return_value = errors
        responses: list[UtilityOutput] = []
        call_id = 2**63 + 1
        EngineCoreProc._invoke_utility_method(
            "check_health_generate",
            lambda: EngineCoreProc.check_health_generate(engine),
            UtilityOutput(call_id),
            responses.append,
        )
        batch = EngineCoreOutputs(utility_output=responses[0])
        output = (
            MsgpackDecoder(EngineCoreOutputs)
            .decode(MsgpackEncoder().encode(batch))
            .utility_output
        )
        assert output.call_id == call_id
        if any(errors):
            assert output.result is None and "probe failed" in output.failure_message
        else:
            assert output.failure_message is None and output.result.result == "ok"
    assert rpc.call_count == 2


def test_mixed_clients_keep_their_own_logprob_rows():
    from tests.v1.core.utils import create_requests, create_scheduler
    from vllm.v1.outputs import DraftTokenIds

    scheduler = create_scheduler(num_speculative_tokens=2)
    ids = ["a", "b", "c", "d"]
    for i, rid in enumerate(ids):
        (req,) = create_requests(1, req_ids=[rid], stop_token_ids=[22])
        req.client_index = i % 2
        if rid != "a":
            req.sampling_params.logprobs = 0
        scheduler.add_request(req)
    # The worker has a different row order from both clients.
    order = ["c", "a", "d", "b"]
    initial = ModelRunnerOutput(
        req_ids=order,
        req_id_to_index={rid: i for i, rid in enumerate(order)},
        sampled_token_ids=[[1]] * 4,
    )
    scheduler.update_from_output(scheduler.schedule(), initial)
    scheduler.update_draft_token_ids(DraftTokenIds(ids, [[7, 8]] * 4))
    scheduled = scheduler.schedule()
    scheduled.num_invalid_spec_tokens = {"a": 2, "d": 1}
    initial.sampled_token_ids = [[21, 22, 23], [10], [31, 32], [11, 12, 13]]
    initial.logprobs = LogprobsLists(
        np.array([[21, 22, 23, 10, 31, 32, 11, 12, 13]], dtype=np.int32).T.copy(),
        -np.arange(9, dtype=np.float32).reshape(-1, 1),
        np.ones(9, dtype=np.int32),
        [0, 3, 4, 6],
    )
    batches = scheduler.update_from_output(scheduled, initial)
    stats = batches[0].scheduler_stats.spec_decoding_stats
    assert stats.num_verified_tokens_per_pos == [4, 4]
    assert stats.num_draft_tokens_per_pos == [3, 2]
    assert stats.num_accepted_tokens_per_pos == [3, 2]
    expected = {"a": [], "b": [11, 12, 13], "c": [21, 22], "d": [31, 32]}
    for client, batch in batches.items():
        frames = MsgpackEncoder(size_threshold=1).encode(batch)
        decoded = MsgpackDecoder(EngineCoreOutputs).decode(frames)
        assert [o.request_id for o in decoded.outputs] == ids[client::2]
        for i, output in enumerate(decoded.outputs):
            rows = decoded.packed_logprobs.slice_request(i)
            assert (
                rows.logprob_token_ids.flatten().tolist() == expected[output.request_id]
            )


@pytest.mark.parametrize("mode", ["wait", "keep", "abort"])
def test_user_pause_only_rejects_new_work(mode):
    import queue
    from unittest.mock import Mock

    from tests.v1.core.utils import create_requests, create_scheduler
    from vllm.v1.engine import EngineCoreRequestType
    from vllm.v1.engine.core import EngineCoreProc, EngineShutdownState

    core = object.__new__(EngineCoreProc)
    core.output_queue = queue.Queue()
    core.scheduler = create_scheduler()
    core.shutdown_state = EngineShutdownState.RUNNING
    core.engines_running = False
    core.batch_queue = None
    core.reset_mm_cache = Mock()
    core.reset_prefix_cache = Mock()
    core.reset_encoder_cache = Mock()
    core.add_request = Mock()
    assert core.pause_generation(mode) is None
    assert core.is_scheduler_paused()
    assert core.reset_mm_cache.called == (mode != "keep")
    new, cleanup, existing = create_requests(3)
    cleanup.abort_immediately = True
    core.scheduler.add_request(existing)
    for req in (existing, cleanup, new):
        core._handle_client_request(EngineCoreRequestType.ADD, (req, 0))
    assert core.add_request.call_count == (3 if mode == "keep" else 2)
    if mode != "keep":
        _, batch = core.output_queue.get_nowait()
        assert batch.finished_requests == {new.request_id}
        assert batch.outputs[0].error.retryable
    assert core.output_queue.empty()
    core.resume_scheduler()
    assert not core.is_scheduler_paused()
    core._handle_client_request(EngineCoreRequestType.ADD, (new, 0))
    core.add_request.assert_called_with(new, 0)


def _sample_rows(*ids: int) -> LogprobsLists:
    return LogprobsLists(
        np.array(ids, dtype=np.int32).reshape(-1, 1),
        -np.arange(1, len(ids) + 1, dtype=np.float32).reshape(-1, 1),
        np.ones(len(ids), dtype=np.int32),
        [0, 0],
    )


@pytest.mark.parametrize("counts", [(None, 0), (0, None)])
@pytest.mark.parametrize("queued", [True, False])
def test_streaming_delta_keeps_turn_logprobs(counts, queued):
    processor = OutputProcessor(tokenizer=None, log_stats=False)
    queue = StreamingInputOutputCollector(RequestOutputKind.DELTA, "test")

    def add_turn(count):
        req = _request([1])
        req.resumable = True
        req.sampling_params.output_kind = RequestOutputKind.DELTA
        req.sampling_params.logprobs = count
        processor.add_request(req, prompt=None, queue=queue)

    add_turn(counts[0])
    if queued:
        add_turn(counts[1])
    for token, count in enumerate(counts, 11):
        if token == 12 and not queued:
            add_turn(count)
        processor.process_outputs(
            [EngineCoreOutput("test", [token], finish_reason=FinishReason.LENGTH)],
            packed_logprobs=_sample_rows(token) if count is not None else None,
            output_offset=1,
        )

    # A delayed consumer still sees both input boundaries.
    for token, count in enumerate(counts, 11):
        choice = queue.get_nowait().outputs[0]
        assert choice.token_ids == [token]
        if count is None:
            assert choice.logprobs is None
        else:
            assert [list(row) for row in choice.logprobs] == [[token]]
    assert queue.get_nowait() is None


def test_streaming_cumulative_requires_consistent_logprobs():
    processor = OutputProcessor(tokenizer=None, log_stats=False)
    request = _request([1])
    request.resumable = True
    processor.add_request(request, prompt=None)
    processor.add_request(request, prompt=None)
    update = _request([2])
    update.resumable = True
    update.sampling_params.logprobs = None
    with pytest.raises(ValueError, match="DELTA"):
        processor.add_request(update, prompt=None)


@pytest.mark.parametrize("flat", [False, True])
def test_empty_abort_delta_does_not_repeat_samples(flat):
    processor = OutputProcessor(tokenizer=None, log_stats=False)
    queue = RequestOutputCollector(RequestOutputKind.DELTA, "test")
    request = _request([1])
    request.sampling_params.output_kind = RequestOutputKind.DELTA
    request.sampling_params.flat_logprobs = flat
    processor.add_request(request, prompt=None, queue=queue)
    processor.process_outputs(
        [EngineCoreOutput("test", [11, 12])],
        packed_logprobs=_sample_rows(11, 12),
        output_offset=1,
    )
    processor.process_outputs(
        [EngineCoreOutput("test", [], finish_reason=FinishReason.ABORT)]
    )
    choice = queue.get_nowait().outputs[0]
    assert choice.token_ids == [11, 12]
    assert len(choice.logprobs) == 2
    assert choice.cumulative_logprob == -3.0
    assert choice.finish_reason == "abort"


@pytest.mark.parametrize("flat", [True, False])
@pytest.mark.parametrize(
    "kind", [RequestOutputKind.CUMULATIVE, RequestOutputKind.DELTA]
)
def test_slow_consumer_sees_stable_turn_results(kind, flat):
    processor = OutputProcessor(tokenizer=None, log_stats=False)
    queue = StreamingInputOutputCollector(kind, "test")
    for i in (1, 2):
        request = _request([i])
        request.resumable = True
        request.sampling_params.output_kind = kind
        request.sampling_params.flat_logprobs = flat
        processor.add_request(request, prompt=None, queue=queue)
    processor.add_request(_request([0]), prompt=None, queue=queue)
    for token in (11, 12):
        processor.process_outputs(
            [EngineCoreOutput("test", [token], finish_reason=FinishReason.LENGTH)],
            packed_logprobs=_sample_rows(token),
            output_offset=1,
        )

    for turn in (1, 2):
        output = queue.get_nowait()
        assert output.finished == (turn == 2)
        assert output.prompt_token_ids == [1, 2][:turn]
        choice = output.outputs[0]
        tokens = (
            [11, 12][:turn] if kind == RequestOutputKind.CUMULATIVE else [10 + turn]
        )
        assert choice.token_ids == tokens
        assert [list(row) for row in choice.logprobs] == [[token] for token in tokens]
        assert choice.cumulative_logprob == -len(tokens)


@pytest.mark.parametrize("reason", [FinishReason.ABORT, FinishReason.ERROR])
def test_streaming_input_failure_ends_session(reason):
    processor = OutputProcessor(tokenizer=None, log_stats=False)
    queue = StreamingInputOutputCollector(RequestOutputKind.CUMULATIVE, "test")
    req = _request([1])
    req.resumable = True
    processor.add_request(req, prompt=None, queue=queue)
    result = processor.process_outputs(
        [EngineCoreOutput("test", [], finish_reason=reason)]
    )
    assert queue.get_nowait().finished
    assert result.reqs_to_abort == ["test"]
    assert "test" not in processor.request_states


@pytest.mark.parametrize("marker,forced", [(True, True), (1, False), (None, False)])
def test_responses_forced_tool_admission(monkeypatch, marker, forced):
    from types import SimpleNamespace

    from vllm.sampling_params import StructuredOutputsParams
    from vllm.v1.engine.core import EngineCore

    monkeypatch.setattr(envs, "VLLM_USE_RUST_FRONTEND", True)
    request = _request([1])
    request.external_req_id = "resp_test"
    request.sampling_params = SamplingParams(
        structured_outputs=StructuredOutputsParams(structural_tag="{}"),
        extra_args={"_revolta_forced_tools": marker, "keep": 42},
    )
    seen: list[Request] = []
    core = SimpleNamespace(
        mm_receiver_cache=None,
        request_block_hasher=None,
        structured_output_manager=SimpleNamespace(grammar_init=seen.append),
    )
    req, _ = EngineCore.preprocess_add_request(core, request)
    assert seen == [req]
    assert req.structured_output_request.forced_tools is forced
    assert req.sampling_params.extra_args == {"keep": 42}


def test_rust_encoder_budget_checks_each_item_after_shm_read(monkeypatch):
    from types import SimpleNamespace

    from vllm.exceptions import VLLMValidationError
    from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
    from vllm.v1.engine.core import EngineCore

    monkeypatch.setattr(envs, "VLLM_USE_RUST_FRONTEND", True)
    consumed = []

    def read_items(features):
        consumed.extend(features)
        return features

    core = SimpleNamespace(
        scheduler=SimpleNamespace(mm_encoder_budget=64),
        mm_receiver_cache=SimpleNamespace(get_and_update_features=read_items),
        request_block_hasher=None,
    )
    request = _request([1] * 160)
    request.mm_features = [
        MultiModalFeatureSpec(None, "image", "a", PlaceholderRange(12, 72))
    ]
    with pytest.raises(VLLMValidationError, match="72 .*budget 64"):
        EngineCore.preprocess_add_request(core, request)

    assert consumed == request.mm_features

    # The sum may exceed the cache capacity when each item fits.
    request.mm_features = [
        MultiModalFeatureSpec(None, "image", str(i), PlaceholderRange(i, 64))
        for i in (12, 88)
    ]
    req, _ = EngineCore.preprocess_add_request(core, request)
    assert len(req.mm_features) == 2


@pytest.mark.parametrize(
    ("device", "encoder_only", "expected"),
    [("cpu", True, "float32"), ("cpu", False, "float16"), ("cuda", True, "float16")],
)
def test_ready_pixel_dtype(device, encoder_only, expected):
    from threading import Event
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch

    from vllm.config import VllmConfig
    from vllm.v1.engine.core import EngineCoreProc

    core = object.__new__(EngineCoreProc)
    config = core.vllm_config = VllmConfig()
    config.device_config.device_type = device
    config.model_config = SimpleNamespace(
        dtype=torch.float16,
        max_model_len=4096,
        multimodal_config=SimpleNamespace(
            mm_encoder_only=encoder_only, allow_missing_mm_embeddings=False
        ),
    )
    core.engine_index = 0
    core.tensor_ipc_receiver = core.frontend_stats_publish_address = None
    core.lookup_stats = None

    # Stop at the READY message, before entering the socket poll loop.
    with (
        patch(
            "vllm.v1.engine.core.EngineCoreReadyResponse", side_effect=StopIteration
        ) as ready,
        pytest.raises(StopIteration),
    ):
        core.process_input_sockets([], None, b"0", Event())
    assert ready.call_args.kwargs["dtype"] == expected
    assert config.model_config.dtype == torch.float16
