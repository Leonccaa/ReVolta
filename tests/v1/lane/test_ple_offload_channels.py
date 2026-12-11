# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PLE offload with one channel per execution lane (CPU only)."""

import queue
import sys
import threading
import time
from types import ModuleType, SimpleNamespace

import msgspec
import pytest
import torch
import zmq

from vllm.model_executor.layers import ple_offload_layer
from vllm.v1.ple_offload import worker as ple_worker
from vllm.v1.ple_offload.protocol import (
    _PLE_OFFLOAD_REQUEST_DECODER,
    LANE_CHANNEL,
    MAIN_CHANNEL,
    PleOffloadChannelBuffers,
    PleOffloadRegistration,
    PleOffloadRequest,
)

DIM = 3


def test_request_without_channel_decodes_as_main():
    class _Old(msgspec.Struct):  # The request before channels existed.
        dp_rank: int
        num_tokens: int
        num_reqs: int

    old = msgspec.msgpack.encode(_Old(dp_rank=1, num_tokens=7, num_reqs=2))
    request = _PLE_OFFLOAD_REQUEST_DECODER.decode(old)
    assert request == PleOffloadRequest(1, 7, 2)
    assert request.channel == MAIN_CHANNEL

    lane = PleOffloadRequest(1, 7, 1, channel=LANE_CHANNEL)
    decoded = _PLE_OFFLOAD_REQUEST_DECODER.decode(msgspec.msgpack.encode(lane))
    assert decoded.channel == LANE_CHANNEL


def _inputs(ids: list[int]) -> SimpleNamespace:
    return SimpleNamespace(
        input_ids_buf=torch.tensor(ids, dtype=torch.int32),
        query_start_loc_buf=torch.tensor([0, len(ids)], dtype=torch.int32),
        ngram_context_buf=None,
    )


def test_registration_adds_lane_channel(monkeypatch):
    runner = ple_worker.PleOffloadRunner.__new__(ple_worker.PleOffloadRunner)
    runner.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=1, tensor_parallel_size=2),
        model_config=SimpleNamespace(
            dtype=torch.float32, hf_text_config=SimpleNamespace(ple_embed_dim=DIM)
        ),
    )
    runner._layers = {"ple": SimpleNamespace(get_offload_output_dtype=lambda d: d)}
    runner._worker_targets, runner._pinned_bufs, runner._input_bufs = {}, {}, {}

    def channel_fields(rows: int, fill: int) -> dict:
        return dict(
            gpu_output_buffers={"ple": torch.empty(rows, DIM)},
            sem_flag_tensors={"ple": torch.zeros(1, dtype=torch.int32)},
            input_ids_buf=torch.full((rows,), fill, dtype=torch.int32),
            query_start_loc_buf=torch.zeros(rows + 1, dtype=torch.int32),
            ngram_context_buf=None,
        )

    registrations = [
        PleOffloadRegistration(
            worker_id=tp,
            tp_rank=tp,
            dp_rank=0,
            **channel_fields(8, 0),
            lane=PleOffloadChannelBuffers(**channel_fields(4, 1)),
        )
        for tp in range(2)
    ]
    socket = SimpleNamespace(
        poll=lambda timeout: zmq.POLLIN, recv=iter(registrations).__next__
    )
    real_empty = torch.empty
    monkeypatch.setattr(
        ple_worker, "ForkingPickler", SimpleNamespace(loads=lambda x: x)
    )
    monkeypatch.setattr(
        ple_worker.torch,
        "empty",
        lambda *a, **k: real_empty(
            *a, **{n: v for n, v in k.items() if n != "pin_memory"}
        ),
    )
    monkeypatch.setattr(ple_worker.torch.cuda, "Stream", lambda **_: object())
    monkeypatch.setattr(
        ple_worker.CpuGpuSemaphore, "from_ipc_tensor", lambda t: SimpleNamespace(t=t)
    )

    runner.accept_registrations(socket, len(registrations), threading.Event())

    main, lane = (0, MAIN_CHANNEL), (0, LANE_CHANNEL)
    assert set(runner._worker_targets) == set(runner._input_bufs) == {main, lane}
    for key, registered in ((main, registrations[0]), (lane, registrations[0].lane)):
        targets = runner._worker_targets[key]["ple"]
        assert [t.tp_rank for t in targets] == [0, 1]
        assert targets[0].gpu_output_buffer is registered.gpu_output_buffers["ple"]
    assert runner._input_bufs[lane].input_ids_buf[0].item() == 1
    # The worker's staging for the lane is one lane chunk, not a full batch.
    assert runner._pinned_bufs[main]["ple"].shape == (8, DIM)
    assert runner._pinned_bufs[lane]["ple"].shape == (4, DIM)


class _Layer:
    """Writes each token ID into its result row and records the call order."""

    def __init__(self, name: str, events: list, on_call=None):
        self.name, self.events, self.on_call = name, events, on_call

    def forward_impl(self, hidden, ids, qsl, ngram, output_buffer):
        self.events.append((self.name, int(ids[0])))
        output_buffer[: ids.numel()].copy_(ids[:, None].expand(-1, DIM))
        if self.on_call is not None:
            self.on_call(self.name, int(ids[0]))
        return output_buffer[: ids.numel()]


def _runner(layers: dict, keys_and_ids: dict) -> ple_worker.PleOffloadRunner:
    """A runner with mapped (CPU) result targets for each (dp, channel)."""
    runner = ple_worker.PleOffloadRunner.__new__(ple_worker.PleOffloadRunner)
    runner._clamp_input_ids = False
    runner._layers = layers
    runner._worker_targets, runner._pinned_bufs, runner._input_bufs = {}, {}, {}
    for key, ids in keys_and_ids.items():
        runner._input_bufs[key] = _inputs(ids)
        runner._worker_targets[key] = {}
        runner._pinned_bufs[key] = {}
        for name in layers:
            out = torch.full((8, DIM), -1, dtype=torch.int32)
            flag = torch.zeros(16, dtype=torch.int32)
            runner._worker_targets[key][name] = [
                ple_worker.PleOffloadOutputTarget(
                    tp_rank=0,
                    gpu_output_buffer=None,
                    sem=SimpleNamespace(flag_tensor=flag),
                    copy_stream=None,
                    cpu_output_buffer=out,
                )
            ]
            runner._pinned_bufs[key][name] = out
    return runner


def _result(runner, key, name="ple0") -> torch.Tensor:
    return runner._worker_targets[key][name][0].cpu_output_buffer


def _assert_lane_result_in_lane_buffer(runner, lane_request) -> None:
    runner._handle_requests([PleOffloadRequest(0, 2, 1), lane_request])
    main, lane = (0, MAIN_CHANNEL), (0, LANE_CHANNEL)
    assert _result(runner, main)[:2, 0].tolist() == [10, 11]
    assert _result(runner, lane)[:3, 0].tolist() == [20, 21, 22]


def test_same_round_main_and_lane_requests_are_both_served():
    events: list = []
    layers = {"ple0": _Layer("ple0", events)}
    runner = _runner(layers, {(0, 0): [10, 11], (0, 1): [20, 21, 22]})
    _assert_lane_result_in_lane_buffer(
        runner, PleOffloadRequest(0, 3, 1, channel=LANE_CHANNEL)
    )
    assert events == [("ple0", 10), ("ple0", 20)]


def test_lane_request_sent_on_main_channel_is_caught():
    # Reverse check: the routing assertion must notice a lane request that
    # names channel 0 (its result would go to the main channel).
    layers = {"ple0": _Layer("ple0", [])}
    runner = _runner(layers, {(0, 0): [10, 11], (0, 1): [20, 21, 22]})
    with pytest.raises(AssertionError):
        _assert_lane_result_in_lane_buffer(runner, PleOffloadRequest(0, 3, 1))


class _Socket:
    """Delivers queued messages to recv(NOBLOCK), like a drained ZMQ socket."""

    def __init__(self):
        self.messages: queue.SimpleQueue[bytes] = queue.SimpleQueue()

    def recv(self, flags=0):
        assert flags == zmq.NOBLOCK
        try:
            return self.messages.get_nowait()
        except queue.Empty:
            raise zmq.Again() from None


def test_main_request_arriving_mid_lane_runs_before_next_lane_layer():
    events: list = []
    socket = _Socket()

    def main_arrives(name, first_id):
        if (name, first_id) == ("ple0", 20):
            socket.messages.put(msgspec.msgpack.encode(PleOffloadRequest(0, 2, 1)))

    layers = {
        name: _Layer(name, events, main_arrives) for name in ("ple0", "ple1", "ple2")
    }
    runner = _runner(layers, {(0, 0): [10, 11], (0, 1): [20, 21, 22]})
    runner._handle_requests([PleOffloadRequest(0, 3, 1, channel=LANE_CHANNEL)], socket)
    assert events == [
        ("ple0", 20),
        ("ple0", 10),
        ("ple1", 10),
        ("ple2", 10),
        ("ple1", 20),
        ("ple2", 20),
    ]
    for name in layers:
        assert _result(runner, (0, 0), name)[:2, 0].tolist() == [10, 11]
        assert _result(runner, (0, 1), name)[:3, 0].tolist() == [20, 21, 22]


def test_wait_reads_the_runner_io_slot(monkeypatch):
    calls = []
    monkeypatch.setattr(
        torch.ops.vllm, "ple_offload_wait", lambda *args: calls.append(args)
    )

    class Placeholder(ple_offload_layer.PleOffloadLayer):
        def forward_impl(self, hidden_states, input_ids, *args, **kwargs):
            raise AssertionError("an offloaded layer only waits")

    layer = Placeholder.__new__(Placeholder)
    torch.nn.Module.__init__(layer)
    main_flag, main_out = torch.zeros(1), torch.zeros(4, DIM)
    layer.setup_cross_process_offload(main_out, SimpleNamespace(flag_tensor=main_flag))
    layer._offload_slot = 1
    hidden = torch.zeros(2, DIM)

    assert layer.wait_offloaded_output(hidden, 2).data_ptr() == main_out.data_ptr()
    assert calls[-1][:2] == (main_flag, main_out)

    lane_flags = (torch.zeros(1), torch.ones(1))
    lane_outs = (torch.zeros(4, DIM), torch.ones(4, DIM))
    io = (lane_flags, lane_outs, (None, None))
    result = layer.wait_offloaded_output(hidden, 2, io)
    assert calls[-1][0] is lane_flags[1] and calls[-1][1] is lane_outs[1]
    assert result.data_ptr() == lane_outs[1].data_ptr() and result.shape[0] == 2


def _channel(monkeypatch, index: int):
    """A bare connector channel. The CPU test environment may lack the CUDA
    driver bindings, which the channel paths tested here do not call."""
    try:
        import cuda.bindings  # noqa: F401
    except ImportError:
        bindings = ModuleType("cuda.bindings")
        bindings.driver = ModuleType("cuda.bindings.driver")  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "cuda", ModuleType("cuda"))
        monkeypatch.setitem(sys.modules, "cuda.bindings", bindings)
        monkeypatch.setitem(sys.modules, "cuda.bindings.driver", bindings.driver)
    from vllm.v1.ple_offload.connector import _Channel

    channel = _Channel.__new__(_Channel)
    channel.index, channel.dp_rank, channel.tp_rank = index, 0, 0
    return channel


def test_lane_channel_requests_carry_its_channel(monkeypatch):
    channel = _channel(monkeypatch, LANE_CHANNEL)
    channel._uses_cuda_inputs = False
    channel._request_queue = queue.Queue(maxsize=1)
    channel._launch(num_reqs=1, num_tokens=3)
    pending = channel._request_queue.get_nowait()
    assert pending.request == PleOffloadRequest(0, 3, 1, channel=LANE_CHANNEL)


def test_lane_channel_waits_on_the_cpu_for_its_results(monkeypatch):
    from vllm.model_executor.kernels.ple.host_result import publish_host_flag
    from vllm.v1.ple_offload import connector

    monkeypatch.setattr(connector.envs, "VLLM_SM70_QWEN38_HYBRID_PLE", False)
    flag = torch.zeros(16, dtype=torch.int32).share_memory_()
    lane = _channel(monkeypatch, LANE_CHANNEL)
    lane.host_result_regions = {"ple": SimpleNamespace(flag=flag)}
    published = threading.Event()

    def publish():
        published.set()
        publish_host_flag(flag)

    # The worker publishes some time after the request is queued.
    monkeypatch.setattr(
        lane,
        "_launch",
        lambda num_reqs, num_tokens: threading.Timer(0.05, publish).start(),
    )
    lane.prepare_forward(1, 3, dummy_run=False)
    assert published.is_set() and flag[0].item() == 1

    # The main path keeps waiting on its stream, where the forward overlaps.
    main = _channel(monkeypatch, MAIN_CHANNEL)
    monkeypatch.setattr(main, "_launch", lambda num_reqs, num_tokens: None)
    main.prepare_forward(1, 3, dummy_run=False)


def test_lane_rank_keeps_a_result_published_before_it_arrives(monkeypatch):
    """TP rank 0 sends the lane request; the worker publishes every rank's
    results. A rank that reaches prepare_forward later than that must take
    the result as it is, not reset it and wait for one that never comes."""
    lane = _channel(monkeypatch, LANE_CHANNEL)  # before importing the connector
    from vllm.model_executor.kernels.ple.host_result import publish_host_flag
    from vllm.v1.ple_offload import connector

    monkeypatch.setattr(connector.envs, "VLLM_SM70_QWEN38_HYBRID_PLE", False)
    flags = [torch.zeros(16, dtype=torch.int32).share_memory_() for _ in range(2)]
    lane.tp_rank = 1
    lane.host_result_regions = {
        f"ple{i}": SimpleNamespace(flag=flag) for i, flag in enumerate(flags)
    }
    lane._request_queue = queue.Queue(maxsize=1)
    # Rank 0's request was served before this rank arrived.
    for flag in flags:
        publish_host_flag(flag)

    done = threading.Event()

    def forward():
        lane.prepare_forward(1, 3, dummy_run=False)
        done.set()

    threading.Thread(target=forward, daemon=True).start()
    assert done.wait(timeout=5), "the lane rank lost a result published early"
    assert [f[0].item() for f in flags] == [1, 1]
    assert lane._request_queue.empty()  # only rank 0 sends the request


def _async_channel(monkeypatch, index: int, depth: int):
    """A channel with MRV2 (CUDA-input) staging and ``depth`` D2H events."""
    channel = _channel(monkeypatch, index)
    channel._uses_cuda_inputs = True
    channel._request_queue = queue.Queue(maxsize=depth)
    channel._d2h_event_pool = queue.Queue(maxsize=depth)
    for i in range(depth):
        channel._d2h_event_pool.put_nowait(f"event{i}")
    monkeypatch.setattr(channel, "_enqueue_cuda_inputs", lambda request, event: None)
    return channel


def test_lane_chunks_beyond_the_event_pool_wait_for_a_returned_event(monkeypatch):
    depth, num_chunks = 2, 7
    channel = _async_channel(monkeypatch, LANE_CHANNEL, depth)
    sent: list[int] = []

    def request_thread():
        # As _process_request: send the request, then return its event.
        for _ in range(num_chunks):
            pending = channel._request_queue.get()
            time.sleep(0.01)
            sent.append(pending.request.num_tokens)
            channel._d2h_event_pool.put_nowait(pending.d2h_done_event)

    thread = threading.Thread(target=request_thread, daemon=True)
    thread.start()
    for i in range(num_chunks):
        channel._launch(num_reqs=1, num_tokens=300 + i)
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert sent == [300 + i for i in range(num_chunks)]
    assert channel._d2h_event_pool.qsize() == depth


def test_main_channel_still_refuses_more_batches_than_events(monkeypatch):
    channel = _async_channel(monkeypatch, MAIN_CHANNEL, depth=1)
    channel._launch(num_reqs=1, num_tokens=4)
    with pytest.raises(RuntimeError, match="concurrent batches"):
        channel._launch(num_reqs=1, num_tokens=4)
