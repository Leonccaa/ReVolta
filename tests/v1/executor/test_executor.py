# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import multiprocessing
import os
import sys
import time
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import suppress
from functools import partial
from threading import Event
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from vllm.distributed.device_communicators import shm_broadcast
from vllm.distributed.device_communicators.shm_broadcast import Handle, MessageQueue
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.engine.arg_utils import AsyncEngineArgs, EngineArgs
from vllm.sampling_params import SamplingParams
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.llm_engine import LLMEngine
from vllm.v1.executor import multiproc_executor as multiproc_executor_module
from vllm.v1.executor import uniproc_executor as uniproc_executor_module
from vllm.v1.executor.abstract import Executor
from vllm.v1.executor.multiproc_executor import MultiprocExecutor, WorkerProc
from vllm.v1.executor.uniproc_executor import (
    ExecutorWithExternalLauncher,
    UniProcExecutor,
)


class Mock: ...


def test_supports_async_scheduling_base_executor():
    assert Executor.supports_async_scheduling() is False


def test_supports_async_scheduling_uniproc_executor():
    assert UniProcExecutor.supports_async_scheduling() is True


def test_supports_async_scheduling_executor_with_external_launcher():
    # ExecutorWithExternalLauncher inherits from UniProcExecutor and does not
    # override supports_async_scheduling, so it should return True.
    assert ExecutorWithExternalLauncher.supports_async_scheduling() is True


def test_supports_async_scheduling_multiproc_executor():
    assert MultiprocExecutor.supports_async_scheduling() is True


def _make_mq_ready_executor(monkeypatch, context, world_size):
    monkeypatch.setattr(multiproc_executor_module, "get_mp_context", lambda: context)
    monkeypatch.setattr(multiproc_executor_module, "get_open_port", lambda: 12345)
    monkeypatch.setattr(multiproc_executor_module, "get_ip", lambda: "127.0.0.1")
    monkeypatch.setattr(
        multiproc_executor_module, "get_loopback_ip", lambda: "127.0.0.1"
    )
    monkeypatch.setenv("VLLM_CPU_OMP_THREADS_BIND", "nobind")

    executor = MultiprocExecutor.__new__(MultiprocExecutor)
    executor.monitor_workers = True
    executor.parallel_config = SimpleNamespace(
        world_size=world_size,
        local_world_size=world_size,
        nnodes_within_dp=1,
        tensor_parallel_size=world_size,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        node_rank=0,
        node_rank_within_dp=0,
        master_addr="127.0.0.1",
        numa_bind=False,
        data_parallel_rank_local=0,
        _api_process_count=1,
    )
    executor.vllm_config = SimpleNamespace(
        parallel_config=executor.parallel_config,
        kv_transfer_config=None,
        prefill_lane_config=SimpleNamespace(enabled=False),
    )
    return executor


@pytest.mark.parametrize("blocked_mq", [None, "response"])
def test_multiproc_executor_mq_ready(monkeypatch, blocked_mq):
    context = multiprocessing.get_context("fork")
    exit_worker = context.Event()

    def worker_main(*, ready_pipe, death_pipe, inherited_fds, **kwargs):
        for fd in inherited_fds:
            os.close(fd)
        with ready_pipe, death_pipe:
            ready_pipe.send(
                {
                    "status": WorkerProc.READY_STR,
                    "handle": Handle(local_reader_ranks=[0]),
                    "peer_response_handles": [],
                }
            )
            if blocked_mq is not None:
                exit_worker.wait()
                sys.exit(7)
            with suppress(EOFError):
                death_pipe.recv()

    def wait_for_mq(name, should_abort=None):
        ready = Event()
        if name == blocked_mq:
            exit_worker.set()
        else:
            ready.set()
        deadline = time.monotonic() + 2
        while not ready.wait(0.01):
            if should_abort is not None and should_abort():
                raise RuntimeError("cancelled")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"{name} MQ did not become ready")

    broadcast_mq = MagicMock()
    broadcast_mq.wait_until_ready.side_effect = partial(wait_for_mq, "broadcast")
    response_mq = MagicMock()
    response_mq.wait_until_ready.side_effect = partial(wait_for_mq, "response")
    mq_class = MagicMock(return_value=broadcast_mq)
    mq_class.create_from_handle.return_value = response_mq
    monkeypatch.setattr(multiproc_executor_module, "MessageQueue", mq_class)
    monkeypatch.setattr(WorkerProc, "worker_main", staticmethod(worker_main))

    executor = _make_mq_ready_executor(monkeypatch, context, world_size=1)
    try:
        if blocked_mq is None:
            executor._init_executor()
            assert executor.workers[0].proc.is_alive()
        else:
            with pytest.raises(RuntimeError, match=r"VllmWorker-0.*exit code 7"):
                executor._init_executor()
            assert executor.workers[0].proc.exitcode == 7
            assert executor.workers[0].death_writer.closed
    finally:
        exit_worker.set()
        executor._finalizer()


def test_multiproc_executor_mq_ready_surviving_worker(monkeypatch):
    context = multiprocessing.get_context("fork")
    exit_worker = context.Event()
    survivor_waiting = context.Event()
    worker_shutdown = context.Event()
    wait_until_ready = MessageQueue.wait_until_ready
    ensure_termination = MultiprocExecutor._ensure_worker_termination
    survivor_exitcode_before_reap = None

    def exit_after_ready(**kwargs):
        assert exit_worker.wait(5)
        os._exit(7)

    def init_worker(self, *, rank, input_shm_handle, vllm_config, **kwargs):
        self.worker = SimpleNamespace(rank=rank, shutdown=worker_shutdown.set)
        self._init_message_queues(input_shm_handle, vllm_config)
        if rank == 0:
            self.rpc_broadcast_mq.wait_until_ready = exit_after_ready

    def wait_for_mq(mq, **kwargs):
        if mq._is_local_reader:
            survivor_waiting.set()
        elif mq._is_writer and mq.n_local_reader == 2:
            assert survivor_waiting.wait(5)
            exit_worker.set()
        wait_until_ready(mq, **kwargs)

    def reap_workers(procs, retirements, reap_timeout):
        nonlocal survivor_exitcode_before_reap
        survivor = procs[1]
        # Give the survivor time to exit without signals and read its receipt
        # before the reaper can close the pipe of an already exited worker.
        survivor.join(timeout=2)
        survivor_exitcode_before_reap = survivor.exitcode
        retirements[survivor].observe()
        ensure_termination(procs, retirements, reap_timeout)

    # inproc works without OS socket binds. The contexts cannot exchange
    # READY across processes, so the real SUB waits for cancellation.
    monkeypatch.setattr(
        shm_broadcast, "get_open_zmq_ipc_path", shm_broadcast.get_open_zmq_inproc_path
    )
    monkeypatch.setenv("VLLM_MQ_MAX_CHUNK_BYTES_MB", "1")
    monkeypatch.setattr(WorkerProc, "__init__", init_worker)
    monkeypatch.setattr(MessageQueue, "wait_until_ready", wait_for_mq)
    monkeypatch.setattr(
        MultiprocExecutor, "_ensure_worker_termination", staticmethod(reap_workers)
    )

    executor = _make_mq_ready_executor(monkeypatch, context, world_size=2)
    try:
        with pytest.raises(RuntimeError, match=r"VllmWorker-0.*exit code 7"):
            executor._init_executor()
        failed, survivor = executor.workers
        assert failed.proc.exitcode == 7
        assert failed.death_writer.closed
        assert survivor.death_writer.closed
        survivor.proc.join(timeout=2)
        assert survivor.proc.exitcode == 0
        assert survivor_exitcode_before_reap == 0
        assert worker_shutdown.is_set()
        assert survivor.retirement.retired_at is not None
        assert not survivor.retirement.isolated
    finally:
        executor._finalizer()


def test_uniproc_executor_starts_ple_worker_around_model_load(monkeypatch):
    """TP1 must not silently wait for a PLE process that was never spawned."""
    driver_worker = MagicMock()
    monkeypatch.setattr(
        uniproc_executor_module,
        "WorkerWrapperBase",
        MagicMock(return_value=driver_worker),
    )
    monkeypatch.setattr(uniproc_executor_module.envs, "VLLM_PLE_CPU_OFFLOAD", True)
    monkeypatch.setattr(
        uniproc_executor_module.envs,
        "VLLM_SM70_QWEN38_HYBRID_PLE",
        False,
    )
    monkeypatch.setattr(
        uniproc_executor_module.envs,
        "VLLM_ELASTIC_EP_SCALE_UP_LAUNCH",
        False,
    )
    monkeypatch.setattr(
        uniproc_executor_module,
        "set_worker_net_device",
        lambda *args: None,
    )
    monkeypatch.setattr(uniproc_executor_module, "current_platform", MagicMock())

    executor = UniProcExecutor.__new__(UniProcExecutor)
    executor.vllm_config = object()
    monkeypatch.setattr(executor, "_distributed_args", lambda: ("local://", 0, 0))

    executor._init_executor()

    assert [call[0] for call in driver_worker.method_calls] == [
        "init_worker",
        "init_device",
        "spawn_ple_offload",
        "load_model",
        "wait_ple_offload_ready",
    ]


def test_uniproc_executor_delays_hybrid_ple_spawn(monkeypatch):
    driver_worker = MagicMock()
    monkeypatch.setattr(
        uniproc_executor_module,
        "WorkerWrapperBase",
        MagicMock(return_value=driver_worker),
    )
    monkeypatch.setattr(uniproc_executor_module.envs, "VLLM_PLE_CPU_OFFLOAD", True)
    monkeypatch.setattr(
        uniproc_executor_module.envs,
        "VLLM_SM70_QWEN38_HYBRID_PLE",
        True,
    )
    monkeypatch.setattr(
        uniproc_executor_module.envs,
        "VLLM_ELASTIC_EP_SCALE_UP_LAUNCH",
        False,
    )
    monkeypatch.setattr(
        uniproc_executor_module,
        "set_worker_net_device",
        lambda *args: None,
    )
    monkeypatch.setattr(uniproc_executor_module, "current_platform", MagicMock())

    executor = UniProcExecutor.__new__(UniProcExecutor)
    executor.vllm_config = object()
    monkeypatch.setattr(executor, "_distributed_args", lambda: ("local://", 0, 0))

    executor._init_executor()

    assert [call[0] for call in driver_worker.method_calls] == [
        "init_worker",
        "init_device",
        "prepare_ple_offload_spawn",
        "load_model",
        "spawn_ple_offload",
        "wait_ple_offload_ready",
    ]


class CustomMultiprocExecutor(MultiprocExecutor):
    def collective_rpc(
        self,
        method: str | Callable,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        non_block: bool = False,
        unique_reply_rank: int | None = None,
        kv_output_aggregator: KVOutputAggregator = None,
    ) -> Any | list[Any] | Future[Any | list[Any]]:
        # Drop marker to show that this was run
        with open(".marker", "w"):
            ...
        return super().collective_rpc(
            method,
            timeout,
            args,
            kwargs,
            non_block,
            unique_reply_rank,
            kv_output_aggregator,
        )


CustomMultiprocExecutorAsync = CustomMultiprocExecutor
MODEL = "Qwen/Qwen3-0.6B"


def test_custom_executor_type_checking():
    with pytest.raises(ValueError):
        engine_args = EngineArgs(
            model=MODEL,
            gpu_memory_utilization=0.2,
            max_model_len=8192,
            distributed_executor_backend=Mock,
        )
        LLMEngine.from_engine_args(engine_args)
    with pytest.raises(ValueError):
        engine_args = AsyncEngineArgs(
            model=MODEL,
            gpu_memory_utilization=0.2,
            max_model_len=8192,
            distributed_executor_backend=Mock,
        )
        AsyncLLM.from_engine_args(engine_args)


@pytest.mark.parametrize(
    "distributed_executor_backend",
    [
        CustomMultiprocExecutor,
        "tests.v1.executor.test_executor.CustomMultiprocExecutor",
    ],
)
def test_custom_executor(distributed_executor_backend, tmp_path):
    cwd = os.path.abspath(".")
    os.chdir(tmp_path)
    try:
        assert not os.path.exists(".marker")

        engine_args = EngineArgs(
            model=MODEL,
            gpu_memory_utilization=0.2,
            max_model_len=8192,
            distributed_executor_backend=distributed_executor_backend,
            enforce_eager=True,  # reduce test time
        )
        engine = LLMEngine.from_engine_args(engine_args)
        sampling_params = SamplingParams(max_tokens=1)

        engine.add_request("0", "foo", sampling_params)
        engine.step()

        assert os.path.exists(".marker")
    finally:
        os.chdir(cwd)


@pytest.mark.parametrize(
    "distributed_executor_backend",
    [
        CustomMultiprocExecutorAsync,
        "tests.v1.executor.test_executor.CustomMultiprocExecutorAsync",
    ],
)
def test_custom_executor_async(distributed_executor_backend, tmp_path):
    cwd = os.path.abspath(".")
    os.chdir(tmp_path)
    try:
        assert not os.path.exists(".marker")

        engine_args = AsyncEngineArgs(
            model=MODEL,
            gpu_memory_utilization=0.2,
            max_model_len=8192,
            distributed_executor_backend=distributed_executor_backend,
            enforce_eager=True,  # reduce test time
        )
        engine = AsyncLLM.from_engine_args(engine_args)
        sampling_params = SamplingParams(max_tokens=1)

        async def t():
            stream = engine.generate(
                request_id="0", prompt="foo", sampling_params=sampling_params
            )
            async for x in stream:
                ...

        asyncio.run(t())

        assert os.path.exists(".marker")
    finally:
        os.chdir(cwd)
