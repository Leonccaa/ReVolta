# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import multiprocessing
import os
import pickle
import queue
import signal
import threading
import time
import traceback
import weakref
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, InvalidStateError
from contextlib import suppress
from dataclasses import dataclass
from enum import Enum, auto
from functools import cached_property, partial
from multiprocessing import util as mp_util
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from multiprocessing.synchronize import Lock as LockType
from threading import Thread
from typing import Any, cast

import cloudpickle
import torch

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed import destroy_distributed_environment, destroy_model_parallel
from vllm.distributed.device_communicators.shm_broadcast import Handle, MessageQueue
from vllm.distributed.ec_transfer.ec_connector.utils import ECOutputAggregator
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.distributed.parallel_state import (
    get_dcp_group,
    get_dp_group,
    get_ep_group,
    get_inner_dp_world_group,
    get_pcp_group,
    get_pp_group,
    get_tp_group,
    model_parallel_is_initialized,
)
from vllm.distributed.shutdown import ShutdownIncompleteError
from vllm.envs import enable_envs_cache
from vllm.logger import init_logger
from vllm.model_executor.layers.ple_offload_layer import ple_offload_enabled
from vllm.platforms import current_platform
from vllm.tracing import instrument, maybe_init_worker_tracer
from vllm.utils import numa_utils
from vllm.utils.network_utils import (
    get_distributed_init_method,
    get_ip,
    get_loopback_ip,
    get_open_port,
)
from vllm.utils.ompmultiprocessing import OMPProcessManager
from vllm.utils.process_reaping import (
    ProcessRetirement,
    notify_process_retired,
    process_reap_timeout,
    reap_processes,
)
from vllm.utils.system_utils import (
    _maybe_force_spawn,
    decorate_logs,
    get_mp_context,
    set_malloc_mmap_threshold,
    set_process_title,
)
from vllm.utils.watch_dog import get_watch_dog, start_watch_dog
from vllm.v1.core.sched.lane import LaneReportAggregator
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.executor.abstract import Executor, FailureCallback
from vllm.v1.executor.vllm_net_devices import set_worker_net_device
from vllm.v1.outputs import AsyncModelRunnerOutput, DraftTokenIds, ModelRunnerOutput
from vllm.v1.worker.worker_base import WorkerWrapperBase

logger = init_logger(__name__)


class FutureWrapper(Future):
    def __init__(
        self,
        futures_queue: deque["FutureWrapper"],
        get_response: Callable[[], Any],
        aggregate: Callable = lambda x: x,
    ):
        self.futures_queue = futures_queue
        self.get_response = get_response
        self.aggregate = aggregate
        super().__init__()
        self.futures_queue.appendleft(self)

    def result(self, timeout=None):
        if timeout is not None:
            raise RuntimeError("timeout not implemented")

        # Drain any futures ahead of us in the queue.
        while not self.done():
            future = self.futures_queue.pop()
            future._wait_for_response()
        return super().result()

    def _wait_for_response(self):
        try:
            response = self.aggregate(self.get_response())
            with suppress(InvalidStateError):
                self.set_result(response)
        except Exception as e:
            with suppress(InvalidStateError):
                self.set_exception(e)


class MultiprocExecutor(Executor):
    supports_pp: bool = True
    _defer_worker_reap: bool = False
    _finalizer: Callable[[], object]

    def __init__(self, vllm_config: VllmConfig, monitor_workers: bool = True):
        self._shutdown_lock = threading.Lock()
        self.monitor_workers = monitor_workers
        super().__init__(vllm_config)

    def _init_executor(self) -> None:
        # Shut the workers down when this process exits. In a multiprocessing
        # child such as the engine core, atexit does not run, and the exit
        # joins the workers, which ignore SIGTERM once ready and leave only on
        # the death pipe: a Finalize with an exit priority runs before that join.
        self._finalizer = mp_util.Finalize(self, self.shutdown, exitpriority=0)
        self.is_failed = False
        self.failure_callback: FailureCallback | None = None

        tp_size, pp_size, pcp_size = self._get_parallel_sizes()
        assert self.world_size == tp_size * pp_size * pcp_size, (
            f"world_size ({self.world_size}) must be equal to the "
            f"tensor_parallel_size ({tp_size}) x pipeline"
            f"_parallel_size ({pp_size}) x prefill_context"
            f"_parallel_size ({pcp_size}). "
        )

        set_multiprocessing_worker_envs()

        # use the loopback address get_loopback_ip() for communication.
        distributed_init_method = get_distributed_init_method(
            get_loopback_ip(), get_open_port()
        )
        self.rpc_broadcast_mq: MessageQueue | None = None
        scheduler_output_handle: Handle | None = None
        # Initialize worker and set up message queues for SchedulerOutputs
        # and ModelRunnerOutputs
        if self.parallel_config.node_rank_within_dp == 0:
            # For leader node within each dp rank,
            # each dp will have its own leader multiproc executor.
            max_chunk_bytes = envs.VLLM_MQ_MAX_CHUNK_BYTES_MB * 1024 * 1024
            mq_connect_ip = get_ip()
            logger.info(
                "DP group leader: node_rank=%d, node_rank_within_dp=%d, "
                "master_addr=%s, mq_connect_ip=%s (local), "
                "world_size=%d, local_world_size=%d",
                self.parallel_config.node_rank,
                self.parallel_config.node_rank_within_dp,
                self.parallel_config.master_addr,
                mq_connect_ip,
                self.world_size,
                self.local_world_size,
            )
            self.rpc_broadcast_mq = MessageQueue(
                self.world_size,
                self.local_world_size,
                max_chunk_bytes=max_chunk_bytes,
                connect_ip=mq_connect_ip,
            )
            scheduler_output_handle = self.rpc_broadcast_mq.export_handle()
        # Create workers
        context = get_mp_context()
        shared_worker_lock = context.Lock()
        # One writer per rank. The core's input poller reads these separately
        # from the ordered RPC response queues, including while a batch runs.
        self.lane_readers: list[Connection] = []
        local_lane = (
            self.vllm_config.prefill_lane_config.enabled
            and self.local_world_size == self.world_size
        )
        unready_workers: list[UnreadyWorkerProcHandle] = []
        success = False
        try:
            global_start_rank = (
                self.local_world_size * self.parallel_config.node_rank_within_dp
            )
            # When using fork, keep track of socket file descriptors that are
            # inherited by the worker, so that we can close them in subsequent
            # workers
            inherited_fds: list[int] | None = (
                [] if context.get_start_method() == "fork" else None
            )

            # For CPU backend only, to setup OpenMP threads affinity
            cpu_omp_manager = OMPProcessManager(self.vllm_config)
            for local_rank in range(self.local_world_size):
                global_rank = global_start_rank + local_rank
                is_driver_worker = self._is_driver_worker(global_rank)
                lane_writer = None
                if local_lane:
                    reader, lane_writer = context.Pipe(duplex=False)
                    self.lane_readers.append(reader)
                    if inherited_fds is not None:
                        inherited_fds.append(reader.fileno())
                with cpu_omp_manager.configure_omp_envs(
                    rank=global_rank, local_rank=local_rank
                ):
                    unready_worker_handle = WorkerProc.make_worker_process(
                        vllm_config=self.vllm_config,
                        local_rank=local_rank,
                        rank=global_rank,
                        distributed_init_method=distributed_init_method,
                        input_shm_handle=scheduler_output_handle,
                        shared_worker_lock=shared_worker_lock,
                        is_driver_worker=is_driver_worker,
                        inherited_fds=inherited_fds,
                        lane_writer=lane_writer,
                    )
                if lane_writer is not None:
                    lane_writer.close()
                unready_workers.append(unready_worker_handle)
                if inherited_fds is not None:
                    inherited_fds.append(unready_worker_handle.death_writer.fileno())
                    inherited_fds.append(unready_worker_handle.ready_pipe.fileno())
                    assert unready_worker_handle.retirement is not None
                    inherited_fds.append(
                        unready_worker_handle.retirement.reader.fileno()
                    )

            # Workers must be created before wait_for_ready to avoid
            # deadlock, since worker.init_device() does a device sync.

            # Wait for all local workers to be ready.
            self.workers = WorkerProc.wait_for_ready(unready_workers)

            workers_by_sentinel = {
                worker.proc.sentinel: worker.proc for worker in self.workers
            }

            def abort_if_worker_exited() -> bool:
                exited = multiprocessing.connection.wait(workers_by_sentinel, timeout=0)
                if exited:
                    proc = workers_by_sentinel[exited[0]]
                    # The sentinel is ready. Join to collect the exit code.
                    proc.join()
                    raise RuntimeError(
                        f"Worker {proc.name} exited during MQ readiness handshake "
                        f"with exit code {proc.exitcode}"
                    )
                return False

            self.response_mqs = []
            # Only leader node have remote response mqs
            if self.parallel_config.node_rank_within_dp == 0:
                for rank in range(self.world_size):
                    if rank < self.local_world_size:
                        local_message_queue = self.workers[rank].worker_response_mq
                        assert local_message_queue is not None
                        self.response_mqs.append(local_message_queue)
                    else:
                        remote_message_queue = self.workers[0].peer_worker_response_mqs[
                            rank
                        ]
                        assert remote_message_queue is not None
                        self.response_mqs.append(remote_message_queue)

            # Ensure message queues are ready. Will deadlock if re-ordered
            # Must be kept consistent with the WorkerProc.

            # Wait for all input mqs to be ready.
            if self.rpc_broadcast_mq is not None:
                self.rpc_broadcast_mq.wait_until_ready(
                    should_abort=abort_if_worker_exited
                )
            # Wait for all remote response mqs to be ready.
            for response_mq in self.response_mqs:
                response_mq.wait_until_ready(should_abort=abort_if_worker_exited)

            # Leave startup failure cleanup to this thread until the handshake ends.
            abort_if_worker_exited()
            if self.monitor_workers:
                self.start_worker_monitor()

            self.futures_queue = deque[FutureWrapper]()

            self._post_init_executor()

            success = True
        finally:
            if not success:
                # Clean up the worker procs if there was a failure.
                # Close death_writers first to signal workers to exit
                for uw in unready_workers:
                    if uw.death_writer is not None:
                        uw.death_writer.close()
                        uw.death_writer = None
                self._ensure_worker_termination(
                    [uw.proc for uw in unready_workers],
                    {
                        uw.proc: uw.retirement
                        for uw in unready_workers
                        if uw.retirement is not None
                    },
                    process_reap_timeout(getattr(self, "vllm_config", None)),
                )

        self.output_rank = self._get_output_rank()

    def _get_parallel_sizes(self) -> tuple[int, int, int]:
        self.world_size = self.parallel_config.world_size
        assert self.world_size % self.parallel_config.nnodes_within_dp == 0, (
            f"global world_size ({self.parallel_config.world_size}) must be "
            f"divisible by nnodes_within_dp "
            f"({self.parallel_config.nnodes_within_dp}). "
        )
        self.local_world_size = self.parallel_config.local_world_size
        tp_size = self.parallel_config.tensor_parallel_size
        pp_size = self.parallel_config.pipeline_parallel_size
        pcp_size = self.parallel_config.prefill_context_parallel_size
        return tp_size, pp_size, pcp_size

    def _post_init_executor(self) -> None:
        pass

    def _is_driver_worker(self, rank: int) -> bool:
        return rank % self.parallel_config.tensor_parallel_size == 0

    def start_worker_monitor(self, inline=False) -> None:
        workers = self.workers
        self_ref = weakref.ref(self)

        # Monitors worker process liveness. If any die unexpectedly,
        # logs an error, shuts down the executor and invokes the failure
        # callback to inform the engine.
        def monitor_workers():
            sentinels = [h.proc.sentinel for h in workers]
            died = multiprocessing.connection.wait(sentinels)
            _self = self_ref()
            if not _self or getattr(_self, "shutting_down", False):
                return
            _self.is_failed = True
            proc_name = next(h.proc.name for h in workers if h.proc.sentinel == died[0])
            # Wake an RPC waiting on the workers' responses before reaping:
            # a peer stuck in a collective may need a kill, and if the reap
            # fails the queues are never shut down, so the wait would run to
            # the RPC timeout.
            for h in workers:
                if h.worker_response_mq is not None:
                    h.worker_response_mq.shutdown()
            try:
                _self.shutdown()
            finally:
                # A failed reap must still wake the engine's failure path.
                callback = _self.failure_callback
                if callback is not None:
                    _self.failure_callback = None
                    callback()
                logger.error("Worker proc %s died unexpectedly.", proc_name)

        if not inline:
            Thread(
                target=monitor_workers, daemon=True, name="MultiprocWorkerMonitor"
            ).start()
            return

        monitor_workers()

    def register_failure_callback(self, callback: FailureCallback):
        if self.is_failed:
            callback()
        else:
            self.failure_callback = callback

    def execute_model(  # type: ignore[override]
        self, scheduler_output: SchedulerOutput, non_block: bool = False
    ) -> ModelRunnerOutput | None | Future[ModelRunnerOutput | None]:
        return self.collective_rpc(
            "execute_model",
            args=(scheduler_output,),
            unique_reply_rank=self.output_rank,
            non_block=non_block,
            timeout=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS,
            kv_output_aggregator=self.kv_output_aggregator,
            ec_output_aggregator=self.ec_output_aggregator,
            lane_output_aggregator=self.lane_output_aggregator,
        )

    def sample_tokens(  # type: ignore[override]
        self, grammar_output: GrammarOutput | None, non_block: bool = False
    ) -> ModelRunnerOutput | Future[ModelRunnerOutput]:
        return self.collective_rpc(
            "sample_tokens",
            args=(grammar_output,),
            unique_reply_rank=self.output_rank,
            non_block=non_block,
            timeout=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS,
            kv_output_aggregator=self.kv_output_aggregator,
            ec_output_aggregator=self.ec_output_aggregator,
            lane_output_aggregator=self.lane_output_aggregator,
        )

    def execute_dummy_batch(self) -> None:
        self.collective_rpc("execute_dummy_batch", unique_reply_rank=self.output_rank)

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        # OPTIMIZATION: Get output only from a single worker (output_rank)
        return self.collective_rpc(
            "take_draft_token_ids", unique_reply_rank=self.output_rank
        )

    def collective_rpc(  # type: ignore[override]
        self,
        method: str | Callable,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        non_block: bool = False,
        unique_reply_rank: int | None = None,
        kv_output_aggregator: KVOutputAggregator | None = None,
        ec_output_aggregator: ECOutputAggregator | None = None,
        lane_output_aggregator: LaneReportAggregator | None = None,
    ) -> Any:
        """Returns single result if unique_reply_rank and/or an output
        aggregator is provided, otherwise list."""
        assert self.rpc_broadcast_mq is not None, (
            "collective_rpc should not be called on follower node"
        )
        if self.is_failed:
            raise RuntimeError("Executor failed.")

        deadline = None if timeout is None else time.monotonic() + timeout
        kwargs = kwargs or {}

        aggregators = [
            a
            for a in (
                kv_output_aggregator,
                ec_output_aggregator,
                lane_output_aggregator,
            )
            if a
        ]
        aggregate: Callable[[Any], Any]
        if aggregators:
            output_rank = None

            def _aggregate(outputs: Any) -> Any:
                # Each aggregator merges its own connector's output onto
                # outputs[output_rank] in place and returns it, so chaining is safe.
                rank = unique_reply_rank or 0
                result = outputs[rank]
                for a in aggregators:
                    result = a.aggregate(outputs, output_rank=rank)
                return result

            aggregate = _aggregate
        else:
            output_rank = unique_reply_rank
            aggregate = lambda x: x

        if isinstance(method, str):
            send_method = method
        else:
            send_method = cloudpickle.dumps(method, protocol=pickle.HIGHEST_PROTOCOL)
        self.rpc_broadcast_mq.enqueue((send_method, args, kwargs, output_rank))

        response_mqs: Sequence[MessageQueue] = self.response_mqs
        if output_rank is not None:
            response_mqs = (response_mqs[output_rank],)

        def get_response():
            responses = []
            for mq in response_mqs:
                dequeue_timeout = (
                    None if deadline is None else (deadline - time.monotonic())
                )
                try:
                    status, result = mq.dequeue(timeout=dequeue_timeout)
                except TimeoutError as e:
                    raise TimeoutError(f"RPC call to {method} timed out.") from e
                if status != WorkerProc.ResponseStatus.SUCCESS:
                    raise RuntimeError(
                        f"Worker failed with error '{result}', please check the"
                        " stack trace above for the root cause"
                    )
                responses.append(result)
            return responses[0] if output_rank is not None else responses

        future = FutureWrapper(
            self.futures_queue,
            get_response=get_response,
            aggregate=aggregate,
        )

        return future if non_block else future.result()

    @staticmethod
    def _ensure_worker_termination(
        worker_procs: list[BaseProcess],
        retirements: dict[BaseProcess, ProcessRetirement] | None = None,
        reap_timeout: float = 0,
    ):
        if not time:
            return [proc for proc in worker_procs if proc.is_alive()]
        return reap_processes(
            worker_procs,
            retirements,
            reap_timeout=reap_timeout,
        )

    def reap_workers(self) -> None:
        """Finish terminal reaping after scheduler persistence and cleanup."""
        if workers := getattr(self, "workers", None):
            retirements = {
                w.proc: w.retirement
                for w in workers
                if w.retirement is not None and w.retirement.observe()
            }
            unreaped = reap_processes(
                list(retirements),
                retirements,
                reap_timeout=process_reap_timeout(getattr(self, "vllm_config", None)),
                started_at=getattr(self, "_worker_reap_started_at", None),
            )
            if unreaped:
                raise ShutdownIncompleteError("Retired workers remain unreaped")

    def shutdown(self):
        """Serialize monitor and engine shutdown; started is not completed."""
        lock = getattr(self, "_shutdown_lock", None)
        if lock is None:
            # Also allow cleanup of objects whose initialization never started.
            return self._shutdown_workers_and_queues()
        with lock:
            try:
                return self._shutdown_workers_and_queues()
            except BaseException:
                self._worker_shutdown_incomplete = True
                raise

    def _shutdown_workers_and_queues(self):
        """Properly shut down the executor and its workers"""
        if getattr(self, "_worker_shutdown_incomplete", False):
            raise ShutdownIncompleteError("Worker exit remains unconfirmed")
        if not getattr(self, "shutting_down", False):
            self.shutting_down = True

            # Make sure all the worker processes are terminated first.
            if workers := getattr(self, "workers", None):
                for w in workers:
                    # Close death_writer to signal child processes to exit
                    if w.death_writer is not None:
                        w.death_writer.close()
                        w.death_writer = None
                self._worker_reap_started_at = time.monotonic()
                config = getattr(self, "vllm_config", None)
                timeout = getattr(config, "shutdown_timeout", 0)
                requested_at = getattr(self, "_worker_shutdown_requested_at", None)
                if requested_at is None or not timeout:
                    timeout = 4
                else:
                    timeout += requested_at - self._worker_reap_started_at
                unreaped = reap_processes(
                    [w.proc for w in workers],
                    {
                        w.proc: w.retirement
                        for w in workers
                        if getattr(w, "retirement", None) is not None
                    },
                    reap_timeout=process_reap_timeout(config),
                    graceful_timeout=timeout,
                    started_at=self._worker_reap_started_at,
                    defer_retired=getattr(self, "_defer_worker_reap", False),
                )
                if unreaped:
                    self._worker_shutdown_incomplete = True
                    raise ShutdownIncompleteError(
                        "Worker exit unconfirmed after signal escalation"
                    )

                for w in workers:
                    # Shutdown response queues
                    if w.worker_response_mq is not None:
                        w.worker_response_mq.shutdown()
                        w.worker_response_mq = None

        # A lane disabled during capacity planning never gets a poller.
        for reader in getattr(self, "lane_readers", ()):
            reader.close()
        if rpc_broadcast_mq := getattr(self, "rpc_broadcast_mq", None):
            rpc_broadcast_mq.shutdown()
            self.rpc_broadcast_mq = None
        if response_mqs := getattr(self, "response_mqs", None):
            for mq in response_mqs:
                mq.shutdown()
            self.response_mqs = []

    def check_health(self) -> None:
        self.collective_rpc("check_health", timeout=10)
        return

    @cached_property
    def max_concurrent_batches(self) -> int:
        # PP requires PP-size concurrent batches to fill the pipeline.
        pp_size = self.parallel_config.pipeline_parallel_size
        if pp_size <= 1 and self.scheduler_config.async_scheduling:
            return max(2, envs.VLLM_SM70_ASYNC_SCHEDULING_QUEUE_DEPTH)
        return pp_size

    def _get_output_rank(self) -> int:
        # Only returns ModelRunnerOutput from TP rank=0 and PP rank=-1
        # (the first TP worker of the last PP stage).
        # Example:
        # Assuming TP=8, PP=4, then the world_size=32
        # 0-7, PP rank 0
        # 8-15, PP rank 1
        # 16-23, PP rank 2
        # 24-31, PP rank 3
        # so world_size - tp_size = 32 - 8 = 24 should be PP rank = -1 (i.e. 3)
        return (
            self.world_size
            - self.parallel_config.tensor_parallel_size
            * self.parallel_config.prefill_context_parallel_size
        )

    @classmethod
    def supports_async_scheduling(cls) -> bool:
        return True


@dataclass
class UnreadyWorkerProcHandle:
    """WorkerProcess handle before READY."""

    proc: BaseProcess
    rank: int
    ready_pipe: Connection
    death_writer: Connection | None = None
    retirement: ProcessRetirement | None = None


@dataclass
class WorkerProcHandle:
    proc: BaseProcess
    rank: int
    # The worker process writes to this MQ in single-node mode
    worker_response_mq: MessageQueue | None
    # This is only non empty on driver node,
    # the peer worker process i writes to MQ
    # `peer_worker_response_mqs[i]`
    peer_worker_response_mqs: list[MessageQueue | None]
    death_writer: Connection | None = None
    retirement: ProcessRetirement | None = None

    @classmethod
    def from_unready_handle(
        cls,
        unready_handle: UnreadyWorkerProcHandle,
        worker_response_mq: MessageQueue | None,
        peer_worker_response_mqs: list[MessageQueue | None],
    ) -> "WorkerProcHandle":
        return cls(
            proc=unready_handle.proc,
            rank=unready_handle.rank,
            worker_response_mq=worker_response_mq,
            peer_worker_response_mqs=peer_worker_response_mqs,
            death_writer=unready_handle.death_writer,
            retirement=unready_handle.retirement,
        )


def _spin_for_rpc(worker: WorkerWrapperBase) -> bool:
    # Repeated sched_yield competes with solo prefill for the GIL.
    lane = getattr(worker, "_prefill_lane", None)
    return lane is None or lane.main_load != 0 or not lane.runtime.has_pending


class WorkerProc:
    """Wrapper that runs one Worker in a separate process."""

    READY_STR = "READY"
    rpc_broadcast_mq: MessageQueue | None
    worker_response_mq: MessageQueue | None

    def _init_message_queues(
        self, input_shm_handle: Handle, vllm_config: VllmConfig
    ) -> None:
        if vllm_config.parallel_config.nnodes_within_dp == 1:
            # Initialize MessageQueue for receiving SchedulerOutput
            self.rpc_broadcast_mq = MessageQueue.create_from_handle(
                input_shm_handle, self.worker.rank
            )

            # Initializes a message queue for sending the model output
            self.worker_response_mq = MessageQueue(1, 1)
            self.peer_response_handles = []
        else:
            # Initialize remote MessageQueue for receiving SchedulerOutput across nodes
            self.rpc_broadcast_mq = get_inner_dp_world_group().create_mq_broadcaster(
                external_writer_handle=input_shm_handle,
                # Since there is external_writer_handle from executor proc,
                # where the ready signal from actual writer is sent out of the
                # create_mq_broadcaster method and after this setup, we make it
                # non blocking. The handshake will be triggered when
                # worker.rpc_broadcast_mq.wait_until_ready() is called
                blocking=False,
            )
            # Initializes remote message queue for sending the model output to the
            # driver worker, exposing peer_response_handles for driver worker
            # that include handles for all ranks
            self.worker_response_mq, self.peer_response_handles = (
                get_inner_dp_world_group().create_single_reader_mq_broadcasters(
                    reader_rank_in_group=0
                )
            )

    @instrument(span_name="Worker init")
    def __init__(
        self,
        vllm_config: VllmConfig,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        input_shm_handle: Handle,
        shared_worker_lock: LockType,
        is_driver_worker: bool,
        lane_writer: Connection | None = None,
    ):
        self.rank = rank
        wrapper = WorkerWrapperBase(rpc_rank=local_rank, global_rank=rank)
        # TODO: move `init_worker` to executor level as a collective rpc call
        all_kwargs: list[dict] = [
            {} for _ in range(vllm_config.parallel_config.world_size)
        ]
        all_kwargs[local_rank] = {
            "vllm_config": vllm_config,
            "local_rank": local_rank,
            "rank": rank,
            "distributed_init_method": distributed_init_method,
            "is_driver_worker": is_driver_worker,
            "shared_worker_lock": shared_worker_lock,
        }
        wrapper.init_worker(all_kwargs)
        if lane_writer is not None:
            cast(Any, wrapper.worker)._lane_report_sender = lane_writer.send
        self.worker = wrapper

        self.setup_proc_title_and_log_prefix(
            enable_ep=vllm_config.parallel_config.enable_expert_parallel
        )

        # Load model
        self.worker.init_device()
        if ple_offload_enabled(vllm_config) and not envs.VLLM_SM70_QWEN38_HYBRID_PLE:
            self.worker.spawn_ple_offload()
        elif envs.VLLM_SM70_QWEN38_HYBRID_PLE:
            self.worker.prepare_ple_offload_spawn()
        # Update process title now that parallel groups are initialized
        self.setup_proc_title_and_log_prefix(
            enable_ep=vllm_config.parallel_config.enable_expert_parallel
        )
        if envs.VLLM_ELASTIC_EP_SCALE_UP_LAUNCH:
            self.worker.elastic_ep_execute("load_model")
        else:
            self.worker.load_model()
        if envs.VLLM_SM70_QWEN38_HYBRID_PLE:
            # Hybrid mode retains a large pinned shard in every TP worker.
            # Load those shards before the file-backed PLE worker scans the
            # checkpoint so startup does not create avoidable memory pressure.
            self.worker.spawn_ple_offload()
        if ple_offload_enabled(vllm_config):
            self.worker.wait_ple_offload_ready()

        scheduler_config = vllm_config.scheduler_config
        self.use_async_scheduling = scheduler_config.async_scheduling
        if self.use_async_scheduling:
            self.async_output_queue: queue.Queue = queue.Queue()
            self.async_output_copy_thread = Thread(
                target=self.async_output_busy_loop,
                daemon=True,
                name="WorkerAsyncOutputCopy",
            )
            self.async_output_copy_thread.start()

        # Set block size based on the attention backends
        current_platform.update_block_size_for_backend(vllm_config)

        # Initialize message queues after init_device() since multi-node setups
        # (nnodes_within_dp > 1) require distributed groups to be initialized
        self._init_message_queues(input_shm_handle, vllm_config)

        # Enable environment variable cache (e.g. assume no more
        # environment variable overrides after this point)
        enable_envs_cache()

    @staticmethod
    def make_worker_process(
        vllm_config: VllmConfig,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        input_shm_handle,  # Receive SchedulerOutput
        shared_worker_lock: LockType,
        is_driver_worker: bool,
        inherited_fds: list[int] | None = None,
        lane_writer: Connection | None = None,
    ) -> UnreadyWorkerProcHandle:
        context = get_mp_context()
        # Ready pipe to communicate readiness from child to parent
        ready_reader, ready_writer = context.Pipe(duplex=False)
        # Death pipe to let child detect parent process exit
        death_reader, death_writer = context.Pipe(duplex=False)
        retirement_reader, retirement_writer = context.Pipe(duplex=False)
        if inherited_fds is not None:
            inherited_fds = inherited_fds.copy()
            inherited_fds.extend(
                (
                    ready_reader.fileno(),
                    death_writer.fileno(),
                    retirement_reader.fileno(),
                )
            )
        process_kwargs = {
            "vllm_config": vllm_config,
            "local_rank": local_rank,
            "rank": rank,
            "distributed_init_method": distributed_init_method,
            "input_shm_handle": input_shm_handle,
            "ready_pipe": ready_writer,
            "lane_writer": lane_writer,
            "death_pipe": death_reader,
            "retirement_pipe": retirement_writer,
            "shared_worker_lock": shared_worker_lock,
            "is_driver_worker": is_driver_worker,
            # Have the worker close parent end of this worker's pipes too
            "inherited_fds": inherited_fds if inherited_fds is not None else [],
        }
        # Run EngineCore busy loop in background process.
        proc = context.Process(
            target=WorkerProc.worker_main,
            kwargs=process_kwargs,
            name=f"VllmWorker-{rank}",
            daemon=True,
        )

        # Apply NUMA binding if configured
        with numa_utils.configure_subprocess(
            vllm_config, local_rank, process_kind="worker"
        ):
            proc.start()

        # Close child ends of pipes here in the parent
        ready_writer.close()
        death_reader.close()
        retirement_writer.close()
        # Keep death_writer open in parent - when parent exits,
        # death_reader in child will get EOFError
        return UnreadyWorkerProcHandle(
            proc, rank, ready_reader, death_writer, ProcessRetirement(retirement_reader)
        )

    @staticmethod
    def wait_for_response_handle_ready(
        handles: dict[str, Any], proc_handle: UnreadyWorkerProcHandle
    ) -> WorkerProcHandle:
        response_handle = handles["handle"]
        worker_response_mq: MessageQueue | None = None
        if len(response_handle.local_reader_ranks) > 0:
            worker_response_mq = MessageQueue.create_from_handle(response_handle, 0)
        peer_response_handles = handles["peer_response_handles"]
        peer_worker_response_mqs = [
            MessageQueue.create_from_handle(handle, -1)
            if handle.remote_subscribe_addr is not None
            else None
            for handle in peer_response_handles
        ]
        return WorkerProcHandle.from_unready_handle(
            proc_handle,
            worker_response_mq,
            peer_worker_response_mqs=peer_worker_response_mqs,
        )

    @staticmethod
    def wait_for_ready(
        unready_proc_handles: list[UnreadyWorkerProcHandle],
    ) -> list[WorkerProcHandle]:
        e = Exception(
            "WorkerProc initialization failed due to an exception in a "
            "background process. See stack trace for root cause."
        )

        pipes = {handle.ready_pipe: handle for handle in unready_proc_handles}
        ready_proc_handles: list[WorkerProcHandle | None] = [None] * len(
            unready_proc_handles
        )
        while pipes:
            ready = multiprocessing.connection.wait(pipes.keys())
            for pipe in ready:
                assert isinstance(pipe, Connection)
                try:
                    # Wait until the WorkerProc is ready.
                    unready_proc_handle = pipes.pop(pipe)
                    response: dict[str, Any] = pipe.recv()
                    if response["status"] != "READY":
                        raise e

                    idx = unready_proc_handle.rank % len(ready_proc_handles)
                    ready_proc_handles[idx] = WorkerProc.wait_for_response_handle_ready(
                        response, unready_proc_handle
                    )
                except EOFError:
                    e.__suppress_context__ = True
                    raise e from None

                finally:
                    # Close connection.
                    pipe.close()

        return cast(list[WorkerProcHandle], ready_proc_handles)

    def shutdown(self):
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper
        from vllm.compilation.cuda_graph import CUDAGraphWrapper
        from vllm.distributed.shutdown import Cleanup, ShutdownIncompleteError
        from vllm.v1.spec_decode.lookup_quarantine import context_isolated

        cleanup = Cleanup()
        for name in ("rpc_broadcast_mq", "worker_response_mq"):
            mq = getattr(self, name, None)
            if mq is not None and cleanup.run(name, mq.shutdown):
                setattr(self, name, None)
        # Unregistering a large shared host mapping can take seconds longer on
        # one rank than another. Keep that skew out of the peer release barrier.
        host_unmaps: list[Callable[[], None]] = []
        runner = getattr(self.worker, "model_runner", None)
        if runner is not None:
            runner._shutdown_gpu_retired = False
            runner._shutdown_host_unmaps = host_unmaps
        retired = cleanup.run("runner", self.worker.shutdown)
        if not retired:
            retired = getattr(runner, "_shutdown_gpu_retired", False)
        if not retired or context_isolated():
            raise ShutdownIncompleteError(
                "GPU retirement unconfirmed; isolate worker without finalize: "
                + "; ".join(cleanup.errors)
            )
        # Dynamo can retain graphs after the runner drops its model. Clear
        # both registries only after physical retirement is confirmed.
        graphs_cleared = cleanup.run(
            "graphs.standard", CUDAGraphWrapper.clear_all_graphs
        )
        graphs_cleared &= cleanup.run(
            "graphs.breakable", BreakableCUDAGraphWrapper.clear_all_graphs
        )
        if not graphs_cleared:
            raise ShutdownIncompleteError(
                "Graph release incomplete: " + "; ".join(cleanup.errors)
            )
        cleanup.run("model_parallel", destroy_model_parallel)
        cleanup.run("distributed_environment", destroy_distributed_environment)
        # Still part of worker shutdown, before the retirement receipt.
        for unmap in host_unmaps:
            cleanup.run("host_kv.unmap", unmap)
        host_unmaps.clear()
        cleanup.finish()

    def monitor_death_pipe(self, death_pipe, shutdown_requested: threading.Event):
        if death_pipe is None:
            return

        self._shutdown_from_parent = False
        self._death_pipe_shutdown_started = False
        self._death_monitor_errors: list[Exception] = []

        def death_pipe_monitor(queues_to_shutdown: list[MessageQueue]):
            try:
                # This will block until parent process exits (pipe closes)
                death_pipe.recv()
            except EOFError:
                # Wake the main thread before any diagnostic I/O.
                self._shutdown_from_parent = True
            except Exception as e:
                self._death_monitor_errors.append(e)
            else:
                return
            self._death_pipe_shutdown_started = True
            shutdown_requested.set()
            for mq in queues_to_shutdown:
                if mq is not None:
                    try:
                        mq.shutdown()
                    except Exception as e:
                        # Retain failures without formatting or diagnostic I/O
                        # and still try to wake the remaining local queues.
                        self._death_monitor_errors.append(e)

        # Keep the original queue references even if terminal cleanup later
        # clears the worker's queue attributes.
        self._death_pipe_monitor = Thread(
            target=death_pipe_monitor,
            args=([self.rpc_broadcast_mq, self.worker_response_mq],),
            daemon=True,
            name="DeathPipeMonitor",
        )
        self._death_pipe_monitor.start()

    @staticmethod
    def worker_main(*args, **kwargs):
        """Worker initialization and execution loops.
        This runs a background process"""

        # Signal handler used for graceful termination.
        # SystemExit exception is only raised once to allow this and worker
        # processes to terminate without error
        shutdown_requested = threading.Event()
        shutdown_signal = None

        def signal_handler(signum, frame):
            nonlocal shutdown_signal
            # Pipe EOF cannot wake a remote reader. TERM must still interrupt
            # its receive, even if the pipe monitor has requested shutdown.
            if shutdown_signal is None:
                shutdown_signal = signum
                shutdown_requested.set()
                raise SystemExit()

        # Either SIGTERM or SIGINT will terminate the worker
        signal.signal(signal.SIGTERM, signal_handler)
        signal.signal(signal.SIGINT, signal_handler)
        # Before the worker allocates.
        set_malloc_mmap_threshold(envs.VLLM_WORKER_MALLOC_MMAP_THRESHOLD)

        worker = None
        worker_failed = False
        exit_was_requested = False
        # Exception targets are cleared before finally runs. Keep traceback
        # owners alive until terminal cleanup has established quiescence, or
        # failed shutdown exits without invoking their unsafe destructors.
        retained_errors: list[BaseException] = []
        inherited_close_errors: list[Exception] = []
        ready_writer = kwargs.pop("ready_pipe")
        death_pipe = kwargs.pop("death_pipe", None)
        retirement_pipe = kwargs.pop("retirement_pipe", None)

        def report_isolated() -> None:
            notify_process_retired(retirement_pipe, isolated=True)

        try:
            # Explicitly close inherited pipes so hidden fork references cannot
            # prevent EOF. Startup failures and signals use terminal cleanup.
            for fd in kwargs.pop("inherited_fds", []):
                try:
                    os.close(fd)
                except Exception as e:
                    # Retain startup diagnostics without blocking the terminal
                    # entry on an inherited logging pipe that has filled up.
                    inherited_close_errors.append(e)
            # Set net device env vars if VLLM_GPU_NIC_PCIE_MAPPING is set.
            set_worker_net_device(kwargs.get("local_rank", 0), kwargs["vllm_config"])
            # Initialize tracer
            rank = kwargs.get("rank", 0)
            maybe_init_worker_tracer(
                instrumenting_module_name="vllm.worker",
                process_kind="worker",
                process_name=f"Worker_{rank}",
            )

            worker = WorkerProc(*args, **kwargs)
            assert worker.worker_response_mq is not None
            if kwargs["vllm_config"].parallel_config.numa_bind:
                numa_utils.log_current_affinity_state(f"Worker_{worker.rank}")

            worker.monitor_death_pipe(death_pipe, shutdown_requested)
            # Only local readers can wake an idle receive on death-pipe EOF.
            # Keep the startup and remote follower TERM fallback. Local
            # workers stay available when the Core gets a process-group signal.
            if death_pipe is not None and kwargs.get("input_shm_handle") is not None:
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                signal.signal(signal.SIGINT, signal.SIG_IGN)

            # Send READY once we know everything is loaded
            ready_writer.send(
                {
                    "status": WorkerProc.READY_STR,
                    "handle": worker.worker_response_mq.export_handle(),
                    "peer_response_handles": worker.peer_response_handles,
                }
            )

            # Ensure message queues are ready. Will deadlock if re-ordered.
            # Must be kept consistent with the Executor
            if worker.rpc_broadcast_mq is not None:
                worker.rpc_broadcast_mq.wait_until_ready(
                    should_abort=shutdown_requested.is_set
                )
            worker.worker_response_mq.wait_until_ready(
                should_abort=shutdown_requested.is_set
            )
            ready_writer.close()
            ready_writer = None

            start_watch_dog(
                f"worker_{rank}", kwargs["vllm_config"].watchdog_config, logger
            )
            worker.worker_busy_loop()

        except Exception as error:
            retained_errors.append(error)
            # NOTE: if an Exception arises in busy_loop, we send
            # a FAILURE message over the MQ RPC to notify the Executor,
            # which triggers system shutdown.
            # TODO(rob): handle case where the MQ itself breaks.

            # Death-pipe shutdown cancels MQ waits with a specific error.
            # Other startup/peer/runtime errors remain failures even when
            # the subsequent resource cleanup completes normally.
            exit_was_requested = shutdown_requested.is_set()

        except SystemExit as e:
            retained_errors.append(e)
            # SystemExit must never be ignored
            raise e

        finally:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            try:
                if worker is not None and getattr(
                    worker, "_death_pipe_shutdown_started", False
                ):
                    # The first queue can wake us before the monitor has
                    # cancelled the others. Observe failures after it finishes.
                    worker._death_pipe_monitor.join()
                for close_error in inherited_close_errors:
                    logger.warning(
                        "Error closing inherited connection: %s: %s",
                        type(close_error),
                        close_error,
                    )
                if retained_errors:
                    terminal_error = retained_errors[-1]
                    if isinstance(terminal_error, SystemExit):
                        logger.warning("WorkerProc was terminated")
                    else:
                        worker_failed = not (
                            exit_was_requested
                            and isinstance(terminal_error, RuntimeError)
                            and str(terminal_error) == "cancelled"
                        )
                        if ready_writer is not None and worker_failed:
                            logger.error(
                                "WorkerProc failed to start.", exc_info=terminal_error
                            )
                        elif worker_failed:
                            logger.error("WorkerProc failed.", exc_info=terminal_error)
                        else:
                            logger.info("WorkerProc shutting down.")
                if shutdown_signal == signal.SIGTERM:
                    get_watch_dog().handle_failure("SIGTERM")
                if worker is not None:
                    if getattr(worker, "_shutdown_from_parent", False):
                        get_watch_dog().handle_failure("parent process exited")
                    if monitor_errors := getattr(worker, "_death_monitor_errors", None):
                        worker_failed = True
                        for monitor_error in monitor_errors:
                            logger.warning("Death monitoring error: %s", monitor_error)
                get_watch_dog().stop()
                if ready_writer is not None:
                    ready_writer.close()
                if death_pipe is not None:
                    death_pipe.close()
                if worker is not None:
                    worker.shutdown()
                    if worker_failed:
                        raise ShutdownIncompleteError(
                            "Worker exited after an earlier failure"
                        )
                else:
                    raise ShutdownIncompleteError("Worker construction incomplete")
            except BaseException:
                logger.exception("Worker shutdown failed; isolating process (exit=1)")
                report_isolated()
                os._exit(1)
            notify_process_retired(retirement_pipe)

    class ResponseStatus(Enum):
        SUCCESS = auto()
        FAILURE = auto()

    def enqueue_output(self, output: Any):
        """Prepares output from the worker and enqueues it to the
        worker_response_mq. If the output is an Exception, it is
        converted to a FAILURE response.
        """
        if isinstance(output, AsyncModelRunnerOutput):
            output = output.get_output()

        if isinstance(output, Exception):
            result = (WorkerProc.ResponseStatus.FAILURE, str(output))
        else:
            result = (WorkerProc.ResponseStatus.SUCCESS, output)
        if (response_mq := self.worker_response_mq) is not None:
            response_mq.enqueue(result)

    def handle_output(self, output: Any):
        """Handles output from the worker. If async scheduling is enabled,
        it is passed to the async_output_busy_loop thread. Otherwise, it is
        enqueued directly to the worker_response_mq.
        """
        if self.use_async_scheduling:
            self.async_output_queue.put(output)
        else:
            self.enqueue_output(output)

    def async_output_busy_loop(self):
        """Entrypoint for the thread which handles outputs asynchronously."""

        # set device to the worker device for the thread.
        # a thread will not inherit the context of the main thread.
        # when calling any cuda runtime functions, it will implicitly
        # create a new cuda context on device 0, consuming extra memory.
        # here we set the device to the worker device for the thread,
        # enforcing the context to be the same as the main thread.
        from vllm.platforms import current_platform

        if hasattr(self.worker, "device"):
            current_platform.set_device(self.worker.device)

        while True:
            output = self.async_output_queue.get()
            self.enqueue_output(output)

    def worker_busy_loop(self):
        """Main busy loop for Multiprocessing Workers"""
        assert self.rpc_broadcast_mq is not None
        while True:
            watchdog = get_watch_dog()
            with watchdog.disable():
                method, args, kwargs, output_rank = self.rpc_broadcast_mq.dequeue(
                    indefinite=True, spin=_spin_for_rpc(self.worker)
                )
            try:
                if isinstance(method, str):
                    func = getattr(self.worker, method)
                elif isinstance(method, bytes):
                    func = partial(cloudpickle.loads(method), self.worker)

                watchdog.feed()
                try:
                    output = func(*args, **kwargs)
                finally:
                    watchdog.feed()
            except Exception as e:
                # Notes have been introduced in python 3.11
                if hasattr(e, "add_note"):
                    e.add_note(traceback.format_exc())
                logger.exception("WorkerProc hit an exception.")
                # exception might not be serializable, so we convert it to
                # string, only for logging purpose.
                if output_rank is None or self.rank == output_rank:
                    self.handle_output(e)
                continue

            if output_rank is None or self.rank == output_rank:
                self.handle_output(output)

    @staticmethod
    def setup_proc_title_and_log_prefix(enable_ep: bool) -> None:
        # Check if parallel groups are initialized first
        if not model_parallel_is_initialized():
            # Parallel groups not yet initialized, use default process name
            set_process_title(name="Worker")
            decorate_logs("Worker")
            return

        dp_size = get_dp_group().world_size
        dp_rank = get_dp_group().rank_in_group
        pp_size = get_pp_group().world_size
        pp_rank = get_pp_group().rank_in_group
        pcp_size = get_pcp_group().world_size
        pcp_rank = get_pcp_group().rank_in_group
        tp_size = get_tp_group().world_size
        tp_rank = get_tp_group().rank_in_group
        dcp_size = get_dcp_group().world_size
        dcp_rank = get_dcp_group().rank_in_group
        process_name = "Worker"
        if dp_size > 1:
            process_name += f"_DP{dp_rank}"
        if pp_size > 1:
            process_name += f"_PP{pp_rank}"
        if pcp_size > 1:
            process_name += f"_PCP{pcp_rank}"
        if tp_size > 1:
            process_name += f"_TP{tp_rank}"
        if dcp_size > 1:
            process_name += f"_DCP{dcp_rank}"
        if enable_ep:
            ep_rank = get_ep_group().rank_in_group
            process_name += f"_EP{ep_rank}"
        set_process_title(name=process_name)
        decorate_logs(process_name)


def set_multiprocessing_worker_envs():
    """Set up environment variables that should be used when there are workers
    in a multiprocessing environment. This should be called by the parent
    process before worker processes are created"""

    _maybe_force_spawn()

    if not current_platform.is_cpu():
        # Configure thread parallelism if OMP_NUM_THREADS isn't set
        #
        # Helps to avoid CPU contention. The default of spawning a thread per
        # core combined with multiprocessing for each GPU can have a negative
        # impact on performance. The contention is amplified when running in a
        # container where CPU limits can cause throttling.
        default_omp_num_threads = 1
        if (
            "OMP_NUM_THREADS" not in os.environ
            and (current_parallelism := torch.get_num_threads())
            > default_omp_num_threads
        ):
            logger.debug_once(
                "Reducing Torch parallelism from %d threads to %d to avoid "
                "unnecessary CPU contention. Set OMP_NUM_THREADS in the "
                "external environment to tune this value as needed.",
                current_parallelism,
                default_omp_num_threads,
            )
            os.environ["OMP_NUM_THREADS"] = str(default_omp_num_threads)
            torch.set_num_threads(default_omp_num_threads)
