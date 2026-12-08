# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exchange PLE data between a GPU worker and the CPU-offload process."""

import os
import queue
import threading
from dataclasses import dataclass
from multiprocessing.reduction import ForkingPickler
from typing import Any

import msgspec
import torch
import torch.nn as nn
import zmq
from cuda.bindings import driver as cuda_driver

from vllm import envs
from vllm.config import VllmConfig
from vllm.distributed.parallel_state import get_dp_group, get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.kernels.ple.host_result import (
    HostResultRegion,
    wait_host_results,
)
from vllm.model_executor.layers.ple_offload_layer import (
    CpuGpuSemaphore,
    PleOffloadLayer,
)
from vllm.v1.lane import prefill_lane_chunk_tokens
from vllm.v1.ple_offload.protocol import (
    LANE_CHANNEL,
    MAIN_CHANNEL,
    PleOffloadChannelBuffers,
    PleOffloadRegistration,
    PleOffloadRequest,
)

logger = init_logger(__name__)


@dataclass(frozen=True)
class _PendingPleOffloadRequest:
    """Bind request metadata to its MRV2 D2H completion event."""

    request: PleOffloadRequest
    d2h_done_event: torch.cuda.Event | None


def _cuda_check(result: Any, operation: str) -> Any:
    """Check the ``(CUresult, ...)`` tuple returned by cuda-python calls."""
    error = result[0] if isinstance(result, tuple) else result
    if error.value != 0:
        raise RuntimeError(f"{operation} failed: {error}")
    return result


def _dump_registration(registration: PleOffloadRegistration) -> bytes:
    """Serialize a registration for the offload process.

    CUDA tensors travel through CUDA IPC. The shared CPU input buffers are
    sent as file descriptors: the "file_system" strategy would move their
    storage under a torch_shm_manager owned by one GPU worker, and every
    process holding such a storage reports its release to that manager. When
    the engine is torn down, the manager can die first; libshm then throws
    std::system_error ("Broken pipe") inside a storage destructor, and the
    GPU worker or the offload process aborts with SIGABRT instead of exiting.
    File-descriptor storages are released locally and need no manager.
    """
    import torch.multiprocessing as torch_mp

    original_strategy = torch_mp.get_sharing_strategy()
    torch_mp.set_sharing_strategy("file_descriptor")
    try:
        return bytes(ForkingPickler.dumps(registration))
    finally:
        torch_mp.set_sharing_strategy(original_strategy)


class _Channel:
    """PLE traffic of one execution lane: inputs, results and requests.

    Each channel owns its shared CPU inputs, one result buffer and ready flag
    per PLE layer (in layer order, see ``PleOffloadLayer._offload_slot``), and
    the thread that publishes its requests. The main channel's results are the
    tensors held by the layers themselves; a lane channel has its own.
    """

    # The runner's address-stable inputs, set by bind().
    _input_ids_source: torch.Tensor
    _query_start_loc_source: torch.Tensor
    _ngram_context_source: torch.Tensor | None
    # Lane channels: how long prepare_forward waits for the worker's results.
    result_timeout_s: float

    def __init__(
        self,
        index: int,
        device: torch.device,
        dp_rank: int,
        tp_rank: int,
        *,
        max_num_tokens: int,
        max_num_reqs: int,
        ngram_context_len: int,
    ) -> None:
        self.index = index
        self.device = device
        self.dp_rank = dp_rank
        self.tp_rank = tp_rank
        self.max_num_tokens = max_num_tokens
        # TP0 registers these buffers with CUDA so MRV2 can use asynchronous
        # D2H copies.
        self._input_ids_buf = torch.empty(
            max_num_tokens,
            dtype=torch.int32,
            device="cpu",
        ).share_memory_()
        self._query_start_loc_buf = torch.empty(
            max_num_reqs + 1,
            dtype=torch.int32,
            device="cpu",
        ).share_memory_()
        self._ngram_context_buf = None
        if ngram_context_len > 0:
            self._ngram_context_buf = torch.empty(
                max_num_reqs,
                ngram_context_len,
                dtype=torch.int32,
                device="cpu",
            ).share_memory_()

        # One entry per PLE layer, in layer order.
        self.layer_names: list[str] = []
        self.semaphores: list[CpuGpuSemaphore] = []
        self.gpu_outputs: list[torch.Tensor] = []
        self.cpu_outputs: list[torch.Tensor | None] = []
        self.host_result_regions: dict[str, HostResultRegion] = {}
        # (flags, GPU outputs, CPU outputs) for the model's ple_offload_io input.
        self.io: tuple[tuple, tuple, tuple] = ((), (), ())

        self._uses_cuda_inputs = False
        self._pinned_input_buffers: list[torch.Tensor] = []
        self._request_queue: queue.Queue[_PendingPleOffloadRequest | None] = (
            queue.Queue(maxsize=1)
        )
        self._request_thread: threading.Thread | None = None
        self._request_thread_ready = threading.Event()
        self._zmq_ctx: zmq.Context | None = None
        self._d2h_event_pool: queue.Queue[torch.cuda.Event] | None = None

    def add_layer(
        self,
        name: str,
        output_buffer: torch.Tensor,
        sem: CpuGpuSemaphore,
        region: HostResultRegion | None,
    ) -> None:
        self.layer_names.append(name)
        self.semaphores.append(sem)
        self.gpu_outputs.append(output_buffer)
        self.cpu_outputs.append(region.result if region is not None else None)
        if region is not None:
            self.host_result_regions[name] = region
        self.io = (
            tuple(s.flag_tensor for s in self.semaphores),
            tuple(self.gpu_outputs),
            tuple(self.cpu_outputs),
        )

    def buffers(self) -> PleOffloadChannelBuffers:
        """Describe this channel for the offload worker's registration."""
        regions = self.host_result_regions
        return PleOffloadChannelBuffers(
            gpu_output_buffers={
                name: output
                for name, output in zip(self.layer_names, self.gpu_outputs)
                if name not in regions
            },
            sem_flag_tensors={
                name: sem.shared_flag_tensor
                for name, sem in zip(self.layer_names, self.semaphores)
            },
            cpu_output_buffers={name: r.result for name, r in regions.items()},
            input_ids_buf=self._input_ids_buf,
            query_start_loc_buf=self._query_start_loc_buf,
            ngram_context_buf=self._ngram_context_buf,
        )

    def bind(
        self,
        input_ids_source: torch.Tensor,
        query_start_loc_source: torch.Tensor,
        ngram_context_source: torch.Tensor | None,
        max_concurrent_batches: int,
    ) -> None:
        """Bind the runner's address-stable inputs to this channel."""
        # Runner input allocations are address-stable, so bind them once and
        # pass only batch sizes through the per-forward request queue.
        self._input_ids_source = input_ids_source
        self._query_start_loc_source = query_start_loc_source
        self._ngram_context_source = ngram_context_source
        self._uses_cuda_inputs = input_ids_source.is_cuda
        self._validate_input_sources()
        # MRV2 may queue more than one batch under asynchronous scheduling.
        # MRV1 remains strictly serialized and retains its existing depth-one
        # CPU staging contract.
        request_queue_size = max_concurrent_batches if self._uses_cuda_inputs else 1
        self._request_queue = queue.Queue(maxsize=request_queue_size)

    def start(
        self,
        zmq_ctx: zmq.Context,
        ipc_addr: str,
        max_concurrent_batches: int,
    ) -> None:
        """Create the D2H events and start the request thread (TP0 only)."""
        self._zmq_ctx = zmq_ctx
        if self._uses_cuda_inputs:
            with torch.accelerator.device_index(self.device.index):
                self._d2h_event_pool = queue.Queue(maxsize=max_concurrent_batches)
                for _ in range(max_concurrent_batches):
                    self._d2h_event_pool.put_nowait(torch.cuda.Event())
        suffix = "" if self.index == MAIN_CHANNEL else f"-ch{self.index}"
        self._request_thread = threading.Thread(
            target=self._request_loop,
            args=(ipc_addr,),
            name=f"ple-offload-dp{self.dp_rank}{suffix}",
            daemon=True,
        )
        self._request_thread.start()
        if not self._request_thread_ready.wait(timeout=10):
            raise RuntimeError("Timed out starting the PLE request thread")

    def pin_input_buffers(self) -> None:
        """Page-lock shared input allocations without replacing their storage."""
        buffers = [self._input_ids_buf, self._query_start_loc_buf]
        if self._ngram_context_buf is not None:
            buffers.append(self._ngram_context_buf)
        with torch.accelerator.device_index(self.device.index):
            for buffer in buffers:
                if buffer.device.type != "cpu" or not buffer.is_shared():
                    raise RuntimeError("PLE input buffers must be shared CPU tensors")
                if not buffer.is_contiguous():
                    raise RuntimeError("PLE input buffers must be contiguous")
                _cuda_check(
                    cuda_driver.cuMemHostRegister(
                        buffer.data_ptr(),
                        buffer.numel() * buffer.element_size(),
                        cuda_driver.CU_MEMHOSTREGISTER_PORTABLE,
                    ),
                    "cuMemHostRegister(PLE input buffer)",
                )
                self._pinned_input_buffers.append(buffer)
                if not buffer.is_pinned():
                    raise RuntimeError("CUDA did not page-lock a PLE input buffer")

    def _unpin_input_buffers(self) -> None:
        """Release CUDA registrations after the request thread has stopped."""
        for buffer in reversed(self._pinned_input_buffers):
            try:
                _cuda_check(
                    cuda_driver.cuMemHostUnregister(buffer.data_ptr()),
                    "cuMemHostUnregister(PLE input buffer)",
                )
            except RuntimeError:
                logger.exception("Failed to unregister a PLE input buffer")
        self._pinned_input_buffers.clear()

    def _request_loop(self, ipc_addr: str) -> None:
        """Wait for staged inputs, then notify the CPU worker."""
        socket: zmq.Socket | None = None
        try:
            if self._zmq_ctx is None:
                raise RuntimeError("PLE ZMQ context closed before thread startup")
            socket = self._zmq_ctx.socket(zmq.PUSH)
            socket.connect(ipc_addr)
            self._request_thread_ready.set()
            while True:
                request = self._request_queue.get()
                if request is None:
                    return
                self._process_request(request, socket)
        except Exception:
            logger.exception("PLE request thread failed")
            os._exit(1)
        finally:
            self._request_thread_ready.set()
            if socket is not None:
                socket.close(linger=0)

    def _process_request(
        self,
        pending: _PendingPleOffloadRequest,
        socket: zmq.Socket,
    ) -> None:
        """Wait for one staged batch and publish its request."""
        request = pending.request
        event = pending.d2h_done_event
        if self._uses_cuda_inputs:
            event_pool = self._d2h_event_pool
            if event_pool is None or event is None:
                raise RuntimeError("MRV2 PLE request is missing its D2H event")
            with (
                torch.accelerator.device_index(self.device.index),
                torch.cuda.nvtx.range("ple_offload.wait_d2h"),
            ):
                event.synchronize()
        else:
            if event is not None:
                raise RuntimeError("MRV1 PLE request unexpectedly has a D2H event")
            self._copy_cpu_inputs(request)

        with torch.cuda.nvtx.range("ple_offload.send_request"):
            socket.send(msgspec.msgpack.encode(request))
        if event is not None:
            assert self._d2h_event_pool is not None
            self._d2h_event_pool.put_nowait(event)

    def _copy_cpu_inputs(self, request: PleOffloadRequest) -> None:
        """Stage MRV1's existing CPU mirrors in the notifier thread."""
        num_tokens = request.num_tokens
        num_reqs = request.num_reqs
        with torch.cuda.nvtx.range("ple_offload.copy_input_ids"):
            self._input_ids_buf[:num_tokens].copy_(self._input_ids_source[:num_tokens])
        with torch.cuda.nvtx.range("ple_offload.copy_query_start_loc"):
            self._query_start_loc_buf[: num_reqs + 1].copy_(
                self._query_start_loc_source[: num_reqs + 1]
            )
        if self._ngram_context_buf is not None:
            assert self._ngram_context_source is not None
            with torch.cuda.nvtx.range("ple_offload.copy_ngram_context"):
                self._ngram_context_buf[:num_reqs].copy_(
                    self._ngram_context_source[:num_reqs]
                )

    def _validate_input_sources(self) -> None:
        """Validate fixed runner sources against shared input buffers."""
        sources = [
            ("input_ids", self._input_ids_source, self._input_ids_buf),
            (
                "query_start_loc",
                self._query_start_loc_source,
                self._query_start_loc_buf,
            ),
        ]
        if (self._ngram_context_source is None) != (self._ngram_context_buf is None):
            raise ValueError("PLE ngram_context source and buffer must match")
        if self._ngram_context_source is not None:
            assert self._ngram_context_buf is not None
            sources.append(
                (
                    "ngram_context",
                    self._ngram_context_source,
                    self._ngram_context_buf,
                )
            )

        expected_device = self.device if self._uses_cuda_inputs else torch.device("cpu")
        for name, source, buffer in sources:
            if (
                source.device != expected_device
                or source.dtype != buffer.dtype
                or source.ndim != buffer.ndim
                or source.shape[0] < buffer.shape[0]
                or source.shape[1:] != buffer.shape[1:]
            ):
                raise ValueError(f"PLE {name} source is incompatible")

    def _enqueue_cuda_inputs(
        self,
        request: PleOffloadRequest,
        d2h_done_event: torch.cuda.Event,
    ) -> None:
        """Stage MRV2 inputs on the model stream and record completion.

        The request owns ``d2h_done_event`` until its shared inputs are visible
        to the CPU worker. Reusing one background-stream event lets a later
        batch retarget the event before the previous request has consumed its
        inputs, which can deadlock CUDA Graph replay when the batch size changes.
        """
        with torch.accelerator.device_index(self.device.index):
            stream = torch.cuda.current_stream(self.device)
            with torch.cuda.nvtx.range("ple_offload.copy_input_ids"):
                self._input_ids_buf[: request.num_tokens].copy_(
                    self._input_ids_source[: request.num_tokens],
                    non_blocking=True,
                )
            with torch.cuda.nvtx.range("ple_offload.copy_query_start_loc"):
                self._query_start_loc_buf[: request.num_reqs + 1].copy_(
                    self._query_start_loc_source[: request.num_reqs + 1],
                    non_blocking=True,
                )
            if self._ngram_context_buf is not None:
                assert self._ngram_context_source is not None
                with torch.cuda.nvtx.range("ple_offload.copy_ngram_context"):
                    self._ngram_context_buf[: request.num_reqs].copy_(
                        self._ngram_context_source[: request.num_reqs],
                        non_blocking=True,
                    )
            d2h_done_event.record(stream)

    def _launch(
        self,
        num_reqs: int,
        num_tokens: int,
    ) -> None:
        """Queue one batch while keeping staging off the model thread."""
        # Inputs are replicated across TP ranks. One request per DP rank drives
        # the CPU result fan-out to every registered TP output buffer.
        if self.tp_rank != 0:
            return

        request = PleOffloadRequest(
            dp_rank=self.dp_rank,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            channel=self.index,
        )
        d2h_done_event = None
        if self._uses_cuda_inputs:
            if self._d2h_event_pool is None:
                raise RuntimeError("PLE D2H event pool is not initialized")
            if self.index != MAIN_CHANNEL:
                # The lane queues its chunks back to back: wait until the
                # request thread has sent an earlier chunk's request.
                d2h_done_event = self._d2h_event_pool.get()
            else:
                try:
                    d2h_done_event = self._d2h_event_pool.get_nowait()
                except queue.Empty as exc:
                    raise RuntimeError(
                        "PLE has more MRV2 requests than configured concurrent batches"
                    ) from exc
            self._enqueue_cuda_inputs(request, d2h_done_event)
        self._request_queue.put_nowait(
            _PendingPleOffloadRequest(request, d2h_done_event)
        )

    def prepare_forward(
        self,
        num_reqs: int,
        num_tokens: int,
        dummy_run: bool,
        use_local_model: bool = False,
    ) -> None:
        """Submit real inputs or satisfy the PLE wait for a dummy forward."""
        if dummy_run:
            self.signal_dummy_outputs(num_tokens)
            return
        if envs.VLLM_SM70_QWEN38_HYBRID_PLE and use_local_model:
            return
        self._launch(num_reqs, num_tokens)
        if self.index != MAIN_CHANNEL:
            # A lane waits for the worker here, on the CPU: a wait on its
            # stream could hold back the main path where the two share a
            # hardware queue. The forward's stream waits then pass at once.
            wait_host_results(
                [region.flag for region in self.host_result_regions.values()],
                self.result_timeout_s,
            )

    def signal_dummy_outputs(self, num_tokens: int) -> None:
        """Locally satisfy PLE waits for dummy and capture forwards."""
        # Dummy and capture forwards do not send CPU requests, but every PLE
        # placeholder still waits for a completed output semaphore.
        stream = torch.cuda.current_stream(self.device)
        for sem, gpu_output, cpu_output in zip(
            self.semaphores, self.gpu_outputs, self.cpu_outputs
        ):
            if cpu_output is not None:
                cpu_output[:num_tokens].zero_()
            gpu_output[:num_tokens].zero_()
            sem.signal(stream)

    def release_outputs(self) -> None:
        """Mark GPU output buffers reusable after the model consumes them."""
        # Reset only after the consumer forward so the CPU worker cannot
        # overwrite an output that a GPU PLE placeholder may still read.
        stream = torch.cuda.current_stream(self.device)
        for sem in self.semaphores:
            sem.reset(stream)

    def close(self) -> bool:
        """Stop the request thread and release host registrations.

        Returns False when the thread did not stop; it may still use the
        registered buffers and the ZMQ context, so they must stay alive.
        """
        request_thread = self._request_thread
        if request_thread is not None and request_thread.is_alive():
            try:
                self._request_queue.put(None, timeout=5)
            except queue.Full:
                logger.error("Timed out stopping the PLE request thread")
            request_thread.join(timeout=5)
        if request_thread is not None and request_thread.is_alive():
            logger.error("PLE request thread did not stop; deferring resource cleanup")
            return False
        self._request_thread = None

        if self._pinned_input_buffers:
            with torch.accelerator.device_index(self.device.index):
                self._unpin_input_buffers()
        for region in self.host_result_regions.values():
            region.close()
        self.host_result_regions = {}
        self._d2h_event_pool = None
        return True


class PleOffloadConnector:
    """Connect a GPU runner to the shared PLE CPU worker.

    MRV1 and MRV2 share the same CPU-input and CUDA-output IPC protocol. The
    connector itself serves the main runner; with a prefill lane configured it
    also reserves the lane's channel at load time (see :meth:`lane_channel`).
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        device: torch.device,
        ipc_addr: str,
        *,
        input_ids_source: torch.Tensor,
        query_start_loc_source: torch.Tensor,
        ngram_context_source: torch.Tensor | None,
    ) -> None:
        self.device = device
        self.dp_rank = get_dp_group().rank_in_group
        self.tp_rank = get_tp_group().rank_in_group
        self._ipc_addr = ipc_addr
        self._max_concurrent_batches = vllm_config.max_concurrent_batches

        scheduler_config = vllm_config.scheduler_config
        config = vllm_config.model_config.hf_text_config
        ngram_context_len = int(config.ngram_size) - 1
        self._main = _Channel(
            MAIN_CHANNEL,
            device,
            self.dp_rank,
            self.tp_rank,
            max_num_tokens=scheduler_config.max_num_batched_tokens,
            max_num_reqs=scheduler_config.max_num_seqs,
            ngram_context_len=ngram_context_len,
        )
        # The lane's buffers exist from load time on, so memory profiling
        # sees them; a lane chunk is one request.
        self._lane: _Channel | None = None
        lane_tokens = prefill_lane_chunk_tokens(vllm_config)
        if lane_tokens > 0:
            self._lane = _Channel(
                LANE_CHANNEL,
                device,
                self.dp_rank,
                self.tp_rank,
                max_num_tokens=lane_tokens,
                max_num_reqs=1,
                ngram_context_len=ngram_context_len,
            )
        self._layers = self._setup_layers(vllm_config, model)
        self._main.bind(
            input_ids_source,
            query_start_loc_source,
            ngram_context_source,
            self._max_concurrent_batches,
        )

        self._zmq_ctx: zmq.Context | None = None
        self._registration_socket: zmq.Socket | None = None
        try:
            self._zmq_ctx = zmq.Context()
            self._registration_socket = self._zmq_ctx.socket(zmq.PUSH)
            self._registration_socket.connect(ipc_addr)
            self._register_with_offload_worker(vllm_config, ipc_addr)

            if self.tp_rank == 0:
                # ForkingPickler may replace CPU storage while converting its
                # sharing strategy, so register only the final addresses.
                for channel in self._channels():
                    channel.pin_input_buffers()
                self._main.start(self._zmq_ctx, ipc_addr, self._max_concurrent_batches)
        except Exception:
            self.close()
            raise

    def _channels(self) -> list[_Channel]:
        return [self._main] if self._lane is None else [self._main, self._lane]

    @property
    def io(self) -> tuple[tuple, tuple, tuple]:
        """The main channel's (flags, GPU outputs, CPU outputs) per PLE layer."""
        return self._main.io

    def lane_channel(
        self,
        input_ids_source: torch.Tensor,
        query_start_loc_source: torch.Tensor,
        ngram_context_source: torch.Tensor | None,
        result_timeout_s: float,
    ) -> _Channel:
        """Bind the lane runner's inputs to the lane channel and return it.

        The channel offers the same prepare_forward / release_outputs /
        signal_dummy_outputs calls as this connector, plus its ``io``. Its
        prepare_forward returns once the worker's results are there, or
        raises after ``result_timeout_s``.
        """
        lane = self._lane
        assert lane is not None, "the PLE lane channel is reserved at load time"
        lane.result_timeout_s = result_timeout_s
        lane.bind(
            input_ids_source,
            query_start_loc_source,
            ngram_context_source,
            self._max_concurrent_batches,
        )
        if self.tp_rank == 0:
            assert self._zmq_ctx is not None
            lane.start(self._zmq_ctx, self._ipc_addr, self._max_concurrent_batches)
        return lane

    def _setup_layers(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
    ) -> dict[str, PleOffloadLayer]:
        """Attach output buffers and semaphores to GPU PLE placeholders."""
        layers = {
            name: module
            for name, module in model.named_modules()
            if isinstance(module, PleOffloadLayer)
        }
        if not layers:
            raise RuntimeError(
                "VLLM_PLE_CPU_OFFLOAD is enabled, but the model has no PleOffloadLayer"
            )

        config = vllm_config.model_config.hf_text_config
        mode = vllm_config.kernel_config.ple_result_transport
        try:
            for slot, (name, layer) in enumerate(layers.items()):
                layer._offload_slot = slot
                for channel in self._channels():
                    # The CPU worker writes results here through CUDA IPC. The
                    # GPU placeholder waits on the paired semaphore.
                    output_buffer = torch.empty(
                        channel.max_num_tokens,
                        int(config.ple_embed_dim),
                        dtype=layer.get_offload_output_dtype(
                            vllm_config.model_config.dtype
                        ),
                        device=self.device,
                    )
                    region = None
                    reason = None
                    if channel is not self._main:
                        # The lane reads its ready flags on the CPU (see
                        # _Channel.prepare_forward), so they are in host
                        # memory whatever the main channel uses.
                        try:
                            region = HostResultRegion.create(output_buffer)
                        except (RuntimeError, ValueError) as error:
                            raise RuntimeError(
                                "The prefill lane needs mapped host memory for "
                                f"its PLE results, which failed ({error}); turn "
                                "the lane or the PLE CPU offload off"
                            ) from error
                    elif mode != "cuda":
                        if vllm_config.speculative_config is not None:
                            reason = "speculative_transport_not_qualified"
                        elif envs.VLLM_SM70_QWEN38_HYBRID_PLE:
                            reason = "hybrid_local_decode"
                        else:
                            try:
                                region = HostResultRegion.create(output_buffer)
                            except (RuntimeError, ValueError) as error:
                                reason = str(error)
                        if region is None and mode == "mapped":
                            raise RuntimeError(
                                f"Mapped PLE result transport rejected: {reason}"
                            )
                    sem = CpuGpuSemaphore(self.device, host_region=region)
                    channel.add_layer(name, output_buffer, sem, region)
                    if channel is not self._main:
                        continue
                    # The layers hold the main channel's results, so the main
                    # path reads exactly what it read before lanes existed.
                    if region is not None:
                        layer._cpu_output_buffer = region.result
                    layer.setup_cross_process_offload(output_buffer, sem)
                    vllm_config.kernel_config.ple_result_transports[name] = {
                        "mode": "mapped" if region is not None else "cuda",
                        "reason": reason,
                        "pinned_result_bytes": region.pinned_bytes if region else 0,
                        "scope": "prepared_layer_transport",
                    }
        except Exception:
            for channel in self._channels():
                for region in channel.host_result_regions.values():
                    region.close()
                channel.host_result_regions.clear()
            raise
        return layers

    def _register_with_offload_worker(
        self, vllm_config: VllmConfig, ipc_addr: str
    ) -> None:
        """Register CUDA IPC outputs and shared CPU inputs with the worker."""
        # Each GPU worker owns distinct output buffers, while TP0's shared
        # inputs become the request source for its DP rank.
        main = self._main.buffers()
        registration = PleOffloadRegistration(
            worker_id=(
                self.dp_rank * vllm_config.parallel_config.world_size
                + vllm_config.parallel_config.rank
            ),
            tp_rank=self.tp_rank,
            dp_rank=self.dp_rank,
            gpu_output_buffers=main.gpu_output_buffers,
            sem_flag_tensors=main.sem_flag_tensors,
            cpu_output_buffers=main.cpu_output_buffers,
            input_ids_buf=main.input_ids_buf,
            query_start_loc_buf=main.query_start_loc_buf,
            ngram_context_buf=main.ngram_context_buf,
            remote_placements={
                name: placement
                for name, layer in self._layers.items()
                if (placement := layer.remote_placement()) is not None
            },
            lane=self._lane.buffers() if self._lane is not None else None,
        )

        payload = _dump_registration(registration)
        for channel in self._channels():
            for region in channel.host_result_regions.values():
                region.validate_registration()
        assert self._registration_socket is not None
        self._registration_socket.send(payload)

        logger.info(
            "PleOffload: registered %d PleOffloadLayer(s) "
            "(dp_rank=%d, tp_rank=%d, ipc_addr=%s): %s",
            len(self._layers),
            self.dp_rank,
            self.tp_rank,
            ipc_addr,
            sorted(self._layers),
        )
        if self._lane is not None:
            logger.info(
                "PleOffload: lane channel reserved for %d tokens, %d GPU bytes",
                self._lane.max_num_tokens,
                sum(t.numel() * t.element_size() for t in self._lane.gpu_outputs),
            )

    def prepare_forward(
        self,
        num_reqs: int,
        num_tokens: int,
        dummy_run: bool,
        use_local_model: bool = False,
    ) -> None:
        """Submit the main runner's inputs or satisfy a dummy forward's wait."""
        self._main.prepare_forward(num_reqs, num_tokens, dummy_run, use_local_model)

    def signal_dummy_outputs(self, num_tokens: int) -> None:
        """Locally satisfy the main channel's PLE waits."""
        self._main.signal_dummy_outputs(num_tokens)

    def release_outputs(self) -> None:
        """Mark the main channel's output buffers reusable."""
        self._main.release_outputs()

    def close(self) -> None:
        """Stop request transport and release host registrations."""
        stopped = True
        for channel in reversed(self._channels()):
            stopped = channel.close() and stopped
        if not stopped:
            # A request thread may still access the ZMQ context.
            return
        if self._registration_socket is not None:
            self._registration_socket.close(linger=0)
            self._registration_socket = None
        if self._zmq_ctx is not None:
            self._zmq_ctx.term()
            self._zmq_ctx = None
