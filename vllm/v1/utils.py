# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import argparse
import contextlib
import json
import multiprocessing
import socket
import subprocess
import threading
import time
import weakref
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from multiprocessing import connection
from multiprocessing.process import BaseProcess
from multiprocessing.queues import Queue
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    TypeVar,
    Union,
    overload,
)

import torch
import uvloop
from torch.autograd.profiler import record_function

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.usage.usage_lib import (
    UsageContext,
    is_usage_stats_enabled,
    sanitize_usage_value,
    usage_message,
)
from vllm.utils.network_utils import get_open_zmq_ipc_path, get_tcp_uri
from vllm.utils.process_reaping import ProcessRetirement, reap_processes
from vllm.utils.system_utils import decorate_logs, kill_process_tree, set_process_title
from vllm.v1.core.sched.output import SchedulerOutput

if TYPE_CHECKING:
    import numpy as np

    from vllm.v1.engine.coordinator import DPCoordinator
    from vllm.v1.engine.utils import (
        CoreEngineActorManager,
        CoreEngineProcManager,
        EngineZmqAddresses,
    )

logger = init_logger(__name__)

T = TypeVar("T")


class ConstantList(Generic[T], Sequence):
    def __init__(self, x: list[T]) -> None:
        self._x = x

    def append(self, item):
        raise TypeError("Cannot append to a constant list")

    def extend(self, item):
        raise TypeError("Cannot extend a constant list")

    def insert(self, item):
        raise TypeError("Cannot insert into a constant list")

    def pop(self, item):
        raise TypeError("Cannot pop from a constant list")

    def remove(self, item):
        raise TypeError("Cannot remove from a constant list")

    def clear(self):
        raise TypeError("Cannot clear a constant list")

    def index(self, item: T, start: int = 0, stop: int | None = None) -> int:
        return self._x.index(item, start, stop if stop is not None else len(self._x))

    @overload
    def __getitem__(self, item: int) -> T: ...

    @overload
    def __getitem__(self, s: slice, /) -> list[T]: ...

    def __getitem__(self, item: int | slice) -> T | list[T]:
        return self._x[item]

    @overload
    def __setitem__(self, item: int, value: T): ...

    @overload
    def __setitem__(self, s: slice, value: T, /): ...

    def __setitem__(self, item: int | slice, value: T | list[T]):
        raise TypeError("Cannot set item in a constant list")

    def __delitem__(self, item):
        raise TypeError("Cannot delete item from a constant list")

    def __iter__(self):
        return iter(self._x)

    def __contains__(self, item):
        return item in self._x

    def __len__(self):
        return len(self._x)

    def __repr__(self):
        return f"ConstantList({self._x})"

    def copy(self) -> list[T]:
        return self._x.copy()


class CpuGpuBuffer:
    """Buffer to easily copy tensors between CPU and GPU."""

    def __init__(
        self,
        *size: int | torch.SymInt,
        dtype: torch.dtype,
        device: torch.device,
        pin_memory: bool,
        with_numpy: bool = True,
    ) -> None:
        # these buffers are mutable runtime state, so allocate them as normal
        with torch.inference_mode(False):
            self.cpu = torch.zeros(
                *size, dtype=dtype, device="cpu", pin_memory=pin_memory
            )
            self.gpu = torch.zeros_like(self.cpu, device=device)
        self.np: np.ndarray
        # To keep type hints simple (avoiding generics and subclasses), we
        # only conditionally create the numpy array attribute. This can cause
        # AttributeError if `self.np` is accessed when `with_numpy=False`.
        if with_numpy:
            if dtype == torch.bfloat16:
                raise ValueError(
                    "Bfloat16 torch tensors cannot be directly cast to a "
                    "numpy array, so call CpuGpuBuffer with with_numpy=False"
                )
            self.np = self.cpu.numpy()
        self._staged_gpu_copies: list[tuple[torch.cuda.Event, torch.Tensor]] = []

    def _prune_staged_gpu_copies(self) -> None:
        if not self._staged_gpu_copies:
            return
        self._staged_gpu_copies = [
            (event, tensor)
            for event, tensor in self._staged_gpu_copies
            if not event.query()
        ]

    def copy_to_gpu(self, n: int | None = None) -> torch.Tensor:
        if n is None:
            return self.gpu.copy_(self.cpu, non_blocking=True)
        return self.gpu[:n].copy_(self.cpu[:n], non_blocking=True)

    def copy_view_to_gpu_staged(
        self, src: torch.Tensor, dst: torch.Tensor
    ) -> torch.Tensor:
        if self.gpu.device.type != "cuda":
            return dst.copy_(src, non_blocking=True)

        self._prune_staged_gpu_copies()
        if len(self._staged_gpu_copies) >= 64:
            event, _ = self._staged_gpu_copies.pop(0)
            event.synchronize()

        staging = torch.empty(
            src.shape, dtype=src.dtype, device="cpu", pin_memory=src.is_pinned()
        )
        staging.copy_(src)
        result = dst.copy_(staging, non_blocking=True)

        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(self.gpu.device))
        self._staged_gpu_copies.append((event, staging))
        return result

    def copy_to_gpu_staged(self, n: int | None = None) -> torch.Tensor:
        src = self.cpu if n is None else self.cpu[:n]
        dst = self.gpu if n is None else self.gpu[:n]
        return self.copy_view_to_gpu_staged(src, dst)

    def copy_to_cpu(self, n: int | None = None) -> torch.Tensor:
        """NOTE: Because this method is non-blocking, explicit synchronization
        is needed to ensure the data is copied to CPU."""
        if n is None:
            return self.cpu.copy_(self.gpu, non_blocking=True)
        return self.cpu[:n].copy_(self.gpu[:n], non_blocking=True)


def get_engine_client_zmq_addr(
    local_only: bool,
    host: str,
    port: int = 0,
) -> str:
    """Return an IPC path (``local_only=True``) or ``tcp://host:port``.

    ``port=0`` lets the kernel assign the port at ``bind()`` time; the
    caller must recover it via ``getsockopt(zmq.LAST_ENDPOINT)``."""
    if local_only:
        return get_open_zmq_ipc_path()
    return get_tcp_uri(host, port)


class APIServerProcessManager:
    """Manages a group of API server processes.

    Handles creation, monitoring, and termination of API server worker
    processes. Also monitors extra processes to check if they are healthy.
    """

    def __init__(
        self,
        listen_address: str,
        sock: Any,
        args: argparse.Namespace,
        num_servers: int,
        input_addresses: list[str],
        output_addresses: list[str],
        target_server_fn: Callable | None = None,
        stats_update_address: str | None = None,
        tensor_queue: Queue | None = None,
    ):
        """Initialize and start API server worker processes.

        ``input_addresses``/``output_addresses`` may contain
        ``tcp://host:0`` placeholders; each child must report the actual
        bound endpoint over its ``actual_address_pipe`` in ``client_config``
        and the parent collects them via
        :py:meth:`gather_actual_addresses`.

        Args:
            target_server_fn: Override function to call for each API server process
            listen_address: Address to listen for client connections
            sock: Socket for client connections
            args: Command line arguments
            num_servers: Number of API server processes to start
            input_addresses: Input addresses for each API server
            output_addresses: Output addresses for each API server
            stats_update_address: Optional stats update address
            tensor_queue: Optional tensor IPC queue for sharing MM tensors
        """
        self.listen_address = listen_address
        self.sock = sock
        self.args = args

        spawn_context = multiprocessing.get_context("spawn")
        self.processes: list[BaseProcess] = []
        self._address_pipes: list[connection.Connection] = []

        for i, in_addr, out_addr in zip(
            range(num_servers), input_addresses, output_addresses
        ):
            client_config: dict[str, Any] = {
                "input_address": in_addr,
                "output_address": out_addr,
                "client_count": num_servers,
                "client_index": i,
            }
            if stats_update_address is not None:
                client_config["stats_update_address"] = stats_update_address
            if tensor_queue is not None:
                client_config["tensor_queue"] = tensor_queue

            parent_recv, child_send = spawn_context.Pipe(duplex=False)
            self._address_pipes.append(parent_recv)
            client_config["actual_address_pipe"] = child_send

            proc = spawn_context.Process(
                target=target_server_fn or run_api_server_worker_proc,
                name=f"ApiServer_{i}",
                args=(listen_address, sock, args, client_config),
            )
            self.processes.append(proc)
            proc.start()

            # Drop parent's write end so reader sees EOF on child death.
            child_send.close()

        logger.info("Started %d API server processes", len(self.processes))

        # Shutdown only the API server processes on garbage collection
        # The extra processes are managed by their owners
        self._finalizer = weakref.finalize(self, shutdown, self.processes)

    def gather_actual_addresses(
        self,
        timeout: float = envs.VLLM_ENGINE_READY_TIMEOUT_S,
    ) -> tuple[list[str], list[str]]:
        """Return (inputs, outputs) reported by each child, indexed by
        ``client_index``. Raises ``RuntimeError`` on timeout or premature
        child exit."""
        n = len(self._address_pipes)
        inputs: list[str | None] = [None] * n
        outputs: list[str | None] = [None] * n
        pending: dict[connection.Connection, int] = {
            pipe: i for i, pipe in enumerate(self._address_pipes)
        }
        sentinel_to_idx: dict[Any, int] = {
            proc.sentinel: i for i, proc in enumerate(self.processes)
        }

        deadline = time.monotonic() + timeout
        try:
            while pending:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    missing = [self.processes[i].name for i in pending.values()]
                    raise RuntimeError(
                        f"Timed out after {timeout:.1f}s waiting for "
                        f"API server(s) to report bound ZMQ addresses: "
                        f"{missing}"
                    )
                waitables: list[Any] = list(pending.keys()) + list(
                    sentinel_to_idx.keys()
                )
                ready = connection.wait(waitables, timeout=remaining)
                # Drain pipes before checking sentinels: a child that sent
                # its message and then exited can surface both events in
                # the same poll, and we must record the success first.
                for item in ready:
                    if isinstance(item, connection.Connection) and item in pending:
                        idx = pending.pop(item)
                        try:
                            msg: dict[str, str] = item.recv()
                        except EOFError as e:
                            raise RuntimeError(
                                f"API server {self.processes[idx].name} "
                                f"closed its address pipe without "
                                f"reporting its bound ZMQ addresses"
                            ) from e
                        inputs[idx] = msg["input_address"]
                        outputs[idx] = msg["output_address"]
                        item.close()
                for item in ready:
                    if item in sentinel_to_idx:
                        idx = sentinel_to_idx.pop(item)
                        pipe = self._address_pipes[idx]
                        if pipe in pending:
                            proc = self.processes[idx]
                            raise RuntimeError(
                                f"API server process {proc.name} exited "
                                f"(code={proc.exitcode}) before reporting "
                                f"its bound ZMQ addresses"
                            )
        finally:
            for pipe in pending:
                with contextlib.suppress(Exception):
                    pipe.close()

        return inputs, outputs  # type: ignore[return-value]

    def shutdown(self, timeout: float | None = None) -> None:
        """Shutdown API server processes with configurable timeout"""
        for pipe in self._address_pipes:
            with contextlib.suppress(Exception):
                pipe.close()
        self._address_pipes = []

        if self._finalizer.detach() is not None:
            shutdown(self.processes, timeout=timeout)


def rust_frontend_args(
    args: argparse.Namespace,
    *,
    media_options: dict[str, object] | None = None,
    hf_sanitize: bool = False,
) -> str:
    """Serialize the resolved serve arguments once for dry-run and launch."""
    from vllm.entrypoints.utils import jsonify_non_default_args

    if args.enable_lora or args.lora_modules:
        raise ValueError(
            "Rust forward probes do not support --enable-lora or --lora-modules"
        )
    # The Rust dry-run ignores unknown Python-only renderer options.
    if args.enable_dashboard:
        raise ValueError("Rust frontend does not support --enable-dashboard")
    payload = jsonify_non_default_args(args, exclude={"api_server_count"})
    # Native Qwen4 already encodes client text with encode_ordinary.
    if args.sanitize_control_tokens and args.tokenizer_mode != "qwen4":
        if not hf_sanitize or args.tokenizer_mode not in ("auto", "hf"):
            raise ValueError("Unsupported Rust renderer for --sanitize-control-tokens")
        # An older binary must reject this renderer during its startup probe.
        payload["tokenizer_mode"] = "hf_sanitized"
    payload["model_tag"] = args.model_tag or args.model
    # ReVolta defaults to thinking off. Omitting this value changes Qwen prompts.
    payload["default_chat_template_kwargs"] = args.default_chat_template_kwargs
    payload["engine_ready_timeout_secs"] = envs.VLLM_ENGINE_READY_TIMEOUT_S
    payload["http_timeout_keep_alive"] = envs.VLLM_HTTP_TIMEOUT_KEEP_ALIVE
    # In managed mode serde bypasses clap's environment parsing.
    payload["skip_model_name_validation"] = envs.VLLM_SKIP_MODEL_NAME_VALIDATION
    payload["enable_responses_api_store"] = envs.VLLM_ENABLE_RESPONSES_API_STORE
    payload["max_n_sequences"] = envs.VLLM_MAX_N_SEQUENCES
    payload["server_dev_mode"] = envs.VLLM_SERVER_DEV_MODE
    payload["http_max_request_body_size"] = envs.VLLM_HTTP_MAX_REQUEST_BODY_SIZE
    if media_options is not None:
        # The launcher translates validated IO options to processor settings.
        payload.pop("media_io_kwargs", None)
        payload.update(media_options)
    return json.dumps(payload, sort_keys=True)


def check_rust_frontend(binary_path: str, args_json: str) -> None:
    """Reject unsupported options before spawning the engine processes."""
    try:
        result = subprocess.run(
            [binary_path, "frontend", "--dry-run", "--args-json", args_json],
            capture_output=True,
            text=True,
            timeout=120,  # Match upstream's budget for a cold tokenizer cache.
        )
    except subprocess.TimeoutExpired as exc:
        # The original command includes all serve arguments, including API keys.
        raise RuntimeError(
            f"Rust frontend dry-run timed out after {exc.timeout} seconds"
        ) from None
    if result.returncode:
        raise RuntimeError(
            f"Rust frontend dry-run exited with {result.returncode}. "
            f"Check the installed binary with {binary_path} --version"
        )
    try:
        verdict = json.loads(result.stdout)
        if verdict["supported"] is True:
            # Older binaries accept the directory but reject file URLs at runtime.
            if verdict.get("local_media_budget") or not json.loads(args_json).get(
                "allowed_local_media_path"
            ):
                return
            reason = "the installed binary lacks local media budget support"
        else:
            reason = verdict["reason"]
    except (ValueError, KeyError, TypeError):
        raise RuntimeError("Invalid Rust frontend dry-run verdict") from None
    raise ValueError(f"Rust frontend does not support this configuration: {reason}")


class RustFrontendProcessManager:
    """Launch the Rust frontend with the HTTP and both local ZMQ listeners."""

    def __init__(
        self,
        binary_path: str,
        sock: socket.socket,
        args_json: str,
        addresses: "EngineZmqAddresses",
    ):
        # Pass bound descriptors rather than reserving and reopening ports.
        # On context exit launch_core_engines sends these endpoints to EngineCore.
        with (
            sock,
            socket.create_server(("127.0.0.1", 0)) as inputs,
            socket.create_server(("127.0.0.1", 0)) as outputs,
        ):
            addresses.inputs[0] = get_tcp_uri(*inputs.getsockname())
            addresses.outputs[0] = get_tcp_uri(*outputs.getsockname())
            fds = (sock.fileno(), inputs.fileno(), outputs.fileno())
            cmd = [
                binary_path,
                "frontend",
                "--listen-fd",
                str(fds[0]),
                "--input-listener-fd",
                str(fds[1]),
                "--output-listener-fd",
                str(fds[2]),
                "--args-json",
                args_json,
            ]
            logger.info("Launching Rust frontend: %s", binary_path)
            self._proc = subprocess.Popen(cmd, pass_fds=fds)

        # Create a process wrapper with a sentinel fd for monitoring
        self.processes: list[_SubprocessWrapper] = [
            _SubprocessWrapper(self._proc, "RustFrontend")
        ]

        self._finalizer = weakref.finalize(self, _shutdown_subprocesses, self.processes)

    def shutdown(self, timeout: float | None = None) -> None:
        if self._finalizer.detach() is not None:
            _shutdown_subprocesses(self.processes, timeout=timeout)


class _SubprocessWrapper:
    """Wraps subprocess.Popen to provide the BaseProcess-like interface
    needed by wait_for_completion_or_failure."""

    def __init__(self, proc, name: str):
        self._proc = proc
        self.name = name
        self.pid = proc.pid
        self._sentinel_conn: connection.Connection | None = None
        self._sentinel_send: connection.Connection | None = None

        # Use a Pipe-based sentinel so subprocess monitoring works uniformly
        # across platforms with multiprocessing.connection.wait().
        recv, send = connection.Pipe(duplex=False)
        self._sentinel_conn = recv
        self._sentinel_send = send

        def monitor_subprocess() -> None:
            try:
                proc.wait()
            finally:
                with contextlib.suppress(Exception):
                    send.close()

        threading.Thread(
            target=monitor_subprocess, daemon=True, name=f"{name}Monitor"
        ).start()

    @property
    def sentinel(self):
        return self._sentinel_conn

    @property
    def exitcode(self) -> int | None:
        return self._proc.returncode if self._proc.poll() is not None else None

    def is_alive(self) -> bool:
        return self._proc.poll() is None

    def terminate(self):
        self._proc.terminate()

    def join(self, timeout=None):
        with contextlib.suppress(Exception):
            self._proc.wait(timeout=timeout)

    def __del__(self):
        with contextlib.suppress(Exception):
            if self._sentinel_conn is not None:
                self._sentinel_conn.close()
            if self._sentinel_send is not None:
                self._sentinel_send.close()


def _shutdown_subprocesses(
    procs: list[_SubprocessWrapper], timeout: float | None = None
) -> None:
    """Shutdown subprocess wrappers (mirrors the shutdown() function)."""
    if timeout is None:
        timeout = 0.0
    timeout = max(timeout, 5.0)

    for proc in procs:
        if proc.is_alive():
            proc.terminate()

    deadline = time.monotonic() + timeout
    for proc in procs:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        if proc.is_alive():
            proc.join(remaining)

    for proc in procs:
        if proc.is_alive() and (pid := proc.pid) is not None:
            kill_process_tree(pid)


def run_api_server_worker_proc(
    listen_address, sock, args, client_config=None, **uvicorn_kwargs
) -> None:
    """Entrypoint for individual API server worker processes."""

    from vllm.entrypoints.openai.api_server import run_server_worker

    client_config = client_config or {}
    server_index = client_config.get("client_index", 0)

    # Set process title and add process-specific prefix to stdout and stderr.
    set_process_title("APIServer", str(server_index))
    decorate_logs()

    uvloop.run(
        run_server_worker(listen_address, sock, args, client_config, **uvicorn_kwargs)
    )


def wait_for_completion_or_failure(
    api_server_manager: "APIServerProcessManager | RustFrontendProcessManager",
    engine_manager: Union["CoreEngineProcManager", "CoreEngineActorManager"]
    | None = None,
    coordinator: "DPCoordinator | None" = None,
) -> None:
    """Wait for all processes to complete or detect if any fail.

    Raises an exception if any process exits with a non-zero status.

    Args:
        api_server_manager: The manager for API servers.
        engine_manager: The manager for engine processes.
            If CoreEngineProcManager, it manages local engines;
            if CoreEngineActorManager, it manages all engines.
        coordinator: The coordinator for data parallel.
    """

    core_shutdown_recv = None
    try:
        logger.info("Waiting for API servers to complete ...")
        # Create a mapping of sentinels to their corresponding processes
        # for efficient lookup
        sentinel_to_proc: dict[Any, BaseProcess | _SubprocessWrapper | None] = {
            proc.sentinel: proc for proc in api_server_manager.processes
        }

        if coordinator:
            sentinel_to_proc[coordinator.proc.sentinel] = coordinator.proc

        if engine_manager:
            core_shutdown_recv, core_shutdown_send = connection.Pipe(duplex=False)

            def monitor_engines():
                try:
                    engine_manager.monitor_engine_liveness()
                finally:
                    core_shutdown_send.close()

            # start monitor for engine liveness
            threading.Thread(target=monitor_engines, daemon=True).start()
            sentinel_to_proc[core_shutdown_recv] = None  # type: ignore[assignment]

        # Check if any process terminates
        while sentinel_to_proc:
            # Wait for any process to terminate (or engine shutdown signal)
            ready_sentinels: list[Any] = connection.wait(sentinel_to_proc)

            if engine_manager and (reason := engine_manager.failure_reason):
                raise RuntimeError(reason)

            # Process any terminated processes
            for sentinel in ready_sentinels:
                proc = sentinel_to_proc.pop(sentinel)

                # Check if process exited with error
                if proc is not None and proc.exitcode != 0:
                    raise RuntimeError(
                        f"Process {proc.name} (PID: {proc.pid}) "
                        f"died with exit code {proc.exitcode}"
                    )
                if isinstance(proc, _SubprocessWrapper):
                    # The sole Rust frontend exited. Let the launcher stop the engine.
                    return
    except KeyboardInterrupt:
        logger.info("Received KeyboardInterrupt, shutting down API servers...")
    except Exception as e:
        logger.exception("Exception occurred while running API servers: %s", str(e))
        raise
    finally:
        if core_shutdown_recv is not None:
            core_shutdown_recv.close()


# Note(rob): shutdown function cannot be a bound method,
# else the gc cannot collect the object.
def shutdown(
    procs: list[BaseProcess],
    timeout: float | None = None,
    *,
    retirements: dict[BaseProcess, "ProcessRetirement"] | None = None,
    reap_timeout: float = 0,
) -> None:
    """Shutdown processes with timeout.

    Args:
        procs: List of processes to shutdown
        timeout: Maximum time in seconds to wait for graceful shutdown
    """
    if timeout is None:
        # Keep a small grace period for best-effort cleanup paths that do not
        # have a user-configured shutdown timeout.
        timeout = 5.0

    if retirements is not None:
        # A terminal receipt suppresses further signals while the process is
        # only waiting for finalizers/kernel exit. It is not proof of exit.
        for proc in procs:
            receipt = retirements.get(proc)
            if proc.is_alive() and not (receipt is not None and receipt.observe()):
                proc.terminate()

        def kill(proc: BaseProcess) -> None:
            if (pid := proc.pid) is not None:
                kill_process_tree(pid)

        unreaped = reap_processes(
            procs,
            retirements,
            reap_timeout=reap_timeout,
            graceful_timeout=timeout,
            terminate_timeout=None,
            kill=kill,
        )
        if unreaped:
            logger.warning(
                "Engine processes still alive after SIGKILL: %s",
                ", ".join(f"{proc.name} (pid {proc.pid})" for proc in unreaped),
            )
        return

    # Shutdown the process.
    for proc in procs:
        if proc.is_alive():
            proc.terminate()

    # Allow time for remaining procs to terminate.
    deadline = time.monotonic() + timeout
    for proc in procs:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        if proc.is_alive():
            proc.join(remaining)

    for proc in procs:
        if proc.is_alive() and (pid := proc.pid) is not None:
            kill_process_tree(pid)


def copy_slice(
    from_tensor: torch.Tensor, to_tensor: torch.Tensor, length: int
) -> torch.Tensor:
    """
    Copy the first length elements of a tensor into another tensor in a
    non-blocking manner.

    Used to copy pinned CPU tensor data to pre-allocated GPU tensors.

    Returns the sliced target tensor.
    """
    return to_tensor[:length].copy_(from_tensor[:length], non_blocking=True)


def report_usage_stats(
    vllm_config, usage_context: UsageContext = UsageContext.ENGINE_CONTEXT
) -> None:
    """Report usage statistics if enabled.

    Best effort by design: reading the configuration must never break a
    startup, so any error here is swallowed with a debug line.
    """

    if not is_usage_stats_enabled():
        return

    try:
        _report_usage_stats(vllm_config, usage_context)
    except Exception as e:  # noqa: BLE001 - telemetry must not affect the engine
        logger.debug("ReVolta usage report skipped: %s", type(e).__name__)


def _revolta_usage_summary(vllm_config) -> dict[str, Any]:
    """ReVolta configuration summary: numbers and mode names only.

    Deliberately excludes anything request-scoped or host-scoped: no prompts,
    outputs, model paths, served model names, host names, IP addresses or
    operator-defined strings.
    """
    parallel_config = getattr(vllm_config, "parallel_config", None)
    model_config = getattr(vllm_config, "model_config", None)

    # Active Host KV long-context mode (off by default).
    long_context_kv = getattr(
        getattr(vllm_config, "kernel_config", None), "long_context_kv", None
    )

    # Speculative decoding method and draft length; None when disabled.
    speculative = getattr(vllm_config, "speculative_config", None)

    summary: dict[str, Any] = {
        "max_model_len": getattr(model_config, "max_model_len", None),
        "decode_context_parallel_size": getattr(
            parallel_config, "decode_context_parallel_size", 1
        ),
        "enable_long_context_kv": bool(getattr(long_context_kv, "enabled", False)),
        "main_kv_placement": getattr(long_context_kv, "main_kv_placement", None),
        "speculative_method": getattr(speculative, "method", None),
        "num_speculative_tokens": getattr(speculative, "num_speculative_tokens", None),
    }
    return summary


def _report_usage_stats(vllm_config, usage_context: UsageContext) -> None:
    from vllm.model_executor.model_loader import get_architecture_class_name

    parallel_config = vllm_config.parallel_config

    # Prepare KV connector string if applicable
    kv_connector = None
    if vllm_config.kv_transfer_config is not None:
        kv_connector = vllm_config.kv_transfer_config.kv_connector

    extra_kvs = {
        # Common configuration
        "dtype": str(vllm_config.model_config.dtype),
        "block_size": vllm_config.cache_config.block_size,
        "gpu_memory_utilization": vllm_config.cache_config.gpu_memory_utilization,
        "kv_cache_memory_bytes": vllm_config.cache_config.kv_cache_memory_bytes,
        # Quantization
        "quantization": vllm_config.model_config.quantization,
        "kv_cache_dtype": str(vllm_config.cache_config.cache_dtype),
        # Feature flags
        "enable_lora": bool(vllm_config.lora_config),
        "enable_prefix_caching": vllm_config.cache_config.enable_prefix_caching,
        "enforce_eager": vllm_config.model_config.enforce_eager,
        "disable_custom_all_reduce": parallel_config.disable_custom_all_reduce,
        # Distributed parallelism settings
        "tensor_parallel_size": parallel_config.tensor_parallel_size,
        "data_parallel_size": parallel_config.data_parallel_size,
        "pipeline_parallel_size": parallel_config.pipeline_parallel_size,
        "enable_expert_parallel": parallel_config.enable_expert_parallel,
        # All2All backend for MoE expert parallel
        "all2all_backend": parallel_config.all2all_backend,
        # KV connector used
        "kv_connector": kv_connector,
        # ReVolta configuration summary (no paths, no host names)
        **_revolta_usage_summary(vllm_config),
    }

    usage_message.report_usage(
        get_architecture_class_name(vllm_config.model_config),
        usage_context,
        # Every value is screened here, at the collection site: a value that
        # could carry a path, a URL or a host name is dropped, not redacted.
        extra_kvs={
            key: sanitize_usage_value(value) for key, value in extra_kvs.items()
        },
    )


_PROFILER_FUNC = None


def record_function_or_nullcontext(name: str) -> AbstractContextManager:
    global _PROFILER_FUNC

    # fast path assume it is set
    if _PROFILER_FUNC is not None:
        return _PROFILER_FUNC(name)

    func = contextlib.nullcontext
    if envs.VLLM_CUSTOM_SCOPES_FOR_PROFILING:
        func = record_function
    elif envs.VLLM_NVTX_SCOPES_FOR_PROFILING:
        import nvtx

        func = nvtx.annotate

    _PROFILER_FUNC = func
    return func(name)


def tensor_data(tensor: torch.Tensor) -> memoryview:
    """Get the raw data of a tensor as a uint8 memoryview, useful for
    serializing and hashing.

    Args:
        tensor: The input tensor.

    Returns:
        A memoryview of the tensor data as uint8.
    """
    return tensor.flatten().cpu().contiguous().view(torch.uint8).numpy().data


@dataclass
class IterationDetails:
    num_ctx_requests: int
    num_ctx_tokens: int
    num_generation_requests: int
    num_generation_tokens: int

    def __repr__(self) -> str:
        return f"IterationDetails(num_ctx_requests={self.num_ctx_requests},\
                 num_ctx_tokens={self.num_ctx_tokens}, \
                 num_generation_requests={self.num_generation_requests}, \
                 num_generation_tokens={self.num_generation_tokens})"


def compute_iteration_details(scheduler_output: SchedulerOutput) -> IterationDetails:
    """
    Compute the number of context/generation requests and tokens
    for the current iteration's scheduler output. A requests is regarded
    as a context request if its output tokens are still 0, an extended chunk
    of chunked prefill falls into this category.

    Args:
        scheduler_output: The scheduler output for the current iteration.

    Returns:
        An IterationDetails object containing the number of
        context/generation requests and tokens.
    """
    num_context_requests = 0
    num_context_tokens = 0
    num_generation_requests = 0
    num_generation_tokens = 0
    new_req_ids = {new_req.req_id for new_req in scheduler_output.scheduled_new_reqs}
    for req_id, num_tokens in scheduler_output.num_scheduled_tokens.items():
        if scheduler_output.scheduled_cached_reqs.is_context_phase(req_id) or (
            req_id in new_req_ids
        ):
            num_context_requests += 1
            num_context_tokens += num_tokens
        else:
            num_generation_requests += 1
            num_generation_tokens += num_tokens
    return IterationDetails(
        num_context_requests,
        num_context_tokens,
        num_generation_requests,
        num_generation_tokens,
    )
