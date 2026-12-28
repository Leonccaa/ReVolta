# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill lane: long prompts prefill on a side thread beside the main path.

``PrefillLaneRunner`` shares the main runner's model, draft model and KV
cache, keeps its own request state, inputs, metadata builders and block
tables, runs eager (with ``cuda_graphs``, the full tier's chunks replay
piecewise CUDA graphs of its sequence-parallel view), and reruns none of the
load-time preparation of shared modules. Start-up: ``PrefillLane.create``
(after the main compile warm-up, before memory profiling) reserves the lane
buffers and runs one forward without attention, so the profile counts both;
``finish_setup`` (after the KV cache exists) binds the KV cache, runs one full
forward per SM tier, freezes the scope and captures the full tier's graphs.

With host KV the lane runs on the store's ``HostHistoryRunnerView``: the QSA
layers read it through the scope, each job starts it on the hot slots the
scheduler lent the job (``LaneJob.host_hot_ids``) and each chunk plans its
passes and staged writes there, as the main runner does for a step.

Before each chunk the lane picks an SM tier from the main path's load: the
full tier (every SM but ``main_reserved_sms``), with chunks up to
``chunk_tokens_full``, while the main path is idle; a smaller green-context
partition, with chunks up to ``chunk_tokens``, while it runs requests. The
load is the number of requests in the main path's latest step; the TP ranks
take its maximum before each chunk, so all of them run the same chunks on the
same tier.
"""

from __future__ import annotations

import copy
import faulthandler
import functools
import os
import queue
import sys
import threading
import time
from collections.abc import Generator, Iterable, Sequence
from concurrent.futures import Future
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, cast

import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.model_executor.offloader import get_offloader, set_offloader
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.encoder_budget import MultiModalBudget
from vllm.utils.mem_utils import format_gib, scoped_allocator_max_split
from vllm.v1.core.sched.output import (
    CachedRequestData,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.lane import (
    compact_lane_buffers,
    lane_encodes_for_main,
    lane_takes_multimodal,
    lane_unsupported_reason,
    overlay,
    prefill_lane_chunk_limits,
    twin_kv_off_reason,
)
from vllm.v1.lane import pipeline as lane_pipeline
from vllm.v1.lane.jobs import (
    MIN_LANE_CHUNK_TOKENS,
    PIPELINE_SEGMENT,
    LaneJob,
    LaneReport,
    aligned_chunk_sizes,
    full_tier_chunk_sizes,
    next_chunk_end,
    plan_chunks,
)
from vllm.v1.lane.pipeline import Baton, PipelineAborted, set_baton
from vllm.v1.lane.runtime import LaneRuntime, is_stop, run_call, run_in_scope
from vllm.v1.lane.scope import (
    RunnerScope,
    lane_reserve,
    lane_support,
    scoped_get,
    scoped_set,
)
from vllm.v1.worker.gpu.attn_utils import init_attn_backend
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager
from vllm.v1.worker.gpu.mamba_align import LAYER_PRECOPY
from vllm.v1.worker.gpu.model_runner import HC_SP_MIN_TOKENS, GPUModelRunner
from vllm.v1.worker.gpu.model_states import init_model_state
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.eagle.cudagraph import (
    DecodeEagleCudaGraphManager,
    PrefillEagleCudaGraphManager,
)
from vllm.v1.worker.gpu.spec_decode.eagle.speculator import EagleSpeculator

if TYPE_CHECKING:
    from vllm.config import CompilationConfig, VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        ReplicaWriteHashes,
    )
    from vllm.forward_context import ForwardContext
    from vllm.v1.lane.partition import SmPartition

logger = init_logger(__name__)

__all__ = ["PrefillLane", "PrefillLaneRunner"]

# How long an idle step waits for the lane before returning, so an engine with
# only lane work does not spin (as in PR #71544).
IDLE_WAIT_S = 0.005

# Estimate from a 40-layer forward with about 3000 kernels per captured size.
GRAPH_NODES_PER_LAYER = 75
# With the shared allocator, V100 TP4 retained 156 MiB outside the
# scratch segments for five 48-layer graphs and 30 MiB for one more.
SHARED_GRAPH_NODE_BYTES = 9 * 1024
# On top of the graph pool estimate (the view's eager peak): what capture
# allocates beyond it (pieces' outputs kept across graphs) and the node
# estimate's error.
GRAPH_POOL_MARGIN = 1.1


# How long a rank waits at a lane agreement for the others when
# --cpu-distributed-timeout-seconds is not set. Each agreement follows TP-wide
# NCCL collectives (memory profiling, graph capture), so healthy ranks arrive
# close together.
LANE_SETUP_WAIT_S = 300.0


def _wait_for_ranks(group, vllm_config: VllmConfig) -> None:
    """Fail start-up on every rank if one has not reached the same lane
    agreement in time: a rank that failed earlier (e.g. in memory profiling)
    never comes, and Gloo alone would wait for it for its group timeout (30
    minutes by default). The wait is --cpu-distributed-timeout-seconds, else
    LANE_SETUP_WAIT_S."""
    from vllm.distributed.utils import wait_for_ranks

    configured = vllm_config.parallel_config.cpu_distributed_timeout_seconds
    timeout_s = LANE_SETUP_WAIT_S if configured is None else float(configured)
    missing = wait_for_ranks(group.cpu_group, "prefill_lane_setup", timeout_s)
    if missing:
        raise RuntimeError(
            f"Prefill lane setup: ranks {missing} did not reach it within "
            f"{timeout_s:g} s (see their logs; --cpu-distributed-timeout-seconds "
            "sets the wait)"
        )


def _max_rank(value: int, vllm_config: VllmConfig) -> int:
    """The largest ``value`` over the ranks. Every rank takes the same lane
    decision, or a lane job would wait on a rank without a lane."""
    from vllm.distributed.parallel_state import get_world_group

    group = get_world_group()
    _wait_for_ranks(group, vllm_config)
    t = torch.tensor([value], dtype=torch.int64)
    torch.distributed.all_reduce(
        t, op=torch.distributed.ReduceOp.MAX, group=group.cpu_group
    )
    return int(t.item())


def _any_rank(flag: bool, vllm_config: VllmConfig) -> bool:
    """Whether ``flag`` holds on any rank (see _max_rank)."""
    return _max_rank(int(flag), vllm_config) > 0


def _raise_on_any_rank(failure: str, vllm_config: VllmConfig) -> None:
    """Raise on every rank if ``failure`` is set on any: a DCP lane group's
    setup failure otherwise reaches the engine only after rank 0, in another
    group, times out in its first lane collective."""
    from vllm.distributed.parallel_state import get_world_group

    group = get_world_group()
    _wait_for_ranks(group, vllm_config)
    failures: list[str] = [""] * group.world_size
    torch.distributed.all_gather_object(failures, failure, group=group.cpu_group)
    if any(failures):
        reasons = "; ".join(
            f"rank {rank}: {reason}" for rank, reason in enumerate(failures) if reason
        )
        raise RuntimeError(f"Prefill lane communicators failed ({reasons})")


_LANE_OFF = "--prefill-lane-config '{\"enabled\": false}'"


def _turn_off(config, reason: str, fix: str = "") -> None:
    """The lane cannot run (start-up; every rank decides alike). On by the
    model profile's default, it turns itself off with a warning; turned on
    explicitly, start-up fails with ``reason`` and how to change it."""
    if config.enabled_by_default:
        logger.warning("Prefill lane disabled: %s", reason)
        return
    raise RuntimeError(
        f"Prefill lane cannot run: {reason}. It was turned on with "
        f'prefill_lane_config {{"enabled": true}}. {fix}To serve without '
        f"the lane, start with {_LANE_OFF}."
    )


def _peer_access(
    device: torch.device, cpu_timeout_s: float | None
) -> tuple[bool, bool | None]:
    """Whether every TP rank can map the others' memory through CUDA IPC, as
    peer-copy collectives map every peer's staging buffer (the driver's P2P
    answer alone can be wrong), and, where TP rank 0 checks it, whether every
    pair of TP GPUs has NVLink. The main path's custom all-reduce, when on,
    already maps its peers that way (and its interconnect mode tells the
    link); otherwise TP rank 0 runs the uncached IPC probe custom all-reduce
    uses on PCIe and the platform's NVLink check (a failed query counts as
    no NVLink, as for custom all-reduce), and shares both. Collective over
    the TP group: every rank takes the same branch. ``cpu_timeout_s``: the
    CPU groups' timeout (parallel_config.cpu_distributed_timeout_seconds),
    None for the default."""
    from vllm.distributed.device_communicators.all_reduce_utils import (
        gpu_p2p_access_check_fresh,
    )
    from vllm.distributed.parallel_state import get_tp_group
    from vllm.platforms import current_platform

    tp = get_tp_group()
    ca_comm = getattr(tp.device_communicator, "ca_comm", None)
    # The TP8 hierarchical mode maps only some of the peers.
    if ca_comm is not None and not ca_comm.disabled and not ca_comm.tp8_hierarchical:
        return True, None
    # The other ranks wait in the CPU group meanwhile: the probe gives up well
    # within its timeout.
    probe_s = 60.0 if cpu_timeout_s is None else min(60.0, cpu_timeout_s / 2)
    indices: list[int] = [0] * tp.world_size
    torch.distributed.all_gather_object(indices, device.index, group=tp.cpu_group)
    found: tuple[bool, bool] | None = None
    if tp.rank_in_group == 0:
        try:
            reachable = gpu_p2p_access_check_fresh(indices, timeout_s=probe_s)
        except Exception as error:
            logger.warning("Prefill lane IPC probe failed: %s", error)
            reachable = False
        try:
            nvlink = current_platform.is_fully_connected(
                [current_platform.device_id_to_physical_device_id(i) for i in indices]
            )
        except Exception:
            nvlink = False
        found = (reachable is True, nvlink)
    results: list[tuple[bool, bool] | None] = [None] * tp.world_size
    torch.distributed.all_gather_object(results, found, group=tp.cpu_group)
    assert results[0] is not None
    return results[0]


_NO_PEER_ACCESS = (
    "the GPUs have no peer-to-peer access between them (the tensor-parallel "
    "GPUs cannot all map each other's memory through CUDA IPC, which the "
    "lane's collectives need; the experimental "
    '{"peer_copy_staging": "host"} works without it)'
)


def check_lane_peer_access(
    vllm_config: VllmConfig, device: torch.device
) -> tuple[bool, bool | None] | None:
    """_peer_access, asked before the main path's buffers exist (collective).
    Without peer access the lane turns off and the main path gets its full
    step back. None where not asked (another backend)."""
    config = vllm_config.prefill_lane_config
    if config.comm_backend != "peer_copy":
        return None
    access = _peer_access(
        device, vllm_config.parallel_config.cpu_distributed_timeout_seconds
    )
    # Staging in host shared memory needs no peer access.
    if not access[0] and config.peer_copy_staging == "device":
        _turn_off(config, _NO_PEER_ACCESS)
        vllm_config.drop_prefill_lane_step()
    return access


def _default_pairwise_min_kib(nvlink: bool | None) -> int | None:
    """prefill_lane_config.peer_copy_pairwise_min_kib when unset: 1024 on
    PCIe (one peer at a time gets each GPU about 10 GiB/s, three at once
    about 6), else off. The main path's custom all-reduce, when on, tells
    the link: its PCIe P2P modes, the mode in effect, including one forced
    by VLLM_SM70_INTERCONNECT. With it off, ``nvlink`` (``_peer_access``):
    PCIe unless every pair of TP GPUs has NVLink."""
    from vllm.distributed.parallel_state import get_tp_group

    ca_comm = getattr(get_tp_group().device_communicator, "ca_comm", None)
    if ca_comm is not None and not ca_comm.disabled:
        return 1024 if ca_comm.interconnect_mode in ("pex_p2p", "tp2_pex_p2p") else None
    return None if nvlink else 1024


def _default_concurrent_min_kib(nvlink: bool | None) -> int | None:
    """prefill_lane_config.peer_copy_concurrent_min_kib when unset: 2048 where
    every pair of TP GPUs has NVLink (``nvlink`` from _peer_access, else the
    main path's custom all-reduce mode), else off. On four NVLink V100s an
    idle 64K-token prompt reached its first token 0.37 s sooner with it."""
    if nvlink is None:
        from vllm.distributed.parallel_state import get_tp_group

        ca_comm = getattr(get_tp_group().device_communicator, "ca_comm", None)
        nvlink = ca_comm is not None and ca_comm.interconnect_mode == "nvlink"
    return 2048 if nvlink else None


def _full_tier_graph_sizes(
    main: GPUModelRunner, chunk_limits: tuple[int, int]
) -> list[int]:
    """The chunk sizes the full tier captures as piecewise CUDA graphs
    (prefill_lane_config.cuda_graphs), or none, logged with the reason.
    Needs the peer-copy communicator (its collectives stay outside the
    graphs and refuse capture), TP4 (TP2's MoE reduces inside its op), the
    lane's sequence-parallel view (the graphs are its) and state blocks
    (the full tier's forwards then come in a few sizes)."""
    config = main.vllm_config
    lane = config.prefill_lane_config
    if not lane.cuda_graphs:
        return []
    cache = config.cache_config
    if lane.comm_backend != "peer_copy":
        reason = f"comm_backend is {lane.comm_backend}, not peer_copy"
    elif config.parallel_config.tensor_parallel_size != 4:
        reason = "TP is not 4"
    elif not main._hc_sp_enabled or not hasattr(main.model, "prepare_hc_sp_lane_model"):
        reason = "the lane runs without its sequence-parallel view"
    elif cache.mamba_cache_mode != "align" or not cache.mamba_block_size:
        reason = "the model has no state blocks"
    else:
        sizes = full_tier_chunk_sizes(
            chunk_limits[1], chunk_limits[0], cache.mamba_block_size
        )
        if sizes:
            logger.info(
                "Prefill lane: the full tier runs its chunks of %s tokens as "
                "CUDA graphs.",
                sizes,
            )
            return sizes
        reason = (
            f"state blocks of {cache.mamba_block_size} tokens do not plan into "
            f"chunks of at most {chunk_limits[0]}"
        )
    logger.info("Prefill lane: no CUDA graphs (%s).", reason)
    return []


def _graph_nodes_mib(config: VllmConfig, shapes: int, *, shared: bool) -> int:
    """Estimate capture memory outside the graph pool on one rank."""
    from vllm.revolta_profiles import RevoltaModelProfile, get_revolta_model_profile

    model = config.model_config
    layers = model.get_num_layers(config.parallel_config)
    if shared:
        node_bytes = SHARED_GRAPH_NODE_BYTES
    else:
        profile = get_revolta_model_profile(model) or RevoltaModelProfile
        node_bytes = profile.lane_graph_node_bytes(model)
    return shapes * layers * GRAPH_NODES_PER_LAYER * node_bytes >> 20


def _device_used(device: torch.device) -> int:
    """Device memory in use, by whatever holds it (graph pools and the
    driver's graph instances included), after the allocator returns its
    free cached blocks."""
    torch.accelerator.synchronize(device)
    torch.accelerator.empty_cache()
    free, total = torch.accelerator.get_memory_info(device)
    return total - free


def _graph_wrappers(compilation_config: CompilationConfig) -> list:
    """The graph wrappers of the compiled view with this configuration."""
    from vllm.compilation.cuda_graph import CUDAGraphWrapper

    return [
        w
        for w in CUDAGraphWrapper._all_instances
        if w.compilation_config is compilation_config
    ]


def _use_own_graph_pool(
    compilation_config: CompilationConfig, pool: tuple[int, int] | None = None
) -> int:
    """Give the graphs of the compiled view with this configuration a memory
    pool of their own, before any is captured: the lane replays them while
    the main path replays its graphs from the global pool. Returns how many
    graph wrappers the view has."""
    from vllm.platforms import current_platform

    if pool is None:
        pool = current_platform.graph_pool_handle()
    wrappers = _graph_wrappers(compilation_config)
    for wrapper in wrappers:
        wrapper.graph_pool = pool
    return len(wrappers)


class _CommTimer:
    """Debug (prefill_lane_config.comm_timing): wall time the lane thread
    spends inside its collectives and between consecutive ones. Not timed
    while ``paused`` (a pipelined segment: two threads)."""

    # all_reduce_sum2 runs through all_reduce on the lane's communicators.
    METHODS = (
        "all_reduce",
        "all_gather",
        "all_gather_filled",
        "all_to_all",
        "reduce_scatter",
        "gather",
        "broadcast",
    )

    def __init__(self, groups: list) -> None:
        self.calls = 0
        self.inside = 0.0
        self.between = 0.0
        self.paused = False
        self._last: float | None = None
        # The peer-copy backend's own counters (time waiting for this
        # device's queued work and for the peers), where it keeps them.
        self._stats = [
            g.device_communicator.stats
            for g in groups
            if callable(getattr(g.device_communicator, "stats", None))
        ]
        self._stats_at = self._read_stats()
        for group in groups:
            comm = group.device_communicator
            for name in self.METHODS:
                fn = getattr(comm, name, None)
                if fn is not None:
                    setattr(comm, name, self._timed(fn))

    def _timed(self, fn):
        @functools.wraps(fn)
        def timed(*args, **kwargs):
            if self.paused:
                return fn(*args, **kwargs)
            start = time.perf_counter()
            if self._last is not None:
                self.between += start - self._last
            try:
                return fn(*args, **kwargs)
            finally:
                self._last = time.perf_counter()
                self.inside += self._last - start
                self.calls += 1

        return timed

    def _read_stats(self) -> dict[str, int]:
        total: dict[str, int] = {}
        for read in self._stats:
            for key, value in read().items():
                total[key] = total.get(key, 0) + value
        return total

    def start_chunk(self) -> None:
        # The CPU time before a chunk's first collective is not "between".
        self._last = None

    def take(self, pipelined: int = 0) -> str:
        out = (
            f"; collectives {self.calls} calls, {self.inside:.2f} s inside, "
            f"{self.between:.2f} s between"
        )
        if pipelined:
            out += " (pipelined forwards not timed; the native counters count them)"
        self.calls, self.inside, self.between = 0, 0.0, 0.0
        if self._stats:
            now = self._read_stats()
            d = {k: v - self._stats_at.get(k, 0) for k, v in now.items()}
            self._stats_at = now
            out += (
                f" (native: {d.get('rounds', 0)} rounds, "
                f"{d.get('local_ns', 0) / 1e9:.2f} s own queue, "
                f"{d.get('peer_ns', 0) / 1e9:.2f} s peers)"
            )
        return out


def _lane_registration(new_req: NewRequestData) -> NewRequestData:
    """The request as the lane runner adds it: with a fixed seed if it has
    none, on a copy, so the lane thread draws nothing from NumPy's
    process-wide state (the lane's samples are discarded)."""
    params = new_req.sampling_params
    if params is None or params.seed is not None:
        return new_req
    params = copy.copy(params)
    params.seed = 0
    return replace(new_req, sampling_params=params)


class _TwinThread:
    """The second lane thread of prefill_lane_config.twin_pipeline: lives in a
    scope of its own and runs what the lane thread hands it, one call at a
    time (a pipelined job's other forwards while the lane thread runs its
    own)."""

    def __init__(self, scope: RunnerScope, workspace_manager: Any) -> None:
        self.scope = scope
        self._workspace_manager = workspace_manager
        self._queue: queue.SimpleQueue[tuple[Any, ...] | None] = queue.SimpleQueue()
        self._thread = threading.Thread(
            target=self._loop, name="prefill-lane-twin", daemon=True
        )
        self._thread.start()

    def call(self, fn: Any, *args: Any) -> Any:
        """Run ``fn(*args)`` on the twin thread; re-raise what it raises."""
        return self.start(fn, *args).result()

    def start(self, fn: Any, *args: Any) -> Future[Any]:
        """Run ``fn(*args)`` on the twin thread; returns at once."""
        fut: Future[Any] = Future()
        self._queue.put((fut, fn, args))
        return fut

    def stop(self) -> None:
        self._queue.put(None)
        self._thread.join()

    def _loop(self) -> None:
        run_in_scope(self.scope, self._workspace_manager, self._serve)

    def _serve(self) -> None:
        while (item := self._queue.get()) is not None:
            run_call(*item)
            del item


def _twin_off_reason(main: GPUModelRunner, graph_sizes: Sequence[int]) -> str | None:
    """Why the twin runner cannot run with this configuration, or None. On
    the lane thread (the lane's TP group)."""
    from vllm.distributed.device_communicators.peer_copy import PeerCopyCommunicator
    from vllm.distributed.parallel_state import get_tp_group
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase

    if graph_sizes:
        return "the lane captures CUDA graphs"
    if main.vllm_config.prefill_lane_config.main_reserved_sms:
        # The comm stream would run outside the lane's SM partition.
        return "main_reserved_sms"
    if not isinstance(get_tp_group().device_communicator, PeerCopyCommunicator):
        return "the lane's TP collectives are not peer-copy ones"
    for module in main.get_model().modules():
        if (
            isinstance(module, AttentionLayerBase)
            and not getattr(module, "lane_enter_layer", False)
            and module.get_kv_cache_spec(main.vllm_config)
        ):
            return (
                f"{type(module).__name__} layers do not hold a pipelined forward "
                "back (vllm.v1.lane.pipeline.enter_layer)"
            )
    if getattr(main, "_ple_offload_connector", None) is not None:
        return "PLE offload has one lane channel"
    return twin_kv_off_reason(main.vllm_config)


class PrefillLaneRunner(GPUModelRunner):
    """Model runner for the prefill lane; runs only on the lane thread."""

    # The full tier's chunk sizes to capture (none without graphs).
    graph_sizes: frozenset[int] = frozenset()
    # The lane view's compile configuration, with graphs.
    graph_compilation: CompilationConfig | None = None
    # The full-tier graph path can also be captured on a restricted
    # stream. NONE warms the path, PIECEWISE captures or replays it.
    full_tier_mode: CUDAGraphMode | None = None
    graph_tier: int = 0
    # The lane runner this one is the twin of (prefill_lane_config.twin_pipeline).
    twin_of: PrefillLaneRunner | None = None

    def __init__(
        self,
        main: GPUModelRunner,
        graph_sizes: Sequence[int] = (),
        twin_of: PrefillLaneRunner | None = None,
    ):
        self.main = main
        # A twin overlaps forwards with the lane runner ``twin_of``
        # (prefill_lane_config.twin_pipeline): it adopts that runner's lane
        # view of the model and the job state of its host-history view.
        self.twin_of = twin_of
        self.state_block_size: int | None = None
        # The job whose host-history state is in the view, and the others'.
        self._host_job: int | None = None
        self._host_saved: dict[int, Any] = {}
        self.graph_sizes = frozenset(graph_sizes)
        # Each job's held encoder outputs with the end of their last
        # placeholder (jobs that share an output keep it until all have
        # passed it), its EC loads not started yet (offset and load), those
        # started and not yet released (mm_hash: transfer id), and the
        # outputs it saves to the EC connector once encoded (with its
        # metadata), not saved yet.
        self._job_encoder_ends: dict[int, dict[str, int]] = {}
        self._job_ec_pending: dict[int, dict[str, tuple[int, Any]]] = {}
        self._job_ec_loads: dict[int, dict[str, int]] = {}
        self._job_ec_saves: dict[int, tuple[Any, set[str]]] = {}
        # For a cached host-resident output whose loading job has passed it
        # while other jobs still hold it: one load (transfer id) kept with the
        # entry, released when the entry leaves the cache.
        self._cache_loads: dict[str, int] = {}
        # GPUModelRunner.__init__ installs a fresh process-wide offloader; the
        # main runner's stays in place.
        offloader = get_offloader()
        super().__init__(main.vllm_config, main.device)
        set_offloader(offloader)
        self.load_model()
        budget = (
            MultiModalBudget(main.vllm_config, MULTIMODAL_REGISTRY)
            if lane_takes_multimodal(main.vllm_config) and main.supports_mm_inputs
            else None
        )
        # The batch the encoder profile runs (the main scheduler's per-step
        # budget, within the encoder cache), by which the lane encodes.
        self.profiled_encoder_budget = budget.get_encoder_budget() if budget else 0
        # Encoder output rows of every input one prompt may have; and of two
        # of its largest inputs and the inputs it may repeat (every place
        # counts against the limit, so at most half of a modality's inputs
        # recur).
        rows = budget.mm_max_toks_per_item.items() if budget else ()
        self.prompt_encoder_rows = (
            min(
                sum(budget.mm_limits[modality] * n for modality, n in rows),
                budget.max_model_len,
            )
            if budget
            else 0
        )
        self.held_extra_rows = (
            2 * max((n for _, n in rows), default=0)
            + sum(budget.mm_limits[modality] // 2 * n for modality, n in rows)
            if budget
            else 0
        )
        # Whether jobs that only encode run (held_encoder_rows).
        self.encodes_for_main = lane_encodes_for_main(main.vllm_config)

    def held_encoder_rows(self, chunk_tokens: int, jobs: int) -> int:
        """The most encoder output rows ``jobs`` multimodal jobs hold while
        they run chunks of up to ``chunk_tokens``. One job frees the outputs
        each chunk passed, so it holds those it reaches (its tokens and the
        drafter's lookahead), one input across each of its ends, and the
        inputs the prompt repeats later; at most a prompt's outputs. With
        more, a job also keeps what another encoded for the places it has yet
        to reach, so each may hold a prompt's. A job that only encodes
        (lane_encodes_for_main, hand_over_encoder_outputs) holds the batch
        it encodes until its save has copied it to the host region: one of
        the main path's profiled encoder batches, at most a prompt's
        outputs. It may start while the saves of the previous job's last
        chunk are still in flight (those keep their outputs until copied),
        so the two add up."""
        if jobs > 1:
            return jobs * self.prompt_encoder_rows
        reach = chunk_tokens + self._mm_lookahead() + self.held_extra_rows
        held = min(self.prompt_encoder_rows, reach)
        if self.encodes_for_main:
            held += min(self.prompt_encoder_rows, self.profiled_encoder_budget)
        return held

    def _mm_lookahead(self) -> int:
        """Tokens past a chunk whose inputs it encodes: the drafter's one-token
        lookahead, when the drafter takes the encoder's outputs."""
        return int(self.speculator is not None and self.speculator.supports_mm_inputs)

    def _make_structured_outputs_worker(self) -> None:
        # A lane chunk samples without a grammar (run_chunk passes none).
        return None

    @property
    def main_stream(self) -> torch.cuda.Stream:
        # Each chunk runs on its tier's stream; sampling and output copies
        # must follow it (the base class caches the first one).
        return torch.cuda.current_stream(self.device)

    @property
    def hc_sp_min_tokens(self) -> int | None:
        # The same threshold before and after the KV cache, whatever the
        # main path captures (prefill_lane_config.hc_sp_min_tokens). With
        # graphs every full-tier chunk runs the sequence-parallel view, whose
        # graphs they are.
        if not self._hc_sp_enabled:
            return None
        if self.full_tier_mode is not None:
            return MIN_LANE_CHUNK_TOKENS
        return self.vllm_config.prefill_lane_config.hc_sp_min_tokens

    def _prepare_forward_context(self, forward_context: ForwardContext) -> None:
        """Every lane forward is a prefill: the warm-ups, whose dummy batches
        have no prefill rows, take prefill semantics as the real chunks do,
        so they run (and size) the kernels the chunks run.

        Forwards with graphs: the batch descriptor stays the chunk
        size and the runner's dispatch stays eager (NONE); only here does a
        captured size turn PIECEWISE, so the view's graph wrappers capture or
        replay it. Their captures record the prefill kernels (fixed-order HC
        down projection)."""
        kwargs = forward_context.additional_kwargs
        kwargs["qsa_has_prefill"] = True
        mode = self.full_tier_mode
        if mode is None:
            return
        kwargs["prefill_capture"] = True
        descriptor = forward_context.batch_descriptor
        assert descriptor is not None
        if (
            mode == CUDAGraphMode.PIECEWISE
            and descriptor.num_tokens in self.graph_sizes
        ):
            if self.graph_tier:
                # A graph launched on a different stream still targets the SM
                # partition it captured. Keep distinct graphs in the lane pool.
                forward_context.batch_descriptor = replace(
                    descriptor, graph_variant=self.graph_tier
                )
            forward_context.cudagraph_runtime_mode = mode

    def load_model(self, *args, **kwargs) -> None:
        """Adopt the main runner's model as is (nothing is loaded or prepared)."""
        main = self.main
        self.model = main.model
        self.model_memory_usage = 0
        # The main runner's compiled HC sequence-parallel graph may bake in
        # its HC prefill peer path; the lane gets a view of its own, compiled
        # by its warm-up on the lane thread (generic collectives, routed to
        # the lane's communicator), where the model provides one.
        self._hc_sp_enabled = False
        prepare_lane_sp = getattr(self.model, "prepare_hc_sp_lane_model", None)
        if self.twin_of is not None:
            # The lane runner built the view; no graphs (PrefillLane checks).
            self._hc_sp_enabled = self.twin_of._hc_sp_enabled
        elif main._hc_sp_enabled and prepare_lane_sp is not None:
            self.graph_compilation = prepare_lane_sp(sorted(self.graph_sizes))
            self._hc_sp_enabled = True
        if self.speculator is not None:
            spec, main_spec = self.speculator, main.speculator
            assert isinstance(spec, (EagleSpeculator, DFlashSpeculator))
            assert isinstance(main_spec, (EagleSpeculator, DFlashSpeculator))
            # Shared draft model. load_model would load a second one (and,
            # for Eagle, rewrite the shared logits processor and static draft
            # head; for DFlash, allocate the dense draft logits the lane never
            # samples), so none of it runs. share_mtp_topk_indices stays
            # False: the lane never flips the shared indexer's skip_topk.
            spec.model = main_spec.model
            spec.draft_attn_layer_names = main_spec.draft_attn_layer_names
            # The lane only prefills the draft's K/V (KV-only MTP prefill)
            # from the target's hidden states, which an MTP target keeps in
            # the lane's copy of its store: the speculator reads them there
            # instead of copying them into a buffer of its own.
            target_hidden = getattr(self.model, "get_mtp_target_hidden_states", None)
            if isinstance(spec, EagleSpeculator) and target_hidden is not None:
                hidden = target_hidden()
                if hidden is not None:
                    own = spec.hidden_states
                    assert hidden.shape == own.shape and hidden.dtype == own.dtype
                    spec.hidden_states = hidden
        self.model_state = init_model_state(
            self.vllm_config, self.model, self.encoder_cache, self.device
        )
        connector = self.main._ple_offload_connector
        if connector is not None:
            # PLE offload: the lane has its own channel (results, ready
            # flags, request thread), handed to the model as an input.
            channel = connector.lane_channel(
                self.input_buffers.input_ids,
                self.model_state.ple_query_start_loc,
                getattr(self.model_state, "ngram_context", None),
            )
            self._ple_offload_connector = channel
            self.model_state.ple_offload_io = channel.io

    def init_kv_cache_from_main(self, full_chunk_limit: int) -> None:
        """Use the main runner's KV cache with lane-owned metadata."""
        main = self.main
        self.kv_cache_config = main.kv_cache_config
        self.attn_groups, _, self._kernel_block_sizes = init_attn_backend(
            self.kv_cache_config, self.vllm_config, self.device
        )
        self.block_tables = BlockTables(device=self.device, **main.block_table_kwargs)
        # Graph managers round the capture sizes of the config they are given
        # to their query width: give them a copy, so that the main path's
        # sizes, which its warm-ups and their reserve were sized from, stay.
        graph_config = copy.copy(self.vllm_config)
        graph_config.compilation_config = copy.copy(graph_config.compilation_config)
        self.cudagraph_manager = ModelCudaGraphManager(
            graph_config,
            self.device,
            CUDAGraphMode.NONE,
            decode_query_len=self.decode_query_len,
        )
        spec = self.speculator
        if isinstance(spec, DFlashSpeculator):
            # As the main runner binds a draft-model speculator, without the
            # query-pass graph manager: the lane only stores context K/V.
            spec.set_attn(
                self.model_state,
                self.kv_cache_config,
                self.block_tables,
                self.input_buffers,
                self.attn_groups,
            )
        elif spec is not None:
            assert isinstance(spec, EagleSpeculator)
            # EagleSpeculator.init_cudagraph_manager reads the global mode.
            spec.prefill_cudagraph_manager = PrefillEagleCudaGraphManager(
                graph_config,
                self.device,
                CUDAGraphMode.NONE,
                self.num_speculative_steps + 1,
            )
            spec.decode_cudagraph_manager = DecodeEagleCudaGraphManager(
                graph_config, self.device, CUDAGraphMode.NONE, decode_query_len=1
            )
            spec.set_attn(self.model_state, self.kv_cache_config, self.block_tables)
        self.kv_caches = main.kv_caches
        store = main.host_history
        if store is not None:
            view = store.lane_view
            assert view is not None, "finish_setup checks the lane view"
            if self.twin_of is not None:
                view = view.twin(store)
            elif store.replica_debug is not None:
                view.init_replica_debug(full_chunk_limit)
            # The runner's host-history hooks (write and pass plans) take the
            # view, which has the store's runner-state interface.
            self.host_history = view  # type: ignore[assignment]
            # The layers read the view inside this scope (QSA scoped_get).
            context = self.compilation_config.static_forward_context
            for name in view.layer_index:
                scoped_set(context[name], "host_history", view.layer(name))
            if view.shape.staged_writethrough:
                self._host_write_group = main._host_write_group
                self.block_tables.cpu_mirrors[self._host_write_group] = {}
        if self.cache_config.mamba_cache_mode == "align":
            sizes = {
                g.kv_cache_spec.block_size
                for g in self.kv_cache_config.kv_cache_groups
                if isinstance(g.kv_cache_spec, MambaSpec)
            }
            self.state_block_size = next(iter(sizes), None)

    def reserve_buffers(self, max_tokens: int) -> None:
        """Create the model's lane buffers that the profile warm-up does not
        reach, for chunks of up to ``max_tokens`` on the current stream, and
        the draft model's: the draft only prefills its context in the lane
        (KV-only MTP prefill or DFlash context K/V), which the profile
        warm-up skips, so its scratch (e.g. an MTP layer's own QSA top-k
        buffer) would otherwise first be created after the KV cache."""
        reserve = lane_reserve(self.model)
        if reserve is None:
            return
        reserve(self.model, max_tokens)
        draft = getattr(self.speculator, "model", None)
        if draft is not None:
            reserve(draft, max_tokens)

    def warmup(self, num_tokens: int, profile: bool) -> int:
        """One dummy chunk of ``num_tokens``; returns its transient peak.

        Shaped like a lane job (one request), unlike ``_dummy_run``, which
        splits the tokens over many requests and runs draft decode steps the
        lane never runs. ``profile`` skips attention, as the main runner's
        profile run does before the KV cache exists.

        A lane chunk is pure prefill. Once it reaches the SP threshold it
        always runs the sharded view, so size the plain model at its own
        upper bound. Before KV allocation the eager threshold covers tiers
        that may first run later. When warming the full tier for capture,
        even the smallest chunk uses the SP view.
        """
        if not profile:
            view = self.host_history
            if view is not None and view.active and self.twin_of is None:
                table = self.block_tables.input_block_tables[self._host_write_group]
                view.warmup_compact(table)  # type: ignore[attr-defined]
            # Prime the out-of-graph QSA kernels on each serving stream.
            # Dummy forwards keep the grouped reader and its indexer sizing.
            for layer in self.compilation_config.static_forward_context.values():
                warmup = getattr(layer, "warmup_lane_qsa_prefill", None)
                if warmup is not None and warmup(num_tokens):
                    break
        peak = self._warmup_chunk(num_tokens, profile)
        sp_min = self.hc_sp_min_tokens
        if sp_min is not None and MIN_LANE_CHUNK_TOKENS < sp_min <= num_tokens:
            peak = max(peak, self._warmup_chunk(sp_min - 1, profile))
        return peak

    def run_graphs(self, num_tokens: int) -> int:
        """A dummy chunk of ``num_tokens`` through the full tier's graphs:
        the first one captures them, later ones replay them. Returns its
        transient peak (outside the graphs)."""
        self.full_tier_mode = CUDAGraphMode.PIECEWISE
        try:
            return self._warmup_chunk(num_tokens, False)
        finally:
            self.full_tier_mode = None

    def graph_view_peak(self, num_tokens: int) -> int:
        """Before the KV cache: a dummy chunk of ``num_tokens`` through the
        full tier's eager sequence-parallel view only (attention skipped, as
        the graphs leave it out). Returns its transient peak, which is about
        what the graphs of that size allocate from their pool."""
        self.full_tier_mode = CUDAGraphMode.NONE
        try:
            return self._warmup_chunk(num_tokens, True)
        finally:
            self.full_tier_mode = None

    def _warmup_chunk(self, num_tokens: int, profile: bool) -> int:
        torch.accelerator.reset_peak_memory_stats(self.device)
        out = SchedulerOutput.make_empty()
        out.total_num_scheduled_tokens = num_tokens
        out.num_scheduled_tokens = {"_lane_warmup": num_tokens}
        # A dummy batch is no prefill: without profile_hc_sp, it would never
        # select the sequence-parallel view.
        self.execute_model(
            out,
            dummy_run=True,
            skip_attn_for_dummy_run=profile,
            is_profile=profile,
            profile_hc_sp=True,
        )
        state = self.execute_model_state
        self.execute_model_state = None
        spec = self.speculator
        if isinstance(spec, DFlashSpeculator):
            # The context K/V projection's peak belongs to the lane's, with
            # and without attention (as the main runner's dummy run).
            assert state is not None and self.sampler is not None
            num_reqs = state.input_batch.num_reqs
            spec.propose(
                state.input_batch,
                state.attn_metadata,
                state.slot_mappings_by_layer,
                state.hidden_states,
                state.aux_hidden_states,
                torch.ones(num_reqs, dtype=torch.int32, device=self.device),
                torch.zeros(num_reqs, dtype=torch.int32, device=self.device),
                self.req_states.last_sampled_tokens,
                self.req_states.next_prefill_tokens,
                self.sampler.sampling_states.temperature.gpu,
                self.sampler.sampling_states.seeds.gpu,
                dummy_run=True,
                skip_attn_for_dummy_run=profile,
                is_profile=profile,
                num_speculative_tokens=0,
            )
        elif spec is not None and (not profile or self.full_tier_mode is None):
            # Include the draft input projection even before the KV cache.
            # Its norms can dominate the peak. It runs outside the graphs,
            # so leave it out of the separate graph_view_peak measurement.
            assert isinstance(spec, EagleSpeculator) and state is not None
            spec.run_kv_only_prefill(
                num_tokens, state.attn_metadata, state.slot_mappings_by_layer, None
            )
        del state
        torch.cuda.current_stream().synchronize()
        after = torch.accelerator.memory_allocated(self.device)
        return torch.accelerator.max_memory_allocated(self.device) - after

    def enter_job(
        self, job_id: int, hot_ids: Sequence[int], job: LaneJob | None = None
    ) -> None:
        """Make job ``job_id``'s host-history state current, before each of
        its forwards (on that forward's stream). The lane takes turns between
        jobs: the job whose state is current is saved, and this one's is
        restored, or started on the hot slots lent to it."""
        view = self.host_history
        if view is None or self._host_job == job_id:
            return
        if self._host_job is not None:
            self._host_saved[self._host_job] = view.save_job()  # type: ignore[attr-defined]
        saved = self._host_saved.pop(job_id, None)
        if saved is None:
            group = getattr(self, "_host_write_group", None)
            if group is not None and view.active is not None:
                assert job is not None
                s = view.shape
                span = (
                    s.kernel_block_tokens * s.kernel_blocks_per_block * s.dcp_world_size
                )
                pages = job.new_req.block_ids[group]
                view.begin_job(hot_ids, pages[: -(-job.end // span)])  # type: ignore[attr-defined]
            else:
                view.begin_job(hot_ids)  # type: ignore[attr-defined]
        else:
            view.restore_job(saved)  # type: ignore[attr-defined]
        self._host_job = job_id

    def end_job(self, job_id: int) -> None:
        """Forget job ``job_id``'s host-history state."""
        self._host_saved.pop(job_id, None)
        if self._host_job == job_id:
            self._host_job = None

    def _set_host_kv_plan(self, scheduler_output, input_batch) -> None:
        """The chunk's passes over the job's hot slots, planned as the main
        runner plans a scheduler step's."""
        view = self.host_history
        if view is None:
            return
        from vllm.models.qwen4_exp.nvidia.host_kv.planning import history_groups
        from vllm.v1.kv_offload.host.page_table import HostKVStep

        s = view.shape
        # One prefill request; G_q as the scheduler counts it for a step.
        rows = int(input_batch.num_scheduled_tokens[0])
        hi = int(input_batch.num_computed_tokens_np[0]) + rows
        groups = history_groups(hi, s.dcp_world_size, s.interleave, s.group_tokens)
        scheduler_output.host_kv = HostKVStep(
            0,
            [],
            [],
            hot_slots=view.available_slots,  # type: ignore[attr-defined]
            requests={input_batch.req_ids[0]: (rows, groups, 1)},
        )
        super()._set_host_kv_plan(scheduler_output, input_batch)

    def run_chunk(
        self, new_req: NewRequestData, lo: int, hi: int, fresh: bool = False
    ) -> None:
        """Prefill prompt tokens [lo, hi) of the job's request; the first
        chunk (lo at the job's start) adds the request.

        ``fresh`` (prefill_lane_config.twin_pipeline): the other runner ran the
        forward before, so the request comes in anew with the tokens before
        ``lo`` computed, as a prefix hit does; the runner's per-request state
        (the recurrent state's running column) then starts from ``lo``."""
        req_id = new_req.req_id
        out = SchedulerOutput.make_empty()
        if fresh or lo == new_req.num_computed_tokens:
            new_req = _lane_registration(new_req)
            if fresh:
                new_req = replace(new_req, num_computed_tokens=lo)
            out.scheduled_new_reqs = [new_req]
        else:
            out.scheduled_cached_reqs = CachedRequestData(
                req_ids=[req_id],
                resumed_req_ids=set(),
                new_token_ids=[[]],
                all_token_ids={},
                new_block_ids=[None],
                num_computed_tokens=[lo],
                num_output_tokens=[0],
            )
        out.num_scheduled_tokens = {req_id: hi - lo}
        out.total_num_scheduled_tokens = hi - lo
        if new_req.mm_features:
            out.scheduled_encoder_inputs = self._encoder_inputs(new_req, lo, hi)
        self.execute_model(out)
        self.sample_tokens(None)

    def _encoder_inputs(
        self, new_req: NewRequestData, lo: int, hi: int
    ) -> dict[str, list[int]]:
        """The encoder inputs of chunk [lo, hi) that are not cached yet, by
        the main scheduler's rule: those whose tokens the chunk reaches, the
        drafter's one-token lookahead included. Batches of the main path's
        profiled encoder batch are encoded here; the last one is returned
        for the forward to encode."""
        req_id = new_req.req_id
        lookahead = self._mm_lookahead()
        encoder_cache = self.encoder_cache
        assert encoder_cache is not None
        cached = encoder_cache.encoder_outputs
        budget = self.profiled_encoder_budget
        batches: list[list[int]] = [[]]
        seen: set[str] = set()
        used = 0
        for i, feature in enumerate(new_req.mm_features):
            pos = feature.mm_position
            if pos.offset >= hi + lookahead:
                break
            if pos.offset + pos.length <= lo or feature.identifier in cached:
                continue
            if feature.identifier in seen:
                continue
            seen.add(feature.identifier)
            num_embeds = pos.get_num_embeds()
            if batches[-1] and used + num_embeds > budget:
                batches.append([])
                used = 0
            batches[-1].append(i)
            used += num_embeds
        if len(batches) > 1:
            # The forward adds the request; the encoder needs its items now.
            encoder_cache.add_request(req_id, new_req.mm_features)
            for batch in batches[:-1]:
                self.model_state.execute_mm_encoder({req_id: batch})
        return {req_id: batches[-1]} if batches[-1] else {}

    def hold_encoder_outputs(self, job: LaneJob) -> None:
        """Hold the encoder outputs the job reaches, the one at its end
        included (the drafter's lookahead), until the job has passed their
        last placeholder in its range. Those the EC connector has for it
        (pinned in its CPU cache, or files in its shared directory) are
        loaded chunk by chunk (load_encoder_outputs), each with the chunk
        that first reaches it; those it hands over, at its end. On a
        producer, the outputs the job encodes are saved
        (save_encoder_outputs)."""
        new_req = job.new_req
        ends: dict[str, int] = {}
        offsets: dict[str, int] = {}
        for feature in new_req.mm_features or ():
            pos = feature.mm_position
            if pos.offset + pos.length > new_req.num_computed_tokens:
                if pos.offset <= job.end:
                    ends[feature.identifier] = pos.offset + pos.length
                offsets.setdefault(feature.identifier, pos.offset)
        self._job_encoder_ends[job.job_id] = ends
        self._job_ec_loads[job.job_id] = {}
        meta = job.ec_metadata
        if meta is not None:
            from vllm.distributed.ec_transfer.ec_connector.cpu.common import (
                ECCPUConnectorMetadata,
            )
            from vllm.distributed.ec_transfer.ec_connector.example_connector import (
                ECExampleConnectorMetadata,
            )

            assert isinstance(
                meta, (ECCPUConnectorMetadata, ECExampleConnectorMetadata)
            )
            if meta.saves:
                self._job_ec_saves[job.job_id] = (meta, set(meta.saves))
            if isinstance(meta, ECExampleConnectorMetadata):
                # Files in a shared directory: none to release. Each is read
                # with the chunk that reaches it by _encoder_inputs' rule (its
                # end plus the drafter's actual lookahead), so the one at the
                # job's end is not read without that lookahead.
                lookahead = self._mm_lookahead()
                self._job_ec_pending[job.job_id] = {
                    m.mm_hash: (offsets[m.mm_hash] + 1 - lookahead, m)
                    for m in meta.mm_datas
                }
            else:
                self._job_ec_pending[job.job_id] = {
                    mm_hash: (offsets[mm_hash], load)
                    for mm_hash, load in meta.loads.items()
                }

    def load_encoder_outputs(self, job_id: int, hi: int) -> None:
        """Load the job's pinned encoder outputs that start by token ``hi``
        (a chunk's end, as the scheduler pinned the one at the job's end), on
        the current stream; the outputs on GPU stay those of the chunk."""
        pending = self._job_ec_pending.get(job_id)
        if not pending:
            return
        from vllm.distributed.ec_transfer.ec_connector.cpu.common import (
            ECCPUConnectorMetadata,
        )
        from vllm.distributed.ec_transfer.ec_connector.example_connector import (
            ECExampleConnectorMetadata,
            MMMeta,
        )

        loads = {h: load for h, (offset, load) in pending.items() if offset <= hi}
        if not loads:
            return
        for mm_hash in loads:
            del pending[mm_hash]
        meta: Any
        if all(isinstance(load, MMMeta) for load in loads.values()):
            meta = ECExampleConnectorMetadata()
            meta.mm_datas = list(loads.values())
        else:
            for mm_hash, load in loads.items():
                self._job_ec_loads[job_id][mm_hash] = load[0]
            # An output another job holds stays as it is (that job may hold
            # it on GPU, without a pin of its own on the host blocks); this
            # job's load is still released when it passes it.
            assert self.encoder_cache is not None
            cached = self.encoder_cache.encoder_outputs
            loads = {h: load for h, load in loads.items() if h not in cached}
            if not loads:
                return
            meta = ECCPUConnectorMetadata(loads=loads)
        self._ec_load(meta)

    def free_encoder_outputs(self, job_id: int, before: int | None = None) -> None:
        """Let go of the job's encoder outputs whose placeholders all end by
        token ``before`` (all of them when None), as the main scheduler frees
        them once computed: an output no job holds leaves the cache, and the
        job's EC loads of them are released (their pins drop once the copies
        queued so far have run). The lane's stream has synchronized.

        A host-resident output stays readable only while a load pins its
        blocks, and a job that found it cached reads it without a load of its
        own. So when a job passes a host-resident output another job still
        holds, one load stays with the cache entry until the entry leaves the
        cache; any further one is released at once (one pin keeps the
        blocks)."""
        from vllm.v1.worker.gpu.mm.encoder_cache import HostEncoderOutput

        ends = self._job_encoder_ends.get(job_id, {})
        # Every load is of an output the job holds (the same selection).
        loads = self._job_ec_loads.get(job_id, {})
        passed = [h for h, end in ends.items() if before is None or end <= before]
        releases: list[int] = []
        for mm_hash in passed:
            del ends[mm_hash]
            load = loads.pop(mm_hash, None)
            if any(mm_hash in e for e in self._job_encoder_ends.values()):
                if load is None:
                    continue
                assert self.encoder_cache is not None
                cached = self.encoder_cache.encoder_outputs.get(mm_hash)
                if (
                    isinstance(cached, HostEncoderOutput)
                    and mm_hash not in self._cache_loads
                ):
                    self._cache_loads[mm_hash] = load
                else:
                    releases.append(load)
                continue
            assert self.encoder_cache is not None
            self.encoder_cache.free_encoder_cache(mm_hash)
            kept = self._cache_loads.pop(mm_hash, None)
            if kept is not None:
                releases.append(kept)
            if load is not None:
                releases.append(load)
        if before is None:
            self._job_encoder_ends.pop(job_id, None)
            self._job_ec_loads.pop(job_id, None)
            self._job_ec_saves.pop(job_id, None)
            # Left only by a job that failed, which stops the engine.
            self._job_ec_pending.pop(job_id, None)
        if releases:
            from vllm.distributed.ec_transfer.ec_connector.cpu.common import (
                ECCPUConnectorMetadata,
            )

            self._ec_load(ECCPUConnectorMetadata(releases=releases))

    def hand_over_encoder_outputs(self, job: LaneJob) -> None:
        """Encode the inputs a job that only encodes is for (those the lane's
        cache lacks), a profiled encoder batch at a time: each batch is
        saved to the EC connector's host region, waited for, and let go of
        before the next is encoded, so the lane holds one batch of them
        (held_encoder_rows) and leaves no save in flight when the job ends.
        The batch's sources are kept until their copy has ended rather than
        handed to the save stream (record_stream), whose release would
        follow whatever that stream runs next. The main path loads them
        from the host region once the saves have landed. Runs on the job's
        last stream, before the job lets go of its outputs."""
        if not job.handover:
            return
        new_req = job.new_req
        req_id = new_req.req_id
        encoder_cache = self.encoder_cache
        assert encoder_cache is not None
        # A job that only encodes runs no forward that adds the request.
        encoder_cache.add_request(req_id, new_req.mm_features)
        cached = encoder_cache.encoder_outputs
        features = new_req.mm_features
        batches: list[list[int]] = [[]]
        used = 0
        for i in job.handover:
            if features[i].identifier in cached:
                continue
            num_embeds = features[i].mm_position.get_num_embeds()
            if batches[-1] and used + num_embeds > self.profiled_encoder_budget:
                batches.append([])
                used = 0
            batches[-1].append(i)
            used += num_embeds
        for batch in batches:
            if batch:
                self.model_state.execute_mm_encoder({req_id: batch})
            end = self.save_encoder_outputs(job.job_id, record_stream=False)
            if end is not None:
                end.synchronize()
            # Copied out; those another job holds stay for it.
            for i in batch:
                mm_hash = features[i].identifier
                if not any(mm_hash in e for e in self._job_encoder_ends.values()):
                    encoder_cache.free_encoder_cache(mm_hash)

    def save_encoder_outputs(self, job_id: int, record_stream: bool = True) -> Any:
        """Save, through the EC connector, the job's outputs to save
        (build_lane_meta) that the lane's cache now has, each once: on a
        producer, what the lane encodes is published as the main path's
        encoder outputs are. Runs before the job lets go of them. Returns
        the event the save's copy ends with, if it copies; without
        ``record_stream`` the caller keeps the outputs until it has fired."""
        saves = self._job_ec_saves.get(job_id)
        if saves is None:
            return None
        meta, pending = saves
        assert self.encoder_cache is not None
        cached = self.encoder_cache.encoder_outputs
        ready = [mm_hash for mm_hash in pending if mm_hash in cached]
        if not ready:
            return None
        pending.difference_update(ready)
        return self._ec_save(ready, meta, record_stream)

    def _ec(self) -> Any:
        from vllm.distributed.ec_transfer import get_ec_transfer
        from vllm.distributed.ec_transfer.ec_connector.cpu.connector import (
            ECCPUConnector,
        )
        from vllm.distributed.ec_transfer.ec_connector.example_connector import (
            ECExampleConnector,
        )

        ec = get_ec_transfer()
        assert isinstance(ec, (ECCPUConnector, ECExampleConnector))
        return ec

    def _ec_load(self, meta: Any) -> None:
        """Run the EC connector's load step for the lane's metadata. The
        completions reach the scheduler with the main runner's next worker
        metadata, as its own do."""
        assert self.encoder_cache is not None
        self._ec().load_for_lane(self.encoder_cache.encoder_outputs, meta)

    def _ec_save(self, mm_hashes: list[str], meta: Any, record_stream: bool) -> Any:
        """Run the EC connector's save for the lane's outputs (_ec_load's
        counterpart); returns the event its copy ends with, if any."""
        assert self.encoder_cache is not None
        return self._ec().save_for_lane(
            self.encoder_cache.encoder_outputs, mm_hashes, meta, record_stream
        )

    def encoder_peak(self) -> tuple[int, int]:
        """The memory one encoder run takes beyond what was allocated before
        it, measured as the main runner's profile measures it (the encoder at
        the main path's per-step budget plus its cached outputs), and the part
        of it that is the outputs."""
        torch.accelerator.reset_peak_memory_stats(self.device)
        before = torch.accelerator.memory_allocated(self.device)
        self.model_state.encoder_runner.profile_encoder_cache(
            self.vllm_config, MULTIMODAL_REGISTRY
        )
        assert self.encoder_cache is not None
        cached = self.encoder_cache.encoder_outputs
        # The profile's outputs are GPU tensors.
        outputs = sum(
            cast(torch.Tensor, t).nbytes
            for key, t in cached.items()
            if key != "tmp_residency"
        )
        cached.clear()
        torch.cuda.current_stream().synchronize()
        return torch.accelerator.max_memory_allocated(self.device) - before, outputs


def lane_peak_with_encoder(
    forward_peak: int, encoder_peak: int, encoder_outputs: int | None
) -> int:
    """The lane's transient peak with its encoder, before the held outputs.

    ``encoder_outputs`` is the part of ``encoder_peak`` that is the encoded
    outputs, when they are counted as held rows; None when they are not (host
    resident). A chunk encodes before its forward on the same stream, and the
    encoder's activations are freed before the forward runs, so only the
    larger of the two activations comes on top of the held outputs."""
    if encoder_outputs is None:
        return forward_peak + encoder_peak
    return max(forward_peak, encoder_peak - encoder_outputs)


@dataclass
class _PipelineStop:
    """First forward neither seat should start, and whether to retire the job."""

    index: int
    aborted: bool = False


class PrefillLane:
    """The prefill lane of one worker: its thread, scope and runner."""

    aborted_job_ids: tuple[int, ...] = ()
    _replica_hashes: dict[int, ReplicaWriteHashes]
    _replica_dropped: dict[int, int]
    # Encoder memory that coexists with a forward, absent from dummy chunks.
    _encoder_overlap = 0
    # Set aside for the lane's CUDA graphs (MiB): in all, the pool estimate
    # and the driver's graph instances; 0 without graphs.
    graphs_mib = 0
    graph_pool_mib = 0
    graph_nodes_mib = 0
    graph_tiers: tuple[int, ...] = ()
    restricted_graph_sizes: tuple[int, ...] = ()
    shared_pool: torch.cuda.MemPool | None = None
    # prefill_lane_config.twin_pipeline: the second lane thread and runner,
    # and per tier the stream of the TP collectives of pipelined jobs.
    twin: _TwinThread | None = None
    twin_runner: PrefillLaneRunner | None = None
    pipeline_streams: list[torch.cuda.Stream] | None = None
    # Set aside for a second forward in flight (MiB): see the twin's setup.
    twin_reserve_mib = 0
    # The restricted tiers' own allocator pools, set aside after the KV cache.
    tier_pools_mib = 0
    # The twin thread's forward in flight (_pipeline_seat), as
    # _chunk_in_flight is the lane thread's.
    _twin_in_flight: tuple[float, int, int, int, int, int] | None = None

    def __init__(
        self,
        main: GPUModelRunner,
        tiers: list[SmPartition],
        chunk_limits: tuple[int, int],
    ):
        from vllm.v1.worker.workspace import WorkspaceManager

        self.main = main
        # tiers[0] is the full tier, then the restricted tiers, largest first.
        self.tiers = tiers
        # The lane thread starts on the full tier's stream; a job's ready event
        # is recorded for it. Its per-token buffers have a row for each token
        # of a full-tier chunk.
        self.scope = RunnerScope(
            name="prefill_lane", stream=tiers[0].stream, max_tokens=chunk_limits[1]
        )
        # Largest chunk on a restricted tier and on the full tier.
        self.chunk_limit, self.full_chunk_limit = chunk_limits
        # Requests on the main path (running, decodes included) at its latest
        # step. Written by the worker's main thread at each step head, read
        # by the lane threads.
        self.main_load = 0
        # The lane runs eager, so its workspace may grow during the warm-ups,
        # without the device-wide sync of releasing the old buffer.
        self.workspace = WorkspaceManager(main.device, release_on_grow=False)
        self.runtime = LaneRuntime(
            self.scope, workspace_manager=self.workspace, name="prefill-lane"
        )
        self.runtime.agree_max = self._agree_max
        # The chunk in flight (start, job, first token, end, tier, main load),
        # read by the hang watchdog started in finish_setup.
        self._chunk_in_flight: tuple[float, int, int, int, int, int] | None = None
        self._watchdog_stop = threading.Event()
        self._watchdog: threading.Thread | None = None
        # Put back by shutdown(): the lane set the interval for itself.
        self._switch_interval_before: float | None = None
        # Resolved from the profile or the built-in default (lane config).
        self.hang_timeout_s = main.vllm_config.prefill_lane_config.hang_timeout_s or 0.0
        self.comm_timing = main.vllm_config.prefill_lane_config.comm_timing
        graph_sizes = _full_tier_graph_sizes(main, chunk_limits)
        if graph_sizes:
            # The lane's compiled view then traces its collectives as out
            # variants, so the graphs can split around them.
            from vllm.distributed.parallel_state import tp_lane_groups

            for group in tp_lane_groups():
                group.emit_out_ops = True
        twin_requested = main.vllm_config.prefill_lane_config.twin_pipeline
        compact = compact_lane_buffers(main.vllm_config)
        shared_hidden = None
        if compact:
            # Check on the lane's TP group before either runner binds the
            # hidden view. Reuse the same admission result below.
            twin_off = self.runtime.call(_twin_off_reason, main, graph_sizes)
            if twin_off is None:
                tensors = overlay.prepare(main, tuple(tier.sms for tier in tiers))
                if tensors is not None:
                    shared_hidden = self.runtime.call(overlay.bind, self.scope, tensors)
        self.runner: PrefillLaneRunner = self.runtime.call(
            PrefillLaneRunner, main, graph_sizes
        )
        fixed_kv = bool(main.vllm_config.cache_config.kv_cache_memory_bytes)

        def unscoped() -> int:
            if not fixed_kv:
                return 0
            allocated = torch.accelerator.memory_allocated(main.device)
            return allocated - self.scope.reserved_bytes()

        before = unscoped()
        self.runtime.call(self.runner.reserve_buffers, self.full_chunk_limit)
        # With a fixed KV cache size, what reserve_buffers created beyond the
        # lane's scoped buffers (the attention's per-stream workspaces) is
        # already allocated when finish_setup checks the free memory, though
        # the estimate below counts it: that check asks only for the rest.
        self.prebuilt_bytes = unscoped() - before
        # The lane's encoder run, measured with multimodal inputs.
        self.encoder_peak_bytes = 0
        # The largest chunk, on the full tier's stream.
        self.activation_peak: int = self.runtime.call(
            self.runner.warmup, self.full_chunk_limit, True
        )
        reserve = main.vllm_config.prefill_lane_config.post_kv_reserve_mib
        # With a reserve given (by the user or the model profile) and the KV
        # cache sized by profiling, each restricted tier also runs once here:
        # what a stream allocates on first use (library workspaces) is then
        # counted by profiling, and the reserve only covers what needs the KV
        # cache. Its stream then stays until the process exits, as the full
        # tier's does. A fixed KV cache size would not leave room for it.
        self.tiers_ran_before_kv = reserve is not None and not fixed_kv
        tier_peaks = [self.activation_peak]
        if self.tiers_ran_before_kv:
            tier_peaks += self.runtime.call(self._warm_restricted_tiers, True)
            self.activation_peak = max(tier_peaks)
        # prefill_lane_config.twin_pipeline: a second runner and thread.
        if twin_requested:
            if not compact:
                twin_off = self.runtime.call(_twin_off_reason, main, graph_sizes)
            if twin_off is not None:
                logger.info("Prefill lane twin runner off: %s.", twin_off)
            else:
                # The twin borrows the lane runner's scoped buffers (but
                # those kept across collectives) and its workspace.
                twin_before = torch.accelerator.memory_allocated(main.device)
                self.twin = _TwinThread(
                    RunnerScope(
                        name="prefill_lane_twin",
                        stream=tiers[0].stream,
                        max_tokens=chunk_limits[1],
                        lender=self.scope,
                    ),
                    self.workspace,
                )
                self.twin_runner = self.twin.call(
                    PrefillLaneRunner, main, graph_sizes, self.runner
                )
                # Text-only forwards: no host-resident encoder outputs to
                # stage on the GPU.
                encoder_runner = getattr(
                    self.twin_runner.model_state, "encoder_runner", None
                )
                if encoder_runner is not None:
                    encoder_runner.host_staging = None
                self.twin.call(self.twin_runner.reserve_buffers, self.full_chunk_limit)
                # Either runner's warm-up peak. What two forwards in flight
                # add on top is twin_reserve_mib's.
                self.activation_peak = max(
                    self.activation_peak,
                    self.twin.call(
                        self.twin_runner.warmup, self.full_chunk_limit, True
                    ),
                )
                # Per tier, a comm stream of its own: torch.cuda.Stream comes
                # round-robin from a pool the whole process shares (round()
                # waits for it). A restricted tier's is in its green context,
                # so the collectives stay off the main path's SMs.
                from vllm.distributed.device_communicators.peer_copy import (
                    _own_streams,
                )

                (full_comm,) = _own_streams(main.device, 1)
                self.pipeline_streams = [full_comm] + [
                    tier.new_stream() for tier in tiers[1:]
                ]
                twin_bytes = (
                    torch.accelerator.memory_allocated(main.device) - twin_before
                )
                logger.info(
                    "Prefill lane twin runner: %s GiB of its own before the KV "
                    "cache (runner inputs and state).",
                    format_gib(twin_bytes),
                )
        if shared_hidden is not None:
            assert self.twin_runner is not None
            assert (
                getattr(self.runner.speculator, "hidden_states", None)
                is getattr(self.twin_runner.speculator, "hidden_states", None)
                is shared_hidden
            ), "both seats must bind the shared MTP hidden view"
        # The twin runs text-only jobs: its reserve leaves the encoder out.
        text_peak_mib = -(-self.activation_peak >> 20)
        if lane_takes_multimodal(main.vllm_config) and main.supports_mm_inputs:
            mm_config = main.model_config.multimodal_config
            if mm_config is not None and not mm_config.skip_mm_profiling:
                # Each of the multimodal_max_jobs jobs with inputs to encode
                # holds outputs on the GPU (held_encoder_rows): those it
                # encodes, and those it loads unless they stay host resident.
                # Only an EC consumer that is not a producer encodes none.
                # When the lane is the instance's encoder, what it encodes
                # for the main path goes to the EC connector's host region,
                # and the main path keeps no encoder memory. The held outputs
                # include those of the batch being encoded
                # (lane_peak_with_encoder).
                peak, outputs = self.runtime.call(self.runner.encoder_peak)
                self.encoder_peak_bytes = peak
                encoder_runner = self.runner.model_state.encoder_runner
                held = (
                    encoder_runner.host_staging is None
                    or not main.vllm_config.is_ec_consumer_only
                )
                self.activation_peak = lane_peak_with_encoder(
                    self.activation_peak, peak, outputs if held else None
                )
                if held:
                    jobs = main.vllm_config.prefill_lane_config.multimodal_max_jobs
                    assert jobs is not None
                    runner = self.runner
                    rows = runner.held_encoder_rows(self.full_chunk_limit, jobs)
                    dtype = main.model_config.dtype
                    assert isinstance(dtype, torch.dtype)
                    embeds = main.model_config.get_inputs_embeds_size()
                    self._encoder_overlap = rows * embeds * dtype.itemsize
                    self.activation_peak += self._encoder_overlap
                else:
                    self._encoder_overlap = peak
        # The main and lane forwards can overlap. Profiling already leaves
        # room for both. Reserve space for buffers bound to the KV cache and
        # any extra peak with attention. With fixed KV, restricted streams
        # first run after allocation, so keep the estimate as a floor.
        peak_mib = -(-self.activation_peak >> 20)
        estimate = max(512, peak_mib * 3 // 4)
        post_kv_reserve = (
            reserve
            if reserve is not None and self.tiers_ran_before_kv
            else max(reserve or 0, estimate)
        )
        given_reserve = post_kv_reserve
        if self.tiers_ran_before_kv:
            # Profiling leaves one tier's activation peak free, but each
            # tier's stream keeps its own caching-allocator pool (a free block
            # only serves the stream it was allocated on): once a restricted
            # tier has run, both pools stay. Set the others aside too.
            others = sum(tier_peaks) - max(tier_peaks)
            self.tier_pools_mib = -(-others >> 20)
            post_kv_reserve += self.tier_pools_mib
        if self.twin is not None:
            # A pipelined segment has two forwards in flight on its tier's
            # stream: the second one's transients come on top of the first
            # one's in that stream's pool, which keeps them cached. The
            # warm-ups run one forward at a time, so profiling leaves no room
            # for that; set it aside here, so the KV cache is smaller by it
            # rather than the runtime peak larger. Each tier's stream keeps its
            # own pool: half the peak per tier. The twin runs text-only jobs,
            # so the encoder's share is left out. Measured at TP4 under mixed
            # load, per tier: Qwen3.8 Flash Next 177 and 274 MiB on a 690 MiB
            # activation peak, Qwen4-35B 289 and 252 MiB on 680.
            given = main.vllm_config.prefill_lane_config.twin_reserve_mib
            self.twin_reserve_mib = (
                len(tiers) * text_peak_mib // 2 if given is None else given
            )
            post_kv_reserve += self.twin_reserve_mib
        # Set aside for the graphs on top of the reserve.
        if graph_sizes:
            # The reserve covers the eager lane; the full tier's graph pool
            # and the driver's graph instances come on top of it. The graphs
            # hold the sequence-parallel view only (its norms and HC mixing
            # are sharded) and at most the largest planned forward, so the
            # pool is sized from that view's eager peak at that size, with
            # GRAPH_POOL_MARGIN on top, not from the plain model's peak at
            # the chunk limit. Qwen4-35B FP8 TP4: 1050 MiB estimated the old
            # way, 0.57 GiB kept. The main path's attention transients that
            # profiling skips are not covered here: graphs need TP4, where
            # the memory outside gpu_memory_utilization covers them.
            config = main.vllm_config
            self._plan_restricted_graphs(
                config.prefill_lane_config.graph_sm_tiers, graph_sizes
            )
            shapes = len(graph_sizes) + len(self.graph_tiers) * len(
                self.restricted_graph_sizes
            )
            self.graph_seed_bytes = self.runtime.call(
                self.runner.graph_view_peak, max(graph_sizes)
            )
            self.graph_pool_mib = -(
                -int(self.graph_seed_bytes * GRAPH_POOL_MARGIN) >> 20
            )
            self.graph_nodes_mib = _graph_nodes_mib(
                config, shapes, shared=bool(self.graph_tiers)
            )
            self.graphs_mib = self.graph_pool_mib + self.graph_nodes_mib
            post_kv_reserve += self.graphs_mib
        self.post_kv_reserve: int = post_kv_reserve
        logger.info(
            "Prefill lane after the KV cache: %d MiB set aside (%d MiB "
            "post_kv_reserve, %d MiB for the restricted tiers' own allocator "
            "pools, %d MiB for the twin runner, %d MiB for CUDA graphs).",
            post_kv_reserve,
            given_reserve,
            self.tier_pools_mib,
            self.twin_reserve_mib,
            self.graphs_mib,
        )
        # What the main path still needs after the KV cache that no profile
        # set aside (only with a fixed KV cache size; see gpu_worker).
        self.main_headroom = 0
        self._comm_timer: _CommTimer | None = None
        # Held through memory profiling so the KV cache leaves room for what
        # the lane allocates after it (released in finish_setup). A fixed KV
        # cache size needs none: fits_after_fixed_kv checks the room on every
        # rank before it is allocated, so a short rank drops the lane there.
        self._post_kv_placeholder: torch.Tensor | None = (
            None
            if fixed_kv
            else torch.empty(
                self.post_kv_reserve << 20, dtype=torch.uint8, device=main.device
            )
        )

    @classmethod
    def create(
        cls,
        main: GPUModelRunner,
        vllm_config: VllmConfig,
        peer_access: tuple[bool, bool | None] | None = None,
    ) -> PrefillLane | None:
        """Start the lane when it is enabled and possible; else log why not.

        Call on every rank at the same point: the lane groups are created
        collectively. The checks depend only on the configuration, the model
        and the platform, so all ranks of a deployment decide alike.
        ``peer_access``: check_lane_peer_access's answer, None where it was
        not asked (asked here then).
        """
        config = vllm_config.prefill_lane_config
        if not config.enabled:
            return None
        reason = lane_unsupported_reason(vllm_config)
        if reason is None:
            ok, why = lane_support(main.model)
            reason = None if ok else why
            logger.info("Prefill lane model support: %s", why)
        spec = main.speculator
        if (
            reason is None
            and isinstance(spec, EagleSpeculator)
            and not getattr(spec.model, "supports_last_row_prefill", False)
        ):
            reason = "the draft model has no KV-only prefill"
        if reason is None and vllm_config.kernel_config.sm70_hcx_active:
            # Its grid barrier needs a CTA on (nearly) every SM at once; a
            # lane NCCL CTA holding one SM could keep it from ever starting.
            reason = "the SM70 HCX decode kernels need every SM at once"
        staging = config.peer_copy_staging
        if config.comm_backend == "peer_copy":
            # Collective, so every rank runs it.
            reachable, nvlink = peer_access or _peer_access(
                main.device,
                vllm_config.parallel_config.cpu_distributed_timeout_seconds,
            )
            # Staging in host shared memory needs no peer access.
            if staging == "device" and reason is None and not reachable:
                reason = _NO_PEER_ACCESS
        tiers: list[SmPartition] = []
        if reason is None:
            from vllm.v1.lane.partition import create_partition, full_partition

            assert config.sm_tiers  # PrefillLaneConfig.resolve
            assert config.main_reserved_sms is not None
            try:
                tiers.append(full_partition(main.device, config.main_reserved_sms))
                for sms in sorted(config.sm_tiers, reverse=True):
                    tiers.append(create_partition(main.device, sms))
            except RuntimeError as e:
                reason = str(e)
            else:
                if tiers[1].sms > tiers[0].sms:
                    reason = (
                        f"SM tier {tiers[1].sms} is larger than the full tier "
                        f"({tiers[0].sms} of {tiers[0].total_sms} SMs with "
                        f"main_reserved_sms {config.main_reserved_sms})"
                    )
        # A partition can fail on one rank only (e.g. out of memory); the lane
        # groups below are created collectively, so all ranks decide alike.
        if _any_rank(reason is not None, vllm_config):
            # Nothing has run on these streams yet. Once the lane has run, its
            # partitions stay until the process exits: the caching allocator
            # still synchronizes a segment's streams when it releases it.
            for tier in tiers:
                tier.release()
            _turn_off(
                config, reason or "it could not start on another rank (see its log)"
            )
            return None

        switch_interval = sys.getswitchinterval()
        if config.gil_switch_interval_s is not None:
            logger.info(
                "Prefill lane: Python thread switch interval %.6f s (was %.6f s).",
                config.gil_switch_interval_s,
                switch_interval,
            )
            sys.setswitchinterval(config.gil_switch_interval_s)

        from vllm.distributed.parallel_state import init_tp_lane_group

        if config.comm_backend == "peer_copy":
            # A stuck collective must fail the job on every rank before the
            # hang check ends the worker.
            hang_timeout_s = config.hang_timeout_s or 120.0
            assert config.peer_copy_staging_mib is not None
            peer_copy = {
                "capacity_bytes": config.peer_copy_staging_mib << 20,
                "timeout_s": min(60.0, hang_timeout_s / 2),
                "staging": staging,
            }
            if config.peer_copy_one_step_kib is not None:
                peer_copy["one_step_bytes"] = config.peer_copy_one_step_kib << 10
            pairwise_kib = config.peer_copy_pairwise_min_kib
            if pairwise_kib is None:
                pairwise_kib = _default_pairwise_min_kib(nvlink)
            # 0 turns it off here; the backend's 0 would mean every size.
            if pairwise_kib:
                peer_copy["pairwise_min_bytes"] = pairwise_kib << 10
            concurrent_kib = config.peer_copy_concurrent_min_kib
            if concurrent_kib is None:
                concurrent_kib = _default_concurrent_min_kib(nvlink)
            if staging == "host":
                # Every pull crosses this GPU's one host link: no gain from
                # reading the peers at the same time.
                concurrent_kib = 0
            # 0 turns it off here; the backend's 0 would mean every size.
            if concurrent_kib:
                peer_copy["concurrent_min_bytes"] = concurrent_kib << 10
            if staging == "host":
                # Host staging's setup fails on every rank of a lane group
                # alike; this passes a DCP group's failure on to global rank
                # 0 too. Device staging keeps failing at once: a rank that
                # fails before its group's IPC exchange would otherwise sit
                # here while the others wait in that exchange.
                try:
                    tp_lane = init_tp_lane_group(peer_copy=peer_copy)
                except Exception as error:
                    _raise_on_any_rank(str(error) or type(error).__name__, vllm_config)
                    raise
                _raise_on_any_rank("", vllm_config)
            else:
                tp_lane = init_tp_lane_group(peer_copy=peer_copy)
            logger.info(
                "Prefill lane communicator: %s (peer-copy, %s staging, pairwise "
                "exchange %s, concurrent pulls %s).",
                tp_lane.unique_name,
                staging,
                f"from {pairwise_kib} KiB" if pairwise_kib else "off",
                f"on the full tier from {concurrent_kib} KiB"
                if concurrent_kib
                else "off",
            )
        else:
            # Lane NCCL kernels hold their SMs (one CTA each on V100) while
            # they wait for the other ranks. Each lane communicator gets at
            # most half of the SMs the main path's largest all-at-once kernel
            # leaves, so two lane kernels at once still leave that kernel room
            # to start; a power of two, as NCCL rounds its send/recv channels
            # up to one.
            assert config.main_coresident_sms is not None
            spare = (tiers[0].total_sms - config.main_coresident_sms) // 2
            max_ctas = 1 << max(0, spare.bit_length() - 1)
            tp_lane = init_tp_lane_group(nccl_max_ctas=max_ctas)
            logger.info(
                "Prefill lane communicator: %s, at most %d CTAs per NCCL kernel "
                "(main_coresident_sms %d).",
                tp_lane.unique_name,
                max_ctas,
                config.main_coresident_sms,
            )
        chunk_limits = prefill_lane_chunk_limits(vllm_config)
        lane = cls(main, tiers, chunk_limits)
        lane._switch_interval_before = switch_interval
        logger.info(
            "Prefill lane started: SM tiers %s of %d, chunks up to %d tokens on "
            "the full tier and %d on the others. Counted by memory profiling: "
            "%s GiB of lane buffers, %s GiB activation peak.",
            [tier.sms for tier in tiers],
            tiers[0].total_sms,
            chunk_limits[1],
            chunk_limits[0],
            format_gib(lane.scope.reserved_bytes()),
            format_gib(lane.activation_peak),
        )
        return lane

    def check_main_path_encoder(self) -> None:
        """The lane stopped after the KV cache was sized without the main
        path's encoder memory (lane_encodes_for_main): from now on the main
        path encodes. Start-up fails, on every rank alike, when the memory
        it has for that is less than its encoder memory (encoder_peak_bytes:
        measured as the main path's profile measures it, so it already holds
        the encoder cache it leaves resident), or when that was not measured
        (skip_mm_profiling). The memory is what the lane's activation peak
        kept out of the KV cache; with a fixed KV cache size (which nothing
        was taken from), what is free beyond ``main_headroom``, as
        finish_setup checks."""
        main = self.main
        mm_config = main.model_config.multimodal_config
        measured = mm_config is not None and not mm_config.skip_mm_profiling
        if main.vllm_config.cache_config.kv_cache_memory_bytes:
            device = main.device
            room = torch.accelerator.get_memory_info(device)[0]
            room += torch.accelerator.memory_reserved(
                device
            ) - torch.accelerator.memory_allocated(device)
            room -= self.main_headroom
        else:
            room = self.activation_peak
        if not measured or _any_rank(
            room < self.encoder_peak_bytes, self.main.vllm_config
        ):
            measured_text = (
                f"needs {format_gib(self.encoder_peak_bytes)} GiB"
                if measured
                else "has no measured encoder peak (skip_mm_profiling)"
            )
            raise RuntimeError(
                "Prefill lane stopped after the KV cache was sized without "
                "the main path's encoder memory; the main path now encodes "
                f"images and video and {measured_text} for its encoder and "
                f"encoder cache, with {format_gib(max(0, room))} GiB for it. "
                f"Start with {_LANE_OFF}, or fix what stopped the lane "
                "(logged above)."
            )

    def release_reserve(self) -> None:
        """Give the memory held for after the KV cache back to the allocator."""
        self._post_kv_placeholder = None

    def fits_after_fixed_kv(self, kv_cache_bytes: int) -> bool:
        """With a fixed KV cache size, called before it is allocated: whether
        what will be free after it is enough for the lane (the check
        finish_setup makes once it exists). Collective: every rank returns
        the same answer, and when it is False logs why."""
        from vllm.v1.core.kv_cache_utils import (
            long_context_fixed_kv_grouped_plan_bytes,
        )

        device = self.main.device
        free = torch.accelerator.get_memory_info(device)[0]
        free += torch.accelerator.memory_reserved(
            device
        ) - torch.accelerator.memory_allocated(device)
        # The fixed size may bill the main path's grouped plan, which
        # profile_run already made: the free memory read here leaves it out.
        kv_cache_bytes -= long_context_fixed_kv_grouped_plan_bytes(
            self.main.vllm_config, self.main.get_kv_cache_spec()
        )
        free -= kv_cache_bytes + self.main_headroom
        # The threshold finish_setup applies once the KV cache exists.
        peak_mib = -(-self.activation_peak >> 20)
        required = (
            peak_mib + max(0, self.post_kv_reserve - (self.prebuilt_bytes >> 20))
        ) << 20
        if _any_rank(free < required, self.main.vllm_config):
            _turn_off(
                self.main.vllm_config.prefill_lane_config,
                f"with the fixed KV cache size, less than {format_gib(required)} "
                "GiB (its activation peak plus what it sets aside for after the "
                "KV cache) would be free on at least one rank "
                f"({format_gib(max(0, free))} GiB here)",
                "Lower kv_cache_memory_bytes to leave that much free. ",
            )
            return False
        return True

    def finish_setup(self) -> bool:
        """After the KV cache exists: bind to it, warm up, freeze.

        Returns False, on every rank alike, when host KV has no lane view
        (static hot pool), when less than the lane's activation peak plus
        ``post_kv_reserve`` (less ``prebuilt_bytes``) is free after the KV
        cache and ``main_headroom``
        (checked before the warm-up,
        so no rank runs out of memory inside a collective), or when the lane
        needed more than ``post_kv_reserve_mib`` beyond its profiled
        activation peak; the lane is then shut down.
        """
        device = self.main.device
        self.release_reserve()
        store = self.main.host_history
        if store is not None and store.lane_view is None:
            # The host KV geometry fell back to the static hot pool, the same
            # on every rank: the lane borrows hot slots from the shared region.
            _turn_off(
                self.main.vllm_config.prefill_lane_config,
                "host KV runs without the shared hot region (static hot pool)",
            )
            self.shutdown()
            self._release_restricted_tiers()
            return False
        budget = self.post_kv_reserve << 20
        # Free on the device plus what the allocator caches (the placeholder).
        free = torch.accelerator.get_memory_info(device)[0]
        free += torch.accelerator.memory_reserved(
            device
        ) - torch.accelerator.memory_allocated(device)
        free -= self.main_headroom
        # The warm-up needs the profiled activation peak plus what comes on
        # top of it; a smaller explicit reserve does not make that less.
        peak_mib = -(-self.activation_peak >> 20)
        required_mib = peak_mib + max(
            0, self.post_kv_reserve - (self.prebuilt_bytes >> 20)
        )
        if _any_rank(free < required_mib << 20, self.main.vllm_config):
            _turn_off(
                self.main.vllm_config.prefill_lane_config,
                f"less than {required_mib} MiB (the lane's activation peak plus "
                "what it sets aside for after the KV cache) is free after the KV "
                f"cache on at least one rank ({format_gib(free)} GiB here)",
                "Lower gpu_memory_utilization (or kv_cache_memory_bytes) to "
                "leave that much free. ",
            )
            self.shutdown()
            self._release_restricted_tiers()
            return False

        def setup() -> tuple[int, int, list[int]]:
            runner = self.runner
            # With graphs, the driver's graph instances and pools count too.
            used = (
                _device_used
                if runner.graph_sizes
                else torch.accelerator.memory_allocated
            )
            before = used(device)
            runner.init_kv_cache_from_main(self.full_chunk_limit)
            # The first launch of a kernel in a green context waits for the
            # kernels the main path is running, so every size a tier in one is
            # planned to run is warmed up before the lane is ready. The full
            # tier is in one only when it leaves SMs to the main path. With
            # graphs, every size to capture runs eager first, as the full
            # tier runs it (sequence-parallel view only, prefill semantics);
            # eager tiers also warm the plain path below the SP threshold.
            block = runner.state_block_size
            full = self.tiers[0]
            sizes = sorted(runner.graph_sizes)
            if sizes:
                runner.full_tier_mode = CUDAGraphMode.NONE
            elif full.sms < full.total_sms:
                sizes = (
                    full_tier_chunk_sizes(
                        self.full_chunk_limit, self.chunk_limit, block
                    )
                    if block
                    else [self.full_chunk_limit]
                )
            try:
                peak = runner.warmup(self.full_chunk_limit, False)
                for size in sizes:
                    if size != self.full_chunk_limit:
                        peak = max(peak, runner._warmup_chunk(size, False))
            finally:
                runner.full_tier_mode = None
            tier_peaks = [peak, *self._warm_restricted_tiers(False)]
            peak = max(tier_peaks)
            self.scope.freeze()
            self.workspace.lock()
            if runner.graph_sizes:
                peak = max(peak, self._capture_graphs())
            return used(device) - before, peak, tier_peaks

        kept, peak, tier_peaks = self.runtime.call(setup)
        if self.twin is not None:
            twin_kept, twin_peak = self.twin.call(self._twin_setup)
            kept += twin_kept
            peak = max(peak, twin_peak)
            # The twin runs on the full tier's stream, in its pool.
            tier_peaks[0] = max(tier_peaks[0], twin_peak)
        if self.graphs_mib:
            logger.info(
                "Prefill lane CUDA graphs: %d MiB set aside (pool %d MiB "
                "estimated from the view's peak, graph instances %d MiB); "
                "%s GiB kept.",
                self.graphs_mib,
                self.graph_pool_mib,
                self.graph_nodes_mib,
                format_gib(kept),
            )
        # Beyond the activation peak memory profiling already left free.
        peak += self._encoder_overlap
        need = kept + max(0, peak - self.activation_peak)
        # The restricted tiers' pools and a second forward in flight, set
        # aside with the rest, hold what neither ``kept`` nor ``peak`` counts:
        # they are not free for it.
        held = (self.tier_pools_mib + self.twin_reserve_mib) << 20
        # Each rank compares with its own budget (with a fixed KV cache size
        # it comes from that rank's peak); every rank takes the same decision.
        config = self.main.vllm_config
        if _any_rank(need > budget - held, config):
            most = _max_rank(need, config)
            # What each rank would have to set aside itself (its graphs, twin
            # reserve and tiers' pools come on top), the largest over the
            # ranks.
            least = _max_rank(-(-need >> 20) - self.graphs_mib, config)
            _turn_off(
                self.main.vllm_config.prefill_lane_config,
                "at least one rank needs more after the KV cache than it set "
                f"aside. This rank needs {format_gib(need)} GiB beyond its "
                f"profiled activation peak ({format_gib(kept)} GiB kept, "
                f"{format_gib(peak)} GiB peak) of {self.post_kv_reserve} MiB set "
                f"aside, {self.graphs_mib} MiB of it for CUDA graphs and "
                f"{self.twin_reserve_mib} MiB for the twin runner and "
                f"{self.tier_pools_mib} MiB for the restricted tiers' pools; the "
                f"most on a rank is {format_gib(most)} GiB. Raise "
                "prefill_lane_config.post_kv_reserve_mib to at least "
                f"{least} to "
                "use the lane",
            )
            self.shutdown()
            return False
        if self.tier_pools_mib:
            # Profiling skips attention and runs the chunk limit only, so the
            # tiers' pools can outgrow tier_pools_mib (Qwen3.8 Flash Next TP4:
            # 503 MiB set aside, 664 MiB at runtime). What the rest of the
            # reserve leaves over covers the excess, as in the check above.
            # Said, not enforced: the KV cache is already allocated.
            pools = sum(tier_peaks) - max(tier_peaks)
            excess = max(0, pools - (self.tier_pools_mib << 20))
            if excess and need + excess > budget - held:
                logger.warning(
                    "Prefill lane: on this rank the restricted tiers' allocator "
                    "pools took %d MiB after the KV cache, more than the %d MiB "
                    "set aside for them and what the rest of the reserve leaves "
                    "over; the main path may run short. Raise "
                    "prefill_lane_config.post_kv_reserve_mib to at least %d.",
                    -(-pools >> 20),
                    self.tier_pools_mib,
                    -(-(need + excess) >> 20) - self.graphs_mib,
                )
        if store is not None and store.replica_debug is not None:
            self._replica_hashes = {}
            self._replica_dropped = {}
        if self.comm_timing:
            # After the warm-ups, so the first job's totals are its own.
            from vllm.distributed.parallel_state import tp_lane_groups

            self._comm_timer = _CommTimer(tp_lane_groups())
        if self.hang_timeout_s > 0:
            self._watchdog = threading.Thread(
                target=self._watch_hangs,
                args=(self.hang_timeout_s,),
                daemon=True,
                name="prefill-lane-watchdog",
            )
            self._watchdog.start()
        logger.info(
            "Prefill lane ready: %s GiB kept and %s GiB activation peak after the "
            "KV cache; %s GiB beyond the profiled peak (of %d MiB set aside); %s "
            "GiB of lane buffers in all (frozen).",
            format_gib(kept),
            format_gib(peak),
            format_gib(need),
            self.post_kv_reserve,
            format_gib(self.scope.reserved_bytes()),
        )
        self.runtime.serve()
        return True

    def _twin_setup(self) -> tuple[int, int]:
        """On the twin thread: bind the twin to the KV cache, warm it up on
        the full tier, freeze its scope. Returns what it kept and its peak.
        The restricted tiers ran the same kernels for the lane runner."""
        twin = self.twin_runner
        assert twin is not None and self.twin is not None
        device = self.main.device
        before = torch.accelerator.memory_allocated(device)
        twin.init_kv_cache_from_main(self.full_chunk_limit)
        peak = twin.warmup(self.full_chunk_limit, False)
        # The workspace is the lane runner's, locked in its setup.
        self.twin.scope.freeze()
        return torch.accelerator.memory_allocated(device) - before, peak

    def submit(self, jobs: Iterable[LaneJob]) -> None:
        """Queue the step's jobs; call on the main thread at the step head."""
        store = self.runner.host_history
        compare_replicas = store is not None and store.replica_debug is not None
        for job in jobs:
            if compare_replicas:
                self._replica_hashes[job.job_id] = {}
            self.runtime.submit(job.job_id, functools.partial(self._run_job, job))

    def _run_job(self, job: LaneJob) -> Generator[None, None, None]:
        """Prefill the job forward by forward, each on the tier the main
        path's load gives at its start, then forget the request. Yields after
        each forward but the last: the runtime takes turns between jobs. A
        job that ends where it starts only encodes for the main path, on the
        lane thread's stream."""
        runner = self.runner
        new_req = job.new_req
        store = runner.host_history
        debug = store.replica_debug if store is not None else None
        if debug is not None:
            from vllm.distributed import get_world_group

            rank = get_world_group().rank_in_group
            hashes = self._replica_hashes[job.job_id]
        chunks = (
            plan_chunks(
                new_req.num_computed_tokens,
                job.end,
                limit=self.chunk_limit,
                state_block_size=runner.state_block_size,
            )
            if job.end > new_req.num_computed_tokens
            else []
        )
        assert chunks is not None, "the scheduler admits only plannable jobs"
        stream = self.scope.stream
        assert stream is not None
        used = [[0, 0.0] for _ in self.tiers]
        i = 0
        # prefill_lane_config.twin_pipeline: a text-only job's forwards
        # overlap on the twin runner (_pipelined), on the tier of each
        # segment.
        twin = self.twin_runner
        if twin is not None and new_req.mm_features:
            twin = None
        # The pipelined forwards; the segments a change of tier stopped; the
        # chunk after the last pipelined forward.
        piped = 0
        piped_stops = 0
        piped_end = -1
        # Where the job stands, for the error log of a failure.
        where = "choosing the tier of its first forward"
        try:
            runner.hold_encoder_outputs(job)
            while i < len(chunks):
                tier = self._agree_tier(job.job_id)
                if tier is None:
                    break
                limit = self.full_chunk_limit if tier == 0 else self.chunk_limit
                if twin is not None:
                    segment = self._pipeline_segment(chunks, i, limit)
                    if len(segment) > 2:  # two forwards or more
                        where = (
                            f"the pipelined forwards of chunks {i + 1}-"
                            f"{segment[-1]} of {len(chunks)} on the "
                            f"{self.tiers[tier].sms}-SM tier"
                        )
                        start = time.perf_counter()
                        stop = self._pipelined(job, chunks, segment, tier)
                        done = stop.index
                        used[tier][1] += time.perf_counter() - start
                        used[tier][0] += done
                        piped += done
                        piped_stops += done < len(segment) - 1
                        if stop.aborted:
                            # Both seats have joined. Report now instead of
                            # queueing another turn behind unrelated jobs.
                            break
                        i = piped_end = segment[done]
                        if i < len(chunks):
                            where = f"after chunk {i} of {len(chunks)}"
                            yield
                        continue
                j = next_chunk_end(chunks, i, limit)
                runner.graph_tier = (
                    tier
                    if tier in self.graph_tiers
                    and chunks[j - 1][1] - chunks[i][0] in self.restricted_graph_sizes
                    else 0
                )
                runner.full_tier_mode = (
                    CUDAGraphMode.PIECEWISE
                    if (tier == 0 and runner.graph_sizes) or runner.graph_tier
                    else None
                )
                where = (
                    (f"chunk {j}" if j == i + 1 else f"chunks {i + 1}-{j}")
                    + f" of {len(chunks)} (tokens "
                    f"[{chunks[i][0]}, {chunks[j - 1][1]})) on the "
                    f"{self.tiers[tier].sms}-SM tier (main-path load "
                    f"{self.main_load})"
                )
                start = time.perf_counter()
                # Finish each chunk before choosing the next tier. This also
                # orders reuse of the lane's workspace across tier streams.
                # The first chunk waits for the lane thread's stream, where
                # the job's ready event was waited for.
                stream = self.tiers[tier].stream
                with torch.cuda.stream(stream):
                    if i == 0 and stream is not self.scope.stream:
                        stream.wait_stream(self.scope.stream)
                    # After the job's ready event (its first forward), on
                    # this forward's stream.
                    runner.enter_job(job.job_id, job.host_hot_ids, job)
                    lo = chunks[i][0]
                    if debug is not None:
                        debug.begin_step()
                    runner.load_encoder_outputs(job.job_id, chunks[j - 1][1])
                    self._chunk_in_flight = (
                        time.monotonic(),
                        job.job_id,
                        lo,
                        chunks[j - 1][1],
                        tier,
                        self.main_load,
                    )
                    # Full tier only: see peer_copy_concurrent_min_kib.
                    from vllm.distributed.parallel_state import (
                        set_tp_lane_concurrent,
                    )

                    set_tp_lane_concurrent(tier == 0)
                    try:
                        if self._comm_timer is not None:
                            self._comm_timer.start_chunk()
                        # After a pipelined segment, the twin runner may
                        # have run the forward before.
                        runner.run_chunk(
                            new_req, lo, chunks[j - 1][1], fresh=i == piped_end
                        )
                    finally:
                        # Shared Host KV hot map: the main path unlends a
                        # settled job's IDs without waiting on an event and
                        # relies on this sync (HostHistoryRunnerView
                        # apply_roles). Dropping it needs an event there.
                        stream.synchronize()
                        self._chunk_in_flight = None
                        if debug is not None:
                            hashes[lo, rank] = debug.finish_step()
                            if debug.dropped:
                                self._replica_dropped[job.job_id] = (
                                    self._replica_dropped.get(job.job_id, 0)
                                    + debug.dropped
                                )
                runner.save_encoder_outputs(job.job_id)
                runner.free_encoder_outputs(job.job_id, chunks[j - 1][1])
                used[tier][0] += 1
                used[tier][1] += time.perf_counter() - start
                i = j
                if i < len(chunks):
                    where = f"after chunk {i} of {len(chunks)}"
                    yield
            if job.handover:
                where = "encoding for the main path"
                with torch.cuda.stream(stream):
                    runner.hand_over_encoder_outputs(job)
                stream.synchronize()
        except BaseException as error:
            # The other ranks are in, or about to enter, a collective this
            # rank will not join.
            from vllm.distributed.parallel_state import (
                abort_tp_lane_collectives,
                get_world_group,
            )

            abort_tp_lane_collectives()
            if isinstance(error, Exception) and not self.runtime._stopping:
                # The lane runtime logs the traceback next.
                prompt = new_req.prefill_token_ids or new_req.prompt_token_ids
                logger.error(
                    "Prefill lane job %d (request %s, %d prompt tokens, lane "
                    "tokens [%d, %d)) failed on rank %d at %s: %r",
                    job.job_id,
                    new_req.req_id,
                    len(prompt or ()),
                    new_req.num_computed_tokens,
                    job.end,
                    get_world_group().rank_in_group,
                    where,
                    error,
                )
            raise
        finally:
            if twin is not None:
                # The twin thread is idle: _pipelined waits for its forwards,
                # also when one fails.
                twin._remove_request(new_req.req_id)
            runner.end_job(job.job_id)
            runner.free_encoder_outputs(job.job_id)
            if (
                not runner._remove_request(new_req.req_id)
                and runner.encoder_cache is not None
            ):
                # No forward added the request: only the encoder cache has it.
                runner.encoder_cache.remove_request(new_req.req_id)
        logger.info(
            "Prefill lane job %d: %s%s%s.",
            job.job_id,
            ", ".join(
                f"{t.sms} SMs {n} chunks {s:.2f} s"
                for t, (n, s) in zip(self.tiers, used)
                if n
            ),
            (
                f", {piped} forwards pipelined with the twin runner"
                + (
                    f" ({piped_stops} stopped by a tier change or cancellation)"
                    if piped_stops
                    else ""
                )
            )
            if piped
            else "",
            self._comm_timer.take(piped) if self._comm_timer is not None else "",
        )

    def _agree_tier(self, job_id: int) -> int | None:
        """Pick the next forward's tier, or stop if any rank saw an abort.

        Tier zero is the full GPU, then n main requests use the nth
        restricted tier, capped at the smallest. Vote one above that cap
        for cancellation so it wins the existing MAX on every rank.
        """
        stop = len(self.tiers)
        vote = stop if job_id in self.aborted_job_ids else min(self.main_load, stop - 1)
        tier = self._agree_max(vote)
        return None if tier == stop else tier

    def _pipeline_segment(
        self, chunks: list[tuple[int, int]], i: int, limit: int
    ) -> list[int]:
        """The chunk ends of the next pipelined segment from chunk ``i``: up
        to PIPELINE_SEGMENT forwards of up to ``limit`` tokens (the tier's),
        split as the lane runner alone splits them (so a pipelined job's
        outputs are those of the lane runner alone). The runtime takes turns
        between jobs after each segment, as after each forward of a job that
        is not pipelined."""
        ends = [i]
        while ends[-1] < len(chunks) and len(ends) <= PIPELINE_SEGMENT:
            ends.append(next_chunk_end(chunks, ends[-1], limit))
        return ends

    def _pipelined(
        self, job: LaneJob, chunks: list[tuple[int, int]], ends: list[int], tier: int
    ) -> _PipelineStop:
        """prefill_lane_config.twin_pipeline: run the forwards of chunks
        [ends[k], ends[k + 1]) on ``tier``, the lane runner's and the twin's
        overlapping (vllm.v1.lane.pipeline). Before each later forward the
        ranks agree on the next tier. A change of tier ends the segment,
        and cancellation also ends the job."""
        from vllm.distributed.parallel_state import get_tp_group, set_tp_lane_concurrent

        runner, twin, streams = self.runner, self.twin_runner, self.pipeline_streams
        assert twin is not None and self.twin is not None and streams is not None
        spans = [(chunks[a][0], chunks[b - 1][1]) for a, b in zip(ends, ends[1:])]
        # No CUDA graphs: the twin runs only without them (_twin_off_reason).
        # Full tier only: see peer_copy_concurrent_min_kib.
        set_tp_lane_concurrent(tier == 0)
        stream = self.tiers[tier].stream
        try:
            with torch.cuda.stream(stream):
                # After the job's ready event (on the lane thread's stream), as a
                # forward that is not pipelined.
                if stream is not self.scope.stream:
                    stream.wait_stream(self.scope.stream)
                runner.enter_job(job.job_id, job.host_hot_ids, job)
            if runner.host_history is not None:
                assert twin.host_history is not None
                twin.host_history.follow(runner.host_history)  # type: ignore[attr-defined]
            baton = Baton(get_tp_group().device_communicator, stream, streams[tier])
            # The first forward the segment leaves to the caller.
            stop = _PipelineStop(len(spans))
            args = (baton, job, spans, stream, stop, tier)
            if self._comm_timer is not None:
                self._comm_timer.paused = True
            lane_pipeline.active = True
            mine: BaseException | None = None
            try:
                other = self.twin.start(self._pipeline_seat, twin, 1, *args)
                try:
                    self._pipeline_seat(runner, 0, *args)
                except BaseException as e:
                    mine = e
                # A failed thread aborted the collectives: the other one returns.
                theirs = other.exception()
            finally:
                lane_pipeline.active = False
                if self._comm_timer is not None:
                    self._comm_timer.paused = False
            # The first failure: the other thread's may only follow from it (a
            # collective it aborted). Unless a group abort (shutdown's, another
            # rank's) came first and the other thread then failed on its own.
            error = baton.first_error or mine or theirs
            if error is not None and is_stop(error):
                for other_error in (mine, theirs):
                    if other_error is not None and not (
                        isinstance(other_error, PipelineAborted) or is_stop(other_error)
                    ):
                        error = other_error
                        break
            if error is not None:
                raise error
        except BaseException:
            # No GPU work of the segment in flight once the job is reported
            # failed, from its first work on the tier's stream (enter_job)
            # on: the runtime synchronizes only the full tier's stream, which
            # a restricted tier's does not wait for. The runners have
            # returned and the collectives are aborted.
            for s in (stream, streams[tier]):
                try:
                    s.synchronize()
                except Exception as sync_error:
                    logger.warning(
                        "Prefill lane job %d: synchronizing the %d-SM tier "
                        "after its failure failed too: %r",
                        job.job_id,
                        self.tiers[tier].sms,
                        sync_error,
                    )
            raise
        done = stop.index
        # For the watchdog, as a forward.
        self._chunk_in_flight = (
            time.monotonic(),
            job.job_id,
            spans[0][0],
            spans[done - 1][1],
            tier,
            self.main_load,
        )
        try:
            stream.synchronize()
        finally:
            self._chunk_in_flight = None
        return stop

    def _pipeline_seat(
        self,
        runner: PrefillLaneRunner,
        seat: int,
        baton: Baton,
        job: LaneJob,
        spans: list[tuple[int, int]],
        stream: torch.cuda.Stream,
        stop: _PipelineStop,
        tier: int,
    ) -> None:
        """On either lane thread: its forwards of a pipelined segment (seat
        0's the even ones) on ``stream``, each with the baton, up to ``stop.index``.
        Before each later forward, as the seat starts queuing it, the main
        path's load agreed with the other ranks (a ticketed round): when it
        gives a tier other than ``tier``, that forward becomes the stop of
        both seats."""
        from vllm.distributed.parallel_state import abort_tp_lane_collectives

        # The watchdog's record of this seat's forward in flight.
        slot = "_twin_in_flight" if seat else "_chunk_in_flight"
        state = runner.model_state
        set_baton(baton)
        state.defer_align_precopy = True  # type: ignore[attr-defined]
        try:
            with baton.seat(seat), torch.cuda.stream(stream):
                for n in range(seat, len(spans), 2):
                    lo, hi = spans[n]
                    baton.acquire(n)
                    # The seat that stopped left: the baton came here.
                    if n >= stop.index:
                        break
                    # The round's collectives count as the forward's.
                    setattr(
                        self,
                        slot,
                        (time.monotonic(), job.job_id, lo, hi, tier, self.main_load),
                    )
                    try:
                        if n > 0:
                            with baton.round():
                                next_tier = self._agree_tier(job.job_id)
                            if next_tier != tier:
                                stop.index = n
                                stop.aborted = next_tier is None
                                break
                        # The other runner may have run the forward before.
                        fresh = lo > job.new_req.num_computed_tokens
                        runner.run_chunk(job.new_req, lo, hi, fresh=fresh)
                        precopy = scoped_get(LAYER_PRECOPY, "hook")
                        if precopy is not None and (missing := precopy.pending()):
                            raise RuntimeError(
                                f"recurrent layers {missing[:4]} never took "
                                "their deferred align precopy"
                            )
                        baton.end_chunk(n)
                    finally:
                        setattr(self, slot, None)
        except BaseException:
            abort_tp_lane_collectives()
            raise
        finally:
            state.defer_align_precopy = False  # type: ignore[attr-defined]
            scoped_set(LAYER_PRECOPY, "hook", None)
            set_baton(None)

    def _agree_max(self, value: int) -> int:
        """The largest ``value`` any TP rank has, so all ranks take the same
        job and tier (each rank reads its own at a different time). Inside the
        lane scope this is the lane's TP group."""
        from vllm.distributed.parallel_state import get_tp_group

        group = get_tp_group()
        if group.world_size == 1:
            return value
        agree_max = getattr(group.device_communicator, "agree_max", None)
        if agree_max is not None:
            # Peer-copy: fails with the group instead of waiting in Gloo for
            # a rank that has left the job.
            return agree_max(value)
        t = torch.tensor([value], dtype=torch.int64)
        torch.distributed.all_reduce(
            t, op=torch.distributed.ReduceOp.MAX, group=group.cpu_group
        )
        return int(t.item())

    def take_report(self, idle: bool) -> LaneReport:
        report = self.runtime.take_report(IDLE_WAIT_S if idle else 0.0)
        store = self.runner.host_history
        if report and store is not None and store.replica_debug is not None:
            # Runtime publishes completion after _run_job has stopped writing.
            jobs = report.finished | report.failed
            report.replica_write_hashes = {
                job_id: self._replica_hashes.pop(job_id) for job_id in jobs
            }
            report.replica_write_dropped = sum(
                self._replica_dropped.pop(job_id, 0) for job_id in jobs
            )
        return report

    def _watch_hangs(self, timeout: float) -> None:
        """Exit the worker with an error when a chunk outlives ``timeout``."""
        while not self._watchdog_stop.wait(min(5.0, timeout / 4)):
            # A pipelined segment's two forwards: the earlier one.
            chunk = min(
                (c for c in (self._chunk_in_flight, self._twin_in_flight) if c),
                default=None,
            )
            if chunk is None or time.monotonic() - chunk[0] < timeout:
                continue
            start, job_id, lo, hi, tier, main_load = chunk
            logger.critical(
                "Prefill lane hang: job %d chunk [%d, %d) on the %d-SM tier has "
                "run %.0f s (hang_timeout_s %.0f; main-path load %d at its start). "
                "Dumping every thread's stack and exiting this worker.",
                job_id,
                lo,
                hi,
                self.tiers[tier].sms,
                time.monotonic() - start,
                timeout,
                main_load,
            )
            faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
            os._exit(70)

    def _plan_restricted_graphs(
        self, selected: list[int] | None, sizes: Sequence[int]
    ) -> None:
        # From the main path's threshold; smaller restricted chunks run
        # eager (in the view from the lane's hc_sp_min_tokens).
        self.restricted_graph_sizes = tuple(
            sorted(n for n in sizes if HC_SP_MIN_TOKENS <= n <= self.chunk_limit)
        )
        self.graph_tiers = tuple(
            i
            for i, part in enumerate(self.tiers[1:], 1)
            if self.restricted_graph_sizes and part.sms in (selected or ())
        )

    def _capture_graphs(self) -> int:
        runner = self.runner
        peak = 0
        # On the full tier's stream, largest first, so the smaller
        # graphs reuse the pool the larger ones left.
        assert runner.graph_compilation is not None
        start = time.perf_counter()
        # Split the shared seed only during capture. Measure eager work
        # and first replays with the same allocator settings as serving.
        with scoped_allocator_max_split(None) if self.graph_tiers else nullcontext():
            if self.graph_tiers:
                from vllm.v1.lane.graph_pool import shared_graph_pool

                self.shared_pool = shared_graph_pool(
                    [self.tiers[i].stream for i in (0, *self.graph_tiers)],
                    self.graph_seed_bytes,
                )
                wrappers = _use_own_graph_pool(
                    runner.graph_compilation, self.shared_pool.id
                )
            else:
                wrappers = _use_own_graph_pool(runner.graph_compilation)
            for size in sorted(runner.graph_sizes, reverse=True):
                runner.run_graphs(size)
        logger.info(
            "Prefill lane: captured %d chunk sizes in %d graph pieces each in %.1f s.",
            len(runner.graph_sizes),
            wrappers,
            time.perf_counter() - start,
        )
        # The first replays: the eager pieces between the graphs
        # count towards the peak too.
        for size in sorted(runner.graph_sizes):
            peak = max(peak, runner.run_graphs(size))
        for tier in self.graph_tiers:
            peak = max(peak, self._capture_restricted(tier))
        return peak

    def _capture_restricted(self, tier: int) -> int:
        """Each warmup synchronizes its own stream before returning. Serving
        consumes the outputs and synchronizes in _run_job before another
        chunk or job may reuse these pages.
        """
        from vllm.distributed.parallel_state import set_tp_lane_concurrent

        runner = self.runner
        part = self.tiers[tier]
        peak = 0
        set_tp_lane_concurrent(False)
        try:
            with torch.cuda.stream(part.stream):
                runner.full_tier_mode = CUDAGraphMode.NONE
                for size in self.restricted_graph_sizes:
                    peak = max(peak, runner._warmup_chunk(size, False))
                runner.graph_tier = tier
                with scoped_allocator_max_split(None):
                    for size in reversed(self.restricted_graph_sizes):
                        runner.run_graphs(size)
                for size in self.restricted_graph_sizes:
                    peak = max(peak, runner.run_graphs(size))
        finally:
            runner.full_tier_mode = None
            runner.graph_tier = 0
            set_tp_lane_concurrent(True)
        logger.info(
            "Prefill lane: captured %s tokens on %d SMs.",
            self.restricted_graph_sizes,
            part.sms,
        )
        return peak

    def _warm_restricted_tiers(self, profile: bool) -> list[int]:
        """Run each restricted tier on its stream; returns each one's peak.

        At the chunk limit first, so what the tier allocates on first use
        (e.g. per-stream library workspaces) is counted. ``profile`` (before
        the KV cache) first creates the tier stream's lane buffers (the
        attention's are per stream) and stops after that run; after the KV
        cache, every planned chunk size runs."""
        block = self.runner.state_block_size
        peaks = []
        for tier in self.tiers[1:]:
            with torch.cuda.stream(tier.stream):
                tier.stream.wait_stream(self.scope.stream)
                if profile:
                    self.runner.reserve_buffers(self.chunk_limit)
                peak = self.runner.warmup(self.chunk_limit, profile)
                if not profile:
                    for size in aligned_chunk_sizes(self.chunk_limit, block):
                        if size != self.chunk_limit:
                            peak = max(peak, self.runner._warmup_chunk(size, False))
            peaks.append(peak)
        return peaks

    def _release_restricted_tiers(self) -> None:
        # Before setup() nothing has run on the restricted tiers' streams,
        # unless they ran before the KV cache.
        if self.tiers_ran_before_kv:
            return
        for tier in self.tiers[1:]:
            tier.release()

    def shutdown(self) -> None:
        # The watchdog keeps watching while the lane's jobs fail out (the
        # abort below ends them on every rank): a chunk hung here
        # would otherwise block runtime.shutdown()'s join with nothing to
        # report it.
        from vllm.distributed.parallel_state import abort_tp_lane_collectives

        self.runtime.shutdown(stop_jobs=abort_tp_lane_collectives)
        if self.twin is not None:
            self.twin.stop()
            self.twin.scope.state.clear()
        self.twin = self.twin_runner = None
        self.pipeline_streams = None
        self._watchdog_stop.set()
        if self._switch_interval_before is not None:
            sys.setswitchinterval(self._switch_interval_before)
        view = self.runner.host_history
        if view is not None:
            view.replica_debug = None
        # The lane thread has exited; its layer bindings (host KV: views of
        # the host pages) go before the main runner closes the store.
        self.scope.state.clear()
        # The attention readers' buffers of the lane's own streams.
        from vllm.models.qwen4_exp.nvidia.ops.qsa import (
            release_qsa_stream_workspaces,
        )

        release_qsa_stream_workspaces(
            {int(tier.stream.cuda_stream) for tier in self.tiers}
        )
        if self.runner._hc_sp_enabled:
            self.runner.model.release_hc_sp_lane_model()
        if self.runner.graph_compilation is not None:
            # The compile cache keeps the view's wrappers, and with them its
            # graphs and their pool.
            for wrapper in _graph_wrappers(self.runner.graph_compilation):
                wrapper.clear_graphs()
        self.shared_pool = None
