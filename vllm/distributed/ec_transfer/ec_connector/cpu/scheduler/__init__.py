# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ECCPUScheduler — CPU offload scheduler delegate.

Owns the mmap region and the embedding cache, and handles the producer
(GPU->CPU offload) and consumer (CPU->GPU reload) scheduler-side logic
for the ECCPUConnector.
"""

import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch

from vllm.distributed.ec_transfer.ec_connector.cpu.common import (
    ECCPUConnectorMetadata,
    ECCPUWorkerMetadata,
    create_ec_shared_region,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.scheduler.embedding_cache import (
    EmbeddingCache,
)
from vllm.distributed.ec_transfer.ec_connector.encoder_output_width import (
    get_encoder_output_width,
)
from vllm.distributed.ec_transfer.ec_connector.utils import (
    PlaceholderMetadataResolver,
    collect_ec_item_metadata,
    consumer_cannot_encode_locally,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.ec_transfer.ec_connector.cpu.utils import PeerAddr
    from vllm.multimodal.inputs import MultiModalFeatureSpec
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import ECConnectorOutput
    from vllm.v1.request import Request

logger = init_logger(__name__)

# Total remote wait budget per request item, including all retries.
_ADMIT_DEFER_TIMEOUT_S = 60.0


class _RemoteUnavailable(Exception):
    """An item cannot be fetched within its request's remote wait budget."""


class ECCPUScheduler:
    """Scheduler delegate for the ECCPUConnector."""

    def __init__(self, vllm_config: "VllmConfig") -> None:
        self._vllm_config = vllm_config
        self._encoder_cache_query: Callable[[Request, int], int | None] | None = None
        ec_config = vllm_config.ec_transfer_config
        assert ec_config is not None
        self._is_producer: bool = ec_config.is_ec_producer
        self._is_consumer: bool = ec_config.is_ec_consumer

        self._region = create_ec_shared_region(vllm_config)
        # Workers map the region during device initialization, before the
        # scheduler is constructed. Remove the name after this last open so
        # the kernel releases the backing when the last mapping closes.
        self._region.unlink()
        # Block allocator + LRU eviction policy for the shared region.
        self._cache = EmbeddingCache(self._region.num_blocks)
        self._metadata_resolver = PlaceholderMetadataResolver(vllm_config.model_config)

        # mm_hash → block IDs allocated this step for GPU→mmap saves.
        self._pending_saves: dict[str, list[int]] = {}
        self._republish_candidates: dict[Request, list[int]] = {}
        # mm_hash → (transfer_id, block IDs, shape) to load from mmap→GPU.
        self._pending_loads: dict[str, tuple[int, list[int], tuple[int, int]]] = {}

        # Loads awaiting completion reports, keyed by transfer id: transfer_id
        # → (mm_hash, reports still outstanding). A load is reported once it
        # is released (main path) or the lane lets go of it. The pin taken
        # at dispatch is released only once the count reaches zero.
        self._load_acks: dict[int, tuple[str, int]] = {}
        self._next_transfer_id = 0
        # mm_hash → transfer id of the load the GPU encoder cache still holds.
        # Workers copy rows from its blocks until the entry is freed.
        self._resident: dict[str, int] = {}
        # Transfer ids to release in the next connector metadata.
        self._pending_releases: list[int] = []
        # request id → mm_hashes it pinned at admission (pin_request), until
        # it has computed them (unpin_request) or finishes.
        self._request_pins: dict[str, set[str]] = {}
        # request_id → blocks can_admit counted for it this step and not yet
        # allocated: later requests of the step cannot take them.
        self._reserved: dict[str, int] = {}
        # A request needing new blocks was refused this step: later ones
        # needing new blocks wait behind it, in arrival order.
        self._admit_blocked = False

        pc = vllm_config.parallel_config
        # Reports to expect per load. Only pipeline stage 0 runs the EC
        # connector, so the participants are the tp × pcp ranks of that stage.
        # Other executors deliver a single rank's output, and expecting reports
        # that cannot arrive would hold the pin forever.
        self._expected_load_reports = (
            pc.tensor_parallel_size * pc.prefill_context_parallel_size
            if pc.distributed_executor_backend == "mp"
            else 1
        )

        self._ec_config = ec_config
        # NIXL p2p is an option of this connector, not engine-wide behavior, so
        # it lives in extra config. Extra config is not type coerced, so a value
        # that arrived as a JSON/CLI string is parsed, not truth-tested.
        raw_nixl = ec_config.get_from_extra_config("ec_enable_nixl", False)
        self._nixl_enabled = (
            raw_nixl
            if isinstance(raw_nixl, bool)
            else str(raw_nixl).strip().lower() in ("true", "1", "yes")
        )
        # NIXL fields default to None/empty so the gate-off path is untouched.
        self._data: Any = None
        # A transport that could not cancel a READ may still write into the
        # region; shutdown() then leaves the region mapped.
        self._region_in_use = False
        self._compat_hash: str | None = None
        self._first_in_batch = True
        self._transport: Any = None
        self._producer_session: Any = None
        self._sessions: dict = {}
        # Quarantined READs outlive a disconnected control session.
        self._orphaned_xfers: list[Any] = []
        self._in_flight: set[str] = set()
        self._tombstones: set[tuple[PeerAddr, str]] = set()
        self._step_completed: set[str] = set()
        # Per-request clocks survive retries and are cleared on completion.
        self._deferred_since: dict[tuple[str, str], float] = {}
        self._unrecoverable: set[str] = set()
        self._requires_remote = consumer_cannot_encode_locally(vllm_config)
        self._peer_host: str | None = None
        self._peer_port: int | None = None
        dtype = vllm_config.model_config.dtype
        assert isinstance(dtype, torch.dtype)
        self._dtype = dtype
        self._ack_timeout_s: float = 0.0
        if self._nixl_enabled:
            try:
                self._setup_nixl(vllm_config)
            except Exception:
                self.shutdown()
                raise

    def _setup_nixl(self, vllm_config: "VllmConfig") -> None:
        # Lazy imports keep nixl/zmq off the gate-off path.
        from vllm import envs
        from vllm.distributed.ec_transfer.ec_connector.cpu.control.zmq import (
            ZmqClientTransport,
            ZmqServerTransport,
        )
        from vllm.distributed.ec_transfer.ec_connector.cpu.data.nixl import (
            NixlDataTransport,
        )
        from vllm.distributed.ec_transfer.ec_connector.cpu.protocol import (
            EC_CONNECTOR_VERSION,
            compute_ec_compatibility_hash,
        )
        from vllm.distributed.ec_transfer.ec_connector.cpu.session import (
            PRODUCER_PIN_LEASE_S,
            ProducerSession,
        )
        from vllm.distributed.nixl_utils import NixlWrapper, nixl_agent_config
        from vllm.utils.network_utils import get_ip

        if NixlWrapper is None or nixl_agent_config is None:
            raise RuntimeError(
                "ec_enable_nixl requires NIXL; install the `nixl` package or "
                "remove ec_enable_nixl from ec_connector_extra_config."
            )
        engine_id = self._ec_config.engine_id
        assert engine_id is not None
        dp_index = vllm_config.parallel_config.data_parallel_index
        # Producer scheduler steps can delay the reply to an XferReq.
        self._ack_timeout_s = float(
            self._ec_config.get_from_extra_config(
                "consumer_ack_timeout_s", PRODUCER_PIN_LEASE_S
            )
        )
        self._compat_hash = compute_ec_compatibility_hash(
            connector_version=EC_CONNECTOR_VERSION,
            model=str(vllm_config.model_config.model),
            dtype=str(self._dtype),
            block_size_bytes=self._region.block_size_bytes,
        )
        self._data = NixlDataTransport(
            agent_name=f"{engine_id}_dp{dp_index}",
            base_ptr=self._region.blocks.data_ptr(),
            num_blocks=self._region.num_blocks,
            block_size_bytes=self._region.block_size_bytes,
            total_size_bytes=self._region.num_blocks * self._region.block_size_bytes,
        )
        if self._is_producer:
            self._peer_host = envs.VLLM_EC_SIDE_CHANNEL_HOST or get_ip()
            if self._peer_host in ("0.0.0.0", "::", "*"):
                raise ValueError(
                    "Set VLLM_EC_SIDE_CHANNEL_HOST or VLLM_HOST_IP to a "
                    "reachable address, not a wildcard."
                )
            base_port = envs.VLLM_EC_SIDE_CHANNEL_PORT
            port = base_port + dp_index if base_port else 0
            if base_port < 0 or not 0 <= port <= 65535:
                raise ValueError(
                    "VLLM_EC_SIDE_CHANNEL_PORT + data_parallel_index "
                    "must be between 1 and 65535, or use port 0 for auto allocation."
                )
            transport = ZmqServerTransport(host=self._peer_host, port=port)
            self._peer_port = transport.port
            self._producer_session = ProducerSession(
                transport=transport,
                data=self._data,
                cache=self._cache,
                compat_hash=self._compat_hash,
            )
        if self._is_consumer:
            self._transport = ZmqClientTransport()

    def has_cache_item(self, identifier: str) -> bool:
        if not self._is_consumer:
            return False
        entry = self._cache.get(identifier)
        return entry is not None and entry.ready

    def bind_encoder_cache_query(
        self, query: Callable[["Request", int], int | None]
    ) -> None:
        self._encoder_cache_query = query

    @staticmethod
    def _remote_announcement(
        params: dict[str, Any], identifier: str
    ) -> dict[str, Any] | None:
        info = params.get(identifier)
        return info if isinstance(info, dict) and "peer_host" in info else None

    def requires_encoder_cache_readmission(
        self, request: "Request", input_id: int
    ) -> bool:
        identifier = request.mm_features[input_id].identifier
        return (
            self._nixl_enabled
            and self._is_consumer
            and (
                self._requires_remote
                or self._remote_announcement(
                    request.ec_transfer_params or {}, identifier
                )
                is not None
            )
            and not self.has_cache_item(identifier)
        )

    def ensure_cache_available(
        self, request: "Request", num_computed_tokens: int
    ) -> bool:
        if self._is_producer:
            candidates = []
            for i, feature in enumerate(request.mm_features):
                pos = feature.mm_position
                if pos.offset + pos.length <= num_computed_tokens or not self._caches(
                    feature
                ):
                    continue
                try:
                    blocks = self._num_blocks(self._producer_shape(feature))
                except ValueError as error:
                    self._unrecoverable.add(request.request_id)
                    logger.error(
                        "EC producer: request %s: %s", request.request_id, error
                    )
                    return False
                if blocks > self._region.num_blocks:
                    self._unrecoverable.add(request.request_id)
                    logger.error(
                        "EC producer: request %s mm_hash=%s needs %d CPU blocks, "
                        "but the region holds %d",
                        request.request_id,
                        feature.identifier,
                        blocks,
                        self._region.num_blocks,
                    )
                    return False
                if self._has_runner_hit(request, i):
                    candidates.append(i)
            if candidates:
                self._republish_candidates[request] = candidates

        if not self._nixl_enabled:
            if self._requires_remote:
                for i, feature in enumerate(request.mm_features):
                    pos = feature.mm_position
                    if (
                        pos.offset + pos.length > num_computed_tokens
                        and not self._has_runner_hit(request, i)
                        and not self.has_cache_item(feature.identifier)
                    ):
                        return self._fail_or_fallback(
                            request, feature, "it is missing from the CPU cache"
                        )
            return True
        first = self._first_in_batch
        self._first_in_batch = False
        if not self._is_consumer:
            return True
        if first:
            self._poll_step()
        return self._nixl_consumer_admit(request, num_computed_tokens)

    def lookup(self, identifier: str) -> Any | None:
        """The cache entry for ``identifier``, or None."""
        return self._cache.get(identifier)

    def pin_request(
        self,
        request: "Request",
        num_computed_tokens: int,
        skip_runner_hits: bool = False,
    ) -> None:
        """Pin, once per request, the ready entries of the outputs the
        request still needs from ``num_computed_tokens`` on, until it has
        computed them (unpin_request) or finishes (request_finished): the main
        path loads each when a step reaches it, so none may be evicted before
        that. With ``skip_runner_hits``, outputs the main runner already holds
        are left unpinned, as can_admit leaves them free to evict."""
        pins = self._request_pins.setdefault(request.request_id, set())
        for input_id, feature in enumerate(request.mm_features):
            pos = feature.mm_position
            mm_hash = feature.identifier
            if (
                pos.offset + pos.length <= num_computed_tokens
                or mm_hash in pins
                or (skip_runner_hits and self._has_runner_hit(request, input_id))
            ):
                continue
            entry = self._cache.pin_if_ready(mm_hash)
            if entry is not None and entry.ready:
                pins.add(mm_hash)

    def unpin_request(self, request: "Request", num_computed_tokens: int) -> None:
        """Unpin the outputs the request pinned (pin_request) that it no
        longer reads: every occurrence lies before ``num_computed_tokens``.
        Any load still reading one holds a transfer pin of its own. A
        preempted request looks them up again when it is admitted again
        (pin_request, or a job encodes them if evicted)."""
        pins = self._request_pins.get(request.request_id)
        if not pins:
            return
        needed = {
            feature.identifier
            for feature in request.mm_features
            if feature.mm_position.offset + feature.mm_position.length
            > num_computed_tokens
        }
        for mm_hash in pins - needed:
            pins.remove(mm_hash)
            self._cache.unpin(mm_hash)

    def can_admit(self, request: "Request", num_computed_tokens: int) -> bool:
        """Whether the host region can hold every encoder output the request
        still needs from ``num_computed_tokens`` on, beside the entries in
        use.

        Counts whole entries, in blocks, once per distinct mm_hash: two
        inputs a single step reaches (the end of one image and the start of
        the next) need both outputs in full, however few rows the step reads.
        An output already in the region needs no new blocks, but its blocks
        are no longer free to evict for the others. The space is the free
        blocks and those of ready, unpinned entries; entries being written
        (saves, remote reads) or pinned by loads are in use. A runner hit
        and an output before ``num_computed_tokens`` need nothing.

        False keeps the request waiting rather than failing it: space frees
        as running requests release their loads. A request is never larger
        than the region, which the startup check sizes for one prompt of
        ``max_model_len`` tokens.

        An admitted request reserves the new blocks it needs until the end of
        the step, or until they are allocated for it: requests admitted after
        it in the same step count only what is left, so two cannot each take
        half of the room. A refused request reserves nothing.

        Requests needing new blocks are admitted in arrival order (within a
        priority level): once one is refused, later ones of the step that
        need new blocks wait too, so smaller requests cannot keep passing a
        large one. The scheduler visits them in arrival order. A request
        needing no new blocks is admitted here, whatever the reservations.
        """
        if not self._is_consumer:
            return True
        params = request.ec_transfer_params or {}
        needed = 0
        taken = 0
        seen: set[str] = set()
        for input_id, feature in enumerate(request.mm_features):
            mm_hash = feature.identifier
            pos = feature.mm_position
            if (
                mm_hash in seen
                or pos.offset + pos.length <= num_computed_tokens
                or self._has_runner_hit(request, input_id)
            ):
                continue
            seen.add(mm_hash)
            entry = self._cache.get(mm_hash)
            if entry is not None:
                if entry.evictable:
                    taken += len(entry.block_ids)
                continue
            remote = self._remote_announcement(params, mm_hash)
            try:
                if remote is not None:
                    _, blocks = self._remote_load_spec(remote, pos.get_num_embeds())
                elif self._is_producer:
                    blocks = self._num_blocks(self._producer_shape(feature))
                else:
                    continue  # No source; admission fails or falls back.
            except (_RemoteUnavailable, ValueError):
                continue  # ensure_cache_available reports it.
            needed += blocks
        self._reserved.pop(request.request_id, None)
        if not needed:
            # ensure_cache_available still checks its entries are ready.
            return True
        if self._admit_blocked:
            return False
        reserved = sum(self._reserved.values())
        if needed > self._cache.num_available_blocks() - taken - reserved:
            self._admit_blocked = True
            return False
        self._reserved[request.request_id] = needed
        return True

    def _allocated(self, request: "Request", blocks: int) -> None:
        """Turn ``blocks`` of the request's reservation into allocated ones."""
        left = self._reserved.get(request.request_id, 0) - blocks
        if left > 0:
            self._reserved[request.request_id] = left
        else:
            self._reserved.pop(request.request_id, None)

    def _nixl_consumer_admit(
        self, request: "Request", num_computed_tokens: int
    ) -> bool:
        """Admit a request once its required remote encodings are ready."""
        if not request.ec_transfer_params and not self._requires_remote:
            return True
        # can_admit counted the ready entries as the request's: pin them
        # before a remote read allocates, so its LRU eviction cannot take them.
        # Runner hits are not counted, so their copies stay free to evict.
        self.pin_request(request, num_computed_tokens, skip_runner_hits=True)
        now = time.monotonic()
        pending = False
        for input_id, feature in enumerate(request.mm_features):
            try:
                if not self._admit_item(request, input_id, num_computed_tokens, now):
                    pending = True
            except _RemoteUnavailable as error:
                if not self._fail_or_fallback(request, feature, str(error)):
                    return False
        return not pending

    def _has_runner_hit(self, request: "Request", input_id: int) -> bool:
        return (
            self._encoder_cache_query is not None
            and self._encoder_cache_query(request, input_id)
            == request.mm_features[input_id].mm_position.get_num_embeds()
        )

    def _admit_item(
        self,
        request: "Request",
        input_id: int,
        num_computed_tokens: int,
        now: float,
    ) -> bool:
        """Check one encoding, starting a remote read if needed."""
        feature = request.mm_features[input_id]
        pos = feature.mm_position
        mm_hash = feature.identifier
        key = (request.request_id, mm_hash)
        if pos.offset + pos.length <= num_computed_tokens:
            self._deferred_since.pop(key, None)
            return True
        remote = self._remote_announcement(request.ec_transfer_params or {}, mm_hash)
        entry = self._cache.get(mm_hash)
        if entry is not None and entry.ready:
            self._deferred_since.pop(key, None)
            return True
        if (remote is not None or self._requires_remote) and self._has_runner_hit(
            request, input_id
        ):
            self._deferred_since.pop(key, None)
            return True
        if remote is None:
            if self._requires_remote:
                raise _RemoteUnavailable("no producer address was announced")
            return True
        since = self._deferred_since.setdefault(key, now)
        if now - since > _ADMIT_DEFER_TIMEOUT_S:
            raise _RemoteUnavailable(f"the remote wait exceeded {now - since:.0f}s")
        if mm_hash in self._in_flight or mm_hash in self._step_completed:
            return False
        try:
            peer = (remote["peer_host"], int(remote["peer_port"]))
        except (KeyError, TypeError, ValueError) as error:
            raise _RemoteUnavailable("the announced size was unusable") from error
        tombstone = (peer, mm_hash)
        if tombstone in self._tombstones:
            self._tombstones.remove(tombstone)
            raise _RemoteUnavailable("the remote read failed")
        if entry is not None:
            # A quarantined read or a pending local save still owns the blocks.
            return False
        shape, blocks = self._remote_load_spec(remote, pos.get_num_embeds())
        if blocks > self._region.num_blocks:
            raise _RemoteUnavailable("the encoding exceeds the CPU cache size")

        try:
            started = self._start_xfer(mm_hash, remote, blocks, shape)
        except Exception as error:
            logger.exception(
                "EC consumer: failed to start NIXL xfer mm_hash=%s", mm_hash
            )
            raise _RemoteUnavailable("the read could not be started") from error
        if started:
            self._in_flight.add(mm_hash)
            self._allocated(request, blocks)
        return False

    def _fail_or_fallback(
        self, request: "Request", feature: "MultiModalFeatureSpec", why: str
    ) -> bool:
        """Resolve an unavailable remote encoding and clear its wait budget."""
        mm_hash = feature.identifier
        self._deferred_since.pop((request.request_id, mm_hash), None)
        # Flash-Next consumer-only workers have no vision tower. A
        # metadata-only item carries nothing the encoder can run on either.
        if not self._requires_remote and self._metadata_resolver.has_encoder_input(
            feature
        ):
            request.ec_transfer_params = dict(request.ec_transfer_params or {})
            request.ec_transfer_params.pop(mm_hash, None)
            logger.warning(
                "EC consumer: request %s mm_hash=%s: %s; using local input",
                request.request_id,
                mm_hash,
                why,
            )
            return True
        self._unrecoverable.add(request.request_id)
        logger.error(
            "EC consumer: request %s needs remote encoding mm_hash=%s but %s. "
            "Local encoding is unavailable; failing the request.",
            request.request_id,
            mm_hash,
            why,
        )
        return False

    def take_unavailable_requests(self) -> set[str]:
        """Return and clear IDs of requests that cannot obtain their encodings."""
        if not self._unrecoverable:
            return set()
        failed = self._unrecoverable
        self._unrecoverable = set()
        return failed

    def _start_xfer(
        self,
        mm_hash: str,
        info: "dict[str, Any]",
        n_blocks: int,
        shape: tuple[int, int],
    ) -> bool:
        """Allocate a not-ready cache entry and start a NIXL READ into it.

        Returns True if the transfer was started. Returns False when the
        cache cannot accommodate the encoding; admission will retry it.
        """
        from vllm.distributed.ec_transfer.ec_connector.cpu.session import (
            ConsumerSession,
        )

        addr = (info["peer_host"], int(info["peer_port"]))
        entry = self._cache.alloc(mm_hash, n_blocks, shape)
        if entry is None:
            logger.debug(
                "EC consumer: cache full for mm_hash=%s (%d blocks); deferring",
                mm_hash,
                n_blocks,
            )
            return False
        indices = list(entry.block_ids)
        try:
            if addr not in self._sessions:
                zmq_conn = self._transport.connect(addr)
                assert self._compat_hash is not None
                self._sessions[addr] = ConsumerSession(
                    addr=addr,
                    zmq_conn=zmq_conn,
                    transport=self._transport,
                    data=self._data,
                    compat_hash=self._compat_hash,
                )
            deadline = time.monotonic() + self._ack_timeout_s
            self._sessions[addr].start_xfer(mm_hash, indices, deadline)
        except Exception:
            self._cache.discard(mm_hash)
            raise
        logger.debug(
            "EC consumer: starting NIXL xfer mm_hash=%s from %s:%d blocks=%d",
            mm_hash,
            addr[0],
            addr[1],
            n_blocks,
        )
        return True

    def _poll_step(self) -> None:
        now = time.monotonic()
        all_messages = self._transport.poll()
        for addr, session in self._sessions.items():
            session.poll(all_messages.get(addr, []), now)
        for addr in self._transport.poll_dead():
            self._on_peer_down(addr)
        for addr, session in self._sessions.items():
            self._process_session_results(addr, session)
        if self._orphaned_xfers:
            self._poll_orphaned_xfers(now)

    def _process_session_results(self, addr: "PeerAddr", session: Any) -> None:
        r = session.take_results()
        for mm_hash in r.completed:
            self._in_flight.discard(mm_hash)
            self._cache.mark_ready(mm_hash)
            self._step_completed.add(mm_hash)
            logger.debug("EC consumer: NIXL xfer complete mm_hash=%s", mm_hash)
        for mm_hash in r.tombstoned:
            self._in_flight.discard(mm_hash)
            self._cache.discard(mm_hash)
            self._tombstones.add((addr, mm_hash))
            logger.debug("EC consumer: NIXL xfer failed mm_hash=%s", mm_hash)
        for mm_hash in r.quarantined:
            # DMA may still be writing — keep the blocks reserved.
            self._in_flight.discard(mm_hash)
            self._tombstones.add((addr, mm_hash))
            logger.debug(
                "EC consumer: NIXL xfer mm_hash=%s quarantined; DMA still running",
                mm_hash,
            )
        for mm_hash in r.retryable:
            # Release this attempt's blocks, retaining the request wait budget.
            self._in_flight.discard(mm_hash)
            self._cache.discard(mm_hash)
            logger.debug(
                "EC consumer: NIXL xfer mm_hash=%s retryable; will re-request",
                mm_hash,
            )
        for mm_hash, _block_indices in r.settled:
            self._cache.discard(mm_hash)
            logger.debug(
                "EC consumer: quarantined NIXL xfer mm_hash=%s settled", mm_hash
            )

    def _on_peer_down(self, addr: Any) -> None:
        session = self._sessions.pop(addr, None)
        if session is None:
            return
        session.on_peer_down()
        self._process_session_results(addr, session)
        self._orphaned_xfers.extend(session.take_quarantined())
        session.close()
        logger.info("EC consumer: producer peer down addr=%s", addr)

    def _poll_orphaned_xfers(self, now: float) -> None:
        from vllm.distributed.ec_transfer.ec_connector.cpu.session import XferState

        pending = []
        for xfer in self._orphaned_xfers:
            if xfer.poll(now) == XferState.SETTLED:
                self._cache.discard(xfer.mm_hash)
                logger.debug(
                    "EC consumer: orphaned NIXL xfer mm_hash=%s settled", xfer.mm_hash
                )
            else:
                pending.append(xfer)
        self._orphaned_xfers = pending

    def _promote_completed_reads(self) -> None:
        """Drain the just-completed set built during ``_poll_step``.

        Reads are marked ready in ``_process_session_results``, so a deferred
        request is re-admitted by ``ensure_cache_available`` and loaded through
        the same local path as a natively cached entry
        (``update_state_after_alloc`` -> ``_pending_loads``). No explicit
        pin/load bookkeeping is needed here beyond clearing the set.
        """
        self._step_completed.clear()

    def _num_blocks(self, shape: tuple[int, ...]) -> int:
        size_bytes = shape[0] * shape[1] * self._dtype.itemsize
        block_size = self._region.block_size_bytes
        return (size_bytes + block_size - 1) // block_size

    @staticmethod
    def _embeds_width(feature: "MultiModalFeatureSpec") -> int | None:
        """Width of a precomputed embedding (``--enable-mm-embeds``) the
        feature carries: the model passes it through as the encoder output."""
        elem = feature.data.get(f"{feature.modality}_embeds") if feature.data else None
        if elem is None or not isinstance(elem.data, torch.Tensor):
            return None
        return int(elem.data.shape[-1])

    def _caches(self, feature: "MultiModalFeatureSpec") -> bool:
        """Whether this producer caches ``feature``'s output: a modality it
        measured at startup, or a precomputed embedding. A modality with a
        limit of 0 is not measured; its embedding inputs carry their width."""
        assert self._vllm_config.ec_transfer_config is not None
        widths = self._vllm_config.ec_transfer_config.mm_encoder_output_widths
        return feature.modality in widths or self._embeds_width(feature) is not None

    def _producer_shape(self, feature: "MultiModalFeatureSpec") -> tuple[int, int]:
        assert self._vllm_config.ec_transfer_config is not None
        widths = self._vllm_config.ec_transfer_config.mm_encoder_output_widths
        width = None if feature.modality in widths else self._embeds_width(feature)
        return (
            feature.mm_position.get_num_embeds(),
            width or get_encoder_output_width(self._vllm_config, feature.modality),
        )

    def _remote_load_spec(
        self, remote: dict[str, Any], num_embeds: int
    ) -> tuple[tuple[int, int], int]:
        try:
            size = int(remote["size_bytes"])
            shape = tuple(int(dim) for dim in remote["shape"])
        except (KeyError, TypeError, ValueError) as error:
            raise _RemoteUnavailable(
                "the announced size or shape was unusable"
            ) from error
        # The width comes from the producer; the local placeholder fixes the rows.
        if len(shape) != 2 or shape[0] != num_embeds:
            raise _RemoteUnavailable(
                f"the announced shape {shape} needs {num_embeds} rows"
            )
        blocks = self._num_blocks(shape)
        if size != blocks * self._region.block_size_bytes:
            raise _RemoteUnavailable(
                f"the announced size {size} disagrees with {shape}"
            )
        return (shape[0], shape[1]), blocks

    def _prepare_save(
        self,
        feature: "MultiModalFeatureSpec",
        saves: dict[str, list[int]] | None = None,
    ) -> int:
        """Allocate CPU blocks for an output not in the CPU cache, to be saved
        by the main runner's step, or by a prefill lane job (``saves``).
        Returns the number of blocks allocated."""
        mm_hash = feature.identifier
        if (
            self._is_producer
            and self._caches(feature)
            and self._cache.get(mm_hash) is None
        ):
            shape = self._producer_shape(feature)
            entry = self._cache.alloc(mm_hash, self._num_blocks(shape), shape)
            if entry is not None:
                if saves is None:
                    saves = self._pending_saves
                saves[mm_hash] = list(entry.block_ids)
                return len(entry.block_ids)
        return 0

    def update_state_after_alloc(self, request: "Request", index: int) -> None:
        feature = request.mm_features[index]
        self._allocated(request, self._prepare_save(feature))
        mm_hash = feature.identifier
        # An entry evicted and allocated again in one scheduling pass is never
        # freed on the worker, which still holds the load.
        if (
            self._is_consumer
            and mm_hash not in self._pending_loads
            and mm_hash not in self._resident
        ):
            entry = self._cache.get(mm_hash)
            if entry is not None and entry.ready:
                assert entry.shape is not None
                self._cache.pin(mm_hash)
                transfer_id = self._next_transfer_id
                self._next_transfer_id += 1
                self._pending_loads[mm_hash] = (
                    transfer_id,
                    list(entry.block_ids),
                    entry.shape,
                )
                self._resident[mm_hash] = transfer_id

    def build_lane_meta(
        self,
        request: "Request",
        start: int,
        end: int,
        handover: tuple[int, ...] = (),
    ) -> ECCPUConnectorMetadata | None:
        """Loads and saves for a prefill lane job, which has an encoder cache
        of its own: each output in the CPU cache is pinned under a transfer id
        of its own, apart from the loads the main runner's cache holds. The
        lane releases each once it has passed it, also when host resident, so
        the acknowledgements are expected from dispatch on. A producer gets
        CPU blocks for the outputs the job encodes (_prepare_save), which the
        lane saves before it lets go of them."""
        loads: dict[str, tuple[int, list[int], tuple[int, int]]] = {}
        saves: dict[str, list[int]] = {}
        misses: list[MultiModalFeatureSpec] = []
        seen: set[str] = set()
        for i, feature in enumerate(request.mm_features):
            pos = feature.mm_position
            mm_hash = feature.identifier
            if mm_hash in seen or not (
                i in handover
                or start < end
                and pos.offset <= end
                and pos.offset + pos.length > start
            ):
                continue
            seen.add(mm_hash)
            entry = self._cache.get(mm_hash)
            if self._is_consumer and entry is not None and entry.ready:
                assert entry.shape is not None
                self._cache.pin(mm_hash)
                transfer_id = self._next_transfer_id
                self._next_transfer_id += 1
                loads[mm_hash] = (transfer_id, list(entry.block_ids), entry.shape)
                self._load_acks[transfer_id] = (mm_hash, self._expected_load_reports)
            elif i in handover or pos.offset < end:
                # Not the one at the end, which only a drafter reads.
                misses.append(feature)
        # Pin all loads first, as the main path does: an allocation may
        # evict a ready entry not yet pinned.
        for feature in misses:
            self._allocated(request, self._prepare_save(feature, saves))
        if not loads and not saves:
            return None
        return ECCPUConnectorMetadata(loads=loads, saves=saves)

    def _release(self, mm_hash: str) -> None:
        transfer_id = self._resident.pop(mm_hash)
        self._load_acks[transfer_id] = (mm_hash, self._expected_load_reports)
        self._pending_releases.append(transfer_id)

    def reset_encoder_cache(self) -> None:
        """The GPU encoder cache dropped every entry without freeing them."""
        for mm_hash in list(self._resident):
            self._release(mm_hash)

    def _prepare_republishes(self, scheduler_output: "SchedulerOutput") -> None:
        freed_hashes = set(scheduler_output.free_encoder_mm_hashes)
        for request, candidates in self._republish_candidates.items():
            num_tokens = scheduler_output.num_scheduled_tokens.get(request.request_id)
            if not num_tokens:
                continue
            # The scheduler advances the token cursor after building metadata.
            start = request.num_computed_tokens
            end = start + num_tokens
            for i in candidates:
                feature = request.mm_features[i]
                if feature.identifier in freed_hashes:
                    continue
                pos = feature.mm_position
                first = max(0, start - pos.offset)
                last = min(pos.length, end - pos.offset)
                if first >= last:
                    continue
                embed_start, embed_end = pos.get_embeds_indices_in_range(first, last)
                if embed_start < embed_end:
                    self._prepare_save(feature)

    def build_connector_meta(
        self, scheduler_output: "SchedulerOutput"
    ) -> ECCPUConnectorMetadata:
        meta = ECCPUConnectorMetadata()
        self._reserved.clear()
        self._admit_blocked = False
        if self._is_producer:
            # CPU loads are already pinned, so republishing cannot evict them.
            if self._republish_candidates:
                self._prepare_republishes(scheduler_output)
                self._republish_candidates.clear()
            if self._nixl_enabled and self._producer_session is not None:
                self._producer_session.poll_step()
            meta.saves = self._pending_saves
            self._pending_saves = {}
        if self._is_consumer:
            if self._nixl_enabled:
                # Without another admission, held READs still need polling.
                if self._first_in_batch and self._has_transfers():
                    self._poll_step()
                self._promote_completed_reads()
            meta.loads = self._pending_loads
            self._pending_loads = {}
            for mm_hash in scheduler_output.free_encoder_mm_hashes:
                if mm_hash in self._resident:
                    self._release(mm_hash)
            meta.releases = self._pending_releases
            self._pending_releases = []
        if self._nixl_enabled:
            self._first_in_batch = True
        return meta

    def update_connector_output(self, connector_output: "ECConnectorOutput") -> None:
        """Apply the worker's memcpy-completion report to the cache.

        Completed saves become safe to mark ready. A load is unpinned once
        every participating rank has reported its transfer id; reports for a
        transfer that has already been released, or for one this scheduler
        never dispatched, are ignored.
        """
        meta = connector_output.ec_connector_worker_meta
        if not isinstance(meta, ECCPUWorkerMetadata):
            return
        for mm_hash in meta.completed_saves:
            entry = self._cache.get(mm_hash)
            if entry is None:
                logger.debug(
                    "EC producer: worker reported completed save for unknown "
                    "mm_hash=%s (already discarded/evicted?)",
                    mm_hash,
                )
            elif not entry.ready:
                self._cache.mark_ready(mm_hash)
                logger.debug("EC producer: mm_hash=%s marked ready", mm_hash)
        for transfer_id in meta.completed_loads:
            pending = self._load_acks.get(transfer_id)
            if pending is None:
                continue
            mm_hash, outstanding = pending
            if outstanding > 1:
                self._load_acks[transfer_id] = (mm_hash, outstanding - 1)
                continue
            # Drop the entry before unpinning so a replayed report is treated
            # as stale rather than releasing the pin a second time.
            del self._load_acks[transfer_id]
            self._cache.unpin(mm_hash)
            logger.debug("EC consumer: mm_hash=%s unpinned after load", mm_hash)

    def _has_transfers(self) -> bool:
        # Loads the GPU encoder cache holds stay pinned while idle.
        return self._cache.num_held_entries() > len(self._resident)

    def has_pending_push_work(self) -> bool:
        return bool(self._load_acks) or self._has_transfers()

    def has_pending_pause_work(self) -> bool:
        """Unlike has_pending_push_work, exclude pins held until resume.

        Only a pause freezes running requests while checking for idle.
        Count each ready entry once, even when resident and pinned by
        several requests. Saves are not ready, and loads have separate acks.
        """
        if self._nixl_enabled or not self._request_pins:
            return self.has_pending_push_work()
        held = set(self._resident).union(*self._request_pins.values())
        return bool(self._load_acks) or self._cache.num_held_entries() > len(held)

    def needs_idle_poll(self) -> bool:
        # Only an engine tick drains new requests from remote consumers.
        return self._nixl_enabled and self._is_producer

    def request_finished(
        self, request: "Request"
    ) -> tuple[bool, "dict[str, Any] | None"]:
        for feature in request.mm_features:
            self._deferred_since.pop((request.request_id, feature.identifier), None)
        for mm_hash in self._request_pins.pop(request.request_id, ()):
            self._cache.unpin(mm_hash)
        if not (self._nixl_enabled and self._is_producer):
            return False, None
        if not request.mm_features:
            return False, None

        items = collect_ec_item_metadata(request.mm_features, self._metadata_resolver)

        for feature in request.mm_features:
            mm_hash = feature.identifier
            entry = self._cache.get(mm_hash)
            if entry is None:
                # Never saved, or evicted since. Publishing placeholder
                # metadata without an address invites an orchestrator to
                # rewrite the media into a reference to an encoding no
                # consumer can fetch, leaving the decoder nothing to embed.
                # Publish neither, so the media stays on the request.
                items[mm_hash]["metadata"] = {}
                logger.debug(
                    "EC producer: mm_hash=%s absent at request_finished; "
                    "announcing no metadata so the media is not rewritten away",
                    mm_hash,
                )
                continue
            # Announce even if the save's GPU->mmap copy hasn't been
            # confirmed complete yet: a not-ready entry can't be evicted, so
            # it will still be here by the time a consumer's XferReq arrives.
            # A read arriving before the save lands is NACKed NACK_NOT_READY,
            # which the consumer retries on a later step rather than treating
            # as a miss.
            assert entry.shape is not None
            size_bytes = len(entry.block_ids) * self._region.block_size_bytes
            items[mm_hash].update(
                peer_host=self._peer_host,
                peer_port=self._peer_port,
                size_bytes=size_bytes,
                shape=list(entry.shape),
            )
        logger.debug(
            "EC producer: announcing NIXL-readable encodings req_id=%s items=%s",
            request.request_id,
            items,
        )
        return False, items

    def shutdown(self) -> None:
        self._pending_saves.clear()
        self._republish_candidates.clear()
        self._pending_loads.clear()
        self._load_acks.clear()
        self._resident.clear()
        self._pending_releases.clear()
        self._request_pins.clear()
        self._deferred_since.clear()

        self._is_producer = False
        self._is_consumer = False

        if self._nixl_enabled:
            self._teardown_nixl()

        try:
            self._region.cleanup(keep_mapping=self._region_in_use)
        except Exception:
            logger.debug("ec: region cleanup failed", exc_info=True)

    def _teardown_nixl(self) -> None:
        """Close the control sockets and release the NIXL agent.

        Guards each step and clears what it releases, so it is safe on a
        scheduler whose NIXL setup failed part-way and safe to call twice.
        The shared region is not touched — shutdown() owns that.
        """
        if self._producer_session is not None:
            try:
                self._producer_session.close()
            except Exception:
                logger.debug("ec: producer session close failed", exc_info=True)
            self._producer_session = None

        for session in list(self._sessions.values()):
            try:
                session.close()
            except Exception:
                logger.debug("ec: consumer session close failed", exc_info=True)
        self._sessions.clear()

        for xfer in self._orphaned_xfers:
            try:
                xfer.release()
            except Exception:
                logger.debug("ec: orphaned xfer release failed", exc_info=True)
        self._orphaned_xfers.clear()

        if self._transport is not None:
            try:
                self._transport.close()
            except Exception:
                logger.debug("ec: client transport close failed", exc_info=True)
            self._transport = None

        if self._data is not None:
            try:
                self._data.deregister()
            except Exception:
                logger.debug("ec: deregister failed", exc_info=True)
            # A transfer it could not cancel may still write into the region;
            # the transport keeps itself alive, shutdown() keeps the mapping.
            try:
                self._region_in_use = self._data.region_in_use()
            except Exception:
                logger.debug("ec: region_in_use check failed", exc_info=True)
            self._data = None
