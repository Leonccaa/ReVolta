# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ECCPUConnector — CPU encoder-cache offloading.

A role-routed shell: one instance per process. The scheduler delegate owns the
mmap region and offload bookkeeping; the worker delegate owns the mmap view and
GPU copy plumbing. An ec_both instance reuses encoder outputs it has already
offloaded to CPU instead of recomputing them.
"""

import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch

from vllm.distributed.ec_transfer.ec_connector.base import (
    ECConnectorBase,
    ECConnectorRole,
    ECConnectorWorkerMetadata,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.common import (
    ECCPUConnectorMetadata,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import ECConnectorOutput
    from vllm.v1.request import Request

logger = init_logger(__name__)


class ECCPUConnector(ECConnectorBase):
    """EC connector that offloads encoder cache to a shared CPU mmap region."""

    def __init__(self, vllm_config: "VllmConfig", role: ECConnectorRole) -> None:
        super().__init__(vllm_config=vllm_config, role=role)

        if not vllm_config.use_v2_model_runner:
            raise ValueError(
                "ECCPUConnector requires the V2 model runner. "
                "Set VLLM_USE_V2_MODEL_RUNNER=1."
            )

        self.connector_worker = None
        self.connector_scheduler = None
        # The worker's streams, events and in-flight copies are shared by the
        # main runner and the prefill lane's thread.
        self._worker_lock = threading.Lock()

        if role == ECConnectorRole.WORKER:
            self.connector_worker = self._make_worker(vllm_config)
        elif role == ECConnectorRole.SCHEDULER:
            self.connector_scheduler = self._make_scheduler(vllm_config)
        else:
            raise ValueError(f"Unknown ECConnectorRole: {role}")

    # Construction seams.
    def _make_worker(self, vllm_config: "VllmConfig"):
        # Deferred import: the worker module touches torch/CUDA at import time
        # via the region, so keep that cost off the scheduler path.
        from vllm.distributed.ec_transfer.ec_connector.cpu.worker import (
            ECCPUWorker,
        )

        return ECCPUWorker(vllm_config)

    def _make_scheduler(self, vllm_config: "VllmConfig"):
        from vllm.distributed.ec_transfer.ec_connector.cpu.scheduler import (
            ECCPUScheduler,
        )

        return ECCPUScheduler(vllm_config)

    # Worker-side forwarders.
    def start_save_caches(
        self, encoder_cache: dict[str, torch.Tensor], **kwargs: Any
    ) -> None:
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, ECCPUConnectorMetadata)
        for mm_hash in metadata.saves:
            if mm_hash in encoder_cache:
                self.save_caches(encoder_cache, mm_hash)

    def start_load_caches(
        self, encoder_cache: dict[str, torch.Tensor], **kwargs
    ) -> None:
        assert self.connector_worker is not None
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, ECCPUConnectorMetadata)
        with self._worker_lock:
            self.connector_worker.start_load_caches(
                encoder_cache, connector_metadata=metadata
            )

    def load_for_lane(
        self, encoder_cache: dict[str, torch.Tensor], metadata: ECCPUConnectorMetadata
    ) -> None:
        """The prefill lane's loads and releases (build_lane_meta), from its
        own thread, beside the metadata the main runner has bound."""
        assert self.connector_worker is not None
        with self._worker_lock:
            self.connector_worker.start_load_caches(
                encoder_cache, connector_metadata=metadata
            )

    def save_for_lane(
        self,
        encoder_cache: dict[str, torch.Tensor],
        mm_hashes: list[str],
        metadata: ECCPUConnectorMetadata,
        record_stream: bool = True,
    ) -> torch.Event | None:
        """The prefill lane's saves (build_lane_meta); see
        ECCPUWorker.save_batch."""
        assert self.connector_worker is not None
        with self._worker_lock:
            return self.connector_worker.save_batch(
                encoder_cache, mm_hashes, metadata, record_stream
            )

    def save_caches(
        self, encoder_cache: dict[str, torch.Tensor], mm_hash: str, **kwargs
    ) -> None:
        assert self.connector_worker is not None
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, ECCPUConnectorMetadata)
        with self._worker_lock:
            self.connector_worker.save_caches(
                encoder_cache, mm_hash, connector_metadata=metadata
            )

    # Scheduler-side forwarders.
    def bind_encoder_cache_query(
        self, query: Callable[["Request", int], int | None]
    ) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.bind_encoder_cache_query(query)

    def has_cache_item(self, identifier: str) -> bool:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.has_cache_item(identifier)

    def ensure_cache_available(
        self, request: "Request", num_computed_tokens: int
    ) -> bool:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.ensure_cache_available(
            request, num_computed_tokens
        )

    def can_admit(self, request: "Request", num_computed_tokens: int) -> bool:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.can_admit(request, num_computed_tokens)

    def lookup(self, identifier: str) -> Any | None:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.lookup(identifier)

    def pin_request(self, request: "Request", num_computed_tokens: int) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.pin_request(request, num_computed_tokens)

    def unpin_request(self, request: "Request", num_computed_tokens: int) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.unpin_request(request, num_computed_tokens)

    def take_unavailable_requests(self) -> set[str]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.take_unavailable_requests()

    def requires_encoder_cache_readmission(
        self, request: "Request", input_id: int
    ) -> bool:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.requires_encoder_cache_readmission(
            request, input_id
        )

    def update_state_after_alloc(self, request: "Request", index: int) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.update_state_after_alloc(request, index)

    def build_lane_meta(
        self,
        request: "Request",
        start: int,
        end: int,
        handover: tuple[int, ...] = (),
    ) -> ECCPUConnectorMetadata | None:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.build_lane_meta(request, start, end, handover)

    def reset_encoder_cache(self) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.reset_encoder_cache()

    def build_connector_meta(
        self, scheduler_output: "SchedulerOutput"
    ) -> ECCPUConnectorMetadata:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.build_connector_meta(scheduler_output)

    def request_finished(
        self, request: "Request"
    ) -> tuple[bool, "dict[str, Any] | None"]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request)

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        if self.connector_worker is not None:
            with self._worker_lock:
                self.connector_worker.flush_saves()
        return None, None

    def build_connector_worker_meta(self) -> ECConnectorWorkerMetadata | None:
        if self.connector_worker is not None:
            with self._worker_lock:
                return self.connector_worker.build_connector_worker_meta()
        return None

    def update_connector_output(self, connector_output: "ECConnectorOutput") -> None:
        if self.connector_scheduler is not None:
            self.connector_scheduler.update_connector_output(connector_output)

    def has_pending_push_work(self) -> bool:
        if self.connector_scheduler is not None:
            return self.connector_scheduler.has_pending_push_work()
        return False

    def has_pending_pause_work(self) -> bool:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.has_pending_pause_work()

    def needs_idle_poll(self) -> bool:
        if self.connector_scheduler is not None:
            return self.connector_scheduler.needs_idle_poll()
        return False

    # Shared.
    def shutdown(self) -> None:
        if self.connector_scheduler is not None:
            self.connector_scheduler.shutdown()
        if self.connector_worker is not None:
            self.connector_worker.shutdown()
