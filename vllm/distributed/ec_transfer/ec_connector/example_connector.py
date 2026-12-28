# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import hashlib
import os
from collections.abc import Callable
from dataclasses import dataclass
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

import safetensors

from vllm.config import VllmConfig
from vllm.distributed.ec_transfer.ec_connector.base import (
    ECConnectorBase,
    ECConnectorMetadata,
    ECConnectorRole,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.protocol import (
    EC_CONNECTOR_VERSION,
    compute_ec_compatibility_hash,
)
from vllm.distributed.ec_transfer.ec_connector.utils import (
    PlaceholderMetadataResolver,
    collect_ec_item_metadata,
    consumer_cannot_encode_locally,
)
from vllm.logger import init_logger
from vllm.v1.core.sched.output import SchedulerOutput

if TYPE_CHECKING:
    import torch

    from vllm.v1.request import Request

logger = init_logger(__name__)


@dataclass
class MMMeta:
    mm_hash: str
    num_token: int

    @staticmethod
    def make_meta(mm_hash, num_token) -> "MMMeta":
        return MMMeta(mm_hash=mm_hash, num_token=num_token)


@dataclass
class ECExampleConnectorMetadata(ECConnectorMetadata):
    mm_datas: list[MMMeta]
    # A prefill lane job's outputs to save once encoded (build_lane_meta).
    saves: list[str]

    def __init__(self):
        self.mm_datas = []
        self.saves = []

    def add_mm_data(self, mm_data: MMMeta):
        self.mm_datas.append(mm_data)


class ECExampleConnector(ECConnectorBase):
    # NOTE: This is Simple debug implementation of the EC connector.
    # It save / load the EC cache to / from the disk.

    def __init__(self, vllm_config: "VllmConfig", role: ECConnectorRole):
        super().__init__(vllm_config=vllm_config, role=role)
        # req_id -> index
        self._mm_datas_need_loads: dict[str, int] = {}
        self._unavailable: set[str] = set()
        self._encoder_cache_query: Callable[[Request, int], int | None] | None = None
        self._requires_remote = consumer_cannot_encode_locally(vllm_config)
        self._metadata_resolver = PlaceholderMetadataResolver(vllm_config.model_config)
        self._compat_hash = compute_ec_compatibility_hash(
            EC_CONNECTOR_VERSION,
            str(vllm_config.model_config.model),
            str(vllm_config.model_config.dtype),
            0,  # Shared files have no CPU cache block size.
        )
        transfer_config = vllm_config.ec_transfer_config
        if transfer_config is not None:
            self._storage_path = transfer_config.get_from_extra_config(
                "shared_storage_path", "/tmp"
            )
            logger.debug(transfer_config)
            logger.debug("Shared storage path is %s", self._storage_path)
        else:
            raise ValueError("ec_transfer_config must be set for ECConnectorBase")

    def start_load_caches(self, encoder_cache, **kwargs) -> None:
        """
        Start loading the cache from the connector into vLLM's encoder cache.

        This method loads the encoder cache based on metadata provided by the scheduler.
        It is called before `_gather_mm_embeddings` for the EC Connector. For EC,
        the `encoder_cache` and `mm_hash` are stored in `kwargs`.

        Args:
            encoder_cache (dict[str, torch.Tensor]): A dictionary mapping multimodal
                data hashes (`mm_hash`) to encoder cache tensors.
            kwargs (dict): Additional keyword arguments for the connector.
        """
        # Get the metadata
        metadata: ECConnectorMetadata = self._get_connector_metadata()
        assert isinstance(metadata, ECExampleConnectorMetadata)
        assert encoder_cache is not None
        if metadata is None:
            logger.warning(
                "In connector.start_load_caches, but the connector metadata is None"
            )
            return
        self.load_for_lane(encoder_cache, metadata)

    def load_for_lane(
        self,
        encoder_cache: dict[str, "torch.Tensor"],
        metadata: ECExampleConnectorMetadata,
    ) -> None:
        """Load the outputs in ``metadata`` into ``encoder_cache``: the main
        runner's step (start_load_caches), and the prefill lane's loads
        (build_lane_meta), from its own thread, into its own encoder cache,
        beside the metadata the main runner has bound. The files stay in the
        directory: nothing to release."""
        from vllm.platforms import current_platform

        # A bare "cuda" makes safetensors load onto cuda:0. Pin the load to the
        # selected device so tensor-parallel workers load the cache locally.
        device = current_platform.device_type
        if current_platform.is_cuda_alike():
            device = f"{device}:{current_platform.current_device()}"
        # Load the EC for each mm data
        for mm_data in metadata.mm_datas:
            if mm_data.mm_hash in encoder_cache:
                continue
            filename = self._generate_filename_debug(mm_data.mm_hash)
            ec_cache = safetensors.torch.load_file(filename, device=device)["ec_cache"]
            encoder_cache[mm_data.mm_hash] = ec_cache
            logger.debug("Success load encoder cache for hash %s", mm_data.mm_hash)

    def save_for_lane(
        self,
        encoder_cache: dict[str, "torch.Tensor"],
        mm_hashes: list[str],
        metadata: ECExampleConnectorMetadata,
        record_stream: bool = True,
    ) -> None:
        """Save the prefill lane's outputs (build_lane_meta's saves), from
        its own thread and its own encoder cache, as save_caches does the
        main runner's. The save is done when this returns, so
        ``record_stream`` has nothing to do here."""
        for mm_hash in mm_hashes:
            self.save_caches(encoder_cache, mm_hash)

    def save_caches(self, encoder_cache, mm_hash, **kwargs) -> None:
        """
        Save the encoder cache to the connector.

        This method saves the encoder cache from the worker's local storage
        to shared storage or another external connector.

        Args:
            encoder_cache (dict[str, torch.Tensor]): A dictionary mapping multimodal
                data hashes (`mm_hash`) to encoder cache tensors.
            mm_hash (str): The hash of the multimodal data whose cache is being saved.
            kwargs (dict): Additional keyword arguments for the connector.
        """
        # Return if it is PD Instance
        if not self.is_producer:
            return
        filename = self._generate_filename_debug(mm_hash)
        ec_cache = encoder_cache[mm_hash]
        tensors = {"ec_cache": ec_cache.detach().cpu()}
        with TemporaryDirectory(dir=os.path.dirname(filename)) as tmp_dir:
            temporary = os.path.join(tmp_dir, os.path.basename(filename))
            safetensors.torch.save_file(
                tensors, temporary, metadata={"compatibility_hash": self._compat_hash}
            )
            os.replace(temporary, filename)
        logger.debug("Save cache successful for mm_hash %s", mm_hash)

    def has_cache_item(
        self,
        identifier: str,
    ) -> bool:
        """
        Check if cache exist externally for the media

        Args:
            identifier (str): the identifier of the media.

        Returns:
            Bool indicate that media exists in cache or not
        """
        filename = self._generate_filename_debug(identifier)
        if not os.path.exists(filename):
            return False
        with safetensors.safe_open(filename, framework="pt", device="cpu") as f:
            metadata = f.metadata() or {}
        stored_hash = metadata.get("compatibility_hash")
        if stored_hash != self._compat_hash:
            logger.error(
                "EC cache compatibility mismatch: producer hash=%s, consumer "
                "hash=%s (fingerprints use EC protocol version, model and dtype)",
                stored_hash,
                self._compat_hash,
            )
            return False
        return True

    def bind_encoder_cache_query(
        self, query: Callable[["Request", int], int | None]
    ) -> None:
        self._encoder_cache_query = query

    def requires_encoder_cache_readmission(
        self, request: "Request", input_id: int
    ) -> bool:
        return self._requires_remote and not self.has_cache_item(
            request.mm_features[input_id].identifier
        )

    def ensure_cache_available(
        self, request: "Request", num_computed_tokens: int
    ) -> bool:
        if not self._requires_remote:
            return True
        for i, feature in enumerate(request.mm_features):
            pos = feature.mm_position
            if pos.offset + pos.length <= num_computed_tokens:
                continue
            if (
                self._encoder_cache_query is not None
                and self._encoder_cache_query(request, i) == pos.get_num_embeds()
            ):
                continue
            if not self.has_cache_item(feature.identifier):
                logger.error(
                    "EC consumer: request %s needs encoding %s, but it is "
                    "unavailable and local encoding is disabled; failing request",
                    request.request_id,
                    feature.identifier,
                )
                self._unavailable.add(request.request_id)
                return False
            # The media hash leaves out server-side processing defaults, so a
            # producer started with other image or video sizes can publish an
            # encoding of the same hash with a different number of rows.
            rows = self._cached_rows(feature.identifier)
            if rows != pos.get_num_embeds():
                logger.error(
                    "EC consumer: request %s encoding %s has %s rows but the "
                    "prompt holds %d; check that both instances use the same "
                    "multimodal processing arguments; failing request",
                    request.request_id,
                    feature.identifier,
                    rows,
                    pos.get_num_embeds(),
                )
                self._unavailable.add(request.request_id)
                return False
        return True

    def _cached_rows(self, identifier: str) -> int | None:
        filename = self._generate_filename_debug(identifier)
        with safetensors.safe_open(filename, framework="pt", device="cpu") as f:
            shape = f.get_slice("ec_cache").get_shape()
        return int(shape[0]) if shape else None

    def take_unavailable_requests(self) -> set[str]:
        unavailable = self._unavailable
        self._unavailable = set()
        return unavailable

    def update_state_after_alloc(
        self,
        request: "Request",
        index: int,
    ) -> None:
        """
        Update ECConnector state after encoder cache allocation.
        """
        mm_hash = request.mm_features[index].identifier
        # Only load cache if it is consumer and cache exists
        if not self.is_consumer or not self.has_cache_item(mm_hash):
            return
        num_encoder_token = request.get_num_encoder_embeds(index)
        self._mm_datas_need_loads[mm_hash] = num_encoder_token

    def build_lane_meta(
        self,
        request: "Request",
        start: int,
        end: int,
        handover: tuple[int, ...] = (),
    ) -> ECExampleConnectorMetadata | None:
        """Loads for a prefill lane job: the outputs in the shared directory
        that the job reaches, each once. The one at its end is listed too;
        the lane reads it only when its drafter reads that token's input. A
        producer saves the outputs the job encodes."""
        meta = ECExampleConnectorMetadata()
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
            if self.is_consumer and self.has_cache_item(mm_hash):
                num_embeds = request.get_num_encoder_embeds(i)
                meta.add_mm_data(MMMeta.make_meta(mm_hash, num_embeds))
            elif self.is_producer and (i in handover or pos.offset < end):
                # Not the one at the end, which only a drafter reads.
                meta.saves.append(mm_hash)
        return meta if meta.mm_datas or meta.saves else None

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> ECConnectorMetadata:
        """Build the connector metadata for this step.

        This function should NOT modify any fields in the scheduler_output.
        Also, calling this function will reset the state of the connector.
        This only build for load mm_data only
        Args:
            scheduler_output (SchedulerOutput): the scheduler output object.
        """
        meta = ECExampleConnectorMetadata()
        for mm_hash, num_encoder_token in self._mm_datas_need_loads.items():
            meta.add_mm_data(MMMeta.make_meta(mm_hash, num_encoder_token))
        self._mm_datas_need_loads.clear()
        return meta

    def request_finished(
        self,
        request: "Request",
    ) -> tuple[bool, dict[str, Any] | None]:
        """Report each item's cache key and grid so a consumer can skip the
        image transform.

        A consumer only needs the grid to size the prompt's placeholder range;
        the embedding itself arrives through this connector. Reporting the grid
        the producer actually computed keeps the two sides in agreement without
        the caller re-deriving it from the raw media.
        """
        if not self.is_producer:
            return False, None

        items = collect_ec_item_metadata(request.mm_features, self._metadata_resolver)
        if not items:
            return False, None
        return False, items

    # ==============================
    # Helper functions
    # ==============================

    def _generate_foldername_debug(
        self,
        mm_hash: str,
        create_folder: bool = True,  # <- now defaults to True
    ) -> str:
        """
        Return the folder in which the cache for this mm_hash lives.
        If `create_folder` is True (default) the directory is created
        recursively the first time it is needed.
        """
        # Instances with different compatibility fingerprints (version, model,
        # dtype) never share a file: a newer producer cannot replace an entry
        # between the scheduler's fingerprint check and the worker's read.
        # Caller UUIDs can be URLs. Keep the wire key opaque and avoid
        # collapsing distinct keys such as a/b and a//b on the filesystem.
        if "/" in mm_hash or mm_hash in ("", ".", "..") or "\0" in mm_hash:
            digest = hashlib.sha256(mm_hash.encode()).hexdigest()
            mm_hash = os.path.join("keys", digest)
        foldername = os.path.join(self._storage_path, self._compat_hash, mm_hash)
        if create_folder:
            os.makedirs(foldername, exist_ok=True)
        return foldername

    def _generate_filename_debug(self, mm_hash: str) -> str:
        """
        Return the full path of the safetensors file for this mm_hash.
        Ensures the parent directory exists because
        `_generate_foldername_debug` is called with its default
        (`create_folder=True`).
        """
        foldername = self._generate_foldername_debug(mm_hash)  # <- folder auto-created
        return os.path.join(foldername, "encoder_cache.safetensors")
