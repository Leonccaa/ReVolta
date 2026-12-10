# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass

import numpy as np
import torch

from vllm.config import VllmConfig
from vllm.multimodal.inputs import MultiModalFeatureSpec


def uses_host_encoder_cache(vllm_config: VllmConfig) -> bool:
    """An ECCPUConnector consumer, ec_both included, keeps loaded encoder
    outputs in the pinned host region and copies only each step's rows to the
    GPU. The blocks stay pinned until the GPU encoder cache frees the entry.
    Outputs an ec_both instance encodes itself stay on the GPU."""
    ec_config = vllm_config.ec_transfer_config
    return (
        ec_config is not None
        and ec_config.is_ec_consumer
        and ec_config.ec_connector == "ECCPUConnector"
    )


@dataclass
class HostEncoderOutput:
    """An encoder output held in host blocks rather than on the GPU.

    The blocks are split into runs that are contiguous in the region. Run
    `i` holds the output's flat bytes `[run_starts[i], run_ends[i])` at host
    address `run_addrs[i]`.
    """

    shape: tuple[int, int]
    dtype: torch.dtype
    run_starts: np.ndarray
    run_ends: np.ndarray
    run_addrs: np.ndarray

    def row_copies(
        self, start: int, end: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(host addresses, offsets, sizes)` covering rows
        `[start, end)`, with offsets relative to the first copied byte."""
        row_bytes = self.shape[1] * self.dtype.itemsize
        lo, hi = start * row_bytes, end * row_bytes
        first = np.searchsorted(self.run_ends, lo, side="right")
        last = np.searchsorted(self.run_starts, hi, side="left")
        starts = np.maximum(self.run_starts[first:last], lo)
        ends = np.minimum(self.run_ends[first:last], hi)
        addrs = self.run_addrs[first:last] + (starts - self.run_starts[first:last])
        return addrs, starts - lo, ends - starts

    def to_device(self, device: torch.device) -> torch.Tensor:
        """Copy the whole output to `device`, on the current stream. The
        host blocks must stay pinned until the copy has run."""
        from vllm._custom_ops import swap_blocks_batch

        rows, width = self.shape
        out = torch.empty(
            rows * width * self.dtype.itemsize, dtype=torch.uint8, device=device
        )
        addrs, offsets, sizes = self.row_copies(0, rows)
        swap_blocks_batch(
            torch.from_numpy(addrs),
            torch.from_numpy(offsets + out.data_ptr()),
            torch.from_numpy(sizes),
        )
        return out.view(self.dtype).view(rows, width)


class EncoderCache:
    def __init__(self):
        # req_id -> MM features
        self.mm_features: dict[str, list[MultiModalFeatureSpec]] = {}
        # MM hash -> encoder outputs
        self.encoder_outputs: dict[str, torch.Tensor | HostEncoderOutput] = {}

    def add_request(
        self, req_id: str, mm_features: list[MultiModalFeatureSpec]
    ) -> None:
        self.mm_features[req_id] = mm_features

    def remove_request(self, req_id: str) -> None:
        self.mm_features.pop(req_id, None)

    def reset_mm_cache(self) -> None:
        """
        Clear the multi-modal cache that was used during profiling,
        but no longer needed during inference.
        """
        # TODO: Implement MM budget for encoder dummy run
        pass

    def reset_encoder_cache(self) -> None:
        """Clear the GPU-side encoder cache storing vision embeddings.

        This should be called when model weights are updated to ensure
        stale embeddings computed with old weights are not reused.
        """
        self.encoder_outputs.clear()

    def free_encoder_cache(self, mm_hash: str) -> None:
        self.encoder_outputs.pop(mm_hash, None)
