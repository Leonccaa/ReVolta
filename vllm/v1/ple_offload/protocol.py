# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""IPC message definitions for PLE CPU offload."""

from dataclasses import dataclass, field
from typing import Any

import msgspec
import torch

# ---------------------------------------------------------------------------
# IPC message dataclasses
# ---------------------------------------------------------------------------

# Each execution lane exchanges PLE data over its own channel: its own shared
# inputs, result buffers and ready flags. Channel 0 serves the main runner.
MAIN_CHANNEL = 0
LANE_CHANNEL = 1


@dataclass
class PleOffloadChannelBuffers:
    """Result targets and shared CPU inputs of one non-main channel."""

    gpu_output_buffers: dict[str, torch.Tensor]
    sem_flag_tensors: dict[str, torch.Tensor]
    input_ids_buf: torch.Tensor
    query_start_loc_buf: torch.Tensor
    ngram_context_buf: torch.Tensor | None
    cpu_output_buffers: dict[str, torch.Tensor] | None = None


@dataclass
class PleOffloadRegistration:
    """Sent once from each GPU worker during offload setup."""

    worker_id: int
    tp_rank: int
    dp_rank: int
    # CUDA tensors are serialized through PyTorch CUDA IPC.
    gpu_output_buffers: dict[str, torch.Tensor]
    sem_flag_tensors: dict[str, torch.Tensor]
    # CPU tensors are allocated in shared memory and registered once.
    input_ids_buf: torch.Tensor
    query_start_loc_buf: torch.Tensor
    ngram_context_buf: torch.Tensor | None
    # Layers that keep resident rows describe here which rows the worker
    # serves for this rank (PleOffloadLayer.remote_placement); layers absent
    # from the mapping follow the whole-table contract.
    remote_placements: dict[str, Any] = field(default_factory=dict)
    # Mapped consumers own the H2D graph node; no CUDA output IPC is needed.
    cpu_output_buffers: dict[str, torch.Tensor] | None = None
    # The fields above are the main channel. A runner with a prefill lane
    # registers the lane channel here, in the same message.
    lane: PleOffloadChannelBuffers | None = None


@dataclass
class PleOffloadRequest:
    """Sent by each DP rank's TP rank zero at every inference step."""

    dp_rank: int
    num_tokens: int
    num_reqs: int
    # Main-channel requests also carry it (as 0); a request encoded without
    # the field still decodes, as the main channel.
    channel: int = MAIN_CHANNEL


_PLE_OFFLOAD_REQUEST_DECODER = msgspec.msgpack.Decoder(PleOffloadRequest)
