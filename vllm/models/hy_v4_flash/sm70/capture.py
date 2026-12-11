# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Keep the last rows of a sparse layer's selection for a DFly2 drafter."""

import torch


class SelectionCapture:
    """Copies the selected physical cache slots of each request's last rows.

    After a verify step the drafter needs the row of the last accepted token,
    which is one of the request's last ``rows_per_req`` rows. Each paired layer
    stores ``slots[layer, req, k, :counts[layer, req, k]]`` for row
    ``end(req) - rows_per_req + k``. Buffers are persistent for CUDA graphs.
    """

    def __init__(
        self,
        layer_ids: tuple[int, ...],
        max_reqs: int,
        rows_per_req: int,
        width: int,
        device,
    ) -> None:
        self.layer_pos = {layer: i for i, layer in enumerate(layer_ids)}
        shape = (len(layer_ids), max_reqs, rows_per_req)
        self.slots = torch.full((*shape, width), -1, dtype=torch.int32, device=device)
        self.counts = torch.zeros(shape, dtype=torch.int32, device=device)
        self.offsets = torch.arange(-rows_per_req, 0, device=device)

    def record(
        self,
        layer: int,
        indices: torch.Tensor,
        counts: torch.Tensor,
        query_start_loc: torch.Tensor,
    ) -> None:
        pos = self.layer_pos[layer]
        reqs = query_start_loc.shape[0] - 1
        starts = query_start_loc[:reqs].long()
        ends = query_start_loc[1 : reqs + 1].long()
        rows = ends[:, None] + self.offsets[None]
        valid = rows >= starts[:, None]
        safe = rows.clamp(0, max(indices.shape[0] - 1, 0))
        width = min(indices.shape[1], self.slots.shape[3])
        self.slots[pos, :reqs, :, :width] = indices[safe, :width]
        self.counts[pos, :reqs] = torch.where(valid, counts[safe].to(torch.int32), 0)
