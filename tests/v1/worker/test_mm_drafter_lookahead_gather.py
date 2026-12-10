# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Drafter multimodal gather when the lookahead reaches an unencoded item.

The scheduler may compute the last token before an item that it could not
encode yet (see tests/v1/core/test_scheduler_mm_spec_lookahead.py). The
EAGLE/MTP drafter reads one position ahead, so its gather reaches that item.
It must keep the placeholder embedding there instead of failing; target
gathers and drafter gathers that need the item for scheduled positions keep
the encoder cache miss assertion.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vllm.multimodal.inputs import PlaceholderRange
from vllm.v1.worker.gpu.mm.encoder_runner import EncoderRunner
from vllm.v1.worker.gpu_model_runner import GPUModelRunner

from ..core.utils import create_requests

pytestmark = pytest.mark.cpu_test

HIDDEN = 4


def mm_features():
    (request,) = create_requests(
        num_requests=1,
        num_tokens=32,
        mm_hashes_list=[["imgX", "imgY"]],
        mm_positions=[[PlaceholderRange(8, 8), PlaceholderRange(16, 8)]],
        req_ids=["r"],
    )
    return request.mm_features


def encoder_outputs(names):
    return {name: torch.full((8, HIDDEN), float(i + 1)) for i, name in enumerate(names)}


def gather_v1(num_computed, num_scheduled, cached, shift):
    runner = SimpleNamespace(
        input_batch=SimpleNamespace(req_ids=["r"]),
        requests={
            "r": SimpleNamespace(
                num_computed_tokens=num_computed, mm_features=mm_features()
            )
        },
        encoder_cache=encoder_outputs(cached),
        is_multimodal_pruning_enabled=False,
        uses_mrope=False,
    )
    scheduler_output = SimpleNamespace(
        total_num_scheduled_tokens=num_scheduled,
        num_scheduled_tokens={"r": num_scheduled},
    )
    return GPUModelRunner._gather_mm_embeddings(
        runner, scheduler_output, shift_computed_tokens=shift
    )


def gather_v2(num_computed, num_scheduled, cached, lookahead):
    runner = SimpleNamespace(
        encoder_cache=SimpleNamespace(
            mm_features={"r": mm_features()},
            encoder_outputs=encoder_outputs(cached),
        ),
        device="cpu",
    )
    return EncoderRunner.gather_mm_embeddings(
        runner,
        ["r"],
        num_scheduled,
        np.array([num_scheduled]),
        np.array([0, num_scheduled]),
        np.array([32]),
        np.array([num_computed + lookahead]),
        num_lookahead_tokens=lookahead,
    )


@pytest.mark.parametrize("gather", [gather_v1, gather_v2])
def test_lookahead_only_item_missing_keeps_placeholder(gather):
    # Last token of X, X still cached, Y not encoded yet.
    mm_embeds, is_mm_embed = gather(15, 1, ["imgX"], 1)
    assert mm_embeds == []
    assert not is_mm_embed.any()


@pytest.mark.parametrize("gather", [gather_v1, gather_v2])
def test_lookahead_item_present_is_still_gathered(gather):
    mm_embeds, is_mm_embed = gather(15, 1, ["imgX", "imgY"], 1)
    assert len(mm_embeds) == 1
    assert torch.equal(mm_embeds[0], torch.full((1, HIDDEN), 2.0))
    assert is_mm_embed.tolist() == [True]


@pytest.mark.parametrize("gather", [gather_v1, gather_v2])
def test_missing_item_for_scheduled_positions_still_asserts(gather):
    # Target gather (no shift) over Y.
    with pytest.raises(AssertionError, match="Encoder cache miss"):
        gather(16, 4, ["imgX"], 0)
    # Drafter gather where scheduled positions (not only the lookahead) need Y.
    with pytest.raises(AssertionError, match="Encoder cache miss"):
        gather(15, 2, ["imgX"], 1)


def test_drafter_reads_host_resident_rows_shifted_by_its_lookahead(monkeypatch):
    """When the lane is the instance's encoder the main path's outputs stay in
    the EC connector's host region and each gather stages only its rows. The
    drafter's gather, one position ahead, stages the rows of those positions:
    the same rows the target reads one step later. Each output's second half
    lies first in the region, so the rows cross a run boundary."""
    import contextlib
    import ctypes

    from vllm.v1.worker.gpu.mm import encoder_runner as runner_module
    from vllm.v1.worker.gpu.mm.encoder_cache import HostEncoderOutput

    rows = {
        name: torch.arange(8 * HIDDEN, dtype=torch.float32).view(8, HIDDEN)
        + 100 * (i + 1)
        for i, name in enumerate(["imgX", "imgY"])
    }
    half = 4 * HIDDEN * 4
    region = torch.cat([torch.cat([t[4:], t[:4]]).flatten() for t in rows.values()])
    outputs = {}
    for i, name in enumerate(rows):
        base = region.data_ptr() + i * 2 * half
        outputs[name] = HostEncoderOutput(
            shape=(8, HIDDEN),
            dtype=torch.float32,
            run_starts=np.array([0, half]),
            run_ends=np.array([half, 2 * half]),
            run_addrs=np.array([base + half, base]),
        )

    def copy(src, dst, sizes, is_src_access_order_any=False):
        for s, d, n in zip(src.tolist(), dst.tolist(), sizes.tolist()):
            ctypes.memmove(d, s, n)

    monkeypatch.setattr(runner_module, "swap_blocks_batch", copy)
    # No device: the copy's own stream is a stand-in.
    platform = MagicMock()
    platform.stream.return_value = contextlib.nullcontext()
    monkeypatch.setattr(runner_module, "current_platform", platform)
    runner = SimpleNamespace(
        encoder_cache=SimpleNamespace(
            mm_features={"r": mm_features()}, encoder_outputs=outputs
        ),
        device="cpu",
        host_staging=torch.empty(32 * HIDDEN * 4, dtype=torch.uint8),
        host_copy_stream=None,
    )
    runner._stage_host_rows = EncoderRunner._stage_host_rows.__get__(runner)

    def gather(num_computed, num_scheduled, lookahead):
        mm_embeds, is_mm_embed = EncoderRunner.gather_mm_embeddings(
            runner,
            ["r"],
            num_scheduled,
            np.array([num_scheduled]),
            np.array([0, num_scheduled]),
            np.array([32]),
            np.array([num_computed + lookahead]),
            num_lookahead_tokens=lookahead,
        )
        return [t.clone() for t in mm_embeds], is_mm_embed

    # Target: tokens [10, 14) are rows 2..5 of X.
    (target,), _ = gather(10, 4, 0)
    assert torch.equal(target, rows["imgX"][2:6])
    # Drafter: the same step reads [11, 15), rows 3..6 of X.
    (draft,), _ = gather(10, 4, 1)
    assert torch.equal(draft, rows["imgX"][3:7])
    # The drafter's last position reaches into Y: row 0 of Y.
    draft_x, draft_y = gather(13, 3, 1)[0]
    assert torch.equal(draft_x, rows["imgX"][6:8])
    assert torch.equal(draft_y, rows["imgY"][0:1])
