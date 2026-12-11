# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed MLA rows in the host history and hot pool."""

import os

import pytest
import torch

from vllm.models.qwen4_exp.nvidia.host_kv.history import (
    HostHistoryShape,
    HostHistoryStore,
    for_each_slot_pass,
    hot_alias_view,
)

ROW_BYTES = 656
KBS = 8
SPAN = 2 * KBS
HOT_SLOTS = 8


def _store(
    g: int, device: str, *, shared: bool = False, hot_mode: str = "lend"
) -> HostHistoryStore:
    shape = HostHistoryShape(
        num_blocks=4,
        kernel_blocks_per_block=2,
        kernel_block_tokens=KBS,
        num_layers=2,
        kv_heads=1,
        head_dim=ROW_BYTES,
        dtype=torch.uint8,
        hot_slots=HOT_SLOTS,
        max_requests=1,
        selection_width=4,
        max_write_rows=3 * SPAN + 1,
        row_groups=4,
        tail_groups=0,
        read_rows=2,
        prefill_gather="passes",
        slots_per_block=2 if shared else 0,
        group_tokens=g,
        planes=1,
        hot_mode=hot_mode,
    )
    hot_views = None
    if shared:
        pages = [
            torch.empty((4, 2 * g * ROW_BYTES), dtype=torch.uint8, device=device)
            for _ in range(2)
        ]
        hot_views = [hot_alias_view(page, shape) for page in pages]
    store = HostHistoryStore(shape, ["a", "b"], device=device, hot_views=hot_views)
    store.bind_pages([(1, 3), (2, 1), (3, 2)])
    return store


def _compare(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape, "INCOMPLETE"
    assert torch.equal(actual, expected), "FAIL"


@pytest.mark.cpu_test
@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1", reason="CPU Triton")
@pytest.mark.parametrize("hot_mode", ["lend", "shared"])
@pytest.mark.parametrize("g", [1, 4])
def test_host_kv_rows(g, hot_mode):
    store = _store(g, "cpu", shared=True, hot_mode=hot_mode)
    assert store.fixed_device_memory_bytes() == store.shape.fixed_device_memory_bytes()
    store.apply_roles([], [1])
    store.set_step_plan(HOT_SLOTS - 4, None)
    store.begin_blocks([1, 2, 3])
    layer = store.layer("b")
    slots = torch.arange(SPAN, 4 * SPAN, dtype=torch.int64)
    rows = torch.randint(
        256,
        (slots.numel() + 1, ROW_BYTES),
        dtype=torch.uint8,
        generator=torch.Generator().manual_seed(7),
    )
    stage = layer.staging_rows(rows.shape[0])
    stage[:, 0].copy_(rows)
    layer.write_rows(stage[:, 0], torch.cat((slots, slots.new_tensor([-1]))))
    assert store.ready[slots].all()

    def final_host():
        return torch.cat(
            [store.host_page(block)[:, 1].flatten(0, 1) for block in (1, 2, 3)]
        )

    _compare(final_host(), rows[:-1])

    selections = torch.tensor(
        [
            [SPAN + 1, SPAN + g, SPAN + 1, -1],
            [2 * SPAN, 2 * SPAN + g, 2 * SPAN + 2 * g, -1],
            [3 * SPAN, 3 * SPAN + g, 3 * SPAN + 2 * g, -1],
            [SPAN + 1, SPAN + g, SPAN + 1, -1],
        ],
        dtype=torch.int32,
    )

    def expected(selection):
        return torch.where(
            selection[..., None] >= 0, rows[(selection - SPAN).clamp_min(0)], 0
        )

    seen = []

    def attend(start, end, ids):
        selection = selections[start:end]
        valid = selection >= 0
        assert torch.equal(ids[~valid], selection[~valid])
        hot = ids[valid].long()
        _compare(layer.hot_rows[hot // g, hot % g], expected(selection)[valid])
        seen.append((start, end))

    for_each_slot_pass(layer, selections, attend, single_pass=False)
    assert seen == [(0, 1), (1, 2), (2, 3), (3, 4)]
    # The hot pool cannot hold all prior selections. The last pass refilled
    # the first selection; a direct host read must work for evicted rows too.
    assert (layer.group_to_slot[selections[1, :3].long() // g] == -1).any()
    physical = selections.long().reshape(2, 2, 4).transpose(0, 1)
    _compare(layer.read_rows(physical), expected(physical))

    # Modify a resident row through the normal write path (e.g. verify overwrite).
    rows[1, 0] ^= 1
    layer.write_rows(rows[1:2], slots[1:2])
    hot = layer.group_to_slot[(SPAN + 1) // g]
    _compare(layer.hot_rows[hot, (SPAN + 1) % g], rows[1])
    _compare(final_host(), rows[:-1])

    seen.clear()
    store.set_step_plan(None, [(0, 1), (1, 2), (2, 3), (3, 4)])
    for_each_slot_pass(layer, selections, attend, single_pass=False)
    assert seen == store.step_passes
    seen.clear()
    for_each_slot_pass(layer, selections[:1], attend, single_pass=True)
    assert seen == [(0, 1)]

    store.host_page(1)[0, 1, 0, 0] ^= 1
    with pytest.raises(AssertionError, match="FAIL"):
        _compare(final_host(), rows[:-1])
    with pytest.raises(AssertionError, match="INCOMPLETE"):
        _compare(final_host()[:-SPAN], rows[:-1])


@pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") == "1" or not torch.cuda.is_available(),
    reason="Requires CUDA without the Triton interpreter",
)
def test_host_kv_rows_cuda_graph():
    store = _store(1, "cuda")
    layer = store.layer("b")
    rows = layer.staging_rows(2)[:, 0]
    slots = torch.tensor([SPAN, SPAN + 1], device="cuda", dtype=torch.int64)
    selection = slots.to(torch.int32).view(1, 2)

    def step():
        layer.write_rows(rows, slots)
        hot = layer.gather_slots(selection)
        return layer.hot_rows[:, 0].index_select(0, hot.reshape(-1))

    rows.zero_()
    step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gathered = step()

    # Replay with different source bytes, physical slots, and page translation.
    store.bind_pages([(1, 1), (2, 3)])
    store.begin_blocks([1, 2])
    rows.random_(256)
    slots.add_(SPAN)
    selection.copy_(slots.view_as(selection))
    graph.replay()
    _compare(gathered, rows)
    _compare(store.host_page(2)[0, 1, :2], rows.cpu())
    _compare(gathered, step())
