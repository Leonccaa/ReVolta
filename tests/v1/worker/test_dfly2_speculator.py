# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.config.kernel import KernelConfig, Sm70GraphSizesConfig
from vllm.config.speculative import SpeculativeConfig, _dfly2_block_size
from vllm.v1.worker.gpu.spec_decode.dfly2 import DFly2Speculator, anchor_rows

pytestmark = pytest.mark.skip_global_cleanup


def test_anchor_rows_pick_last_accepted_row():
    # Request 0 verified 6 rows ending at 6 and rejected 2; request 1 is a
    # prefill whose chunk ended at 20 (nothing rejected).
    rows, slot = anchor_rows(torch.tensor([6, 20]), torch.tensor([2, 0]), 6)
    assert rows.tolist() == [3, 19]
    assert slot.tolist() == [3, 5]


@pytest.mark.parametrize(
    ("deltas", "cudagraph_mode", "buckets"),
    [
        (None, CUDAGraphMode.NONE, None),
        ([0, 0, 0], CUDAGraphMode.NONE, None),
        ([-2, 0, -8], CUDAGraphMode.NONE, None),
        (None, CUDAGraphMode.FULL_DECODE_ONLY, None),
        (None, CUDAGraphMode.FULL_DECODE_ONLY, ()),
    ],
)
def test_dfly2_propose_keeps_logical_context_and_honors_graph_mode(
    deltas, cudagraph_mode, buckets
):
    spec = object.__new__(DFly2Speculator)
    spec.device = torch.device("cpu")
    spec.block_size = 4
    spec.offsets = torch.arange(4)
    spec.max_num_reqs = 2
    spec.paired = [None]
    spec.dtype = torch.float32
    spec.draft_model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(hidden_size=1)
    )
    kernel = KernelConfig()
    if buckets is not None:
        kernel.sm70_graph_sizes = Sm70GraphSizesConfig(
            dfly2_draft_request_sizes=buckets
        )
    spec.vllm_config = SimpleNamespace(kernel_config=kernel)
    spec._init_inputs(1)
    assert spec.graph_sizes == ([1, 2] if buckets is None else [2])
    # Emulate CUDA capture eligibility while keeping all tensors on CPU.
    spec.use_graphs = True
    spec.draft_tokens = torch.full((2, 3), -1, dtype=torch.long)

    def draft(n):
        spec.inputs["drafts"][:n] = spec.inputs["anchors"][:n, None] + torch.arange(3)

    spec._draft = Mock(side_effect=draft)
    graph = SimpleNamespace(replay=Mock(side_effect=lambda: spec._draft(2)))
    spec._capture = Mock(return_value=graph)
    spec.capture_buf = SimpleNamespace(
        slots=torch.arange(8, dtype=torch.int32).view(1, 2, 4, 1),
        counts=torch.ones(1, 2, 4, dtype=torch.int32),
    )
    rope_state = (
        None
        if deltas is None
        else SimpleNamespace(
            prefill_delta=SimpleNamespace(gpu=torch.tensor(deltas, dtype=torch.int32))
        )
    )
    spec.set_attn(SimpleNamespace(rope_state=rope_state), None, None)
    spec.init_cudagraph_manager(cudagraph_mode)
    batch = SimpleNamespace(
        num_reqs=2,
        positions=torch.tensor([20, 21, 22, 23, 49, 50]),
        idx_mapping=torch.tensor([2, 0], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4, 6]),
    )
    hidden = torch.arange(6, dtype=torch.float32)[:, None]
    drafts = spec.propose(
        batch,
        {},
        {},
        hidden,
        None,
        torch.tensor([3, 1]),
        torch.tensor([1, 0]),
        torch.tensor([[111], [222], [333]]),
        torch.zeros(3),
        torch.zeros(3),
        torch.zeros(3),
    )
    if cudagraph_mode == CUDAGraphMode.NONE:
        spec._capture.assert_not_called()
        graph.replay.assert_not_called()
    else:
        spec._capture.assert_called_once_with(2)
        graph.replay.assert_called_once_with()
    spec._draft.assert_called_once_with(2)
    assert drafts.tolist() == [[333, 334, 335], [111, 112, 113]]
    old_positions = (batch.positions[[2, 5]].long() + 1)[:, None] + spec.offsets[None]
    expected = (
        old_positions
        if not deltas
        else old_positions + torch.tensor([deltas[2], deltas[0]])[:, None]
    )
    assert torch.equal(spec.inputs["rope_positions"], expected)
    assert spec.inputs["anchors"].tolist() == [333, 111]
    assert spec.inputs["slots"].flatten().tolist() == [2, 7]
    assert torch.equal(spec.inputs["prev_hidden"], hidden[[2, 5]])


def test_dfly2_block_size_reads_local_config(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"block_size": 6}))
    assert _dfly2_block_size(str(tmp_path)) == 6


def test_dfly2_rejects_probabilistic_drafts(tmp_path):
    # The drafter emits argmax tokens and no draft distribution.
    (tmp_path / "config.json").write_text(json.dumps({"block_size": 6}))
    with pytest.raises(ValueError, match="draft_sample_method='greedy'"):
        SpeculativeConfig(
            method="dfly2", model=str(tmp_path), draft_sample_method="probabilistic"
        )
