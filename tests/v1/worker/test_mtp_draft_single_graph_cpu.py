# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the single-graph MTP draft decode dispatch."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode.eagle import speculator

_DESC = BatchExecutionDescriptor(
    cg_mode=CUDAGraphMode.FULL, num_tokens=1, num_reqs=1, uniform_token_count=1
)


def _draft(monkeypatch, multistep):
    monkeypatch.setattr(
        speculator, "build_slot_mappings_by_layer", Mock(return_value={})
    )
    return SimpleNamespace(
        num_speculative_steps=3,
        input_buffers=SimpleNamespace(
            positions=torch.zeros(1, dtype=torch.int64),
            query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        ),
        idx_mapping=torch.zeros(1, dtype=torch.int32),
        block_tables=SimpleNamespace(compute_slot_mappings=Mock()),
        kv_cache_config=SimpleNamespace(),
        _build_draft_attn_metadata=Mock(return_value={}),
        current_draft_step=torch.zeros(1, dtype=torch.int32),
        generate_draft=Mock(),
        decode_cudagraph_manager=SimpleNamespace(run_fullgraph=Mock()),
        multistep_cudagraph_manager=multistep,
    )


@pytest.mark.parametrize(
    ("captured", "steps", "replayed"),
    [(True, 3, True), (True, 2, False), (False, 3, False)],
)
def test_full_width_round_replays_one_graph(monkeypatch, captured, steps, replayed):
    multistep = SimpleNamespace(
        graphs={_DESC: object()} if captured else {}, run_fullgraph=Mock()
    )
    draft = _draft(monkeypatch, multistep)
    speculator.EagleSpeculator.multi_step_decode(draft, 1, False, _DESC, None, steps)
    per_step = draft.decode_cudagraph_manager.run_fullgraph
    if replayed:
        multistep.run_fullgraph.assert_called_once_with(_DESC)
        assert per_step.call_count == 0
        assert draft._build_draft_attn_metadata.call_count == 0
    else:
        assert multistep.run_fullgraph.call_count == 0
        assert per_step.call_count == steps - 1


def test_captured_round_builds_metadata_for_every_step(monkeypatch):
    draft = _draft(monkeypatch, None)
    seen = []
    draft.generate_draft = Mock(
        side_effect=lambda *a: seen.append(int(draft.current_draft_step))
    )
    speculator.EagleSpeculator._generate_all_draft_steps(
        draft, 1, 1, None, None, None, CUDAGraphMode.NONE
    )
    assert seen == [1, 2]
    assert draft.block_tables.compute_slot_mappings.call_count == 2
    assert draft._build_draft_attn_metadata.call_count == 2
