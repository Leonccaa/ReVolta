# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest
import torch

from vllm.config.speculative import SpeculativeConfig, _dfly2_block_size
from vllm.v1.worker.gpu.spec_decode.dfly2 import anchor_rows

pytestmark = pytest.mark.skip_global_cleanup


def test_anchor_rows_pick_last_accepted_row():
    # Request 0 verified 6 rows ending at 6 and rejected 2; request 1 is a
    # prefill whose chunk ended at 20 (nothing rejected).
    rows, slot = anchor_rows(torch.tensor([6, 20]), torch.tensor([2, 0]), 6)
    assert rows.tolist() == [3, 19]
    assert slot.tolist() == [3, 5]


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
