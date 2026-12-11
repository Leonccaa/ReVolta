# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4ExpMTP.forward: which backbone receives row_indices."""

import pytest

from vllm.models.qwen4_exp.nvidia import mtp


def _calls(monkeypatch, decode_graph):
    calls = []
    model = mtp.Qwen4ExpMTP.__new__(mtp.Qwen4ExpMTP)

    def backbone(name):
        return lambda *args, **kwargs: calls.append((name, kwargs))

    object.__setattr__(model, "model", backbone("model"))
    object.__setattr__(model, "_sm70_decode_graph_model", backbone("decode"))
    monkeypatch.setenv("VLLM_SM70_QWEN38_DUAL_COMPILE", "1")
    monkeypatch.setattr(mtp, "is_sm70_decode_graph_compiling", lambda: decode_graph)
    model.forward(None, None, spec_step_idx=2)
    return calls


@pytest.mark.parametrize("decode_graph", [False, True])
def test_row_indices_reach_only_the_backbone_that_takes_them(monkeypatch, decode_graph):
    # The AOT-compiled backbone needs row_indices passed explicitly; the SM70
    # decode-graph wrapper has no such parameter.
    calls = _calls(monkeypatch, decode_graph)
    if decode_graph:
        assert calls == [("decode", {"spec_step_idx": 2})]
    else:
        assert calls == [("model", {"spec_step_idx": 2, "row_indices": None})]
