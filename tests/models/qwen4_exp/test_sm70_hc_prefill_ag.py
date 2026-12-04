# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HC prefill all-gather stream ordering and local auxiliary rows."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from vllm.models.qwen4_exp.nvidia import model
from vllm.models.qwen4_exp.nvidia import sm70_hc_prefill_peer as peer


def test_async_ag_waits_for_publication_and_reader_waits_for_pull(monkeypatch):
    rows, width = 512, 2048
    rank = 2
    x = torch.empty((rows, 4 * width), dtype=torch.float16)
    lora, up = x.new_empty((rows, 256)), x.new_empty((4 * width, 256))
    ipc = x.new_empty((4 * rows, width))
    steps = Mock()
    main_stream = SimpleNamespace(wait_event=steps.before_read)
    pull_stream = SimpleNamespace(wait_event=steps.before_pull)
    mix_done = SimpleNamespace(record=steps.mix_done)
    pull_done = SimpleNamespace(record=steps.pull_done)
    steps.wrap.return_value = ipc
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: main_stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(
        torch.ops,
        "vllm_sm70_fn_prefill",
        SimpleNamespace(
            hc_p2p_up_gate_mix_h2048_local_only=steps.publish,
            hc_p2p_gather_peers_async_h2048=steps.pull,
            wrap_ipc_half_2d=steps.wrap,
        ),
        raising=False,
    )
    owner = peer.HcPrefillPeerRuntime.__new__(peer.HcPrefillPeerRuntime)
    owner.device = torch.device("cuda:0")
    owner.rank = rank
    owner.padded_max_rows = 4 * rows
    owner.ag_bank_bytes = 4 * rows * width * 2
    owner.ag_ptrs = [100, 200, 300, 400]
    owner.ag_sync = [10, 20, 30, 40]
    owner.ag_ep = torch.zeros(2, dtype=torch.int32)
    owner._ag_ep_host = 1
    owner._ag_pull_stream = pull_stream
    owner._ag_mix_event = mix_done
    owner._ag_pull_done_event = pull_done

    assert owner.up_gate_mix_h2048_allgather(x, lora, up) is ipc
    assert [call[0] for call in steps.mock_calls] == [
        "publish",
        "mix_done",
        "before_pull",
        "pull",
        "pull_done",
        "before_read",
        "wrap",
    ]
    steps.mix_done.assert_called_once_with(main_stream)
    steps.before_pull.assert_called_once_with(mix_done)
    steps.pull_done.assert_called_once_with(pull_stream)
    steps.before_read.assert_called_once_with(pull_done)
    assert steps.pull.call_args.args[-1] == 18
    steps.wrap.assert_called_once_with(
        owner.ag_ptrs[rank] + owner.ag_bank_bytes, 4 * rows, width, 0
    )
    assert owner._ag_ep_host == 2


def test_hc_sp_ag_keeps_auxiliary_tap_local(monkeypatch):
    rows, width = 82, 2048
    hidden = torch.empty((rows, 4 * width), dtype=torch.float16)
    gathered = hidden.new_zeros((rows * 4, width))
    local = gathered[rows : 2 * rows]
    local.fill_(3)
    injection = hidden.new_empty((rows, 4))
    mix = Mock(return_value=(hidden, gathered, injection))
    combine_and_mix = Mock(return_value=(hidden, gathered, injection))
    aux: list[torch.Tensor] = []
    layer = SimpleNamespace(
        attn_hyper_connection=SimpleNamespace(mix=mix, _sm70_hc_prefill_gathers=True),
        mlp_hyper_connection=SimpleNamespace(
            combine_and_mix=combine_and_mix, _sm70_hc_prefill_gathers=True
        ),
        _sm70_hc_ar=False,
        _sm70_hc_ll=False,
        ple=None,
        layer_type="full_attention",
        self_attn=Mock(return_value=gathered),
        mlp=object(),
        _forward_mlp=Mock(return_value=model.HCTensorParallelPartial(gathered)),
        aux_hidden_state_tap=True,
        aux_hidden_state_block_input=True,
    )
    ordinary_ag = Mock()
    monkeypatch.setattr(model, "sp_all_gather", ordinary_ag)
    monkeypatch.setattr(model, "sp_shard", lambda _: local)
    monkeypatch.setattr(model, "get_tp_hc_prefill_peer", lambda: object())
    model.Qwen4ExpDecoderLayer.forward(
        layer,
        hidden,
        None,
        None,
        torch.arange(rows * 4 - 1),
        input_ids=None,
        query_start_loc=None,
        ngram_context=None,
        aux_hidden_states=aux,
        hc_sp=True,
    )
    ordinary_ag.assert_not_called()
    assert layer.self_attn.call_args.kwargs["hidden_states"].shape == (327, width)
    assert layer._forward_mlp.call_args.args[0].shape == (327, width)
    (tap,) = aux
    assert tap.data_ptr() != local.data_ptr()
    torch.testing.assert_close(tap, local, atol=0, rtol=0)
