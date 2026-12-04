# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP4 prefill admission and the single owner of the reduction."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm import _sm70_flashnext_prefill_ops as prefill_ops
from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
from vllm.models.qwen4_exp.nvidia import model
from vllm.models.qwen4_exp.nvidia import sm70_hc_prefill_peer as peer


@pytest.mark.parametrize(
    "interconnect,ll_ready,native_ops,admitted",
    [
        ("pex_p2p", True, True, False),
        ("no_p2p", True, True, False),
        ("nvlink", False, True, False),
        ("nvlink", True, False, False),
        ("nvlink", True, True, True),
    ],
)
def test_peer_requires_admitted_nvlink(
    monkeypatch, interconnect, ll_ready, native_ops, admitted
):
    comm = SimpleNamespace(
        ca_comm=SimpleNamespace(
            interconnect_mode=interconnect, fully_connected=True, disabled=False
        ),
        sm70_hc_ll=object() if ll_ready else None,
        sm70_hc_prefill_peer=None,
        cpu_group=object(),
        device=torch.device("cuda:0"),
        rank_in_group=1,
    )
    runtime = Mock()
    monkeypatch.setattr(peer, "HcPrefillPeerRuntime", runtime)
    monkeypatch.setattr(prefill_ops, "has_sm70_hc_prefill_peer_ops", lambda: native_ops)
    for _ in range(2):
        CudaCommunicator.prepare_sm70_hc_prefill_peer(comm, 8192)
    if admitted:
        runtime.assert_called_once_with(comm.cpu_group, comm.device, 1, 8192)
        assert comm.sm70_hc_prefill_peer is runtime.return_value
    else:
        runtime.assert_not_called()
        assert comm.sm70_hc_prefill_peer is None


@pytest.mark.parametrize("route", ["prestaged", "stage", "reduce_scatter"])
def test_prefill_reduces_once(monkeypatch, route):
    # Use the real dispatcher and epoch/slot owner with a CPU-only native stub.
    rows = 323
    first = torch.empty((rows, 2048), dtype=torch.float16)
    hidden = torch.empty((81, 8192), dtype=torch.float16)
    # The unfused down projection can return a strided injection slice.
    injection = torch.empty((81, 272), dtype=torch.float16)[:, 256:260]
    weight = torch.empty(8192, dtype=torch.float16)
    owner = peer.HcPrefillPeerRuntime.__new__(peer.HcPrefillPeerRuntime)
    owner.device = first.device
    owner.rank = 0
    owner.padded_max_rows = 324 if route != "reduce_scatter" else 320
    owner.rs_bank_bytes = 324 * 2048 * 2
    owner.rs_ptrs = [first.data_ptr(), 2, 3, 4]
    owner.rs_sync = [5, 6, 7, 8]
    owner.rs_ep = torch.zeros(2, dtype=torch.int32)
    owner._rs_ep_host = 0
    owner._rs_prestaged = None
    if route == "prestaged":
        owner.mark_rs_prestaged(first.data_ptr(), 0, True, first.data_ptr())

    native = Mock()
    reduced = torch.empty((81, 2048), dtype=torch.float16)
    reduce_scatter = Mock(return_value=reduced)
    combine_norm = Mock(
        return_value=(torch.empty_like(hidden), torch.empty_like(hidden))
    )
    monkeypatch.setattr(peer, "get_tp_hc_prefill_peer", lambda: owner)
    monkeypatch.setattr(peer, "sp_reduce_scatter", reduce_scatter)
    monkeypatch.setattr(peer, "hc_combine_norm", combine_norm)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        torch.ops,
        "vllm_sm70_fn_prefill",
        SimpleNamespace(hc_p2p_reduce_combine_norm=native),
        raising=False,
    )

    result = peer._combine_norm(hidden, first, None, injection, weight, 1e-6, True)
    if route == "reduce_scatter":
        native.assert_not_called()
        reduce_scatter.assert_called_once_with(first, dynamic_pad=True)
        combine_norm.assert_called_once_with(
            hidden, reduced, injection, weight, 1e-6, 4
        )
        assert result is combine_norm.return_value
        assert owner._rs_ep_host == 0
    else:
        native.assert_called_once()
        reduce_scatter.assert_not_called()
        combine_norm.assert_not_called()
        args = native.call_args.args
        assert args[0] is result[0] and args[1] is result[1]
        assert args[5].is_contiguous()
        assert args[-3:] == (route == "prestaged", route == "prestaged", False)
        assert owner._rs_ep_host == 1
    assert owner.consume_rs_prestaged(first, None) == (False, False, False)


@pytest.mark.parametrize("admitted", [False, True])
def test_hc_sp_leaves_the_tp_sum_at_the_peer_boundary(monkeypatch, admitted):
    hidden = torch.empty((81, 8192), dtype=torch.float16)
    projected = torch.empty((324, 2048), dtype=torch.float16)
    local = projected[:81]
    injection = torch.empty((81, 4), dtype=torch.float16)
    mix = Mock(return_value=(hidden, local, injection))
    combine_and_mix = Mock(return_value=(hidden, local, injection))
    rs = Mock(return_value=local)
    layer = SimpleNamespace(
        attn_hyper_connection=SimpleNamespace(mix=mix, _sm70_hc_prefill_gathers=False),
        mlp_hyper_connection=SimpleNamespace(
            combine_and_mix=combine_and_mix, _sm70_hc_prefill_gathers=False
        ),
        _sm70_hc_ar=False,
        _sm70_hc_ll=False,
        ple=None,
        layer_type="full_attention",
        self_attn=Mock(return_value=projected),
        mlp=object(),
        _forward_mlp=Mock(return_value=model.HCTensorParallelPartial(projected)),
    )
    monkeypatch.setattr(model, "get_tp_hc_prefill_peer", lambda: admitted or None)
    monkeypatch.setattr(model, "sp_reduce_scatter", rs)
    monkeypatch.setattr(model, "sp_all_gather", lambda _: projected)
    _, block, _ = model.Qwen4ExpDecoderLayer.forward(
        layer,
        hidden,
        None,
        None,
        torch.arange(323),
        input_ids=None,
        query_start_loc=None,
        ngram_context=None,
        hc_sp=True,
    )
    attn = combine_and_mix.call_args.args[1]
    assert layer.self_attn.call_args.kwargs["reduce_results"] is False
    assert layer._forward_mlp.call_args.kwargs["defer_tp_reduce"] is True
    if admitted:
        rs.assert_not_called()
        assert attn.value is projected and block.value is projected
    else:
        assert rs.call_count == 2
        assert attn is local and block is local


def test_close_frees_the_exported_bank_after_every_rank_unmaps(monkeypatch):
    from vllm.distributed.device_communicators.custom_all_reduce import (
        CustomAllreduce,
    )

    calls = []
    monkeypatch.setattr(peer.torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(
        peer.ops, "sm70_ring_close_mem_handle", lambda p: calls.append(("unmap", p))
    )
    monkeypatch.setattr(
        peer.dist,
        "monitored_barrier",
        lambda group, timeout: calls.append(("barrier", group)),
    )
    monkeypatch.setattr(
        CustomAllreduce,
        "free_shared_buffer",
        staticmethod(lambda ptrs, rank: calls.append(("free", ptrs[rank]))),
    )
    runtime = peer.HcPrefillPeerRuntime.__new__(peer.HcPrefillPeerRuntime)
    runtime.device = torch.device("cpu")
    runtime.rank = 1
    runtime.group = group = object()
    runtime.rs_ptrs = [10, 11, 12, 13]

    runtime.close()

    assert calls == [
        ("unmap", 10),
        ("unmap", 12),
        ("unmap", 13),
        ("barrier", group),
        ("free", 11),
    ]
