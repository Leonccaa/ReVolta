# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HC prefill all-gather stream ordering and local auxiliary rows."""

from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from vllm import _sm70_flashnext_prefill_ops as prefill
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExpertsOrder,
)
from vllm.model_executor.layers.linear import ReplicatedLinear, UnquantizedLinearMethod
from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn
from vllm.model_executor.models.qwen3_next import Qwen3NextSparseMoeBlock
from vllm.models.qwen4_exp.nvidia import indexer_qsa, model, qsa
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
    owner._ag_pending = None
    owner._ag_pull_stream = pull_stream
    owner._ag_mix_event = mix_done
    owner._ag_pull_done_event = pull_done

    assert owner.up_gate_mix_h2048_allgather(x, lora, up) is ipc
    steps.before_read.assert_not_called()
    owner.wait_ag_peers_ready()
    assert [call[0] for call in steps.mock_calls] == [
        "publish",
        "mix_done",
        "before_pull",
        "pull",
        "pull_done",
        "wrap",
        "before_read",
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
    owner = peer.HcPrefillPeerRuntime.__new__(peer.HcPrefillPeerRuntime)
    owner.device = gathered.device
    owner._ag_pending = (gathered.data_ptr(), rows)
    owner._ag_pull_done_event = object()
    wait = Mock()
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda _: SimpleNamespace(wait_event=wait)
    )
    monkeypatch.setattr(
        torch.ops.vllm, "sm70_clone_after_hc_ag", prefill._clone_after_hc_ag
    )
    monkeypatch.setattr(model, "Qwen4ExpQSAAttention", Mock)
    monkeypatch.setattr(model, "Qwen4ExpSparseMoeBlock", SimpleNamespace)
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
        mlp=SimpleNamespace(shared_expert=None),
        _forward_mlp=Mock(return_value=model.HCTensorParallelPartial(gathered)),
        aux_hidden_state_tap=True,
        aux_hidden_state_block_input=True,
    )
    ordinary_ag = Mock()
    monkeypatch.setattr(model, "sp_all_gather", ordinary_ag)
    monkeypatch.setattr(model, "sp_shard", lambda _: local)
    monkeypatch.setattr(model, "get_tp_hc_prefill_peer", lambda: owner)
    with peer.hc_prefill_peer_context(owner):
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
    wait.assert_called_once_with(owner._ag_pull_done_event)
    assert layer.self_attn.call_args.kwargs["hidden_states"].shape == (327, width)
    assert layer._forward_mlp.call_args.args[0].shape == (327, width)
    (tap,) = aux
    assert tap.data_ptr() != local.data_ptr()
    torch.testing.assert_close(tap, local, atol=0, rtol=0)


class _TrackedLinear(ReplicatedLinear):
    def __init__(self, name, width, output_width, full_read):
        torch.nn.Module.__init__(self)
        self.label = name
        self.bias = None
        self.quant_method = UnquantizedLinearMethod()
        self.output_size_per_partition = output_width
        self.register_buffer(
            "weight", torch.ones(output_width, width, dtype=torch.float16)
        )
        self.full_read = full_read

    def forward(self, x):
        self.full_read(self.label, x)
        return F.linear(x, self.weight), None


@pytest.mark.parametrize("attention", ["gdn", "gdn-projection", "gdn-core", "qsa"])
def test_hc_sp_prefill_layer_ag_consumers(monkeypatch, attention):
    rows, local_rows, width = 4095, 1024, 8
    rank = 1
    owned = slice(rank * local_rows, (rank + 1) * local_rows)
    positions = torch.arange(rows)
    owner = peer.HcPrefillPeerRuntime.__new__(peer.HcPrefillPeerRuntime)
    owner.device = positions.device
    owner.rank = rank
    owner._ag_pending = None
    owner._ag_pull_done_event = object()
    events = []
    inputs = {}
    projected_weights = {}

    def publish(name):
        ipc = torch.full((4 * local_rows, width), float("nan"), dtype=torch.float16)
        ipc[owned].fill_(1)
        inputs[name] = ipc
        owner._ag_pending = (ipc.data_ptr(), local_rows)
        return ipc

    def wait(event):
        assert event is owner._ag_pull_done_event
        ptr, _ = owner._ag_pending
        name, ipc = next((name, x) for name, x in inputs.items() if x.data_ptr() == ptr)
        events.append((name, "wait"))
        ipc[: owned.start].fill_(2)
        ipc[owned.stop :].fill_(3)

    def full_read(name, x):
        events.append((name, "full"))
        assert x.isfinite().all()

    def linear(name, output_size):
        proj = _TrackedLinear(name, width, output_size, full_read)
        projected_weights[proj.weight.data_ptr()] = name
        return proj

    mm = torch.mm

    def record_mm(x, weight, *, out):
        name = projected_weights[weight.data_ptr()]
        local = owner._ag_pending is not None
        if local:
            assert x.shape[0] == local_rows
            assert x.storage_offset() == owned.start * width
        events.append((name, "local" if local else "remote"))
        assert x.isfinite().all()
        return mm(x, weight, out=out)

    monkeypatch.setattr(torch, "mm", record_mm)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda _: SimpleNamespace(wait_event=wait)
    )
    monkeypatch.setattr(model, "get_tp_hc_prefill_peer", lambda: owner)
    hidden = torch.empty(local_rows, 4 * width, dtype=torch.float16)
    injection = hidden.new_empty((local_rows, 4))
    core_out = hidden.new_zeros((rows, 1, 2))

    def run_core(_, **kwargs):
        for name in ("mixed_qkv", "a", "b"):
            assert kwargs[name].isfinite().all()
        return core_out

    if attention.startswith("gdn"):
        attn = SimpleNamespace(
            prefix="test.gdn",
            in_proj_qkvz=linear("gdn-qkvz", 10),
            in_proj_ba=linear("gdn-ba", 2),
            key_dim=12,
            value_dim=8,
            num_v_heads=4,
            head_v_dim=2,
            tp_size=4,
            gqa_interleaved_layout=False,
            disable_tp_for_ba_proj=False,
            spec_state_replay=False,
            enable_sm70_gdn_qpn8_ba_split=False,
            _sm70_direct_verify_norm=False,
            _sm70_fused_verify_norm=False,
            _dispatch_output_projection=lambda *_: core_out,
        )
        monkeypatch.setattr(
            gdn,
            "get_forward_context",
            lambda: SimpleNamespace(no_compile_layers={"test.gdn": attn}),
        )
        monkeypatch.setattr(
            gdn,
            "_sm70_qwen_gdn_input_core_boundary_enabled",
            lambda: attention == "gdn-core",
        )
        monkeypatch.setattr(
            gdn.envs,
            "VLLM_SM70_QWEN_GDN_INPUT_PROJECTION_OP",
            attention == "gdn-projection",
        )
        monkeypatch.setattr(
            gdn, "_resolve_qwen_gdn_kv_cache_args", lambda *_: (None, None)
        )
        monkeypatch.setattr(gdn, "_qwen_gdn_run_recurrent_core", run_core)
        for name in (
            "qwen_gdn_hc_prefill_input",
            "qwen_gdn_input_projection",
            "qwen_gdn_input_projection_core",
        ):
            monkeypatch.setattr(torch.ops.vllm, name, getattr(gdn, name))
        attn_layer = {
            "layer_type": "linear_attention",
            "linear_attn": partial(gdn.QwenGatedDeltaNetAttention.forward_cuda, attn),
        }
        first, second = "gdn-qkvz", "gdn-ba"
    else:
        attn = qsa.Qwen4ExpQSAAttention.__new__(qsa.Qwen4ExpQSAAttention)
        torch.nn.Module.__init__(attn)
        attn.layer_name = "test.qsa"
        attn.qkv_proj = linear("qsa-qkv", 3)
        attn.num_heads = attn.num_kv_heads = attn.head_dim = 1
        attn.use_fused_qsa_prepare = False
        attn._project_qkv_gate = lambda raw, _: (*raw.split(1, dim=-1), None)
        note = SimpleNamespace(
            num_actual_tokens=rows,
            slot_mapping=None,
            block_table=None,
            query_start_loc=None,
            logical_positions=None,
            k_work_metadata=None,
        )
        indexer = SimpleNamespace(
            _metadata=lambda: (note, note),
            index_qk_proj=linear("qsa-indexer", 2),
            index_n_heads=1,
            index_kv_heads=1,
            index_head_dim=1,
            use_fused_pre_indexer=True,
            skip_topk=False,
            compress_ratio=4,
            rotary_emb=SimpleNamespace(cos_sin_cache=None),
            q_layernorm=SimpleNamespace(weight=None, variance_epsilon=1e-6),
            k_layernorm=SimpleNamespace(weight=None),
            raw_key_cache=SimpleNamespace(kv_cache=None, rope_position_cache=None),
            compressed_key_cache=SimpleNamespace(kv_cache=None),
        )
        attn.indexer = indexer
        attn.o_proj = Mock(return_value=(core_out, None))
        monkeypatch.setattr(
            qsa,
            "get_forward_context",
            lambda: SimpleNamespace(no_compile_layers={"test.qsa": attn}),
        )
        monkeypatch.setattr(qsa.current_platform, "opaque_attention_op", lambda: False)
        monkeypatch.setattr(
            torch.ops.vllm, "qwen4_exp_qsa_prefill_qkv", qsa.qwen4_exp_qsa_prefill_qkv
        )
        monkeypatch.setattr(
            indexer_qsa,
            "qsa_pre_indexer",
            lambda projected_q, raw_keys, *_args, **_kwargs: full_read(
                "qsa-keys", raw_keys
            ),
        )
        # Stop after the real indexer's input projection and K prepare.
        indexer.skip_topk = True
        attn._run_qsa = lambda x, pos, *_: indexer_qsa.QSAIndexer.forward(
            indexer, x, pos, torch.empty((rows, 1), dtype=torch.int32)
        )
        attn_layer = {"layer_type": "full_attention", "self_attn": attn}
        first, second = "qsa-qkv", "qsa-indexer"

    shared_weight = torch.ones(10, width, dtype=torch.float16)
    down_weight = torch.ones(width, 1, dtype=torch.float16)
    monkeypatch.setattr(
        prefill.envs, "VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD", rows
    )
    monkeypatch.setattr(
        torch.ops,
        "vllm_sm70_fn_prefill",
        SimpleNamespace(
            silu_mul_split_gate_gen=lambda act, gate, raw: (
                full_read("moe-shared", raw),
                act.copy_(raw[:, :1]),
                gate.copy_(raw[:, 1:2]),
            ),
            shared_gate_mul_inplace=lambda *_: None,
        ),
        raising=False,
    )
    use_aux = attention == "gdn-core"
    runner = SimpleNamespace(
        gate=linear("moe-router", 2),
        _fse_fuse_gate=False,
        layer_name="test.moe",
        _sequence_parallel_context=nullcontext,
        _maybe_dispatch=lambda _layer, x, logits: (x, logits),
        _maybe_combine=lambda shared, routed: (shared, routed),
        _shared_experts=SimpleNamespace(
            _determine_shared_experts_order=lambda _: (
                SharedExpertsOrder.MULTI_STREAM_OVERLAPPED
                if use_aux
                else SharedExpertsOrder.NO_OVERLAP
            ),
            maybe_sync_shared_experts_stream=lambda x: full_read("moe-aux", x)
            if use_aux
            else None,
        ),
    )
    runner._maybe_sync_shared_experts_stream = partial(
        MoERunner._maybe_sync_shared_experts_stream, runner
    )

    def apply_experts(*, hidden_states, router_logits, shared_experts_input, **_kwargs):
        full_read("moe-routed", hidden_states)
        assert router_logits.isfinite().all()
        return prefill._hc_prefill_shared_expert(
            shared_experts_input, shared_weight, down_weight
        ), hidden_states

    runner._apply_quant_method = apply_experts
    block = SimpleNamespace(
        layer_idx=0, experts=SimpleNamespace(is_internal_router=True)
    )

    def forward_mlp(x, **_kwargs):
        x, logits = Qwen3NextSparseMoeBlock._prepare_expert_inputs(block, x)
        layer = SimpleNamespace(ensure_moe_quant_config_init=lambda: None)
        shared, routed = MoERunner._forward_impl(runner, layer, x, logits, x)
        return model.HCTensorParallelPartial(routed, shared)

    def mix(name):
        return hidden, publish(name), injection

    layer = SimpleNamespace(
        **attn_layer,
        attn_hyper_connection=SimpleNamespace(
            mix=lambda *_args, **_kwargs: mix("attn"), _sm70_hc_prefill_gathers=True
        ),
        mlp_hyper_connection=SimpleNamespace(
            combine_and_mix=lambda *_args, **_kwargs: mix("moe"),
            _sm70_hc_prefill_gathers=True,
        ),
        _sm70_hc_ar=False,
        _sm70_hc_ll=False,
        ple=None,
        mlp=SimpleNamespace(shared_expert=None),
        _forward_mlp=forward_mlp,
        aux_hidden_state_tap=False,
    )
    monkeypatch.setattr(model, "Qwen4ExpSparseMoeBlock", SimpleNamespace)
    with peer.hc_prefill_peer_context(owner):
        model.Qwen4ExpDecoderLayer.forward(
            layer,
            hidden,
            None,
            None,
            positions,
            input_ids=None,
            query_start_loc=None,
            ngram_context=None,
            hc_sp=True,
        )
    assert events[:5] == [
        (first, "local"),
        ("attn", "wait"),
        (first, "remote"),
        (first, "remote"),
        (second, "full"),
    ]
    moe_order = (
        [("moe", "wait"), ("moe-aux", "full"), ("moe-router", "full")]
        if use_aux
        else [
            ("moe-router", "local"),
            ("moe", "wait"),
            ("moe-router", "remote"),
            ("moe-router", "remote"),
        ]
    )
    assert events[-len(moe_order) - 2 :] == [
        *moe_order,
        ("moe-routed", "full"),
        ("moe-shared", "full"),
    ]
