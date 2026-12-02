# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the DFly2 drafter module (shapes, attention, chain, loading)."""

from typing import Any

import pytest
import torch
from torch.nn import functional as F

from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.fused_moe import UnquantizedFusedMoEMethod
from vllm.model_executor.layers.fused_moe.config import FUSED_MOE_UNQUANTIZED_CONFIG
from vllm.models.hy_v4_flash.nvidia.dfly2 import (
    DraftContext,
    HY4DFlyDraftModel,
    gather_context,
)
from vllm.utils.torch_utils import set_default_torch_dtype

pytestmark = pytest.mark.skip_global_cleanup


@pytest.fixture
def torch_experts(monkeypatch):
    def apply(self, layer, x, topk_weights, topk_ids, **kwargs):
        w13 = layer.w13_weight[topk_ids.long()]
        w2 = layer.w2_weight[topk_ids.long()]
        gate, up = torch.einsum("tkih,th->tki", w13, x).chunk(2, dim=-1)
        limit = layer.swiglu_limit
        act = F.silu(gate.clamp(max=limit)) * up.clamp(-limit, limit)
        routed = torch.einsum("tkhi,tki->tkh", w2, act)
        return (routed * topk_weights.unsqueeze(-1)).sum(1).to(x.dtype)

    monkeypatch.setattr(
        UnquantizedFusedMoEMethod,
        "get_fused_moe_quant_config",
        lambda self, layer: FUSED_MOE_UNQUANTIZED_CONFIG,
    )
    monkeypatch.setattr(UnquantizedFusedMoEMethod, "is_monolithic", False)
    monkeypatch.setattr(UnquantizedFusedMoEMethod, "apply", apply)


HF: dict[str, Any] = dict(
    hidden_size=32,
    num_hidden_layers=3,
    num_attention_heads=2,
    q_lora_rank=16,
    kv_lora_rank=16,
    qk_nope_head_dim=8,
    qk_rope_head_dim=8,
    v_head_dim=16,
    rms_norm_eps=1e-5,
    rope_parameters={"rope_theta": 1e7, "mrope_section": [2, 1, 1]},
    num_experts=4,
    num_experts_per_tok=2,
    moe_intermediate_size=16,
    routed_expert_hidden_size=16,
    num_shared_experts=1,
    route_norm=True,
    router_scaling_factor=3.998,
    swiglu_limit=10.0,
    block_size=4,
    mask_token_id=9,
    target_kv_layers=[1, 3, 5],
    hidden_correction_intermediate_size=24,
    draft_mlp_type="moe",
    mtp_fusion="slot0",
    attentive_correction=True,
    attentive_correction_block_keys=True,
    attentive_correction_block_mode="gated",
    attentive_correction_block_kv_in="hidden_embed",
    attentive_correction_source_layer=-1,
    sample_from_anchor=False,
    enable_hidden_correction=True,
)


def _model() -> HY4DFlyDraftModel:
    torch.manual_seed(0)
    with set_default_torch_dtype(torch.float32):
        model = HY4DFlyDraftModel(HF)
    for name, p in model.named_parameters():
        with torch.no_grad():
            if name.endswith("expert_bias"):
                p.zero_()
            elif "norm" in name:
                p.fill_(1.0)
            else:
                p.normal_(0, 0.2)
    return model


def _contexts(reqs: int, width: int = 5):
    latent = HF["kv_lora_rank"] + HF["qk_rope_head_dim"]
    torch.manual_seed(1)
    out = []
    for _ in range(3):
        cache = torch.randn(4, 8, latent)
        slots = torch.randint(0, 32, (reqs, width), dtype=torch.int32)
        counts = torch.tensor([width, 2][:reqs], dtype=torch.int32)
        out.append(DraftContext(cache, slots, counts))
    return out


@torch.inference_mode()
def test_gather_context_masks_padding():
    ctx = _contexts(2)[0]
    kv, live = gather_context(ctx, HF["kv_lora_rank"])
    assert kv.shape == (2, 5, 24) and live.tolist()[1] == [True, True] + [False] * 3
    page = ctx.cache.shape[1]
    s = ctx.slots[0, 3].item()
    assert torch.equal(kv[0, 3], ctx.cache[s // page, s % page].float())
    assert kv[1, 4].abs().sum() == 0


@torch.inference_mode()
def test_mla_block_is_causal_and_reads_context(cpu_vllm, torch_experts):
    model = _model()
    attn = model.layers[0].self_attn
    ctxs = _contexts(2)
    h = torch.randn(2, 4, 32)
    pos = torch.arange(10, 14).repeat(2, 1)
    base = attn(h, pos, ctxs[0])
    # Changing a later slot must not change earlier slots.
    h2 = h.clone()
    h2[:, 3] += 1.0
    out2 = attn(h2, pos, ctxs[0])
    torch.testing.assert_close(out2[:, :3], base[:, :3])
    assert not torch.allclose(out2[:, 3], base[:, 3])
    # Changing a selected context row changes the output; an unselected one does not.
    ctx = ctxs[0]
    page = ctx.cache.shape[1]
    used = {int(s) for r in range(2) for s in ctx.slots[r, : ctx.counts[r]]}
    unused = next(s for s in range(32) if s not in used)
    cache = ctx.cache.clone()
    cache[unused // page, unused % page] += 5.0
    same = attn(h, pos, DraftContext(cache, ctx.slots, ctx.counts))
    torch.testing.assert_close(same, base)
    s = int(ctx.slots[0, 0])
    cache[s // page, s % page] += 5.0
    moved = attn(h, pos, DraftContext(cache, ctx.slots, ctx.counts))
    assert not torch.allclose(moved[0], base[0])


@torch.inference_mode()
def test_draft_chain_feeds_previous_drafts(cpu_vllm, torch_experts):
    model = _model()
    vocab = 16
    table = torch.randn(vocab, 32)
    seen = []

    def embed(ids):
        seen.append(ids.clone())
        return table[ids]

    head = torch.randn(vocab, 32)

    def argmax(h):
        return (h @ head.T).argmax(-1)

    reqs = 2
    anchors = torch.tensor([3, 7])
    block = table[
        torch.tensor([[a] + [HF["mask_token_id"]] * 3 for a in anchors.tolist()])
    ]
    with set_forward_context(None, cpu_vllm):
        drafts = model.draft(
            block,
            torch.randn(reqs, 32),
            anchors,
            torch.arange(20, 24).repeat(reqs, 1),
            _contexts(reqs),
            embed,
            argmax,
        )
    assert drafts.shape == (reqs, 3)
    # Slots 0 and 1 use the anchor; slot j > 1 uses the draft for slot j - 1.
    assert torch.equal(seen[0], anchors) and torch.equal(seen[1], anchors)
    assert torch.equal(seen[2], drafts[:, 0]) and torch.equal(seen[3], drafts[:, 1])
    with set_forward_context(None, cpu_vllm):
        again = model.draft(
            block,
            torch.randn(reqs, 32) * 0,
            anchors,
            torch.arange(20, 24).repeat(reqs, 1),
            _contexts(reqs),
            embed,
            argmax,
        )
    assert again.shape == drafts.shape


@torch.inference_mode()
def test_load_weights_maps_stacked_experts(cpu_vllm, torch_experts):
    model = _model()
    e, inter, hid = HF["num_experts"], HF["moe_intermediate_size"], 16
    gate_up = torch.randn(e, 2 * inter, hid)
    down = torch.randn(e, hid, inter)
    shared_gate = torch.randn(16, 32)
    shared_up = torch.randn(16, 32)
    sink = torch.randn(2)
    loaded = model.load_weights(
        [
            ("model.layers.1.mlp.experts.gate_up_proj", gate_up),
            ("model.layers.1.mlp.experts.down_proj", down),
            ("model.layers.1.mlp.shared_experts.gate_proj.weight", shared_gate),
            ("model.layers.1.mlp.shared_experts.up_proj.weight", shared_up),
            ("model.layers.1.self_attn.learnable_sink_param", sink.bfloat16()),
            ("model.mtp_fusion.gate", torch.ones(32).bfloat16()),
        ]
    )
    moe = model.layers[1].mlp.experts
    torch.testing.assert_close(moe.w13_weight.data, gate_up)
    torch.testing.assert_close(moe.w2_weight.data, down)
    shared = model.layers[1].mlp.shared_experts.gate_up_proj.weight.data
    torch.testing.assert_close(shared, torch.cat((shared_gate, shared_up)))
    attn = model.layers[1].self_attn
    assert attn.learnable_sink_param.dtype == torch.float32
    torch.testing.assert_close(attn.learnable_sink_param, sink.bfloat16().float())
    assert model.mtp_fusion.gate.dtype == torch.float32
    assert "layers.1.mlp.experts.w13_weight" in loaded


@torch.inference_mode()
def test_sharded_partials_merge_to_the_full_read():
    from vllm.models.hy_v4_flash.nvidia.dfly2 import (
        finish_latent_attention,
        partial_latent_attention,
    )

    torch.manual_seed(3)
    q = torch.randn(2, 4, 3, 24)
    ctx = torch.randn(2, 10, 24)
    live = torch.ones(2, 10, dtype=torch.bool)
    live[1, 6:] = False
    block = torch.randn(2, 4, 24)
    sink = torch.randn(3)
    full = finish_latent_attention(
        *partial_latent_attention(q, ctx, live, block, 0.2, 16), sink, None
    )
    # Two DCP shards: rank 0 owns the even context keys and the block keys.
    shards = [
        partial_latent_attention(q, ctx[:, 0::2], live[:, 0::2], block, 0.2, 16),
        partial_latent_attention(q, ctx[:, 1::2], live[:, 1::2], None, 0.2, 16),
    ]
    lse = torch.logaddexp(shards[0][1], shards[1][1])
    read = sum(r * torch.exp(part - lse)[..., None] for r, part in shards)
    torch.testing.assert_close(finish_latent_attention(read, lse, sink, None), full)


def test_rows_without_keys_read_zero():
    from vllm.models.hy_v4_flash.nvidia.dfly2 import (
        finish_latent_attention,
        partial_latent_attention,
    )

    q = torch.randn(1, 1, 2, 24)
    read, lse = partial_latent_attention(
        q, torch.randn(1, 3, 24), torch.zeros(1, 3, dtype=torch.bool), None, 0.2, 16
    )
    out = finish_latent_attention(read, lse, torch.zeros(2), None)
    assert torch.isneginf(lse).all() and out.abs().sum() == 0
