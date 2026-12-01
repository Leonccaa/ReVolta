# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFly2 block drafter for Hy4 Flash (AngelSlim/Hy4-flash-DFly2-B6).

Each of the three draft layers reads the KV cache of one target DSA layer at the
positions that layer's indexer selected for the row before the anchor, plus the
block's own keys (causal). The drafter keeps no KV cache of its own. After the
backbone, a hidden-state correction runs slot by slot: slot ``j`` uses the token
just drafted for slot ``j - 1`` and reads the last paired layer's context again.

Prototype: tensor parallel heads and experts follow the target; decode context
parallelism is not handled yet.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import nn

from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.fused_moe import FusedMoE
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    sharded_weight_loader,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.v1.attention.ops.dcp_alltoall import dcp_a2a_lse_reduce

from ..configs import HYV4FlashConfig
from ..sm70.kernels import is_ds_mla_cache, unpack_ds_mla_torch
from ..sm70.rotary import apply_rotary, rotary_phases
from .moe import HYV4FlashMoE

MAX_BLOCK_SLOTS = 16


@dataclass
class DFly2Config:
    hidden_size: int
    num_layers: int
    num_heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    rms_norm_eps: float
    rope_theta: float
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    routed_expert_hidden_size: int
    num_shared_experts: int
    route_norm: bool
    router_scaling_factor: float
    swiglu_limit: float
    block_size: int
    mask_token_id: int
    target_kv_layers: tuple[int, ...]
    hidden_correction_intermediate_size: int

    @classmethod
    def from_hf(cls, hf) -> "DFly2Config":
        def get(key: str, default: Any = None) -> Any:
            if isinstance(hf, dict):
                return hf.get(key, default)
            return getattr(hf, key, default)

        rope = get("rope_parameters") or {}
        config = cls(
            hidden_size=int(get("hidden_size")),
            num_layers=int(get("num_hidden_layers")),
            num_heads=int(get("num_attention_heads")),
            q_lora_rank=int(get("q_lora_rank")),
            kv_lora_rank=int(get("kv_lora_rank")),
            qk_nope_head_dim=int(get("qk_nope_head_dim")),
            qk_rope_head_dim=int(get("qk_rope_head_dim")),
            v_head_dim=int(get("v_head_dim")),
            rms_norm_eps=float(get("rms_norm_eps")),
            rope_theta=float(rope.get("rope_theta", get("rope_theta", 10000.0))),
            num_experts=int(get("num_experts")),
            num_experts_per_tok=int(get("num_experts_per_tok")),
            moe_intermediate_size=int(get("moe_intermediate_size")),
            routed_expert_hidden_size=int(get("routed_expert_hidden_size")),
            num_shared_experts=int(get("num_shared_experts")),
            route_norm=bool(get("route_norm")),
            router_scaling_factor=float(get("router_scaling_factor")),
            swiglu_limit=float(get("swiglu_limit") or 0.0),
            block_size=int(get("block_size")),
            mask_token_id=int(get("mask_token_id")),
            target_kv_layers=tuple(int(i) for i in get("target_kv_layers")),
            hidden_correction_intermediate_size=int(
                get("hidden_correction_intermediate_size")
            ),
        )
        expected = {
            "draft_mlp_type": "moe",
            "mtp_fusion": "slot0",
            "attentive_correction": True,
            "attentive_correction_block_keys": True,
            "attentive_correction_block_mode": "gated",
            "attentive_correction_block_kv_in": "hidden_embed",
            "sample_from_anchor": False,
            "enable_hidden_correction": True,
        }
        for key, value in expected.items():
            if get(key) != value:
                raise ValueError(f"DFly2 drafter expects {key}={value!r}")
        if get("attentive_correction_source_layer", -1) != -1:
            raise ValueError("DFly2 drafter expects the last layer's context")
        if config.block_size > MAX_BLOCK_SLOTS:
            raise ValueError(f"block_size must be at most {MAX_BLOCK_SLOTS}")
        return config

    # Field names that HYV4FlashMoE reads.
    @property
    def expert_hidden_dim(self) -> int:
        return self.moe_intermediate_size

    @property
    def hidden_act(self) -> str:
        return "silu"

    @property
    def sandwich_norm(self) -> bool:
        return True


@dataclass
class DraftContext:
    """One target layer's selection for each request's row before the anchor.

    ``cache`` is that layer's paged KV cache; ``slots[r, :counts[r]]`` are the
    physical cache slots the target's indexer chose for request ``r``.
    """

    cache: torch.Tensor
    slots: torch.Tensor
    counts: torch.Tensor
    # The paired target layer's DCP group; its slots are this rank's shard.
    dcp_group: Any = None


def gather_context(ctx: DraftContext, latent: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``[R, W, latent + rope]`` FP32 context keys and their ``[R, W]`` live mask."""
    page = ctx.cache.shape[1]
    live = (
        torch.arange(ctx.slots.shape[1], device=ctx.slots.device) < ctx.counts[:, None]
    )
    slots = ctx.slots.long().masked_fill(~live, 0)
    kv = ctx.cache[slots // page, slots % page]
    if is_ds_mla_cache(ctx.cache):
        kv = unpack_ds_mla_torch(kv, latent)
    return kv.float().masked_fill(~live[..., None], 0), live


def partial_latent_attention(
    q: torch.Tensor,
    ctx_kv: torch.Tensor,
    ctx_live: torch.Tensor,
    block_kv: torch.Tensor | None,
    scale: float,
    latent: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalized read and natural-log LSE over context keys (and causal block keys).

    q ``[R, S, H, D]``; ctx_kv ``[R, W, D]``; block_kv ``[R, S, D]`` or None.
    Returns ``[R, S, H, latent]`` FP32 and ``[R, S, H]``; rows with no key get
    a zero read and ``-inf``.
    """
    slots = q.shape[1]
    qf = q.float()
    logits = torch.einsum("rshd,rwd->rshw", qf, ctx_kv) * scale
    logits = logits.masked_fill(~ctx_live[:, None, None, :], -torch.inf)
    values = ctx_kv[..., :latent][:, None].expand(-1, slots, -1, -1)
    if block_kv is not None:
        blk = torch.einsum("rshd,rkd->rshk", qf, block_kv.float()) * scale
        causal = torch.ones(slots, slots, dtype=torch.bool, device=q.device).tril()
        blk = blk.masked_fill(~causal[None, :, None, :], -torch.inf)
        logits = torch.cat((logits, blk), -1)
        own = block_kv[..., :latent].float()[:, None].expand(-1, slots, -1, -1)
        values = torch.cat((values, own), 2)
    lse = torch.logsumexp(logits, -1)
    probs = torch.exp(logits - lse[..., None].clamp_min(-1e30)).nan_to_num(0.0)
    return torch.einsum("rshk,rskc->rshc", probs, values), lse


def finish_latent_attention(
    read: torch.Tensor, lse: torch.Tensor, sink: torch.Tensor, dcp_group
) -> torch.Tensor:
    """Merge DCP partials (heads gathered before) and apply the attention sink."""
    if dcp_group is not None:
        r, s, h, c = read.shape
        merged, lse = cast(
            tuple[torch.Tensor, torch.Tensor],
            dcp_a2a_lse_reduce(
                read.reshape(r * s, h, c).contiguous(),
                lse.reshape(r * s, h).contiguous(),
                dcp_group,
                return_lse=True,
                is_lse_base_on_e=True,
            ),
        )
        read = merged.float().view(r, s, -1, c)
        lse = lse.view(r, s, -1)
    weight = torch.exp(lse - torch.logaddexp(lse, sink.float().view(1, 1, -1)))
    return read * weight.nan_to_num(0.0)[..., None]


def _gather_heads(q: torch.Tensor, dcp_group) -> torch.Tensor:
    """``[R, S, H_local, D]`` -> all heads of the DCP group (as the target does)."""
    if dcp_group is None:
        return q
    r, s, h, d = q.shape
    return dcp_group.all_gather(q.reshape(r * s, h, d).contiguous(), dim=1).view(
        r, s, -1, d
    )


class DFly2MLA(nn.Module):
    """Gated MLA whose keys are the target's cached latents plus the block's own."""

    def __init__(self, cfg: DFly2Config, prefix: str) -> None:
        super().__init__()
        tp = get_tensor_model_parallel_world_size()
        self.cfg = cfg
        self.local_heads = cfg.num_heads // tp
        self.qk_head_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim
        self.scaling = self.qk_head_dim**-0.5
        d, eps = cfg.hidden_size, cfg.rms_norm_eps
        self.q_a_proj = ReplicatedLinear(d, cfg.q_lora_rank, bias=False)
        self.q_a_layernorm = RMSNorm(cfg.q_lora_rank, eps)
        self.q_b_proj = ColumnParallelLinear(
            cfg.q_lora_rank, cfg.num_heads * self.qk_head_dim, bias=False
        )
        self.kv_a_proj_with_mqa = ReplicatedLinear(
            d, cfg.kv_lora_rank + cfg.qk_rope_head_dim, bias=False
        )
        self.kv_a_layernorm = RMSNorm(cfg.kv_lora_rank, eps)
        self.kv_b_proj = ColumnParallelLinear(
            cfg.kv_lora_rank,
            cfg.num_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim),
            bias=False,
        )
        self.linear_gate = ColumnParallelLinear(
            d, cfg.num_heads * cfg.v_head_dim, bias=False
        )
        self.o_proj = RowParallelLinear(cfg.num_heads * cfg.v_head_dim, d, bias=False)
        self.post_proj_norm = RMSNorm(d, eps)
        self.learnable_sink_param = nn.Parameter(
            torch.empty(self.local_heads, dtype=torch.float32), requires_grad=False
        )
        set_weight_attrs(
            self.learnable_sink_param, {"weight_loader": sharded_weight_loader(0)}
        )
        self.register_buffer(
            "inv_freq",
            1.0
            / cfg.rope_theta
            ** (
                torch.arange(0, cfg.qk_rope_head_dim, 2, dtype=torch.float32)
                / cfg.qk_rope_head_dim
            ),
            persistent=False,
        )

    def kv_b_split(self) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.kv_b_proj.weight.view(self.local_heads, -1, self.cfg.kv_lora_rank)
        return w.split((self.cfg.qk_nope_head_dim, self.cfg.v_head_dim), dim=1)

    def forward(
        self, h: torch.Tensor, positions: torch.Tensor, ctx: DraftContext
    ) -> torch.Tensor:
        cfg = self.cfg
        r, s, d = h.shape
        flat = h.reshape(r * s, d)
        cos, sin = rotary_phases(positions.reshape(-1), self.inv_freq)
        q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(flat)[0]))[0]
        q = q.view(r * s, self.local_heads, self.qk_head_dim)
        q_nope, q_pe = q.split((cfg.qk_nope_head_dim, cfg.qk_rope_head_dim), -1)
        q_pe = apply_rotary(q_pe, cos[:, None], sin[:, None])
        w_uk, w_uv = self.kv_b_split()
        q_lat = torch.einsum("tnr,nrc->tnc", q_nope, w_uk)
        query = torch.cat((q_lat, q_pe), -1).view(r, s, self.local_heads, -1)

        kv = self.kv_a_proj_with_mqa(flat)[0]
        kv_c, k_pe = kv.split((cfg.kv_lora_rank, cfg.qk_rope_head_dim), -1)
        block = torch.cat(
            (self.kv_a_layernorm(kv_c.contiguous()), apply_rotary(k_pe, cos, sin)), -1
        ).view(r, s, -1)

        ctx_kv, ctx_live = gather_context(ctx, cfg.kv_lora_rank)
        group = ctx.dcp_group
        # Under DCP every rank reads its shard for all heads; the block's own
        # keys are counted once, on DCP rank 0.
        own = block if group is None or group.rank_in_group == 0 else None
        read, lse = partial_latent_attention(
            _gather_heads(query, group),
            ctx_kv,
            ctx_live,
            own,
            self.scaling,
            cfg.kv_lora_rank,
        )
        read = finish_latent_attention(read, lse, self.learnable_sink_param, group)
        out = torch.einsum("rshc,hvc->rshv", read.to(w_uv.dtype), w_uv)
        out = out.reshape(r * s, self.local_heads * cfg.v_head_dim)
        out = out * torch.sigmoid(self.linear_gate(flat)[0])
        out = self.o_proj(out)[0]
        return self.post_proj_norm(out).view(r, s, d)


class DFly2Layer(nn.Module):
    def __init__(self, cfg: DFly2Config, prefix: str) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = DFly2MLA(cfg, f"{prefix}.self_attn")
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = HYV4FlashMoE(
            cast(HYV4FlashConfig, cfg), quant_config=None, prefix=f"{prefix}.mlp"
        )

    def forward(
        self, h: torch.Tensor, positions: torch.Tensor, ctx: DraftContext
    ) -> torch.Tensor:
        h = h + self.self_attn(self.input_layernorm(h), positions, ctx)
        shape = h.shape
        mlp_in = self.post_attention_layernorm(h).reshape(-1, shape[-1])
        return h + self.mlp(mlp_in).view(shape)


class DFly2MTPFusion(nn.Module):
    """Adds ``gate * eh_proj([enorm(E(anchor)); hnorm(h)])`` to slot 0."""

    def __init__(self, cfg: DFly2Config) -> None:
        super().__init__()
        d = cfg.hidden_size
        self.eh_proj = ReplicatedLinear(2 * d, d, bias=False)
        self.enorm = RMSNorm(d, cfg.rms_norm_eps)
        self.hnorm = RMSNorm(d, cfg.rms_norm_eps)
        self.gate = nn.Parameter(
            torch.empty(d, dtype=torch.float32), requires_grad=False
        )

    def forward(self, anchor_embeds: torch.Tensor, prev_hidden: torch.Tensor):
        fused = self.eh_proj(
            torch.cat((self.enorm(anchor_embeds), self.hnorm(prev_hidden)), -1)
        )[0]
        return (fused.float() * self.gate).to(anchor_embeds.dtype)


class DFly2AttentiveCorrection(nn.Module):
    """Re-reads the last paired layer's context, plus a gated causal block read."""

    def __init__(self, cfg: DFly2Config) -> None:
        super().__init__()
        tp = get_tensor_model_parallel_world_size()
        self.cfg = cfg
        self.local_heads = cfg.num_heads // tp
        self.qk_head_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim
        self.scaling = self.qk_head_dim**-0.5
        d, eps = cfg.hidden_size, cfg.rms_norm_eps
        self.q_in = ReplicatedLinear(2 * d, cfg.q_lora_rank, bias=False)
        self.q_a_layernorm = RMSNorm(cfg.q_lora_rank, eps)
        self.q_b_proj = ColumnParallelLinear(
            cfg.q_lora_rank, cfg.num_heads * self.qk_head_dim, bias=False
        )
        self.kv_b_proj = ColumnParallelLinear(
            cfg.kv_lora_rank,
            cfg.num_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim),
            bias=False,
        )
        self.o_proj = RowParallelLinear(cfg.num_heads * cfg.v_head_dim, d, bias=False)
        self.kv_in = ReplicatedLinear(
            2 * d, cfg.kv_lora_rank + cfg.qk_rope_head_dim, bias=False
        )
        self.kv_a_layernorm = RMSNorm(cfg.kv_lora_rank, eps)
        self.block_gate = ColumnParallelLinear(2 * d, cfg.num_heads, bias=False)
        heads = self.local_heads
        self.learnable_sink_param = self._head_param((heads,))
        self.block_sink = self._head_param((heads,))
        self.block_rel_bias = self._head_param((heads, MAX_BLOCK_SLOTS))
        self.block_gate_bias = self._head_param((heads, MAX_BLOCK_SLOTS))
        self.register_buffer(
            "inv_freq",
            1.0
            / cfg.rope_theta
            ** (
                torch.arange(0, cfg.qk_rope_head_dim, 2, dtype=torch.float32)
                / cfg.qk_rope_head_dim
            ),
            persistent=False,
        )

    @staticmethod
    def _head_param(shape: tuple[int, ...]) -> nn.Parameter:
        param = nn.Parameter(
            torch.empty(shape, dtype=torch.float32), requires_grad=False
        )
        set_weight_attrs(param, {"weight_loader": sharded_weight_loader(0)})
        return param

    def forward(
        self,
        inputs: torch.Tensor,
        positions: torch.Tensor,
        ctx_kv: torch.Tensor,
        ctx_live: torch.Tensor,
        dcp_group=None,
    ) -> torch.Tensor:
        """inputs ``[R, k+1, 2D]`` for block slots ``0..k``; returns slot ``k``'s read.

        Slot ``k`` reads its block up to itself, so only the last row is needed.
        """
        cfg = self.cfg
        r, n, _ = inputs.shape
        flat = inputs.reshape(r * n, -1)
        cos, sin = rotary_phases(positions.reshape(-1), self.inv_freq)
        q = self.q_b_proj(self.q_a_layernorm(self.q_in(flat)[0]))[0]
        q = q.view(r, n, self.local_heads, self.qk_head_dim)[:, -1]
        q_nope, q_pe = q.split((cfg.qk_nope_head_dim, cfg.qk_rope_head_dim), -1)
        q_pe = apply_rotary(
            q_pe, cos.view(r, n, -1)[:, -1, None], sin.view(r, n, -1)[:, -1, None]
        )
        w_uk, w_uv = self._kv_b()
        query = torch.cat(
            (torch.einsum("bnr,nrc->bnc", q_nope, w_uk), q_pe), -1
        ).float()

        # Context read with the learnable sink (rows without keys read zero).
        ctx_read, ctx_lse = partial_latent_attention(
            _gather_heads(query[:, None], dcp_group),
            ctx_kv,
            ctx_live,
            None,
            self.scaling,
            cfg.kv_lora_rank,
        )
        read = finish_latent_attention(
            ctx_read, ctx_lse, self.learnable_sink_param, dcp_group
        )[:, 0]

        # Gated block read over slots 0..k (keys from kv_in of the same inputs).
        lat, k_pe = self.kv_in(flat)[0].split(
            (cfg.kv_lora_rank, cfg.qk_rope_head_dim), -1
        )
        keys = (
            torch.cat(
                (self.kv_a_layernorm(lat.contiguous()), apply_rotary(k_pe, cos, sin)),
                -1,
            )
            .view(r, n, -1)
            .float()
        )
        blk = torch.einsum("rhd,rkd->rhk", query, keys) * self.scaling
        back = (n - 1) - torch.arange(n, device=inputs.device)
        blk = blk + self.block_rel_bias.float()[:, back][None]
        total = torch.logaddexp(
            torch.logsumexp(blk, -1, keepdim=True),
            self.block_sink.float()[None, :, None],
        )
        block_read = torch.einsum(
            "rhk,rkc->rhc", torch.exp(blk - total), keys[..., : cfg.kv_lora_rank]
        )
        gate = torch.tanh(
            self.block_gate(flat.view(r, n, -1)[:, -1])[0].float()
            + self.block_gate_bias.float()[:, n - 1][None]
        )
        read = read + block_read * gate[..., None]

        out = torch.einsum("rhc,hvc->rhv", read.to(w_uv.dtype), w_uv)
        return self.o_proj(out.reshape(r, -1))[0]

    def _kv_b(self) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.kv_b_proj.weight.view(self.local_heads, -1, self.cfg.kv_lora_rank)
        return w.split((self.cfg.qk_nope_head_dim, self.cfg.v_head_dim), dim=1)


class DFly2HiddenCorrection(nn.Module):
    def __init__(self, cfg: DFly2Config) -> None:
        super().__init__()
        d, i = cfg.hidden_size, cfg.hidden_correction_intermediate_size
        self.hidden_norm = RMSNorm(d, cfg.rms_norm_eps)
        self.embed_norm = RMSNorm(d, cfg.rms_norm_eps)
        self.gate_proj = ReplicatedLinear(2 * d, i, bias=False)
        self.up_proj = ReplicatedLinear(2 * d, i, bias=False)
        self.down_proj = ReplicatedLinear(i, d, bias=False)
        self.attention = DFly2AttentiveCorrection(cfg)


class HY4DFlyDraftModel(nn.Module):
    """Weights and forward of the DFly2 drafter (no embedding or LM head)."""

    def __init__(self, hf_config, prefix: str = "") -> None:
        super().__init__()
        self.cfg = cfg = DFly2Config.from_hf(hf_config)
        self.layers = nn.ModuleList(
            DFly2Layer(cfg, f"{prefix}model.layers.{i}") for i in range(cfg.num_layers)
        )
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mtp_fusion = DFly2MTPFusion(cfg)
        self.hidden_correction = DFly2HiddenCorrection(cfg)

    def backbone(
        self,
        block_embeds: torch.Tensor,
        prev_hidden: torch.Tensor,
        positions: torch.Tensor,
        contexts: list[DraftContext],
    ) -> torch.Tensor:
        """block_embeds ``[R, S, D]`` = E([anchor, mask, ...]); prev_hidden ``[R, D]``
        is the target's last-layer output at the row before the anchor, after the
        target's final norm. Returns the final-normed ``[R, S, D]`` hidden."""
        h = block_embeds.clone()
        h[:, 0] = h[:, 0] + self.mtp_fusion(block_embeds[:, 0], prev_hidden)
        for layer, ctx in zip(self.layers, contexts):
            h = layer(h, positions, ctx)
        return self.norm(h)

    def draft(
        self,
        block_embeds: torch.Tensor,
        prev_hidden: torch.Tensor,
        anchor_ids: torch.Tensor,
        positions: torch.Tensor,
        contexts: list[DraftContext],
        embed: Callable[[torch.Tensor], torch.Tensor],
        lm_head_argmax: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Returns ``[R, block_size - 1]`` greedy draft tokens for slots 1..S-1."""
        hidden = self.backbone(block_embeds, prev_hidden, positions, contexts)
        r, s, _ = hidden.shape
        corr = self.hidden_correction
        ctx_kv, ctx_live = gather_context(contexts[-1], self.cfg.kv_lora_rank)
        # Previous token per slot: slot 0 and 1 read the anchor, slot j>1 the
        # token drafted for slot j-1.
        prev = torch.empty(r, s, dtype=torch.long, device=hidden.device)
        prev[:, :2] = anchor_ids[:, None]
        rows = []
        drafts = []
        for j in range(s):
            h_j = hidden[:, j]
            h_norm = corr.hidden_norm(h_j)
            e_norm = corr.embed_norm(embed(prev[:, j]).to(h_j.dtype))
            inputs = torch.cat((h_norm, e_norm), -1)
            rows.append(inputs)
            delta = corr.down_proj(
                F.silu(corr.gate_proj(inputs)[0]) * corr.up_proj(inputs)[0]
            )[0]
            delta = delta + corr.attention(
                torch.stack(rows, 1),
                positions[:, : j + 1],
                ctx_kv,
                ctx_live,
                contexts[-1].dcp_group,
            ).to(delta.dtype)
            if j == 0:
                continue
            token = lm_head_argmax(h_j + delta)
            drafts.append(token)
            if j + 1 < s:
                prev[:, j + 1] = token
        return torch.stack(drafts, 1)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        for name, w in weights:
            name = name.removeprefix("model.")
            if ".mlp.experts." in name:
                self._load_experts(name, w, params, loaded)
                continue
            if ".mlp.shared_experts." in name and (
                name.endswith("gate_proj.weight") or name.endswith("up_proj.weight")
            ):
                shard = 0 if "gate_proj" in name else 1
                target = name.replace(
                    "gate_proj" if shard == 0 else "up_proj", "gate_up_proj"
                )
                param = params[target]
                param.weight_loader(param, w, shard)
                loaded.add(target)
                continue
            param = params[name]
            loader = getattr(param, "weight_loader", default_weight_loader)
            loader(param, w.to(param.dtype) if param.dtype == torch.float32 else w)
            loaded.add(name)
        return loaded

    def _load_experts(self, name, w, params, loaded) -> None:
        layer = name.split(".mlp.experts.")[0]
        moe: FusedMoE = self.get_submodule(f"{layer}.mlp.experts")
        inter = self.cfg.moe_intermediate_size
        if name.endswith("gate_up_proj"):
            target = f"{layer}.mlp.experts.w13_weight"
            param = params[target]
            for e in range(w.shape[0]):
                moe.weight_loader(
                    param, w[e, :inter], target, "w1", e, return_success=False
                )
                moe.weight_loader(
                    param, w[e, inter:], target, "w3", e, return_success=False
                )
        elif name.endswith("down_proj"):
            target = f"{layer}.mlp.experts.w2_weight"
            param = params[target]
            for e in range(w.shape[0]):
                moe.weight_loader(param, w[e], target, "w2", e, return_success=False)
        else:
            raise KeyError(name)
        loaded.add(target)
