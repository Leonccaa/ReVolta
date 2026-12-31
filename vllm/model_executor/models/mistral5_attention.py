# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDP and sparse NoPE MQA for Mistral 5 Nano.

Reference: mistral/Mistral5-NemoChonk-Preview, 16916ca8, gdp.py and
sparse_mqa.py. Use ReVolta's GDN state slots and a single paged K/V/index row.
"""

import torch
from torch import nn
from torch.nn import functional as F

from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadataBuilder,
)
from vllm.v1.attention.backends.gdn_attn import (
    GDNAttentionBackend,
    GDNAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.utils import mamba_get_block_table_tensor
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.lane.scope import in_lane

from . import mistral5_sm70 as sm70
from .mistral5_moe import linear, reduce_tp, rms


def state_shapes(config, tp):
    g = config.gdp
    h = g["n_qk_heads"] // tp
    k, v = g["qk_head_dim"], g["v_head_dim"]
    width = h * (k + (k + v) * g["num_householder"])
    conv = (g["conv_kernel_size"] - 1, width)
    return (conv[::-1] if is_conv_state_dim_first() else conv), (h, v, k)


def delta_product(q, k, v, decay, beta, state):
    """Decay once, apply all reflections, then read once per token."""
    tokens, heads, steps, width = k.shape
    if q.is_cuda:
        from vllm.model_executor.layers.fla.ops.chunk import chunk_gated_delta_rule

        queries = q.new_zeros(tokens, steps, heads, width)
        queries[:, -1] = q
        g = decay.new_zeros(tokens, steps, heads)
        g[:, 0] = decay

        def expand(x):
            return x.transpose(1, 2).flatten(0, 1).unsqueeze(0).contiguous()

        out, last = chunk_gated_delta_rule(
            queries.flatten(0, 1).unsqueeze(0),
            expand(k),
            expand(v),
            g.flatten(0, 1).unsqueeze(0),
            expand(beta),
            initial_state=state.unsqueeze(0).contiguous(),
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        return out[0, steps - 1 :: steps], last[0]

    def normalize(x):
        return x.float() * torch.rsqrt(x.float().square().sum(-1, keepdim=True) + 1e-6)

    q, k = normalize(q) * width**-0.5, normalize(k)
    outputs = []
    for t in range(tokens):
        state = state * decay[t].exp()[:, None, None]
        for j in range(steps):
            key = k[t, :, j, None, :]
            error = v[t, :, j].float() - (state * key).sum(-1)
            state = state + key * (error * beta[t, :, j, None]).unsqueeze(-1)
        outputs.append((state * q[t, :, None, :]).sum(-1))
    return torch.stack(outputs).to(v.dtype), state


class GDPMetadataBuilder(GDNAttentionMetadataBuilder):
    """Keep V2 graph inputs at fixed addresses across capture and replay."""

    fast = False
    align = False

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.align = kv_cache_spec.mamba_cache_mode == "align"
        self.fast = sm70.enabled(vllm_config)
        if self.fast:
            limits = vllm_config.scheduler_config
            self.buffers = sm70.GDPBuffers(
                limits.max_num_seqs,
                limits.max_num_batched_tokens,
                self.num_spec_state_tokens + 1,
                device,
            )

    def build_for_cudagraph_capture(self, common_attn_metadata):
        return self.build(0, common_attn_metadata)

    def build(
        self,
        common_prefix_len,
        common_attn_metadata,
        num_accepted_tokens=None,
        num_decode_draft_tokens_cpu=None,
        **kwargs,
    ):
        m = common_attn_metadata
        if self.align:
            # V2 has copied the committed snapshot to this chunk's running
            # column. Earlier columns may belong to a shared prefix.
            table = mamba_get_block_table_tensor(
                m.block_table_tensor, m.seq_lens, self.kv_cache_spec, "align"
            )
            # Graph replay reads the same address as capture, even when the
            # running column changes. Reuse the GDN builder's graph buffer.
            if self.fast and m.num_reqs <= self.decode_cudagraph_max_bs:
                table = self.spec_state_indices_tensor[: m.num_reqs].copy_(table)
            m = m.replace(block_table_tensor=table)
        if self.fast:
            return self.buffers.build(
                m, num_accepted_tokens, num_decode_draft_tokens_cpu
            )
        starts = m.query_start_loc_cpu.tolist()
        rows = m.block_table_tensor.tolist()
        counts = (
            num_accepted_tokens.tolist() if num_accepted_tokens is not None else None
        )
        spans = []
        for i, (a, b) in enumerate(zip(starts, starts[1:])):
            if a == b:
                continue
            slots = rows[i]
            # Every column holds a complete convolution and recurrent snapshot.
            # Read the last committed one even on a no-draft step. Ordinary
            # decode and prefill must leave their result in column zero.
            accepted = counts[i] if counts is not None else 1
            src = slots[accepted - 1]
            if (
                num_decode_draft_tokens_cpu is None
                or num_decode_draft_tokens_cpu[i] <= 0
            ):
                spans.append((a, b, src, slots[0]))
            else:
                for t in range(a, b):
                    dst = slots[t - a]
                    spans.append((t, t + 1, src, dst))
                    src = dst
        return spans


class GDPBackend(GDNAttentionBackend):
    @staticmethod
    def get_builder_cls():
        return GDPMetadataBuilder


class GDP(nn.Module, MambaBase):
    mamba_type = MambaAttentionBackendEnum.GDN_ATTN

    def __init__(self, config, tp, prefix):
        super().__init__()
        self.prefix, self.tp = prefix, tp
        self.shapes = state_shapes(config, tp)
        self.eps = config.rms_norm_eps
        g = config.gdp
        d, h = config.hidden_size, g["n_qk_heads"]
        k, v = g["qk_head_dim"], g["v_head_dim"]
        self.steps = r = g["num_householder"]
        self.heads, self.k, self.v = h // tp, k, v
        self.sizes = (self.heads * k, self.heads * k * r, self.heads * v * r)
        for name, width in zip("qkv", (h * k, h * k * r, h * v * r)):
            setattr(self, "w" + name, linear(d, width, tp))
            setattr(self, name + "_conv1d", linear(g["conv_kernel_size"], width, tp))
        self.w_beta = linear(d, h * r, tp)
        self.w_decay = linear(d, h, tp)
        self.decay = nn.ParameterDict(
            {
                name: nn.Parameter(torch.empty(self.heads, dtype=torch.float32))
                for name in ("A_log", "dt_bias")
            }
        )
        self.wo_gate = linear(d, h * v, tp)
        self.o_norm = nn.RMSNorm(self.heads * v)
        for p in (*self.decay.values(), self.o_norm.weight):
            p.tp_axis = 0
        self.wo = linear(h * v, d, tp, 1)

    def get_attn_backend(self):
        return GDPBackend

    def get_state_shape(self):
        return self.shapes

    def get_state_dtype(self):
        return self.wq.weight.dtype, torch.float32

    def forward(self, x, positions):
        context = get_forward_context()
        metadata = context.attn_metadata
        if not metadata or context.is_dummy_run:
            return torch.zeros_like(x)
        m = metadata[self.prefix]
        if isinstance(m, sm70.GDPStep):
            return reduce_tp(self.wo(m.run(self, x, positions)), self.tp)
        conv, states = self.kv_cache
        if is_conv_state_dim_first():
            conv = conv.transpose(1, 2)
        raw = torch.cat((self.wq(x), self.wk(x), self.wv(x)), -1)
        kernels = torch.cat(
            (self.q_conv1d.weight, self.k_conv1d.weight, self.v_conv1d.weight)
        )
        decay = -self.decay["A_log"].exp() * F.softplus(
            self.w_decay(x).float() + self.decay["dt_bias"]
        )
        beta = self.w_beta(x).float().sigmoid().view(-1, self.heads, self.steps)
        result = x.new_zeros(x.size(0), self.heads, self.v)
        for start, end, src, dst in m:
            # A one-token prompt can also be scheduled as a decode.
            fresh = positions[start] == 0
            tail = conv[src].masked_fill(fresh, 0)
            history = torch.cat((tail, raw[start:end]))
            conv[dst].copy_(history[-tail.size(0) :])
            mixed = F.silu((history.unfold(0, kernels.size(1), 1) * kernels).sum(-1))
            q, k, v = mixed.split(self.sizes, -1)
            out, last = delta_product(
                q.view(-1, self.heads, self.k),
                k.view(-1, self.heads, self.steps, self.k),
                v.view(-1, self.heads, self.steps, self.v),
                decay[start:end],
                beta[start:end],
                states[src].masked_fill(fresh, 0),
            )
            result[start:end] = out
            states[dst].copy_(last)
        gated = result * F.silu(self.wo_gate(x)).view_as(result)
        normed = rms(gated, self.o_norm.weight.view(self.heads, self.v), self.eps)
        return reduce_tp(self.wo(normed.flatten(1)), self.tp)


class SparseBuilder(AttentionMetadataBuilder):
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        return common_attn_metadata


class SparseBackend(AttentionBackend):
    @staticmethod
    def get_name():
        return "MISTRAL5_MQA"

    @staticmethod
    def get_builder_cls():
        return SparseBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks, block_size, num_kv_heads, head_size, cache_dtype_str="auto"
    ):
        return num_blocks, block_size, 2 * head_size


class Indexer(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.hidden_size
        idx = config.dsa
        self.width, self.heads = idx["head_dim"], idx["n_heads"]
        self.q_input_norm = nn.LayerNorm(d, eps=idx["norm_eps"])
        self.k_norm = nn.LayerNorm(self.width, eps=idx["norm_eps"])
        self.wq_b = linear(d, self.width * self.heads)
        self.wk = linear(d, self.width)
        self.weights_proj = linear(d, self.heads)

    def select(self, x, keys, mask, topk):
        q = self.wq_b(self.q_input_norm(x)).view(-1, self.heads, self.width)
        hits = (q.float() @ keys.float().T).relu()
        scores = (hits * self.weights_proj(x).float().unsqueeze(-1)).sum(1)
        return self.select_indices(scores.masked_fill(mask, -torch.inf), topk)

    @staticmethod
    def select_indices(scores, topk):
        # Tied ReLU scores must pick the same tokens with or without graph
        # padding. Stable descending order gives earlier positions priority.
        ids = scores.argsort(dim=-1, descending=True, stable=True)
        return ids[:, :topk].contiguous()


def pack_int8(parts):
    # Three independent per-token maxima (K, V, index), padded to the
    # planner's eight scale bytes. Store maxima in the source precision
    # so very small values survive division by 127.
    maxima = torch.cat([x.abs().amax(-1, keepdim=True) for x in parts], -1)
    values = [
        (x.float() * (127.0 / scale.float().clamp_min(1e-12))).round().to(torch.int8)
        for x, scale in zip(parts, maxima.split(1, -1))
    ]
    scales = F.pad(maxima.half(), (0, 1)).view(torch.int8)
    return torch.cat([*values, scales], -1)


def unpack_int8(rows, widths):
    scales = rows[:, -8:].view(torch.float16).float() / 127
    return tuple(
        (x.float() * scales[:, i : i + 1]).half()
        for i, x in enumerate(rows[:, :-8].split(widths, -1))
    )


class SparseMQA(nn.Module, AttentionLayerBase):
    def __init__(self, config, tp, prefix):
        super().__init__()
        self.prefix, self.tp = prefix, tp
        d, heads = config.hidden_size, config.num_attention_heads
        self.width = w = config.head_dim
        self.heads = heads // tp
        self.topk = config.dsa["topk"]
        self.wq = linear(d, heads * w, tp)
        self.wk = linear(d, w)
        self.wv = linear(d, w)
        self.wo = linear(heads * w, d, tp, 1)
        self.indexer = Indexer(config)
        self.host_history = None
        self.host_hot = None

    def bind_host_kv(self):
        from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

        self.host_hot = None
        pages, block, _ = self.kv_cache.shape
        storage = torch.empty(
            (pages, block, 2 * self.width),
            dtype=torch.int8,
            device="cpu",
            pin_memory=True,
        )
        storage[0].zero_()
        # The UVA view retains storage until clear_layer_kv_caches drops it.
        self.host_history = get_accelerator_view_from_cpu_tensor(storage)

    def get_attn_backend(self):
        return SparseBackend

    def get_kv_cache_spec(self, vllm_config):
        # This backend owns the whole row, including its scale bytes.
        int8 = vllm_config.cache_config.cache_dtype in ("int8", "int8_per_token_head")
        return FullAttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=1,
            head_size=self.width + self.indexer.width // 2 + (4 if int8 else 0),
            dtype=torch.int8 if int8 else self.wq.weight.dtype,
        )

    def _write_kv(self, x, m, start=0):
        n = m.num_actual_tokens - start
        x = x[start:]
        parts = (self.wk(x), self.wv(x), self.indexer.k_norm(self.indexer.wk(x)))
        cache = self.kv_cache
        rows = pack_int8(parts) if cache.dtype == torch.int8 else torch.cat(parts, -1)
        slots = m.slot_mapping[start : m.num_actual_tokens].long()
        valid = slots >= 0
        slots = slots[valid]
        addr = (slots // cache.size(1), slots % cache.size(1))
        rows = rows[:n][valid]
        if self.host_history is not None:
            if self.host_hot is None:
                self.host_history[addr] = rows[:, :512]
            else:
                self.host_hot.write_rows(rows[:, :512], slots, fresh=in_lane())
            rows = rows[:, 512:]
        cache[addr] = rows

    def forward_kv_only(self, x):
        context = get_forward_context()
        if context.attn_metadata and not context.is_dummy_run:
            m = context.attn_metadata[self.prefix]
            if not m.is_dummy_batch:
                self._write_kv(x, m)

    def _attend(self, q, keys, values, mask):
        logits = (q.float() @ keys.transpose(-1, -2)) * self.width**-0.5
        probs = logits.masked_fill(mask[:, None, :], -torch.inf).softmax(-1)
        return probs @ values

    def forward(self, x, positions):
        context = get_forward_context()
        metadata = context.attn_metadata
        if not metadata or context.is_dummy_run:
            return torch.zeros_like(x)
        m = metadata[self.prefix]
        native = hasattr(self, "packed")
        if native:
            from .mistral5_paged import paged_decode

            if m.max_query_len <= 4:
                return reduce_tp(self.wo(paged_decode(self, x, m)), self.tp)
        if m.is_dummy_batch:
            return torch.zeros_like(x)
        starts = m.query_start_loc_cpu.tolist()
        result = x.new_zeros((len(x), self.heads, self.width))
        # V2 sorts requests by query length. Keep leading decode/verify rows
        # on the hot pool even when a prefix miss needs a prefill in this step.
        # Their original offsets and page tables are already correct.
        cut = 0
        if native and self.host_hot is not None:
            for start, end in zip(starts, starts[1:]):
                if end - start > 4:
                    break
                cut = end
        # A short request can share a page first populated by the long
        # prefill in this very batch. Publish it before the paged read.
        self._write_kv(x, m, cut)
        if cut:
            result[:cut] = paged_decode(self, x[:cut], m).view_as(result[:cut])
        q = self.wq(x[cut:]).view(-1, self.heads, self.width)
        cache = self.kv_cache
        quantized = cache.dtype == torch.int8
        block = cache.size(1)
        for i, length in enumerate(m.seq_lens.tolist()):
            start, end = starts[i : i + 2]
            if end <= cut or start == end:
                continue
            pages = m.block_table_tensor[i, : (length + block - 1) // block].long()
            history = cache[pages].flatten(0, 1)
            if self.host_history is not None:
                # Prefill reuses the same history for all queries in the chunk.
                kv = self.host_history[pages].flatten(0, 1)
                history = torch.cat((kv, history), dim=-1)
            # The queries are the last (end - start) positions of this
            # sequence. Up to topk visible tokens, no key can be pruned,
            # even if the chunk ends in the sparse region.
            dense_end = min(end, max(start, end - length + self.topk))
            if native:
                s = slice(start, end)
                result[s] = sm70.prefill_attention(
                    self,
                    x[s],
                    q[start - cut : end - cut],
                    history,
                    positions[s],
                    dense_end - start,
                )
                continue
            history = history[:length]
            widths = (self.width, self.width, self.indexer.width)
            k, v, index = (
                unpack_int8(history, widths) if quantized else history.split(widths, -1)
            )
            offsets = torch.arange(length, device=x.device)
            if start < dense_end:
                keys, values = k[: self.topk].float(), v[: self.topk].float()
                for j in range(start, dense_end, 256):
                    s = slice(j, min(j + 256, dense_end))
                    mask = offsets[None, : self.topk] > positions[s, None]
                    result[s] = self._attend(q[s], keys, values, mask)
            # Sparse rows gather a separate set of keys and values per query.
            for j in range(dense_end, end, 32):
                s = slice(j, min(j + 32, end))
                mask = offsets[None, :] > positions[s, None]
                ids = self.indexer.select(x[s], index, mask, self.topk)
                result[s] = self._attend(
                    q[s], k[ids].float(), v[ids].float(), mask.gather(1, ids)
                )
        return reduce_tp(self.wo(result.flatten(1)), self.tp)
