# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional Nano TP4 kernels. Build csrc/mistral5_sm70 into the vllm package."""

from functools import cache
from importlib import import_module

import torch
from torch import nn
from torch.nn import functional as F

from vllm.triton_utils import tl, triton


@cache
def native():
    return import_module("vllm._mistral5_sm70")


def enabled(config):
    options = getattr(config, "additional_config", None)
    return isinstance(options, dict) and options.get("mistral5_sm70") is True


class Projection(nn.Linear):
    skinny = False

    def forward(self, x):
        return project(x, self.weight) if self.skinny else F.linear(x, self.weight)


def project(x, w):
    m, k = x.shape
    n = w.shape[0]
    if m > 16 or n < 128 or not x.is_cuda:
        return F.linear(x, w)
    out = x.new_empty(m, n)
    splits = 4 if n <= 1536 and k >= 1024 else 1
    workspace = x.new_empty(splits * m * n if splits > 1 else 0, dtype=torch.float32)
    torch.ops._C.fp16_skinny_gemm_sm70_out(out, x, w, None, workspace, 1, 2, 4, splits)
    return out


def combine(*layers):
    # Preserve the original names and sharded parameter views for weight reload.
    weights = [layer.weight for layer in layers]
    packed = torch.cat([w.detach() for w in weights])
    for w, view in zip(weights, packed.split([w.shape[0] for w in weights])):
        w.data = view
    return packed


def prepare(model):
    from vllm._sm70_ops import has_fp16_skinny_gemm
    from vllm.logger import init_logger

    from .mistral5_attention import GDP

    if not has_fp16_skinny_gemm():
        raise RuntimeError("Missing SM70 skinny GEMM")
    ops = native()
    for layer in model.modules():
        if isinstance(layer, Projection):
            layer.skinny = True
    for block in model.layers:
        a = block.attention
        if isinstance(a, GDP):
            a.packed = combine(a.wq, a.wk, a.wv, a.wo_gate, a.w_decay, a.w_beta)
            a.filters = combine(a.q_conv1d, a.k_conv1d, a.v_conv1d)
        else:
            if (a.heads, a.width, a.indexer.heads, a.indexer.width, a.topk) != (
                4,
                256,
                4,
                128,
                2048,
            ):
                raise ValueError("Unsupported Nano SM70 attention shape")
            a.packed = combine(a.wq, a.wk, a.wv, a.indexer.wk)
        if block.ffn_type == "E":
            block.shortcut_weights = combine(block.routed_expert_down_proj, block.gate)
            for p in (block.experts.w1, block.experts.w2):
                p.register_buffer(
                    "global_scale", ops.pack(p.weight, p.weight_scale), persistent=False
                )
    init_logger(__name__).info(
        "Nano SM70 prepacked %d blocks (FP16 skinny, GDP, MXFP4 QPN)", len(model.layers)
    )


def prefill_attention(layer, x, q, history, positions, dense):
    """Attend one request's rows; the first ``dense`` see at most topk tokens.

    ``history`` holds packed INT8 rows from position 0, in whole KV blocks.
    """
    ops = native()
    k, v, index, maxima = history.split([256, 256, 128, 8], -1)
    k, v = k.contiguous(), v.contiguous()
    ks, vs, scale, _ = (maxima.view(torch.float16).float() / 127).T.contiguous()
    pos = positions.int()
    out = []
    if dense:
        out.append(ops.attend(q[:dense], k, v, ks, vs, pos[:dense], None))
    if dense < x.shape[0]:
        x, q, pos = x[dense:], q[dense:], pos[dense:]
        idx = layer.indexer
        query = idx.wq_b(idx.q_input_norm(x)).view(-1, 4, 128)
        # The common factor keeps FP16 scores in range without reordering them.
        weights = idx.weights_proj(x).float() * 512**-0.5
        scales = scale[:, None].repeat(1, 2)
        ids = ops.select_tokens(query, index.contiguous(), scales, weights, pos)
        out.append(ops.attend(q, k, v, ks, vs, pos, ids))
    return torch.cat(out)


def latent_moe(layer, x, logits, bias):
    a, b = layer.w1, layer.w2
    if x.shape[0] <= 64:
        ids = x.new_empty((x.shape[0], layer.topk), dtype=torch.int32)
        weights = torch.empty_like(ids, dtype=torch.float32)
        router = logits.float().contiguous()
    else:
        ids, weights = layer.route(logits, bias)
        ids = ids.int()
        router = None
    return native().moe(
        x.contiguous(),
        a.weight,
        a.weight_scale,
        a.global_scale,
        b.weight,
        b.weight_scale,
        b.global_scale,
        ids,
        weights,
        router,
        bias,
        layer.scale,
        layer.clamp,
    )


@triton.jit
def _snapshot_indices(Starts, Drafts, Dest, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    first = tl.load(Starts + row)
    end = tl.load(Starts + row + 1)
    draft = tl.load(Drafts + row) > 0
    for i in range(first, end, 128):
        t = i + tl.arange(0, 128)
        dst = row * WIDTH + tl.where(draft, t - first, 0)
        tl.store(Dest + t, tl.where(draft | (t == end - 1), dst, -1), t < end)


@triton.jit
def _move_state(
    Conv,
    State,
    TempConv,
    TempState,
    Starts,
    Table,
    Accepted,
    Drafts,
    Positions,
    table_stride,
    conv_stride,
    state_stride,
    WIDTH: tl.constexpr,
    C: tl.constexpr,
    S: tl.constexpr,
    CHANNEL_FIRST: tl.constexpr,
    SAVE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # ReVolta interleaves padded state pages. The 1Cat kernels expect two
    # compact arrays with the conv taps adjacent, and take one slot per row.
    row = tl.program_id(1)
    col = tl.program_id(2)
    first = tl.load(Starts + row)
    length = tl.load(Starts + row + 1) - first
    accepted = tl.load(Accepted + row)
    if (length <= 0) | ((accepted <= 0) & SAVE):
        return
    if SAVE:
        count = tl.where(tl.load(Drafts + row) > 0, length, 1)
        if col >= count:
            return
        src = col
    else:
        src = tl.maximum(accepted - 1, 0)
    page = tl.load(Table + row * table_stride + src).to(tl.int64)
    tmp = row * WIDTH + col
    reset = (tl.load(Positions + first) == 0) | (accepted == 0)
    block = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    if block < tl.cdiv(3 * C, BLOCK):
        i = block * BLOCK + lane
        j = i if CHANNEL_FIRST else (i % 3) * C + i // 3
        external = Conv + page * conv_stride + j
        internal = TempConv + tmp * (3 * C) + i
        if SAVE:
            tl.store(external, tl.load(internal, i < 3 * C, 0.0), i < 3 * C)
        else:
            x = tl.load(external, (i < 3 * C) & ~reset, 0.0)
            tl.store(internal, x, i < 3 * C)
    else:
        i = (block - tl.cdiv(3 * C, BLOCK)) * BLOCK + lane
        external_s = State + page * state_stride + i
        internal_s = TempState + tmp * S + i
        if SAVE:
            tl.store(external_s, tl.load(internal_s, i < S, 0.0), i < S)
        else:
            y = tl.load(external_s, (i < S) & ~reset, 0.0)
            tl.store(internal_s, y, i < S)


class GDPBuffers:
    def __init__(self, rows, tokens, width, device):
        self.width = width
        self.accepted = torch.empty(rows, dtype=torch.int32, device=device)
        self.drafts = torch.empty_like(self.accepted)
        self.slots = torch.arange(rows, dtype=torch.int32, device=device)
        self.verify_slots = self.slots * width
        self.dest = self.accepted.new_empty(tokens)

    def build(self, m, accepted, drafts):
        n = m.num_reqs
        counts = self.accepted[:n]
        flags = self.drafts[:n]
        if m.is_dummy_batch:
            counts.zero_()
        elif accepted is None:
            counts.fill_(1)
        else:
            counts.copy_(accepted)
        if drafts is None:
            flags.zero_()
        else:
            flags.copy_(drafts, non_blocking=True)
        # A long pure prefill uses the parallel chunk path. The decision only
        # reads scheduler-owned host metadata, never a device counter.
        verify = self.width > 1 and (
            m.max_query_len <= self.width
            or (drafts is not None and bool((drafts > 0).any()))
        )
        slots = self.verify_slots if verify else self.slots
        dest = None
        if verify:
            dest = self.dest[: m.num_actual_tokens]
            _snapshot_indices[(n,)](m.query_start_loc, flags, dest, self.width)
        return GDPStep(m, counts, flags, slots[:n], dest, self.width if verify else 1)


class GDPStep:
    def __init__(self, m, accepted, drafts, slots, dest, width):
        self.starts = m.query_start_loc
        self.table = m.block_table_tensor
        self.accepted = accepted
        self.drafts = drafts
        self.width = width
        self.slots = slots
        self.dest = dest

    def run(self, layer, x, positions):
        conv, state = layer.kv_cache
        rows = self.slots.numel()
        c = sum(layer.sizes)
        s = layer.heads * layer.v * layer.k
        n = rows * self.width
        history = conv.new_empty((n, c, 3))
        recurrent = state.new_empty((n, layer.heads, layer.v, layer.k))
        projection = project(x, layer.packed)

        def move(save):
            blocks = triton.cdiv(3 * c, 512) + triton.cdiv(s, 512)
            _move_state[(blocks, rows, self.width if save else 1)](
                conv,
                state,
                history,
                recurrent,
                self.starts,
                self.table,
                self.accepted,
                self.drafts,
                positions,
                self.table.stride(0),
                conv.stride(0),
                state.stride(0),
                self.width,
                c,
                s,
                conv.shape[-1] == 3,
                save,
                512,
            )

        move(False)
        result = native().gdp(
            projection,
            layer.filters,
            layer.decay["A_log"],
            layer.decay["dt_bias"],
            layer.o_norm.weight,
            history,
            recurrent,
            self.starts,
            self.slots,
            self.dest,
            layer.eps,
        )
        move(True)
        return result
