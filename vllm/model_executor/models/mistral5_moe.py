# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral 5 Nano latent MoE. Keep both expert projections packed on Volta."""

import torch
from torch import nn
from torch.nn import functional as F

from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.triton_utils import tl, triton

from . import mistral5_sm70 as sm70


def reduce_tp(x, tp):
    return tensor_model_parallel_all_reduce(x) if tp > 1 else x


def linear(inputs, outputs, tp=1, axis=0):
    """Partition a linear weight along the output (0) or input (1) axis."""
    size = [outputs, inputs]
    size[axis] //= tp
    layer = sm70.Projection(size[1], size[0], bias=False)
    if tp > 1:
        layer.weight.tp_axis = axis
    return layer


def rms(x, weight, eps):
    return (F.rms_norm(x.float(), (x.size(-1),), eps=eps) * weight.float()).to(x.dtype)


def relu2(x, clamp):
    return (clamp * torch.tanh(x.float() / clamp)).relu().square().to(x.dtype)


@triton.jit
def _mx_gemv(
    X,
    W,
    S,
    Ids,
    Out,
    TOPK: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    # One program processes ROWS output channels for a single assignment.
    pair = tl.program_id(1)
    expert = tl.load(Ids + pair).to(tl.int64)
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK)
    matrix_row = expert * N + rows
    byte = tl.load(
        W + matrix_row[:, None] * (K // 2) + cols[None, :] // 2, cols[None, :] < K, 0
    ).to(tl.int32)
    code = (byte >> (4 * (cols[None, :] % 2))) & 15
    # E2M1 has magnitude levels 0, .5, 1, 1.5, 2, 3, 4, 6.
    mag = code & 7
    value = tl.where(mag < 4, mag * 0.5, tl.where(mag < 6, mag - 2.0, 2.0 * mag - 8.0))
    value = tl.where(code < 8, value, -value)
    scale = tl.load(
        S + matrix_row[:, None] * (K // 32) + cols[None, :] // 32,
        cols[None, :] < K,
        127,
    )
    x = tl.load(X + pair // TOPK * K + cols, cols < K, 0).to(tl.float32)
    y = tl.sum(value * tl.exp2(scale.to(tl.float32) - 127.0) * x[None, :], axis=1)
    tl.store(Out + pair * N + rows, y)


class PackedLinear(nn.Module):
    def __init__(self, experts, out_dim, in_dim, axis):
        super().__init__()
        self.axis = axis
        for name, block in (("weight", 2), ("weight_scale", 32)):
            param = torch.empty(experts, out_dim, in_dim // block, dtype=torch.uint8)
            self.register_parameter(name, nn.Parameter(param, requires_grad=False))

    def forward(self, x, ids):
        n, k = self.weight.size(1), x.size(-1)
        topk = ids.numel() // x.size(0)
        out = x.new_empty(ids.numel(), n)
        if x.is_cuda:
            _mx_gemv[(n // 4, ids.numel())](
                x.contiguous(),
                self.weight,
                self.weight_scale,
                ids.contiguous(),
                out,
                topk,
                n,
                k,
                triton.next_power_of_2(k),
                4,
            )
        else:
            # Reference path for CPU checkpoint and sharding tests.
            lut = x.new_tensor(
                [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]
            )
            for i in ids.unique().tolist():
                rows = (ids.flatten() == i).nonzero().flatten()
                w = self.weight[i]
                codes = torch.stack((w & 15, w >> 4), -1).long().view(n, -1, 32)
                scales = torch.exp2(self.weight_scale[i].float() - 127)
                dense = (lut[codes] * scales.unsqueeze(-1)).view(n, k)
                out[rows] = F.linear(x[rows // topk].float(), dense).to(x.dtype)
        return out


class FeedForward(nn.Module):
    def __init__(self, config, width, tp):
        super().__init__()
        self.w1 = linear(config.hidden_size, width, tp)
        self.w2 = linear(width, config.hidden_size, tp, 1)
        self.clamp = config.squared_relu_tanh_clamp_scale
        self.tp = tp

    def forward(self, x):
        return reduce_tp(self.w2(relu2(self.w1(x), self.clamp)), self.tp)


class Experts(nn.Module):
    def __init__(self, config, tp):
        super().__init__()
        moe = config.moe
        count = moe["num_experts"]
        dim = moe["expert_latent_dim"]
        width = moe["expert_hidden_dim"] // tp
        self.w1 = PackedLinear(count, width, dim, 0)
        self.w2 = PackedLinear(count, dim, width, 1)
        self.topk = moe["num_experts_per_tok"]
        self.scale = moe["routed_scale"]
        self.clamp = config.squared_relu_tanh_clamp_scale
        self.tp = tp

    def route(self, logits, bias):
        scores = logits.float().sigmoid()
        ids = (scores + bias).topk(self.topk, dim=-1).indices
        weights = scores.gather(1, ids)
        weights = weights / weights.sum(-1, keepdim=True) * self.scale
        return ids, weights

    def forward(self, x, logits, bias):
        if hasattr(self.w1, "global_scale"):
            partial = sm70.latent_moe(self, x, logits, bias)
            return reduce_tp(partial, self.tp).to(x.dtype)
        ids, weights = self.route(logits, bias)
        hidden = relu2(self.w1(x, ids), self.clamp)
        y = self.w2(hidden, ids).view(*ids.shape, -1)
        partial = (y * weights.unsqueeze(-1)).sum(1)
        return reduce_tp(partial, self.tp).to(x.dtype)
