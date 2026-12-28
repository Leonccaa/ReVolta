# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The optional 1CatRT NVFP4 expert prefill against a dense FP32 reference."""

import pytest
import torch

from vllm import _sm70_ops as sm70_ops

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or sm70_ops.onecat_sm70(0) is None,
    reason="needs an SM70 GPU and the optional _onecat_sm70 extension",
)
E = 24
FP4 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def experts(n, k):
    """Random checkpoint weights: 4-bit codes [E, N, K] and FP8 scales."""
    codes = torch.randint(0, 16, (E, n, k), dtype=torch.uint8, device="cuda")
    scales = torch.randint(88, 120, (E, n, k // 16), dtype=torch.uint8, device="cuda")
    values = torch.tensor(FP4 + [-v for v in FP4], device="cuda")[codes.int()]
    scale = scales.view(torch.float8_e4m3fn).float()
    return codes, scales, values * scale.repeat_interleave(16, -1)


def pack(codes, scales, gated):
    weights, raw = [], []
    for c, s in zip(codes, scales):
        fp16 = s.view(torch.float8_e4m3fn).half().T.contiguous()
        w, q, _ = sm70_ops.nvfp4_sm70_prepare(c.T.contiguous(), fp16, 16, gated)
        weights.append(w)
        raw.append(q.float().to(torch.float8_e4m3fn).view(torch.uint8))
    return torch.stack(weights), torch.stack(raw).contiguous()


@torch.inference_mode()
@pytest.mark.parametrize("rows", [512, 1500])
def test_native_prefill(rows):
    torch.manual_seed(11)
    hidden, inter, top_k = 2560, 160, 10
    c1, s1, d1 = experts(2 * inter, hidden)
    c2, s2, d2 = experts(hidden, inter)
    # W13 has one global scale for the gate and another for the up part.
    g1 = torch.rand(E, 2, device="cuda") * 1e-3 + 1e-3
    g2 = torch.rand(E, 1, device="cuda") * 1e-3 + 1e-3
    # Expert 0 gets no rows and expert 1 few, so tiles of every height occur.
    odds = torch.arange(E, device="cuda").float() ** 2
    ids = torch.multinomial(odds.expand(rows, E), top_k).int()
    weights = torch.rand(rows, top_k, device="cuda")
    x = torch.randn(rows, hidden, device="cuda").half()
    w13, w2 = pack(c1, s1, True), pack(c2, s2, False)
    out = sm70_ops.onecat_sm70(0).nvfp4_prefill(x, ids, weights, *w13, g1, *w2, g2)

    ref = torch.zeros(rows, hidden, device="cuda")
    for e in range(E):
        row, slot = (ids == e).nonzero(as_tuple=True)
        gate, up = (x[row].float() @ d1[e].T).chunk(2, -1)
        y = torch.nn.functional.silu(gate * g1[e, 0]) * (up * g1[e, 1])
        y = y @ d2[e].T * g2[e]
        ref.index_add_(0, row, y * weights[row, slot, None])
    assert (out - ref).norm() < 1e-3 * ref.norm()
