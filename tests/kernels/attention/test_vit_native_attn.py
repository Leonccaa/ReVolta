# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The optional 1CatRT vision attention against a dense FP32 reference."""

import pytest
import torch

from vllm import _sm70_ops as sm70_ops
from vllm.v1.attention.ops import vit_attn_wrappers as vit

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or sm70_ops.onecat_sm70(0) is None,
    reason="needs an SM70 GPU and the optional _onecat_sm70 extension",
)


@torch.inference_mode()
@pytest.mark.parametrize("head_size", [64, 72, 80, 96, 128])
# Encoder CUDA graphs pad the boundaries with empty images.
@pytest.mark.parametrize("lengths", [[300, 5, 64, 1000, 0, 0], None])
def test_native_vision_attention(monkeypatch, head_size, lengths):
    torch.manual_seed(3)
    monkeypatch.setattr(vit, "apply_sdpa", None)  # the kernel must run
    batch, rows = (1, sum(lengths)) if lengths else (3, 200)
    # Models split one projection into q, k and v, which leaves gaps.
    qkv = torch.randn(batch, rows, 4, 3 * head_size, device="cuda").half()
    q, k, v = qkv.chunk(3, -1)
    seqlens = None
    if lengths:
        seqlens = torch.tensor([0, *lengths], device="cuda").cumsum(0).int()
    out = vit.vit_torch_sdpa_wrapper(q, k, v, cu_seqlens=seqlens)

    images = [x.float().split(lengths or rows, 1) for x in (q, k, v)]
    ref = []
    for a, b, c in zip(*images):
        a, b, c = (x.transpose(1, 2) for x in (a, b, c))
        weights = (a @ b.mT * head_size**-0.5).softmax(-1)
        ref.append((weights @ c).transpose(1, 2))
    ref = torch.cat(ref, 1)
    assert out.shape == q.shape
    assert (out - ref).norm() < 1e-3 * ref.norm()
