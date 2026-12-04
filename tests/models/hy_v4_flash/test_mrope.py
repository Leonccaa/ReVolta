# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.models.hy_v4_flash.sm70.cache import IndexPoolDecodeWorkspace, QuerySpan
from vllm.models.hy_v4_flash.sm70.indexpool import FlashCompressedIndexer, expand_groups
from vllm.models.hy_v4_flash.sm70.rotary import (
    DecodeRotaryRows,
    apply_rotary,
    rotary_phases,
)
from vllm.triton_utils import HAS_TRITON
from vllm.utils.torch_utils import set_default_torch_dtype

pytestmark = pytest.mark.skip_global_cleanup


def assert_bits(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )


def reference_phases(axes, inv_freq):
    # Upstream uses height on 1,4,...,28, width on 2,5,...,29 and time elsewhere.
    axis = [i % 3 if i < 30 else 0 for i in range(32)]
    angles = (axes.float()[:, :, None] * inv_freq)[axis, :, range(32)].T.contiguous()
    return angles.cos(), angles.sin()


def reference_rotate(x, cos, sin):
    even, odd = x.float()[..., 0::2], x.float()[..., 1::2]
    return (
        torch.stack((even * cos - odd * sin, odd * cos + even * sin), -1)
        .flatten(-2)
        .to(x.dtype)
    )


@pytest.mark.parametrize(
    "grids",
    [((2, 3),), ((2, 3), (2, 2)), ((2, 3), (2, 3), (2, 3))],
    ids=["image", "multi-image", "video-frames"],
)
@pytest.mark.parametrize("theta", [1e4, 1e7])
def test_interleaved_mrope(grids, theta):
    # Each grid represents one visual span. Text advances all axes together.
    positions = [(0, 0, 0)]
    start = 1
    for rows, cols in grids:
        positions.extend(
            (start, start + r, start + c) for r in range(rows) for c in range(cols)
        )
        start += max(rows, cols)
        positions.append((start, start, start))
        start += 1
    axes = torch.tensor(positions).T.contiguous()
    text = torch.arange(axes.shape[1])
    inv_freq = 1.0 / theta ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64)
    x = torch.randn(
        text.numel(), 64, generator=torch.Generator().manual_seed(17)
    ).half()
    row_table = DecodeRotaryRows(torch.arange(text.numel() + 1), 64)
    cos, sin = rotary_phases(axes, inv_freq)
    ref_cos, ref_sin = reference_phases(axes, inv_freq)
    assert_bits(cos, ref_cos)
    assert_bits(sin, ref_sin)
    assert_bits(apply_rotary(x, cos, sin), reference_rotate(x, ref_cos, ref_sin))
    row_table.prepare(axes, inv_freq)
    row_cos, row_sin = row_table.cache[: text.numel()].chunk(2, dim=-1)
    assert_bits(row_cos, cos)
    assert_bits(row_sin, sin)
    assert_bits(
        apply_rotary(x, row_cos, row_sin), reference_rotate(x, ref_cos, ref_sin)
    )
    angles = text.float()[:, None] * inv_freq
    for rope_positions in (text, text.repeat(3, 1)):
        row_table.prepare(rope_positions, inv_freq)
        assert_bits(row_cos, angles.cos())
        assert_bits(row_sin, angles.sin())
        assert_bits(
            apply_rotary(x, row_cos, row_sin),
            reference_rotate(x, angles.cos(), angles.sin()),
        )


@pytest.mark.skipif(
    not HAS_TRITON or os.environ.get("TRITON_INTERPRET") != "1",
    reason="Triton CPU interpreter required",
)
@pytest.mark.parametrize("image", [False, True])
@torch.inference_mode()
def test_indexpool_open_group_rope(cpu_vllm, image):
    cfg = SimpleNamespace(
        compressed_indexer_compress_ratio=4,
        compressed_indexer_group_topk=2,
        compressed_indexer_num_attention_heads=2,
        compressed_indexer_head_dim=64,
        qk_rope_head_dim=64,
        q_lora_rank=64,
        hidden_size=64,
        rms_norm_eps=1e-5,
    )
    cpu_vllm.kernel_config.qsa_index_int8 = False
    split_sizes = [
        cfg.q_lora_rank,
        2 * cfg.qk_rope_head_dim,
        cfg.compressed_indexer_head_dim,
        cfg.compressed_indexer_num_attention_heads,
    ]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        with set_default_torch_dtype(torch.float16):
            indexer = FlashCompressedIndexer(cpu_vllm, cfg, "indexer", 16)
            fused_qkv_a_proj = MergedColumnParallelLinear(
                cfg.hidden_size, split_sizes, bias=False, disable_tp=True
            )
        fused_qkv_a_proj.weight.zero_()
        _, _, token_key_weight, head_weight = fused_qkv_a_proj.weight.split(split_sizes)
        # Preserve the original draw order for the group selection fixture.
        for param in (
            indexer.intra_group_ape,
            indexer.query_projection.weight,
            head_weight,
            token_key_weight,
            indexer.token_key_norm.weight,
            indexer.key_value_projection.weight,
            indexer.key_gate_projection.weight,
            indexer.key_norm.weight,
        ):
            param.uniform_(-0.1, 0.1)
        hidden = torch.randn(13, 64).half()
    _, _, token_keys, head_weights = fused_qkv_a_proj(hidden)[0].split(
        split_sizes, dim=-1
    )
    keys = indexer.token_key_norm(token_keys)
    q_c = hidden
    inv_freq = 1.0 / 1e7 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64)
    logical = torch.arange(13)
    axes = torch.stack((logical, logical, logical))
    if image:
        # Logical 4 and 8 are inside the image, not at its origin. Prefill
        # closes the former group; decode closes the latter using the ring.
        offset = logical[2:] - 2
        coords = torch.stack((torch.zeros_like(offset), offset // 4, offset % 4))
        axes[:, 2:] = 2 + coords
    rope = axes if image else logical
    pool = indexer.k_cache.kv_cache = torch.zeros((2, 4, 64), dtype=torch.float16)
    ring = indexer.tail_cache.kv_cache = torch.zeros((2, indexer.ring, 67))
    table = torch.ones(1, dtype=torch.int32)
    ref_cos, ref_sin = reference_phases(axes, inv_freq)
    raw = keys[:12].float().reshape(3, 4, 64)
    logits = indexer.key_gate_projection(raw) + indexer.intra_group_ape
    pooled = indexer.key_norm(
        (indexer.key_value_projection(raw) * logits.softmax(dim=1)).sum(dim=1)
    ).half()
    expected = reference_rotate(pooled, ref_cos[:12:4], ref_sin[:12:4])

    for begin, end in ((0, 2), (2, 10)):
        indexer.prepare_groups(
            keys[begin:end],
            rope[..., begin:end],
            inv_freq,
            QuerySpan(0, end - begin, begin, end),
            table,
            table,
        )
    assert_bits(pool[1, :2], expected[:2])
    old_ring = torch.cat((keys[6:10].float(), axes[:, 6:10].T.float()), dim=1)
    assert_bits(ring[1, logical[6:10] % indexer.ring], old_ring)

    # Each launch writes a decode row and closes any group for that row.
    # Use a padded workspace to exercise the real non-compact axis stride.
    workspace = IndexPoolDecodeWorkspace(
        torch.empty(3, 4, 64),
        torch.empty(3, 3, dtype=torch.int64),
        torch.empty(3, 4),
        torch.empty(3, 1),
        *(torch.empty(3, 1, dtype=torch.int64) for _ in range(3)),
    )
    slots = torch.zeros(1, dtype=torch.int64)
    for row in range(10, 13):
        sl = slice(row, row + 1)
        metadata = SimpleNamespace(
            index_workspace=workspace, block_table=table[None], seq_lens=logical[sl] + 1
        )
        selected = indexer.decode_groups(
            token_keys[sl],
            head_weights[sl],
            q_c[sl],
            rope[..., sl],
            inv_freq,
            metadata,
            metadata,
            slots,
        )
        assert selected is not None
        upper = row // 4
        query = indexer.query_projection(q_c[sl])[0].view(1, 2, 64)
        query = reference_rotate(query, ref_cos[sl, None], ref_sin[sl, None])
        weights = head_weights[sl].float() * (2 * 64) ** -0.5
        scores = (
            (query.float() @ expected[:upper].float().T).relu() * weights[..., None]
        ).sum(1)
        torch.testing.assert_close(
            workspace.logits[:1, :upper], scores, atol=1e-6, rtol=1e-5
        )
        assert workspace.logits[0, upper:].isneginf().all()
        best = scores.argmax(dim=1).item()
        assert expand_groups(selected, logical[sl], 4).tolist() == [
            list(range(best * 4, best * 4 + 4))
            + list(range(upper * 4, row + 1))
            + [-1] * (3 - row % 4)
        ]
        if row == 11:
            assert_bits(workspace.raw[0], raw[2])
            assert_bits(workspace.rope_positions[:, 0], axes[:, 8])
            assert_bits(pool[1, :3], expected)
            group_rope = DecodeRotaryRows(torch.arange(3), 64)
            for theta in (1e4, 1e7):
                inv = 1.0 / theta ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64)
                group_rope.prepare(workspace.rope_positions[:, :1], inv)
                cos, sin = group_rope.cache[:1].chunk(2, dim=-1)
                group_cos, group_sin = reference_phases(axes[:, 8:9], inv)
                assert_bits(cos, group_cos)
                assert_bits(sin, group_sin)
                assert_bits(
                    apply_rotary(pooled[2:3], cos, sin),
                    reference_rotate(pooled[2:3], group_cos, group_sin),
                )
    assert_bits(
        ring[1, logical[-4:] % indexer.ring],
        torch.cat((keys[-4:].float(), axes[:, -4:].T.float()), dim=1),
    )
