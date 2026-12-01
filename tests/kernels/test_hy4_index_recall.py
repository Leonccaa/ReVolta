# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os

import torch

from vllm.models.hy_v4_flash.sm70 import index_recall as ir


def test_fake_quant_matches_reference_formats():
    torch.manual_seed(0)
    keys = torch.randn(64, 128).half()
    int8 = ir.fake_int8(keys).float()
    scale = keys.float().abs().amax(-1, keepdim=True) / 127
    assert torch.allclose(int8 / scale, (int8 / scale).round(), atol=0.05)
    assert (int8 - keys.float()).abs().max() <= scale.max() / 2 + 1e-3
    x = keys.float()
    s = x.abs().amax(-1, keepdim=True) / 448
    ref = (x / s).to(torch.float8_e4m3fn).float() * s
    assert torch.allclose(ir.fake_fp8(keys).float(), ref.half().float(), atol=1e-3)


def test_compare_counts_boundary_flips():
    k = 100
    ref = torch.arange(1000, 0, -1).float()  # rank == index
    other = ref.clone()
    other[[99, 98, 10]] = -1  # drop two near the boundary and one far
    kept, near, far = ir.compare(ref, other, k)
    assert (kept, near, far) == (97, 2, 1)


class FakeGroup:
    """Stand-in that gathers precomputed per-rank tensors."""

    def __init__(self, per_rank):
        self.per_rank, self.calls = per_rank, 0

    def all_gather(self, x, dim):
        out = self.per_rank[self.calls]
        self.calls += 1
        return out


def test_gather_scores_interleaves_ranks():
    world = 4
    full = torch.randn(10)
    local = [full[r::world] for r in range(world)]
    width = max(t.numel() for t in local)
    padded = torch.full((world, width), -torch.inf)
    for r, t in enumerate(local):
        padded[r, : t.numel()] = t
    sizes = torch.tensor([t.numel() for t in local])
    group = FakeGroup([sizes, padded])
    merged = ir.gather_scores(local[1], world, 1, group)
    assert torch.equal(merged, full)


def test_record_row_single_rank(tmp_path, monkeypatch):
    monkeypatch.setattr(ir, "RECALL_DIR", str(tmp_path))
    torch.manual_seed(1)
    stats = ir.RecallStats(layer=3, k=32, rank=0)
    q, w = torch.randn(4, 128).half(), torch.rand(4)
    keys = torch.randn(300, 128).half()
    engine = ir.group_scores(q, w, keys).topk(32).indices.int()
    ir.record_row(stats, "decode", q, w, 40000, keys, 1, 0, None, engine=engine)
    stats.flush()
    s = stats.stats
    assert s["decode|32-128K|engine"]["kept_sum"] == 32
    for v in ("int8", "fp8"):
        e = s[f"decode|32-128K|{v}"]
        assert e["n"] == 1 and 24 <= e["kept_sum"] <= 32
    assert (tmp_path / f"recall-layer03-pid{os.getpid()}.json").exists()
