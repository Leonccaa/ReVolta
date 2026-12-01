# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Evaluation-only probes for 8-bit IndexPool keys.

``HY4_INDEX_RECALL=<dir>`` scores sampled query rows against the FP16
pool and against INT8 / FP8 fake-quantized copies, then records how much of
the FP16 group selection each 8-bit variant keeps. Run it eagerly: rows
replayed from a CUDA graph are not seen.

``HY4_INDEX_FAKEQUANT=int8|fp8`` stores fake-quantized keys in the pool
so end-to-end outputs can be compared against FP16 keys.
"""

import json
import os

import torch

from vllm.models.qwen4_exp.common.qsa_index_codec import (
    dequantize_qsa_index_int8,
    encode_qsa_index_int8,
)

RECALL_DIR = os.environ.get("HY4_INDEX_RECALL", "")
FAKEQUANT = os.environ.get("HY4_INDEX_FAKEQUANT", "")
# Sample every Nth decode call per layer and at most this many prefill rows
# per chunk.
DECODE_STRIDE = int(os.environ.get("HY4_INDEX_RECALL_STRIDE", "8"))
PREFILL_ROWS = int(os.environ.get("HY4_INDEX_RECALL_PREFILL_ROWS", "2"))
# Also keep the engine's decode selections by position, to compare a request
# run alone against the same request in a batch (FP16 noise floor).
KEEP_SELECTIONS = os.environ.get("HY4_INDEX_RECALL_SELECTIONS", "") == "1"

BUCKETS = (32768, 131072, 262144, 524288)
BUCKET_NAMES = ("<=32K", "32-128K", "128-256K", "256-512K", ">512K")
VARIANTS = ("int8", "fp8")
FP8_MAX = 448.0


def fake_int8(keys: torch.Tensor) -> torch.Tensor:
    """Symmetric INT8 with one scale per key row."""
    return dequantize_qsa_index_int8(encode_qsa_index_int8(keys)).to(keys.dtype)


def round_e4m3(x: torch.Tensor) -> torch.Tensor:
    """Round to the nearest FP8 E4M3 value (inputs already within +-448)."""
    exp = torch.floor(torch.log2(x.abs().clamp_min(2.0**-9))).clamp(-6, 8)
    step = torch.exp2(exp - 3)
    return (x / step).round() * step


def fake_fp8(keys: torch.Tensor) -> torch.Tensor:
    """FP8 E4M3 with one scale per 128 dimensions."""
    x = keys.float()
    shape = x.shape
    x = x.reshape(*shape[:-1], -1, min(128, shape[-1]))
    scale = x.abs().amax(-1, keepdim=True).clamp_min(1e-12) / FP8_MAX
    return (round_e4m3(x / scale) * scale).reshape(shape).to(keys.dtype)


QUANT = {"int8": fake_int8, "fp8": fake_fp8}


def maybe_fakequant(keys: torch.Tensor) -> torch.Tensor:
    return QUANT[FAKEQUANT](keys) if FAKEQUANT else keys


def bucket(position: int) -> str:
    for edge, name in zip(BUCKETS, BUCKET_NAMES):
        if position < edge:
            return name
    return BUCKET_NAMES[-1]


def group_scores(q: torch.Tensor, w: torch.Tensor, keys: torch.Tensor):
    """Weighted ReLU head-sum, as the IndexPool kernels score one row."""
    return ((q.float() @ keys.float().T).relu() * w.float()[:, None]).sum(0)


def compare(ref: torch.Tensor, other: torch.Tensor, k: int):
    """Return (kept, dropped near the k boundary, dropped far from it)."""
    order = ref.argsort(descending=True)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(order.numel(), device=order.device)
    s_ref = order[:k]
    s_other = other.topk(k).indices
    in_other = torch.zeros_like(ref, dtype=torch.bool)
    in_other[s_other] = True
    dropped = s_ref[~in_other[s_ref]]
    near = int((rank[dropped] >= k - max(1, round(0.05 * k))).sum())
    return k - dropped.numel(), near, dropped.numel() - near


class RecallStats:
    def __init__(self, layer: int, k: int, rank: int):
        self.layer, self.k, self.rank = layer, k, rank
        self.calls = 0
        self.stats: dict[str, dict] = {}
        self.selections: dict[str, list] = {}
        self.path = os.path.join(
            RECALL_DIR, f"recall-layer{layer:02d}-pid{os.getpid()}.json"
        )

    def add(self, kind: str, position: int, variant: str, kept, near, far):
        key = f"{kind}|{bucket(position)}|{variant}"
        s = self.stats.setdefault(
            key,
            {"n": 0, "kept_sum": 0, "hist": [0] * (self.k + 1), "near": 0, "far": 0},
        )
        s["n"] += 1
        s["kept_sum"] += kept
        s["hist"][kept] += 1
        s["near"] += near
        s["far"] += far

    def flush(self):
        # A few KB per layer: rewrite on every sample so a stopped server
        # loses nothing.
        if self.rank != 0:
            return
        os.makedirs(RECALL_DIR, exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(
                {
                    "layer": self.layer,
                    "k": self.k,
                    "stats": self.stats,
                    "selections": self.selections,
                },
                f,
            )
        os.replace(tmp, self.path)


def gather_scores(scores: torch.Tensor, world: int, rank: int, group):
    """Merge per-rank scores of local groups into global group order."""
    if group is None:
        return scores
    n = torch.tensor([scores.numel()], device=scores.device)
    sizes = group.all_gather(n, dim=0)
    width = int(sizes.max())
    padded = scores.new_full((width,), -torch.inf)
    padded[: scores.numel()] = scores
    gathered = group.all_gather(padded[None], dim=0)  # [world, width]
    # Local group g on rank r is global group g * world + r.
    merged = gathered.T.reshape(-1)
    total = int(sizes.sum())
    return merged[:total]


def record_row(
    stats: RecallStats,
    kind: str,
    q: torch.Tensor,
    w: torch.Tensor,
    position: int,
    local_keys: torch.Tensor,
    world: int,
    rank: int,
    group,
    engine: torch.Tensor | None = None,
):
    """Score one query row and add its overlaps. All DCP ranks must call."""
    k = stats.k
    ref = gather_scores(group_scores(q, w, local_keys), world, rank, group)
    if ref.numel() <= k:
        return
    variants = {v: QUANT[v](local_keys) for v in VARIANTS}
    for name, keys in variants.items():
        other = gather_scores(group_scores(q, w, keys), world, rank, group)
        stats.add(kind, position, name, *compare(ref, other, k))
    if engine is not None and KEEP_SELECTIONS:
        stats.selections.setdefault(str(position), []).append(
            sorted(engine[engine >= 0].tolist())
        )
    if engine is not None:
        # Noise floor: the engine's own FP16 selection vs this reference.
        fake = torch.full_like(ref, -torch.inf)
        fake[engine[engine >= 0].long()] = 1.0
        kept = int(fake[ref.topk(k).indices].isfinite().sum())
        stats.add(kind, position, "engine", kept, 0, k - kept)
