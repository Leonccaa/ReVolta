# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_SM70_MOE_GEMM_LAUNCHES fixes grouped GEMM launches, also when measuring.

Each case runs one grouped FP8 MoE GEMM of the Qwen4-35B-A3B W13 shape in a fresh
process (the dispatch cache and the environment are per process) with
TM_GEMM_TRACE=1 and reads the trace from stderr.
"""

import os
import subprocess
import sys

import pytest
import regex as re
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (7, 0)
    or not hasattr(torch.ops._C, "fp8_moe_gemm_sm70_out"),
    reason="needs an SM70 GPU and the SM70 FP8 TurboMind operators",
)

_CHILD = r"""
import torch
from vllm import _sm70_ops as sm70_ops

torch.manual_seed(0)
experts, hidden, n, rows, top_k = 256, 2048, 256, 16, 8
slots = rows * top_k
prepared, reference = [], []
for _ in range(top_k):
    w = torch.randn(n, hidden, device="cuda").to(torch.float8_e4m3fn)
    s = torch.rand(n // 128, hidden // 128, device="cuda") * 0.04 + 0.01
    prepared.append(sm70_ops.fp8_sm70_prepare(w, s, 128, False))
    scale = s.half().repeat_interleave(128, 0).repeat_interleave(128, 1)
    reference.append(w.half() * scale)
weights, scales, meta = zip(*prepared)
which = torch.arange(experts, device="cuda") % top_k
ld, scale_ld = meta[0].tolist()
# The pointer tables only hold addresses: keep the stacked tensors alive.
expert_weights = torch.stack(weights)[which]
expert_scales = torch.stack(scales)[which]
ptrs = sm70_ops.awq_moe_build_strided_ptrs(
    expert_weights, expert_scales, ld, scale_ld, experts
)
# Each of the first `slots` experts gets one row, as the decode routing does.
offsets = torch.zeros(experts + 1, dtype=torch.int32, device="cuda")
offsets[1 : slots + 1] = torch.arange(1, slots + 1, dtype=torch.int32)
offsets[slots + 1 :] = slots
x = torch.randn(slots, hidden, dtype=torch.float16, device="cuda") * 0.1
out = x.new_empty((slots, n))
sm70_ops.fp8_moe_gemm_sm70_out(out, x, offsets, *ptrs, experts, hidden, n, 128, False)
torch.cuda.synchronize()
ref = torch.stack([x[e] @ reference[e % top_k].T for e in range(slots)])
torch.testing.assert_close(out, ref, rtol=0.02, atol=0.05)
print("OK")
"""

_DISPATCH = re.compile(
    r"\[TM_GEMM_TRACE\] desc=(\S+) policy=\S+ measured=\d kernel=(\S+) "
    r"splits=(\d+) swizzle=(\d+) cta=(\d+)x(\d+)x(\d+) .*? timed=(\d)"
)


def _run(launches: str | None) -> tuple[str, str]:
    env = dict(os.environ, TM_GEMM_TRACE="1", TM_GEMM_TRACE_LIMIT="0")
    env["VLLM_SM70_FP8_TUNE_SMALL_SHAPES"] = "1"
    env["VLLM_SM70_AWQ_MOE_TUNE_MAX_TOKENS"] = "128"
    for name in ("VLLM_SM70_MOE_GEMM_LAUNCHES", "TM_GEMM_TRACE_FILTER", "TM_GEMM_TUNE"):
        env.pop(name, None)
    if launches is not None:
        env["VLLM_SM70_MOE_GEMM_LAUNCHES"] = launches
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD], env=env, capture_output=True, text=True
    )
    assert proc.returncode == 0 and "OK" in proc.stdout, proc.stderr[-4000:]
    return proc.stdout, proc.stderr


def _dispatch(err: str, timed: bool):
    match = _DISPATCH.search(err)
    assert match is not None, err[-2000:]
    # The descriptor goes through Measure(); timed says whether the launch was
    # chosen by timing candidates.
    assert "policy=measure" in match.group(0)
    assert match.group(8) == str(int(timed))
    desc, kernel, splits, swizzle, *cta = match.groups()[:7]
    return desc, kernel, int(splits), int(swizzle), tuple(int(v) for v in cta)


def test_configured_launch_is_used_on_the_measure_path():
    desc, kernel, splits, swizzle, cta = _dispatch(_run(None)[1], timed=True)
    # 8x128x32 with 1 or 2 splits is a candidate for this shape; list the one
    # the measurement did not pick, so the trace shows the table's choice.
    tile = (8, 128, 32)
    listed = 2 if (cta, splits) == (tile, 1) else 1
    entry = f"{desc}|8x128x32:{listed}:0:1"
    _, err = _run(f"other_desc|8x8x8:1:0:0;{entry}")
    # Measure() selected the listed launch without timing any candidate.
    assert re.search(rf"desc={re.escape(desc)} stage=selected", err)
    assert f"desc={desc} stage=no_match" not in err
    got_desc, got_kernel, got_splits, got_swizzle, got_cta = _dispatch(err, timed=False)
    assert (got_desc, got_cta, got_splits, got_swizzle) == (desc, tile, listed, 0)
    assert "mgroup" in got_kernel


def test_infeasible_configured_launch_falls_back_to_measurement():
    desc, *_ = _dispatch(_run(None)[1], timed=True)
    _, err = _run(f"{desc}|999x999x999:1:0:0")
    assert re.search(rf"desc={re.escape(desc)} stage=no_match", err)
    # The measured launch serves the GEMM; the child checks the output.
    assert _dispatch(err, timed=True)[0] == desc
