# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile the SM70 paged and request-segment scorers without starting CUDA."""

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest


def test_int8_qsa_stack(tmp_path):
    triton = pytest.importorskip("triton")
    tools = Path(triton.__file__).parent / "backends/nvidia/bin"
    if not all((tools / name).is_file() for name in ("ptxas", "cuobjdump")):
        pytest.skip("Triton offline CUDA tools are unavailable")
    # The CPU test runner uses the interpreter; this process needs JIT functions.
    subprocess.run(
        [sys.executable, __file__, str(tmp_path), str(tools / "cuobjdump")],
        env={
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "TRITON_INTERPRET": "0",
            "TRITON_CACHE_DIR": str(tmp_path / "triton"),
        },
        check=True,
    )


def _check_stack(tmp_path: Path, cuobjdump: str) -> None:
    import torch
    from triton.backends.compiler import GPUTarget
    from triton.runtime import driver

    # Mirror the CPU test runner's distribution metadata for a source checkout.
    with patch("vllm.version.get_distribution_name", return_value="triton"):
        from vllm.models.qwen4_exp.nvidia.ops import qsa, qsa_request_segments

    class OfflineSM70:
        def get_current_target(self):
            return GPUTarget("cuda", 70, 32)

        def get_current_device(self):
            return 0

        def get_current_stream(self, device):
            return None

    class CompileOnly:
        def __init__(self, kernel):
            self.kernel = kernel
            self.stacks = []

        def __getitem__(self, grid):
            def compile_only(*args, **kwargs):
                # Use the real launcher and JIT specializations, but do not load
                # or launch the resulting cubin.
                compiled = self.kernel.warmup(*args, grid=grid, **kwargs)
                cubin = tmp_path / "scorer.cubin"
                cubin.write_bytes(compiled.asm["cubin"])
                usage = subprocess.check_output(
                    [cuobjdump, "--dump-resource-usage", cubin], text=True
                )
                self.stacks.append(int(usage.split("STACK:", 1)[1].split()[0]))

            return compile_only

    driver.set_active(OfflineSM70())
    paged = CompileOnly(qsa._qsa_mqa_paged_kernel)
    with (
        patch.object(qsa, "_qsa_mqa_paged_kernel", paged),
        patch.object(qsa.current_platform, "is_device_capability", return_value=True),
        patch.object(torch.Tensor, "is_cuda", True),
    ):
        # Exercise the one- and eight-tile paged fallback for multi-row calls.
        page = 102
        table = torch.zeros((2, 322), dtype=torch.int32)
        lengths = torch.full((2,), 2048, dtype=torch.int32)
        for rows in (2, 33):
            q = torch.empty((rows, 4, 128), dtype=torch.float16)
            requests = torch.arange(rows, dtype=torch.int32) % 2
            positions = torch.arange(rows, dtype=torch.int64)
            paged.stacks.clear()
            for dtype, width, page_stride in (
                (torch.float16, 128, 13520),
                (torch.int8, 132, 14560),
            ):
                cache = torch.empty_strided(
                    (2, page, 1, width), (page_stride, width, width, 1), dtype=dtype
                )
                qsa.qsa_mqa_paged(
                    q,
                    cache,
                    table,
                    requests,
                    positions,
                    lengths,
                    4,
                    num_columns=512,
                    index_dcp_world_size=4,
                )
            fp16, int8 = paged.stacks
            print(f"Paged, {rows} rows: STACK FP16={fp16}, INT8={int8}", flush=True)
            assert int8 <= fp16

    segmented = CompileOnly(qsa_request_segments._segment_scores)
    with (
        patch.object(qsa_request_segments, "_launch_build_segments"),
        patch.object(qsa_request_segments, "_segment_scores", segmented),
    ):
        # The serving wrapper fixes MAX_ROWS=4 and STAGES=2, and picks 4 or
        # 8 tiles at M=32. Index geometry is block_size / compression / shard_world.
        # Cover the TP4-sharded and replicated forms at the aligned block sizes.
        for block_size in (1632, 1664):
            for world in (4, 1):
                page = block_size // (4 * world)
                table_width = (524288 + block_size - 1) // block_size
                for rows, num_reqs in ((16, 8), (36, 6)):
                    segmented.stacks.clear()
                    q = torch.empty((rows, 4, 128), dtype=torch.float16)
                    table = torch.zeros((num_reqs, table_width), dtype=torch.int32)
                    requests = torch.arange(num_reqs, dtype=torch.int32)
                    requests = requests.repeat_interleave(rows // num_reqs)
                    positions = torch.arange(rows, dtype=torch.int64)
                    lengths = torch.full((num_reqs,), 2048, dtype=torch.int32)
                    for dtype, width in ((torch.float16, 128), (torch.int8, 132)):
                        stride = page * width
                        # Use the paged regression's packed layout for 102 rows.
                        if page == 102:
                            stride = 14560 if dtype == torch.int8 else 13520
                        cache = torch.empty_strided(
                            (2, page, 1, width), (stride, width, width, 1), dtype=dtype
                        )
                        qsa_request_segments.qsa_mqa_request_segments_paged(
                            q,
                            cache,
                            table,
                            requests,
                            positions,
                            lengths,
                            4,
                            index_dcp_world_size=world,
                        )
                    fp16, int8 = segmented.stacks
                    case = f"Segments, {rows} rows, page {page}, table {table_width}"
                    print(f"{case}: STACK FP16={fp16}, INT8={int8}", flush=True)
                    assert int8 <= fp16, case


if __name__ == "__main__":
    _check_stack(Path(sys.argv[1]), sys.argv[2])
