# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compare IndexPool scoring alone on one V100 (emulated DCP4 rank)."""

from statistics import median

import torch

from tests.kernels.test_hy4_flash_decode_index import (
    new_scores,
    old_scores,
    score_inputs,
)


def capture(scorer, replicas, out):
    for inputs in replicas:
        scorer(inputs, out, 512, 4, 3)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(8):
            for inputs in replicas:
                scorer(inputs, out, 512, 4, 3)
    graph.replay()
    return graph


def time_graph(graph):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / 32


def main():
    print("index  rows  local_groups    old_us    new_us  speedup  max_abs_diff")
    for int8 in (True, False):
        for rows in (6, 48):
            for groups in (2048, 8192, 32768, 131072):
                # Rotate between four pools; the small cases can be L2-hot.
                replicas = [
                    score_inputs("cuda", rows, groups, int8, 4, r) for r in range(4)
                ]
                out = torch.full((rows, groups), torch.nan, device="cuda")
                args = (replicas[0], out, 512, 4, 3)
                old = old_scores(*args).clone()
                out.fill_(torch.nan)
                new = new_scores(*args)
                live = old.isfinite()
                diff = (new[live] - old[live]).abs().max().item()
                graphs = [
                    capture(scorer, replicas, out)
                    for scorer in (old_scores, new_scores)
                ]
                times: list[list[float]] = [[], []]
                for rep in range(5):
                    for i in (rep % 2, 1 - rep % 2):
                        times[i].append(time_graph(graphs[i]))
                old_us, new_us = map(median, times)
                print(
                    f"{'INT8' if int8 else 'FP16':5} {rows:5d} {groups:13d}"
                    f" {old_us:9.1f} {new_us:9.1f} {old_us / new_us:7.2f}x"
                    f" {diff:.3g}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
