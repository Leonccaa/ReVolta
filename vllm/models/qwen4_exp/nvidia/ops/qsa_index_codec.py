# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.triton_utils import tl, triton


@triton.jit
def store_index_int8_row(row, dims, values):
    values = values.to(tl.float32)
    scale = tl.div_rn(tl.max(tl.abs(values), 0), 127.0)
    scale = tl.where(scale == 0.0, 1.0, scale)
    scaled = tl.div_rn(values, scale)
    lower = tl.floor(scaled)
    frac = scaled - lower
    base = lower.to(tl.int32)
    codes = base + ((frac > 0.5) | ((frac == 0.5) & ((base & 1) != 0))).to(tl.int32)
    tl.store(row + dims, tl.minimum(tl.maximum(codes, -127), 127).to(tl.int8))
    tl.store((row + 128).to(tl.pointer_type(tl.float32)), scale)


@triton.jit
def load_index_int8_scale(row, valid):
    return tl.load((row + 128).to(tl.pointer_type(tl.float32)), valid, other=0.0)
