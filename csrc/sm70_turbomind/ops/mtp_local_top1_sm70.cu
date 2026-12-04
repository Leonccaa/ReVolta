// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Parallel draft local selection; existing compact IPC is unchanged.
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <climits>
#include <cstdint>
#include <cmath>
#include <torch/library.h>
#include <torch/types.h>

namespace {
__device__ bool better(float b, int bi, float a, int ai) {
  if (bi == INT_MAX) return false;
  if (ai == INT_MAX) return true;
  const bool b_nan = isnan(b), a_nan = isnan(a);
  if (b_nan != a_nan) return !b_nan;
  if (b_nan) return bi < ai;
  return b > a || (b == a && bi < ai);
}

__device__ void reduce(float& value, int& id) {
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  __shared__ float values[4];
  __shared__ int ids[4];
#pragma unroll
  for (int offset = 16; offset; offset /= 2) {
    const float other = __shfl_down_sync(0xffffffff, value, offset);
    const int oi = __shfl_down_sync(0xffffffff, id, offset);
    if (lane + offset < 32 && better(other, oi, value, id)) {
      value = other;
      id = oi;
    }
  }
  if (lane == 0) {
    values[warp] = value;
    ids[warp] = id;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    value = values[0];
    id = ids[0];
#pragma unroll
    for (int i = 1; i < 4; ++i) {
      if (better(values[i], ids[i], value, id)) {
        value = values[i];
        id = ids[i];
      }
    }
  }
}

__global__ void segments(const half* logits, float* partial, int n, int valid,
                         int blocks, int start) {
  float value = -INFINITY;
  int id = INT_MAX;
  for (int c = blockIdx.x * 512 + threadIdx.x;
       c < valid && c < (blockIdx.x + 1) * 512; c += 128) {
    const float v = __half2float(logits[blockIdx.y * n + c]);
    if (better(v, start + c, value, id)) {
      value = v;
      id = start + c;
    }
  }
  reduce(value, id);
  if (threadIdx.x == 0) {
    const int offset = (blockIdx.y * blocks + blockIdx.x) * 2;
    partial[offset] = value;
    partial[offset + 1] = float(id);
  }
}

__global__ void merge(const float* partial, float* pairs, int blocks) {
  float value = -INFINITY;
  int id = INT_MAX;
  for (int c = threadIdx.x; c < blocks; c += 128) {
    const int offset = (blockIdx.x * blocks + c) * 2;
    const float v = partial[offset];
    const int i = int(partial[offset + 1]);
    if (better(v, i, value, id)) {
      value = v;
      id = i;
    }
  }
  reduce(value, id);
  if (threadIdx.x == 0) {
    pairs[blockIdx.x * 2] = value;
    pairs[blockIdx.x * 2 + 1] = float(id);
  }
}

void run(torch::Tensor pairs, torch::Tensor partial, torch::Tensor logits,
         int64_t valid, int64_t start) {
  const c10::cuda::CUDAGuard guard(logits.device());
  const auto* p = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(p->major == 7 && p->minor == 0);
  for (const auto& t : {pairs, partial, logits})
    TORCH_CHECK(t.is_cuda() && t.device() == logits.device() &&
                t.is_contiguous());
  TORCH_CHECK(logits.dim() == 2 && logits.scalar_type() == at::kHalf &&
              pairs.scalar_type() == at::kFloat &&
              partial.scalar_type() == at::kFloat);
  const int m = logits.size(0), n = logits.size(1),
            blocks = (valid + 511) / 512;
  TORCH_CHECK(m >= 1 && m <= 128 && valid >= 1 && valid <= n &&
              valid <= 262144 && start >= 0 && start <= 16777216 - valid &&
              pairs.sizes() == at::IntArrayRef({m, 2}) &&
              partial.sizes() == at::IntArrayRef({m, blocks, 2}));
  const auto stream = at::cuda::getCurrentCUDAStream();
  segments<<<dim3(blocks, m), 128, 0, stream>>>(
      reinterpret_cast<const half*>(logits.data_ptr()),
      partial.data_ptr<float>(), n, valid, blocks, start);
  merge<<<m, 128, 0, stream>>>(partial.data_ptr<float>(),
                               pairs.data_ptr<float>(), blocks);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

// Moved from 1CatAI gdn_verify_sm70.cu (4279ea99ae, unchanged in #1701).

namespace {
// Fused single-launch local top-1 + hot_ids remap for MTP draft head
// (replaces segments + merge + _remap_hot_pair_ids: 3 launches -> 1).
__global__ __launch_bounds__(512, 2) void sm70_mtp_hot_local_top1_kernel(
    float* __restrict__ pairs, const half* __restrict__ logits,
    const int* __restrict__ hot_ids, int hot_count) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const half* row_ptr = logits + static_cast<long long>(row) * hot_count;
  float best_val = -INFINITY;
  int best_idx = 0;
  const int vec_count = hot_count >> 2;
  const uint2* vptr = reinterpret_cast<const uint2*>(row_ptr);
  for (int vi = tid; vi < vec_count; vi += 512) {
    const uint2 raw = __ldg(vptr + vi);
    const half2 h01 = *reinterpret_cast<const half2*>(&raw.x);
    const half2 h23 = *reinterpret_cast<const half2*>(&raw.y);
    const float vals[4] = {__low2float(h01), __high2float(h01),
                           __low2float(h23), __high2float(h23)};
    const int base = vi << 2;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float v = vals[j];
      const int idx = base + j;
      if (v > best_val || (v == best_val && idx < best_idx)) {
        best_val = v;
        best_idx = idx;
      }
    }
  }
  for (int idx = (vec_count << 2) + tid; idx < hot_count; idx += 512) {
    const float v = __half2float(__ldg(row_ptr + idx));
    if (v > best_val || (v == best_val && idx < best_idx)) {
      best_val = v;
      best_idx = idx;
    }
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, best_val, offset);
    const int oi = __shfl_down_sync(0xffffffffu, best_idx, offset);
    if (ov > best_val || (ov == best_val && oi < best_idx)) {
      best_val = ov;
      best_idx = oi;
    }
  }
  __shared__ float s_val[16];
  __shared__ int s_idx[16];
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) {
    s_val[warp] = best_val;
    s_idx[warp] = best_idx;
  }
  __syncthreads();
  if (warp == 0) {
    float bv = lane < 16 ? s_val[lane] : -INFINITY;
    int bi = lane < 16 ? s_idx[lane] : hot_count;
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, bv, offset);
      const int oi = __shfl_down_sync(0xffffffffu, bi, offset);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      pairs[row * 2 + 0] = bv;
      pairs[row * 2 + 1] = static_cast<float>(hot_ids[bi]);
    }
  }
}

void sm70_mtp_hot_local_top1_out(torch::Tensor pairs, torch::Tensor logits,
                                 torch::Tensor hot_ids) {
  const c10::cuda::CUDAGuard guard(logits.device());
  TORCH_CHECK(logits.dim() == 2 && logits.dtype() == torch::kHalf &&
              logits.is_contiguous());
  TORCH_CHECK(pairs.dim() == 2 && pairs.size(0) == logits.size(0) &&
              pairs.size(1) == 2 && pairs.dtype() == torch::kFloat32 &&
              pairs.is_contiguous());
  TORCH_CHECK(hot_ids.dim() == 1 && hot_ids.size(0) == logits.size(1) &&
              hot_ids.dtype() == torch::kInt32 && hot_ids.is_contiguous());
  const int rows = static_cast<int>(logits.size(0));
  const int hot_count = static_cast<int>(logits.size(1));
  if (rows == 0 || hot_count == 0) return;
  TORCH_CHECK(hot_count % 4 == 0 &&
                  reinterpret_cast<uintptr_t>(logits.data_ptr()) % 8 == 0,
              "sm70_mtp_hot_local_top1_out requires 8-byte aligned rows and "
              "hot_count % 4 == 0");
  const auto stream = at::cuda::getCurrentCUDAStream();
  sm70_mtp_hot_local_top1_kernel<<<rows, 512, 0, stream>>>(
      pairs.data_ptr<float>(), reinterpret_cast<const half*>(logits.data_ptr()),
      hot_ids.data_ptr<int>(), hot_count);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(_C, m) {
  m.def(
      "qwen38_mtp_local_top1_sm70_out(Tensor(a!) pairs, Tensor(b!) partial, "
      "Tensor logits, int valid, int start) -> ()");
  m.def(
      "sm70_mtp_hot_local_top1_out(Tensor(a!) pairs, Tensor logits, "
      "Tensor hot_ids) -> ()");
}
TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("qwen38_mtp_local_top1_sm70_out", &run);
  m.impl("sm70_mtp_hot_local_top1_out", &sm70_mtp_hot_local_top1_out);
}
