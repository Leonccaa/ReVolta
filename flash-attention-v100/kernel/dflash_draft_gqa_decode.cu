// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Tensor-core decode for causal DFlash draft attention with a left sliding
// window: head_dim 128, four query heads per KV head, FP16 paged KV, and
// eight consecutive query rows per request (one draft block).
//
// Each CTA owns one (request, KV head, partition). The eight draft rows times
// four query heads form a 32-row WMMA tile that reads every K/V token once.
// Partitions are numbered from the start of the group's window, so the grid
// depends on the window and not on the context length.

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <torch/extension.h>

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <climits>
#include <cmath>

#include "fused_mha.h"

namespace {

using namespace nvcuda;

constexpr int kDraftD = 128;
constexpr int kDraftRows = 8;    // query rows per request (draft block)
constexpr int kDraftQPerKv = 4;  // query heads per KV head
constexpr int kDraftM = kDraftRows * kDraftQPerKv;  // 32 WMMA rows
constexpr int kDraftPartition = 256;                // tokens per CTA
constexpr int kDraftChunk = 64;                     // tokens per K/V stage
constexpr int kDraftThreads = 256;                  // 8 warps
constexpr int kDraftWarps = kDraftThreads / 32;

constexpr int kLdQ = kDraftD + 8;          // halves
constexpr int kLdKV = kDraftD + 8;         // halves
constexpr int kLdS = kDraftPartition + 4;  // floats
constexpr int kLdP = kDraftPartition + 8;  // halves

constexpr int kQBytes = kDraftM * kLdQ * 2;
constexpr int kKVBytes = kDraftChunk * kLdKV * 2;
constexpr int kSBytes = kDraftM * kLdS * 4;
constexpr int kPBytes = kDraftM * kLdP * 2;
constexpr int kDraftSmemBytes = kQBytes + kKVBytes + kSBytes + kPBytes;

static_assert(kDraftM == 32, "two 16-row WMMA tiles");
static_assert(kDraftPartition % kDraftChunk == 0, "whole chunks");
static_assert(kDraftChunk / 16 * (kDraftM / 16) == kDraftWarps,
              "one score tile per warp");
static_assert((kDraftD / 16) * (kDraftM / 16) == 2 * kDraftWarps,
              "two output tiles per warp");
static_assert(kLdS >= kDraftD + 4, "score buffer holds the output tile");
static_assert(kQBytes % 32 == 0 && kKVBytes % 32 == 0 && kSBytes % 32 == 0,
              "WMMA 256-bit alignment of each buffer");
static_assert((16 * kLdQ * 2) % 32 == 0 && (16 * kLdS * 4) % 32 == 0 &&
                  (16 * kLdP * 2) % 32 == 0,
              "WMMA 256-bit alignment of tile rows");
static_assert(kDraftSmemBytes <= 96 * 1024, "SM70 shared memory limit");

__device__ __forceinline__ void load_kv_chunk(
    __half* __restrict__ kv_s, const __half* __restrict__ cache,
    const int* __restrict__ block_row, const int chunk_start,
    const int chunk_end, const int block_size, const int64_t block_stride,
    const int64_t token_stride, const int64_t head_offset) {
  constexpr int kVecPerToken = kDraftD / 8;
  for (int i = threadIdx.x; i < kDraftChunk * kVecPerToken;
       i += kDraftThreads) {
    const int t = i / kVecPerToken;
    const int c = i - t * kVecPerToken;
    const int token = chunk_start + t;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (token < chunk_end) {
      const int logical_block = token / block_size;
      const int offset = token - logical_block * block_size;
      const int64_t index =
          static_cast<int64_t>(block_row[logical_block]) * block_stride +
          static_cast<int64_t>(offset) * token_stride + head_offset + c * 8;
      v = *reinterpret_cast<const uint4*>(cache + index);
    }
    *reinterpret_cast<uint4*>(kv_s + t * kLdKV + c * 8) = v;
  }
}

__global__ void __launch_bounds__(kDraftThreads)
    dflash_draft_gqa4_d128_partition_kernel(
        const __half* __restrict__ q, const __half* __restrict__ k_cache,
        const __half* __restrict__ v_cache, float* __restrict__ tmp_out,
        float* __restrict__ max_logits, float* __restrict__ exp_sums,
        const int* __restrict__ block_table, const int* __restrict__ seq_lens,
        const int block_table_stride, const int block_size,
        const int64_t q_stride0, const int64_t q_stride1,
        const int64_t tmp_stride0, const int64_t tmp_stride1,
        const int64_t tmp_stride2, const int64_t stats_stride0,
        const int64_t stats_stride1, const int64_t k_block_stride,
        const int64_t k_token_stride, const int64_t k_head_stride,
        const int64_t v_block_stride, const int64_t v_token_stride,
        const int64_t v_head_stride, const float softmax_scale,
        const int window_size_left) {
  extern __shared__ __align__(128) unsigned char smem[];
  __half* q_s = reinterpret_cast<__half*>(smem);
  __half* kv_s = reinterpret_cast<__half*>(smem + kQBytes);
  float* s_s = reinterpret_cast<float*>(smem + kQBytes + kKVBytes);
  __half* p_s = reinterpret_cast<__half*>(smem + kQBytes + kKVBytes + kSBytes);
  __shared__ int row_lo[kDraftRows];
  __shared__ int row_hi[kDraftRows];
  __shared__ float row_max[kDraftM];
  __shared__ float row_sum[kDraftM];

  const int group = blockIdx.x;
  const int kv_head = blockIdx.y;
  const int partition = blockIdx.z;
  const int row0 = group * kDraftRows;
  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;

  // Each row's visible keys are [seq_len - 1 - window_left, seq_len - 1].
  // Padding rows have seq_len 0 and see nothing.
  if (tid < kDraftRows) {
    const int seq_len = seq_lens[row0 + tid];
    row_hi[tid] = seq_len - 1;
    row_lo[tid] =
        seq_len > 0 ? max(0, seq_len - 1 - window_size_left) : INT_MAX;
  }
  __syncthreads();
  int group_lo = INT_MAX;
  int group_hi = -1;
#pragma unroll
  for (int j = 0; j < kDraftRows; ++j) {
    group_lo = min(group_lo, row_lo[j]);
    group_hi = max(group_hi, row_hi[j]);
  }
  const int part_start =
      group_lo == INT_MAX ? INT_MAX : group_lo + partition * kDraftPartition;
  const int part_end =
      group_lo == INT_MAX ? 0 : min(part_start + kDraftPartition, group_hi + 1);

  if (part_start >= part_end) {
    for (int i = tid; i < kDraftM * kDraftD; i += kDraftThreads) {
      const int m = i / kDraftD;
      const int d = i - m * kDraftD;
      const int row = row0 + m / kDraftQPerKv;
      const int head = kv_head * kDraftQPerKv + m % kDraftQPerKv;
      tmp_out[row * tmp_stride0 + head * tmp_stride1 + partition * tmp_stride2 +
              d] = 0.f;
    }
    if (tid < kDraftM) {
      const int row = row0 + tid / kDraftQPerKv;
      const int head = kv_head * kDraftQPerKv + tid % kDraftQPerKv;
      const int64_t s = row * stats_stride0 + head * stats_stride1 + partition;
      max_logits[s] = -1.0e20f;
      exp_sums[s] = 0.f;
    }
    return;
  }
  const int part_len = part_end - part_start;
  const int num_chunks = (part_len + kDraftChunk - 1) / kDraftChunk;
  const int* block_row =
      block_table + static_cast<int64_t>(row0) * block_table_stride;

  // Q tile: row m = draft row (m / 4) x query head (m % 4).
  for (int i = tid; i < kDraftM * (kDraftD / 8); i += kDraftThreads) {
    const int m = i / (kDraftD / 8);
    const int c = i - m * (kDraftD / 8);
    const __half* src =
        q + (row0 + m / kDraftQPerKv) * q_stride0 +
        (kv_head * kDraftQPerKv + m % kDraftQPerKv) * q_stride1 + c * 8;
    *reinterpret_cast<uint4*>(q_s + m * kLdQ + c * 8) =
        *reinterpret_cast<const uint4*>(src);
  }

  // S = Q K^T, one 16x16 tile per warp per 64-token chunk.
  const int s_mt = warp / (kDraftChunk / 16);
  const int s_nt = warp % (kDraftChunk / 16);
  for (int chunk = 0; chunk < num_chunks; ++chunk) {
    const int chunk_start = part_start + chunk * kDraftChunk;
    load_kv_chunk(kv_s, k_cache, block_row, chunk_start, part_end, block_size,
                  k_block_stride, k_token_stride,
                  static_cast<int64_t>(kv_head) * k_head_stride);
    __syncthreads();
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.f);
#pragma unroll
    for (int kk = 0; kk < kDraftD / 16; ++kk) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
      wmma::load_matrix_sync(a, q_s + s_mt * 16 * kLdQ + kk * 16, kLdQ);
      wmma::load_matrix_sync(b, kv_s + s_nt * 16 * kLdKV + kk * 16, kLdKV);
      wmma::mma_sync(acc, a, b, acc);
    }
    wmma::store_matrix_sync(
        s_s + s_mt * 16 * kLdS + chunk * kDraftChunk + s_nt * 16, acc, kLdS,
        wmma::mem_row_major);
    __syncthreads();
  }

  // Exact per-partition softmax: max and sum are final before P V.
  const int padded_len = num_chunks * kDraftChunk;
  for (int m = warp; m < kDraftM; m += kDraftWarps) {
    const int j = m / kDraftQPerKv;
    const int lo = row_lo[j];
    const int hi = row_hi[j];
    float* s_row = s_s + m * kLdS;
    float mx = -INFINITY;
    for (int i = lane; i < part_len; i += 32) {
      const int token = part_start + i;
      if (token >= lo && token <= hi) {
        mx = fmaxf(mx, s_row[i] * softmax_scale);
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    }
    float sum = 0.f;
    __half* p_row = p_s + m * kLdP;
    for (int i = lane; i < padded_len; i += 32) {
      const int token = part_start + i;
      float p = 0.f;
      if (i < part_len && token >= lo && token <= hi) {
        p = __expf(s_row[i] * softmax_scale - mx);
      }
      const __half ph = __float2half(p);
      p_row[i] = ph;
      sum += __half2float(ph);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    if (lane == 0) {
      row_max[m] = sum > 0.f ? mx : -1.0e20f;
      row_sum[m] = sum;
    }
  }
  __syncthreads();

  // O = P V, two 16x16 output tiles per warp.
  const int o_mt = warp / 4;
  const int o_nt = (warp % 4) * 2;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> o0;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> o1;
  wmma::fill_fragment(o0, 0.f);
  wmma::fill_fragment(o1, 0.f);
  for (int chunk = 0; chunk < num_chunks; ++chunk) {
    const int chunk_start = part_start + chunk * kDraftChunk;
    load_kv_chunk(kv_s, v_cache, block_row, chunk_start, part_end, block_size,
                  v_block_stride, v_token_stride,
                  static_cast<int64_t>(kv_head) * v_head_stride);
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < kDraftChunk / 16; ++kk) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b0;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b1;
      wmma::load_matrix_sync(
          a, p_s + o_mt * 16 * kLdP + chunk * kDraftChunk + kk * 16, kLdP);
      wmma::load_matrix_sync(b0, kv_s + kk * 16 * kLdKV + o_nt * 16, kLdKV);
      wmma::load_matrix_sync(b1, kv_s + kk * 16 * kLdKV + (o_nt + 1) * 16,
                             kLdKV);
      wmma::mma_sync(o0, a, b0, o0);
      wmma::mma_sync(o1, a, b1, o1);
    }
    __syncthreads();
  }
  // The score buffer is free after the softmax pass; reuse it for O.
  wmma::store_matrix_sync(s_s + o_mt * 16 * kLdS + o_nt * 16, o0, kLdS,
                          wmma::mem_row_major);
  wmma::store_matrix_sync(s_s + o_mt * 16 * kLdS + (o_nt + 1) * 16, o1, kLdS,
                          wmma::mem_row_major);
  __syncthreads();

  for (int i = tid; i < kDraftM * kDraftD; i += kDraftThreads) {
    const int m = i / kDraftD;
    const int d = i - m * kDraftD;
    const int row = row0 + m / kDraftQPerKv;
    const int head = kv_head * kDraftQPerKv + m % kDraftQPerKv;
    const float sum = row_sum[m];
    tmp_out[row * tmp_stride0 + head * tmp_stride1 + partition * tmp_stride2 +
            d] = sum > 0.f ? s_s[m * kLdS + d] / sum : 0.f;
  }
  if (tid < kDraftM) {
    const int row = row0 + tid / kDraftQPerKv;
    const int head = kv_head * kDraftQPerKv + tid % kDraftQPerKv;
    const int64_t s = row * stats_stride0 + head * stats_stride1 + partition;
    max_logits[s] = row_max[tid];
    exp_sums[s] = row_sum[tid];
  }
}

__global__ void __launch_bounds__(kDraftD) dflash_draft_gqa4_d128_reduce_kernel(
    const float* __restrict__ tmp_out, const float* __restrict__ max_logits,
    const float* __restrict__ exp_sums, __half* __restrict__ out,
    const int num_partitions, const int64_t tmp_stride0,
    const int64_t tmp_stride1, const int64_t tmp_stride2,
    const int64_t stats_stride0, const int64_t stats_stride1,
    const int64_t out_stride0, const int64_t out_stride1) {
  const int row = blockIdx.x;
  const int head = blockIdx.y;
  const int d = threadIdx.x;
  const int64_t stats = row * stats_stride0 + head * stats_stride1;
  float global_max = -1.0e20f;
  for (int p = 0; p < num_partitions; ++p) {
    global_max = fmaxf(global_max, max_logits[stats + p]);
  }
  float total = 0.f;
  float acc = 0.f;
  const int64_t base = row * tmp_stride0 + head * tmp_stride1 + d;
  for (int p = 0; p < num_partitions; ++p) {
    const float w =
        exp_sums[stats + p] * __expf(max_logits[stats + p] - global_max);
    total += w;
    acc = fmaf(w, tmp_out[base + p * tmp_stride2], acc);
  }
  out[row * out_stride0 + head * out_stride1 + d] =
      __float2half(total > 0.f ? acc / total : 0.f);
}

}  // namespace

at::Tensor flash_attention_dflash_draft_gqa4_decode(
    const at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache,
    at::Tensor& out, const at::Tensor& block_table, const at::Tensor& seq_lens,
    at::Tensor& tmp_out, at::Tensor& max_logits, at::Tensor& exp_sums,
    const double softmax_scale, const int64_t window_size_left,
    const int64_t num_partitions) {
  TORCH_CHECK(
      q.dtype() == torch::kFloat16 && k_cache.dtype() == torch::kFloat16 &&
          v_cache.dtype() == torch::kFloat16 && out.dtype() == torch::kFloat16,
      "DFlash draft GQA4 decode requires fp16 q, KV and output");
  TORCH_CHECK(tmp_out.dtype() == torch::kFloat32 &&
                  max_logits.dtype() == torch::kFloat32 &&
                  exp_sums.dtype() == torch::kFloat32,
              "DFlash draft GQA4 workspace must be fp32");
  TORCH_CHECK(
      block_table.dtype() == torch::kInt32 && seq_lens.dtype() == torch::kInt32,
      "block_table and seq_lens must be int32");
  TORCH_CHECK(q.dim() == 3 && q.size(2) == kDraftD && q.stride(2) == 1,
              "q must be [rows, heads, 128] with contiguous head_dim");
  TORCH_CHECK(k_cache.dim() == 4 && k_cache.size(3) == kDraftD &&
                  k_cache.stride(3) == 1 && v_cache.stride(3) == 1,
              "KV cache must be [blocks, block_size, kv_heads, 128]");
  const int rows = q.size(0);
  const int num_heads_q = q.size(1);
  const int num_heads_kv = k_cache.size(2);
  TORCH_CHECK(num_heads_q == kDraftQPerKv * num_heads_kv,
              "DFlash draft GQA4 decode requires four query heads per KV head");
  TORCH_CHECK(rows % kDraftRows == 0, "rows must be a multiple of 8");
  TORCH_CHECK(q.stride(0) % 8 == 0 && q.stride(1) % 8 == 0 &&
                  k_cache.stride(0) % 8 == 0 && k_cache.stride(1) % 8 == 0 &&
                  k_cache.stride(2) % 8 == 0 && v_cache.stride(0) % 8 == 0 &&
                  v_cache.stride(1) % 8 == 0 && v_cache.stride(2) % 8 == 0,
              "q and KV strides must be 16-byte aligned");
  TORCH_CHECK(tmp_out.size(0) >= rows && tmp_out.size(2) >= num_partitions &&
                  max_logits.size(2) >= num_partitions,
              "DFlash draft GQA4 workspace is too small");
  TORCH_CHECK(window_size_left >= 0 && num_partitions > 0,
              "DFlash draft GQA4 decode requires a left sliding window");
  if (rows == 0) {
    return out;
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(q));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      dflash_draft_gqa4_d128_partition_kernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize, kDraftSmemBytes));

  const dim3 grid(rows / kDraftRows, num_heads_kv,
                  static_cast<int>(num_partitions));
  dflash_draft_gqa4_d128_partition_kernel<<<grid, kDraftThreads,
                                            kDraftSmemBytes, stream>>>(
      reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(k_cache.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(v_cache.data_ptr<at::Half>()),
      tmp_out.data_ptr<float>(), max_logits.data_ptr<float>(),
      exp_sums.data_ptr<float>(), block_table.data_ptr<int>(),
      seq_lens.data_ptr<int>(), static_cast<int>(block_table.stride(0)),
      static_cast<int>(k_cache.size(1)), q.stride(0), q.stride(1),
      tmp_out.stride(0), tmp_out.stride(1), tmp_out.stride(2),
      max_logits.stride(0), max_logits.stride(1), k_cache.stride(0),
      k_cache.stride(1), k_cache.stride(2), v_cache.stride(0),
      v_cache.stride(1), v_cache.stride(2), static_cast<float>(softmax_scale),
      static_cast<int>(window_size_left));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  dflash_draft_gqa4_d128_reduce_kernel<<<dim3(rows, num_heads_q), kDraftD, 0,
                                         stream>>>(
      tmp_out.data_ptr<float>(), max_logits.data_ptr<float>(),
      exp_sums.data_ptr<float>(),
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
      static_cast<int>(num_partitions), tmp_out.stride(0), tmp_out.stride(1),
      tmp_out.stride(2), max_logits.stride(0), max_logits.stride(1),
      out.stride(0), out.stride(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
