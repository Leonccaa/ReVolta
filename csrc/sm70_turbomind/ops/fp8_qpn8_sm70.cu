// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// The QPN8 execution layout is derived from dnv2003/v100-skinny (MIT) and
// its block-scale adaptation in haohervchb/sglang-V100. Automatic operator
// dispatch is restricted to accepted SM70 tensor/layout contracts and can be
// disabled with VLLM_SM70_FP8_QPN8=0.
// See LICENSE.v100-skinny in this directory for the retained MIT notice.

#include <torch/all.h>
#include <torch/library.h>

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <mutex>

#include "activation_pack_sm70.cuh"
#include "qpn_pair_sm70.cuh"

namespace {

__device__ __forceinline__ void fp8x8_to_half2x4(uint2 q, half2 out[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const unsigned b0 = (q.x >> (8 * i)) & 0xffu;
    const unsigned b1 = (q.y >> (8 * i)) & 0xffu;
    const unsigned h0 = ((b0 & 0x80u) << 8) | ((b0 & 0x7fu) << 7);
    const unsigned h1 = ((b1 & 0x80u) << 8) | ((b1 & 0x7fu) << 7);
    const unsigned packed = h0 | (h1 << 16);
    out[i] = *reinterpret_cast<const half2*>(&packed);
  }
}

__device__ __forceinline__ void fp8x8_to_half2x4_fast(uint2 q, half2 out[4]) {
  constexpr unsigned kSign = 0x80008000u;
  constexpr unsigned kExponentMantissa = 0x3f803f80u;
  unsigned permuted[4];
  permuted[0] = __byte_perm(q.x, q.y, 0x0400);
  permuted[1] = __byte_perm(q.x, q.y, 0x0501);
  permuted[2] = __byte_perm(q.x, q.y, 0x0602);
  permuted[3] = __byte_perm(q.x, q.y, 0x0703);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const unsigned value =
        ((permuted[i] << 8) & kSign) | ((permuted[i] << 7) & kExponentMantissa);
    out[i] = *reinterpret_cast<const half2*>(&value);
  }
}

// Offset-binary INT8 (u = int8 + 128 in [0, 255]) -> exact FP16 (int8 / 128.0).
// 0x4800 | u is exact FP16 (8.0 + u / 128.0); subtracting 9.0 gives int8 /
// 128.0 with zero rounding error across all 256 codes and half the ALU ops of
// E4M3.
__device__ __forceinline__ void int8x8_to_half2x4_fast(uint2 q, half2 out[4]) {
  constexpr unsigned kMask = 0x00ff00ffu;
  constexpr unsigned kExp8 = 0x48004800u;
  const half2 kNine = __float2half2_rn(9.0f);
  unsigned permuted[4];
  permuted[0] = (__byte_perm(q.x, q.y, 0x0400) & kMask) | kExp8;
  permuted[1] = (__byte_perm(q.x, q.y, 0x0501) & kMask) | kExp8;
  permuted[2] = (__byte_perm(q.x, q.y, 0x0602) & kMask) | kExp8;
  permuted[3] = (__byte_perm(q.x, q.y, 0x0703) & kMask) | kExp8;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    out[i] = __hsub2(*reinterpret_cast<const half2*>(&permuted[i]), kNine);
  }
}

template <bool Int8, bool FastDecoder = true>
__device__ __forceinline__ void qpn8_to_half2(uint4 q, half2 weights[8]) {
  if constexpr (Int8) {
    const unsigned words[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        // Same signed-byte conversion as qsa_rows_int8_sm70.cu, with
        // QPN8's low/high bytes taken from different words.
        const unsigned pair =
            __byte_perm(words[2 * j], words[2 * j + 1], 0x0400u + 0x0101u * i);
        const unsigned biased = (pair & 0x00ff00ffu) ^ 0x64806480u;
        const unsigned bias = 0x64806480u;  // half2(1152, 1152)
        weights[4 * j + i] = __hsub2(*reinterpret_cast<const half2*>(&biased),
                                     *reinterpret_cast<const half2*>(&bias));
      }
    }
  } else if constexpr (FastDecoder) {
    fp8x8_to_half2x4_fast(make_uint2(q.x, q.y), weights);
    fp8x8_to_half2x4_fast(make_uint2(q.z, q.w), weights + 4);
  } else {
    fp8x8_to_half2x4(make_uint2(q.x, q.y), weights);
    fp8x8_to_half2x4(make_uint2(q.z, q.w), weights + 4);
  }
}

// Unset keeps `fallback`; only an exact "1" enables a route.
inline bool qpn8_env_exact_one(const char* name, bool fallback) {
  const char* raw = std::getenv(name);
  return raw ? raw[0] == '1' && raw[1] == '\0' : fallback;
}

constexpr int kQpn8PrepareThreads = 256;

__device__ __forceinline__ int qpn8_col_from_lane(int lane) {
  return ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
}

__device__ __forceinline__ int qpn8_lane_from_col(int col) {
  return (col & 3) | (((col >> 3) & 3) << 2) | (((col >> 2) & 1) << 4);
}

__device__ __forceinline__ int qpn8_physical_k(int logical_k) {
  const int local = logical_k & 7;
  return (logical_k & 8) + (local >> 1) + ((local & 1) << 2);
}

__global__ void fp8_qpn8_prepack_sm70_kernel(
    uint8_t* __restrict__ codes, const uint8_t* __restrict__ qweight, int n,
    int k) {
  const size_t index =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t numel = static_cast<size_t>(n) * k;
  if (index >= numel) {
    return;
  }

  const int row = static_cast<int>(index / k);
  const int logical_k = static_cast<int>(index % k);
  const int tile = row >> 5;
  const int lane = qpn8_lane_from_col(row & 31);
  const int group = logical_k >> 4;
  const int physical_k = qpn8_physical_k(logical_k & 15);
  const int groups_k16 = k >> 4;
  const size_t packed_index =
      (((static_cast<size_t>(tile) * groups_k16 + group) * 32 + lane) * 16 +
       physical_k);
  codes[packed_index] = qweight[index];
}

__global__ void fp8_qpn8_scale_sm70_kernel(half* __restrict__ group_scales,
                                           const float* __restrict__ scales,
                                           int n_blocks, int k_blocks) {
  const int n_tiles = n_blocks * 4;
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int numel = k_blocks * n_tiles;
  if (index >= numel) {
    return;
  }

  const int k_block = index / n_tiles;
  const int n_tile = index - k_block * n_tiles;
  const float s = scales[(n_tile >> 2) * k_blocks + k_block];
  const float scaled =
      isfinite(s) ? fminf(fmaxf(s * 256.0f, -65504.0f), 65504.0f) : 0.0f;
  group_scales[index] = __float2half(scaled);
}

template <bool Int8>
__global__ void fp8_qpn8_channel_scale_sm70_kernel(
    half* __restrict__ channel_scales, const float* __restrict__ scales,
    int n) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col < n) {
    // The FP8 bit decoder produces E4M3 values divided by 256.
    const float s = scales[col] * (Int8 ? 1.0f : 256.0f);
    const float scaled =
        isfinite(s) ? fminf(fmaxf(s, -65504.0f), 65504.0f) : 0.0f;
    channel_scales[col] = __float2half(scaled);
  }
}

__global__ void int8_qpn8_prepack_sm70_kernel(
    uint8_t* __restrict__ codes, const int8_t* __restrict__ qweight, int n,
    int k) {
  const size_t index =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t numel = static_cast<size_t>(n) * k;
  if (index >= numel) {
    return;
  }

  const int row = static_cast<int>(index / k);
  const int logical_k = static_cast<int>(index % k);
  const int tile = row >> 5;
  const int lane = qpn8_lane_from_col(row & 31);
  const int group = logical_k >> 4;
  const int physical_k = qpn8_physical_k(logical_k & 15);
  const int groups_k16 = k >> 4;
  const size_t packed_index =
      (((static_cast<size_t>(tile) * groups_k16 + group) * 32 + lane) * 16 +
       physical_k);
  codes[packed_index] =
      static_cast<uint8_t>(static_cast<int>(qweight[index]) + 128);
}

__global__ void int8_qpn8_row_group_scale_sm70_kernel(
    half* __restrict__ group_scales, const float* __restrict__ scales, int n,
    int k_blocks) {
  const size_t index =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t numel = static_cast<size_t>(k_blocks) * n;
  if (index >= numel) {
    return;
  }
  const int k_block = static_cast<int>(index / n);
  const int col = static_cast<int>(index - static_cast<size_t>(k_block) * n);
  const float s = scales[static_cast<size_t>(col) * k_blocks + k_block];
  // Scale by 128.0f to cancel the 1/128 factor in int8x8_to_half2x4_fast and
  // keep stored FP16 scales in the normal weight-magnitude range.
  const float scaled =
      isfinite(s) ? fminf(fmaxf(s * 128.0f, -65504.0f), 65504.0f) : 0.0f;
  group_scales[index] = __float2half_rn(scaled);
}

template <bool RowGroupInt8 = false, bool Int8 = false>
__global__ void fp8_qpn8_dequantize_sm70_kernel(
    half* __restrict__ output, const uint8_t* __restrict__ codes,
    const half* __restrict__ group_scales, int n, int k, bool channel_scales) {
  const size_t word_index =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t word_count = static_cast<size_t>(n) * k / 16;
  if (word_index >= word_count) {
    return;
  }

  const int groups_k16 = k >> 4;
  const int lane = static_cast<int>(word_index & 31);
  const size_t tile_word = word_index >> 5;
  const int group = static_cast<int>(tile_word % groups_k16);
  const int tile = static_cast<int>(tile_word / groups_k16);
  const int col = tile * 32 + qpn8_col_from_lane(lane);
  const int tiles_n32 = n >> 5;
  const half scale =
      RowGroupInt8
          ? group_scales[static_cast<size_t>(group >> 3) * n + col]
          : (channel_scales ? group_scales[col]
                            : group_scales[(group >> 3) * tiles_n32 + tile]);
  const half2 scale2 = __halves2half2(scale, scale);
  const uint4 packed = reinterpret_cast<const uint4*>(codes)[word_index];
  half2 weights[8];
  if constexpr (RowGroupInt8) {
    int8x8_to_half2x4_fast(make_uint2(packed.x, packed.y), weights);
    int8x8_to_half2x4_fast(make_uint2(packed.z, packed.w), weights + 4);
  } else {
    qpn8_to_half2<Int8>(packed, weights);
  }

#pragma unroll
  for (int pair = 0; pair < 8; ++pair) {
    const half2 value = __hmul2(weights[pair], scale2);
    const int k_base = group * 16 + pair * 2;
    output[static_cast<size_t>(k_base) * n + col] = __low2half(value);
    output[static_cast<size_t>(k_base + 1) * n + col] = __high2half(value);
  }
}

__global__ void fp8_qpn8_silu_and_mul_sm70_kernel(
    half* __restrict__ output, const half* __restrict__ gate_up, int rows,
    int hidden) {
  const int row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const half* row_input = gate_up + static_cast<size_t>(row) * hidden * 2;
  half* row_output = output + static_cast<size_t>(row) * hidden;
  for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
    const float gate = __half2float(row_input[col]);
    const float silu = gate / (1.0f + __expf(-gate));
    row_output[col] = __hmul(__float2half(silu), row_input[hidden + col]);
  }
}

#define VLLM_SM70_MMA_8N8K4(C, A0, A1, B0, B1)                      \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

__global__ void fp8_qpn8_ba_split_copy_sm70_kernel(
    const half* __restrict__ qkvz, const half* __restrict__ ba,
    half* __restrict__ qkv, half* __restrict__ z, half* __restrict__ b,
    half* __restrict__ a, int m, int kQkvN, int kZN, int kBAN) {
  const int kQkvzN = kQkvN + kZN;
  const int kOutputN = kQkvzN + kBAN;
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= m * kOutputN) {
    return;
  }
  const int row = index / kOutputN;
  const int col = index - row * kOutputN;
  if (col < kQkvN) {
    qkv[static_cast<size_t>(row) * kQkvN + col] =
        qkvz[static_cast<size_t>(row) * kQkvzN + col];
  } else if (col < kQkvzN) {
    z[static_cast<size_t>(row) * kZN + col - kQkvN] =
        qkvz[static_cast<size_t>(row) * kQkvzN + col];
  } else if (col < kQkvzN + kBAN / 2) {
    b[static_cast<size_t>(row) * (kBAN / 2) + col - kQkvzN] =
        ba[static_cast<size_t>(row) * kBAN + col - kQkvzN];
  } else {
    a[static_cast<size_t>(row) * (kBAN / 2) + col - kQkvzN - kBAN / 2] =
        ba[static_cast<size_t>(row) * kBAN + col - kQkvzN];
  }
}

template <int SplitK, int NAcc, bool FastDecoder, bool PrefetchCodes,
          bool M1Only = false, bool FusedBA = false, bool SplitOutputs = false,
          int RowTiles = 1, bool RowGroupInt8 = false, bool Int8 = false>
__global__ void fp8_qpn8_sm70_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, half* __restrict__ output,
    half* __restrict__ z_output, const half* __restrict__ ba_weight,
    half* __restrict__ ba_output, half* __restrict__ b_output,
    half* __restrict__ a_output, int ba_n, int qkv_n, int n, int k, int m,
    bool channel_scales) {
  static_assert(RowTiles == 1 || RowTiles == 2,
                "QPN8 supports one or two 8-row tiles");
  static_assert(!M1Only || RowTiles == 1,
                "QPN8 M=1 specialization uses one row tile");
  __shared__ float partials[SplitK][M1Only ? 32 : RowTiles * 256];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int tile = blockIdx.x;
  if constexpr (FusedBA) {
    const int qpn_tiles = n >> 5;
    if (tile >= qpn_tiles) {
      constexpr int kBARowsPerBlock = 2;
      constexpr int kBAThreadsPerRow = 256;
      const int ba_blocks_per_token = (ba_n + 1) / kBARowsPerBlock;
      const int token = M1Only ? 0 : (tile - qpn_tiles) / ba_blocks_per_token;
      const int ba_block = (tile - qpn_tiles) % ba_blocks_per_token;
      const int ba_group = threadIdx.x / kBAThreadsPerRow;
      const int ba_thread = threadIdx.x % kBAThreadsPerRow;
      const int ba_warp = ba_thread >> 5;
      const int ba_row = ba_block * kBARowsPerBlock + ba_group;
      float value = 0.0f;
      const half2* input2 = reinterpret_cast<const half2*>(
          input + static_cast<size_t>(token) * k);
      const half2* weight2 = reinterpret_cast<const half2*>(
          ba_weight + static_cast<size_t>(ba_row) * k);
      for (int pair = ba_thread; pair < k / 2; pair += kBAThreadsPerRow) {
        const float2 x = __half22float2(__ldg(input2 + pair));
        const float2 weight = __half22float2(__ldg(weight2 + pair));
        value = fmaf(x.x, weight.x, value);
        value = fmaf(x.y, weight.y, value);
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffU, value, offset);
      }
      if (lane == 0) {
        partials[ba_group][ba_warp] = value;
      }
      __syncthreads();
      if (ba_warp == 0) {
        value = lane < 8 ? partials[ba_group][lane] : 0.0f;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          value += __shfl_down_sync(0xffffffffU, value, offset);
        }
        if (lane == 0 && ba_row < ba_n) {
          if constexpr (SplitOutputs) {
            if (ba_row < ba_n / 2) {
              b_output[static_cast<size_t>(token) * (ba_n / 2) + ba_row] =
                  __float2half(value);
            } else {
              a_output[static_cast<size_t>(token) * (ba_n / 2) + ba_row -
                       ba_n / 2] = __float2half(value);
            }
          } else {
            ba_output[static_cast<size_t>(token) * ba_n + ba_row] =
                __float2half(value);
          }
        }
      }
      return;
    }
  }
  const int quadpair = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int groups_k16 = k >> 4;
  const int groups_per_warp = groups_k16 / SplitK;
  const int group_begin = warp * groups_per_warp;
  const int tiles_n32 = n >> 5;
  const uint4* code_ptr = reinterpret_cast<const uint4*>(codes) +
                          static_cast<size_t>(tile) * groups_k16 * 32 + lane;
  const half* scale_ptr = group_scales + tile;

  float accum[RowTiles][NAcc][8];
#pragma unroll
  for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
#pragma unroll
    for (int chain = 0; chain < NAcc; ++chain) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        accum[row_tile][chain][i] = 0.0f;
      }
    }
  }
  const int col = tile * 32 + qpn8_col_from_lane(lane);
  const half* row_group_scale_ptr = group_scales + col;
  int loaded_scale_group = -1;
  half loaded_scale = (!RowGroupInt8 && channel_scales)
                          ? __ldg(group_scales + col)
                          : __float2half(0.0f);
  uint4 prefetched = make_uint4(0, 0, 0, 0);
  if constexpr (PrefetchCodes) {
    prefetched = __ldcs(code_ptr + static_cast<size_t>(group_begin) * 32);
  }
  const half* single_input_row =
      (RowTiles == 1 && m > 0)
          ? (input + static_cast<size_t>(row < m ? row : (m - 1)) * k)
          : nullptr;

#pragma unroll 4
  for (int group = group_begin; group < group_begin + groups_per_warp;
       ++group) {
    const int scale_group = group >> 3;
    if constexpr (RowGroupInt8) {
      if (scale_group != loaded_scale_group) {
        loaded_scale =
            __ldg(row_group_scale_ptr + static_cast<size_t>(scale_group) * n);
        loaded_scale_group = scale_group;
      }
    } else if (!channel_scales && scale_group != loaded_scale_group) {
      loaded_scale =
          __ldg(scale_ptr + static_cast<size_t>(scale_group) * tiles_n32);
      loaded_scale_group = scale_group;
    }

    const uint4 packed =
        PrefetchCodes ? prefetched
                      : __ldcs(code_ptr + static_cast<size_t>(group) * 32);
    uint4 next = make_uint4(0, 0, 0, 0);
    if constexpr (PrefetchCodes) {
      if (group + 1 < group_begin + groups_per_warp) {
        next = __ldcs(code_ptr + static_cast<size_t>(group + 1) * 32);
      }
    }
    half2 weights[8];
    if constexpr (RowGroupInt8) {
      int8x8_to_half2x4_fast(make_uint2(packed.x, packed.y), weights);
      int8x8_to_half2x4_fast(make_uint2(packed.z, packed.w), weights + 4);
    } else {
      qpn8_to_half2<Int8, FastDecoder>(packed, weights);
    }

    const half2 scale2 = __halves2half2(loaded_scale, loaded_scale);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      weights[i] = __hmul2(weights[i], scale2);
    }

    const unsigned* b = reinterpret_cast<const unsigned*>(weights);
#pragma unroll
    for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
      uint4 input01 = make_uint4(0, 0, 0, 0);
      uint4 input23 = make_uint4(0, 0, 0, 0);
      if constexpr (RowTiles == 1) {
        if (single_input_row != nullptr) {
          input01 =
              *reinterpret_cast<const uint4*>(single_input_row + group * 16);
          input23 = *reinterpret_cast<const uint4*>(single_input_row +
                                                    group * 16 + 8);
        }
      } else {
        const int input_row_idx = row_tile * 8 + row;
        if (input_row_idx < m) {
          const half* input_row =
              input + static_cast<size_t>(input_row_idx) * k;
          input01 = *reinterpret_cast<const uint4*>(input_row + group * 16);
          input23 = *reinterpret_cast<const uint4*>(input_row + group * 16 + 8);
        }
      }

      const unsigned* a0 = reinterpret_cast<const unsigned*>(&input01);
      const unsigned* a1 = reinterpret_cast<const unsigned*>(&input23);
      VLLM_SM70_MMA_8N8K4(accum[row_tile][0], a0[0], a0[1], b[0], b[1]);
      VLLM_SM70_MMA_8N8K4(accum[row_tile][1 % NAcc], a0[2], a0[3], b[2], b[3]);
      VLLM_SM70_MMA_8N8K4(accum[row_tile][2 % NAcc], a1[0], a1[1], b[4], b[5]);
      VLLM_SM70_MMA_8N8K4(accum[row_tile][3 % NAcc], a1[2], a1[3], b[6], b[7]);
    }
    if constexpr (PrefetchCodes) {
      prefetched = next;
    }
  }

#pragma unroll
  for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
#pragma unroll
    for (int chain = 1; chain < NAcc; ++chain) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        accum[row_tile][0][i] += accum[row_tile][chain][i];
      }
    }
  }

  if constexpr (M1Only) {
    if ((lane & 17) == 0) {
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
#pragma unroll
        for (int offset = 0; offset < 2; ++offset) {
          const int i = pair * 4 + offset;
          const int output_col =
              offset | (((lane >> 1) & 1) << 1) | (pair << 2);
          partials[warp][quadpair * 8 + output_col] = accum[0][0][i];
        }
      }
    }
  } else {
#pragma unroll
    for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int output_row =
            row_tile * 8 + (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
        const int output_col =
            (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
        partials[warp][output_row * 32 + quadpair * 8 + output_col] =
            accum[row_tile][0][i];
      }
    }
  }
  __syncthreads();

  constexpr int kOutputElements = M1Only ? 32 : RowTiles * 256;
  for (int element = threadIdx.x; element < kOutputElements;
       element += blockDim.x) {
    float value = 0.0f;
#pragma unroll
    for (int k_warp = 0; k_warp < SplitK; ++k_warp) {
      value += partials[k_warp][element];
    }
    if constexpr (M1Only) {
      const int output_col = tile * 32 + element;
      if constexpr (SplitOutputs) {
        if (output_col < qkv_n) {
          output[output_col] = __float2half(value);
        } else {
          z_output[output_col - qkv_n] = __float2half(value);
        }
      } else {
        output[output_col] = __float2half(value);
      }
    } else {
      const int output_row = element >> 5;
      const int output_col = element & 31;
      if (output_row < m) {
        const int col = tile * 32 + output_col;
        if constexpr (SplitOutputs) {
          if (col < qkv_n) {
            output[static_cast<size_t>(output_row) * qkv_n + col] =
                __float2half(value);
          } else {
            z_output[static_cast<size_t>(output_row) * (n - qkv_n) + col -
                     qkv_n] = __float2half(value);
          }
        } else {
          output[static_cast<size_t>(output_row) * n + col] =
              __float2half(value);
        }
      }
    }
  }
}

template <int SplitK, int NAcc, bool FastDecoder, bool PrefetchCodes,
          bool M1Only = false, int RowTiles = 1, bool RowGroupInt8 = false,
          bool Int8 = false>
void launch_fp8_qpn8_sm70(const uint8_t* codes, const half* group_scales,
                          const half* input, half* output, int n, int k, int m,
                          bool channel_scales, cudaStream_t stream) {
  fp8_qpn8_sm70_kernel<SplitK, NAcc, FastDecoder, PrefetchCodes, M1Only, false,
                       false, RowTiles, RowGroupInt8, Int8>
      <<<(n / 32), (32 * SplitK), 0, stream>>>(
          codes, group_scales, input, output, nullptr, nullptr, nullptr,
          nullptr, nullptr, 0, n, n, k, m, channel_scales);
}

template <bool Int8>
struct Qpn8PairReader {
  static constexpr bool kFp4 = false;
  const uint4* codes;
  half2 scale;

  __device__ Qpn8PairReader(const uint8_t* w, const void* s, int tile,
                            int groups, int lane, float) {
    codes = reinterpret_cast<const uint4*>(w) +
            static_cast<size_t>(tile) * groups * 32 + lane;
    const int col = ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
    const half h = __ldg(static_cast<const half*>(s) + tile * 32 + col);
    scale = __halves2half2(h, h);
  }

  __device__ __forceinline__ void load(int group, half2* weights) const {
    const uint4 q = __ldcs(codes + static_cast<size_t>(group) * 32);
    qpn8_to_half2<Int8, false>(q, weights);
#pragma unroll
    for (int j = 0; j < 8; ++j) weights[j] = __hmul2(weights[j], scale);
  }
};

struct Int8RowGroupPairReader {
  static constexpr bool kFp4 = false;
  const uint4* codes;
  const half* scale_col;
  int n_stride;
  int loaded_scale_group;
  half2 scale;

  __device__ Int8RowGroupPairReader(const uint8_t* w, const void* s, int tile,
                                    int groups, int lane, float n_as_float) {
    codes = reinterpret_cast<const uint4*>(w) +
            static_cast<size_t>(tile) * groups * 32 + lane;
    const int col = ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
    scale_col = static_cast<const half*>(s) + tile * 32 + col;
    n_stride = static_cast<int>(n_as_float);
    loaded_scale_group = -1;
    scale = __float2half2_rn(0.0f);
  }

  __device__ __forceinline__ void load(int group, half2* weights) {
    const int sg = group >> 3;
    if (sg != loaded_scale_group) {
      const half h = __ldg(scale_col + static_cast<size_t>(sg) * n_stride);
      scale = __halves2half2(h, h);
      loaded_scale_group = sg;
    }
    const uint4 q = __ldcs(codes + static_cast<size_t>(group) * 32);
    int8x8_to_half2x4_fast(make_uint2(q.x, q.y), weights);
    int8x8_to_half2x4_fast(make_uint2(q.z, q.w), weights + 4);
#pragma unroll
    for (int j = 0; j < 8; ++j) weights[j] = __hmul2(weights[j], scale);
  }
};

// M32-class two-phase GEMM with a templated row-tile count: RowTiles=4 covers
// M=17..32 (four independent 8-row accumulator tiles), RowTiles=2 covers
// M=9..16. Keeping all logical split-K warps resident would require 64 KiB of
// static reduction storage for split-16. Instead, half as many physical warps
// execute the original logical warp ranges in two ordered phases. The compact
// first-half sum lets the final reduction retain the exact
// p0 + ... + p(SplitK-1) order. Each projection uses
// (SplitK / 2 + 1) * RowTiles * 1 KiB of reduction storage and reuses B over
// all RowTiles * 8 rows.
// BlockScaled=true switches the scale operand from the channel layout
// [N] (K-invariant, loaded once per column) to the block layout
// [K/128, N_total/32] consumed in-loop every eight k16-groups, mirroring the
// M<=8 packed kernel's reload pattern. false preserves the original channel
// semantics bit-for-bit.
template <int SplitK, bool PackedInput = false, bool Gated = false,
          bool FullRows = false, bool FusedBA = false, bool BlockScaled = false,
          int RowTiles = 4, int KUnroll = 0, bool RowGroupInt8 = false,
          bool Int8 = false>
__global__ __launch_bounds__(
    32 * (SplitK / 2) * (Gated ? 2 : 1),
    (32 * (SplitK / 2) * (Gated ? 2 : 1) == 128)
        ? 3
        : 2) void fp8_qpn8_m32_twophase_sm70_kernel(const uint8_t* __restrict__ codes,
                                                    const half* __restrict__ channel_scales,
                                                    const half* __restrict__ input,
                                                    half* __restrict__ output,
                                                    half* __restrict__ k16_output,
                                                    int n, int k, int m,
                                                    vllm::sm70::Sm70FusedBa
                                                        fused_ba) {
  static_assert(SplitK == 8 || SplitK == 12 || SplitK == 16,
                "M32 two-phase QPN8 supports split-8, split-12 or split-16");
  static_assert(RowTiles == 2 || RowTiles == 4 || RowTiles == 5,
                "two-phase QPN8 supports two, four or five row tiles");
  static_assert(KUnroll == 0 || KUnroll == 1 || KUnroll == 2 || KUnroll == 4,
                "M32 two-phase QPN8 K-unroll must be 0 (auto), 1, 2 or 4");
  if constexpr (FullRows) m = RowTiles * 8;
  constexpr int kPhysicalWarps = SplitK / 2;
  constexpr int kRowTiles = RowTiles;
  constexpr int kOutputElements = kRowTiles * 256;
  // With four or five row tiles, unrolling four K groups exceeds 128 registers
  // and prevents a second CTA from residing on an SM70 SM.
  constexpr int kKUnroll =
      RowTiles >= 4 ? 1 : (KUnroll > 0 ? KUnroll : (PackedInput ? 1 : 4));
  constexpr int kProjections = Gated ? 2 : 1;
  constexpr int kThreads = 32 * kPhysicalWarps * kProjections;
  constexpr int kPartialSlots = (kOutputElements + kThreads - 1) / kThreads;
  constexpr int kUpSmemSlots = (RowTiles == 5 && Gated && SplitK == 8) ? 2 : 0;
  constexpr int kUpRegSlots =
      (RowTiles == 5 && Gated) ? (kPartialSlots - kUpSmemSlots) : 1;
  __shared__ float reduction_storage[kProjections]
                                    [kPhysicalWarps + (RowTiles <= 4 ? 1 : 0)]
                                    [kOutputElements];
  __shared__ float first_sum_smem[RowTiles == 5 ? kOutputElements : 1];
  __shared__ float
      first_sum_up_smem[kUpSmemSlots > 0 ? kUpSmemSlots * kThreads : 1];
  if constexpr (FusedBA) {
    const int tiles = n / 32;
    if (blockIdx.x >= tiles) {
      const int column_tiles = (fused_ba.ba_n + 31) / 32;
      const int tile = blockIdx.x - tiles;
      vllm::sm70::fused_ba_tile<kPhysicalWarps>(
          input, fused_ba, &reduction_storage[0][0][0],
          (tile / column_tiles) * 8, k, m, (tile % column_tiles) * 32);
      return;
    }
  }

  const int lane = threadIdx.x & 31;
  const int warp =
      Gated ? (threadIdx.x >> 5) % kPhysicalWarps : threadIdx.x >> 5;
  const int projection = Gated ? (threadIdx.x >> 5) / kPhysicalWarps : 0;
  const int tile = blockIdx.x + projection * (n / 32);
  const int quadpair = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int groups_k16 = k >> 4;
  const int groups_per_warp = groups_k16 / SplitK;
  const uint4* code_ptr = reinterpret_cast<const uint4*>(codes) +
                          static_cast<size_t>(tile) * groups_k16 * 32 + lane;
  // Block scales reuse the [K/128, N_total/32] layout of the M<=8 packed
  // kernel: one half per (scale_group, tile) pair, broadcast into a half2 for
  // the weight dequant. With Gated, both projections' codes live in one tile
  // stream, so the scale row stride spans both projections' tiles. Channel
  // scales keep their per-column K-invariant semantics.
  const int scale_row_tiles =
      RowGroupInt8 ? ((Gated ? 2 : 1) * n) : ((Gated ? 2 : 1) * (n >> 5));
  const half* block_scale_ptr =
      RowGroupInt8 ? (channel_scales + tile * 32 + qpn8_col_from_lane(lane))
                   : (channel_scales + tile);
  half loaded_scale;
  int loaded_scale_group = -1;
  half next_scale = __float2half(0.0f);
  half2 scale2;
  if constexpr (BlockScaled) {
    loaded_scale = __float2half(0.0f);
  } else {
    loaded_scale = __ldg(channel_scales + tile * 32 + qpn8_col_from_lane(lane));
  }
  scale2 = __halves2half2(loaded_scale, loaded_scale);
  float first_sum_up[kUpRegSlots] = {};

  constexpr int kNAcc = (RowTiles == 5) ? 1 : 2;
#pragma unroll
  for (int phase = 0; phase < 2; ++phase) {
    float accum[kRowTiles][kNAcc][8];
#pragma unroll
    for (int row_tile = 0; row_tile < kRowTiles; ++row_tile) {
#pragma unroll
      for (int chain = 0; chain < kNAcc; ++chain) {
#pragma unroll
        for (int index = 0; index < 8; ++index) {
          accum[row_tile][chain][index] = 0.0f;
        }
      }
    }

    const int logical_warp = warp + phase * kPhysicalWarps;
    const int group_begin = logical_warp * groups_per_warp;
    constexpr bool kPrefetch = FullRows;
    uint4 next_codes = make_uint4(0, 0, 0, 0);
    if constexpr (kPrefetch) {
      next_codes = __ldcs(code_ptr + static_cast<size_t>(group_begin) * 32);
    }
    if constexpr (BlockScaled) {
      loaded_scale_group = -1;
      next_scale = __float2half(0.0f);
      if constexpr (kPrefetch) {
        next_scale =
            __ldg(block_scale_ptr +
                  static_cast<size_t>(group_begin >> 3) * scale_row_tiles);
      }
    }
#pragma unroll kKUnroll
    for (int group = group_begin; group < group_begin + groups_per_warp;
         ++group) {
      if constexpr (BlockScaled) {
        const int scale_group = group >> 3;
        if (scale_group != loaded_scale_group) {
          if constexpr (kPrefetch) {
            loaded_scale = next_scale;
            const int next_sg = scale_group + 1;
            if ((next_sg << 3) < group_begin + groups_per_warp) {
              next_scale =
                  __ldg(block_scale_ptr +
                        static_cast<size_t>(next_sg) * scale_row_tiles);
            }
          } else {
            loaded_scale =
                __ldg(block_scale_ptr +
                      static_cast<size_t>(scale_group) * scale_row_tiles);
          }
          loaded_scale_group = scale_group;
          scale2 = __halves2half2(loaded_scale, loaded_scale);
        }
      }
      const uint4 packed =
          kPrefetch ? next_codes
                    : __ldcs(code_ptr + static_cast<size_t>(group) * 32);
      if constexpr (kPrefetch) {
        if (group + 1 < group_begin + groups_per_warp) {
          next_codes = __ldcs(code_ptr + static_cast<size_t>(group + 1) * 32);
        }
      }
      half2 weights[8];
      if constexpr (RowGroupInt8) {
        int8x8_to_half2x4_fast(make_uint2(packed.x, packed.y), weights);
        int8x8_to_half2x4_fast(make_uint2(packed.z, packed.w), weights + 4);
      } else {
        qpn8_to_half2<Int8>(packed, weights);
      }
#pragma unroll
      for (int index = 0; index < 8; ++index) {
        weights[index] = __hmul2(weights[index], scale2);
      }

      const unsigned* b = reinterpret_cast<const unsigned*>(weights);
#pragma unroll
      for (int row_tile = 0; row_tile < kRowTiles; ++row_tile) {
        uint4 input01 = make_uint4(0, 0, 0, 0);
        uint4 input23 = make_uint4(0, 0, 0, 0);
        const int input_row_idx = row_tile * 8 + row;
        if (input_row_idx < m) {
          const half* input_row =
              PackedInput
                  ? input +
                        (static_cast<size_t>(group) * m + input_row_idx) * 16
                  : input + static_cast<size_t>(input_row_idx) * k + group * 16;
          input01 = *reinterpret_cast<const uint4*>(input_row);
          input23 = *reinterpret_cast<const uint4*>(input_row + 8);
        }
        const unsigned* a0 = reinterpret_cast<const unsigned*>(&input01);
        const unsigned* a1 = reinterpret_cast<const unsigned*>(&input23);
        VLLM_SM70_MMA_8N8K4(accum[row_tile][0], a0[0], a0[1], b[0], b[1]);
        VLLM_SM70_MMA_8N8K4(accum[row_tile][1 % kNAcc], a0[2], a0[3], b[2],
                            b[3]);
        VLLM_SM70_MMA_8N8K4(accum[row_tile][0], a1[0], a1[1], b[4], b[5]);
        VLLM_SM70_MMA_8N8K4(accum[row_tile][1 % kNAcc], a1[2], a1[3], b[6],
                            b[7]);
      }
    }

#pragma unroll
    for (int row_tile = 0; row_tile < kRowTiles; ++row_tile) {
#pragma unroll
      for (int index = 0; index < 8; ++index) {
        if constexpr (kNAcc == 2) {
          accum[row_tile][0][index] += accum[row_tile][1][index];
        }
        const int output_row =
            row_tile * 8 + (index & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
        const int output_col =
            (index & 1) | (((lane >> 1) & 1) << 1) | ((index >> 2) << 2);
        reduction_storage[projection][warp]
                         [output_row * 32 + quadpair * 8 + output_col] =
                             accum[row_tile][0][index];
      }
    }
    __syncthreads();

    auto reduce_slot = [&](int element, int slot) {
      float value = 0.0f, up = 0.0f;
      if (phase != 0) {
        if constexpr (RowTiles == 5) {
          value = first_sum_smem[element];
          if constexpr (Gated) {
            up = slot < kUpSmemSlots ? first_sum_up_smem[element]
                                     : first_sum_up[slot - kUpSmemSlots];
          }
        } else {
          value = reduction_storage[0][kPhysicalWarps][element];
          if constexpr (Gated)
            up = reduction_storage[1][kPhysicalWarps][element];
        }
      }
#pragma unroll
      for (int k_warp = 0; k_warp < kPhysicalWarps; ++k_warp) {
        value += reduction_storage[0][k_warp][element];
        if constexpr (Gated) up += reduction_storage[1][k_warp][element];
      }
      if (phase == 0) {
        if constexpr (RowTiles == 5) {
          first_sum_smem[element] = value;
          if constexpr (Gated) {
            if (slot < kUpSmemSlots) {
              first_sum_up_smem[element] = up;
            } else {
              first_sum_up[slot - kUpSmemSlots] = up;
            }
          }
        } else {
          reduction_storage[0][kPhysicalWarps][element] = value;
          if constexpr (Gated)
            reduction_storage[1][kPhysicalWarps][element] = up;
        }
      } else {
        const int output_row = element >> 5;
        const int output_col = element & 31;
        if (output_row < m) {
          if constexpr (Gated) value = (value / (1.0f + __expf(-value))) * up;
          const half result = __float2half(value);
          if constexpr (FusedBA) {
            vllm::sm70::fused_ba_store(output, fused_ba, n, output_row,
                                       blockIdx.x * 32 + output_col, result);
          } else {
            output[static_cast<size_t>(output_row) * n + blockIdx.x * 32 +
                   output_col] = result;
          }
          if constexpr (Gated) {
            if (k16_output != nullptr) {
              k16_output[vllm::sm70::k16_half_index(
                  output_row, blockIdx.x * 32 + output_col, m)] = result;
            }
          }
        }
      }
    };
    if constexpr (RowTiles == 5) {
      // Constant indices keep M40 first-phase partials in registers.
#pragma unroll
      for (int slot = 0; slot < kPartialSlots; ++slot) {
        const int element = threadIdx.x + slot * kThreads;
        if (element < kOutputElements) reduce_slot(element, slot);
      }
    } else {
      // Preserve the measured M32 reduction schedule.
      for (int element = threadIdx.x; element < kOutputElements;
           element += blockDim.x) {
        reduce_slot(element, element / kThreads);
      }
    }
    __syncthreads();
  }
}
template <int SplitK, bool PackedInput = false, bool Gated = false,
          bool BlockScaled = false, int RowTiles = 4, int KUnroll = 0,
          bool FullRows = false, bool RowGroupInt8 = false, bool Int8 = false>
void launch_fp8_qpn8_m32_twophase_sm70(const uint8_t* codes,
                                       const half* channel_scales,
                                       const half* input, half* output, int n,
                                       int k, int m, cudaStream_t stream,
                                       half* k16_output = nullptr) {
  constexpr int kPhysicalWarps = SplitK / 2;
  if constexpr (!FullRows && RowTiles == 4) {
    if (m > RowTiles * 8 && m <= (RowTiles + 1) * 8) {
      launch_fp8_qpn8_m32_twophase_sm70<SplitK, PackedInput, Gated, BlockScaled,
                                        RowTiles + 1, KUnroll, false,
                                        RowGroupInt8, Int8>(
          codes, channel_scales, input, output, n, k, m, stream, k16_output);
      return;
    }
  }
  auto kernel =
      fp8_qpn8_m32_twophase_sm70_kernel<SplitK, PackedInput, Gated, FullRows,
                                        false, BlockScaled, RowTiles, KUnroll,
                                        RowGroupInt8, Int8>;
  if constexpr (!FullRows) {
    // A full row-tile set drops the per-group row guard; the math per row is
    // identical, so this only fires when the batch fills the tile set.
    if (m == RowTiles * 8) {
      kernel =
          fp8_qpn8_m32_twophase_sm70_kernel<SplitK, PackedInput, Gated, true,
                                            false, BlockScaled, RowTiles,
                                            KUnroll, RowGroupInt8, Int8>;
    }
  }
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  kernel<<<(n / 32), (32 * kPhysicalWarps * (Gated ? 2 : 1)), 0, stream>>>(
      codes, channel_scales, input, output, k16_output, n, k, m,
      vllm::sm70::Sm70FusedBa{});
}

void launch_fp8_qpn8_ba_split_sm70(
    const uint8_t* codes, const half* group_scales, const half* input,
    half* qkv_output, half* z_output, const half* ba_weight, half* b_output,
    half* a_output, int ba_n, int qkv_n, int n, int k, bool channel_scales,
    cudaStream_t stream, bool row_group_int8 = false) {
  if (row_group_int8) {
    fp8_qpn8_sm70_kernel<16, 2, true, false, true, true, true, 1, true>
        <<<(n / 32 + (ba_n + 1) / 2), 512, 0, stream>>>(
            codes, group_scales, input, qkv_output, z_output, ba_weight,
            nullptr, b_output, a_output, ba_n, qkv_n, n, k, 1, false);
  } else {
    fp8_qpn8_sm70_kernel<16, 2, true, false, true, true, true>
        <<<(n / 32 + (ba_n + 1) / 2), 512, 0, stream>>>(
            codes, group_scales, input, qkv_output, z_output, ba_weight,
            nullptr, b_output, a_output, ba_n, qkv_n, n, k, 1, channel_scales);
  }
}

template <int SplitK, int NAcc, bool FastDecoder, bool PrefetchCodes,
          bool M1Only = false, int RowTiles = 1, bool Int8 = false>
__global__ void fp8_qpn8_gated_pair_sm70_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, half* __restrict__ output, int hidden,
    int k, int m, bool channel_scales) {
  static_assert(RowTiles == 1 || RowTiles == 2,
                "QPN8 gated pair supports one or two 8-row tiles");
  static_assert(!M1Only || RowTiles == 1,
                "QPN8 gated M=1 specialization uses one row tile");
  __shared__ float partials[2][SplitK][M1Only ? 32 : RowTiles * 256];

  const int lane = threadIdx.x & 31;
  const int warp_in_block = threadIdx.x >> 5;
  const int projection = warp_in_block / SplitK;
  const int warp = warp_in_block - projection * SplitK;
  const int hidden_tiles = hidden >> 5;
  const int tiles_n32 = hidden_tiles * 2;
  const int tile = blockIdx.x + projection * hidden_tiles;
  const int quadpair = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int groups_k16 = k >> 4;
  const int groups_per_warp = groups_k16 / SplitK;
  const int group_begin = warp * groups_per_warp;
  const uint4* code_ptr = reinterpret_cast<const uint4*>(codes) +
                          static_cast<size_t>(tile) * groups_k16 * 32 + lane;
  const half* scale_ptr = group_scales + tile;

  float accum[RowTiles][NAcc][8];
#pragma unroll
  for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
#pragma unroll
    for (int chain = 0; chain < NAcc; ++chain) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        accum[row_tile][chain][i] = 0.0f;
      }
    }
  }
  int loaded_scale_group = -1;
  half loaded_scale =
      channel_scales
          ? __ldg(group_scales + tile * 32 + qpn8_col_from_lane(lane))
          : __float2half(0.0f);
  uint4 prefetched = make_uint4(0, 0, 0, 0);
  if constexpr (PrefetchCodes) {
    prefetched = __ldcs(code_ptr + static_cast<size_t>(group_begin) * 32);
  }
  const half* single_input_row =
      (RowTiles == 1 && m > 0)
          ? (input + static_cast<size_t>(row < m ? row : (m - 1)) * k)
          : nullptr;

#pragma unroll 4
  for (int group = group_begin; group < group_begin + groups_per_warp;
       ++group) {
    const int scale_group = group >> 3;
    if (!channel_scales && scale_group != loaded_scale_group) {
      loaded_scale =
          __ldg(scale_ptr + static_cast<size_t>(scale_group) * tiles_n32);
      loaded_scale_group = scale_group;
    }

    const uint4 packed =
        PrefetchCodes ? prefetched
                      : __ldcs(code_ptr + static_cast<size_t>(group) * 32);
    uint4 next = make_uint4(0, 0, 0, 0);
    if constexpr (PrefetchCodes) {
      if (group + 1 < group_begin + groups_per_warp) {
        next = __ldcs(code_ptr + static_cast<size_t>(group + 1) * 32);
      }
    }
    half2 weights[8];
    qpn8_to_half2<Int8, FastDecoder>(packed, weights);
    const half2 scale2 = __halves2half2(loaded_scale, loaded_scale);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      weights[i] = __hmul2(weights[i], scale2);
    }

    const unsigned* b = reinterpret_cast<const unsigned*>(weights);
#pragma unroll
    for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
      uint4 input01 = make_uint4(0, 0, 0, 0);
      uint4 input23 = make_uint4(0, 0, 0, 0);
      if constexpr (RowTiles == 1) {
        if (single_input_row != nullptr) {
          input01 =
              *reinterpret_cast<const uint4*>(single_input_row + group * 16);
          input23 = *reinterpret_cast<const uint4*>(single_input_row +
                                                    group * 16 + 8);
        }
      } else {
        const int input_row_idx = row_tile * 8 + row;
        if (input_row_idx < m) {
          const half* input_row =
              input + static_cast<size_t>(input_row_idx) * k;
          input01 = *reinterpret_cast<const uint4*>(input_row + group * 16);
          input23 = *reinterpret_cast<const uint4*>(input_row + group * 16 + 8);
        }
      }
      const unsigned* a0 = reinterpret_cast<const unsigned*>(&input01);
      const unsigned* a1 = reinterpret_cast<const unsigned*>(&input23);
      VLLM_SM70_MMA_8N8K4(accum[row_tile][0], a0[0], a0[1], b[0], b[1]);
      VLLM_SM70_MMA_8N8K4(accum[row_tile][1 % NAcc], a0[2], a0[3], b[2], b[3]);
      VLLM_SM70_MMA_8N8K4(accum[row_tile][2 % NAcc], a1[0], a1[1], b[4], b[5]);
      VLLM_SM70_MMA_8N8K4(accum[row_tile][3 % NAcc], a1[2], a1[3], b[6], b[7]);
    }
    if constexpr (PrefetchCodes) {
      prefetched = next;
    }
  }

#pragma unroll
  for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
#pragma unroll
    for (int chain = 1; chain < NAcc; ++chain) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        accum[row_tile][0][i] += accum[row_tile][chain][i];
      }
    }
  }
  if constexpr (M1Only) {
    if ((lane & 17) == 0) {
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
#pragma unroll
        for (int offset = 0; offset < 2; ++offset) {
          const int i = pair * 4 + offset;
          const int output_col =
              offset | (((lane >> 1) & 1) << 1) | (pair << 2);
          partials[projection][warp][quadpair * 8 + output_col] =
              accum[0][0][i];
        }
      }
    }
  } else {
#pragma unroll
    for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int output_row =
            row_tile * 8 + (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
        const int output_col =
            (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
        partials[projection][warp][output_row * 32 + quadpair * 8 +
                                   output_col] = accum[row_tile][0][i];
      }
    }
  }
  __syncthreads();

  constexpr int kOutputElements = M1Only ? 32 : RowTiles * 256;
  for (int element = threadIdx.x; element < kOutputElements;
       element += blockDim.x) {
    float gate = 0.0f;
    float up = 0.0f;
#pragma unroll
    for (int k_warp = 0; k_warp < SplitK; ++k_warp) {
      gate += partials[0][k_warp][element];
      up += partials[1][k_warp][element];
    }
    if constexpr (M1Only) {
      const float silu = gate / (1.0f + __expf(-gate));
      output[blockIdx.x * 32 + element] = __float2half(silu * up);
    } else {
      const int output_row = element >> 5;
      const int output_col = element & 31;
      if (output_row < m) {
        const float silu = gate / (1.0f + __expf(-gate));
        output[static_cast<size_t>(output_row) * hidden + blockIdx.x * 32 +
               output_col] = __float2half(silu * up);
      }
    }
  }
}

template <int SplitK, int NAcc, bool FastDecoder, bool PrefetchCodes,
          bool M1Only = false, int RowTiles = 1, bool Int8 = false>
void launch_fp8_qpn8_gated_pair_sm70(const uint8_t* codes,
                                     const half* group_scales,
                                     const half* input, half* output,
                                     int hidden, int k, int m,
                                     bool channel_scales, cudaStream_t stream) {
  fp8_qpn8_gated_pair_sm70_kernel<SplitK, NAcc, FastDecoder, PrefetchCodes,
                                  M1Only, RowTiles, Int8>
      <<<(hidden / 32), (64 * SplitK), 0, stream>>>(
          codes, group_scales, input, output, hidden, k, m, channel_scales);
}

template <int SplitK, int NAcc>
__global__ void fp8_qpn8_split_cta_m1_stage1_sm70_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ channel_scales,
    const half* __restrict__ input, float* __restrict__ partials, int n,
    int k) {
  const int lane = threadIdx.x;
  const int tile = blockIdx.x;
  const int split = blockIdx.y;
  const int quadpair = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int groups_k16 = k >> 4;
  const int groups_per_split = groups_k16 / SplitK;
  const int group_begin = split * groups_per_split;
  const uint4* code_ptr = reinterpret_cast<const uint4*>(codes) +
                          static_cast<size_t>(tile) * groups_k16 * 32 + lane;
  const half scale =
      __ldg(channel_scales + tile * 32 + qpn8_col_from_lane(lane));
  const half2 scale2 = __halves2half2(scale, scale);

  float accum[NAcc][8];
#pragma unroll
  for (int chain = 0; chain < NAcc; ++chain) {
#pragma unroll
    for (int index = 0; index < 8; ++index) {
      accum[chain][index] = 0.0f;
    }
  }

#pragma unroll 4
  for (int group = group_begin; group < group_begin + groups_per_split;
       ++group) {
    const uint4 packed = __ldcs(code_ptr + static_cast<size_t>(group) * 32);
    half2 weights[8];
    fp8x8_to_half2x4_fast(make_uint2(packed.x, packed.y), weights);
    fp8x8_to_half2x4_fast(make_uint2(packed.z, packed.w), weights + 4);
#pragma unroll
    for (int index = 0; index < 8; ++index) {
      weights[index] = __hmul2(weights[index], scale2);
    }

    uint4 input01 = make_uint4(0, 0, 0, 0);
    uint4 input23 = make_uint4(0, 0, 0, 0);
    if (row == 0) {
      input01 = *reinterpret_cast<const uint4*>(input + group * 16);
      input23 = *reinterpret_cast<const uint4*>(input + group * 16 + 8);
    }
    const unsigned* a0 = reinterpret_cast<const unsigned*>(&input01);
    const unsigned* a1 = reinterpret_cast<const unsigned*>(&input23);
    const unsigned* b = reinterpret_cast<const unsigned*>(weights);
    VLLM_SM70_MMA_8N8K4(accum[0], a0[0], a0[1], b[0], b[1]);
    VLLM_SM70_MMA_8N8K4(accum[1 % NAcc], a0[2], a0[3], b[2], b[3]);
    VLLM_SM70_MMA_8N8K4(accum[2 % NAcc], a1[0], a1[1], b[4], b[5]);
    VLLM_SM70_MMA_8N8K4(accum[3 % NAcc], a1[2], a1[3], b[6], b[7]);
  }

#pragma unroll
  for (int chain = 1; chain < NAcc; ++chain) {
#pragma unroll
    for (int index = 0; index < 8; ++index) {
      accum[0][index] += accum[chain][index];
    }
  }

  if ((lane & 17) == 0) {
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
#pragma unroll
      for (int offset = 0; offset < 2; ++offset) {
        const int index = pair * 4 + offset;
        const int output_col = offset | (((lane >> 1) & 1) << 1) | (pair << 2);
        const int column = tile * 32 + quadpair * 8 + output_col;
        partials[static_cast<size_t>(split) * n + column] = accum[0][index];
      }
    }
  }
}

template <int SplitK>
__global__ void fp8_qpn8_split_cta_m1_reduce_sm70_kernel(
    half* __restrict__ output, const float* __restrict__ partials, int n) {
  const int column = blockIdx.x * blockDim.x + threadIdx.x;
  if (column >= n) {
    return;
  }
  float value = 0.0f;
#pragma unroll
  for (int split = 0; split < SplitK; ++split) {
    value += partials[static_cast<size_t>(split) * n + column];
  }
  output[column] = __float2half(value);
}

template <int SplitK>
__global__ void fp8_qpn8_hc_down_silu_reduce_sm70_kernel(
    half* __restrict__ lora, half* __restrict__ injection,
    const float* __restrict__ partials, int n) {
  const int column = blockIdx.x * blockDim.x + threadIdx.x;
  if (column >= 324) {
    return;
  }
  float value = 0.0f;
#pragma unroll
  for (int split = 0; split < SplitK; ++split) {
    value += partials[static_cast<size_t>(split) * n + column];
  }
  const half rounded = __float2half(value);
  if (column < 320) {
    const float scaled = __half2float(rounded) * 0.25f;
    lora[column] = __float2half(scaled / (1.0f + __expf(-scaled)));
  } else {
    injection[column - 320] = rounded;
  }
}

template <int SplitK, int NAcc>
__global__ void fp8_qpn8_hc_up_gate_mix_sm70_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ channel_scales,
    const half* __restrict__ lora, const half* __restrict__ xn,
    half* __restrict__ output) {
  constexpr int kHC = 4;
  constexpr int kHidden = 2560;
  constexpr int kK = 320;
  constexpr int kGroupsK16 = kK / 16;
  constexpr int kGroupsPerSplit = kGroupsK16 / SplitK;
  constexpr int kHiddenTiles = kHidden / 32;
  __shared__ float partials[kHC][SplitK][32];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int stream = warp / SplitK;
  const int split = warp - stream * SplitK;
  const int tile = blockIdx.x + stream * kHiddenTiles;
  const int quadpair = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int group_begin = split * kGroupsPerSplit;
  const uint4* code_ptr = reinterpret_cast<const uint4*>(codes) +
                          static_cast<size_t>(tile) * kGroupsK16 * 32 + lane;
  const half scale =
      __ldg(channel_scales + tile * 32 + qpn8_col_from_lane(lane));
  const half2 scale2 = __halves2half2(scale, scale);

  float accum[NAcc][8];
#pragma unroll
  for (int chain = 0; chain < NAcc; ++chain) {
#pragma unroll
    for (int index = 0; index < 8; ++index) {
      accum[chain][index] = 0.0f;
    }
  }

#pragma unroll
  for (int group = group_begin; group < group_begin + kGroupsPerSplit;
       ++group) {
    const uint4 packed = __ldcs(code_ptr + static_cast<size_t>(group) * 32);
    half2 weights[8];
    fp8x8_to_half2x4_fast(make_uint2(packed.x, packed.y), weights);
    fp8x8_to_half2x4_fast(make_uint2(packed.z, packed.w), weights + 4);
#pragma unroll
    for (int index = 0; index < 8; ++index) {
      weights[index] = __hmul2(weights[index], scale2);
    }

    uint4 input01 = make_uint4(0, 0, 0, 0);
    uint4 input23 = make_uint4(0, 0, 0, 0);
    if (row == 0) {
      input01 = *reinterpret_cast<const uint4*>(lora + group * 16);
      input23 = *reinterpret_cast<const uint4*>(lora + group * 16 + 8);
    }
    const unsigned* a0 = reinterpret_cast<const unsigned*>(&input01);
    const unsigned* a1 = reinterpret_cast<const unsigned*>(&input23);
    const unsigned* b = reinterpret_cast<const unsigned*>(weights);
    VLLM_SM70_MMA_8N8K4(accum[0], a0[0], a0[1], b[0], b[1]);
    VLLM_SM70_MMA_8N8K4(accum[1 % NAcc], a0[2], a0[3], b[2], b[3]);
    VLLM_SM70_MMA_8N8K4(accum[2 % NAcc], a1[0], a1[1], b[4], b[5]);
    VLLM_SM70_MMA_8N8K4(accum[3 % NAcc], a1[2], a1[3], b[6], b[7]);
  }

#pragma unroll
  for (int chain = 1; chain < NAcc; ++chain) {
#pragma unroll
    for (int index = 0; index < 8; ++index) {
      accum[0][index] += accum[chain][index];
    }
  }
  if ((lane & 17) == 0) {
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
#pragma unroll
      for (int offset = 0; offset < 2; ++offset) {
        const int index = pair * 4 + offset;
        const int output_col = offset | (((lane >> 1) & 1) << 1) | (pair << 2);
        partials[stream][split][quadpair * 8 + output_col] = accum[0][index];
      }
    }
  }
  __syncthreads();

  if (threadIdx.x < 32) {
    const int inner = blockIdx.x * 32 + threadIdx.x;
    float mixed = 0.0f;
#pragma unroll
    for (int hc_stream = 0; hc_stream < kHC; ++hc_stream) {
      float gate = 0.0f;
#pragma unroll
      for (int k_split = 0; k_split < SplitK; ++k_split) {
        gate += partials[hc_stream][k_split][threadIdx.x];
      }
      gate = __half2float(__float2half(gate));
      const float normalized = __half2float(xn[hc_stream * kHidden + inner]);
      mixed += normalized / (1.0f + __expf(-gate));
    }
    output[inner] = __float2half(mixed * 0.25f);
  }
}

__global__ void fp8_qpn8_hc_down_transform_sm70_kernel(
    const half* __restrict__ down, half* __restrict__ lora,
    half* __restrict__ injection, int m, int down_stride) {
  constexpr int kLora = 320;
  constexpr int kInjection = 4;
  constexpr int kLogicalN = kLora + kInjection;
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= m * kLogicalN) {
    return;
  }
  const int row = index / kLogicalN;
  const int column = index - row * kLogicalN;
  const half value = down[static_cast<size_t>(row) * down_stride + column];
  if (column < kLora) {
    const float scaled = __half2float(value) * 0.25f;
    lora[static_cast<size_t>(row) * kLora + column] =
        __float2half(scaled / (1.0f + __expf(-scaled)));
  } else {
    injection[static_cast<size_t>(row) * kInjection + column - kLora] = value;
  }
}

__global__ void fp8_qpn8_hc_gate_mix_sm70_kernel(const half* __restrict__ xn,
                                                 const half* __restrict__ gate,
                                                 half* __restrict__ output,
                                                 int m) {
  constexpr int kHC = 4;
  constexpr int kHidden = 2560;
  constexpr int kN = kHC * kHidden;
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= m * kHidden) {
    return;
  }
  const int row = index / kHidden;
  const int inner = index - row * kHidden;
  float mixed = 0.0f;
#pragma unroll
  for (int stream = 0; stream < kHC; ++stream) {
    const size_t offset =
        static_cast<size_t>(row) * kN + stream * kHidden + inner;
    const float gate_value = __half2float(gate[offset]);
    const float normalized = __half2float(xn[offset]);
    mixed += normalized / (1.0f + __expf(-gate_value));
  }
  output[index] = __float2half(mixed * 0.25f);
}

// Adapted from 1Cat #1810. Six K partitions share staged activation
// tiles across four warps. GDN appends five FP16 b/a blocks to stage one.
template <int NT, int SPLIT_K, int K_STEP>
__global__ void __launch_bounds__(NT * 32, 4)
    qwen4_qpn8_split_k(const uint8_t* __restrict__ codes,
                       const half* __restrict__ group_scales,
                       const half* __restrict__ input,
                       float* __restrict__ g_part, int n, int k, int m,
                       const half* __restrict__ ba_weight,
                       half* __restrict__ b_output, half* __restrict__ a_output,
                       int ba_n, int ba_total_ctas) {
  constexpr int WARPS = NT;
  constexpr int THREADS = WARPS * 32;
  constexpr int RG = 5;                  // 5 groups of 8 rows
  constexpr int ROWS = RG * 8;           // 40 activation rows
  constexpr int SA_U4 = K_STEP / 8;      // uint4 per staged row
  constexpr int SA_STRIDE = SA_U4 + 1;   // +1 uint4 padding (bank skew)
  constexpr int A_ITEMS = ROWS * SA_U4;  // uint4 staged per step
  constexpr int A_PER_T = (A_ITEMS + THREADS - 1) / THREADS;
  constexpr int G16_PER_STEP = K_STEP / 16;
  static_assert(NT == 4, "QPN8 stage 1 is specialised for 4 N-warps");
  static_assert(K_STEP == 32, "QPN8 stage 1 is specialised for K_STEP=32");

  // The activation staging buffer (dense CTAs) and the b/a partial buffer
  // (fused CTAs) share one SMEM allocation: max(6,400 B, 8,704 B).
  __shared__ union {
    uint4 a[2][ROWS][SA_STRIDE];
    float f[WARPS][8][33];
    float partials[16][8][17];
  } smem;

  if (blockIdx.x < ba_total_ctas) {
    // One CTA owns 8 activation rows and 16 b/a columns.  The 4 warps cover
    // the 16 K=128 splits (2 warp groups of 2 splits each); the SMEM
    // partials are reduced with the exact production accumulation order.
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int quad = (lane >> 2) & 3;
    const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int mg = blockIdx.x;
    const int half_split = quad >> 1;
    const int local_qp = quad & 1;
    const int ba_col = local_qp * 8 + row;
#pragma unroll
    for (int w_sub = 0; w_sub < 2; ++w_sub) {
      const int warp_v = warp * 2 + w_sub;
      const int split16 = warp_v * 2 + half_split;
      const int group_begin = split16 * 8;

      float ba_acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) ba_acc[i] = 0.0f;

      const half* b_row_ptr = ba_weight + ba_col * k + group_begin * 16;
#pragma unroll 1
      for (int step = 0; step < 8; ++step) {
        const half* bp = b_row_ptr + step * 16;
        const uint4 bw0 = __ldg(reinterpret_cast<const uint4*>(bp));
        const uint4 bw1 = __ldg(reinterpret_cast<const uint4*>(bp + 8));
        const unsigned* b0 = reinterpret_cast<const unsigned*>(&bw0);
        const unsigned* b1 = reinterpret_cast<const unsigned*>(&bw1);

        const int r_glob = mg * 8 + row;
        uint4 in01 = make_uint4(0, 0, 0, 0);
        uint4 in23 = make_uint4(0, 0, 0, 0);
        if (r_glob < m) {
          const half* xp = input + static_cast<size_t>(r_glob) * k +
                           (group_begin + step) * 16;
          in01 = __ldg(reinterpret_cast<const uint4*>(xp));
          in23 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
        }
        const unsigned* a0 = reinterpret_cast<const unsigned*>(&in01);
        const unsigned* a1 = reinterpret_cast<const unsigned*>(&in23);
        VLLM_SM70_MMA_8N8K4(ba_acc, a0[0], a0[1], b0[0], b0[1]);
        VLLM_SM70_MMA_8N8K4(ba_acc, a0[2], a0[3], b0[2], b0[3]);
        VLLM_SM70_MMA_8N8K4(ba_acc, a1[0], a1[1], b1[0], b1[1]);
        VLLM_SM70_MMA_8N8K4(ba_acc, a1[2], a1[3], b1[2], b1[3]);
      }

#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
        const int c = local_qp * 8 +
                      ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        smem.partials[split16][r][c] = ba_acc[i];
      }
    }
    __syncthreads();

    if (threadIdx.x < 128) {
      const int r_loc = threadIdx.x >> 4;
      const int c_loc = threadIdx.x & 15;
      const int out_row = mg * 8 + r_loc;
      const int out_col = c_loc;
      if (out_row < m && out_col < ba_n) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          sum += smem.partials[w * 2][r_loc][c_loc] +
                 smem.partials[w * 2 + 1][r_loc][c_loc];
        }
        const half val = __float2half(sum);
        const int half_ba = ba_n >> 1;
        if (out_col < half_ba) {
          b_output[static_cast<size_t>(out_row) * half_ba + out_col] = val;
        } else {
          a_output[static_cast<size_t>(out_row) * half_ba + out_col - half_ba] =
              val;
        }
      }
    }
    return;
  }

  const int gidx = blockIdx.x - ba_total_ctas;
  const int n_blk = gidx % (n / 128);
  const int sk = gidx / (n / 128);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int quad = (lane >> 2) & 3;
  const int frag_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int frag_col = quad * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);

  const int tile32 = n_blk * NT + warp;
  const int col_base = tile32 * 32;
  const int groups_k16 = k >> 4;

  const uint4* __restrict__ code_ptr =
      reinterpret_cast<const uint4*>(codes) +
      static_cast<size_t>(tile32) * groups_k16 * 32 + lane;
  const half* __restrict__ scale_ptr = group_scales + col_base + frag_col;

  float accum[RG][8];
#pragma unroll
  for (int mg = 0; mg < RG; ++mg) {
#pragma unroll
    for (int i = 0; i < 8; ++i) accum[mg][i] = 0.0f;
  }

  const int total_steps = k / K_STEP;
  const int step_begin = (sk * total_steps) / SPLIT_K;
  const int step_end = ((sk + 1) * total_steps) / SPLIT_K;
  const int g16_first = step_begin * G16_PER_STEP;
  const int g16_last = step_end * G16_PER_STEP - 1;
  const int row_cap = min(ROWS, m) - 1;

  // Cooperative activation staging: every thread walks the staged rows in
  // K_STEP chunks so the whole CTA pulls each activation row exactly once.
#pragma unroll
  for (int p = 0; p < A_PER_T; ++p) {
    const int item = tid + p * THREADS;
    const int r = item / SA_U4;
    const int u = item % SA_U4;
    if (item < A_ITEMS) {
      const int rc = min(r, row_cap);
      const half* src = input + static_cast<size_t>(rc) * k +
                        static_cast<size_t>(step_begin) * K_STEP + u * 8;
      smem.a[0][r][u] = __ldg(reinterpret_cast<const uint4*>(src));
    }
  }
  __syncthreads();

  half2 scale2 = __float2half2_rn(0.0f);
  int loaded_sg = -1;

  // Weight code prefetch: one K=16 group in flight.
  uint4 cw_pf = (g16_first <= g16_last)
                    ? __ldcs(code_ptr + static_cast<size_t>(g16_first) * 32)
                    : make_uint4(0u, 0u, 0u, 0u);

#pragma unroll 1
  for (int ks = step_begin; ks < step_end; ++ks) {
    const int buf = (ks - step_begin) & 1;
    // Issue the next activation tile early so the L2 latency is hidden by the
    // MMA work of this step.
    uint4 a_next[A_PER_T];
#pragma unroll
    for (int p = 0; p < A_PER_T; ++p) {
      const int item = tid + p * THREADS;
      const int r = item / SA_U4;
      const int u = item % SA_U4;
      a_next[p] = make_uint4(0u, 0u, 0u, 0u);
      if (item < A_ITEMS && (ks + 1) < step_end) {
        const int rc = min(r, row_cap);
        a_next[p] = __ldg(reinterpret_cast<const uint4*>(
            input + static_cast<size_t>(rc) * k +
            static_cast<size_t>(ks + 1) * K_STEP + u * 8));
      }
    }

#pragma unroll 1
    for (int kk = 0; kk < G16_PER_STEP; ++kk) {
      const int g16 = ks * G16_PER_STEP + kk;  // global K=16 group
      const int sg = g16 >> 3;                 // K=128 scale group
      if (sg != loaded_sg) {
        const half sh = __ldg(scale_ptr + static_cast<size_t>(sg) * n);
        scale2 = __halves2half2(sh, sh);
        loaded_sg = sg;
      }
      const uint4 cw = cw_pf;
      if (g16 + 1 <= g16_last) {
        cw_pf = __ldcs(code_ptr + static_cast<size_t>(g16 + 1) * 32);
      }
      half2 w[8];
      int8x8_to_half2x4_fast(make_uint2(cw.x, cw.y), w);
      int8x8_to_half2x4_fast(make_uint2(cw.z, cw.w), w + 4);
#pragma unroll
      for (int j = 0; j < 8; ++j) w[j] = __hmul2(w[j], scale2);
      const unsigned* b = reinterpret_cast<const unsigned*>(w);
      const int koff = kk * 16;

#pragma unroll
      for (int mg = 0; mg < RG; ++mg) {
        const int grow = mg * 8 + frag_row;
        const uint4 a01 = smem.a[buf][grow][koff >> 3];        // k=koff..+7
        const uint4 a23 = smem.a[buf][grow][(koff >> 3) + 1];  // koff+8..15
        const unsigned* a0 = reinterpret_cast<const unsigned*>(&a01);
        const unsigned* a1 = reinterpret_cast<const unsigned*>(&a23);
        VLLM_SM70_MMA_8N8K4(accum[mg], a0[0], a0[1], b[0], b[1]);
        VLLM_SM70_MMA_8N8K4(accum[mg], a0[2], a0[3], b[2], b[3]);
        VLLM_SM70_MMA_8N8K4(accum[mg], a1[0], a1[1], b[4], b[5]);
        VLLM_SM70_MMA_8N8K4(accum[mg], a1[2], a1[3], b[6], b[7]);
      }
    }

#pragma unroll
    for (int p = 0; p < A_PER_T; ++p) {
      const int item = tid + p * THREADS;
      const int r = item / SA_U4;
      const int u = item % SA_U4;
      if (item < A_ITEMS && (ks + 1) < step_end) {
        smem.a[(buf + 1) & 1][r][u] = a_next[p];
      }
    }
    __syncthreads();
  }

  // Epilogue: transpose the D fragments through SMEM (no cross-warp
  // reduction) and store the FP32 split-K partial tile.
  __syncthreads();
  float* p_dst =
      g_part + static_cast<size_t>(sk) * m * n + static_cast<size_t>(col_base);
#pragma unroll
  for (int mg = 0; mg < RG; ++mg) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int c =
          quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      smem.f[warp][r][c] = accum[mg][i];
    }
    __syncwarp();
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int grow = mg * 8 + r;
      if (grow < m) {
        p_dst[static_cast<size_t>(grow) * n + lane] = smem.f[warp][r][lane];
      }
    }
    __syncwarp();
  }
}

template <int SPLIT_K>
__global__ void qwen4_qpn8_reduce(const float* g_part, half* output,
                                  half* z_output, int qkv_n, int n, int m) {
  const int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (idx + 3 >= m * n) return;
  float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int s = 0; s < SPLIT_K; ++s) {
    const float4 v = *reinterpret_cast<const float4*>(
        g_part + static_cast<size_t>(s) * m * n + idx);
    sum.x += v.x;
    sum.y += v.y;
    sum.z += v.z;
    sum.w += v.w;
  }
  const half2 p0 = __floats2half2_rn(sum.x, sum.y);
  const half2 p1 = __floats2half2_rn(sum.z, sum.w);
  uint2 packed;
  packed.x = *reinterpret_cast<const unsigned*>(&p0);
  packed.y = *reinterpret_cast<const unsigned*>(&p1);
  const int row = idx / n;
  const int col = idx % n;
  if (col < qkv_n)
    *reinterpret_cast<uint2*>(output + row * qkv_n + col) = packed;
  else
    *reinterpret_cast<uint2*>(z_output + row * (n - qkv_n) + col - qkv_n) =
        packed;
}

}  // namespace

void fp8_qpn8_split_cta_m1_sm70_out(torch::Tensor out, torch::Tensor input,
                                    torch::Tensor codes,
                                    torch::Tensor channel_scales,
                                    torch::Tensor partials, int64_t split_k,
                                    int64_t accumulator_chains) {
  TORCH_CHECK(out.is_cuda() && input.is_cuda() && codes.is_cuda() &&
                  channel_scales.is_cuda() && partials.is_cuda(),
              "fp8_qpn8_split_cta_m1_sm70_out: tensors must be CUDA");
  TORCH_CHECK(out.scalar_type() == torch::kFloat16 &&
                  input.scalar_type() == torch::kFloat16 &&
                  codes.scalar_type() == torch::kUInt8 &&
                  channel_scales.scalar_type() == torch::kFloat16 &&
                  partials.scalar_type() == torch::kFloat32,
              "fp8_qpn8_split_cta_m1_sm70_out: dtype mismatch");
  TORCH_CHECK(out.is_contiguous() && input.is_contiguous() &&
                  codes.is_contiguous() && channel_scales.is_contiguous() &&
                  partials.is_contiguous(),
              "fp8_qpn8_split_cta_m1_sm70_out: tensors must be contiguous");
  const int64_t n = out.size(1);
  const int64_t k = input.size(1);
  TORCH_CHECK(out.dim() == 2 && input.dim() == 2 && out.size(0) == 1 &&
                  input.size(0) == 1 && n > 0 && n % 32 == 0 && k > 0 &&
                  k % 16 == 0,
              "fp8_qpn8_split_cta_m1_sm70_out: shape mismatch");
  TORCH_CHECK(codes.numel() == n * k && channel_scales.numel() == n &&
                  partials.numel() >= split_k * n,
              "fp8_qpn8_split_cta_m1_sm70_out: workspace mismatch");
  TORCH_CHECK(split_k == 8 || split_k == 16 || split_k == 32,
              "fp8_qpn8_split_cta_m1_sm70_out: unsupported split_k");
  TORCH_CHECK((k / 16) % split_k == 0,
              "fp8_qpn8_split_cta_m1_sm70_out: invalid split_k");
  TORCH_CHECK(accumulator_chains == 1 || accumulator_chains == 2,
              "fp8_qpn8_split_cta_m1_sm70_out: invalid accumulator chains");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid(static_cast<unsigned>(n / 32),
                  static_cast<unsigned>(split_k));
  auto launch = [&](auto split, auto chains) {
    constexpr int kSplit = decltype(split)::value;
    constexpr int kChains = decltype(chains)::value;
    fp8_qpn8_split_cta_m1_stage1_sm70_kernel<kSplit, kChains>
        <<<grid, 32, 0, stream>>>(
            codes.data_ptr<uint8_t>(),
            reinterpret_cast<const half*>(channel_scales.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(input.data_ptr<at::Half>()),
            partials.data_ptr<float>(), static_cast<int>(n),
            static_cast<int>(k));
    constexpr int kThreads = 256;
    fp8_qpn8_split_cta_m1_reduce_sm70_kernel<kSplit>
        <<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
            reinterpret_cast<half*>(out.data_ptr<at::Half>()),
            partials.data_ptr<float>(), static_cast<int>(n));
  };

  if (split_k == 8 && accumulator_chains == 1) {
    launch(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{});
  } else if (split_k == 8) {
    launch(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{});
  } else if (split_k == 16 && accumulator_chains == 1) {
    launch(std::integral_constant<int, 16>{}, std::integral_constant<int, 1>{});
  } else if (split_k == 16) {
    launch(std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{});
  } else if (accumulator_chains == 1) {
    launch(std::integral_constant<int, 32>{}, std::integral_constant<int, 1>{});
  } else {
    launch(std::integral_constant<int, 32>{}, std::integral_constant<int, 2>{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fp8_qpn8_hc_down_silu_sm70_out(torch::Tensor lora, torch::Tensor injection,
                                    torch::Tensor input, torch::Tensor codes,
                                    torch::Tensor channel_scales,
                                    torch::Tensor partials) {
  TORCH_CHECK(lora.is_cuda() && injection.is_cuda() && input.is_cuda() &&
                  codes.is_cuda() && channel_scales.is_cuda() &&
                  partials.is_cuda(),
              "fp8_qpn8_hc_down_silu_sm70_out: tensors must be CUDA");
  TORCH_CHECK(lora.scalar_type() == torch::kFloat16 &&
                  injection.scalar_type() == torch::kFloat16 &&
                  input.scalar_type() == torch::kFloat16 &&
                  codes.scalar_type() == torch::kUInt8 &&
                  channel_scales.scalar_type() == torch::kFloat16 &&
                  partials.scalar_type() == torch::kFloat32,
              "fp8_qpn8_hc_down_silu_sm70_out: dtype mismatch");
  TORCH_CHECK(lora.is_contiguous() && injection.is_contiguous() &&
                  input.is_contiguous() && codes.is_contiguous() &&
                  channel_scales.is_contiguous() && partials.is_contiguous(),
              "fp8_qpn8_hc_down_silu_sm70_out: tensors must be contiguous");
  constexpr int64_t kN = 352;
  constexpr int64_t kK = 10240;
  constexpr int64_t kSplitK = 32;
  TORCH_CHECK(lora.numel() == 320 && injection.numel() == 4 &&
                  input.dim() == 2 && input.size(0) == 1 &&
                  input.size(1) == kK && codes.numel() >= kN * kK &&
                  channel_scales.numel() >= kN &&
                  partials.numel() >= kSplitK * kN,
              "fp8_qpn8_hc_down_silu_sm70_out: shape mismatch");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  fp8_qpn8_split_cta_m1_stage1_sm70_kernel<32, 1>
      <<<dim3(kN / 32, kSplitK), 32, 0, stream>>>(
          codes.data_ptr<uint8_t>(),
          reinterpret_cast<const half*>(channel_scales.data_ptr<at::Half>()),
          reinterpret_cast<const half*>(input.data_ptr<at::Half>()),
          partials.data_ptr<float>(), kN, kK);
  constexpr int kThreads = 256;
  fp8_qpn8_hc_down_silu_reduce_sm70_kernel<32><<<2, kThreads, 0, stream>>>(
      reinterpret_cast<half*>(lora.data_ptr<at::Half>()),
      reinterpret_cast<half*>(injection.data_ptr<at::Half>()),
      partials.data_ptr<float>(), kN);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fp8_qpn8_hc_up_gate_mix_sm70_out(torch::Tensor out, torch::Tensor lora,
                                      torch::Tensor xn, torch::Tensor codes,
                                      torch::Tensor channel_scales) {
  TORCH_CHECK(out.is_cuda() && lora.is_cuda() && xn.is_cuda() &&
                  codes.is_cuda() && channel_scales.is_cuda(),
              "fp8_qpn8_hc_up_gate_mix_sm70_out: tensors must be CUDA");
  TORCH_CHECK(out.scalar_type() == torch::kFloat16 &&
                  lora.scalar_type() == torch::kFloat16 &&
                  xn.scalar_type() == torch::kFloat16 &&
                  codes.scalar_type() == torch::kUInt8 &&
                  channel_scales.scalar_type() == torch::kFloat16,
              "fp8_qpn8_hc_up_gate_mix_sm70_out: dtype mismatch");
  TORCH_CHECK(out.is_contiguous() && lora.is_contiguous() &&
                  xn.is_contiguous() && codes.is_contiguous() &&
                  channel_scales.is_contiguous(),
              "fp8_qpn8_hc_up_gate_mix_sm70_out: tensors must be contiguous");
  constexpr int64_t kHC = 4;
  constexpr int64_t kHidden = 2560;
  constexpr int64_t kK = 320;
  constexpr int64_t kN = kHC * kHidden;
  TORCH_CHECK(out.numel() == kHidden && lora.numel() == kK &&
                  xn.numel() == kN && codes.numel() == kN * kK &&
                  channel_scales.numel() == kN,
              "fp8_qpn8_hc_up_gate_mix_sm70_out: shape mismatch");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(lora));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  fp8_qpn8_hc_up_gate_mix_sm70_kernel<4, 2>
      <<<kHidden / 32, kHC * 4 * 32, 0, stream>>>(
          codes.data_ptr<uint8_t>(),
          reinterpret_cast<const half*>(channel_scales.data_ptr<at::Half>()),
          reinterpret_cast<const half*>(lora.data_ptr<at::Half>()),
          reinterpret_cast<const half*>(xn.data_ptr<at::Half>()),
          reinterpret_cast<half*>(out.data_ptr<at::Half>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<torch::Tensor> fp8_qpn8_prepare_sm70(torch::Tensor qweight,
                                                 torch::Tensor scales) {
  TORCH_CHECK(qweight.is_cuda() && scales.is_cuda(),
              "fp8_qpn8_prepare_sm70: tensors must be CUDA tensors");
  const bool is_int8 = qweight.scalar_type() == torch::kInt8;
  TORCH_CHECK(is_int8 || qweight.scalar_type() == at::ScalarType::Float8_e4m3fn,
              "fp8_qpn8_prepare_sm70: weight must be float8_e4m3fn or int8");
  TORCH_CHECK(scales.scalar_type() == torch::kFloat32,
              "fp8_qpn8_prepare_sm70: scales must be float32");
  TORCH_CHECK(qweight.dim() == 2 && scales.dim() == 2,
              "fp8_qpn8_prepare_sm70: tensors must be 2D");
  TORCH_CHECK(qweight.is_contiguous() && scales.is_contiguous(),
              "fp8_qpn8_prepare_sm70: tensors must be contiguous");
  TORCH_CHECK(qweight.get_device() == scales.get_device(),
              "fp8_qpn8_prepare_sm70: tensors must share one device");

  const int64_t n = qweight.size(0);
  const int64_t k = qweight.size(1);
  const bool channel_scales = scales.size(0) == n && scales.size(1) == 1;
  // INT8 with [N, 1] scales keeps signed bytes for the channel-INT8 MTP draft
  // projections; INT8 with [N, K/128] scales uses offset-binary row groups.
  if (is_int8 && !channel_scales) {
    TORCH_CHECK(n > 0 && n % 32 == 0 && k >= 256 && k % 128 == 0,
                "fp8_qpn8_prepare_sm70: int8 row-group scales require "
                "N%32=0, K>=256 and K%128=0");
    TORCH_CHECK(scales.size(0) == n && scales.size(1) == k / 128,
                "fp8_qpn8_prepare_sm70: int8 expected scales [N, K/128]");
    const at::cuda::OptionalCUDAGuard device_guard(device_of(qweight));
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto codes = torch::empty(
        {k, n},
        torch::TensorOptions().device(qweight.device()).dtype(torch::kUInt8));
    auto group_scales = torch::empty(
        {k / 128, n},
        torch::TensorOptions().device(qweight.device()).dtype(torch::kFloat16));
    const int64_t weight_numel = n * k;
    const int weight_blocks = static_cast<int>(
        (weight_numel + kQpn8PrepareThreads - 1) / kQpn8PrepareThreads);
    int8_qpn8_prepack_sm70_kernel<<<weight_blocks, kQpn8PrepareThreads, 0,
                                    stream>>>(
        codes.data_ptr<uint8_t>(), qweight.data_ptr<int8_t>(),
        static_cast<int>(n), static_cast<int>(k));
    const int64_t scale_numel = group_scales.numel();
    const int scale_blocks = static_cast<int>(
        (scale_numel + kQpn8PrepareThreads - 1) / kQpn8PrepareThreads);
    int8_qpn8_row_group_scale_sm70_kernel<<<scale_blocks, kQpn8PrepareThreads,
                                            0, stream>>>(
        reinterpret_cast<half*>(group_scales.data_ptr<at::Half>()),
        scales.data_ptr<float>(), static_cast<int>(n),
        static_cast<int>(k / 128));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {codes, group_scales};
  }

  const bool block_scales =
      !is_int8 && scales.size(0) == n / 128 && scales.size(1) == k / 128;
  TORCH_CHECK(channel_scales ? (n > 0 && n % 32 == 0 && k > 0 && k % 16 == 0)
                             : (n > 0 && n % 128 == 0 && k > 0 && k % 128 == 0),
              "fp8_qpn8_prepare_sm70: channel scales require N%32=K%16=0; "
              "block scales require N%128=K%128=0");
  TORCH_CHECK(channel_scales || block_scales,
              "fp8_qpn8_prepare_sm70: expected channel scales [N, 1] or "
              "block scales [N/128, K/128]");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(qweight));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto codes = torch::empty(
      {k, n}, qweight.options().dtype(is_int8 ? torch::kInt8 : torch::kUInt8));
  auto group_scales = torch::empty(
      {channel_scales ? 1 : k / 128, channel_scales ? n : n / 32},
      torch::TensorOptions().device(qweight.device()).dtype(torch::kFloat16));

  const int64_t weight_numel = n * k;
  const int weight_blocks = static_cast<int>(
      (weight_numel + kQpn8PrepareThreads - 1) / kQpn8PrepareThreads);
  fp8_qpn8_prepack_sm70_kernel<<<weight_blocks, kQpn8PrepareThreads, 0,
                                 stream>>>(
      static_cast<uint8_t*>(codes.data_ptr()),
      static_cast<const uint8_t*>(qweight.data_ptr()), static_cast<int>(n),
      static_cast<int>(k));

  const int64_t scale_numel = group_scales.numel();
  const int scale_blocks = static_cast<int>(
      (scale_numel + kQpn8PrepareThreads - 1) / kQpn8PrepareThreads);
  if (channel_scales) {
    auto kernel = is_int8 ? fp8_qpn8_channel_scale_sm70_kernel<true>
                          : fp8_qpn8_channel_scale_sm70_kernel<false>;
    kernel<<<scale_blocks, kQpn8PrepareThreads, 0, stream>>>(
        reinterpret_cast<half*>(group_scales.data_ptr<at::Half>()),
        scales.data_ptr<float>(), static_cast<int>(n));
  } else {
    fp8_qpn8_scale_sm70_kernel<<<scale_blocks, kQpn8PrepareThreads, 0,
                                 stream>>>(
        reinterpret_cast<half*>(group_scales.data_ptr<at::Half>()),
        scales.data_ptr<float>(), static_cast<int>(n / 128),
        static_cast<int>(k / 128));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {codes, group_scales};
}

void fp8_qpn8_dequantize_sm70_out(torch::Tensor out, torch::Tensor codes,
                                  torch::Tensor group_scales) {
  TORCH_CHECK(out.is_cuda() && codes.is_cuda() && group_scales.is_cuda(),
              "fp8_qpn8_dequantize_sm70_out: tensors must be CUDA tensors");
  const bool int8_codes = codes.scalar_type() == torch::kInt8;
  TORCH_CHECK(out.scalar_type() == torch::kFloat16 &&
                  (int8_codes || codes.scalar_type() == torch::kUInt8) &&
                  group_scales.scalar_type() == torch::kFloat16,
              "fp8_qpn8_dequantize_sm70_out: dtype mismatch");
  TORCH_CHECK(out.dim() == 2 && codes.dim() == 2 && group_scales.dim() == 2,
              "fp8_qpn8_dequantize_sm70_out: tensors must be 2D");
  TORCH_CHECK(out.is_contiguous() && codes.is_contiguous() &&
                  group_scales.is_contiguous(),
              "fp8_qpn8_dequantize_sm70_out: tensors must be contiguous");
  TORCH_CHECK(out.get_device() == codes.get_device() &&
                  out.get_device() == group_scales.get_device(),
              "fp8_qpn8_dequantize_sm70_out: tensors must share one device");

  const int64_t k = out.size(0);
  const int64_t n = out.size(1);
  const bool channel_scales =
      group_scales.size(0) == 1 && group_scales.size(1) == n;
  const bool row_group_int8 = !int8_codes && k >= 256 && k % 128 == 0 &&
                              group_scales.size(0) == k / 128 &&
                              group_scales.size(1) == n;
  const bool block_scales = !int8_codes && group_scales.size(0) == k / 128 &&
                            group_scales.size(1) == n / 32;
  TORCH_CHECK(
      channel_scales
          ? (n > 0 && n % 32 == 0 && k > 0 && k % 16 == 0)
          : (row_group_int8 ? (n > 0 && n % 32 == 0 && k >= 256 && k % 128 == 0)
                            : (n > 0 && n % 128 == 0 && k > 0 && k % 128 == 0)),
      "fp8_qpn8_dequantize_sm70_out: channel scales require "
      "N%32=K%16=0; row-group int8 requires N%32=K%128=0; "
      "block scales require N%128=K%128=0");
  TORCH_CHECK(codes.numel() == k * n,
              "fp8_qpn8_dequantize_sm70_out: packed code size mismatch");
  TORCH_CHECK(channel_scales || row_group_int8 || block_scales,
              "fp8_qpn8_dequantize_sm70_out: scale shape mismatch");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(out));
  const int64_t word_count = k * n / 16;
  const int blocks = static_cast<int>((word_count + kQpn8PrepareThreads - 1) /
                                      kQpn8PrepareThreads);
  if (row_group_int8) {
    fp8_qpn8_dequantize_sm70_kernel<true>
        <<<blocks, kQpn8PrepareThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<half*>(out.data_ptr<at::Half>()),
            codes.data_ptr<uint8_t>(),
            reinterpret_cast<const half*>(group_scales.data_ptr<at::Half>()),
            static_cast<int>(n), static_cast<int>(k), false);
  } else {
    auto kernel = int8_codes ? fp8_qpn8_dequantize_sm70_kernel<false, true>
                             : fp8_qpn8_dequantize_sm70_kernel<false, false>;
    kernel<<<blocks, kQpn8PrepareThreads, 0,
             at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<half*>(out.data_ptr<at::Half>()),
        static_cast<const uint8_t*>(codes.data_ptr()),
        reinterpret_cast<const half*>(group_scales.data_ptr<at::Half>()),
        static_cast<int>(n), static_cast<int>(k), channel_scales);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fp8_qpn8_prefill_sm70_out(torch::Tensor out, int64_t dense_weight_ptr,
                               torch::Tensor input, torch::Tensor codes,
                               torch::Tensor group_scales, bool gated_silu) {
  TORCH_CHECK(input.is_cuda() && out.is_cuda(),
              "fp8_qpn8_prefill_sm70_out: input and output must be CUDA");
  TORCH_CHECK(input.scalar_type() == torch::kFloat16 &&
                  out.scalar_type() == torch::kFloat16,
              "fp8_qpn8_prefill_sm70_out: input and output must be float16");
  TORCH_CHECK(input.dim() == 2 && out.dim() == 2 && dense_weight_ptr != 0,
              "fp8_qpn8_prefill_sm70_out: invalid input or workspace");
  TORCH_CHECK(input.is_contiguous() && out.is_contiguous(),
              "fp8_qpn8_prefill_sm70_out: tensors must be contiguous");

  const int64_t m = input.size(0);
  const int64_t k = input.size(1);
  const int64_t n = codes.size(1);
  TORCH_CHECK(codes.dim() == 2 && codes.size(0) == k,
              "fp8_qpn8_prefill_sm70_out: code shape mismatch");
  TORCH_CHECK(out.size(0) == m && out.size(1) == (gated_silu ? n / 2 : n),
              "fp8_qpn8_prefill_sm70_out: output shape mismatch");

  auto dense_weight = torch::from_blob(
      reinterpret_cast<void*>(dense_weight_ptr), {k, n}, input.options());
  fp8_qpn8_dequantize_sm70_out(dense_weight, codes, group_scales);
  if (!gated_silu) {
    at::mm_out(out, input, dense_weight);
    return;
  }

  auto gate_up = at::mm(input, dense_weight);
  constexpr int kThreads = 256;
  fp8_qpn8_silu_and_mul_sm70_kernel<<<static_cast<int>(m), kThreads, 0,
                                      at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<half*>(out.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(gate_up.data_ptr<at::Half>()),
      static_cast<int>(m), static_cast<int>(n / 2));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool Int8>
static void qpn8_gemm_sm70_out(torch::Tensor out, torch::Tensor input,
                               torch::Tensor codes, torch::Tensor group_scales,
                               int64_t split_k, int64_t accumulator_chains,
                               bool fast_decoder, bool prefetch_codes) {
  TORCH_CHECK(input.is_cuda() && out.is_cuda() && codes.is_cuda() &&
                  group_scales.is_cuda(),
              "fp8_qpn8_gemm_sm70_out: tensors must be CUDA tensors");
  TORCH_CHECK(input.scalar_type() == torch::kFloat16 &&
                  out.scalar_type() == torch::kFloat16,
              "fp8_qpn8_gemm_sm70_out: input and output must be float16");
  TORCH_CHECK(Int8 || codes.scalar_type() == torch::kUInt8,
              "fp8_qpn8_gemm_sm70_out: codes must be uint8 or int8");
  TORCH_CHECK(group_scales.scalar_type() == torch::kFloat16,
              "fp8_qpn8_gemm_sm70_out: group scales must be float16");
  TORCH_CHECK(input.dim() == 2 && out.dim() == 2 && group_scales.dim() == 2,
              "fp8_qpn8_gemm_sm70_out: expected 2D tensors");
  TORCH_CHECK(input.is_contiguous() && out.is_contiguous() &&
                  codes.is_contiguous() && group_scales.is_contiguous(),
              "fp8_qpn8_gemm_sm70_out: tensors must be contiguous");
  TORCH_CHECK(input.get_device() == out.get_device() &&
                  input.get_device() == codes.get_device() &&
                  input.get_device() == group_scales.get_device(),
              "fp8_qpn8_gemm_sm70_out: tensors must share one device");

  const int64_t m = input.size(0);
  const int64_t k = input.size(1);
  const int64_t n = out.size(1);
  TORCH_CHECK(m >= 1 && m <= 40,
              "fp8_qpn8_gemm_sm70_out: M must be in [1, 40]");
  TORCH_CHECK(out.size(0) == m, "fp8_qpn8_gemm_sm70_out: output M mismatch");
  TORCH_CHECK(n > 0 && n % 32 == 0,
              "fp8_qpn8_gemm_sm70_out: N must be a positive multiple of 32");
  const bool channel_scales =
      group_scales.size(0) == 1 && group_scales.size(1) == n;
  // Signed INT8 codes are channel-scaled only.
  const bool row_group_int8 = !Int8 && k >= 256 && k % 128 == 0 &&
                              group_scales.size(0) == k / 128 &&
                              group_scales.size(1) == n;
  const bool block_scales = !Int8 && group_scales.size(0) == k / 128 &&
                            group_scales.size(1) == n / 32;
  TORCH_CHECK(channel_scales ? (k > 0 && k % 16 == 0) : (k > 0 && k % 128 == 0),
              "fp8_qpn8_gemm_sm70_out: channel scales require K%16=0; "
              "block/row-group scales require K%128=0");
  TORCH_CHECK(codes.numel() == n * k,
              "fp8_qpn8_gemm_sm70_out: packed code size mismatch");
  TORCH_CHECK(channel_scales || row_group_int8 || block_scales,
              "fp8_qpn8_gemm_sm70_out: scale shape mismatch");
  TORCH_CHECK(m <= 8 || channel_scales || row_group_int8,
              "fp8_qpn8_gemm_sm70_out: M=9..40 requires channel or row-group "
              "int8 scales");
  TORCH_CHECK(split_k == 4 || split_k == 8 || split_k == 12 || split_k == 16 ||
                  split_k == 32,
              "fp8_qpn8_gemm_sm70_out: unsupported split_k");
  TORCH_CHECK((k / 16) % split_k == 0,
              "fp8_qpn8_gemm_sm70_out: K/16 must be divisible by split_k");
  TORCH_CHECK(m <= 8 || split_k <= 16,
              "fp8_qpn8_gemm_sm70_out: M=9..40 does not support split_k 32");
  TORCH_CHECK(
      Int8 ? (accumulator_chains == 2 && fast_decoder && !prefetch_codes &&
              (split_k == 8 || split_k == 12 || split_k == 16))
           : (accumulator_chains == 1 || accumulator_chains == 2),
      "fp8_qpn8_gemm_sm70_out: unsupported decoder config");
  TORCH_CHECK(!prefetch_codes || fast_decoder,
              "fp8_qpn8_gemm_sm70_out: prefetch experiment requires the "
              "fast decoder");
  const bool exact_shape_split = split_k == 12;
  TORCH_CHECK(!exact_shape_split ||
                  (accumulator_chains == 2 && fast_decoder && !prefetch_codes),
              "fp8_qpn8_gemm_sm70_out: split_k 12 requires the "
              "fast decoder, two accumulator chains, and no prefetch");
  TORCH_CHECK(
      m <= 16 || ((split_k == 12 || split_k == 16) && accumulator_chains == 2 &&
                  fast_decoder && !prefetch_codes),
      "fp8_qpn8_gemm_sm70_out: M=17..40 requires split_k 12/16, "
      "the fast decoder, two accumulator chains, and no prefetch");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const auto* code_ptr = static_cast<const uint8_t*>(codes.data_ptr());
  const auto* scale_ptr =
      reinterpret_cast<const half*>(group_scales.data_ptr<at::Half>());
  const auto* input_ptr =
      reinterpret_cast<const half*>(input.data_ptr<at::Half>());
  auto* output_ptr = reinterpret_cast<half*>(out.data_ptr<at::Half>());

  if (row_group_int8) {
    if (m > 8 && m <= 16 && n >= 2048 && n % 64 == 0 && k >= 1536 &&
        accumulator_chains == 2 && fast_decoder && !prefetch_codes) {
      if (split_k == 12) {
        vllm::sm70::launch_qpn_pair_m16<Int8RowGroupPairReader, 12, false>(
            out, input, codes, group_scales, static_cast<float>(n), stream);
        return;
      }
      if (split_k == 16) {
        vllm::sm70::launch_qpn_pair_m16<Int8RowGroupPairReader, 16, false>(
            out, input, codes, group_scales, static_cast<float>(n), stream);
        return;
      }
    }
    if (m > 16) {
      if (n >= 2048 && ((split_k == 16 && k >= 4096) ||
                        ((m % 8 == 0) && split_k == 12 && k >= 1536))) {
        torch::Tensor packed_input;
        auto* packed_ptr =
            vllm::sm70::k16_packed_input(input, packed_input, stream);
        if (split_k == 12) {
          launch_fp8_qpn8_m32_twophase_sm70<12, true, false, true, 4, 0, false,
                                            true>(
              code_ptr, scale_ptr, packed_ptr, output_ptr, static_cast<int>(n),
              static_cast<int>(k), static_cast<int>(m), stream);
        } else {
          launch_fp8_qpn8_m32_twophase_sm70<16, true, false, true, 4, 0, false,
                                            true>(
              code_ptr, scale_ptr, packed_ptr, output_ptr, static_cast<int>(n),
              static_cast<int>(k), static_cast<int>(m), stream);
        }
      } else if (split_k == 12) {
        launch_fp8_qpn8_m32_twophase_sm70<12, false, false, true, 4, 0, false,
                                          true>(
            code_ptr, scale_ptr, input_ptr, output_ptr, static_cast<int>(n),
            static_cast<int>(k), static_cast<int>(m), stream);
      } else {
        launch_fp8_qpn8_m32_twophase_sm70<16, false, false, true, 4, 0, false,
                                          true>(
            code_ptr, scale_ptr, input_ptr, output_ptr, static_cast<int>(n),
            static_cast<int>(k), static_cast<int>(m), stream);
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
    if (m == 1 && accumulator_chains == 2 && (split_k == 12 || split_k == 16)) {
      if (split_k == 12) {
        launch_fp8_qpn8_sm70<12, 2, true, false, true, 1, true>(
            code_ptr, scale_ptr, input_ptr, output_ptr, static_cast<int>(n),
            static_cast<int>(k), 1, false, stream);
      } else {
        launch_fp8_qpn8_sm70<16, 2, true, false, true, 1, true>(
            code_ptr, scale_ptr, input_ptr, output_ptr, static_cast<int>(n),
            static_cast<int>(k), 1, false, stream);
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
#define VLLM_LAUNCH_INT8_QPN8(SPLIT, NACC)                                 \
  do {                                                                     \
    if (m <= 8) {                                                          \
      launch_fp8_qpn8_sm70<SPLIT, NACC, true, false, false, 1, true>(      \
          code_ptr, scale_ptr, input_ptr, output_ptr, static_cast<int>(n), \
          static_cast<int>(k), static_cast<int>(m), false, stream);        \
    } else if constexpr (SPLIT <= 16) {                                    \
      launch_fp8_qpn8_sm70<SPLIT, NACC, true, false, false, 2, true>(      \
          code_ptr, scale_ptr, input_ptr, output_ptr, static_cast<int>(n), \
          static_cast<int>(k), static_cast<int>(m), false, stream);        \
    } else {                                                               \
      TORCH_CHECK(false, "INT8 QPN8 M=9..16 does not support split_k ",    \
                  SPLIT);                                                  \
    }                                                                      \
  } while (0)
    if (split_k == 4 && accumulator_chains == 1) {
      VLLM_LAUNCH_INT8_QPN8(4, 1);
    } else if (split_k == 4) {
      VLLM_LAUNCH_INT8_QPN8(4, 2);
    } else if (split_k == 8 && accumulator_chains == 1) {
      VLLM_LAUNCH_INT8_QPN8(8, 1);
    } else if (split_k == 8) {
      VLLM_LAUNCH_INT8_QPN8(8, 2);
    } else if (split_k == 12) {
      VLLM_LAUNCH_INT8_QPN8(12, 2);
    } else if (split_k == 16 && accumulator_chains == 1) {
      VLLM_LAUNCH_INT8_QPN8(16, 1);
    } else if (split_k == 16) {
      VLLM_LAUNCH_INT8_QPN8(16, 2);
    } else if (split_k == 32 && accumulator_chains == 1) {
      VLLM_LAUNCH_INT8_QPN8(32, 1);
    } else {
      VLLM_LAUNCH_INT8_QPN8(32, 2);
    }
#undef VLLM_LAUNCH_INT8_QPN8
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  if (m > 8 && m <= 16 && channel_scales && n >= 2048 && n % 64 == 0 &&
      k >= 1536 && accumulator_chains == 2 && fast_decoder && !prefetch_codes) {
    if (split_k == 12) {
      vllm::sm70::launch_qpn_pair_m16<Qpn8PairReader<Int8>, 12, false>(
          out, input, codes, group_scales, 1.0f, stream);
      return;
    }
    if (split_k == 16) {
      vllm::sm70::launch_qpn_pair_m16<Qpn8PairReader<Int8>, 16, false>(
          out, input, codes, group_scales, 1.0f, stream);
      return;
    }
  }

  if (m > 16) {
    // Amortize the extra activation kernel only over large dense projections.
    // A full M32 tile also benefits on short-K/split-12 projections. Partial
    // row tiles retain their established unroll tradeoff.
    if (n >= 2048 && ((split_k == 16 && k >= 4096) ||
                      ((m % 8 == 0) && split_k == 12 && k >= 1536))) {
      torch::Tensor packed_input;
      auto* packed_ptr =
          vllm::sm70::k16_packed_input(input, packed_input, stream);
      if (split_k == 12) {
        launch_fp8_qpn8_m32_twophase_sm70<12, true, false, false, 4, 0, false,
                                          false, Int8>(
            code_ptr, scale_ptr, packed_ptr, output_ptr, static_cast<int>(n),
            static_cast<int>(k), static_cast<int>(m), stream);
      } else {
        launch_fp8_qpn8_m32_twophase_sm70<16, true, false, false, 4, 0, false,
                                          false, Int8>(
            code_ptr, scale_ptr, packed_ptr, output_ptr, static_cast<int>(n),
            static_cast<int>(k), static_cast<int>(m), stream);
      }
    } else if (split_k == 12) {
      launch_fp8_qpn8_m32_twophase_sm70<12, false, false, false, 4, 0, false,
                                        false, Int8>(
          code_ptr, scale_ptr, input_ptr, output_ptr, static_cast<int>(n),
          static_cast<int>(k), static_cast<int>(m), stream);
    } else {
      launch_fp8_qpn8_m32_twophase_sm70<16, false, false, false, 4, 0, false,
                                        false, Int8>(
          code_ptr, scale_ptr, input_ptr, output_ptr, static_cast<int>(n),
          static_cast<int>(k), static_cast<int>(m), stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  // Keep the M=1 reduction order restricted to the two tuned output/down
  // projections. Extending it to the other split variants changed the frozen
  // random-sampling token stream without an end-to-end decode win.
  if (m == 1 && accumulator_chains == 2 && fast_decoder && !prefetch_codes &&
      (split_k == 12 || split_k == 16)) {
    if (split_k == 12) {
      launch_fp8_qpn8_sm70<12, 2, true, false, true, 1, false, Int8>(
          code_ptr, scale_ptr, input_ptr, output_ptr, static_cast<int>(n),
          static_cast<int>(k), 1, channel_scales, stream);
    } else {
      launch_fp8_qpn8_sm70<16, 2, true, false, true, 1, false, Int8>(
          code_ptr, scale_ptr, input_ptr, output_ptr, static_cast<int>(n),
          static_cast<int>(k), 1, channel_scales, stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

#define VLLM_LAUNCH_QPN8(SPLIT, NACC, FAST, PREFETCH)                          \
  do {                                                                         \
    if (m <= 8) {                                                              \
      launch_fp8_qpn8_sm70<SPLIT, NACC, FAST, PREFETCH, false, 1, false,       \
                           Int8>(code_ptr, scale_ptr, input_ptr, output_ptr,   \
                                 static_cast<int>(n), static_cast<int>(k),     \
                                 static_cast<int>(m), channel_scales, stream); \
    } else if constexpr (SPLIT <= 16) {                                        \
      launch_fp8_qpn8_sm70<SPLIT, NACC, FAST, PREFETCH, false, 2, false,       \
                           Int8>(code_ptr, scale_ptr, input_ptr, output_ptr,   \
                                 static_cast<int>(n), static_cast<int>(k),     \
                                 static_cast<int>(m), true, stream);           \
    } else {                                                                   \
      TORCH_CHECK(false, "QPN8 M=9..16 does not support split_k ", SPLIT);     \
    }                                                                          \
  } while (0)

  if constexpr (Int8) {
    if (split_k == 8) {
      VLLM_LAUNCH_QPN8(8, 2, true, false);
    } else if (split_k == 12) {
      VLLM_LAUNCH_QPN8(12, 2, true, false);
    } else {
      VLLM_LAUNCH_QPN8(16, 2, true, false);
    }
  } else if (prefetch_codes) {
    if (split_k == 4 && accumulator_chains == 1) {
      VLLM_LAUNCH_QPN8(4, 1, true, true);
    } else if (split_k == 4 && accumulator_chains == 2) {
      VLLM_LAUNCH_QPN8(4, 2, true, true);
    } else if (split_k == 8 && accumulator_chains == 1) {
      VLLM_LAUNCH_QPN8(8, 1, true, true);
    } else if (split_k == 8 && accumulator_chains == 2) {
      VLLM_LAUNCH_QPN8(8, 2, true, true);
    } else if (split_k == 16 && accumulator_chains == 1) {
      VLLM_LAUNCH_QPN8(16, 1, true, true);
    } else if (split_k == 16 && accumulator_chains == 2) {
      VLLM_LAUNCH_QPN8(16, 2, true, true);
    } else if (split_k == 32 && accumulator_chains == 1) {
      VLLM_LAUNCH_QPN8(32, 1, true, true);
    } else {
      VLLM_LAUNCH_QPN8(32, 2, true, true);
    }
  } else if (fast_decoder) {
    if (split_k == 4 && accumulator_chains == 1) {
      VLLM_LAUNCH_QPN8(4, 1, true, false);
    } else if (split_k == 4 && accumulator_chains == 2) {
      VLLM_LAUNCH_QPN8(4, 2, true, false);
    } else if (split_k == 8 && accumulator_chains == 1) {
      VLLM_LAUNCH_QPN8(8, 1, true, false);
    } else if (split_k == 8 && accumulator_chains == 2) {
      VLLM_LAUNCH_QPN8(8, 2, true, false);
    } else if (split_k == 12) {
      VLLM_LAUNCH_QPN8(12, 2, true, false);
    } else if (split_k == 16 && accumulator_chains == 1) {
      VLLM_LAUNCH_QPN8(16, 1, true, false);
    } else if (split_k == 16 && accumulator_chains == 2) {
      VLLM_LAUNCH_QPN8(16, 2, true, false);
    } else if (split_k == 32 && accumulator_chains == 1) {
      VLLM_LAUNCH_QPN8(32, 1, true, false);
    } else {
      VLLM_LAUNCH_QPN8(32, 2, true, false);
    }
  } else if (split_k == 4 && accumulator_chains == 1) {
    VLLM_LAUNCH_QPN8(4, 1, false, false);
  } else if (split_k == 4 && accumulator_chains == 2) {
    VLLM_LAUNCH_QPN8(4, 2, false, false);
  } else if (split_k == 8 && accumulator_chains == 1) {
    VLLM_LAUNCH_QPN8(8, 1, false, false);
  } else if (split_k == 8 && accumulator_chains == 2) {
    VLLM_LAUNCH_QPN8(8, 2, false, false);
  } else if (split_k == 16 && accumulator_chains == 1) {
    VLLM_LAUNCH_QPN8(16, 1, false, false);
  } else if (split_k == 16 && accumulator_chains == 2) {
    VLLM_LAUNCH_QPN8(16, 2, false, false);
  } else if (split_k == 32 && accumulator_chains == 1) {
    VLLM_LAUNCH_QPN8(32, 1, false, false);
  } else {
    VLLM_LAUNCH_QPN8(32, 2, false, false);
  }
#undef VLLM_LAUNCH_QPN8

  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fp8_qpn8_gemm_sm70_out(torch::Tensor out, torch::Tensor input,
                            torch::Tensor codes, torch::Tensor group_scales,
                            int64_t split_k, int64_t accumulator_chains,
                            bool fast_decoder, bool prefetch_codes) {
  auto gemm = codes.scalar_type() == torch::kInt8 ? qpn8_gemm_sm70_out<true>
                                                  : qpn8_gemm_sm70_out<false>;
  gemm(out, input, codes, group_scales, split_k, accumulator_chains,
       fast_decoder, prefetch_codes);
}

void fp8_qpn8_gemm_ba_split_sm70_out(torch::Tensor qkv_out, torch::Tensor z_out,
                                     torch::Tensor b_out, torch::Tensor a_out,
                                     torch::Tensor input, torch::Tensor codes,
                                     torch::Tensor group_scales,
                                     torch::Tensor ba_weight) {
  TORCH_CHECK(qkv_out.is_cuda() && z_out.is_cuda() && b_out.is_cuda() &&
                  a_out.is_cuda() && input.is_cuda() && codes.is_cuda() &&
                  group_scales.is_cuda() && ba_weight.is_cuda(),
              "fp8_qpn8_gemm_ba_split_sm70_out: tensors must be CUDA tensors");
  TORCH_CHECK(qkv_out.scalar_type() == torch::kFloat16 &&
                  z_out.scalar_type() == torch::kFloat16 &&
                  b_out.scalar_type() == torch::kFloat16 &&
                  a_out.scalar_type() == torch::kFloat16 &&
                  input.scalar_type() == torch::kFloat16 &&
                  group_scales.scalar_type() == torch::kFloat16 &&
                  ba_weight.scalar_type() == torch::kFloat16 &&
                  codes.scalar_type() == torch::kUInt8,
              "fp8_qpn8_gemm_ba_split_sm70_out: dtype mismatch");
  TORCH_CHECK(qkv_out.is_contiguous() && z_out.is_contiguous() &&
                  b_out.is_contiguous() && a_out.is_contiguous() &&
                  input.is_contiguous() && codes.is_contiguous() &&
                  group_scales.is_contiguous() && ba_weight.is_contiguous(),
              "fp8_qpn8_gemm_ba_split_sm70_out: tensors must be contiguous");
  TORCH_CHECK(qkv_out.get_device() == z_out.get_device() &&
                  qkv_out.get_device() == b_out.get_device() &&
                  qkv_out.get_device() == a_out.get_device() &&
                  qkv_out.get_device() == input.get_device() &&
                  qkv_out.get_device() == codes.get_device() &&
                  qkv_out.get_device() == group_scales.get_device() &&
                  qkv_out.get_device() == ba_weight.get_device(),
              "fp8_qpn8_gemm_ba_split_sm70_out: tensors must share one device");

  TORCH_CHECK(input.dim() == 2 && codes.dim() == 2 && qkv_out.dim() == 2 &&
              ba_weight.dim() == 2);
  const int64_t k = input.size(1);
  const int64_t n = codes.size(1);
  const int64_t qkv_n = qkv_out.size(1);
  const int64_t z_n = n - qkv_n;
  const int64_t ba_n = ba_weight.size(0);
  TORCH_CHECK(n > 0 && n % 32 == 0 && qkv_n > 0 && z_n > 0 &&
              qkv_n + z_n == n && ba_n >= 0 && ba_n % 2 == 0);
  TORCH_CHECK(
      input.dim() == 2 && input.size(0) == 1 &&
          (k == 2048 || k == 2560 || k == 5120),
      "fp8_qpn8_gemm_ba_split_sm70_out: expected K=2048, 2560, or 5120");
  TORCH_CHECK(qkv_out.numel() == qkv_n && z_out.numel() == z_n &&
                  b_out.numel() == ba_n / 2 && a_out.numel() == ba_n / 2,
              "fp8_qpn8_gemm_ba_split_sm70_out: output shape mismatch");
  TORCH_CHECK(codes.dim() == 2 && codes.size(0) == k && codes.size(1) == n,
              "fp8_qpn8_gemm_ba_split_sm70_out: code shape mismatch");
  const bool channel_scales = group_scales.dim() == 2 &&
                              group_scales.size(0) == 1 &&
                              group_scales.size(1) == n;
  const bool row_group_int8 = group_scales.dim() == 2 && k >= 256 &&
                              k % 128 == 0 && group_scales.size(0) == k / 128 &&
                              group_scales.size(1) == n;
  TORCH_CHECK(channel_scales || row_group_int8,
              "fp8_qpn8_gemm_ba_split_sm70_out: expected channel or row-group "
              "int8 scales");
  TORCH_CHECK(ba_weight.dim() == 2 && ba_weight.size(0) == ba_n &&
                  ba_weight.size(1) == k,
              "fp8_qpn8_gemm_ba_split_sm70_out: b/a weight shape mismatch");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  launch_fp8_qpn8_ba_split_sm70(
      codes.data_ptr<uint8_t>(),
      reinterpret_cast<const half*>(group_scales.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(input.data_ptr<at::Half>()),
      reinterpret_cast<half*>(qkv_out.data_ptr<at::Half>()),
      reinterpret_cast<half*>(z_out.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(ba_weight.data_ptr<at::Half>()),
      reinterpret_cast<half*>(b_out.data_ptr<at::Half>()),
      reinterpret_cast<half*>(a_out.data_ptr<at::Half>()),
      static_cast<int>(ba_n), static_cast<int>(qkv_n), static_cast<int>(n),
      static_cast<int>(k), channel_scales, stream, row_group_int8);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fp8_qpn8_dispatch_sm70_out(torch::Tensor out, int64_t dense_weight_ptr,
                                torch::Tensor input, torch::Tensor codes,
                                torch::Tensor group_scales, int64_t split_k,
                                int64_t accumulator_chains, bool prefetch_codes,
                                bool gated_silu);

static void dispatch_qpn8_ba(torch::Tensor qkv_out, torch::Tensor z_out,
                             torch::Tensor b_out, torch::Tensor a_out,
                             torch::Tensor qkvz_staging,
                             torch::Tensor ba_staging, int64_t dense_weight_ptr,
                             torch::Tensor input, torch::Tensor codes,
                             torch::Tensor group_scales,
                             torch::Tensor ba_weight, bool split_k) {
  TORCH_CHECK(input.dim() == 2 && codes.dim() == 2 && qkv_out.dim() == 2 &&
              ba_weight.dim() == 2);
  const int64_t k = input.size(1);
  const int64_t n = codes.size(1);
  const int64_t qkv_n = qkv_out.size(1);
  const int64_t z_n = n - qkv_n;
  const int64_t ba_n = ba_weight.size(0);
  TORCH_CHECK(n > 0 && n % 64 == 0 && qkv_n > 0 && z_n > 0 &&
              qkv_n + z_n == n && ba_n >= 0 && ba_n % 2 == 0);
  const int64_t m = input.size(0);
  TORCH_CHECK(
      input.dim() == 2 && (k == 2048 || k == 2560 || k == 5120) && m >= 1,
      "fp8_qpn8_dispatch_ba_split_sm70_out: bad input shape");
  TORCH_CHECK(qkv_out.is_cuda() && z_out.is_cuda() && b_out.is_cuda() &&
                  a_out.is_cuda() && qkvz_staging.is_cuda() &&
                  ba_staging.is_cuda() && input.is_cuda() && codes.is_cuda() &&
                  group_scales.is_cuda() && ba_weight.is_cuda(),
              "fp8_qpn8_dispatch_ba_split_sm70_out: tensors must be CUDA");
  TORCH_CHECK(qkv_out.scalar_type() == torch::kFloat16 &&
                  z_out.scalar_type() == torch::kFloat16 &&
                  b_out.scalar_type() == torch::kFloat16 &&
                  a_out.scalar_type() == torch::kFloat16 &&
                  qkvz_staging.scalar_type() == torch::kFloat16 &&
                  ba_staging.scalar_type() == torch::kFloat16 &&
                  input.scalar_type() == torch::kFloat16 &&
                  group_scales.scalar_type() == torch::kFloat16 &&
                  ba_weight.scalar_type() == torch::kFloat16 &&
                  codes.scalar_type() == torch::kUInt8,
              "fp8_qpn8_dispatch_ba_split_sm70_out: dtype mismatch");
  TORCH_CHECK(
      qkv_out.is_contiguous() && z_out.is_contiguous() &&
          b_out.is_contiguous() && a_out.is_contiguous() &&
          qkvz_staging.is_contiguous() && ba_staging.is_contiguous() &&
          input.is_contiguous() && codes.is_contiguous() &&
          group_scales.is_contiguous() && ba_weight.is_contiguous(),
      "fp8_qpn8_dispatch_ba_split_sm70_out: tensors must be contiguous");
  TORCH_CHECK(
      qkv_out.numel() == m * qkv_n && z_out.numel() == m * z_n &&
          b_out.numel() == m * ba_n / 2 && a_out.numel() == m * ba_n / 2 &&
          (qkvz_staging.numel() == 0 || qkvz_staging.numel() == m * n) &&
          (ba_staging.numel() == 0 || ba_staging.numel() == m * ba_n),
      "fp8_qpn8_dispatch_ba_split_sm70_out: output shape mismatch");
  TORCH_CHECK(
      qkv_out.get_device() == z_out.get_device() &&
          qkv_out.get_device() == b_out.get_device() &&
          qkv_out.get_device() == a_out.get_device() &&
          qkv_out.get_device() == qkvz_staging.get_device() &&
          qkv_out.get_device() == ba_staging.get_device() &&
          qkv_out.get_device() == input.get_device() &&
          qkv_out.get_device() == codes.get_device() &&
          qkv_out.get_device() == group_scales.get_device() &&
          qkv_out.get_device() == ba_weight.get_device(),
      "fp8_qpn8_dispatch_ba_split_sm70_out: tensors must share one device");
  TORCH_CHECK(codes.dim() == 2 && codes.size(0) == k && codes.size(1) == n,
              "fp8_qpn8_dispatch_ba_split_sm70_out: code shape mismatch");
  const bool channel_scales = group_scales.dim() == 2 &&
                              group_scales.size(0) == 1 &&
                              group_scales.size(1) == n;
  const bool row_group_int8 = group_scales.dim() == 2 && k >= 256 &&
                              k % 128 == 0 && group_scales.size(0) == k / 128 &&
                              group_scales.size(1) == n;
  TORCH_CHECK(channel_scales || row_group_int8,
              "fp8_qpn8_dispatch_ba_split_sm70_out: scale shape mismatch");
  TORCH_CHECK(ba_weight.dim() == 2 && ba_weight.size(0) == ba_n &&
                  ba_weight.size(1) == k,
              "fp8_qpn8_dispatch_ba_split_sm70_out: b/a weight mismatch");
  // The fused M2..40 routes are admitted for K=2048 projections only; K=5120
  // keeps its M=1 GEMV and M>1 workspace route.
  const bool fused_batch = m > 8 && m <= 40 && k == 2048;
  TORCH_CHECK(m <= 8 || fused_batch || dense_weight_ptr != 0,
              "fp8_qpn8_dispatch_ba_split_sm70_out: large-M requires the "
              "dense QPN8 workspace");

  if (m == 1) {
    static std::once_flag route_log_once;
    std::call_once(route_log_once, []() {
      std::fprintf(stderr,
                   "SM70 GDN QPN8 + FP16 b/a split C++ route enabled.\n");
      std::fflush(stderr);
    });
    fp8_qpn8_gemm_ba_split_sm70_out(qkv_out, z_out, b_out, a_out, input, codes,
                                    group_scales, ba_weight);
    return;
  }

  if (k == 2048 && m >= 2 && m <= 8) {
    const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
    // Preserve the M8 QPN8 accumulation order with masked inactive rows.
    // Appended CTAs cover only the live b/a rows, avoiding padding and copies.
    if (row_group_int8) {
      fp8_qpn8_sm70_kernel<16, 2, true, false, false, true, true, 1, true>
          <<<(n / 32 + m * ba_n / 2), 512, 0,
             at::cuda::getCurrentCUDAStream()>>>(
              codes.data_ptr<uint8_t>(),
              reinterpret_cast<const half*>(group_scales.data_ptr<at::Half>()),
              reinterpret_cast<const half*>(input.data_ptr<at::Half>()),
              reinterpret_cast<half*>(qkv_out.data_ptr<at::Half>()),
              reinterpret_cast<half*>(z_out.data_ptr<at::Half>()),
              reinterpret_cast<const half*>(ba_weight.data_ptr<at::Half>()),
              nullptr, reinterpret_cast<half*>(b_out.data_ptr<at::Half>()),
              reinterpret_cast<half*>(a_out.data_ptr<at::Half>()),
              static_cast<int>(ba_n), static_cast<int>(qkv_n),
              static_cast<int>(n), static_cast<int>(k), static_cast<int>(m),
              false);
    } else {
      fp8_qpn8_sm70_kernel<16, 2, true, false, false, true, true>
          <<<(n / 32 + m * ba_n / 2), 512, 0,
             at::cuda::getCurrentCUDAStream()>>>(
              codes.data_ptr<uint8_t>(),
              reinterpret_cast<const half*>(group_scales.data_ptr<at::Half>()),
              reinterpret_cast<const half*>(input.data_ptr<at::Half>()),
              reinterpret_cast<half*>(qkv_out.data_ptr<at::Half>()),
              reinterpret_cast<half*>(z_out.data_ptr<at::Half>()),
              reinterpret_cast<const half*>(ba_weight.data_ptr<at::Half>()),
              nullptr, reinterpret_cast<half*>(b_out.data_ptr<at::Half>()),
              reinterpret_cast<half*>(a_out.data_ptr<at::Half>()),
              static_cast<int>(ba_n), static_cast<int>(qkv_n),
              static_cast<int>(n), static_cast<int>(k), static_cast<int>(m),
              true);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  if (fused_batch) {
    // Verify batches: b/a runs in appended CTAs of the QKVZ launch, which also
    // writes z directly. This drops the GEMM, its reduction and the tail copy.
    const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const vllm::sm70::Sm70FusedBa fused{
        reinterpret_cast<half*>(z_out.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(ba_weight.data_ptr<at::Half>()),
        reinterpret_cast<half*>(b_out.data_ptr<at::Half>()),
        reinterpret_cast<half*>(a_out.data_ptr<at::Half>()),
        static_cast<int>(qkv_n),
        static_cast<int>(ba_n)};
    if (split_k && m > 32 && row_group_int8 &&
        ((n == 3072 && qkv_n == 2048 && ba_n == 16) ||
         (n == 3200 && qkv_n == 2560 && ba_n == 0)) &&
        (reinterpret_cast<uintptr_t>(input.data_ptr()) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(ba_weight.data_ptr()) & 15u) == 0) {
      constexpr int splits = 6;
      // Stream-ordered scratch, also valid under CUDA graph capture.
      auto scratch =
          torch::empty({splits, m, n}, input.options().dtype(torch::kFloat));
      const int extra = ba_n ? 5 : 0;
      qwen4_qpn8_split_k<4, splits, 32>
          <<<n / 128 * splits + extra, 128, 0, stream>>>(
              codes.data_ptr<uint8_t>(),
              reinterpret_cast<const half*>(group_scales.data_ptr()),
              reinterpret_cast<const half*>(input.data_ptr()),
              scratch.data_ptr<float>(), n, k, m,
              reinterpret_cast<const half*>(ba_weight.data_ptr()),
              reinterpret_cast<half*>(b_out.data_ptr()),
              reinterpret_cast<half*>(a_out.data_ptr()), ba_n, extra);
      qwen4_qpn8_reduce<splits><<<(m * n + 1023) / 1024, 256, 0, stream>>>(
          scratch.data_ptr<float>(),
          reinterpret_cast<half*>(qkv_out.data_ptr()),
          reinterpret_cast<half*>(z_out.data_ptr()), qkv_n, n, m);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
    if (m <= 16) {
      if (row_group_int8) {
        vllm::sm70::launch_qpn_pair_m16_fused_ba<Int8RowGroupPairReader, 16>(
            qkv_out, input, codes, group_scales, static_cast<int>(n), fused,
            stream, static_cast<float>(n));
      } else {
        vllm::sm70::launch_qpn_pair_m16_fused_ba<Qpn8PairReader<false>, 16>(
            qkv_out, input, codes, group_scales, static_cast<int>(n), fused,
            stream);
      }
      return;
    }
    torch::Tensor packed_input;
    auto* packed_ptr =
        vllm::sm70::k16_packed_input(input, packed_input, stream);
    auto kernel =
        m > 32
            ? (row_group_int8
                   ? (m == 40
                          ? fp8_qpn8_m32_twophase_sm70_kernel<
                                16, true, false, true, true, true, 5, 0, true>
                          : fp8_qpn8_m32_twophase_sm70_kernel<
                                16, true, false, false, true, true, 5, 0, true>)
                   : (m == 40 ? fp8_qpn8_m32_twophase_sm70_kernel<
                                    16, true, false, true, true, false, 5>
                              : fp8_qpn8_m32_twophase_sm70_kernel<
                                    16, true, false, false, true, false, 5>))
            : (row_group_int8
                   ? (m == 32
                          ? fp8_qpn8_m32_twophase_sm70_kernel<
                                16, true, false, true, true, true, 4, 0, true>
                          : fp8_qpn8_m32_twophase_sm70_kernel<
                                16, true, false, false, true, true, 4, 0, true>)
                   : (m == 32
                          ? fp8_qpn8_m32_twophase_sm70_kernel<16, true, false,
                                                              true, true>
                          : fp8_qpn8_m32_twophase_sm70_kernel<16, true, false,
                                                              false, true>));
    const int ba_tiles = ((m + 7) / 8) * ((ba_n + 31) / 32);
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    kernel<<<static_cast<int>(n / 32 + ba_tiles), 256, 0, stream>>>(
        codes.data_ptr<uint8_t>(),
        reinterpret_cast<const half*>(group_scales.data_ptr<at::Half>()),
        packed_ptr, reinterpret_cast<half*>(qkv_out.data_ptr<at::Half>()),
        nullptr, static_cast<int>(n), static_cast<int>(k), static_cast<int>(m),
        fused);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  fp8_qpn8_dispatch_sm70_out(qkvz_staging, dense_weight_ptr, input, codes,
                             group_scales, 16, 2, false, false);
  at::mm_out(ba_staging, input, ba_weight.t());
  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  constexpr int threads = 256;
  const int64_t elements = m * (n + ba_n);
  const int blocks = static_cast<int>((elements + threads - 1) / threads);
  fp8_qpn8_ba_split_copy_sm70_kernel<<<blocks, threads, 0,
                                       at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(qkvz_staging.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(ba_staging.data_ptr<at::Half>()),
      reinterpret_cast<half*>(qkv_out.data_ptr<at::Half>()),
      reinterpret_cast<half*>(z_out.data_ptr<at::Half>()),
      reinterpret_cast<half*>(b_out.data_ptr<at::Half>()),
      reinterpret_cast<half*>(a_out.data_ptr<at::Half>()), static_cast<int>(m),
      static_cast<int>(qkv_n), static_cast<int>(z_n), static_cast<int>(ba_n));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fp8_qpn8_dispatch_ba_split_sm70_out(
    torch::Tensor qkv_out, torch::Tensor z_out, torch::Tensor b_out,
    torch::Tensor a_out, torch::Tensor qkvz_staging, torch::Tensor ba_staging,
    int64_t dense_weight_ptr, torch::Tensor input, torch::Tensor codes,
    torch::Tensor group_scales, torch::Tensor ba_weight) {
  dispatch_qpn8_ba(qkv_out, z_out, b_out, a_out, qkvz_staging, ba_staging,
                   dense_weight_ptr, input, codes, group_scales, ba_weight,
                   false);
}

static void qwen4_qpn8_split_k_out(torch::Tensor qkv, torch::Tensor z,
                                   torch::Tensor b, torch::Tensor a,
                                   torch::Tensor input, torch::Tensor codes,
                                   torch::Tensor scales, torch::Tensor ba) {
  auto empty = input.new_empty({0});
  dispatch_qpn8_ba(qkv, z, b, a, empty, empty, 0, input, codes, scales, ba,
                   true);
}

TORCH_LIBRARY_FRAGMENT(_C, ops) {
  ops.def(
      "qwen4_qpn8_split_k_out(Tensor(a!) qkv, Tensor(b!) z, Tensor(c!) b, "
      "Tensor(d!) a, Tensor input, Tensor codes, Tensor scales, Tensor ba) -> "
      "()");
  ops.impl("qwen4_qpn8_split_k_out", torch::kCUDA, &qwen4_qpn8_split_k_out);
}

template <bool Int8>
static void qpn8_gated_pair_sm70_out(torch::Tensor out, torch::Tensor input,
                                     torch::Tensor codes,
                                     torch::Tensor group_scales,
                                     int64_t split_k,
                                     int64_t accumulator_chains,
                                     bool fast_decoder, bool prefetch_codes) {
  TORCH_CHECK(out.is_cuda() && input.is_cuda() && codes.is_cuda() &&
                  group_scales.is_cuda(),
              "fp8_qpn8_gated_pair_sm70_out: tensors must be CUDA tensors");
  TORCH_CHECK(out.scalar_type() == torch::kFloat16 &&
                  input.scalar_type() == torch::kFloat16 &&
                  group_scales.scalar_type() == torch::kFloat16 &&
                  (Int8 || codes.scalar_type() == torch::kUInt8),
              "fp8_qpn8_gated_pair_sm70_out: dtype mismatch");
  TORCH_CHECK(out.is_contiguous() && input.is_contiguous() &&
                  codes.is_contiguous() && group_scales.is_contiguous(),
              "fp8_qpn8_gated_pair_sm70_out: tensors must be contiguous");
  TORCH_CHECK(out.dim() == 2 && input.dim() == 2 && group_scales.dim() == 2,
              "fp8_qpn8_gated_pair_sm70_out: expected 2D tensors");
  TORCH_CHECK(out.get_device() == input.get_device() &&
                  out.get_device() == codes.get_device() &&
                  out.get_device() == group_scales.get_device(),
              "fp8_qpn8_gated_pair_sm70_out: tensors must share one device");

  const int64_t m = input.size(0);
  const int64_t k = input.size(1);
  const int64_t hidden = out.size(1);
  const int64_t n = hidden * 2;
  TORCH_CHECK(m >= 1 && m <= 40 && out.size(0) == m,
              "fp8_qpn8_gated_pair_sm70_out: M must be in [1, 40]");
  const bool channel_scales =
      group_scales.size(0) == 1 && group_scales.size(1) == n;
  const bool block_scales =
      group_scales.size(0) == k / 128 && group_scales.size(1) == n / 32;
  TORCH_CHECK(
      hidden > 0 && hidden % 32 == 0 &&
          (channel_scales ? (k > 0 && k % 16 == 0) : (k > 0 && k % 128 == 0)),
      "fp8_qpn8_gated_pair_sm70_out: channel scales require K%16=0; "
      "block scales require K%128=0");
  TORCH_CHECK(codes.numel() == n * k,
              "fp8_qpn8_gated_pair_sm70_out: packed code size mismatch");
  TORCH_CHECK(channel_scales || (!Int8 && block_scales),
              "fp8_qpn8_gated_pair_sm70_out: scale shape mismatch");
  TORCH_CHECK(m <= 8 || channel_scales,
              "fp8_qpn8_gated_pair_sm70_out: M=9..16 requires channel scales");
  TORCH_CHECK(split_k == 4 || split_k == 8 || split_k == 16,
              "fp8_qpn8_gated_pair_sm70_out: split_k must be 4, 8, or 16");
  TORCH_CHECK((k / 16) % split_k == 0,
              "fp8_qpn8_gated_pair_sm70_out: invalid split_k for K");
  TORCH_CHECK(m <= 8 || split_k <= 8,
              "fp8_qpn8_gated_pair_sm70_out: M=9..16 supports split_k 4 or 8");
  TORCH_CHECK(Int8 ? (split_k == 8 && accumulator_chains == 2 && fast_decoder &&
                      !prefetch_codes)
                   : (accumulator_chains == 1 || accumulator_chains == 2),
              "fp8_qpn8_gated_pair_sm70_out: unsupported decoder config");
  TORCH_CHECK(!prefetch_codes || fast_decoder,
              "fp8_qpn8_gated_pair_sm70_out: prefetch requires fast decoder");
  const bool native_m32 =
      m > 16 && channel_scales && k >= 4096 && hidden >= 2048 && split_k == 8 &&
      accumulator_chains == 2 && fast_decoder && !prefetch_codes;
  TORCH_CHECK(m <= 16 || native_m32,
              "fp8_qpn8_gated_pair_sm70_out: M=17..40 requires large "
              "channel-scaled projections, split-8, and two fast chains");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const auto* code_ptr = static_cast<const uint8_t*>(codes.data_ptr());
  const auto* scale_ptr =
      reinterpret_cast<const half*>(group_scales.data_ptr<at::Half>());
  const auto* input_ptr =
      reinterpret_cast<const half*>(input.data_ptr<at::Half>());
  auto* output_ptr = reinterpret_cast<half*>(out.data_ptr<at::Half>());

  // The frozen gate/up route is split-8. Preserve the generic reduction order
  // for split-4/16 rather than instantiating unaccepted M=1 variants.
  if (m > 8 && m <= 16 && channel_scales && k >= 4096 && hidden >= 2048 &&
      split_k == 8 && accumulator_chains == 2 && fast_decoder &&
      !prefetch_codes) {
    vllm::sm70::launch_qpn_pair_m16<Qpn8PairReader<Int8>, 8, true>(
        out, input, codes, group_scales, 1.0f, stream);
    return;
  }

  if (native_m32) {
    torch::Tensor packed_input, twin;
    auto* packed_ptr =
        vllm::sm70::k16_packed_input(input, packed_input, stream);
    half* k16_output = vllm::sm70::k16_twin_for(out, twin);
    // Keep FP8 gate/up's FP32 SiLU and final FP16 rounding. FP4 has its
    // own established intermediate FP16 rounding and does not share this.
    launch_fp8_qpn8_m32_twophase_sm70<8, true, true, false, 4, 0, false, false,
                                      Int8>(
        code_ptr, scale_ptr, packed_ptr, output_ptr, static_cast<int>(hidden),
        static_cast<int>(k), static_cast<int>(m), stream, k16_output);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (k16_output != nullptr) vllm::sm70::k16_publish(out, twin);
    return;
  }

  if (m == 1 && split_k == 8 && accumulator_chains == 2 && fast_decoder &&
      !prefetch_codes) {
    launch_fp8_qpn8_gated_pair_sm70<8, 2, true, false, true, 1, Int8>(
        code_ptr, scale_ptr, input_ptr, output_ptr, static_cast<int>(hidden),
        static_cast<int>(k), 1, channel_scales, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

#define VLLM_LAUNCH_QPN8_GATED_PAIR(SPLIT, NACC, FAST, PREFETCH)              \
  do {                                                                        \
    if (m <= 8) {                                                             \
      launch_fp8_qpn8_gated_pair_sm70<SPLIT, NACC, FAST, PREFETCH, false, 1,  \
                                      Int8>(                                  \
          code_ptr, scale_ptr, input_ptr, output_ptr,                         \
          static_cast<int>(hidden), static_cast<int>(k), static_cast<int>(m), \
          channel_scales, stream);                                            \
    } else if constexpr (SPLIT <= 8) {                                        \
      launch_fp8_qpn8_gated_pair_sm70<SPLIT, NACC, FAST, PREFETCH, false, 2,  \
                                      Int8>(                                  \
          code_ptr, scale_ptr, input_ptr, output_ptr,                         \
          static_cast<int>(hidden), static_cast<int>(k), static_cast<int>(m), \
          true, stream);                                                      \
    } else {                                                                  \
      TORCH_CHECK(false, "QPN8 gated M=9..16 does not support split_k ",      \
                  SPLIT);                                                     \
    }                                                                         \
  } while (0)

  if constexpr (Int8) {
    VLLM_LAUNCH_QPN8_GATED_PAIR(8, 2, true, false);
  } else if (prefetch_codes) {
    if (split_k == 4 && accumulator_chains == 1) {
      VLLM_LAUNCH_QPN8_GATED_PAIR(4, 1, true, true);
    } else if (split_k == 4 && accumulator_chains == 2) {
      VLLM_LAUNCH_QPN8_GATED_PAIR(4, 2, true, true);
    } else if (split_k == 8 && accumulator_chains == 1) {
      VLLM_LAUNCH_QPN8_GATED_PAIR(8, 1, true, true);
    } else if (split_k == 8 && accumulator_chains == 2) {
      VLLM_LAUNCH_QPN8_GATED_PAIR(8, 2, true, true);
    } else if (split_k == 16 && accumulator_chains == 1) {
      VLLM_LAUNCH_QPN8_GATED_PAIR(16, 1, true, true);
    } else {
      VLLM_LAUNCH_QPN8_GATED_PAIR(16, 2, true, true);
    }
  } else if (fast_decoder) {
    if (split_k == 4 && accumulator_chains == 1) {
      VLLM_LAUNCH_QPN8_GATED_PAIR(4, 1, true, false);
    } else if (split_k == 4 && accumulator_chains == 2) {
      VLLM_LAUNCH_QPN8_GATED_PAIR(4, 2, true, false);
    } else if (split_k == 8 && accumulator_chains == 1) {
      VLLM_LAUNCH_QPN8_GATED_PAIR(8, 1, true, false);
    } else if (split_k == 8 && accumulator_chains == 2) {
      VLLM_LAUNCH_QPN8_GATED_PAIR(8, 2, true, false);
    } else if (split_k == 16 && accumulator_chains == 1) {
      VLLM_LAUNCH_QPN8_GATED_PAIR(16, 1, true, false);
    } else {
      VLLM_LAUNCH_QPN8_GATED_PAIR(16, 2, true, false);
    }
  } else if (split_k == 4 && accumulator_chains == 1) {
    VLLM_LAUNCH_QPN8_GATED_PAIR(4, 1, false, false);
  } else if (split_k == 4 && accumulator_chains == 2) {
    VLLM_LAUNCH_QPN8_GATED_PAIR(4, 2, false, false);
  } else if (split_k == 8 && accumulator_chains == 1) {
    VLLM_LAUNCH_QPN8_GATED_PAIR(8, 1, false, false);
  } else if (split_k == 8 && accumulator_chains == 2) {
    VLLM_LAUNCH_QPN8_GATED_PAIR(8, 2, false, false);
  } else if (split_k == 16 && accumulator_chains == 1) {
    VLLM_LAUNCH_QPN8_GATED_PAIR(16, 1, false, false);
  } else {
    VLLM_LAUNCH_QPN8_GATED_PAIR(16, 2, false, false);
  }
#undef VLLM_LAUNCH_QPN8_GATED_PAIR
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fp8_qpn8_gated_pair_sm70_out(torch::Tensor out, torch::Tensor input,
                                  torch::Tensor codes,
                                  torch::Tensor group_scales, int64_t split_k,
                                  int64_t accumulator_chains, bool fast_decoder,
                                  bool prefetch_codes) {
  auto gemm = codes.scalar_type() == torch::kInt8
                  ? qpn8_gated_pair_sm70_out<true>
                  : qpn8_gated_pair_sm70_out<false>;
  gemm(out, input, codes, group_scales, split_k, accumulator_chains,
       fast_decoder, prefetch_codes);
}

void fp8_qpn8_block_native_sm70_out(torch::Tensor out, torch::Tensor input,
                                    torch::Tensor codes,
                                    torch::Tensor group_scales, int64_t split_k,
                                    int64_t k_unroll, bool packed_input,
                                    bool gated);

static bool try_fp8_qpn8_native_sm70_out(
    torch::Tensor out, torch::Tensor input, torch::Tensor codes,
    torch::Tensor group_scales, int64_t split_k, int64_t accumulator_chains,
    bool prefetch_codes, bool gated_silu, int64_t native_rows) {
  // Keep the M decision inside the opaque operator. AOTInductor compiles one
  // dynamic M=1..8192 range for this model, so a Python shape branch traced at
  // M=1/2 would otherwise be incorrectly reused by large-M prefill.
  if (input.size(0) <= 8) {
    if (gated_silu) {
      fp8_qpn8_gated_pair_sm70_out(out, input, codes, group_scales, split_k,
                                   accumulator_chains, true, prefetch_codes);
    } else {
      fp8_qpn8_gemm_sm70_out(out, input, codes, group_scales, split_k,
                             accumulator_chains, true, prefetch_codes);
    }
    return true;
  }

  // DFlash2 verifies eight speculative tokens per request, so B2 reaches
  // M=16. The old path reconstructed the complete channel-FP8 weight before
  // every GEMM. Enable the measured two-row-tile and two-phase kernels for
  // compatible projection geometry, independent of checkpoint identity.
  const bool qpn8_m16_enabled =
      qpn8_env_exact_one("VLLM_SM70_FP8_QPN8_M16", true);
  const bool qpn8_m32_chunked_enabled =
      qpn8_env_exact_one("VLLM_SM70_FP8_QPN8_M32_CHUNKED", true);
  const bool qpn8_m32_native_enabled =
      qpn8_env_exact_one("VLLM_SM70_FP8_QPN8_M32_NATIVE", true);
  const int64_t m = input.size(0);
  const int64_t k = input.size(1);
  const int64_t packed_n = codes.size(1);
  const bool channel_scales = group_scales.dim() == 2 &&
                              group_scales.size(0) == 1 &&
                              group_scales.size(1) == packed_n;
  const bool row_group_int8 =
      !gated_silu && group_scales.dim() == 2 && k >= 256 && k % 128 == 0 &&
      group_scales.size(0) == k / 128 && group_scales.size(1) == packed_n;
  const bool aligned_shape =
      k > 0 && split_k > 0 && k % (16 * split_k) == 0 && packed_n > 0;
  const bool dense_shape = !gated_silu && aligned_shape && packed_n % 32 == 0;
  const bool gated_shape = gated_silu && aligned_shape && packed_n % 64 == 0;
  const bool native_gated_m32 =
      gated_shape && split_k == 8 && k >= 4096 && packed_n >= 4096;
  // Channel scales keep the caller's row limit; row-group INT8 projections
  // use the M33..40 five-row-tile kernel.
  const bool native_m32 =
      qpn8_m32_native_enabled && m > 16 &&
      m <= (row_group_int8 ? 40 : native_rows) &&
      ((dense_shape && (split_k == 12 || split_k == 16)) || native_gated_m32) &&
      accumulator_chains == 2 && !prefetch_codes;
  const bool admitted_m = (qpn8_m16_enabled && m <= 16) ||
                          (qpn8_m32_chunked_enabled && m <= 32) || native_m32;
  if (admitted_m && (channel_scales || row_group_int8) &&
      split_k <= (gated_silu ? 8 : 16) && (dense_shape || gated_shape)) {
    if (native_m32) {
      static std::once_flag qpn8_m32_native_log_once;
      std::call_once(qpn8_m32_native_log_once, []() {
        std::fprintf(stderr,
                     "INFO SM70 channel-FP8 QPN8 native M=17..40 "
                     "two-phase dense/gated candidate enabled.\n");
      });
      if (gated_shape) {
        fp8_qpn8_gated_pair_sm70_out(out, input, codes, group_scales, split_k,
                                     accumulator_chains, true, prefetch_codes);
      } else {
        fp8_qpn8_gemm_sm70_out(out, input, codes, group_scales, split_k,
                               accumulator_chains, true, prefetch_codes);
      }
      return true;
    }
    static std::once_flag qpn8_m16_log_once;
    std::call_once(qpn8_m16_log_once, []() {
      std::fprintf(stderr,
                   "INFO SM70 channel-FP8 QPN8 M=9..32 batch-invariant "
                   "two-row-tile/chunked candidate enabled.\n");
    });
    // M32 reuses the accepted M16 body in contiguous row chunks. Each chunk
    // still reads the packed weight directly, avoiding the old full matrix
    // reconstruction while preserving the same reduction order.
    for (int64_t row = 0; row < m; row += 16) {
      const int64_t rows = std::min<int64_t>(16, m - row);
      auto input_chunk = input.narrow(0, row, rows);
      auto out_chunk = out.narrow(0, row, rows);
      if (gated_shape) {
        fp8_qpn8_gated_pair_sm70_out(out_chunk, input_chunk, codes,
                                     group_scales, split_k, accumulator_chains,
                                     true, prefetch_codes);
      } else {
        fp8_qpn8_gemm_sm70_out(out_chunk, input_chunk, codes, group_scales,
                               split_k, accumulator_chains, true,
                               prefetch_codes);
      }
    }
    return true;
  }
  return false;
}

void fp8_qpn8_dispatch_sm70_out(torch::Tensor out, int64_t dense_weight_ptr,
                                torch::Tensor input, torch::Tensor codes,
                                torch::Tensor group_scales, int64_t split_k,
                                int64_t accumulator_chains, bool prefetch_codes,
                                bool gated_silu) {
  if (try_fp8_qpn8_native_sm70_out(out, input, codes, group_scales, split_k,
                                   accumulator_chains, prefetch_codes,
                                   gated_silu, 32)) {
    return;
  }
  const int64_t m = input.size(0);
  const int64_t k = input.size(1);
  const int64_t packed_n = codes.size(1);
  const bool channel_scales = group_scales.dim() == 2 &&
                              group_scales.size(0) == 1 &&
                              group_scales.size(1) == packed_n;
  const bool aligned_shape =
      k > 0 && split_k > 0 && k % (16 * split_k) == 0 && packed_n > 0;
  // Reuse the family M32 chunk policy, bound at engine initialization. Block
  // scales require an explicit opt-in; unset retains their qualified prefill
  // fallback. Each row keeps the existing M<=8 reduction order. Only admit
  // configurations the small-row kernel actually implements.
  const bool block_scales =
      group_scales.dim() == 2 && !channel_scales && k > 0 && k % 128 == 0 &&
      packed_n > 0 && packed_n % (gated_silu ? 256 : 128) == 0 &&
      group_scales.size(0) == k / 128 && group_scales.size(1) == packed_n / 32;
  const bool native_block_split =
      gated_silu ? split_k == 8 : (split_k == 12 || split_k == 16);
  if (m > 16 && m <= 40 && block_scales && aligned_shape &&
      native_block_split && accumulator_chains == 2 && !prefetch_codes &&
      input.is_cuda() && input.scalar_type() == torch::kFloat16 &&
      input.is_contiguous() && codes.is_contiguous() &&
      group_scales.is_contiguous() &&
      qpn8_env_exact_one("VLLM_SM70_FP8_QPN8_M32_NATIVE", false)) {
    // Share the activation packing used by channel-FP8 M32. The block-scaled
    // two-phase kernel then reads the weight once for all live rows.
    const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
    torch::Tensor packed_holder;
    auto* packed_ptr = vllm::sm70::k16_packed_input(
        input, packed_holder, at::cuda::getCurrentCUDAStream());
    auto packed_input =
        torch::from_blob(packed_ptr, {k / 16, m, 16}, input.options());
    fp8_qpn8_block_native_sm70_out(out, packed_input, codes, group_scales,
                                   split_k, 1, true, gated_silu);
    return;
  }
  const bool small_split =
      gated_silu ? (split_k == 4 || split_k == 8 || split_k == 16)
                 : (split_k == 4 || split_k == 8 || split_k == 12 ||
                    split_k == 16 || split_k == 32);
  const bool small_chains = accumulator_chains == 1 || accumulator_chains == 2;
  const bool exact_split =
      split_k != 12 || (accumulator_chains == 2 && !prefetch_codes);
  if (m > 8 && m <= 32 && block_scales && aligned_shape && small_split &&
      small_chains && exact_split &&
      qpn8_env_exact_one("VLLM_SM70_FP8_QPN8_M32_CHUNKED", false)) {
    static std::once_flag block_chunked_log_once;
    std::call_once(block_chunked_log_once, []() {
      std::fprintf(stderr,
                   "INFO SM70 block-FP8 QPN8 M=9..32 chunked decode route "
                   "engaged by fp8_qpn8_m32_chunked=1.\n");
    });
    for (int64_t row = 0; row < m; row += 8) {
      const int64_t rows = std::min<int64_t>(8, m - row);
      auto input_chunk = input.narrow(0, row, rows);
      auto out_chunk = out.narrow(0, row, rows);
      if (gated_silu) {
        fp8_qpn8_gated_pair_sm70_out(out_chunk, input_chunk, codes,
                                     group_scales, split_k, accumulator_chains,
                                     true, prefetch_codes);
      } else {
        fp8_qpn8_gemm_sm70_out(out_chunk, input_chunk, codes, group_scales,
                               split_k, accumulator_chains, true,
                               prefetch_codes);
      }
    }
    return;
  }
  fp8_qpn8_prefill_sm70_out(out, dense_weight_ptr, input, codes, group_scales,
                            gated_silu);
}

void fp8_qpn8_draft_dispatch_sm70_out(
    torch::Tensor out, torch::Tensor input, torch::Tensor codes,
    torch::Tensor group_scales, int64_t split_k, int64_t accumulator_chains,
    bool prefetch_codes, bool gated_silu, int64_t max_native_rows) {
  const int64_t rows = input.size(0);
  if (rows > max_native_rows) {
    const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
    auto dense_weight = torch::empty(codes.sizes(), input.options());
    fp8_qpn8_prefill_sm70_out(
        out, reinterpret_cast<int64_t>(dense_weight.data_ptr()), input, codes,
        group_scales, gated_silu);
    return;
  }
  if (rows > 32 && rows <= 40 &&
      try_fp8_qpn8_native_sm70_out(out, input, codes, group_scales, split_k,
                                   accumulator_chains, prefetch_codes,
                                   gated_silu, 40)) {
    return;
  }
  for (int64_t begin = 0; begin < rows; begin += 32) {
    const int64_t count = std::min<int64_t>(32, rows - begin);
    TORCH_CHECK(try_fp8_qpn8_native_sm70_out(
                    out.narrow(0, begin, count), input.narrow(0, begin, count),
                    codes, group_scales, split_k, accumulator_chains,
                    prefetch_codes, gated_silu, 32),
                "MTP draft requires the channel-QPN8 small-row route");
  }
}

void fp8_qpn8_hc_dispatch_sm70_out(
    torch::Tensor block_out, torch::Tensor injection_out,
    torch::Tensor down_staging, torch::Tensor lora_staging,
    torch::Tensor gate_staging, torch::Tensor partials,
    int64_t dense_weight_ptr, torch::Tensor xn, torch::Tensor down_codes,
    torch::Tensor down_scales, torch::Tensor up_codes,
    torch::Tensor up_scales) {
  constexpr int64_t kHC = 4;
  constexpr int64_t kHidden = 2560;
  constexpr int64_t kHyperHidden = kHC * kHidden;
  constexpr int64_t kLora = 320;
  constexpr int64_t kDownComputeN = 352;
  constexpr int64_t kDownSplit = 32;
  const int64_t m = xn.size(0);
  const int64_t kDownN = down_codes.size(1);
  TORCH_CHECK(m >= 1 && xn.dim() == 2 && xn.size(1) == kHyperHidden,
              "fp8_qpn8_hc_dispatch_sm70_out: expected xn [M, 10240]");
  TORCH_CHECK(block_out.dim() == 2 && block_out.size(0) == m &&
                  block_out.size(1) == kHidden && injection_out.dim() == 2 &&
                  injection_out.size(0) == m && injection_out.size(1) == kHC &&
                  down_staging.dim() == 2 && down_staging.size(0) == m &&
                  down_staging.size(1) == kDownN && lora_staging.dim() == 2 &&
                  lora_staging.size(0) == m && lora_staging.size(1) == kLora &&
                  gate_staging.dim() == 2 && gate_staging.size(0) == m &&
                  gate_staging.size(1) == kHyperHidden,
              "fp8_qpn8_hc_dispatch_sm70_out: staging shape mismatch");
  TORCH_CHECK(down_codes.numel() == kHyperHidden * kDownN &&
                  down_scales.numel() == kDownN &&
                  up_codes.numel() == kLora * kHyperHidden &&
                  up_scales.numel() == kHyperHidden &&
                  partials.scalar_type() == torch::kFloat32 &&
                  kDownN >= kDownComputeN && kDownN % 32 == 0 &&
                  partials.numel() >= kDownSplit * kDownComputeN,
              "fp8_qpn8_hc_dispatch_sm70_out: weight/workspace mismatch");
  TORCH_CHECK(block_out.scalar_type() == torch::kFloat16 &&
                  injection_out.scalar_type() == torch::kFloat16 &&
                  down_staging.scalar_type() == torch::kFloat16 &&
                  lora_staging.scalar_type() == torch::kFloat16 &&
                  gate_staging.scalar_type() == torch::kFloat16 &&
                  xn.scalar_type() == torch::kFloat16,
              "fp8_qpn8_hc_dispatch_sm70_out: activation dtype mismatch");

  if (m == 1) {
    fp8_qpn8_hc_down_silu_sm70_out(lora_staging, injection_out, xn, down_codes,
                                   down_scales, partials);
    fp8_qpn8_hc_up_gate_mix_sm70_out(block_out, lora_staging, xn, up_codes,
                                     up_scales);
    return;
  }

  fp8_qpn8_dispatch_sm70_out(down_staging, dense_weight_ptr, xn, down_codes,
                             down_scales, 32, 1, false, false);
  constexpr int kThreads = 256;
  const int down_elements = static_cast<int>(m * (kLora + kHC));
  fp8_qpn8_hc_down_transform_sm70_kernel<<<
      (down_elements + kThreads - 1) / kThreads, kThreads, 0,
      at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(down_staging.data_ptr<at::Half>()),
      reinterpret_cast<half*>(lora_staging.data_ptr<at::Half>()),
      reinterpret_cast<half*>(injection_out.data_ptr<at::Half>()),
      static_cast<int>(m), static_cast<int>(kDownN));
  fp8_qpn8_dispatch_sm70_out(gate_staging, dense_weight_ptr, lora_staging,
                             up_codes, up_scales, 4, 2, false, false);
  const int block_elements = static_cast<int>(m * kHidden);
  fp8_qpn8_hc_gate_mix_sm70_kernel<<<(block_elements + kThreads - 1) / kThreads,
                                     kThreads, 0,
                                     at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(xn.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(gate_staging.data_ptr<at::Half>()),
      reinterpret_cast<half*>(block_out.data_ptr<at::Half>()),
      static_cast<int>(m));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#ifdef VLLM_QPN8_STANDALONE
  // Lets the exact same source file be compiled as an operator-race harness
  // before paying for a complete vLLM rebuild. Production builds register the
  // operator centrally in torch_bindings.cpp and do not define this macro.
  #ifdef VLLM_QPN8_STANDALONE_QWEN38_NAMESPACE
TORCH_LIBRARY_FRAGMENT(_C_qwen38, ops) {
  #else
TORCH_LIBRARY_FRAGMENT(_C, ops) {
  #endif
  ops.def("fp8_qpn8_prepare_sm70(Tensor qweight, Tensor scales) -> Tensor[]");
  ops.impl("fp8_qpn8_prepare_sm70", torch::kCUDA, &fp8_qpn8_prepare_sm70);
  ops.def(
      "fp8_qpn8_dequantize_sm70_out(Tensor(a!) out, Tensor codes, "
      "Tensor group_scales) -> ()");
  ops.impl("fp8_qpn8_dequantize_sm70_out", torch::kCUDA,
           &fp8_qpn8_dequantize_sm70_out);
  ops.def(
      "fp8_qpn8_prefill_sm70_out(Tensor(a!) out, int dense_weight_ptr, "
      "Tensor input, Tensor codes, Tensor group_scales, bool gated_silu) -> "
      "()");
  ops.impl("fp8_qpn8_prefill_sm70_out", torch::kCUDA,
           &fp8_qpn8_prefill_sm70_out);
  ops.def(
      "fp8_qpn8_dispatch_sm70_out(Tensor(a!) out, int dense_weight_ptr, "
      "Tensor input, Tensor codes, Tensor group_scales, int split_k, "
      "int accumulator_chains, bool prefetch_codes, bool gated_silu) -> ()");
  ops.impl("fp8_qpn8_dispatch_sm70_out", torch::kCUDA,
           &fp8_qpn8_dispatch_sm70_out);
  ops.def(
      "fp8_qpn8_draft_dispatch_sm70_out(Tensor(a!) out, Tensor input, "
      "Tensor codes, Tensor group_scales, int split_k, int accumulator_chains, "
      "bool prefetch_codes, bool gated_silu, int max_native_rows) -> ()");
  ops.impl("fp8_qpn8_draft_dispatch_sm70_out", torch::kCUDA,
           &fp8_qpn8_draft_dispatch_sm70_out);

  ops.def(
      "fp8_qpn8_gemm_sm70_out(Tensor(a!) out, Tensor input, Tensor codes, "
      "Tensor group_scales, int split_k, int accumulator_chains, "
      "bool fast_decoder, bool prefetch_codes) -> ()");
  ops.impl("fp8_qpn8_gemm_sm70_out", torch::kCUDA, &fp8_qpn8_gemm_sm70_out);
  ops.def(
      "fp8_qpn8_gemm_ba_split_sm70_out(Tensor(a!) qkv_out, Tensor(b!) "
      "z_out, Tensor(c!) b_out, Tensor(d!) a_out, Tensor input, Tensor codes, "
      "Tensor group_scales, Tensor ba_weight) -> ()");
  ops.impl("fp8_qpn8_gemm_ba_split_sm70_out", torch::kCUDA,
           &fp8_qpn8_gemm_ba_split_sm70_out);
  ops.def(
      "fp8_qpn8_dispatch_ba_split_sm70_out(Tensor(a!) qkv_out, Tensor(b!) "
      "z_out, Tensor(c!) b_out, Tensor(d!) a_out, Tensor(e!) qkvz_staging, "
      "Tensor(f!) ba_staging, int dense_weight_ptr, Tensor input, Tensor "
      "codes, Tensor group_scales, Tensor ba_weight) -> ()");
  ops.impl("fp8_qpn8_dispatch_ba_split_sm70_out", torch::kCUDA,
           &fp8_qpn8_dispatch_ba_split_sm70_out);
  ops.def(
      "fp8_qpn8_gated_pair_sm70_out(Tensor(a!) out, Tensor input, "
      "Tensor codes, Tensor group_scales, int split_k, "
      "int accumulator_chains, bool fast_decoder, bool prefetch_codes) -> ()");
  ops.impl("fp8_qpn8_gated_pair_sm70_out", torch::kCUDA,
           &fp8_qpn8_gated_pair_sm70_out);
  ops.def(
      "fp8_qpn8_split_cta_m1_sm70_out(Tensor(a!) out, Tensor input, "
      "Tensor codes, Tensor channel_scales, Tensor partials, int split_k, "
      "int accumulator_chains) -> ()");
  ops.impl("fp8_qpn8_split_cta_m1_sm70_out", torch::kCUDA,
           &fp8_qpn8_split_cta_m1_sm70_out);
  ops.def(
      "fp8_qpn8_hc_down_silu_sm70_out(Tensor(a!) lora, Tensor(b!) "
      "injection, Tensor input, Tensor codes, Tensor channel_scales, "
      "Tensor partials) -> ()");
  ops.impl("fp8_qpn8_hc_down_silu_sm70_out", torch::kCUDA,
           &fp8_qpn8_hc_down_silu_sm70_out);
  ops.def(
      "fp8_qpn8_hc_up_gate_mix_sm70_out(Tensor(a!) out, Tensor lora, "
      "Tensor xn, Tensor codes, Tensor channel_scales) -> ()");
  ops.impl("fp8_qpn8_hc_up_gate_mix_sm70_out", torch::kCUDA,
           &fp8_qpn8_hc_up_gate_mix_sm70_out);
  ops.def(
      "fp8_qpn8_hc_dispatch_sm70_out(Tensor(a!) block_out, Tensor(b!) "
      "injection_out, Tensor(c!) down_staging, Tensor(d!) lora_staging, "
      "Tensor(e!) gate_staging, Tensor(f!) partials, int dense_weight_ptr, "
      "Tensor xn, Tensor down_codes, Tensor down_scales, Tensor up_codes, "
      "Tensor up_scales) -> ()");
  ops.impl("fp8_qpn8_hc_dispatch_sm70_out", torch::kCUDA,
           &fp8_qpn8_hc_dispatch_sm70_out);
}
#endif
