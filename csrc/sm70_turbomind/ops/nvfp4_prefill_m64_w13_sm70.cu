// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// M64 W13 from 1Cat's SM70 NVFP4 prefill v6, adapted to the interleaved
// gate/up scales and the existing ordered W2 routing.
// Source: 1CatAI/1Cat-vLLM, 85f162568be414db04629ddd1cb879b73ed40f23.

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include "src/turbomind/kernels/attention/quantization.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/library.h>
#include <torch/types.h>

namespace {

// ============================================================================
// Common SM70 MMA, Conflict-Free Shared Memory & Fast Math Helpers
// ============================================================================

#define FN_MMA_884_RC(C, A0, A1, B0, B1)                            \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

// Algebraically conflict-free 128-bit shared memory indexing (+1 uint4 per 4
// rows): Zero bank conflicts on A stores, B stores, A MMA multicast loads, and
// B MMA loads!
__device__ __forceinline__ int smem_idx17(int row, int slot4) {
  const int swz = slot4 ^ (row & 2) ^ ((row >> 3) & 1);
  return (row >> 2) * 17 + (row & 3) * 4 + swz;
}

__device__ __forceinline__ uint4 decode_e2m1x8_u4(unsigned packed,
                                                  half2 scale) {
  constexpr unsigned sign = 0x80008000u, em = 0x0e000e00u;
  const unsigned v0 = ((packed << 12) & sign) | ((packed << 9) & em);
  const unsigned v1 = ((packed << 8) & sign) | ((packed << 5) & em);
  const unsigned v2 = ((packed << 4) & sign) | ((packed << 1) & em);
  const unsigned v3 = (packed & sign) | ((packed >> 3) & em);
  const half2 h0 = __hmul2(*reinterpret_cast<const half2*>(&v0), scale);
  const half2 h1 = __hmul2(*reinterpret_cast<const half2*>(&v1), scale);
  const half2 h2 = __hmul2(*reinterpret_cast<const half2*>(&v2), scale);
  const half2 h3 = __hmul2(*reinterpret_cast<const half2*>(&v3), scale);
  return make_uint4(*reinterpret_cast<const unsigned*>(&h0),
                    *reinterpret_cast<const unsigned*>(&h1),
                    *reinterpret_cast<const unsigned*>(&h2),
                    *reinterpret_cast<const unsigned*>(&h3));
}

__device__ __forceinline__ half nvfp4_fast_hmma_scale(uint8_t scale_code,
                                                      float gs_x256) {
  const unsigned code = scale_code;
  const unsigned short bits = static_cast<unsigned short>(
      ((code & 0x80U) << 8U) | ((code & 0x7fU) << 7U));
  const half prepared =
      __float2half_rn(__half2float(__ushort_as_half(bits)) * gs_x256);
  return __hmul(prepared, __ushort_as_half(0x7400U));
}

// ============================================================================
// Part 1: Counting-Sort MoE Permute + Weighted Scatter + Tile Scheduler
// ============================================================================

struct alignas(16) MoETileDesc {
  int32_t expert;
  int32_t start;
  int32_t count;
  int32_t pad;
};

template <int kMoEExperts>
__global__ __launch_bounds__(256) void moe_block_hist_kernel(
    const int32_t* __restrict__ topk_ids, int32_t* __restrict__ block_counts,
    int slots_per_blk, int total_slots) {
  __shared__ int32_t s_cnt[kMoEExperts];
  const int tx = threadIdx.x;
  s_cnt[tx] = 0;
  if constexpr (kMoEExperts == 512) s_cnt[tx + 256] = 0;
  __syncthreads();

  const int start = blockIdx.x * slots_per_blk;
  const int end = min(start + slots_per_blk, total_slots);
  for (int idx = start + tx; idx < end; idx += 256) {
    atomicAdd(&s_cnt[topk_ids[idx]], 1);
  }
  __syncthreads();

  int32_t* dst = block_counts + static_cast<int>(blockIdx.x) * kMoEExperts;
  dst[tx] = s_cnt[tx];
  if constexpr (kMoEExperts == 512) dst[tx + 256] = s_cnt[tx + 256];
}

// Convert block counts into local offsets and emit the W13 expert tiles.
template <int kMoEExperts>
__global__ __launch_bounds__(kMoEExperts) void moe_block_scan_schedule_kernel(
    int32_t* __restrict__ block_counts, int num_blks,
    int32_t* __restrict__ offsets, MoETileDesc* __restrict__ tiles,
    int32_t* __restrict__ num_tiles) {
  constexpr int kWarps = kMoEExperts / 32;
  __shared__ int32_t s_warp_c[kWarps];
  __shared__ int32_t s_warp_tc[kWarps];

  const int tx = threadIdx.x;
  const int lane = tx & 31;
  const int warp = tx >> 5;

  int c = 0;
  for (int b = 0; b < num_blks; ++b) {
    int32_t* row = block_counts + b * kMoEExperts;
    const int cnt = row[tx];
    row[tx] = c;
    c += cnt;
  }

  int scan_c = c;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int nc = __shfl_up_sync(0xffffffffu, scan_c, d);
    if (lane >= d) scan_c += nc;
  }
  if (lane == 31) s_warp_c[warp] = scan_c;
  __syncthreads();
  if (warp == 0) {
    int wc = (lane < kWarps) ? s_warp_c[lane] : 0;
#pragma unroll
    for (int d = 1; d < kWarps; d <<= 1) {
      const int nc = __shfl_up_sync(0xffffffffu, wc, d);
      if (lane >= d) wc += nc;
    }
    if (lane < kWarps) s_warp_c[lane] = wc;
  }
  __syncthreads();

  const int excl_c = ((warp > 0) ? s_warp_c[warp - 1] : 0) + scan_c - c;
  offsets[tx] = excl_c;
  if (tx == kMoEExperts - 1) {
    offsets[kMoEExperts] = excl_c + c;
  }

  constexpr int cta_m = 64;
  const int tc = (c + cta_m - 1) / cta_m;
  int scan_tc = tc;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int ntc = __shfl_up_sync(0xffffffffu, scan_tc, d);
    if (lane >= d) scan_tc += ntc;
  }
  if (lane == 31) s_warp_tc[warp] = scan_tc;
  __syncthreads();
  if (warp == 0) {
    int wtc = (lane < kWarps) ? s_warp_tc[lane] : 0;
#pragma unroll
    for (int d = 1; d < kWarps; d <<= 1) {
      const int ntc = __shfl_up_sync(0xffffffffu, wtc, d);
      if (lane >= d) wtc += ntc;
    }
    if (lane < kWarps) s_warp_tc[lane] = wtc;
  }
  __syncthreads();

  const int excl_tc = ((warp > 0) ? s_warp_tc[warp - 1] : 0) + scan_tc - tc;
  if (tx == kMoEExperts - 1) *num_tiles = excl_tc + tc;
  for (int tile = 0; tile < tc; ++tile) {
    const int remaining = c - tile * cta_m;
    tiles[excl_tc + tile] =
        MoETileDesc{tx, excl_c + tile * cta_m, min(remaining, cta_m), 0};
  }
}

template <int kMoEExperts, int kMoETopK>
__global__ __launch_bounds__(256) void moe_block_scatter_kernel(
    const int32_t* __restrict__ topk_ids, const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ block_counts,
    int32_t* __restrict__ sorted_token_idx, int32_t* __restrict__ inverse,
    int slots_per_blk, int total_slots) {
  __shared__ int32_t s_cnt[kMoEExperts];
  __shared__ int32_t s_base[kMoEExperts];
  const int tx = threadIdx.x;
  const int32_t* blk_row =
      block_counts + static_cast<int>(blockIdx.x) * kMoEExperts;
  s_cnt[tx] = 0;
  s_base[tx] = offsets[tx] + blk_row[tx];
  if constexpr (kMoEExperts == 512) {
    s_cnt[tx + 256] = 0;
    s_base[tx + 256] = offsets[tx + 256] + blk_row[tx + 256];
  }
  __syncthreads();

  const int start = blockIdx.x * slots_per_blk;
  const int end = min(start + slots_per_blk, total_slots);
  for (int idx = start + tx; idx < end; idx += 256) {
    const int expert = topk_ids[idx];
    const int dst = s_base[expert] + atomicAdd(&s_cnt[expert], 1);
    sorted_token_idx[dst] = idx / kMoETopK;
    inverse[idx] = dst;
  }
}

#define FN_SWIGLU_ELEM_OUT(G_VAL, U_VAL, R_IDX, C_IDX)           \
  do {                                                           \
    const half gate_h = __float2half_rn(G_VAL);                  \
    const half up_h = __float2half_rn(U_VAL);                    \
    const float gf = __half2float(gate_h);                       \
    const half act_h = __float2half_rn(gf / (1.0f + expf(-gf))); \
    smem.s_out[R_IDX][C_IDX] = __hmul(act_h, up_h);              \
  } while (0)
#define FN_STAGE_SWIGLU_8_LIT(ACC, ROW_BASE, WN)                       \
  do {                                                                 \
    if ((ROW_BASE) < m_count) {                                        \
      const int r_b = (ROW_BASE) + (lane & 1) + ((lane & 16) ? 4 : 0); \
      const int c_b = (WN) * 16 + quad * 4 + ((lane >> 1) & 1);        \
      FN_SWIGLU_ELEM_OUT((ACC)[0], (ACC)[1], r_b, c_b);                \
      FN_SWIGLU_ELEM_OUT((ACC)[2], (ACC)[3], r_b + 2, c_b);            \
      FN_SWIGLU_ELEM_OUT((ACC)[4], (ACC)[5], r_b, c_b + 2);            \
      FN_SWIGLU_ELEM_OUT((ACC)[6], (ACC)[7], r_b + 2, c_b + 2);        \
    }                                                                  \
  } while (0)
template <typename Scale>
__device__ __forceinline__ uint4 decode_w13(unsigned packed, Scale scale,
                                            float global_x256) {
  if constexpr (std::is_same_v<Scale, uint8_t>) {
    const half scaled = nvfp4_fast_hmma_scale(scale, global_x256);
    return decode_e2m1x8_u4(packed, __halves2half2(scaled, scaled));
  } else {
    // Match TurboMind: decode E2M1 before applying the prepared FP16 scale.
    // This avoids rescaling the FP16 scale by 4096.
    using Packed = turbomind::Array<turbomind::fp4_e2m1_t, 8>;
    alignas(16) auto values =
        turbomind::ConvertKvCache<turbomind::fp4_e2m1_t, half>::convert(
            reinterpret_cast<const Packed&>(packed));
    const half2 scale2 = __halves2half2(scale, scale);
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      half2& v = reinterpret_cast<half2&>(values[i]);
      v = __hmul2(v, scale2);
    }
    return reinterpret_cast<const uint4&>(values);
  }
}

template <int kRawN>
struct W13M64Shared {
  union {
    struct {
      uint4 s_A[2][32 * 17];
      uint4 s_B[2][(kRawN / 4) * 17];
    } mainloop;
    half s_out[64][kRawN / 2 + 8];
  };
  int32_t s_tok[64];
};

template <int kHidden, int kRawN, typename Scale>
__global__ __launch_bounds__(kRawN * 2, 1) void fn_nvfp4_w13_m64_kernel(
    const half* __restrict__ x, const uint32_t* __restrict__ weights,
    const Scale* __restrict__ scales, const float* __restrict__ global_scales,
    const int32_t* __restrict__ sorted_token_idx,
    const MoETileDesc* __restrict__ tiles,
    const int32_t* __restrict__ num_tiles_ptr, half* __restrict__ out) {
  const int tile_id = blockIdx.x;
  if (tile_id >= *num_tiles_ptr) return;

  const MoETileDesc desc = tiles[tile_id];
  const int expert = desc.expert;
  const int m_start = desc.start;
  const int m_count = desc.count;

  constexpr int kInter = kRawN / 2;
  constexpr int kWarpN = kRawN / 32;
  constexpr int kThreads = kRawN * 2;
  constexpr int kStepK = 32;
  constexpr int kNumStages = kHidden / kStepK;
  static_assert(kHidden % 64 == 0 && kRawN % 32 == 0 && kThreads >= 512);

  extern __shared__ __align__(16) unsigned char w13_shared[];
  auto& smem = *reinterpret_cast<W13M64Shared<kRawN>*>(w13_shared);
  int32_t* s_tok = smem.s_tok;

  const int tx = threadIdx.x;
  const int lane = tx & 31;
  const int warp = tx >> 5;
  const int warp_m = warp / kWarpN;  // 32 rows per warp
  const int warp_n = warp % kWarpN;  // 32 raw columns per warp

  if (tx < 64) {
    smem.s_tok[tx] = (tx < m_count) ? sorted_token_idx[m_start + tx] : -1;
  }
  __syncthreads();

  // All 512 threads (16 warps!) gather a full 128-byte cache line (64 halves =
  // 8 uint4s) per row of x ONCE every 2 stages (512+ HMMA cycles of HBM latency
  // hiding)!
  const int a_r0 = tx >> 3;      // 0..63 for tx < 512
  const int a_c8 = tx & 7;       // 0..7 -> 64 halves (128 bytes)!
  const int a_half = a_c8 >> 2;  // 0 for cols 0..31, 1 for cols 32..63
  const int a_s0 = a_c8 & 3;     // 0..3 within 32-half stage
  const int a_smem_idx = (tx < 512) ? smem_idx17(a_half * 64 + a_r0, a_s0) : 0;
  const half* x_ptr0 = nullptr;
  if (tx < 512) {
    const int tok0 = s_tok[a_r0];
    if (tok0 >= 0) {
      x_ptr0 = x + static_cast<size_t>(tok0) * kHidden + a_c8 * 8;
    }
  }

  const int sub_b = warp_m;  // 0..1
  const int col_b = warp_n * 32 + lane;
  const int b_store_idx0 = smem_idx17(col_b, sub_b * 2);
  const int b_store_idx1 = smem_idx17(col_b, sub_b * 2 + 1);

  const uint32_t* exp_w =
      weights + static_cast<size_t>(expert) * kHidden * (kRawN / 8);
  const Scale* exp_sc =
      scales + static_cast<size_t>(expert) * (kHidden / 16) * kRawN;
  // TurboMind's packed W13 alternates gate and up columns.
  float gs_b_x256 = 0.0f;
  if constexpr (std::is_same_v<Scale, uint8_t>) {
    gs_b_x256 =
        __ldg(global_scales + static_cast<size_t>(expert) * 2 + (col_b & 1)) *
        256.0f;
  }

  {
    const uint4 av0 = x_ptr0 ? __ldg(reinterpret_cast<const uint4*>(x_ptr0))
                             : make_uint4(0, 0, 0, 0);
    const int g = sub_b;
    const size_t w_off =
        (static_cast<size_t>(warp_n) * (kHidden / 8) + g * 2) * 32 + lane;
    const size_t s_idx = (static_cast<size_t>(g) * kWarpN + warp_n) * 32 + lane;
    const uint32_t w0 = __ldg(exp_w + w_off);
    const uint32_t w1 = __ldg(exp_w + w_off + 32);
    const Scale sc = __ldg(exp_sc + s_idx);

    if (tx < 512) {
      smem.mainloop.s_A[0][a_smem_idx] = av0;
    }
    smem.mainloop.s_B[0][b_store_idx0] = decode_w13(w0, sc, gs_b_x256);
    smem.mainloop.s_B[0][b_store_idx1] = decode_w13(w1, sc, gs_b_x256);
  }
  __syncthreads();

  const int mma_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int b_col = warp_n * 32 + quad * 8 + mma_row;
  const int m_base = warp_m * 32;
  const int r0 = m_base + mma_row;

  float acc0[8] = {};
  float acc1[8] = {};
  float acc2[8] = {};
  float acc3[8] = {};

#pragma unroll 2
  for (int pair_st = 0; pair_st < (kNumStages / 2); ++pair_st) {
    const int cur_a = pair_st & 1;
    const int nxt_a = cur_a ^ 1;

    uint4 av_next = make_uint4(0, 0, 0, 0);
    if (pair_st + 1 < (kNumStages / 2) && x_ptr0) {
      av_next =
          __ldg(reinterpret_cast<const uint4*>(x_ptr0 + (pair_st + 1) * 64));
    }

#pragma unroll
    for (int sub_st = 0; sub_st < 2; ++sub_st) {
      const int st = pair_st * 2 + sub_st;
      const int cur_b = sub_st;
      const int nxt_b = sub_st ^ 1;
      const int a_row_off = sub_st * 64;

      uint32_t w0 = 0, w1 = 0;
      Scale sc{};
      if (st + 1 < kNumStages) {
        const int g = (st + 1) * 2 + sub_b;
        const size_t w_off =
            (static_cast<size_t>(warp_n) * (kHidden / 8) + g * 2) * 32 + lane;
        const size_t s_idx =
            (static_cast<size_t>(g) * kWarpN + warp_n) * 32 + lane;
        w0 = __ldg(exp_w + w_off);
        w1 = __ldg(exp_w + w_off + 32);
        sc = __ldg(exp_sc + s_idx);
      }

      if (m_base < m_count) {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int sl0 = sub * 2;
          const int sl1 = sub * 2 + 1;
          const uint4 b0 = smem.mainloop.s_B[cur_b][smem_idx17(b_col, sl0)];
          const uint4 b1 = smem.mainloop.s_B[cur_b][smem_idx17(b_col, sl1)];
          uint4 a_lo =
              smem.mainloop.s_A[cur_a][smem_idx17(a_row_off + r0, sl0)];
          uint4 a_hi =
              smem.mainloop.s_A[cur_a][smem_idx17(a_row_off + r0, sl1)];
          FN_MMA_884_RC(acc0, a_lo.x, a_lo.y, b0.x, b0.y);
          FN_MMA_884_RC(acc0, a_lo.z, a_lo.w, b0.z, b0.w);
          FN_MMA_884_RC(acc0, a_hi.x, a_hi.y, b1.x, b1.y);
          FN_MMA_884_RC(acc0, a_hi.z, a_hi.w, b1.z, b1.w);
          a_lo = smem.mainloop.s_A[cur_a][smem_idx17(a_row_off + r0 + 8, sl0)];
          a_hi = smem.mainloop.s_A[cur_a][smem_idx17(a_row_off + r0 + 8, sl1)];
          FN_MMA_884_RC(acc1, a_lo.x, a_lo.y, b0.x, b0.y);
          FN_MMA_884_RC(acc1, a_lo.z, a_lo.w, b0.z, b0.w);
          FN_MMA_884_RC(acc1, a_hi.x, a_hi.y, b1.x, b1.y);
          FN_MMA_884_RC(acc1, a_hi.z, a_hi.w, b1.z, b1.w);
          a_lo = smem.mainloop.s_A[cur_a][smem_idx17(a_row_off + r0 + 16, sl0)];
          a_hi = smem.mainloop.s_A[cur_a][smem_idx17(a_row_off + r0 + 16, sl1)];
          FN_MMA_884_RC(acc2, a_lo.x, a_lo.y, b0.x, b0.y);
          FN_MMA_884_RC(acc2, a_lo.z, a_lo.w, b0.z, b0.w);
          FN_MMA_884_RC(acc2, a_hi.x, a_hi.y, b1.x, b1.y);
          FN_MMA_884_RC(acc2, a_hi.z, a_hi.w, b1.z, b1.w);
          a_lo = smem.mainloop.s_A[cur_a][smem_idx17(a_row_off + r0 + 24, sl0)];
          a_hi = smem.mainloop.s_A[cur_a][smem_idx17(a_row_off + r0 + 24, sl1)];
          FN_MMA_884_RC(acc3, a_lo.x, a_lo.y, b0.x, b0.y);
          FN_MMA_884_RC(acc3, a_lo.z, a_lo.w, b0.z, b0.w);
          FN_MMA_884_RC(acc3, a_hi.x, a_hi.y, b1.x, b1.y);
          FN_MMA_884_RC(acc3, a_hi.z, a_hi.w, b1.z, b1.w);
        }
      }

      if (sub_st == 1 && pair_st + 1 < (kNumStages / 2) && tx < 512) {
        smem.mainloop.s_A[nxt_a][a_smem_idx] = av_next;
      }
      if (st + 1 < kNumStages) {
        smem.mainloop.s_B[nxt_b][b_store_idx0] = decode_w13(w0, sc, gs_b_x256);
        smem.mainloop.s_B[nxt_b][b_store_idx1] = decode_w13(w1, sc, gs_b_x256);
      }
      __syncthreads();
    }
  }

  FN_STAGE_SWIGLU_8_LIT(acc0, m_base + 0, warp_n);
  FN_STAGE_SWIGLU_8_LIT(acc1, m_base + 8, warp_n);
  FN_STAGE_SWIGLU_8_LIT(acc2, m_base + 16, warp_n);
  FN_STAGE_SWIGLU_8_LIT(acc3, m_base + 24, warp_n);
  __syncthreads();

#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int vec_id = tx + i * kThreads;
    const int out_r = vec_id / (kInter / 8);
    const int out_c8 = (vec_id % (kInter / 8)) * 8;
    if (out_r < m_count) {
      *reinterpret_cast<uint4*>(
          out + static_cast<size_t>(m_start + out_r) * kInter + out_c8) =
          *reinterpret_cast<const uint4*>(&smem.s_out[out_r][out_c8]);
    }
  }
}

template <int kMoEExperts, int kMoETopK, int kHidden, int kRawN, typename Scale>
void launch_w13_prefill(torch::Tensor intermediate, torch::Tensor offsets,
                        torch::Tensor inverse, torch::Tensor sorted_tokens,
                        const torch::Tensor& x, const torch::Tensor& ids,
                        const torch::Tensor& weight,
                        const torch::Tensor& scales,
                        const torch::Tensor& globals) {
  const c10::cuda::CUDAGuard guard(x.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int rows = x.size(0);
  const int slots = rows * kMoETopK;
  const int rows_per_block = std::max(256, ((rows + 63) / 64 + 31) & ~31);
  const int blocks = (rows + rows_per_block - 1) / rows_per_block;
  const int slots_per_block = rows_per_block * kMoETopK;
  const int max_tiles = (slots + 63) / 64 + kMoEExperts;
  auto counts = torch::empty({blocks, kMoEExperts}, ids.options());
  auto tiles = torch::empty({max_tiles, 4}, ids.options());
  auto num_tiles = torch::empty({1}, ids.options());
  auto* schedule = reinterpret_cast<MoETileDesc*>(tiles.data_ptr());
  constexpr int smem = sizeof(W13M64Shared<kRawN>);
  static_assert(smem <= 96 * 1024);
  static thread_local int configured_device = -1;
  if (configured_device != x.get_device()) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        fn_nvfp4_w13_m64_kernel<kHidden, kRawN, Scale>,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        fn_nvfp4_w13_m64_kernel<kHidden, kRawN, Scale>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    configured_device = x.get_device();
  }
  moe_block_hist_kernel<kMoEExperts><<<blocks, 256, 0, stream>>>(
      ids.data_ptr<int32_t>(), counts.data_ptr<int32_t>(), slots_per_block,
      slots);
  moe_block_scan_schedule_kernel<kMoEExperts><<<1, kMoEExperts, 0, stream>>>(
      counts.data_ptr<int32_t>(), blocks, offsets.data_ptr<int32_t>(), schedule,
      num_tiles.data_ptr<int32_t>());
  moe_block_scatter_kernel<kMoEExperts, kMoETopK><<<blocks, 256, 0, stream>>>(
      ids.data_ptr<int32_t>(), offsets.data_ptr<int32_t>(),
      counts.data_ptr<int32_t>(), sorted_tokens.data_ptr<int32_t>(),
      inverse.data_ptr<int32_t>(), slots_per_block, slots);
  fn_nvfp4_w13_m64_kernel<kHidden, kRawN, Scale>
      <<<max_tiles, kRawN * 2, smem, stream>>>(
          reinterpret_cast<const half*>(x.data_ptr()),
          reinterpret_cast<const uint32_t*>(weight.data_ptr()),
          reinterpret_cast<const Scale*>(scales.data_ptr()),
          std::is_same_v<Scale, uint8_t> ? globals.data_ptr<float>() : nullptr,
          sorted_tokens.data_ptr<int32_t>(), schedule,
          num_tiles.data_ptr<int32_t>(),
          reinterpret_cast<half*>(intermediate.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void w13_prefill(torch::Tensor intermediate, torch::Tensor offsets,
                 torch::Tensor inverse, torch::Tensor sorted_tokens,
                 const torch::Tensor& x, const torch::Tensor& ids,
                 const torch::Tensor& weight, const torch::Tensor& scales,
                 const torch::Tensor& globals) {
  if (x.size(1) == 2048) {
    launch_w13_prefill<256, 8, 2048, 256, half>(intermediate, offsets, inverse,
                                                sorted_tokens, x, ids, weight,
                                                scales, globals);
  } else {
    launch_w13_prefill<512, 10, 2560, 320, uint8_t>(
        intermediate, offsets, inverse, sorted_tokens, x, ids, weight, scales,
        globals);
  }
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(_C, m) {
  m.def(
      "nvfp4_prefill_m64_w13_sm70_out(Tensor(a!) intermediate, Tensor(b!) "
      "offsets, "
      "Tensor(c!) inverse, Tensor(d!) sorted_tokens, Tensor x, Tensor ids, "
      "Tensor weight, Tensor scales, Tensor globals) -> ()");
}

TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("nvfp4_prefill_m64_w13_sm70_out", &w13_prefill);
}
