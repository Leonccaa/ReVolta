// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// M64 expert prefill from 1Cat's SM70 NVFP4 prefill v6, adapted to the
// interleaved gate/up scales and the prepared FP16 scale banks. Source:
// 1CatAI/1Cat-vLLM, 85f162568be414db04629ddd1cb879b73ed40f23.

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include "skinny_moe_qpn_sm70.cuh"
#include "src/turbomind/kernels/attention/quantization.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/library.h>
#include <torch/types.h>

namespace {

using vllm::sm70_skinny::decode_scale;
using vllm::sm70_skinny::SCALE_MXFP4_E8M0_32;
using vllm::sm70_skinny::SCALE_NVFP4_FP8_16;

using vllm::sm70_skinny::decode_scale;
using vllm::sm70_skinny::SCALE_MXFP4_E8M0_32;
using vllm::sm70_skinny::SCALE_NVFP4_FP8_16;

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

template <int kMoEExperts>
__device__ __forceinline__ void moe_schedule_m64_tiles(int count, int start,
                                                       MoETileDesc* tiles,
                                                       int32_t* num_tiles,
                                                       int32_t* s_warp_tc) {
  constexpr int kWarps = kMoEExperts / 32;
  const int tx = threadIdx.x;
  const int lane = tx & 31;
  const int warp = tx >> 5;
  constexpr int cta_m = 64;
  const int tc = (count + cta_m - 1) / cta_m;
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
    const int remaining = count - tile * cta_m;
    tiles[excl_tc + tile] =
        MoETileDesc{tx, start + tile * cta_m, min(remaining, cta_m), 0};
  }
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

  moe_schedule_m64_tiles<kMoEExperts>(c, excl_c, tiles, num_tiles, s_warp_tc);
}

template <int kMoEExperts>
__global__ __launch_bounds__(kMoEExperts) void moe_offsets_schedule_m64_kernel(
    const int32_t* offsets, MoETileDesc* tiles, int32_t* num_tiles) {
  __shared__ int32_t s_warp_tc[kMoEExperts / 32];
  const int expert = threadIdx.x;
  const int start = offsets[expert];
  moe_schedule_m64_tiles<kMoEExperts>(offsets[expert + 1] - start, start, tiles,
                                      num_tiles, s_warp_tc);
}

template <int kMoEExperts, int kMoETopK, bool kStoreSlots>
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
    sorted_token_idx[dst] = kStoreSlots ? idx : idx / kMoETopK;
    if constexpr (!kStoreSlots) inverse[idx] = dst;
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
// Invert qpn_prepack's lane permutation. The code words already decode in
// adjacent-K order through decode_e2m1x8_u4.
template <int kK, int kScaleMode>
__device__ __forceinline__ void load_skinny_b(const uint32_t* weights,
                                              const uint8_t* scales, int col,
                                              int group, uint32_t& w0,
                                              uint32_t& w1, uint8_t& scale) {
  constexpr int kGroups = kK / 16;
  constexpr int kScaleShift = kScaleMode == SCALE_MXFP4_E8M0_32 ? 1 : 0;
  const int tile = col / 32;
  const int lane = ((col & 24) >> 1) | ((col & 4) << 2) | (col & 3);
  const uint2 packed = __ldg(reinterpret_cast<const uint2*>(weights) +
                             (tile * kGroups + group) * 32 + lane);
  w0 = packed.x;
  w1 = packed.y;
  scale = __ldg(scales + ((tile * kGroups + group) >> kScaleShift) * 32 + lane);
}

template <typename Scale, int kSkinnyScaleMode>
__device__ __forceinline__ uint4 decode_w13(unsigned packed, Scale scale,
                                            float global_x256,
                                            half2 skinny_global) {
  if constexpr (kSkinnyScaleMode >= 0) {
    return decode_e2m1x8_u4(
        packed, __hmul2(decode_scale<kSkinnyScaleMode>(scale), skinny_global));
  } else if constexpr (std::is_same_v<Scale, uint8_t>) {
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

template <int kHidden, int kRawN, typename Scale, int kTokenDivisor,
          int kSkinnyScaleMode = -1>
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
    smem.s_tok[tx] =
        (tx < m_count) ? sorted_token_idx[m_start + tx] / kTokenDivisor : -1;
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
  constexpr int kScaleGroup = kSkinnyScaleMode == SCALE_MXFP4_E8M0_32 ? 32 : 16;
  const Scale* exp_sc =
      scales + static_cast<size_t>(expert) * (kHidden / kScaleGroup) * kRawN;
  float gs_b_x256 = 0.0f;
  half2 skinny_global{};
  if constexpr (kSkinnyScaleMode >= 0) {
    skinny_global = __float2half2_rn(__ldg(global_scales + expert) * 16384.f);
  } else if constexpr (std::is_same_v<Scale, uint8_t>) {
    gs_b_x256 =
        __ldg(global_scales + static_cast<size_t>(expert) * 2 + (col_b & 1)) *
        256.0f;
  }
  auto load_b = [&](int g, uint32_t& w0, uint32_t& w1, Scale& sc) {
    if constexpr (kSkinnyScaleMode >= 0) {
      // Keep the interleaved M64 SwiGLU accumulator layout while fetching
      // gate and up from separate halves of the Skinny weight bank.
      const int skinny_col = col_b / 2 + (col_b & 1) * kInter;
      load_skinny_b<kHidden, kSkinnyScaleMode>(exp_w, exp_sc, skinny_col, g, w0,
                                               w1, sc);
    } else {
      const size_t w_off =
          (static_cast<size_t>(warp_n) * (kHidden / 8) + g * 2) * 32 + lane;
      const size_t s_idx =
          (static_cast<size_t>(g) * kWarpN + warp_n) * 32 + lane;
      w0 = __ldg(exp_w + w_off);
      w1 = __ldg(exp_w + w_off + 32);
      sc = __ldg(exp_sc + s_idx);
    }
  };
  auto decode_b = [&](uint32_t packed, Scale sc) {
    return decode_w13<Scale, kSkinnyScaleMode>(packed, sc, gs_b_x256,
                                               skinny_global);
  };

  {
    const uint4 av0 = x_ptr0 ? __ldg(reinterpret_cast<const uint4*>(x_ptr0))
                             : make_uint4(0, 0, 0, 0);
    uint32_t w0, w1;
    Scale sc;
    load_b(sub_b, w0, w1, sc);

    if (tx < 512) {
      smem.mainloop.s_A[0][a_smem_idx] = av0;
    }
    smem.mainloop.s_B[0][b_store_idx0] = decode_b(w0, sc);
    smem.mainloop.s_B[0][b_store_idx1] = decode_b(w1, sc);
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
        load_b((st + 1) * 2 + sub_b, w0, w1, sc);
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
        smem.mainloop.s_B[nxt_b][b_store_idx0] = decode_b(w0, sc);
        smem.mainloop.s_B[nxt_b][b_store_idx1] = decode_b(w1, sc);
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

// The 1Cat-vLLM M64/N128 W2 kernel with FP16 prepared scales for Qwen4.
// Retain FP32 route accumulation and the FP16 boundary after the expert GEMM.
template <typename Quant, typename Word, int kGroup, int kSkinnyScaleMode = -1>
__global__ __launch_bounds__(256, 2) void fn_moe_w2_m64_n128_atomic_kernel(
    const half* __restrict__ inter, const Word* __restrict__ weights,
    const void* __restrict__ scales, const int32_t* __restrict__ sorted_slots,
    const float* __restrict__ topk_weights,
    const MoETileDesc* __restrict__ tiles,
    const int32_t* __restrict__ num_tiles_ptr,
    float* __restrict__ accum_f32,  // [16, M, 128]
    int M, const float* __restrict__ globals) {
  const int tile_id = blockIdx.x;
  if (tile_id >= *num_tiles_ptr) return;

  const MoETileDesc desc = tiles[tile_id];
  const int expert = desc.expert;
  const int m_start = desc.start;
  const int m_count = desc.count;
  const int n_blk = blockIdx.y;

  constexpr int kInter = 128;
  constexpr int kHidden = 2048;
  constexpr int kNumStages = kInter / 32;
  constexpr int kTopK = 8;
  static_assert(kInter % kGroup == 0 && (kGroup == 16 || kGroup == 128));
  using Packed = turbomind::Array<Quant, 8>;
  static_assert(sizeof(Packed) == sizeof(Word));
  using Scale = std::conditional_t<(kSkinnyScaleMode >= 0), uint8_t, half>;
  half2 skinny_global{};
  if constexpr (kSkinnyScaleMode >= 0) {
    skinny_global = __float2half2_rn(__ldg(globals + expert) * 16384.0f);
  }
  auto decode = [&](const Word& packed, Scale scale) {
    if constexpr (kSkinnyScaleMode >= 0) {
      return decode_e2m1x8_u4(
          packed,
          __hmul2(decode_scale<kSkinnyScaleMode>(scale), skinny_global));
    } else {
      alignas(16) auto values = turbomind::ConvertKvCache<Quant, half>::convert(
          reinterpret_cast<const Packed&>(packed));
      const half2 scale2 = __halves2half2(scale, scale);
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        auto& value = reinterpret_cast<half2&>(values[i]);
        value = __hmul2(value, scale2);
      }
      return reinterpret_cast<const uint4&>(values);
    }
  };

  union SharedW2M64N128 {
    struct {
      uint4 s_A[kNumStages][16 * 17];
      uint4 s_B[2][32 * 17];
    } mainloop;
    float s_out[64][132];
  };
  __shared__ __align__(16) SharedW2M64N128 smem;
  __shared__ int32_t s_tok[64];
  __shared__ float s_wt[64];

  const int tx = threadIdx.x;    // 0..255
  const int lane = tx & 31;      // 0..31
  const int warp = tx >> 5;      // 0..7
  const int warp_m = warp >> 2;  // 0..1 -> 32 rows each
  const int warp_n = warp & 3;   // 0..3 -> 32 cols each = 128 cols

  if (tx < 64) {
    const int slot = tx < m_count ? sorted_slots[m_start + tx] : -1;
    s_tok[tx] = slot < 0 ? -1 : slot / kTopK;
    s_wt[tx] = slot < 0 ? 0.0f : topk_weights[slot];
  }

  uint4 av_pre[kNumStages];
#pragma unroll
  for (int i = 0; i < kNumStages; ++i) {
    const int vec_id = tx + i * 256;
    const int r = vec_id / (kInter / 8);
    const int c_vec = vec_id % (kInter / 8);
    av_pre[i] = (r < m_count)
                    ? __ldg(reinterpret_cast<const uint4*>(
                          inter + static_cast<size_t>(m_start + r) * kInter +
                          c_vec * 8))
                    : make_uint4(0, 0, 0, 0);
  }

  const int sub_b = tx >> 7;
  const int col128_b = tx & 127;
  const int wn_b = col128_b >> 5;
  const int c32_b = col128_b & 31;
  const int t32_b = n_blk * 4 + wn_b;
  const int b_store_idx0 = smem_idx17(col128_b, sub_b * 2);
  const int b_store_idx1 = smem_idx17(col128_b, sub_b * 2 + 1);

  const Word* exp_w =
      weights + static_cast<size_t>(expert) * kInter * (kHidden / 8);
  constexpr int kScaleGroup =
      kSkinnyScaleMode == SCALE_MXFP4_E8M0_32 ? 32 : kGroup;
  const Scale* exp_sc =
      static_cast<const Scale*>(scales) +
      static_cast<size_t>(expert) * (kInter / kScaleGroup) * kHidden;
  auto load_b = [&](int g, Word& w0, Word& w1, Scale& sc) {
    if constexpr (kSkinnyScaleMode >= 0) {
      load_skinny_b<kInter, kSkinnyScaleMode>(exp_w, exp_sc, t32_b * 32 + c32_b,
                                              g, w0, w1, sc);
    } else {
      const size_t w_off =
          (static_cast<size_t>(t32_b) * (kInter / 8) + g * 2) * 32 + c32_b;
      const size_t s_off =
          static_cast<size_t>(g * 16 / kGroup) * kHidden + t32_b * 32 + c32_b;
      w0 = __ldg(exp_w + w_off);
      w1 = __ldg(exp_w + w_off + 32);
      sc = __ldg(exp_sc + s_off);
    }
  };

  {
    Word w0, w1;
    Scale sc;
    load_b(sub_b, w0, w1, sc);
#pragma unroll
    for (int i = 0; i < kNumStages; ++i) {
      const int vec_id = tx + i * 256;
      const int r = vec_id / (kInter / 8);
      const int c_vec = vec_id % (kInter / 8);
      smem.mainloop.s_A[c_vec >> 2][smem_idx17(r, c_vec & 3)] = av_pre[i];
    }
    smem.mainloop.s_B[0][b_store_idx0] = decode(w0, sc);
    smem.mainloop.s_B[0][b_store_idx1] = decode(w1, sc);
  }
  __syncthreads();

  const int mma_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int b_col128 = warp_n * 32 + quad * 8 + mma_row;
  const int m_base = warp_m * 32;
  const int r0 = m_base + mma_row;
  const int r1 = m_base + 8 + mma_row;
  const int r2 = m_base + 16 + mma_row;
  const int r3 = m_base + 24 + mma_row;

  float acc0[8] = {};
  float acc1[8] = {};
  float acc2[8] = {};
  float acc3[8] = {};

#pragma unroll
  for (int st = 0; st < kNumStages; ++st) {
    const int cur = st & 1;
    const int nxt = cur ^ 1;
    Word w0{}, w1{};
    Scale sc{};
    if (st + 1 < kNumStages) {
      load_b((st + 1) * 2 + sub_b, w0, w1, sc);
    }

    if (m_base < m_count) {
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int sl0 = sub * 2;
        const int sl1 = sub * 2 + 1;
        const uint4 b0 = smem.mainloop.s_B[cur][smem_idx17(b_col128, sl0)];
        const uint4 b1 = smem.mainloop.s_B[cur][smem_idx17(b_col128, sl1)];
        uint4 a_lo = smem.mainloop.s_A[st][smem_idx17(r0, sl0)];
        uint4 a_hi = smem.mainloop.s_A[st][smem_idx17(r0, sl1)];
        uint4 an_lo = smem.mainloop.s_A[st][smem_idx17(r1, sl0)];
        uint4 an_hi = smem.mainloop.s_A[st][smem_idx17(r1, sl1)];
        FN_MMA_884_RC(acc0, a_lo.x, a_lo.y, b0.x, b0.y);
        FN_MMA_884_RC(acc0, a_lo.z, a_lo.w, b0.z, b0.w);
        FN_MMA_884_RC(acc0, a_hi.x, a_hi.y, b1.x, b1.y);
        FN_MMA_884_RC(acc0, a_hi.z, a_hi.w, b1.z, b1.w);
        a_lo = smem.mainloop.s_A[st][smem_idx17(r2, sl0)];
        a_hi = smem.mainloop.s_A[st][smem_idx17(r2, sl1)];
        FN_MMA_884_RC(acc1, an_lo.x, an_lo.y, b0.x, b0.y);
        FN_MMA_884_RC(acc1, an_lo.z, an_lo.w, b0.z, b0.w);
        FN_MMA_884_RC(acc1, an_hi.x, an_hi.y, b1.x, b1.y);
        FN_MMA_884_RC(acc1, an_hi.z, an_hi.w, b1.z, b1.w);
        an_lo = smem.mainloop.s_A[st][smem_idx17(r3, sl0)];
        an_hi = smem.mainloop.s_A[st][smem_idx17(r3, sl1)];
        FN_MMA_884_RC(acc2, a_lo.x, a_lo.y, b0.x, b0.y);
        FN_MMA_884_RC(acc2, a_lo.z, a_lo.w, b0.z, b0.w);
        FN_MMA_884_RC(acc2, a_hi.x, a_hi.y, b1.x, b1.y);
        FN_MMA_884_RC(acc2, a_hi.z, a_hi.w, b1.z, b1.w);
        FN_MMA_884_RC(acc3, an_lo.x, an_lo.y, b0.x, b0.y);
        FN_MMA_884_RC(acc3, an_lo.z, an_lo.w, b0.z, b0.w);
        FN_MMA_884_RC(acc3, an_hi.x, an_hi.y, b1.x, b1.y);
        FN_MMA_884_RC(acc3, an_hi.z, an_hi.w, b1.z, b1.w);
      }
    }

    if (st + 1 < kNumStages) {
      smem.mainloop.s_B[nxt][b_store_idx0] = decode(w0, sc);
      smem.mainloop.s_B[nxt][b_store_idx1] = decode(w1, sc);
    }
    __syncthreads();
  }

  float* slice_base = accum_f32 + static_cast<size_t>(n_blk) * M * 128;
  const int row_grp = tx >> 7;
  const int col = tx & 127;

  auto stage_all = [&](const float (&acc)[8], int global_r) {
    if (global_r >= m_count) return;
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      const int r_off = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int r = global_r + r_off;
      const int c =
          warp_n * 32 + quad * 8 + ((((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      const float w = s_wt[r];
      *reinterpret_cast<float2*>(&smem.s_out[r][c]) =
          make_float2(__half2float(__float2half_rn(acc[i])) * w,
                      __half2float(__float2half_rn(acc[i + 1])) * w);
    }
  };
  stage_all(acc0, m_base + 0);
  stage_all(acc1, m_base + 8);
  stage_all(acc2, m_base + 16);
  stage_all(acc3, m_base + 24);
  __syncthreads();

  for (int r = row_grp; r < m_count; r += 2) {
    atomicAdd(slice_base + static_cast<size_t>(s_tok[r]) * 128 + col,
              smem.s_out[r][col]);
  }
}

__global__ void moe_w2_m64_cast_f16_kernel(const float* accum, half2* out,
                                           int rows) {
  constexpr int kHidden = 2048;
  constexpr int kTileN = 128;
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
  if (i >= rows * kHidden) return;
  const int row = i / kHidden;
  const int col = i % kHidden;
  const int tile = col / kTileN;
  const int idx = (tile * rows + row) * kTileN + col % kTileN;
  const float2 v = reinterpret_cast<const float2*>(accum)[idx / 2];
  out[i / 2] = __floats2half2_rn(v.x, v.y);
}

template <typename Quant, typename Word, int kGroup, int kSkinnyScaleMode = -1>
void launch_m64_w2_prefill(
    const torch::Tensor& output, const torch::Tensor& intermediate,
    const torch::Tensor& weight, const torch::Tensor& scales,
    const torch::Tensor& sorted_slots, const torch::Tensor& topk_weights,
    const MoETileDesc* schedule, const int32_t* num_tiles, int max_tiles,
    cudaStream_t stream, const float* globals = nullptr) {
  constexpr int kHidden = 2048;
  const int rows = output.size(0);
  auto accum =
      torch::empty({rows, kHidden}, output.options().dtype(torch::kFloat32));
  C10_CUDA_CHECK(cudaMemsetAsync(accum.data_ptr(), 0,
                                 accum.numel() * sizeof(float), stream));
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      fn_moe_w2_m64_n128_atomic_kernel<Quant, Word, kGroup, kSkinnyScaleMode>,
      cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  fn_moe_w2_m64_n128_atomic_kernel<Quant, Word, kGroup, kSkinnyScaleMode>
      <<<dim3(max_tiles, kHidden / 128), 256, 0, stream>>>(
          reinterpret_cast<const half*>(intermediate.data_ptr()),
          reinterpret_cast<const Word*>(weight.data_ptr()), scales.data_ptr(),
          sorted_slots.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
          schedule, num_tiles, accum.data_ptr<float>(), rows, globals);
  moe_w2_m64_cast_f16_kernel<<<(rows * kHidden + 511) / 512, 256, 0, stream>>>(
      accum.data_ptr<float>(), reinterpret_cast<half2*>(output.data_ptr()),
      rows);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int kMoEExperts, int kMoETopK, int kHidden, int kRawN, typename Scale,
          bool kRunW2 = false, int kSkinnyScaleMode = -1>
void launch_w13_prefill(
    torch::Tensor intermediate, torch::Tensor offsets, torch::Tensor inverse,
    torch::Tensor sorted_tokens, const torch::Tensor& x,
    const torch::Tensor& ids, const torch::Tensor& weight,
    const torch::Tensor& scales, const torch::Tensor& globals,
    const torch::Tensor& output = {}, const torch::Tensor& topk_weights = {},
    const torch::Tensor& w2_weight = {}, const torch::Tensor& w2_scales = {},
    const torch::Tensor& w2_globals = {}) {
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
  constexpr int kTokenDivisor = kRunW2 ? kMoETopK : 1;
  static_assert(smem <= 96 * 1024);
  static thread_local int configured_device = -1;
  if (configured_device != x.get_device()) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        fn_nvfp4_w13_m64_kernel<kHidden, kRawN, Scale, kTokenDivisor,
                                kSkinnyScaleMode>,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        fn_nvfp4_w13_m64_kernel<kHidden, kRawN, Scale, kTokenDivisor,
                                kSkinnyScaleMode>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    configured_device = x.get_device();
  }
  moe_block_hist_kernel<kMoEExperts><<<blocks, 256, 0, stream>>>(
      ids.data_ptr<int32_t>(), counts.data_ptr<int32_t>(), slots_per_block,
      slots);
  moe_block_scan_schedule_kernel<kMoEExperts><<<1, kMoEExperts, 0, stream>>>(
      counts.data_ptr<int32_t>(), blocks, offsets.data_ptr<int32_t>(), schedule,
      num_tiles.data_ptr<int32_t>());
  moe_block_scatter_kernel<kMoEExperts, kMoETopK, kRunW2>
      <<<blocks, 256, 0, stream>>>(
          ids.data_ptr<int32_t>(), offsets.data_ptr<int32_t>(),
          counts.data_ptr<int32_t>(), sorted_tokens.data_ptr<int32_t>(),
          kRunW2 ? nullptr : inverse.data_ptr<int32_t>(), slots_per_block,
          slots);
  fn_nvfp4_w13_m64_kernel<kHidden, kRawN, Scale, kTokenDivisor,
                          kSkinnyScaleMode>
      <<<max_tiles, kRawN * 2, smem, stream>>>(
          reinterpret_cast<const half*>(x.data_ptr()),
          reinterpret_cast<const uint32_t*>(weight.data_ptr()),
          reinterpret_cast<const Scale*>(scales.data_ptr()),
          std::is_same_v<Scale, uint8_t> ? globals.data_ptr<float>() : nullptr,
          sorted_tokens.data_ptr<int32_t>(), schedule,
          num_tiles.data_ptr<int32_t>(),
          reinterpret_cast<half*>(intermediate.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if constexpr (kRunW2) {
    static_assert(kMoEExperts == 256 && kMoETopK == 8 && kHidden == 2048 &&
                  kRawN == 256 &&
                  (kSkinnyScaleMode >= 0 ? std::is_same_v<Scale, uint8_t>
                                         : std::is_same_v<Scale, half>));
    const float* w2_global_ptr = nullptr;
    if constexpr (kSkinnyScaleMode >= 0) {
      w2_global_ptr = w2_globals.data_ptr<float>();
    }
    launch_m64_w2_prefill<turbomind::fp4_e2m1_t, uint32_t, 16,
                          kSkinnyScaleMode>(
        output, intermediate, w2_weight, w2_scales, sorted_tokens, topk_weights,
        schedule, num_tiles.data_ptr<int32_t>(), max_tiles, stream,
        w2_global_ptr);
  }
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

void qwen4_nvfp4_m64_prefill(torch::Tensor output, const torch::Tensor& x,
                             const torch::Tensor& ids,
                             const torch::Tensor& topk_weights,
                             const torch::Tensor& w13_weight,
                             const torch::Tensor& w13_scales,
                             const torch::Tensor& w2_weight,
                             const torch::Tensor& w2_scales) {
  const auto slots = ids.numel();
  auto intermediate = torch::empty({slots, 128}, output.options());
  auto offsets = torch::empty({257}, ids.options());
  auto sorted_slots = torch::empty({slots}, ids.options());
  launch_w13_prefill<256, 8, 2048, 256, half, true>(
      intermediate, offsets, {}, sorted_slots, x, ids, w13_weight, w13_scales,
      {}, output, topk_weights, w2_weight, w2_scales);
}

void qwen4_skinny_m64_prefill(
    torch::Tensor output, const torch::Tensor& x, const torch::Tensor& ids,
    const torch::Tensor& topk_weights, const torch::Tensor& w13_weight,
    const torch::Tensor& w13_scales, const torch::Tensor& w13_globals,
    const torch::Tensor& w2_weight, const torch::Tensor& w2_scales,
    const torch::Tensor& w2_globals, int64_t scale_mode) {
  const auto slots = ids.numel();
  auto intermediate = torch::empty({slots, 128}, output.options());
  auto offsets = torch::empty({257}, ids.options());
  auto sorted_slots = torch::empty({slots}, ids.options());
  if (scale_mode == SCALE_NVFP4_FP8_16) {
    launch_w13_prefill<256, 8, 2048, 256, uint8_t, true, SCALE_NVFP4_FP8_16>(
        intermediate, offsets, {}, sorted_slots, x, ids, w13_weight, w13_scales,
        w13_globals, output, topk_weights, w2_weight, w2_scales, w2_globals);
  } else {
    launch_w13_prefill<256, 8, 2048, 256, uint8_t, true, SCALE_MXFP4_E8M0_32>(
        intermediate, offsets, {}, sorted_slots, x, ids, w13_weight, w13_scales,
        w13_globals, output, topk_weights, w2_weight, w2_scales, w2_globals);
  }
}

void qwen4_fp8_m64_w2_prefill(torch::Tensor output,
                              const torch::Tensor& intermediate,
                              const torch::Tensor& offsets,
                              const torch::Tensor& sorted_slots,
                              const torch::Tensor& topk_weights,
                              const torch::Tensor& weight,
                              const torch::Tensor& scales) {
  constexpr int kMoEExperts = 256;
  const int max_tiles = (intermediate.size(0) + 63) / 64 + kMoEExperts;
  const c10::cuda::CUDAGuard guard(output.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto tiles = torch::empty({max_tiles, 4}, offsets.options());
  auto num_tiles = torch::empty({1}, offsets.options());
  auto* schedule = reinterpret_cast<MoETileDesc*>(tiles.data_ptr());
  moe_offsets_schedule_m64_kernel<kMoEExperts><<<1, kMoEExperts, 0, stream>>>(
      offsets.data_ptr<int32_t>(), schedule, num_tiles.data_ptr<int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  launch_m64_w2_prefill<turbomind::fp8_e4m3_t, uint2, 128>(
      output, intermediate, weight, scales, sorted_slots, topk_weights,
      schedule, num_tiles.data_ptr<int32_t>(), max_tiles, stream);
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(_C, m) {
  m.def(
      "nvfp4_prefill_m64_w13_sm70_out(Tensor(a!) intermediate, Tensor(b!) "
      "offsets, "
      "Tensor(c!) inverse, Tensor(d!) sorted_tokens, Tensor x, Tensor ids, "
      "Tensor weight, Tensor scales, Tensor globals) -> ()");
  m.def(
      "qwen4_nvfp4_m64_prefill_sm70_out(Tensor(a!) output, "
      "Tensor x, Tensor ids, Tensor topk_weights, "
      "Tensor w13_weight, Tensor w13_scales, Tensor w2_weight, "
      "Tensor w2_scales) -> ()");
  m.def(
      "qwen4_skinny_m64_prefill_sm70_out(Tensor(a!) output, Tensor x, "
      "Tensor ids, Tensor topk_weights, Tensor w13_weight, Tensor w13_scales, "
      "Tensor w13_globals, Tensor w2_weight, Tensor w2_scales, "
      "Tensor w2_globals, int scale_mode) -> ()");
  m.def(
      "qwen4_fp8_m64_w2_prefill_sm70_out(Tensor(a!) output, Tensor "
      "intermediate, "
      "Tensor offsets, Tensor sorted_slots, Tensor topk_weights, Tensor "
      "weight, "
      "Tensor scales) -> ()");
}

TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("nvfp4_prefill_m64_w13_sm70_out", &w13_prefill);
  m.impl("qwen4_nvfp4_m64_prefill_sm70_out", &qwen4_nvfp4_m64_prefill);
  m.impl("qwen4_skinny_m64_prefill_sm70_out", &qwen4_skinny_m64_prefill);
  m.impl("qwen4_fp8_m64_w2_prefill_sm70_out", &qwen4_fp8_m64_w2_prefill);
}
