// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Fixed two-segment (split-K=2) SM70 HyperConnection down projection with the
// SiLU epilogue fused into a fixed-order reduction. Each output row is
// computed from the same FP32 partial sums in the same order regardless of the
// number of rows in the call, so chunked-prefill sizes do not change results.
// Adapted from the 1CatAI Flash-Next prefill kernels (1CatAI/1Cat-vLLM).

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/all.h>
#include <torch/library.h>

#include <cmath>
#include <cstdint>

namespace {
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

// The long-chunk path from 1Cat-vLLM 85f162568b keeps all K stages in
// one CTA and writes SiLU(lora / 4) and injection directly. Keep the two FP32
// accumulation segments so the fixed-order result also matches smaller chunks.
template <int kHidden, int kRank>
__global__ __launch_bounds__(kRank, 2) void hc_down_m64_silu_kernel(
    const half* __restrict__ x,          // [M, kHidden]
    const half* __restrict__ full_down,  // [>=kRank + 4, kHidden]
    half* __restrict__ lora,             // [M, kRank]
    half* __restrict__ inj,              // [M, 4]
    int M, int m_tiles) {
  constexpr int kHiddenU4 = kHidden / 8;
  constexpr int kNumStages = kHidden / 32;
  constexpr int kTileN = kRank / 2;
  constexpr int kWarpsN = kTileN / 32;
  constexpr int kLoadRows = kRank / 4;
  constexpr int kVectorsN = kTileN / 8;
  static_assert(kHidden % 64 == 0 && kRank >= 256 && kRank % 64 == 0);

  union SharedHcDown64 {
    struct {
      uint4 s_A[2][16 * 17];
      uint4 s_B[2][(kTileN / 4) * 17];
    } mainloop;
    struct {
      uint4 s_Ai[2][(kRank / 4) * 17];
      uint4 s_Bi[2][2 * 17];
    } injloop;
    alignas(16) half s_out[64][kTileN + 8];
  };
  __shared__ __align__(16) SharedHcDown64 smem;

  const int tx = threadIdx.x;
  const int lane = tx & 31;
  const int warp = tx >> 5;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
  const uint4* fd_u4 = reinterpret_cast<const uint4*>(full_down);

  if (static_cast<int>(blockIdx.x) < 2 * m_tiles) {
    const int n_blk = blockIdx.x / m_tiles;  // 0 or 1
    const int m_blk = blockIdx.x - n_blk * m_tiles;
    const int m_start = m_blk * 64;
    const int m_count = min(64, M - m_start);
    const int warp_m = warp / kWarpsN;
    const int warp_n = warp % kWarpsN;

    const int a_r = tx >> 2;
    const int a_s = tx & 3;
    const int a_smem_idx = (tx < 256) ? smem_idx17(a_r, a_s) : 0;
    const bool valid_a = (tx < 256) && (a_r < m_count);
    const uint32_t x_u4_base =
        valid_a ? (static_cast<uint32_t>(m_start + a_r) * kHiddenU4 + a_s) : 0u;

    const int b_r0 = tx >> 2;
    const int b_r1 = b_r0 + kLoadRows;
    const int b_s = tx & 3;  // 0..3
    const int b_smem0 = smem_idx17(b_r0, b_s);
    const int b_smem1 = smem_idx17(b_r1, b_s);
    const uint32_t b0_u4_base =
        static_cast<uint32_t>(n_blk * kTileN + b_r0) * kHiddenU4 + b_s;
    const uint32_t b1_u4_base =
        static_cast<uint32_t>(n_blk * kTileN + b_r1) * kHiddenU4 + b_s;

    {
      if (tx < 256) {
        smem.mainloop.s_A[0][a_smem_idx] =
            valid_a ? __ldg(x_u4 + x_u4_base) : make_uint4(0, 0, 0, 0);
      }
      smem.mainloop.s_B[0][b_smem0] = __ldg(fd_u4 + b0_u4_base);
      smem.mainloop.s_B[0][b_smem1] = __ldg(fd_u4 + b1_u4_base);
    }
    __syncthreads();

    const int mma_row = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int quad = (lane >> 2) & 3;
    const int b_col = warp_n * 32 + quad * 8 + mma_row;
    const int m_base = warp_m * 32;
    const int r0 = m_base + mma_row;

    float acc[4][8] = {};
    float first_segment[4][8];

#pragma unroll 1
    for (int st = 0; st < kNumStages; ++st) {
      if (st == kNumStages / 2) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            first_segment[r][i] = acc[r][i];
            acc[r][i] = 0.0f;
          }
        }
      }
      const int cur = st & 1;
      const int nxt = cur ^ 1;
      uint4 av = make_uint4(0, 0, 0, 0);
      uint4 bv0 = make_uint4(0, 0, 0, 0);
      uint4 bv1 = make_uint4(0, 0, 0, 0);
      if (st + 1 < kNumStages) {
        const uint32_t k_u4 = static_cast<uint32_t>(st + 1) * 4u;
        if (valid_a) av = __ldg(x_u4 + x_u4_base + k_u4);
        bv0 = __ldg(fd_u4 + b0_u4_base + k_u4);
        bv1 = __ldg(fd_u4 + b1_u4_base + k_u4);
      }

      if (m_base < m_count) {
#pragma unroll
        for (int sl = 0; sl < 4; ++sl) {
          const uint4 b = smem.mainloop.s_B[cur][smem_idx17(b_col, sl)];
          uint4 a = smem.mainloop.s_A[cur][smem_idx17(r0, sl)];
          FN_MMA_884_RC(acc[0], a.x, a.y, b.x, b.y);
          FN_MMA_884_RC(acc[0], a.z, a.w, b.z, b.w);
          a = smem.mainloop.s_A[cur][smem_idx17(r0 + 8, sl)];
          FN_MMA_884_RC(acc[1], a.x, a.y, b.x, b.y);
          FN_MMA_884_RC(acc[1], a.z, a.w, b.z, b.w);
          a = smem.mainloop.s_A[cur][smem_idx17(r0 + 16, sl)];
          FN_MMA_884_RC(acc[2], a.x, a.y, b.x, b.y);
          FN_MMA_884_RC(acc[2], a.z, a.w, b.z, b.w);
          a = smem.mainloop.s_A[cur][smem_idx17(r0 + 24, sl)];
          FN_MMA_884_RC(acc[3], a.x, a.y, b.x, b.y);
          FN_MMA_884_RC(acc[3], a.z, a.w, b.z, b.w);
        }
      }

      if (st + 1 < kNumStages) {
        if (tx < 256) smem.mainloop.s_A[nxt][a_smem_idx] = av;
        smem.mainloop.s_B[nxt][b_smem0] = bv0;
        smem.mainloop.s_B[nxt][b_smem1] = bv1;
      }
      __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[r][i] = first_segment[r][i] + acc[r][i];
      }
    }

    const int r_sub = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int c_sub = warp_n * 32 + quad * 8 + (((lane >> 1) & 1) << 1);
    auto stage_lora = [&](const float (&acc)[8], int row_base) {
      if (row_base >= m_count) return;
      const int rb0 = row_base + r_sub;
      const int rb2 = rb0 + 2;
      auto silu025_pair = [](float v0, float v1) -> half2 {
        const float x0 = __half2float(__float2half_rn(v0)) * 0.25f;
        const float x1 = __half2float(__float2half_rn(v1)) * 0.25f;
        return __floats2half2_rn(x0 / (1.0f + expf(-x0)),
                                 x1 / (1.0f + expf(-x1)));
      };
      *reinterpret_cast<half2*>(&smem.s_out[rb0][c_sub]) =
          silu025_pair(acc[0], acc[1]);
      *reinterpret_cast<half2*>(&smem.s_out[rb2][c_sub]) =
          silu025_pair(acc[2], acc[3]);
      *reinterpret_cast<half2*>(&smem.s_out[rb0][c_sub + 4]) =
          silu025_pair(acc[4], acc[5]);
      *reinterpret_cast<half2*>(&smem.s_out[rb2][c_sub + 4]) =
          silu025_pair(acc[6], acc[7]);
    };
    stage_lora(acc[0], m_base + 0);
    stage_lora(acc[1], m_base + 8);
    stage_lora(acc[2], m_base + 16);
    stage_lora(acc[3], m_base + 24);
    __syncthreads();

#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int vid = tx + u * kRank;
      const int orow = vid / kVectorsN;
      const int ocol8 = (vid % kVectorsN) * 8;
      if (orow < m_count) {
        *reinterpret_cast<uint4*>(lora +
                                  static_cast<size_t>(m_start + orow) * kRank +
                                  n_blk * kTileN + ocol8) =
            *reinterpret_cast<const uint4*>(&smem.s_out[orow][ocol8]);
      }
    }
  } else {
    // Dedicated kRank-row x 4-col injection CTAs.
    const int m_inj = static_cast<int>(blockIdx.x) - 2 * m_tiles;
    const int m_start = m_inj * kRank;
    const int m_count = min(kRank, M - m_start);

    const int a_r0 = tx >> 2;
    const int a_s = tx & 3;  // 0..3
    const uint32_t b_u4_base =
        (tx < 16) ? (static_cast<uint32_t>(kRank + (tx >> 2)) * kHiddenU4 + a_s)
                  : 0u;

    {
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int r = a_r0 + u * kLoadRows;
        smem.injloop.s_Ai[0][smem_idx17(r, a_s)] =
            (r < m_count)
                ? __ldg(x_u4 + static_cast<uint32_t>(m_start + r) * kHiddenU4 +
                        a_s)
                : make_uint4(0, 0, 0, 0);
      }
      if (tx < 32) {
        smem.injloop.s_Bi[0][smem_idx17(tx >> 2, a_s)] =
            (tx < 16) ? __ldg(fd_u4 + b_u4_base) : make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();

    const int mma_row = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int quad = (lane >> 2) & 3;
    const int m_base = warp * 32;
    const int r0 = m_base + mma_row;

    float acc[4][8] = {};
    float first_segment[4][8];

#pragma unroll 1
    for (int st = 0; st < kNumStages; ++st) {
      if (st == kNumStages / 2) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            first_segment[r][i] = acc[r][i];
            acc[r][i] = 0.0f;
          }
        }
      }
      const int cur = st & 1;
      const int nxt = cur ^ 1;
      uint4 av0 = make_uint4(0, 0, 0, 0);
      uint4 av1 = make_uint4(0, 0, 0, 0);
      uint4 av2 = make_uint4(0, 0, 0, 0);
      uint4 av3 = make_uint4(0, 0, 0, 0);
      uint4 bv = make_uint4(0, 0, 0, 0);
      if (st + 1 < kNumStages) {
        const uint32_t k_u4 = static_cast<uint32_t>(st + 1) * 4u + a_s;
        if (a_r0 < m_count)
          av0 = __ldg(x_u4 + static_cast<uint32_t>(m_start + a_r0) * kHiddenU4 +
                      k_u4);
        if (a_r0 + kLoadRows < m_count)
          av1 = __ldg(x_u4 +
                      static_cast<uint32_t>(m_start + a_r0 + kLoadRows) *
                          kHiddenU4 +
                      k_u4);
        if (a_r0 + 2 * kLoadRows < m_count)
          av2 = __ldg(x_u4 +
                      static_cast<uint32_t>(m_start + a_r0 + 2 * kLoadRows) *
                          kHiddenU4 +
                      k_u4);
        if (a_r0 + 3 * kLoadRows < m_count)
          av3 = __ldg(x_u4 +
                      static_cast<uint32_t>(m_start + a_r0 + 3 * kLoadRows) *
                          kHiddenU4 +
                      k_u4);
        if (tx < 16)
          bv = __ldg(fd_u4 + b_u4_base + static_cast<uint32_t>(st + 1) * 4u);
      }

      if (m_base < m_count) {
#pragma unroll
        for (int sl = 0; sl < 4; ++sl) {
          const uint4 b = smem.injloop.s_Bi[cur][smem_idx17(mma_row, sl)];
          uint4 a = smem.injloop.s_Ai[cur][smem_idx17(r0, sl)];
          FN_MMA_884_RC(acc[0], a.x, a.y, b.x, b.y);
          FN_MMA_884_RC(acc[0], a.z, a.w, b.z, b.w);
          a = smem.injloop.s_Ai[cur][smem_idx17(r0 + 8, sl)];
          FN_MMA_884_RC(acc[1], a.x, a.y, b.x, b.y);
          FN_MMA_884_RC(acc[1], a.z, a.w, b.z, b.w);
          a = smem.injloop.s_Ai[cur][smem_idx17(r0 + 16, sl)];
          FN_MMA_884_RC(acc[2], a.x, a.y, b.x, b.y);
          FN_MMA_884_RC(acc[2], a.z, a.w, b.z, b.w);
          a = smem.injloop.s_Ai[cur][smem_idx17(r0 + 24, sl)];
          FN_MMA_884_RC(acc[3], a.x, a.y, b.x, b.y);
          FN_MMA_884_RC(acc[3], a.z, a.w, b.z, b.w);
        }
      }

      if (st + 1 < kNumStages) {
        smem.injloop.s_Ai[nxt][smem_idx17(a_r0, a_s)] = av0;
        smem.injloop.s_Ai[nxt][smem_idx17(a_r0 + kLoadRows, a_s)] = av1;
        smem.injloop.s_Ai[nxt][smem_idx17(a_r0 + 2 * kLoadRows, a_s)] = av2;
        smem.injloop.s_Ai[nxt][smem_idx17(a_r0 + 3 * kLoadRows, a_s)] = av3;
        if (tx < 32) smem.injloop.s_Bi[nxt][smem_idx17(tx >> 2, a_s)] = bv;
      }
      __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[r][i] = first_segment[r][i] + acc[r][i];
      }
    }

    if (quad == 0) {
      const int r_sub = ((lane & 16) ? 4 : 0) | (lane & 1);
      const int c = ((lane >> 1) & 1) << 1;  // 0 or 2 -> cols 0..3!
      auto write_inj = [&](const float (&acc)[8], int row_base) {
        const int rb0 = row_base + r_sub;
        const int rb2 = rb0 + 2;
        if (rb0 < m_count) {
          *reinterpret_cast<half2*>(
              inj + static_cast<size_t>(m_start + rb0) * 4 + c) =
              __floats2half2_rn(acc[0], acc[1]);
        }
        if (rb2 < m_count) {
          *reinterpret_cast<half2*>(
              inj + static_cast<size_t>(m_start + rb2) * 4 + c) =
              __floats2half2_rn(acc[2], acc[3]);
        }
      };
      write_inj(acc[0], m_base + 0);
      write_inj(acc[1], m_base + 8);
      write_inj(acc[2], m_base + 16);
      write_inj(acc[3], m_base + 24);
    }
  }
}

// The 1Cat-vLLM 85f162568b all-stream up projection writes directly to the
// caller's block output. The FP16 gate stays in shared memory.
template <int kHidden, int kLora>
__global__ __launch_bounds__(256, 2) void hc_up_all4_gate_mix_kernel(
    const half* __restrict__ x, const half* __restrict__ lora,
    const half* __restrict__ full_up, half* __restrict__ block, int M) {
  static_assert(kHidden % 32 == 0 && kLora % 32 == 0);
  const int c_blk = blockIdx.x;
  const int m_start = blockIdx.y * 64;
  const int m_count = min(64, M - m_start);

  constexpr int kStepK = 32;
  constexpr int kNumStages = kLora / kStepK;

  union SharedHcUpAll4 {
    struct {
      uint4 s_A[2][16 * 17];             //  8,704 B: [64, 32] lora
      uint4 s_B[2][32 * 17];             // 17,408 B: [4 * 32, 32] full_up
    } mainloop;                          // 26,112 B <= 48 KiB -> 2 CTAs/SM!
    alignas(16) half s_gate[64][4][40];  // 20,480 B (80B stride = 16B aligned!)
  };
  __shared__ __align__(16) SharedHcUpAll4 smem;

  const int tx = threadIdx.x;    // 0..255
  const int lane = tx & 31;      // 0..31
  const int warp = tx >> 5;      // 0..7
  const int warp_m = warp >> 2;  // 0..1 -> 32 rows each = 64 rows
  const int warp_s = warp & 3;   // 0..3 -> stream 0..3 (32 cols each!)

  const int a_r = tx >> 2;  // 0..63
  const int a_s = tx & 3;   // 0..3
  const int a_smem_idx = smem_idx17(a_r, a_s);
  const half* a_base =
      (a_r < m_count)
          ? (lora + static_cast<size_t>(m_start + a_r) * kLora + a_s * 8)
          : nullptr;

  const int b_r0 = tx >> 2;    // 0..63  -> streams 0..1, cols 0..31
  const int b_r1 = b_r0 + 64;  // 64..127 -> streams 2..3, cols 0..31
  const int b_s = tx & 3;      // 0..3
  const int b_smem_idx0 = smem_idx17(b_r0, b_s);
  const int b_smem_idx1 = smem_idx17(b_r1, b_s);
  const half* b_ptr0 =
      full_up +
      static_cast<size_t>((b_r0 >> 5) * kHidden + c_blk * 32 + (b_r0 & 31)) *
          kLora +
      b_s * 8;
  const half* b_ptr1 =
      full_up +
      static_cast<size_t>((b_r1 >> 5) * kHidden + c_blk * 32 + (b_r1 & 31)) *
          kLora +
      b_s * 8;

  {
    const uint4 av = a_base ? __ldg(reinterpret_cast<const uint4*>(a_base))
                            : make_uint4(0, 0, 0, 0);
    const uint4 bv0 = __ldg(reinterpret_cast<const uint4*>(b_ptr0));
    const uint4 bv1 = __ldg(reinterpret_cast<const uint4*>(b_ptr1));
    smem.mainloop.s_A[0][a_smem_idx] = av;
    smem.mainloop.s_B[0][b_smem_idx0] = bv0;
    smem.mainloop.s_B[0][b_smem_idx1] = bv1;
  }
  __syncthreads();

  const int mma_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int b_col = warp_s * 32 + quad * 8 + mma_row;
  const int m_base = warp_m * 32;
  const int r0 = m_base + mma_row;

  float acc0[8] = {}, acc1[8] = {}, acc2[8] = {}, acc3[8] = {};

#pragma unroll
  for (int st = 0; st < kNumStages; ++st) {
    const int cur = st & 1;
    const int nxt = cur ^ 1;
    uint4 av = make_uint4(0, 0, 0, 0);
    uint4 bv0 = make_uint4(0, 0, 0, 0);
    uint4 bv1 = make_uint4(0, 0, 0, 0);
    if (st + 1 < kNumStages) {
      const int k_next = (st + 1) * kStepK;
      if (a_base) av = __ldg(reinterpret_cast<const uint4*>(a_base + k_next));
      bv0 = __ldg(reinterpret_cast<const uint4*>(b_ptr0 + k_next));
      bv1 = __ldg(reinterpret_cast<const uint4*>(b_ptr1 + k_next));
    }

    if (m_base < m_count) {
#pragma unroll
      for (int sl = 0; sl < 4; ++sl) {
        const uint4 b = smem.mainloop.s_B[cur][smem_idx17(b_col, sl)];
        uint4 a = smem.mainloop.s_A[cur][smem_idx17(r0, sl)];
        FN_MMA_884_RC(acc0, a.x, a.y, b.x, b.y);
        FN_MMA_884_RC(acc0, a.z, a.w, b.z, b.w);
        a = smem.mainloop.s_A[cur][smem_idx17(r0 + 8, sl)];
        FN_MMA_884_RC(acc1, a.x, a.y, b.x, b.y);
        FN_MMA_884_RC(acc1, a.z, a.w, b.z, b.w);
        a = smem.mainloop.s_A[cur][smem_idx17(r0 + 16, sl)];
        FN_MMA_884_RC(acc2, a.x, a.y, b.x, b.y);
        FN_MMA_884_RC(acc2, a.z, a.w, b.z, b.w);
        a = smem.mainloop.s_A[cur][smem_idx17(r0 + 24, sl)];
        FN_MMA_884_RC(acc3, a.x, a.y, b.x, b.y);
        FN_MMA_884_RC(acc3, a.z, a.w, b.z, b.w);
      }
    }

    if (st + 1 < kNumStages) {
      smem.mainloop.s_A[nxt][a_smem_idx] = av;
      smem.mainloop.s_B[nxt][b_smem_idx0] = bv0;
      smem.mainloop.s_B[nxt][b_smem_idx1] = bv1;
    }
    __syncthreads();
  }

  const int r_sub = ((lane & 16) ? 4 : 0) | (lane & 1);
  const int c_sub = quad * 8 + (((lane >> 1) & 1) << 1);
  auto stage_gate8 = [&](const float (&acc)[8], int row_base) {
    if (row_base >= m_count) return;
    const int rb0 = row_base + r_sub;
    const int rb2 = rb0 + 2;
    *reinterpret_cast<half2*>(&smem.s_gate[rb0][warp_s][c_sub]) =
        __floats2half2_rn(acc[0], acc[1]);
    *reinterpret_cast<half2*>(&smem.s_gate[rb2][warp_s][c_sub]) =
        __floats2half2_rn(acc[2], acc[3]);
    *reinterpret_cast<half2*>(&smem.s_gate[rb0][warp_s][c_sub + 4]) =
        __floats2half2_rn(acc[4], acc[5]);
    *reinterpret_cast<half2*>(&smem.s_gate[rb2][warp_s][c_sub + 4]) =
        __floats2half2_rn(acc[6], acc[7]);
  };
  stage_gate8(acc0, m_base + 0);
  stage_gate8(acc1, m_base + 8);
  stage_gate8(acc2, m_base + 16);
  stage_gate8(acc3, m_base + 24);
  __syncthreads();

  const int orow = tx >> 2;        // 0..63
  const int ocol8 = (tx & 3) * 8;  // 0, 8, 16, 24
  if (orow < m_count) {
    const int col_glb = c_blk * 32 + ocol8;
    float mix[8] = {};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int64_t x_off =
          (static_cast<int64_t>(m_start + orow) * 4 + s) * kHidden + col_glb;
      const uint4 xu = __ldg(reinterpret_cast<const uint4*>(x + x_off));
      const uint4 gu =
          *reinterpret_cast<const uint4*>(&smem.s_gate[orow][s][ocol8]);
      const half* xh = reinterpret_cast<const half*>(&xu);
      const half* gh = reinterpret_cast<const half*>(&gu);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float gf = __half2float(gh[j]);
        const float sig = 1.0f / (1.0f + expf(-gf));
        mix[j] = __fmaf_rn(sig, __half2float(xh[j]), mix[j]);
      }
    }
    uint4 out_u4;
    half* oh = reinterpret_cast<half*>(&out_u4);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      oh[j] = __float2half_rn(mix[j] * 0.25f);
    }
    *reinterpret_cast<uint4*>(
        block + static_cast<int64_t>(m_start + orow) * kHidden + col_glb) =
        out_u4;
  }
}

// The main CTAs cover half the rank each. Injection CTAs cover 256 rows
// with the same sixteen warps for both model geometries.
template <int kHidden, int kRank>
__global__ __launch_bounds__(kRank * 2, 1) void hc_down_m128_splitk2_kernel(
    const half* __restrict__ x,          // [M, kHidden]
    const half* __restrict__ full_down,  // [>=kRank + 4, kHidden]
    float* __restrict__ partial_f32,     // [2, M, kRank + 4]
    int M, int m_tiles, int inj_tiles, int64_t ps0) {
  constexpr int kHalfK = kHidden / 2;
  constexpr int kStepK = 32;
  constexpr int kNumStages = kHalfK / kStepK;
  constexpr int kTileN = kRank / 2;
  constexpr int kWarpsN = kTileN / 32;
  constexpr int kPartialWidth = kRank + 4;

  union SharedHcDownSplitK {
    struct {
      uint4 s_A[2][32 * 17];
      uint4 s_B[2][(kTileN / 4) * 17];
    } main128;
    struct {
      uint4 s_A[2][64 * 17];
      uint4 s_B[2][2 * 17];
    } inj256;
  };
  __shared__ __align__(16) SharedHcDownSplitK smem;

  const int tx = threadIdx.x;
  const int lane = tx & 31;
  const int warp = tx >> 5;
  const int main_ctas = 4 * m_tiles;

  if (blockIdx.x < main_ctas) {
    const int k_split = blockIdx.x / (2 * m_tiles);
    const int rem = blockIdx.x % (2 * m_tiles);
    const int n_blk = rem / m_tiles;
    const int m_blk = rem % m_tiles;
    const int m_start = m_blk * 128;
    const int m_count = min(128, M - m_start);
    const int k_base = k_split * kHalfK;

    const int warp_m = warp / kWarpsN;  // 0..3 -> 32 rows each = 128 rows
    const int warp_n = warp % kWarpsN;

    const int a_r = tx >> 2;
    const int a_s = tx & 3;
    const int a_smem_idx = (tx < 512) ? smem_idx17(a_r, a_s) : 0;
    const half* a_ptr =
        (tx < 512 && a_r < m_count)
            ? (x + static_cast<size_t>(m_start + a_r) * kHidden + k_base +
               a_s * 8)
            : nullptr;

    const int b_r = tx >> 2;
    const int b_s = tx & 3;  // 0..3
    const int b_smem_idx = smem_idx17(b_r, b_s);
    const half* b_ptr = full_down +
                        static_cast<size_t>(n_blk * kTileN + b_r) * kHidden +
                        k_base + b_s * 8;

    {
      const uint4 av = a_ptr ? __ldg(reinterpret_cast<const uint4*>(a_ptr))
                             : make_uint4(0, 0, 0, 0);
      const uint4 bv = __ldg(reinterpret_cast<const uint4*>(b_ptr));
      if (tx < 512) smem.main128.s_A[0][a_smem_idx] = av;
      smem.main128.s_B[0][b_smem_idx] = bv;
    }
    __syncthreads();

    const int mma_row = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int quad = (lane >> 2) & 3;
    const int b_col = warp_n * 32 + quad * 8 + mma_row;
    const int m_base = warp_m * 32;
    const int r0 = m_base + mma_row;
    const int r1 = m_base + 8 + mma_row;
    const int r2 = m_base + 16 + mma_row;
    const int r3 = m_base + 24 + mma_row;

    float acc0[8] = {};
    float acc1[8] = {};
    float acc2[8] = {};
    float acc3[8] = {};

#pragma unroll 2
    for (int st = 0; st < kNumStages; ++st) {
      const int cur = st & 1;
      const int nxt = cur ^ 1;
      uint4 av = make_uint4(0, 0, 0, 0);
      uint4 bv = make_uint4(0, 0, 0, 0);
      if (st + 1 < kNumStages) {
        const int k_next = (st + 1) * kStepK;
        if (a_ptr) av = __ldg(reinterpret_cast<const uint4*>(a_ptr + k_next));
        bv = __ldg(reinterpret_cast<const uint4*>(b_ptr + k_next));
      }

#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int sl0 = sub * 2;
        const int sl1 = sub * 2 + 1;
        const uint4 b0 = smem.main128.s_B[cur][smem_idx17(b_col, sl0)];
        const uint4 b1 = smem.main128.s_B[cur][smem_idx17(b_col, sl1)];
        const uint4 a0_lo = smem.main128.s_A[cur][smem_idx17(r0, sl0)];
        const uint4 a0_hi = smem.main128.s_A[cur][smem_idx17(r0, sl1)];
        const uint4 a1_lo = smem.main128.s_A[cur][smem_idx17(r1, sl0)];
        const uint4 a1_hi = smem.main128.s_A[cur][smem_idx17(r1, sl1)];
        FN_MMA_884_RC(acc0, a0_lo.x, a0_lo.y, b0.x, b0.y);
        FN_MMA_884_RC(acc0, a0_lo.z, a0_lo.w, b0.z, b0.w);
        FN_MMA_884_RC(acc0, a0_hi.x, a0_hi.y, b1.x, b1.y);
        FN_MMA_884_RC(acc0, a0_hi.z, a0_hi.w, b1.z, b1.w);
        const uint4 a2_lo = smem.main128.s_A[cur][smem_idx17(r2, sl0)];
        const uint4 a2_hi = smem.main128.s_A[cur][smem_idx17(r2, sl1)];
        FN_MMA_884_RC(acc1, a1_lo.x, a1_lo.y, b0.x, b0.y);
        FN_MMA_884_RC(acc1, a1_lo.z, a1_lo.w, b0.z, b0.w);
        FN_MMA_884_RC(acc1, a1_hi.x, a1_hi.y, b1.x, b1.y);
        FN_MMA_884_RC(acc1, a1_hi.z, a1_hi.w, b1.z, b1.w);
        const uint4 a3_lo = smem.main128.s_A[cur][smem_idx17(r3, sl0)];
        const uint4 a3_hi = smem.main128.s_A[cur][smem_idx17(r3, sl1)];
        FN_MMA_884_RC(acc2, a2_lo.x, a2_lo.y, b0.x, b0.y);
        FN_MMA_884_RC(acc2, a2_lo.z, a2_lo.w, b0.z, b0.w);
        FN_MMA_884_RC(acc2, a2_hi.x, a2_hi.y, b1.x, b1.y);
        FN_MMA_884_RC(acc2, a2_hi.z, a2_hi.w, b1.z, b1.w);
        FN_MMA_884_RC(acc3, a3_lo.x, a3_lo.y, b0.x, b0.y);
        FN_MMA_884_RC(acc3, a3_lo.z, a3_lo.w, b0.z, b0.w);
        FN_MMA_884_RC(acc3, a3_hi.x, a3_hi.y, b1.x, b1.y);
        FN_MMA_884_RC(acc3, a3_hi.z, a3_hi.w, b1.z, b1.w);
      }

      if (st + 1 < kNumStages) {
        if (tx < 512) smem.main128.s_A[nxt][a_smem_idx] = av;
        smem.main128.s_B[nxt][b_smem_idx] = bv;
      }
      __syncthreads();
    }

    float* dst_split = partial_f32 + static_cast<int64_t>(k_split) * ps0;
    const int col_base = n_blk * kTileN + warp_n * 32 + quad * 8;
    auto write_acc = [&](const float (&acc)[8], int row_base) {
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const int r = row_base + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
        if (r < m_count) {
          const int c = col_base + ((((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
          *reinterpret_cast<float2*>(
              dst_split + static_cast<int64_t>(m_start + r) * kPartialWidth +
              c) = make_float2(acc[i], acc[i + 1]);
        }
      }
    };
    write_acc(acc0, m_base + 0);
    write_acc(acc1, m_base + 8);
    write_acc(acc2, m_base + 16);
    write_acc(acc3, m_base + 24);
  } else {
    const int rel = blockIdx.x - main_ctas;
    const int k_split = rel / inj_tiles;
    const int m_inj = rel % inj_tiles;
    if (k_split >= 2) return;
    const int m_start = m_inj * 256;
    const int m_count = min(256, M - m_start);
    const int k_base = k_split * kHalfK;

    const int a_r0 = tx >> 2;
    const int a_s = tx & 3;
    const int a_r1 = a_r0 + 128;
    const int a_smem0 = (tx < 512) ? smem_idx17(a_r0, a_s) : 0;
    const int a_smem1 = (tx < 512) ? smem_idx17(a_r1, a_s) : 0;
    const half* a_ptr0 =
        (tx < 512 && a_r0 < m_count)
            ? (x + static_cast<size_t>(m_start + a_r0) * kHidden + k_base +
               a_s * 8)
            : nullptr;
    const half* a_ptr1 =
        (tx < 512 && a_r1 < m_count)
            ? (x + static_cast<size_t>(m_start + a_r1) * kHidden + k_base +
               a_s * 8)
            : nullptr;

    const int b_r = tx >> 2;  // 0..7 for tx < 32 (cols 0..3 valid, 4..7 zero)
    const int b_s = tx & 3;
    const int b_smem_idx = (tx < 32) ? smem_idx17(b_r, b_s) : 0;
    const half* b_ptr =
        (tx < 16) ? (full_down + static_cast<size_t>(kRank + b_r) * kHidden +
                     k_base + b_s * 8)
                  : nullptr;

    {
      if (tx < 512) {
        smem.inj256.s_A[0][a_smem0] =
            a_ptr0 ? __ldg(reinterpret_cast<const uint4*>(a_ptr0))
                   : make_uint4(0, 0, 0, 0);
        smem.inj256.s_A[0][a_smem1] =
            a_ptr1 ? __ldg(reinterpret_cast<const uint4*>(a_ptr1))
                   : make_uint4(0, 0, 0, 0);
      }
      if (tx < 32) {
        smem.inj256.s_B[0][b_smem_idx] =
            b_ptr ? __ldg(reinterpret_cast<const uint4*>(b_ptr))
                  : make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();

    const int mma_row = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int quad = (lane >> 2) & 3;
    const int m_base = warp * 16;
    const int r0 = m_base + mma_row;
    const int r1 = m_base + 8 + mma_row;

    float acc0[8] = {};
    float acc1[8] = {};

#pragma unroll 2
    for (int st = 0; st < kNumStages; ++st) {
      const int cur = st & 1;
      const int nxt = cur ^ 1;
      uint4 av0 = make_uint4(0, 0, 0, 0);
      uint4 av1 = make_uint4(0, 0, 0, 0);
      uint4 bv = make_uint4(0, 0, 0, 0);
      if (st + 1 < kNumStages) {
        const int k_next = (st + 1) * kStepK;
        if (a_ptr0)
          av0 = __ldg(reinterpret_cast<const uint4*>(a_ptr0 + k_next));
        if (a_ptr1)
          av1 = __ldg(reinterpret_cast<const uint4*>(a_ptr1 + k_next));
        if (b_ptr) bv = __ldg(reinterpret_cast<const uint4*>(b_ptr + k_next));
      }

      if (warp < 16) {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int sl0 = sub * 2;
          const int sl1 = sub * 2 + 1;
          const uint4 b0 = smem.inj256.s_B[cur][smem_idx17(mma_row, sl0)];
          const uint4 b1 = smem.inj256.s_B[cur][smem_idx17(mma_row, sl1)];
          const uint4 a0_lo = smem.inj256.s_A[cur][smem_idx17(r0, sl0)];
          const uint4 a0_hi = smem.inj256.s_A[cur][smem_idx17(r0, sl1)];
          const uint4 a1_lo = smem.inj256.s_A[cur][smem_idx17(r1, sl0)];
          const uint4 a1_hi = smem.inj256.s_A[cur][smem_idx17(r1, sl1)];
          FN_MMA_884_RC(acc0, a0_lo.x, a0_lo.y, b0.x, b0.y);
          FN_MMA_884_RC(acc0, a0_lo.z, a0_lo.w, b0.z, b0.w);
          FN_MMA_884_RC(acc0, a0_hi.x, a0_hi.y, b1.x, b1.y);
          FN_MMA_884_RC(acc0, a0_hi.z, a0_hi.w, b1.z, b1.w);
          FN_MMA_884_RC(acc1, a1_lo.x, a1_lo.y, b0.x, b0.y);
          FN_MMA_884_RC(acc1, a1_lo.z, a1_lo.w, b0.z, b0.w);
          FN_MMA_884_RC(acc1, a1_hi.x, a1_hi.y, b1.x, b1.y);
          FN_MMA_884_RC(acc1, a1_hi.z, a1_hi.w, b1.z, b1.w);
        }
      }

      if (st + 1 < kNumStages) {
        if (tx < 512) {
          smem.inj256.s_A[nxt][a_smem0] = av0;
          smem.inj256.s_A[nxt][a_smem1] = av1;
        }
        if (tx < 32) {
          smem.inj256.s_B[nxt][b_smem_idx] = bv;
        }
      }
      __syncthreads();
    }

    if (warp < 16 && quad == 0) {
      float* dst_split = partial_f32 + static_cast<int64_t>(k_split) * ps0;
      const int c = (((lane >> 1) & 1) << 1);  // 0 or 2 -> cols 0..3!
      auto write_inj = [&](const float (&acc)[8], int row_base) {
#pragma unroll
        for (int i = 0; i < 4; i += 2) {
          const int r =
              row_base + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
          if (r < m_count) {
            *reinterpret_cast<float2*>(
                dst_split + static_cast<int64_t>(m_start + r) * kPartialWidth +
                kRank + c) = make_float2(acc[i], acc[i + 1]);
          }
        }
      };
      write_inj(acc0, m_base + 0);
      write_inj(acc1, m_base + 8);
    }
  }
}

template <int kRank>
__global__ __launch_bounds__(192, 4) void hc_reduce2_silu_kernel(
    const float* __restrict__ partial_f32, int64_t ps0, half* __restrict__ lora,
    half* __restrict__ inj) {
  constexpr int kPartialWidth = kRank + 4;
  constexpr int kRankPairs = kRank / 2;
  const int m = blockIdx.x;
  const int tx = threadIdx.x;
  const float* p0 = partial_f32 + static_cast<int64_t>(m) * kPartialWidth;
  const float* p1 = partial_f32 + ps0 + static_cast<int64_t>(m) * kPartialWidth;
  if (tx < kRankPairs) {
    const float2 v0 = __ldg(reinterpret_cast<const float2*>(p0 + tx * 2));
    const float2 v1 = __ldg(reinterpret_cast<const float2*>(p1 + tx * 2));
    const half h0 = __float2half_rn(v0.x + v1.x);
    const half h1 = __float2half_rn(v0.y + v1.y);
    const float x0 = __half2float(h0) * 0.25f;
    const float x1 = __half2float(h1) * 0.25f;
    const half2 out2 =
        __floats2half2_rn(x0 / (1.0f + expf(-x0)), x1 / (1.0f + expf(-x1)));
    *reinterpret_cast<half2*>(lora + static_cast<size_t>(m) * kRank + tx * 2) =
        out2;
  } else if (tx < kRankPairs + 2) {
    const int ic = (tx - kRankPairs) * 2;
    const float2 v0 = __ldg(reinterpret_cast<const float2*>(p0 + kRank + ic));
    const float2 v1 = __ldg(reinterpret_cast<const float2*>(p1 + kRank + ic));
    const half2 out2 = __floats2half2_rn(v0.x + v1.x, v0.y + v1.y);
    *reinterpret_cast<half2*>(inj + static_cast<size_t>(m) * 4 + ic) = out2;
  }
}
template <int kHidden, int kRank>
void launch_hc_down_sk2_silu(const torch::Tensor& lora,
                             const torch::Tensor& inj, const torch::Tensor& x,
                             const torch::Tensor& full_down,
                             const torch::Tensor& partial_f32) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int M = static_cast<int>(x.size(0));
  if (M == 0) return;
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      hc_down_m128_splitk2_kernel<kHidden, kRank>,
      cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  const int m_tiles = (M + 127) / 128;
  const int inj_tiles = (M + 255) / 256;
  const int grid = 4 * m_tiles + 2 * inj_tiles;
  const int64_t ps0 = partial_f32.stride(0);
  auto stream = at::cuda::getCurrentCUDAStream();
  hc_down_m128_splitk2_kernel<kHidden, kRank><<<grid, kRank * 2, 0, stream>>>(
      reinterpret_cast<const half*>(x.data_ptr()),
      reinterpret_cast<const half*>(full_down.data_ptr()),
      partial_f32.data_ptr<float>(), M, m_tiles, inj_tiles, ps0);
  hc_reduce2_silu_kernel<kRank>
      <<<M, 192, 0, stream>>>(partial_f32.data_ptr<float>(), ps0,
                              reinterpret_cast<half*>(lora.data_ptr()),
                              reinterpret_cast<half*>(inj.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template <int kHidden, int kRank>
void launch_hc_down_m64_silu(const torch::Tensor& lora,
                             const torch::Tensor& inj, const torch::Tensor& x,
                             const torch::Tensor& full_down) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int M = static_cast<int>(x.size(0));
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      hc_down_m64_silu_kernel<kHidden, kRank>,
      cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  const int m_tiles = (M + 63) / 64;
  const int inj_tiles = (M + kRank - 1) / kRank;
  auto stream = at::cuda::getCurrentCUDAStream();
  hc_down_m64_silu_kernel<kHidden, kRank>
      <<<2 * m_tiles + inj_tiles, kRank, 0, stream>>>(
          reinterpret_cast<const half*>(x.data_ptr()),
          reinterpret_cast<const half*>(full_down.data_ptr()),
          reinterpret_cast<half*>(lora.data_ptr()),
          reinterpret_cast<half*>(inj.data_ptr()), M, m_tiles);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void sm70_hc_prefill_up_gate_mix_out(torch::Tensor block, torch::Tensor x,
                                     torch::Tensor lora, torch::Tensor up) {
  const c10::cuda::CUDAGuard guard(x.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  constexpr int kHidden = 2048;
  constexpr int kLora = 256;
  const int M = static_cast<int>(x.size(0));
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      hc_up_all4_gate_mix_kernel<kHidden, kLora>,
      cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  hc_up_all4_gate_mix_kernel<kHidden, kLora>
      <<<dim3(kHidden / 32, (M + 63) / 64), 256, 0, stream>>>(
          reinterpret_cast<const half*>(x.data_ptr()),
          reinterpret_cast<const half*>(lora.data_ptr()),
          reinterpret_cast<const half*>(up.data_ptr()),
          reinterpret_cast<half*>(block.data_ptr()), M);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

void sm70_hc_down_sk2_silu_out(torch::Tensor lora, torch::Tensor inj,
                               torch::Tensor x, torch::Tensor full_down,
                               torch::Tensor partial_f32) {
  if (x.size(1) == 8192) {
    if (x.size(0) >= 1536) {
      launch_hc_down_m64_silu<8192, 256>(lora, inj, x, full_down);
    } else {
      launch_hc_down_sk2_silu<8192, 256>(lora, inj, x, full_down, partial_f32);
    }
  } else {
    launch_hc_down_sk2_silu<10240, 320>(lora, inj, x, full_down, partial_f32);
  }
}

TORCH_LIBRARY_FRAGMENT(_C, m) {
  m.def(
      "sm70_hc_prefill_up_gate_mix_out(Tensor(a!) block, Tensor x, "
      "Tensor lora, Tensor up) -> ()");
}

TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("sm70_hc_prefill_up_gate_mix_out", &sm70_hc_prefill_up_gate_mix_out);
}
