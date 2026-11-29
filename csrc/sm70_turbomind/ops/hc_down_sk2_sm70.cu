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

#define FN_MMA_884_RR(C, A0, A1, B0, B1)                            \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

#define FN_MMA_884_CR(C, A0, A1, B0, B1)                            \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.col.row.f32.f16.f16.f32 "            \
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

// CTA_N=160
// + fused inj CTA_M=256, CTA_N=4 -> exact 80 CTAs at M=2048 across 80 V100
// SMs): Cuts HBM reads 2.5x vs cuBLAS 64x64 split-K=2 (180 MiB vs 448 MiB)!
__global__ __launch_bounds__(640, 1) void hc_down_m128_n160_splitk2_kernel(
    const half* __restrict__ x,          // [M, 10240]
    const half* __restrict__ full_down,  // [>=324, 10240]
    float* __restrict__ partial_f32,     // [2, >=M, 324], stride0 = ps0
    int M, int m_tiles, int inj_tiles, int64_t ps0) {
  constexpr int kHidden = 10240;
  constexpr int kHalfK = 5120;
  constexpr int kStepK = 32;
  constexpr int kNumStages = kHalfK / kStepK;  // 160

  union SharedHcDownSplitK {
    struct {
      uint4 s_A[2][32 * 17];
      uint4 s_B[2][40 * 17];
    } main128;
    struct {
      uint4 s_A[2][64 * 17];
      uint4 s_B[2][2 * 17];
    } inj256;
  };
  __shared__ __align__(16) SharedHcDownSplitK smem;

  const int tx = threadIdx.x;  // 0..639
  const int lane = tx & 31;
  const int warp = tx >> 5;
  const int main_ctas = 4 * m_tiles;

  if (blockIdx.x < main_ctas) {
    const int k_split = blockIdx.x / (2 * m_tiles);
    const int rem = blockIdx.x % (2 * m_tiles);
    const int n_blk = rem / m_tiles;  // 0..1 -> 160 cols each = 320 cols
    const int m_blk = rem % m_tiles;
    const int m_start = m_blk * 128;
    const int m_count = min(128, M - m_start);
    const int k_base = k_split * kHalfK;

    const int warp_m = warp / 5;  // 0..3 -> 32 rows each = 128 rows
    const int warp_n = warp % 5;  // 0..4 -> 32 cols each = 160 cols

    const int a_r = tx >> 2;
    const int a_s = tx & 3;
    const int a_smem_idx = (tx < 512) ? smem_idx17(a_r, a_s) : 0;
    const half* a_ptr =
        (tx < 512 && a_r < m_count)
            ? (x + static_cast<size_t>(m_start + a_r) * kHidden + k_base +
               a_s * 8)
            : nullptr;

    const int b_r = tx >> 2;  // 0..159 (all 640 threads!)
    const int b_s = tx & 3;   // 0..3
    const int b_smem_idx = smem_idx17(b_r, b_s);
    const half* b_ptr = full_down +
                        static_cast<size_t>(n_blk * 160 + b_r) * kHidden +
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
    const int col_base = n_blk * 160 + warp_n * 32 + quad * 8;
    auto write_acc = [&](const float (&acc)[8], int row_base) {
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const int r = row_base + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
        if (r < m_count) {
          const int c = col_base + ((((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
          *reinterpret_cast<float2*>(
              dst_split + static_cast<int64_t>(m_start + r) * 324 + c) =
              make_float2(acc[i], acc[i + 1]);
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
        (tx < 16) ? (full_down + static_cast<size_t>(320 + b_r) * kHidden +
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
                dst_split + static_cast<int64_t>(m_start + r) * 324 + 320 + c) =
                make_float2(acc[i], acc[i + 1]);
          }
        }
      };
      write_inj(acc0, m_base + 0);
      write_inj(acc1, m_base + 8);
    }
  }
}

__global__ __launch_bounds__(192, 4) void hc_reduce2_silu_kernel(
    const float* __restrict__ partial_f32, int64_t ps0, half* __restrict__ lora,
    half* __restrict__ inj) {
  const int m = blockIdx.x;
  const int tx = threadIdx.x;
  const float* p0 = partial_f32 + static_cast<int64_t>(m) * 324;
  const float* p1 = partial_f32 + ps0 + static_cast<int64_t>(m) * 324;
  if (tx < 160) {
    const float2 v0 = __ldg(reinterpret_cast<const float2*>(p0 + tx * 2));
    const float2 v1 = __ldg(reinterpret_cast<const float2*>(p1 + tx * 2));
    const half h0 = __float2half_rn(v0.x + v1.x);
    const half h1 = __float2half_rn(v0.y + v1.y);
    const float x0 = __half2float(h0) * 0.25f;
    const float x1 = __half2float(h1) * 0.25f;
    const half2 out2 =
        __floats2half2_rn(x0 / (1.0f + expf(-x0)), x1 / (1.0f + expf(-x1)));
    *reinterpret_cast<half2*>(lora + static_cast<size_t>(m) * 320 + tx * 2) =
        out2;
  } else if (tx < 162) {
    const int ic = (tx - 160) * 2;
    const float2 v0 = __ldg(reinterpret_cast<const float2*>(p0 + 320 + ic));
    const float2 v1 = __ldg(reinterpret_cast<const float2*>(p1 + 320 + ic));
    const half2 out2 = __floats2half2_rn(v0.x + v1.x, v0.y + v1.y);
    *reinterpret_cast<half2*>(inj + static_cast<size_t>(m) * 4 + ic) = out2;
  }
}
}  // namespace

// lora: [M, 320] FP16 (SiLU applied), inj: [M, 4] FP16, x: [M, 10240] FP16,
// full_down: [>=324, 10240] FP16, partial_f32: [2, M, 324] FP32 workspace.
void sm70_hc_down_sk2_silu_out(torch::Tensor lora, torch::Tensor inj,
                               torch::Tensor x, torch::Tensor full_down,
                               torch::Tensor partial_f32) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int M = static_cast<int>(x.size(0));
  if (M == 0) return;
  TORCH_CHECK(x.scalar_type() == at::kHalf && x.dim() == 2 &&
                  x.size(1) == 10240 && x.is_contiguous() &&
                  full_down.scalar_type() == at::kHalf &&
                  full_down.dim() == 2 && full_down.size(0) >= 324 &&
                  full_down.size(1) == 10240 && full_down.is_contiguous() &&
                  partial_f32.scalar_type() == at::kFloat &&
                  partial_f32.is_contiguous() && partial_f32.dim() == 3 &&
                  partial_f32.size(0) == 2 && partial_f32.size(1) >= M &&
                  partial_f32.size(2) == 324 && lora.is_contiguous() &&
                  inj.is_contiguous(),
              "HC down split-K2 requires contiguous FP16 [M,10240] input");
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      hc_down_m128_n160_splitk2_kernel,
      cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  const int m_tiles = (M + 127) / 128;
  const int inj_tiles = (M + 255) / 256;
  const int grid = 4 * m_tiles + 2 * inj_tiles;
  const int64_t ps0 = partial_f32.stride(0);
  auto stream = at::cuda::getCurrentCUDAStream();
  hc_down_m128_n160_splitk2_kernel<<<grid, 640, 0, stream>>>(
      reinterpret_cast<const half*>(x.data_ptr()),
      reinterpret_cast<const half*>(full_down.data_ptr()),
      partial_f32.data_ptr<float>(), M, m_tiles, inj_tiles, ps0);
  hc_reduce2_silu_kernel<<<M, 192, 0, stream>>>(
      partial_f32.data_ptr<float>(), ps0,
      reinterpret_cast<half*>(lora.data_ptr()),
      reinterpret_cast<half*>(inj.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
