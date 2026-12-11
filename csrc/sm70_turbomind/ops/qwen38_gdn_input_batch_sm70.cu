// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Checkpoint-FP16 Qwen3.8 TP4 GDN/QSA/MoE batch projections for SM70.
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/library.h>
#include <torch/types.h>
#include <type_traits>

namespace {
#define GDN_MMA(C, A0, A1, B0, B1)                                  \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

template <bool Packed, bool PairRows = false>
__global__ __launch_bounds__(128, 4) void gdn_input_batch_kernel(
    const half* x, const half* qw, const half* bw, half* qkv, half* z,
    half* b_out, half* a_out, int m) {
  constexpr int groups = PairRows ? 2 : 1;
  __shared__ float partial[4][groups * 8][32];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const bool is_ba = blockIdx.x == 128;
  const int row_group = blockIdx.y;
  // The small b/a projection retains its four contiguous 640-element K
  // partitions. QKVZ retains the original single ordered K reduction.
  if (!is_ba && warp != 0) return;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int col = quad * 8 + r;
  const half* w = is_ba ? bw : qw + static_cast<size_t>(blockIdx.x) * 2560 * 32;
  const int start = is_ba ? warp * 40 : 0;
  const int end = is_ba ? (warp + 1) * 40 : 160;
  float acc[groups][8] = {};
#pragma unroll 32
  for (int g = start; g < end; ++g) {
    uint4 lo = make_uint4(0, 0, 0, 0), hi = lo;
    if constexpr (Packed) {
      lo = *reinterpret_cast<const uint4*>(w + (g * 64 + col) * 8);
      hi = *reinterpret_cast<const uint4*>(w + (g * 64 + 32 + col) * 8);
    } else if (!is_ba || col < 24) {
      // Same fragments and K order, but read the original checkpoint layout.
      // This variant needs no second model-sized weight allocation.
      lo = *reinterpret_cast<const uint4*>(w + col * 2560 + g * 16);
      hi = *reinterpret_cast<const uint4*>(w + col * 2560 + g * 16 + 8);
    }
#pragma unroll
    for (int p = 0; p < groups; ++p) {
      const int row = (row_group + p) * 8 + r;
      uint4 a = make_uint4(0, 0, 0, 0), b = a;
      if (row < m) {
        const half* input = x + static_cast<size_t>(row) * 2560 + g * 16;
        a = *reinterpret_cast<const uint4*>(input);
        b = *reinterpret_cast<const uint4*>(input + 8);
      }
      GDN_MMA(acc[p], a.x, a.y, lo.x, lo.y);
      GDN_MMA(acc[p], a.z, a.w, lo.z, lo.w);
      GDN_MMA(acc[p], b.x, b.y, hi.x, hi.y);
      GDN_MMA(acc[p], b.z, b.w, hi.z, hi.w);
    }
  }
#pragma unroll
  for (int p = 0; p < groups; ++p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int rr = p * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
      const int cc =
          quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      if (is_ba) {
        partial[warp][rr][cc] = acc[p][i];
      } else if (row_group * 8 + rr < m) {
        const int outcol = blockIdx.x * 32 + cc;
        const half value = __float2half_rn(acc[p][i]);
        if (outcol < 2560)
          qkv[(row_group * 8 + rr) * 2560 + outcol] = value;
        else
          z[(row_group * 8 + rr) * 1536 + outcol - 2560] = value;
      }
    }
  }
  if (is_ba) {
    __syncthreads();
    for (int i = threadIdx.x; i < groups * 8 * 24; i += 128) {
      const int rr = i / 24, cc = i % 24;
      // cuBLASLt FP32 workspace reduction: preserve left-to-right order.
      // Balanced alternatives produce measurable FP16 bit differences.
      const float value =
          ((partial[0][rr][cc] + partial[1][rr][cc]) + partial[2][rr][cc]) +
          partial[3][rr][cc];
      if (row_group * 8 + rr < m) {
        if (cc < 12)
          b_out[(row_group * 8 + rr) * 12 + cc] = __float2half_rn(value);
        else
          a_out[(row_group * 8 + rr) * 12 + cc - 12] = __float2half_rn(value);
      }
    }
  }
}

// Both high-precision small-batch cuBLAS projections use four contiguous
// FP32 K partitions (router: K640, output: K384). Each independent m8n8k4
// quad pair owns one partition, with an ordered warp-shuffle reduction.
// N8 tiles distribute work over more SMs without adding weight copies or
// changing the dot-product tree. This direct entry remains screening-only.
template <int K>
__global__ __launch_bounds__(32, 8) void dense_batch_kernel(const half* x,
                                                            const half* weight,
                                                            half* output, int m,
                                                            int n) {
  const int lane = threadIdx.x;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int split = (lane >> 2) & 3;
  const int col = blockIdx.x * 8 + r;
  const int row = blockIdx.y * 8 + r;
  float acc[8] = {};
#pragma unroll 4
  for (int g = split * (K / 4 / 16); g < (split + 1) * (K / 4 / 16); ++g) {
    const half* w = weight + static_cast<size_t>(col) * K + g * 16;
    const uint4 lo = *reinterpret_cast<const uint4*>(w);
    const uint4 hi = *reinterpret_cast<const uint4*>(w + 8);
    uint4 a = make_uint4(0, 0, 0, 0), b = a;
    if (row < m) {
      const half* input = x + static_cast<size_t>(row) * K + g * 16;
      a = *reinterpret_cast<const uint4*>(input);
      b = *reinterpret_cast<const uint4*>(input + 8);
    }
    GDN_MMA(acc, a.x, a.y, lo.x, lo.y);
    GDN_MMA(acc, a.z, a.w, lo.z, lo.w);
    GDN_MMA(acc, b.x, b.y, hi.x, hi.y);
    GDN_MMA(acc, b.z, b.w, hi.z, hi.w);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
    const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
    const int base = lane & ~12;
    float value = __shfl_sync(0xffffffff, acc[i], base);
#pragma unroll
    for (int s = 1; s < 4; ++s)
      value =
          __fadd_rn(value, __shfl_sync(0xffffffff, acc[i], base | (s << 2)));
    if (split == 0 && blockIdx.y * 8 + rr < m) {
      output[(blockIdx.y * 8 + rr) * n + blockIdx.x * 8 + cc] =
          __float2half_rn(value);
    }
  }
}
// Output projection from 1Cat-vLLM 1fa9c438bc. Four warps cover 32 output
// columns while preserving the ordered four-partition FP32 reduction.
template <int Groups>
__global__ __launch_bounds__(128, 4) void dense_batch_out_kernel(
    const half* __restrict__ x, const half* __restrict__ weight,
    half* __restrict__ output, int m) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int split = (lane >> 2) & 3;
  const int col_tile = blockIdx.x * 4 + warp;
  const int col = col_tile * 8 + r;
  const int row_offset = blockIdx.y * 32;
  float acc[Groups][8] = {};
#pragma unroll 6
  for (int g = split * 24; g < (split + 1) * 24; ++g) {
    const half* w = weight + static_cast<size_t>(col) * 1536 + g * 16;
    const uint4 lo = __ldcs(reinterpret_cast<const uint4*>(w));
    const uint4 hi = __ldcs(reinterpret_cast<const uint4*>(w + 8));
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
      const int row = row_offset + p * 8 + r;
      uint4 a = make_uint4(0, 0, 0, 0), b = a;
      if (row < m) {
        const half* input = x + static_cast<size_t>(row) * 1536 + g * 16;
        a = __ldg(reinterpret_cast<const uint4*>(input));
        b = __ldg(reinterpret_cast<const uint4*>(input + 8));
      }
      GDN_MMA(acc[p], a.x, a.y, lo.x, lo.y);
      GDN_MMA(acc[p], a.z, a.w, lo.z, lo.w);
      GDN_MMA(acc[p], b.x, b.y, hi.x, hi.y);
      GDN_MMA(acc[p], b.z, b.w, hi.z, hi.w);
    }
  }
  const int base = lane & ~12;
#pragma unroll
  for (int p = 0; p < Groups; ++p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int rr =
          row_offset + p * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
      const int cc =
          col_tile * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      float value = __shfl_sync(0xffffffff, acc[p][i], base);
#pragma unroll
      for (int s = 1; s < 4; ++s) {
        value = __fadd_rn(value,
                          __shfl_sync(0xffffffff, acc[p][i], base | (s << 2)));
      }
      if (split == 0 && rr < m) {
        output[static_cast<size_t>(rr) * 2560 + cc] = __float2half_rn(value);
      }
    }
  }
}

template <int Unroll>
__global__ __launch_bounds__(32, 8) void router_split_quad_kernel(const half* x,
                                                                  const half* w,
                                                                  half* out,
                                                                  int m) {
  const int lane = threadIdx.x, split = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0), row = blockIdx.y * 8 + r;
  float acc[8] = {};
#pragma unroll Unroll
  for (int g = 0; g < 40; ++g) {
    const half* weights =
        w + (blockIdx.x * 40 * 64 + g * 64 + split * 8 + r) * 8;
    const uint4 lo = *reinterpret_cast<const uint4*>(weights);
    const uint4 hi = *reinterpret_cast<const uint4*>(weights + 32 * 8);
    uint4 a = {}, b = {};
    if (row < m) {
      const half* input = x + row * 2560 + split * 640 + g * 16;
      a = *reinterpret_cast<const uint4*>(input);
      b = *reinterpret_cast<const uint4*>(input + 8);
    }
    GDN_MMA(acc, a.x, a.y, lo.x, lo.y);
    GDN_MMA(acc, a.z, a.w, lo.z, lo.w);
    GDN_MMA(acc, b.x, b.y, hi.x, hi.y);
    GDN_MMA(acc, b.z, b.w, hi.z, hi.w);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int rr =
        blockIdx.y * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
    const int cc =
        blockIdx.x * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
    float value = __shfl_sync(0xffffffff, acc[i], lane & ~12);
#pragma unroll
    for (int s = 1; s < 4; ++s)
      value = __fadd_rn(
          value, __shfl_sync(0xffffffff, acc[i], (lane & ~12) | (s << 2)));
    if (split == 0 && rr < m) out[rr * 512 + cc] = __float2half_rn(value);
  }
}

// The shared expert's original cuBLASLt projection uses eight K320
// partitions. Preserve each FP16 partial before the ordered FP32 reduction.
__global__ __launch_bounds__(32, 8) void shared_up_batch_kernel(const half* x,
                                                                const half* w,
                                                                half* partial,
                                                                int m) {
  const int lane = threadIdx.x, quad = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int row = blockIdx.y * 8 + r, col = quad * 8 + r;
  const int split = blockIdx.z;
  float acc[8] = {};
#pragma unroll 20
  for (int g = split * 20; g < (split + 1) * 20; ++g) {
    const int offset = (blockIdx.x * 160 + g) * 512 + col * 8;
    const uint4 lo = *reinterpret_cast<const uint4*>(w + offset);
    const uint4 hi = *reinterpret_cast<const uint4*>(w + offset + 256);
    uint4 a = {}, b = {};
    if (row < m) {
      a = *reinterpret_cast<const uint4*>(x + row * 2560 + g * 16);
      b = *reinterpret_cast<const uint4*>(x + row * 2560 + g * 16 + 8);
    }
    GDN_MMA(acc, a.x, a.y, lo.x, lo.y);
    GDN_MMA(acc, a.z, a.w, lo.z, lo.w);
    GDN_MMA(acc, b.x, b.y, hi.x, hi.y);
    GDN_MMA(acc, b.z, b.w, hi.z, hi.w);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int rr =
        blockIdx.y * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
    const int cc = blockIdx.x * 32 + quad * 8 +
                   ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
    if (rr < m) partial[(split * m + rr) * 320 + cc] = __float2half_rn(acc[i]);
  }
}

__global__ void shared_up_reduce_silu_kernel(const half* partial, half* out,
                                             int m) {
  const int k = blockIdx.x * 128 + threadIdx.x;
  if (k >= m * 160) return;
  const int r = k / 160, c = k % 160, index = r * 320 + c;
  float gate = __half2float(partial[index]);
  float up = __half2float(partial[index + 160]);
#pragma unroll
  for (int s = 1; s < 8; ++s) {
    gate = __fadd_rn(gate, __half2float(partial[s * m * 320 + index]));
    up = __fadd_rn(up, __half2float(partial[s * m * 320 + index + 160]));
  }
  const half g = __float2half_rn(gate), u = __float2half_rn(up);
  const float value = __half2float(g);
  // Match the native packed SiLU: full expf, FP16 activation, then FP16 mul.
  const half activated = __float2half_rn(value / __fadd_rn(1.f, expf(-value)));
  out[k] = __hmul(activated, u);
}

__global__ void shared_gate_mul_kernel(const half* logits, const half* source,
                                       half* out, int m) {
  const int index = blockIdx.x * 128 + threadIdx.x;
  if (index >= m * 2560) return;
  const float value = __half2float(logits[index / 2560]);
  const half factor = __float2half_rn(1.f / __fadd_rn(1.f, expf(-value)));
  out[index] = __hmul(source[index], factor);
}

constexpr int kSharedUpMaxHalfTiles = 8;
constexpr int kSharedUpPartials = 8 * 64 * 2 * kSharedUpMaxHalfTiles * 32;
__device__ unsigned g_shared_up_80cta_done[kSharedUpMaxHalfTiles];
__device__ float g_shared_up_80cta_buf[kSharedUpPartials];

// Fused shared_up + SiLU*up + router in one launch for M <= 8:
//   - H=2560: 144 CTAs (80 shared_up + 64 router)
//   - H=2048, I=128:  96 CTAs (64 shared_up + 32 router)
//   - H=2048, I=256: 160 CTAs (128 shared_up + 32 router)
// Both halves share x[M, K] in L2 and eliminate 40-48 kernel launches/round.
// Groups > 1 (Qwen4 M9..64) loops over 8-row groups inside each CTA, reusing
// every weight load; each row keeps the M <= 8 arithmetic.
template <bool RowMajor, typename Partial, int K = 2560, int HALF_TILES = 5,
          int ROUTER_N = 512, int Groups = 1>
__global__ __launch_bounds__(128, 4) void router_shared_up_144cta_m8_kernel(
    const half* __restrict__ x, const half* __restrict__ rw,
    const half* __restrict__ sw, half* __restrict__ router_out,
    half* __restrict__ shared_out, int m) {
  constexpr int kTotalTiles = HALF_TILES * 2;
  constexpr int kSharedCtas = kTotalTiles * 8;
  constexpr int kGroups = K / 16;
  constexpr int kSplitGroups = kGroups / 8;
  constexpr int kWarpGroups = kSplitGroups / 4;
  constexpr int kInter = HALF_TILES * 32;
  constexpr int kWide = kTotalTiles * 32;
  constexpr int kQuadK = K / 4;
  constexpr int kQuadGroups = kQuadK / 16;
  constexpr int kRouterWarpGroups = kQuadGroups / 4;
  constexpr int kRows = Groups * 8;
  static_assert(HALF_TILES <= kSharedUpMaxHalfTiles &&
                    8 * kRows * kWide <= kSharedUpPartials,
                "partial buffer too small");
  __shared__ float smem[4][8][32];
  __shared__ bool is_last;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int quad = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);

  if (blockIdx.x < kSharedCtas) {
    const int tile_idx = blockIdx.x % kTotalTiles;
    const int k_split = blockIdx.x / kTotalTiles;
    const int col = quad * 8 + r;
    float acc[Groups][8] = {};
    const int g_begin = k_split * kSplitGroups + warp * kWarpGroups;
#pragma unroll
    for (int kg = 0; kg < kWarpGroups; ++kg) {
      const int g = g_begin + kg;
      const int off = (tile_idx * kGroups + g) * 512 + col * 8;
      const uint4 lo = __ldg(reinterpret_cast<const uint4*>(sw + off));
      const uint4 hi = __ldg(reinterpret_cast<const uint4*>(sw + off + 256));
#pragma unroll
      for (int p = 0; p < Groups; ++p) {
        const int row = p * 8 + r;
        uint4 a = {}, b = {};
        if (row < m) {
          a = __ldg(reinterpret_cast<const uint4*>(x + row * K + g * 16));
          b = __ldg(reinterpret_cast<const uint4*>(x + row * K + g * 16 + 8));
        }
        GDN_MMA(acc[p], a.x, a.y, lo.x, lo.y);
        GDN_MMA(acc[p], a.z, a.w, lo.z, lo.w);
        GDN_MMA(acc[p], b.x, b.y, hi.x, hi.y);
        GDN_MMA(acc[p], b.z, b.w, hi.z, hi.w);
      }
    }
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
      if (p) __syncthreads();
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int cc =
            quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        smem[warp][rr][cc] = acc[p][i];
      }
      __syncthreads();
      const int group_elems = min(m - p * 8, 8) * 32;
      for (int idx = threadIdx.x; idx < group_elems; idx += 128) {
        const int rr = idx >> 5, cc = idx & 31;
        float s = __fadd_rn(__fadd_rn(smem[0][rr][cc], smem[1][rr][cc]),
                            __fadd_rn(smem[2][rr][cc], smem[3][rr][cc]));
        const size_t p_off =
            (static_cast<size_t>(k_split) * kRows + p * 8 + rr) * kWide +
            tile_idx * 32 + cc;
        if constexpr (std::is_same_v<Partial, half>) {
          g_shared_up_80cta_buf[p_off] = __half2float(__float2half_rn(s));
        } else {
          g_shared_up_80cta_buf[p_off] = s;
        }
      }
    }
    const int total_elems = m * 32;
    __threadfence();
    __syncthreads();
    const int half_tile =
        tile_idx >= HALF_TILES ? tile_idx - HALF_TILES : tile_idx;
    if (threadIdx.x == 0) {
      unsigned prev = atomicAdd(&g_shared_up_80cta_done[half_tile], 1u);
      is_last = (prev == 15u);
      if (is_last) g_shared_up_80cta_done[half_tile] = 0u;
    }
    __syncthreads();
    if (!is_last) return;
    for (int idx = threadIdx.x; idx < total_elems; idx += 128) {
      const int rr = idx >> 5, cc = idx & 31;
      float gate = 0.f, up = 0.f;
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const size_t base_off = (static_cast<size_t>(s) * kRows + rr) * kWide;
        gate = __fadd_rn(gate, __ldcg(g_shared_up_80cta_buf + base_off +
                                      half_tile * 32 + cc));
        up = __fadd_rn(up, __ldcg(g_shared_up_80cta_buf + base_off +
                                  (half_tile + HALF_TILES) * 32 + cc));
      }
      const half gate_h = __float2half_rn(gate);
      const half up_h = __float2half_rn(up);
      const float value = __half2float(gate_h);
      const half activated =
          __float2half_rn(value / __fadd_rn(1.f, expf(-value)));
      shared_out[rr * kInter + half_tile * 32 + cc] = __hmul(activated, up_h);
    }
  } else {
    const int col_tile = blockIdx.x - kSharedCtas;
    const int split = quad;
    float acc[Groups][8] = {};
    const int g_begin = warp * kRouterWarpGroups;
#pragma unroll 4
    for (int kg = 0; kg < kRouterWarpGroups; ++kg) {
      const int g = g_begin + kg;
      const half* weights;
      if constexpr (RowMajor)
        weights = rw + (col_tile * 8 + r) * K + split * kQuadK + g * 16;
      else
        weights =
            rw + (col_tile * kQuadGroups * 64 + g * 64 + split * 8 + r) * 8;
      const uint4 lo = __ldcs(reinterpret_cast<const uint4*>(weights));
      const uint4 hi = __ldcs(
          reinterpret_cast<const uint4*>(weights + (RowMajor ? 8 : 32 * 8)));
#pragma unroll
      for (int p = 0; p < Groups; ++p) {
        const int row = p * 8 + r;
        uint4 a = {}, b = {};
        if (row < m) {
          const half* input =
              x + static_cast<size_t>(row) * K + split * kQuadK + g * 16;
          a = __ldg(reinterpret_cast<const uint4*>(input));
          b = __ldg(reinterpret_cast<const uint4*>(input + 8));
        }
        GDN_MMA(acc[p], a.x, a.y, lo.x, lo.y);
        GDN_MMA(acc[p], a.z, a.w, lo.z, lo.w);
        GDN_MMA(acc[p], b.x, b.y, hi.x, hi.y);
        GDN_MMA(acc[p], b.z, b.w, hi.z, hi.w);
      }
    }
    const int base = lane & ~12;
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
      if (p) __syncthreads();
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
        float value = __shfl_sync(0xffffffff, acc[p][i], base);
#pragma unroll
        for (int s = 1; s < 4; ++s)
          value = __fadd_rn(
              value, __shfl_sync(0xffffffff, acc[p][i], base | (s << 2)));
        if (split == 0) smem[warp][rr][cc] = value;
      }
      __syncthreads();
      if (threadIdx.x < 64) {
        const int rr = threadIdx.x >> 3, cc = threadIdx.x & 7;
        if (p * 8 + rr < m) {
          float s01 = __fadd_rn(smem[0][rr][cc], smem[1][rr][cc]);
          float s23 = __fadd_rn(smem[2][rr][cc], smem[3][rr][cc]);
          router_out[(p * 8 + rr) * ROUTER_N + col_tile * 8 + cc] =
              __float2half_rn(__fadd_rn(s01, s23));
        }
      }
    }
  }
}

template <int Groups, int K = 2560, int QKVZ_TILES = 128, int QKV_TILES = 80,
          int QKV_N = 2560, int Z_N = 1536, int BA_TILES = 3, int B_N = 12,
          int KWarps = 4>
__global__ __launch_bounds__(
    KWarps * 32,
    4) void gdn_input_split4_packed_kernel(const half* __restrict__ x,
                                           const half* __restrict__ qw,
                                           const half* __restrict__ bw,
                                           half* __restrict__ qkv,
                                           half* __restrict__ z,
                                           half* __restrict__ b_out,
                                           half* __restrict__ a_out, int m) {
  constexpr int kGroups = K / 16;
  constexpr int kWarpGroups = kGroups / KWarps;
  constexpr int kQuadGroups = kGroups / 4;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row_offset = blockIdx.y * (Groups * 8);
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  float acc[Groups][8] = {};

  if (blockIdx.x < QKVZ_TILES) {
    __shared__ float smem[KWarps][8][33];
    const int tile = blockIdx.x;
    const int col = quad * 8 + r;
    const half* w = qw + static_cast<size_t>(tile) * K * 32;
#pragma unroll 8
    for (int g = warp * kWarpGroups; g < (warp + 1) * kWarpGroups; ++g) {
      const uint4 lo =
          __ldcs(reinterpret_cast<const uint4*>(w + (g * 64 + col) * 8));
      const uint4 hi =
          __ldcs(reinterpret_cast<const uint4*>(w + (g * 64 + 32 + col) * 8));
#pragma unroll
      for (int p = 0; p < Groups; ++p) {
        const int row = row_offset + p * 8 + r;
        uint4 a = make_uint4(0, 0, 0, 0), b = a;
        if (row < m) {
          const half* input = x + static_cast<size_t>(row) * K + g * 16;
          a = __ldg(reinterpret_cast<const uint4*>(input));
          b = __ldg(reinterpret_cast<const uint4*>(input + 8));
        }
        GDN_MMA(acc[p], a.x, a.y, lo.x, lo.y);
        GDN_MMA(acc[p], a.z, a.w, lo.z, lo.w);
        GDN_MMA(acc[p], b.x, b.y, hi.x, hi.y);
        GDN_MMA(acc[p], b.z, b.w, hi.z, hi.w);
      }
    }
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
      if (p > 0) __syncthreads();
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int rr_loc = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int cc =
            quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        smem[warp][rr_loc][cc] = acc[p][i];
      }
      __syncthreads();
      const int outcol = tile * 32 + lane;
      if constexpr (KWarps == 8) {
        const int rr_loc = warp;
        const int rr = row_offset + p * 8 + rr_loc;
        if (rr < m) {
          const float s01 =
              __fadd_rn(smem[0][rr_loc][lane], smem[1][rr_loc][lane]);
          const float s23 =
              __fadd_rn(smem[2][rr_loc][lane], smem[3][rr_loc][lane]);
          const float s45 =
              __fadd_rn(smem[4][rr_loc][lane], smem[5][rr_loc][lane]);
          const float s67 =
              __fadd_rn(smem[6][rr_loc][lane], smem[7][rr_loc][lane]);
          const half value = __float2half_rn(
              __fadd_rn(__fadd_rn(s01, s23), __fadd_rn(s45, s67)));
          if (tile < QKV_TILES)
            qkv[static_cast<size_t>(rr) * QKV_N + outcol] = value;
          else
            z[static_cast<size_t>(rr) * Z_N + outcol - QKV_N] = value;
        }
      } else {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int rr_loc = warp + sub * 4;
          const int rr = row_offset + p * 8 + rr_loc;
          if (rr < m) {
            const float s01 =
                __fadd_rn(smem[0][rr_loc][lane], smem[1][rr_loc][lane]);
            const float s23 =
                __fadd_rn(smem[2][rr_loc][lane], smem[3][rr_loc][lane]);
            const half value = __float2half_rn(__fadd_rn(s01, s23));
            if (tile < QKV_TILES)
              qkv[static_cast<size_t>(rr) * QKV_N + outcol] = value;
            else
              z[static_cast<size_t>(rr) * Z_N + outcol - QKV_N] = value;
          }
        }
      }
    }
  } else if (warp < BA_TILES) {
    const int ba_tile = warp;
    const int split = quad;
    const int col = ba_tile * 8 + r;
#pragma unroll 8
    for (int g = split * kQuadGroups; g < (split + 1) * kQuadGroups; ++g) {
      const uint4 lo = *reinterpret_cast<const uint4*>(bw + (g * 64 + col) * 8);
      const uint4 hi =
          *reinterpret_cast<const uint4*>(bw + (g * 64 + 32 + col) * 8);
#pragma unroll
      for (int p = 0; p < Groups; ++p) {
        const int row = row_offset + p * 8 + r;
        uint4 a = make_uint4(0, 0, 0, 0), b = a;
        if (row < m) {
          const half* input = x + static_cast<size_t>(row) * K + g * 16;
          a = __ldg(reinterpret_cast<const uint4*>(input));
          b = __ldg(reinterpret_cast<const uint4*>(input + 8));
        }
        GDN_MMA(acc[p], a.x, a.y, lo.x, lo.y);
        GDN_MMA(acc[p], a.z, a.w, lo.z, lo.w);
        GDN_MMA(acc[p], b.x, b.y, hi.x, hi.y);
        GDN_MMA(acc[p], b.z, b.w, hi.z, hi.w);
      }
    }
    const int base = lane & ~12;
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int rr =
            row_offset + p * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
        const int cc = ba_tile * 8 +
                       ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        float value = __shfl_sync(0xffffffff, acc[p][i], base);
#pragma unroll
        for (int s = 1; s < 4; ++s) {
          value = __fadd_rn(
              value, __shfl_sync(0xffffffff, acc[p][i], base | (s << 2)));
        }
        if (split == 0 && rr < m) {
          if (cc < B_N)
            b_out[rr * B_N + cc] = __float2half_rn(value);
          else
            a_out[rr * B_N + cc - B_N] = __float2half_rn(value);
        }
      }
    }
  }
}

template <int Groups, int K = 2560, int QKV_TILES = 112, int IDX_TILES = 20,
          int KWarps = 4>
__global__ __launch_bounds__(
    KWarps * 32,
    4) void qsa_input_split4_packed_kernel(const half* __restrict__ x,
                                           const half* __restrict__ qw,
                                           const half* __restrict__ iw,
                                           half* __restrict__ qkv,
                                           half* __restrict__ idx_qk, int m) {
  constexpr int kGroups = K / 16;
  constexpr int kWarpGroups = kGroups / KWarps;
  constexpr int kQkvOut = QKV_TILES * 32;
  constexpr int kIdxOut = IDX_TILES * 32;
  __shared__ float smem[KWarps][8][33];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const bool is_idx = blockIdx.x >= QKV_TILES;
  const int tile = is_idx ? (blockIdx.x - QKV_TILES) : blockIdx.x;
  const int row_offset = blockIdx.y * (Groups * 8);
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int col = quad * 8 + r;
  const half* w = (is_idx ? iw : qw) + static_cast<size_t>(tile) * K * 32;
  float acc[Groups][8] = {};

#pragma unroll 8
  for (int g = warp * kWarpGroups; g < (warp + 1) * kWarpGroups; ++g) {
    const uint4 lo =
        __ldcs(reinterpret_cast<const uint4*>(w + (g * 64 + col) * 8));
    const uint4 hi =
        __ldcs(reinterpret_cast<const uint4*>(w + (g * 64 + 32 + col) * 8));
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
      const int row = row_offset + p * 8 + r;
      uint4 a = make_uint4(0, 0, 0, 0), b = a;
      if (row < m) {
        const half* input = x + static_cast<size_t>(row) * K + g * 16;
        a = __ldg(reinterpret_cast<const uint4*>(input));
        b = __ldg(reinterpret_cast<const uint4*>(input + 8));
      }
      GDN_MMA(acc[p], a.x, a.y, lo.x, lo.y);
      GDN_MMA(acc[p], a.z, a.w, lo.z, lo.w);
      GDN_MMA(acc[p], b.x, b.y, hi.x, hi.y);
      GDN_MMA(acc[p], b.z, b.w, hi.z, hi.w);
    }
  }

  half* dst = is_idx ? idx_qk : qkv;
  const int out_stride = is_idx ? kIdxOut : kQkvOut;
  const int outcol = tile * 32 + lane;
#pragma unroll
  for (int p = 0; p < Groups; ++p) {
    if (p > 0) __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int rr_loc = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int cc =
          quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      smem[warp][rr_loc][cc] = acc[p][i];
    }
    __syncthreads();
    if constexpr (KWarps == 8) {
      const int rr_loc = warp;
      const int rr = row_offset + p * 8 + rr_loc;
      if (rr < m) {
        const float s01 =
            __fadd_rn(smem[0][rr_loc][lane], smem[1][rr_loc][lane]);
        const float s23 =
            __fadd_rn(smem[2][rr_loc][lane], smem[3][rr_loc][lane]);
        const float s45 =
            __fadd_rn(smem[4][rr_loc][lane], smem[5][rr_loc][lane]);
        const float s67 =
            __fadd_rn(smem[6][rr_loc][lane], smem[7][rr_loc][lane]);
        dst[static_cast<size_t>(rr) * out_stride + outcol] = __float2half_rn(
            __fadd_rn(__fadd_rn(s01, s23), __fadd_rn(s45, s67)));
      }
    } else {
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int rr_loc = warp + sub * 4;
        const int rr = row_offset + p * 8 + rr_loc;
        if (rr < m) {
          const float s01 =
              __fadd_rn(smem[0][rr_loc][lane], smem[1][rr_loc][lane]);
          const float s23 =
              __fadd_rn(smem[2][rr_loc][lane], smem[3][rr_loc][lane]);
          dst[static_cast<size_t>(rr) * out_stride + outcol] =
              __float2half_rn(__fadd_rn(s01, s23));
        }
      }
    }
  }
}

// Zero-VRAM 100%-coalesced 128B-load + tiny-smem + Tensor-Core GDN_MMA output
// projection for 1 <= M <= 8 ([M, K] x [N, K]^T -> [M, N]).
template <int KSplit, int MinBlocks = 4, int N = 2560, int K = 1536,
          int Groups = 1>
__global__
__launch_bounds__(KSplit * 32, MinBlocks) void dense_batch_out_smem_m8_kernel(
    const half* __restrict__ x, const half* __restrict__ weight,
    half* __restrict__ output, int m) {
  constexpr int kTotalK64 = K / 64;
  static_assert(kTotalK64 % KSplit == 0, "KSplit must divide K/64");
  constexpr int kTiles = kTotalK64 / KSplit;
  union Smem {
    __align__(16) half w[KSplit][8][72];
    float red[KSplit][8][9];
  };
  __shared__ Smem sm;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int col_tile = blockIdx.x;
  const int row_base = blockIdx.y * (Groups * 8);
  const int col_base = col_tile * 8;
  const int load_r = lane >> 3;
  const int load_c = (lane & 7) * 8;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int split = (lane >> 2) & 3;
  const half* w0_ptr =
      weight + static_cast<size_t>(col_base + load_r) * K + load_c;
  const half* w1_ptr =
      weight + static_cast<size_t>(col_base + load_r + 4) * K + load_c;

  float acc[Groups][8] = {};
  const int kt0 = warp * kTiles;
  uint4 u0 = __ldcs(reinterpret_cast<const uint4*>(w0_ptr + kt0 * 64));
  uint4 u1 = __ldcs(reinterpret_cast<const uint4*>(w1_ptr + kt0 * 64));
#pragma unroll
  for (int i = 0; i < kTiles; ++i) {
    const int k0 = (kt0 + i) * 64;
    *reinterpret_cast<uint4*>(&sm.w[warp][load_r][load_c]) = u0;
    *reinterpret_cast<uint4*>(&sm.w[warp][load_r + 4][load_c]) = u1;
    __syncwarp();
    const uint4 lo =
        *reinterpret_cast<const uint4*>(&sm.w[warp][r][split * 16]);
    const uint4 hi =
        *reinterpret_cast<const uint4*>(&sm.w[warp][r][split * 16 + 8]);
    uint4 u0_n = u0, u1_n = u1;
    if (i + 1 < kTiles) {
      u0_n = __ldcs(reinterpret_cast<const uint4*>(w0_ptr + (k0 + 64)));
      u1_n = __ldcs(reinterpret_cast<const uint4*>(w1_ptr + (k0 + 64)));
    }
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
      const int row = row_base + p * 8 + r;
      uint4 a = make_uint4(0, 0, 0, 0), b = a;
      if (row < m) {
        const half* x_row = x + static_cast<size_t>(row) * K + k0 + split * 16;
        a = __ldg(reinterpret_cast<const uint4*>(x_row));
        b = __ldg(reinterpret_cast<const uint4*>(x_row + 8));
      }
      GDN_MMA(acc[p], a.x, a.y, lo.x, lo.y);
      GDN_MMA(acc[p], a.z, a.w, lo.z, lo.w);
      GDN_MMA(acc[p], b.x, b.y, hi.x, hi.y);
      GDN_MMA(acc[p], b.z, b.w, hi.z, hi.w);
    }
    __syncwarp();
    u0 = u0_n;
    u1 = u1_n;
  }
  const int base = lane & ~12;
#pragma unroll
  for (int p = 0; p < Groups; ++p) {
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      float value = __shfl_sync(0xffffffff, acc[p][i], base);
#pragma unroll
      for (int s = 1; s < 4; ++s) {
        value = __fadd_rn(value,
                          __shfl_sync(0xffffffff, acc[p][i], base | (s << 2)));
      }
      if (split == 0) sm.red[warp][rr][cc] = value;
    }
    __syncthreads();
    if (threadIdx.x < 64) {
      const int rr = threadIdx.x >> 3, cc = threadIdx.x & 7;
      const int grow = row_base + p * 8 + rr;
      if (grow < m) {
        float sum = sm.red[0][rr][cc];
#pragma unroll
        for (int k = 1; k < KSplit; ++k)
          sum = __fadd_rn(sum, sm.red[k][rr][cc]);
        output[static_cast<size_t>(grow) * N + col_base + cc] =
            __float2half_rn(sum);
      }
    }
  }
}

// 100% FP16 lossless 8-warp software-pipelined GDN input projection for M <= 8.
template <int K = 2560, int QKVZ_TILES = 128, int QKV_TILES = 80,
          int QKV_N = 2560, int Z_N = 1536, int BA_TILES = 3, int B_N = 12>
__global__ __launch_bounds__(256, 2) void gdn_input_8w_packed_m8_kernel(
    const half* __restrict__ x, const half* __restrict__ qw,
    const half* __restrict__ bw, half* __restrict__ qkv, half* __restrict__ z,
    half* __restrict__ b_out, half* __restrict__ a_out, int m) {
  constexpr int kGroups = K / 16;
  constexpr int kWarpGroups = kGroups / 8;
  constexpr int kQuadGroups = kGroups / 4;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const bool act_row = (r < m);
  const half* x_row = act_row ? (x + static_cast<size_t>(r) * K) : nullptr;
  float acc[8] = {};

  if (blockIdx.x < QKVZ_TILES) {
    __shared__ float smem[8][8][33];
    const int tile = blockIdx.x;
    const int col = quad * 8 + r;
    const half* w = qw + static_cast<size_t>(tile) * K * 32;
    const int g0 = warp * kWarpGroups;
    uint4 lo = __ldcs(reinterpret_cast<const uint4*>(w + (g0 * 64 + col) * 8));
    uint4 hi =
        __ldcs(reinterpret_cast<const uint4*>(w + (g0 * 64 + 32 + col) * 8));
#pragma unroll 4
    for (int ks = 0; ks < kWarpGroups; ++ks) {
      const int g = g0 + ks;
      uint4 lo_n = lo, hi_n = hi;
      if (ks + 1 < kWarpGroups) {
        lo_n = __ldcs(
            reinterpret_cast<const uint4*>(w + ((g + 1) * 64 + col) * 8));
        hi_n = __ldcs(
            reinterpret_cast<const uint4*>(w + ((g + 1) * 64 + 32 + col) * 8));
      }
      uint4 a = make_uint4(0, 0, 0, 0), b = a;
      if (act_row) {
        a = __ldg(reinterpret_cast<const uint4*>(x_row + g * 16));
        b = __ldg(reinterpret_cast<const uint4*>(x_row + g * 16 + 8));
      }
      GDN_MMA(acc, a.x, a.y, lo.x, lo.y);
      GDN_MMA(acc, a.z, a.w, lo.z, lo.w);
      GDN_MMA(acc, b.x, b.y, hi.x, hi.y);
      GDN_MMA(acc, b.z, b.w, hi.z, hi.w);
      lo = lo_n;
      hi = hi_n;
    }
    const int c_base = quad * 8 + (((lane >> 1) & 1) << 1);
    const int rw_a = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int rw_b = rw_a | 2;
    smem[warp][rw_a][c_base] = acc[0];
    smem[warp][rw_a][c_base + 1] = acc[1];
    smem[warp][rw_b][c_base] = acc[2];
    smem[warp][rw_b][c_base + 1] = acc[3];
    smem[warp][rw_a][c_base + 4] = acc[4];
    smem[warp][rw_a][c_base + 5] = acc[5];
    smem[warp][rw_b][c_base + 4] = acc[6];
    smem[warp][rw_b][c_base + 5] = acc[7];
    __syncthreads();
    if (warp < m) {
      float s0 = __fadd_rn(__fadd_rn(smem[0][warp][lane], smem[1][warp][lane]),
                           __fadd_rn(smem[2][warp][lane], smem[3][warp][lane]));
      float s1 = __fadd_rn(__fadd_rn(smem[4][warp][lane], smem[5][warp][lane]),
                           __fadd_rn(smem[6][warp][lane], smem[7][warp][lane]));
      const half value = __float2half_rn(__fadd_rn(s0, s1));
      const int outcol = tile * 32 + lane;
      if (tile < QKV_TILES)
        qkv[static_cast<size_t>(warp) * QKV_N + outcol] = value;
      else
        z[static_cast<size_t>(warp) * Z_N + outcol - QKV_N] = value;
    }
  } else if (warp < BA_TILES) {
    const int ba_tile = warp;
    const int split = quad;
    const int col = ba_tile * 8 + r;
#pragma unroll 8
    for (int g = split * kQuadGroups; g < (split + 1) * kQuadGroups; ++g) {
      const uint4 lo = *reinterpret_cast<const uint4*>(bw + (g * 64 + col) * 8);
      const uint4 hi =
          *reinterpret_cast<const uint4*>(bw + (g * 64 + 32 + col) * 8);
      uint4 a = make_uint4(0, 0, 0, 0), b = a;
      if (act_row) {
        a = __ldg(reinterpret_cast<const uint4*>(x_row + g * 16));
        b = __ldg(reinterpret_cast<const uint4*>(x_row + g * 16 + 8));
      }
      GDN_MMA(acc, a.x, a.y, lo.x, lo.y);
      GDN_MMA(acc, a.z, a.w, lo.z, lo.w);
      GDN_MMA(acc, b.x, b.y, hi.x, hi.y);
      GDN_MMA(acc, b.z, b.w, hi.z, hi.w);
    }
    const int base = lane & ~12;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int cc =
          ba_tile * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      float value = __shfl_sync(0xffffffff, acc[i], base);
#pragma unroll
      for (int s = 1; s < 4; ++s) {
        value =
            __fadd_rn(value, __shfl_sync(0xffffffff, acc[i], base | (s << 2)));
      }
      if (split == 0 && rr < m) {
        if (cc < B_N)
          b_out[rr * B_N + cc] = __float2half_rn(value);
        else
          a_out[rr * B_N + cc - B_N] = __float2half_rn(value);
      }
    }
  }
}

// 100% FP16 lossless 8-warp software-pipelined QSA input projection for M <= 8.
template <int K = 2560, int QKV_TILES = 112, int IDX_TILES = 20>
__global__ __launch_bounds__(256, 2) void qsa_input_8w_packed_m8_kernel(
    const half* __restrict__ x, const half* __restrict__ qw,
    const half* __restrict__ iw, half* __restrict__ qkv,
    half* __restrict__ idx_qk, int m) {
  constexpr int kGroups = K / 16;
  constexpr int kWarpGroups = kGroups / 8;
  constexpr int kQkvOut = QKV_TILES * 32;
  constexpr int kIdxOut = IDX_TILES * 32;
  __shared__ float smem[8][8][33];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const bool is_idx = blockIdx.x >= QKV_TILES;
  const int tile = is_idx ? (blockIdx.x - QKV_TILES) : blockIdx.x;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int col = quad * 8 + r;
  const bool act_row = (r < m);
  const half* x_row = act_row ? (x + static_cast<size_t>(r) * K) : nullptr;
  const half* w = (is_idx ? iw : qw) + static_cast<size_t>(tile) * K * 32;
  float acc[8] = {};
  const int g0 = warp * kWarpGroups;
  uint4 lo = __ldcs(reinterpret_cast<const uint4*>(w + (g0 * 64 + col) * 8));
  uint4 hi =
      __ldcs(reinterpret_cast<const uint4*>(w + (g0 * 64 + 32 + col) * 8));
#pragma unroll 4
  for (int ks = 0; ks < kWarpGroups; ++ks) {
    const int g = g0 + ks;
    uint4 lo_n = lo, hi_n = hi;
    if (ks + 1 < kWarpGroups) {
      lo_n =
          __ldcs(reinterpret_cast<const uint4*>(w + ((g + 1) * 64 + col) * 8));
      hi_n = __ldcs(
          reinterpret_cast<const uint4*>(w + ((g + 1) * 64 + 32 + col) * 8));
    }
    uint4 a = make_uint4(0, 0, 0, 0), b = a;
    if (act_row) {
      a = __ldg(reinterpret_cast<const uint4*>(x_row + g * 16));
      b = __ldg(reinterpret_cast<const uint4*>(x_row + g * 16 + 8));
    }
    GDN_MMA(acc, a.x, a.y, lo.x, lo.y);
    GDN_MMA(acc, a.z, a.w, lo.z, lo.w);
    GDN_MMA(acc, b.x, b.y, hi.x, hi.y);
    GDN_MMA(acc, b.z, b.w, hi.z, hi.w);
    lo = lo_n;
    hi = hi_n;
  }
  const int c_base = quad * 8 + (((lane >> 1) & 1) << 1);
  const int rw_a = ((lane & 16) ? 4 : 0) | (lane & 1);
  const int rw_b = rw_a | 2;
  smem[warp][rw_a][c_base] = acc[0];
  smem[warp][rw_a][c_base + 1] = acc[1];
  smem[warp][rw_b][c_base] = acc[2];
  smem[warp][rw_b][c_base + 1] = acc[3];
  smem[warp][rw_a][c_base + 4] = acc[4];
  smem[warp][rw_a][c_base + 5] = acc[5];
  smem[warp][rw_b][c_base + 4] = acc[6];
  smem[warp][rw_b][c_base + 5] = acc[7];
  __syncthreads();
  if (warp < m) {
    float s0 = __fadd_rn(__fadd_rn(smem[0][warp][lane], smem[1][warp][lane]),
                         __fadd_rn(smem[2][warp][lane], smem[3][warp][lane]));
    float s1 = __fadd_rn(__fadd_rn(smem[4][warp][lane], smem[5][warp][lane]),
                         __fadd_rn(smem[6][warp][lane], smem[7][warp][lane]));
    half* dst = is_idx ? idx_qk : qkv;
    const int out_stride = is_idx ? kIdxOut : kQkvOut;
    dst[static_cast<size_t>(warp) * out_stride + tile * 32 + lane] =
        __float2half_rn(__fadd_rn(s0, s1));
  }
}

// Zero-wave-tail Split-K=4 L2-resident scratch for Qwen4 H=2048 GDN & QSA
// input projections (384/400 CTAs x 2 warps on 80 SMs -> single 12 MiB weight
// read across M=2..40 with zero register spills and near-HBM-roofline speed).
static __device__ float g_in_splitk4_buf[4][64][3200];
static __device__ unsigned g_in_splitk4_done[128];

template <int Groups>
__global__ __launch_bounds__(64, 8) void gdn_input_splitk4_h2048_kernel(
    const half* __restrict__ x, const half* __restrict__ qw,
    const half* __restrict__ bw, half* __restrict__ qkv, half* __restrict__ z,
    half* __restrict__ b_out, half* __restrict__ a_out, int m) {
  constexpr int K = 2048;
  constexpr int kQkvzTiles = 96;
  constexpr int kQkvTiles = 64;
  constexpr int kQkvN = 2048;
  constexpr int kZN = 1024;
  constexpr int kBN = 8;
  constexpr int kSplitGroups = 32;  // 128 / 4
  constexpr int kWarpGroups = 16;   // 32 / 2
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int tile = blockIdx.x;
  const int k_split = blockIdx.y;

  if (tile < kQkvzTiles) {
    __shared__ float smem[2][8][33];
    __shared__ bool is_last;
    const int col = quad * 8 + r;
    const half* w = qw + static_cast<size_t>(tile) * K * 32;
    float acc[Groups][8] = {};
    const int g0 = k_split * kSplitGroups + warp * kWarpGroups;
    uint4 lo = __ldcs(reinterpret_cast<const uint4*>(w + (g0 * 64 + col) * 8));
    uint4 hi =
        __ldcs(reinterpret_cast<const uint4*>(w + (g0 * 64 + 32 + col) * 8));
#pragma unroll 4
    for (int ks = 0; ks < kWarpGroups; ++ks) {
      const int g = g0 + ks;
      uint4 lo_n = lo, hi_n = hi;
      if (ks + 1 < kWarpGroups) {
        lo_n = __ldcs(
            reinterpret_cast<const uint4*>(w + ((g + 1) * 64 + col) * 8));
        hi_n = __ldcs(
            reinterpret_cast<const uint4*>(w + ((g + 1) * 64 + 32 + col) * 8));
      }
#pragma unroll
      for (int p = 0; p < Groups; ++p) {
        const int row = p * 8 + r;
        uint4 a = make_uint4(0, 0, 0, 0), b = a;
        if (row < m) {
          const half* input = x + static_cast<size_t>(row) * K + g * 16;
          a = __ldg(reinterpret_cast<const uint4*>(input));
          b = __ldg(reinterpret_cast<const uint4*>(input + 8));
        }
        GDN_MMA(acc[p], a.x, a.y, lo.x, lo.y);
        GDN_MMA(acc[p], a.z, a.w, lo.z, lo.w);
        GDN_MMA(acc[p], b.x, b.y, hi.x, hi.y);
        GDN_MMA(acc[p], b.z, b.w, hi.z, hi.w);
      }
      lo = lo_n;
      hi = hi_n;
    }
    const int c_base = quad * 8 + (((lane >> 1) & 1) << 1);
    const int rw_a = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int rw_b = rw_a | 2;
    const int outcol = tile * 32 + lane;
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
      if (p > 0) __syncthreads();
      smem[warp][rw_a][c_base] = acc[p][0];
      smem[warp][rw_a][c_base + 1] = acc[p][1];
      smem[warp][rw_b][c_base] = acc[p][2];
      smem[warp][rw_b][c_base + 1] = acc[p][3];
      smem[warp][rw_a][c_base + 4] = acc[p][4];
      smem[warp][rw_a][c_base + 5] = acc[p][5];
      smem[warp][rw_b][c_base + 4] = acc[p][6];
      smem[warp][rw_b][c_base + 5] = acc[p][7];
      __syncthreads();
#pragma unroll
      for (int rr_loc = warp; rr_loc < 8; rr_loc += 2) {
        const int rr = p * 8 + rr_loc;
        if (rr < m) {
          g_in_splitk4_buf[k_split][rr][outcol] =
              __fadd_rn(smem[0][rr_loc][lane], smem[1][rr_loc][lane]);
        }
      }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
      unsigned prev = atomicAdd(&g_in_splitk4_done[tile], 1u);
      is_last = (prev == 3u);
      if (is_last) g_in_splitk4_done[tile] = 0u;
    }
    __syncthreads();
    if (!is_last) return;
    for (int rr = warp; rr < m; rr += 2) {
      const float s0 = __ldcg(&g_in_splitk4_buf[0][rr][outcol]);
      const float s1 = __ldcg(&g_in_splitk4_buf[1][rr][outcol]);
      const float s2 = __ldcg(&g_in_splitk4_buf[2][rr][outcol]);
      const float s3 = __ldcg(&g_in_splitk4_buf[3][rr][outcol]);
      const half val =
          __float2half_rn(__fadd_rn(__fadd_rn(s0, s1), __fadd_rn(s2, s3)));
      if (tile < kQkvTiles)
        qkv[static_cast<size_t>(rr) * kQkvN + outcol] = val;
      else
        z[static_cast<size_t>(rr) * kZN + outcol - kQkvN] = val;
    }
  } else if (k_split == 0) {
    const int ba_tile = warp;  // 0, 1
    const int split = quad;
    const int col = ba_tile * 8 + r;
    float acc[Groups][8] = {};
#pragma unroll 4
    for (int g = split * 32; g < (split + 1) * 32; ++g) {
      const uint4 lo = *reinterpret_cast<const uint4*>(bw + (g * 64 + col) * 8);
      const uint4 hi =
          *reinterpret_cast<const uint4*>(bw + (g * 64 + 32 + col) * 8);
#pragma unroll
      for (int p = 0; p < Groups; ++p) {
        const int row = p * 8 + r;
        uint4 a = make_uint4(0, 0, 0, 0), b = a;
        if (row < m) {
          const half* input = x + static_cast<size_t>(row) * K + g * 16;
          a = __ldg(reinterpret_cast<const uint4*>(input));
          b = __ldg(reinterpret_cast<const uint4*>(input + 8));
        }
        GDN_MMA(acc[p], a.x, a.y, lo.x, lo.y);
        GDN_MMA(acc[p], a.z, a.w, lo.z, lo.w);
        GDN_MMA(acc[p], b.x, b.y, hi.x, hi.y);
        GDN_MMA(acc[p], b.z, b.w, hi.z, hi.w);
      }
    }
    const int base = lane & ~12;
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int rr = p * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
        const int cc = ba_tile * 8 +
                       ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        float value = __shfl_sync(0xffffffff, acc[p][i], base);
#pragma unroll
        for (int s = 1; s < 4; ++s) {
          value = __fadd_rn(
              value, __shfl_sync(0xffffffff, acc[p][i], base | (s << 2)));
        }
        if (split == 0 && rr < m) {
          if (cc < kBN)
            b_out[rr * kBN + cc] = __float2half_rn(value);
          else
            a_out[rr * kBN + cc - kBN] = __float2half_rn(value);
        }
      }
    }
  }
}

#undef GDN_MMA

void dense_batch(torch::Tensor output, torch::Tensor x, torch::Tensor weight) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(0) >= 2 && x.size(0) <= 64,
              "Qwen3.8 dense batch requires CUDA M2..64");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0, "SM70 required");
  for (const auto& t : {output, x, weight}) {
    TORCH_CHECK(t.is_cuda() && t.device() == x.device() && t.is_contiguous() &&
                    t.scalar_type() == at::kHalf &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                "Qwen3.8 dense batch requires aligned contiguous FP16");
  }
  TORCH_CHECK(weight.dim() == 2 && output.dim() == 2 &&
                  weight.size(1) == x.size(1) && output.size(0) == x.size(0) &&
                  output.size(1) == weight.size(0),
              "Qwen3.8 dense batch shape mismatch");
  const int m = x.size(0), n = weight.size(0), k = x.size(1);
  const bool router = n == 512 && k == 2560;
  // Qwen4-35B-A3B router: 256 experts over the full 2048 hidden width.
  const bool router_2048 = n == 256 && k == 2048;
  const bool attention_output = n == 2560 && k == 1536;
  // Qwen4-35B-A3B TP4 GDN output projection: 8 value heads x 128 -> 2048.
  const bool gdn_output_2048 = n == 2048 && k == 1024;
  TORCH_CHECK(router || router_2048 || attention_output || gdn_output_2048,
              "Qwen3.8 dense batch supports only router/output projections");
  const auto* input = reinterpret_cast<const half*>(x.data_ptr());
  const auto* w = reinterpret_cast<const half*>(weight.data_ptr());
  auto* out = reinterpret_cast<half*>(output.data_ptr());
  const dim3 grid(n / 8, (m + 7) / 8);
  if (router)
    dense_batch_kernel<2560><<<grid, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
        input, w, out, m, n);
  else if (router_2048)
    dense_batch_kernel<2048><<<grid, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
        input, w, out, m, n);
  else if (gdn_output_2048)
    dense_batch_kernel<1024><<<grid, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
        input, w, out, m, n);
  else if (m >= 3 && m <= 8)
    dense_batch_out_kernel<1>
        <<<80, 128, 0, at::cuda::getCurrentCUDAStream()>>>(input, w, out, m);
  else if (m >= 9 && m <= 16)
    dense_batch_out_kernel<2>
        <<<80, 128, 0, at::cuda::getCurrentCUDAStream()>>>(input, w, out, m);
  // M17..64: 32-row CTA rows (row offset blockIdx.y * 32) in one launch;
  // each row keeps the M3..16 arithmetic.
  else if (m >= 17)
    dense_batch_out_kernel<4>
        <<<dim3(80, (m + 31) / 32), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
            input, w, out, m);
  else
    dense_batch_kernel<1536><<<grid, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
        input, w, out, m, n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gdn_input_batch(torch::Tensor qkv, torch::Tensor z, torch::Tensor b,
                     torch::Tensor a, torch::Tensor x, torch::Tensor qw,
                     torch::Tensor bw) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(1) == 2560 &&
                  x.size(0) >= 2 && x.size(0) <= 16,
              "Qwen3.8 batched GDN requires CUDA [2..16, 2560] input");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major == 7 && properties->minor == 0,
              "Qwen3.8 batched GDN is SM70 only");
  for (const auto& t : {qkv, z, b, a, x, qw, bw}) {
    TORCH_CHECK(t.is_cuda() && t.device() == x.device() && t.is_contiguous() &&
                    t.scalar_type() == at::kHalf,
                "Qwen3.8 batched GDN requires same-device contiguous FP16");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                "Qwen3.8 batched GDN requires 16-byte aligned storage");
  }
  const bool packed = qw.sizes() == at::IntArrayRef({128, 160, 2, 32, 8}) &&
                      bw.sizes() == at::IntArrayRef({1, 160, 2, 32, 8});
  const bool row_major = qw.sizes() == at::IntArrayRef({4096, 2560}) &&
                         bw.sizes() == at::IntArrayRef({24, 2560});
  TORCH_CHECK(packed || row_major, "Invalid Qwen3.8 GDN weight geometry");
  const int m = x.size(0);
  TORCH_CHECK(qkv.sizes() == at::IntArrayRef({m, 2560}) &&
                  z.sizes() == at::IntArrayRef({m, 1536}) &&
                  b.sizes() == at::IntArrayRef({m, 12}) &&
                  a.sizes() == at::IntArrayRef({m, 12}),
              "Invalid Qwen3.8 GDN output geometry");
  const bool paired = row_major && m > 8;
  const auto kernel = packed ? gdn_input_batch_kernel<true>
                             : (paired ? gdn_input_batch_kernel<false, true>
                                       : gdn_input_batch_kernel<false>);
  kernel<<<dim3(129, paired ? 1 : (m + 7) / 8), 128, 0,
           at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(x.data_ptr()),
      reinterpret_cast<const half*>(qw.data_ptr()),
      reinterpret_cast<const half*>(bw.data_ptr()),
      reinterpret_cast<half*>(qkv.data_ptr()),
      reinterpret_cast<half*>(z.data_ptr()),
      reinterpret_cast<half*>(b.data_ptr()),
      reinterpret_cast<half*>(a.data_ptr()), m);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void router_batch(torch::Tensor output, torch::Tensor x, torch::Tensor packed) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(0) >= 2 &&
                  x.size(0) <= 16 && x.size(1) == 2560,
              "SM70 batch router requires M2..16, K2560");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0, "SM70 required");
  for (const auto& t : {output, x, packed})
    TORCH_CHECK(t.is_cuda() && t.device() == x.device() && t.is_contiguous() &&
                    t.scalar_type() == at::kHalf &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                "Batch router requires aligned contiguous FP16 storage");
  TORCH_CHECK(packed.sizes() == at::IntArrayRef({64, 40, 2, 4, 8, 8}) &&
                  output.sizes() == at::IntArrayRef({x.size(0), 512}),
              "Invalid batch router geometry");
  router_split_quad_kernel<40><<<dim3(64, (x.size(0) + 7) / 8), 32, 0,
                                 at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(x.data_ptr()),
      reinterpret_cast<const half*>(packed.data_ptr()),
      reinterpret_cast<half*>(output.data_ptr()), x.size(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void shared_up_batch(torch::Tensor output, torch::Tensor partial,
                     torch::Tensor x, torch::Tensor packed) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 &&
                  (x.size(0) == 5 || x.size(0) == 10) && x.size(1) == 2560,
              "Shared expert batch projection requires M5/M10, K2560");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0, "SM70 required");
  for (const auto& t : {output, partial, x, packed})
    TORCH_CHECK(t.is_cuda() && t.device() == x.device() && t.is_contiguous() &&
                    t.scalar_type() == at::kHalf &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                "Shared expert batch requires aligned contiguous FP16 storage");
  const int m = x.size(0);
  TORCH_CHECK(packed.sizes() == at::IntArrayRef({10, 160, 2, 32, 8}) &&
                  partial.sizes() == at::IntArrayRef({8, m, 320}) &&
                  output.sizes() == at::IntArrayRef({m, 160}),
              "Invalid shared expert batch geometry");
  const auto stream = at::cuda::getCurrentCUDAStream();
  shared_up_batch_kernel<<<dim3(10, (m + 7) / 8, 8), 32, 0, stream>>>(
      reinterpret_cast<const half*>(x.data_ptr()),
      reinterpret_cast<const half*>(packed.data_ptr()),
      reinterpret_cast<half*>(partial.data_ptr()), m);
  shared_up_reduce_silu_kernel<<<(m * 160 + 127) / 128, 128, 0, stream>>>(
      reinterpret_cast<const half*>(partial.data_ptr()),
      reinterpret_cast<half*>(output.data_ptr()), m);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void shared_gate_mul(torch::Tensor output, torch::Tensor logits,
                     torch::Tensor source) {
  TORCH_CHECK(source.is_cuda() && source.dim() == 2 &&
                  (source.size(0) == 5 || source.size(0) == 10) &&
                  source.size(1) == 2560,
              "Shared gate epilogue requires M5/M10, N2560");
  const c10::cuda::CUDAGuard guard(source.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0, "SM70 required");
  for (const auto& t : {output, logits, source})
    TORCH_CHECK(t.is_cuda() && t.device() == source.device() &&
                    t.is_contiguous() && t.scalar_type() == at::kHalf,
                "Shared gate requires contiguous FP16 storage");
  const int m = source.size(0);
  TORCH_CHECK(output.sizes() == source.sizes() &&
                  logits.sizes() == at::IntArrayRef({m, 1}),
              "Invalid shared gate geometry");
  shared_gate_mul_kernel<<<(m * 2560 + 127) / 128, 128, 0,
                           at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(logits.data_ptr()),
      reinterpret_cast<const half*>(source.data_ptr()),
      reinterpret_cast<half*>(output.data_ptr()), m);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dense_batch_out_2048(torch::Tensor output, torch::Tensor x,
                          torch::Tensor weight) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(0) >= 2 && x.size(0) <= 64,
              "Qwen4 output projection requires CUDA M2..64");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0, "SM70 required");
  for (const auto& t : {output, x, weight}) {
    TORCH_CHECK(t.is_cuda() && t.device() == x.device() && t.is_contiguous() &&
                    t.scalar_type() == at::kHalf &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                "Qwen3.8 dense batch requires aligned contiguous FP16");
  }
  TORCH_CHECK(weight.dim() == 2 && output.dim() == 2 &&
                  weight.size(1) == x.size(1) && output.size(0) == x.size(0) &&
                  output.size(1) == weight.size(0),
              "Qwen3.8 dense batch shape mismatch");
  const int m = x.size(0), n = weight.size(0), k = x.size(1);
  TORCH_CHECK(n == 2048 && k == 1024,
              "Qwen4 output projection requires [2048, 1024] weight");
  const auto* input = reinterpret_cast<const half*>(x.data_ptr());
  const auto* w = reinterpret_cast<const half*>(weight.data_ptr());
  auto* out = reinterpret_cast<half*>(output.data_ptr());
  const auto stream = at::cuda::getCurrentCUDAStream();
  // Weight [2048, 1024] (4 MiB): read once per CTA across all M groups
  // (100% coalesced 128B cache-line loads into smem -> near 5.4 us HBM
  // floor).
  if (m <= 8)
    dense_batch_out_smem_m8_kernel<4, 6, 2048, 1024, 1>
        <<<256, 128, 0, stream>>>(input, w, out, m);
  else if (m <= 16)
    dense_batch_out_smem_m8_kernel<4, 6, 2048, 1024, 2>
        <<<256, 128, 0, stream>>>(input, w, out, m);
  else if (m <= 24)
    dense_batch_out_smem_m8_kernel<4, 5, 2048, 1024, 3>
        <<<256, 128, 0, stream>>>(input, w, out, m);
  else if (m <= 32)
    dense_batch_out_smem_m8_kernel<4, 4, 2048, 1024, 4>
        <<<256, 128, 0, stream>>>(input, w, out, m);
  else if (m <= 40)
    dense_batch_out_smem_m8_kernel<4, 4, 2048, 1024, 5>
        <<<256, 128, 0, stream>>>(input, w, out, m);
  // M41..64: two 24/32-row CTA rows in one launch reuse the M17..32
  // instances, so the second weight pass is served from L2.
  else if (m <= 48)
    dense_batch_out_smem_m8_kernel<4, 5, 2048, 1024, 3>
        <<<dim3(256, 2), 128, 0, stream>>>(input, w, out, m);
  else
    dense_batch_out_smem_m8_kernel<4, 4, 2048, 1024, 4>
        <<<dim3(256, 2), 128, 0, stream>>>(input, w, out, m);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gdn_input_mtp_batch(torch::Tensor qkv, torch::Tensor z, torch::Tensor b,
                         torch::Tensor a, torch::Tensor x, torch::Tensor qw,
                         torch::Tensor bw) {
  const int k = x.size(1);
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && (k == 2560 || k == 2048) &&
                  x.size(0) >= 2 && x.size(0) <= 64,
              "Qwen3.8/4 MTP batched GDN requires CUDA [2..64, 2048|2560]");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major == 7 && properties->minor == 0,
              "Qwen3.8 MTP batched GDN is SM70 only");
  for (const auto& t : {qkv, z, b, a, x, qw, bw}) {
    TORCH_CHECK(t.is_cuda() && t.device() == x.device() && t.is_contiguous() &&
                    t.scalar_type() == at::kHalf &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                "Qwen3.8 MTP batched GDN requires 16B-aligned FP16");
  }
  const int m = x.size(0);
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (k == 2560) {
    TORCH_CHECK(qw.sizes() == at::IntArrayRef({128, 160, 2, 32, 8}) &&
                    bw.sizes() == at::IntArrayRef({1, 160, 2, 32, 8}),
                "Invalid Qwen3.8 packed GDN weight geometry");
    TORCH_CHECK(qkv.sizes() == at::IntArrayRef({m, 2560}) &&
                    z.sizes() == at::IntArrayRef({m, 1536}) &&
                    b.sizes() == at::IntArrayRef({m, 12}) &&
                    a.sizes() == at::IntArrayRef({m, 12}),
                "Invalid Qwen3.8 GDN output geometry");
    auto launch = [&](auto groups_tag, int row_blocks) {
      constexpr int G = decltype(groups_tag)::value;
      gdn_input_split4_packed_kernel<G, 2560, 128, 80, 2560, 1536, 3, 12>
          <<<dim3(129, row_blocks), 128, 0, stream>>>(
              reinterpret_cast<const half*>(x.data_ptr()),
              reinterpret_cast<const half*>(qw.data_ptr()),
              reinterpret_cast<const half*>(bw.data_ptr()),
              reinterpret_cast<half*>(qkv.data_ptr()),
              reinterpret_cast<half*>(z.data_ptr()),
              reinterpret_cast<half*>(b.data_ptr()),
              reinterpret_cast<half*>(a.data_ptr()), m);
    };
    if (m <= 8)
      gdn_input_8w_packed_m8_kernel<2560, 128, 80, 2560, 1536, 3, 12>
          <<<dim3(129, 1), 256, 0, stream>>>(
              reinterpret_cast<const half*>(x.data_ptr()),
              reinterpret_cast<const half*>(qw.data_ptr()),
              reinterpret_cast<const half*>(bw.data_ptr()),
              reinterpret_cast<half*>(qkv.data_ptr()),
              reinterpret_cast<half*>(z.data_ptr()),
              reinterpret_cast<half*>(b.data_ptr()),
              reinterpret_cast<half*>(a.data_ptr()), m);
    else if (m <= 16)
      launch(std::integral_constant<int, 2>{}, 1);
    else if (m <= 24)
      launch(std::integral_constant<int, 3>{}, 1);
    else if (m <= 32)
      launch(std::integral_constant<int, 4>{}, 1);
    else if (m <= 40)
      launch(std::integral_constant<int, 5>{}, 1);
    else
      launch(std::integral_constant<int, 4>{}, 2);
  } else if (qkv.size(1) == 4096) {
    TORCH_CHECK(qw.sizes() == at::IntArrayRef({192, 128, 2, 32, 8}) &&
                    bw.sizes() == at::IntArrayRef({1, 128, 2, 32, 8}),
                "Invalid Qwen4 TP2 packed GDN weight geometry");
    TORCH_CHECK(qkv.sizes() == at::IntArrayRef({m, 4096}) &&
                    z.sizes() == at::IntArrayRef({m, 2048}) &&
                    b.sizes() == at::IntArrayRef({m, 16}) &&
                    a.sizes() == at::IntArrayRef({m, 16}),
                "Invalid Qwen4 TP2 GDN output geometry");
    // 1CatAI/1Cat-vLLM#1701: split K within each CTA. This shard does not
    // use the TP4 cross-CTA Split-K scratch, which stays sized for TP4.
    auto launch = [&](auto groups_tag, int row_blocks) {
      constexpr int G = decltype(groups_tag)::value;
      gdn_input_split4_packed_kernel<G, 2048, 192, 128, 4096, 2048, 4, 16>
          <<<dim3(193, row_blocks), 128, 0, stream>>>(
              reinterpret_cast<const half*>(x.data_ptr()),
              reinterpret_cast<const half*>(qw.data_ptr()),
              reinterpret_cast<const half*>(bw.data_ptr()),
              reinterpret_cast<half*>(qkv.data_ptr()),
              reinterpret_cast<half*>(z.data_ptr()),
              reinterpret_cast<half*>(b.data_ptr()),
              reinterpret_cast<half*>(a.data_ptr()), m);
    };
    if (m <= 8)
      launch(std::integral_constant<int, 1>{}, 1);
    else if (m <= 16)
      launch(std::integral_constant<int, 2>{}, 1);
    else if (m <= 24)
      launch(std::integral_constant<int, 3>{}, 1);
    else
      launch(std::integral_constant<int, 4>{}, (m + 31) / 32);
  } else {
    TORCH_CHECK(qw.sizes() == at::IntArrayRef({96, 128, 2, 32, 8}) &&
                    bw.sizes() == at::IntArrayRef({1, 128, 2, 32, 8}),
                "Invalid Qwen4 packed GDN weight geometry");
    TORCH_CHECK(qkv.sizes() == at::IntArrayRef({m, 2048}) &&
                    z.sizes() == at::IntArrayRef({m, 1024}) &&
                    b.sizes() == at::IntArrayRef({m, 8}) &&
                    a.sizes() == at::IntArrayRef({m, 8}),
                "Invalid Qwen4 GDN output geometry");
    auto launch4 = [&](auto groups_tag, int row_blocks) {
      constexpr int G = decltype(groups_tag)::value;
      gdn_input_split4_packed_kernel<G, 2048, 96, 64, 2048, 1024, 2, 8, 4>
          <<<dim3(97, row_blocks), 128, 0, stream>>>(
              reinterpret_cast<const half*>(x.data_ptr()),
              reinterpret_cast<const half*>(qw.data_ptr()),
              reinterpret_cast<const half*>(bw.data_ptr()),
              reinterpret_cast<half*>(qkv.data_ptr()),
              reinterpret_cast<half*>(z.data_ptr()),
              reinterpret_cast<half*>(b.data_ptr()),
              reinterpret_cast<half*>(a.data_ptr()), m);
    };
    auto launch8 = [&](auto groups_tag, int row_blocks) {
      constexpr int G = decltype(groups_tag)::value;
      gdn_input_split4_packed_kernel<G, 2048, 96, 64, 2048, 1024, 2, 8, 8>
          <<<dim3(97, row_blocks), 256, 0, stream>>>(
              reinterpret_cast<const half*>(x.data_ptr()),
              reinterpret_cast<const half*>(qw.data_ptr()),
              reinterpret_cast<const half*>(bw.data_ptr()),
              reinterpret_cast<half*>(qkv.data_ptr()),
              reinterpret_cast<half*>(z.data_ptr()),
              reinterpret_cast<half*>(b.data_ptr()),
              reinterpret_cast<half*>(a.data_ptr()), m);
    };
    auto launch_sk4 = [&](auto groups_tag) {
      constexpr int G = decltype(groups_tag)::value;
      gdn_input_splitk4_h2048_kernel<G><<<dim3(97, 4), 64, 0, stream>>>(
          reinterpret_cast<const half*>(x.data_ptr()),
          reinterpret_cast<const half*>(qw.data_ptr()),
          reinterpret_cast<const half*>(bw.data_ptr()),
          reinterpret_cast<half*>(qkv.data_ptr()),
          reinterpret_cast<half*>(z.data_ptr()),
          reinterpret_cast<half*>(b.data_ptr()),
          reinterpret_cast<half*>(a.data_ptr()), m);
    };
    if (m <= 8)
      launch_sk4(std::integral_constant<int, 1>{});
    else if (m <= 16)
      launch_sk4(std::integral_constant<int, 2>{});
    else if (m <= 24)
      launch_sk4(std::integral_constant<int, 3>{});
    else if (m <= 32)
      launch8(std::integral_constant<int, 2>{}, 2);
    else if (m <= 40)
      launch4(std::integral_constant<int, 3>{}, 2);
    else
      launch4(std::integral_constant<int, 4>{}, 2);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void qsa_input_mtp_batch(torch::Tensor qkv, torch::Tensor idx_qk,
                         torch::Tensor x, torch::Tensor qw, torch::Tensor iw) {
  const int k = x.size(1);
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && (k == 2560 || k == 2048) &&
                  x.size(0) >= 2 && x.size(0) <= 64,
              "Qwen3.8/4 MTP batched QSA requires CUDA [2..64, 2048|2560]");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major == 7 && properties->minor == 0,
              "Qwen3.8 MTP batched QSA is SM70 only");
  for (const auto& t : {qkv, idx_qk, x, qw, iw}) {
    TORCH_CHECK(t.is_cuda() && t.device() == x.device() && t.is_contiguous() &&
                    t.scalar_type() == at::kHalf &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                "Qwen3.8 MTP batched QSA requires 16B-aligned FP16");
  }
  const int m = x.size(0);
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (k == 2560) {
    TORCH_CHECK(qw.sizes() == at::IntArrayRef({112, 160, 2, 32, 8}) &&
                    iw.sizes() == at::IntArrayRef({20, 160, 2, 32, 8}),
                "Invalid Qwen3.8 packed QSA weight geometry");
    TORCH_CHECK(qkv.sizes() == at::IntArrayRef({m, 3584}) &&
                    idx_qk.sizes() == at::IntArrayRef({m, 640}),
                "Invalid Qwen3.8 QSA output geometry");
    auto launch = [&](auto groups_tag, int row_blocks) {
      constexpr int G = decltype(groups_tag)::value;
      qsa_input_split4_packed_kernel<G, 2560, 112, 20>
          <<<dim3(132, row_blocks), 128, 0, stream>>>(
              reinterpret_cast<const half*>(x.data_ptr()),
              reinterpret_cast<const half*>(qw.data_ptr()),
              reinterpret_cast<const half*>(iw.data_ptr()),
              reinterpret_cast<half*>(qkv.data_ptr()),
              reinterpret_cast<half*>(idx_qk.data_ptr()), m);
    };
    if (m <= 8)
      qsa_input_8w_packed_m8_kernel<2560, 112, 20>
          <<<dim3(132, 1), 256, 0, stream>>>(
              reinterpret_cast<const half*>(x.data_ptr()),
              reinterpret_cast<const half*>(qw.data_ptr()),
              reinterpret_cast<const half*>(iw.data_ptr()),
              reinterpret_cast<half*>(qkv.data_ptr()),
              reinterpret_cast<half*>(idx_qk.data_ptr()), m);
    else if (m <= 16)
      launch(std::integral_constant<int, 2>{}, 1);
    else if (m <= 24)
      launch(std::integral_constant<int, 3>{}, 1);
    else if (m <= 32)
      launch(std::integral_constant<int, 4>{}, 1);
    else if (m <= 40)
      launch(std::integral_constant<int, 5>{}, 1);
    else
      launch(std::integral_constant<int, 4>{}, 2);
  } else {
    // Qwen4 qkv tiles: 80 (TP4, N=2560) or 144 (TP2, N=4608); index is 20.
    const int qkv_tiles = qw.size(0);
    TORCH_CHECK((qkv_tiles == 80 || qkv_tiles == 144) &&
                    qw.sizes() == at::IntArrayRef({qkv_tiles, 128, 2, 32, 8}) &&
                    iw.sizes() == at::IntArrayRef({20, 128, 2, 32, 8}),
                "Invalid Qwen4 packed QSA weight geometry");
    TORCH_CHECK(qkv.sizes() == at::IntArrayRef({m, qkv_tiles * 32}) &&
                    idx_qk.sizes() == at::IntArrayRef({m, 640}),
                "Invalid Qwen4 QSA output geometry");
    auto launch4 = [&](auto groups_tag, int row_blocks) {
      constexpr int G = decltype(groups_tag)::value;
      if (qkv_tiles == 80)
        qsa_input_split4_packed_kernel<G, 2048, 80, 20, 4>
            <<<dim3(100, row_blocks), 128, 0, stream>>>(
                reinterpret_cast<const half*>(x.data_ptr()),
                reinterpret_cast<const half*>(qw.data_ptr()),
                reinterpret_cast<const half*>(iw.data_ptr()),
                reinterpret_cast<half*>(qkv.data_ptr()),
                reinterpret_cast<half*>(idx_qk.data_ptr()), m);
      else
        qsa_input_split4_packed_kernel<G, 2048, 144, 20, 4>
            <<<dim3(164, row_blocks), 128, 0, stream>>>(
                reinterpret_cast<const half*>(x.data_ptr()),
                reinterpret_cast<const half*>(qw.data_ptr()),
                reinterpret_cast<const half*>(iw.data_ptr()),
                reinterpret_cast<half*>(qkv.data_ptr()),
                reinterpret_cast<half*>(idx_qk.data_ptr()), m);
    };
    if (m <= 8)
      launch4(std::integral_constant<int, 1>{}, 1);
    else if (m <= 16)
      launch4(std::integral_constant<int, 2>{}, 1);
    else if (m <= 24)
      launch4(std::integral_constant<int, 3>{}, 1);
    else if (m <= 32)
      launch4(std::integral_constant<int, 4>{}, 1);
    else if (m <= 40)
      launch4(std::integral_constant<int, 5>{}, 1);
    else
      launch4(std::integral_constant<int, 4>{}, 2);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool RowMajor, typename Partial, int HalfTiles = 4>
void launch_router_shared_up_2048(const half* xp, const half* rwp,
                                  const half* swp, half* rop, half* sop, int m,
                                  cudaStream_t stream) {
  constexpr int kCtas = HalfTiles * 16 + 32;
  if (m <= 8)
    router_shared_up_144cta_m8_kernel<RowMajor, Partial, 2048, HalfTiles, 256,
                                      1>
        <<<kCtas, 128, 0, stream>>>(xp, rwp, swp, rop, sop, m);
  else if (m <= 16)
    router_shared_up_144cta_m8_kernel<RowMajor, Partial, 2048, HalfTiles, 256,
                                      2>
        <<<kCtas, 128, 0, stream>>>(xp, rwp, swp, rop, sop, m);
  else if (m <= 32)
    router_shared_up_144cta_m8_kernel<RowMajor, Partial, 2048, HalfTiles, 256,
                                      4>
        <<<kCtas, 128, 0, stream>>>(xp, rwp, swp, rop, sop, m);
  else
    router_shared_up_144cta_m8_kernel<RowMajor, Partial, 2048, HalfTiles, 256,
                                      8>
        <<<kCtas, 128, 0, stream>>>(xp, rwp, swp, rop, sop, m);
}

void router_shared_up_batch_impl(torch::Tensor router_out,
                                 torch::Tensor shared_out, torch::Tensor x,
                                 torch::Tensor rw, torch::Tensor sw,
                                 bool fp32_partials) {
  const int k = static_cast<int>(x.size(1));
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && (k == 2560 || k == 2048) &&
                  x.size(0) >= 1 && x.size(0) <= (k == 2048 ? 64 : 8),
              "Qwen3.8/4 fused router+shared_up requires CUDA [1..8, 2560] or "
              "[1..64, 2048]");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major == 7 && properties->minor == 0,
              "SM70 required");
  for (const auto& t : {router_out, shared_out, x, rw, sw}) {
    TORCH_CHECK(t.is_cuda() && t.device() == x.device() && t.is_contiguous() &&
                    t.scalar_type() == at::kHalf &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                "Expected 16B-aligned contiguous CUDA FP16 tensors");
  }
  const int m = static_cast<int>(x.size(0));
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto* xp = reinterpret_cast<const half*>(x.data_ptr());
  const auto* rwp = reinterpret_cast<const half*>(rw.data_ptr());
  const auto* swp = reinterpret_cast<const half*>(sw.data_ptr());
  auto* rop = reinterpret_cast<half*>(router_out.data_ptr());
  auto* sop = reinterpret_cast<half*>(shared_out.data_ptr());
  if (k == 2560) {
    const bool row_major = rw.sizes() == at::IntArrayRef({512, 2560});
    TORCH_CHECK(
        row_major || rw.sizes() == at::IntArrayRef({64, 40, 2, 4, 8, 8}),
        "Invalid Qwen3.8 router weight geometry");
    TORCH_CHECK(sw.sizes() == at::IntArrayRef({10, 160, 2, 32, 8}),
                "Invalid Qwen3.8 packed shared-up weight geometry");
    TORCH_CHECK(router_out.sizes() == at::IntArrayRef({m, 512}) &&
                    shared_out.sizes() == at::IntArrayRef({m, 160}),
                "Invalid Qwen3.8 fused router+shared_up output geometry");
    if (fp32_partials) {
      if (row_major)
        router_shared_up_144cta_m8_kernel<true, float, 2560, 5, 512>
            <<<144, 128, 0, stream>>>(xp, rwp, swp, rop, sop, m);
      else
        router_shared_up_144cta_m8_kernel<false, float, 2560, 5, 512>
            <<<144, 128, 0, stream>>>(xp, rwp, swp, rop, sop, m);
    } else {
      if (row_major)
        router_shared_up_144cta_m8_kernel<true, half, 2560, 5, 512>
            <<<144, 128, 0, stream>>>(xp, rwp, swp, rop, sop, m);
      else
        router_shared_up_144cta_m8_kernel<false, half, 2560, 5, 512>
            <<<144, 128, 0, stream>>>(xp, rwp, swp, rop, sop, m);
    }
  } else {
    const bool row_major = rw.sizes() == at::IntArrayRef({256, 2048});
    TORCH_CHECK(
        row_major || rw.sizes() == at::IntArrayRef({32, 32, 2, 4, 8, 8}),
        "Invalid Qwen4 router weight geometry");
    const int inter = shared_out.size(1);
    TORCH_CHECK((inter == 128 || (fp32_partials && inter == 256)) &&
                    sw.sizes() == at::IntArrayRef({inter / 16, 128, 2, 32, 8}),
                "Invalid Qwen4 packed shared-up weight geometry");
    TORCH_CHECK(router_out.sizes() == at::IntArrayRef({m, 256}) &&
                    shared_out.sizes() == at::IntArrayRef({m, inter}),
                "Invalid Qwen4 fused router+shared_up output geometry");
    if (inter == 256) {
      if (row_major)
        launch_router_shared_up_2048<true, float, 8>(xp, rwp, swp, rop, sop, m,
                                                     stream);
      else
        launch_router_shared_up_2048<false, float, 8>(xp, rwp, swp, rop, sop, m,
                                                      stream);
    } else if (fp32_partials) {
      if (row_major)
        launch_router_shared_up_2048<true, float>(xp, rwp, swp, rop, sop, m,
                                                  stream);
      else
        launch_router_shared_up_2048<false, float>(xp, rwp, swp, rop, sop, m,
                                                   stream);
    } else {
      if (row_major)
        launch_router_shared_up_2048<true, half>(xp, rwp, swp, rop, sop, m,
                                                 stream);
      else
        launch_router_shared_up_2048<false, half>(xp, rwp, swp, rop, sop, m,
                                                  stream);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void router_shared_up_batch(torch::Tensor router_out, torch::Tensor shared_out,
                            torch::Tensor x, torch::Tensor rw,
                            torch::Tensor sw) {
  router_shared_up_batch_impl(router_out, shared_out, x, rw, sw, false);
}

void router_shared_up_batch_fp32(torch::Tensor router_out,
                                 torch::Tensor shared_out, torch::Tensor x,
                                 torch::Tensor rw, torch::Tensor sw) {
  router_shared_up_batch_impl(router_out, shared_out, x, rw, sw, true);
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C, m) {
  m.def(
      "qwen4_dense_batch_out_sm70_out(Tensor(a!) out, Tensor x, "
      "Tensor weight) -> ()");
  m.def(
      "qwen4_gdn_input_splitk4_sm70_out(Tensor(a!) qkv, Tensor(b!) z, "
      "Tensor(c!) b, Tensor(d!) a, Tensor x, Tensor qw, Tensor bw) -> ()");
  m.def(
      "qwen4_qsa_input_packed_sm70_out(Tensor(a!) qkv, Tensor(b!) idx_qk, "
      "Tensor x, Tensor qw, Tensor iw) -> ()");
  m.def(
      "qwen38_router_shared_up_batch_sm70_out(Tensor(a!) router_out, "
      "Tensor(b!) shared_out, Tensor x, Tensor rw, Tensor sw) -> ()");
  m.def(
      "qwen38_router_shared_up_batch_fp32_sm70_out(Tensor(a!) router_out, "
      "Tensor(b!) shared_out, Tensor x, Tensor rw, Tensor sw) -> ()");
  m.def(
      "qwen38_shared_up_batch_sm70_out(Tensor(a!) out, Tensor(b!) partial, "
      "Tensor x, Tensor packed) -> ()");
  m.def(
      "qwen38_shared_gate_mul_sm70_out(Tensor(a!) out, Tensor logits, "
      "Tensor source) -> ()");
  m.def(
      "qwen38_router_batch_sm70_out(Tensor(a!) out, Tensor x, Tensor packed) "
      "-> ()");
  m.def(
      "qwen38_dense_batch_sm70_out(Tensor(a!) out, Tensor x, Tensor weight) -> "
      "()");
  m.def(
      "qwen38_gdn_input_batch_sm70_out(Tensor(a!) qkv, Tensor(b!) z, "
      "Tensor(c!) b, Tensor(d!) a, Tensor x, Tensor qw, Tensor bw) -> ()");
}
TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("qwen4_dense_batch_out_sm70_out", &dense_batch_out_2048);
  m.impl("qwen4_gdn_input_splitk4_sm70_out", &gdn_input_mtp_batch);
  m.impl("qwen4_qsa_input_packed_sm70_out", &qsa_input_mtp_batch);
  m.impl("qwen38_router_shared_up_batch_sm70_out", &router_shared_up_batch);
  m.impl("qwen38_router_shared_up_batch_fp32_sm70_out",
         &router_shared_up_batch_fp32);
  m.impl("qwen38_shared_up_batch_sm70_out", &shared_up_batch);
  m.impl("qwen38_shared_gate_mul_sm70_out", &shared_gate_mul);
  m.impl("qwen38_router_batch_sm70_out", &router_batch);
  m.impl("qwen38_dense_batch_sm70_out", &dense_batch);
  m.impl("qwen38_gdn_input_batch_sm70_out", &gdn_input_batch);
}
