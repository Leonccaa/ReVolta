// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Adapted from philbert440/hy4-flash-v100 (f3d86c4), Apache-2.0.
// ReVolta keeps only the union path, with fixed W13/W2 splits and clamp.
//
// Hy4-flash TP4 native-g32 AWQ grouped-union MoE kernel for Tesla V100 (sm_70).
//
// Adapted from Leonccaa/ReVolta awq_grouped_decode_sm70.cu (Apache-2.0) and
// awq_qpn_m1_sm70.cu, whose quadpair-N m8n8k4 dataflow is derived from
// dnv2003/v100-skinny (MIT, see adjacent LICENSE.v100-skinny).
//
// Shape contract (Hy4-flash TP4 per-rank routed experts):
//   E = 512 experts, top_k = 16, group_size = 32
//   W13: K = 1536, N = 768 (non-interleaved: [0..384) gate, [384..768) up)
//   W2:  K = 384,  N = 1536
//   SwiGLU with clamp limit 10
//   M = 1..32 tokens (routes = M * 16 <= 512)
//
// Reads the existing prepared TurboMind banks (w13_tm_weight, w13_tm_scales,
// w2_tm_weight, w2_tm_scales) in place with zero repacking and zero second
// weight copy. Supports both 4-byte scale+bias metadata (int32, default) and
// compact 3-byte metadata (uint8).
//
// Four CUDA-graph-capturable launches per MoE layer, zero atomics, zero host
// synchronization, and bit-for-bit row invariance across M = 1..32:
//   1. plan: atomic-free warp-0 __match_any_sync + 512-thread exclusive scan
//      forming the union of active experts and row packs.
//   2. W13 + SwiGLU (+ clamp): grid (12 gate+up tile pairs, max_packs=routes).
//      Inactive pack CTAs exit immediately on device. Each CTA reads one
//      expert's gate tile and up tile once for all rows in its pack, shares
//      activation loads across gate and up, accumulates in FP32 with Volta
//      mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32, reduces Split warps
//      in fixed order in shared memory, rounds gate/up to FP16, applies the
//      Hy4 SwiGLU clamp (gate <= limit, -limit <= up <= limit) and SiLU in
//      FP32 -> FP16, and writes intermediate[route, 384].
//   3. W2: grid (48/TilesPerCTA, max_packs=routes). Reads each active
//      expert's W2 weights once for all rows in its pack, accumulates in FP32
//      across all 12 g32 groups of K2=384, and writes per-route FP16 outputs
//      to route_out[route, 1536] (L2-resident).
//   4. weighted_reduce: grid (6, tokens), 64 threads/CTA (uint2 = 4 cols/thr).
//      Accumulates the 16 route outputs per token in fixed router slot order
//      0..15 with FP32 fmaf and rounds once to FP16. Invalid expert ids
//      (< 0 or >= 512) contribute 0 without zeroing route_out.

#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/library.h>
#include <cstdint>

namespace {

constexpr int kK13 = 1536;        // routed_expert_hidden_size
constexpr int kInter = 384;       // moe_intermediate_size / TP4
constexpr int kN13 = kInter * 2;  // 768 (non-interleaved gate | up)
constexpr int kK2 = kInter;       // 384
constexpr int kN2 = kK13;         // 1536
constexpr int kExperts = 512;
constexpr int kTopK = 16;
constexpr int kMaxTokens = 32;
constexpr int kMaxRoutes = kMaxTokens * kTopK;       // 512
constexpr int kMaxRowBlocks = (kMaxTokens + 7) / 8;  // 4
constexpr int kTilesInter = kInter / 32;             // 12
constexpr int kTiles2 = kN2 / 32;                    // 48
static_assert(kMaxRoutes <= kExperts, "plan kernel loads one route per thread");

// Fixed-size int32 plan buffer layout (graph capturable):
//   [0]                    number of active packs
//   [kPlanExperts + p]     expert id of pack p
//   [kPlanCounts + p]      number of rows in pack p (1..cap)
//   [kPlanStarts + p]      first index of pack p in kPlanRows
//   [kPlanRows + i]        route index (token * 16 + slot)
constexpr int kPlanExperts = 8;
constexpr int kPlanCounts = kPlanExperts + kMaxRoutes;
constexpr int kPlanStarts = kPlanCounts + kMaxRoutes;
constexpr int kPlanRows = kPlanStarts + kMaxRoutes;
// kPlanRows + kMaxRoutes = 2056 int32 entries.

// Metadata readers (identical contract to awq_grouped_decode_sm70.cu):
//   Format 2: 4-byte scale+bias int32 [E, K/32, N] (Hy4 default)
//   Format 1: 3-byte compact uint8 [E, K/32, N, 3] warp-cooperative
//   Format 0: 3-byte compact uint8 [E, K/32, N, 3] scalar
template <int Format>
__device__ __forceinline__ uint32_t read_awq_stats(const uint8_t* stats,
                                                   int group, int tile, int col,
                                                   int n) {
  uint32_t bits = 0;
  if constexpr (Format == 2) {
    return __ldg(reinterpret_cast<const uint32_t*>(stats) +
                 static_cast<size_t>(group) * n + tile * 32 + col);
  } else if constexpr (Format == 1) {
    const int lane = threadIdx.x & 31;
    const auto* words = reinterpret_cast<const uint32_t*>(
        stats + (static_cast<size_t>(group) * n + tile * 32) * 3);
    const uint32_t word = lane < 24 ? __ldg(words + lane) : 0;
    const int byte = col * 3;
    const int shift = (byte & 3) * 8;
    const uint32_t lo = __shfl_sync(0xffffffffu, word, byte >> 2);
    const uint32_t hi =
        __shfl_sync(0xffffffffu, word, (byte >> 2) + (shift > 8));
    bits = lo >> shift;
    if (shift > 8) bits |= hi << (32 - shift);
  } else {
    const auto* record =
        stats + (static_cast<size_t>(group) * n + tile * 32 + col) * 3;
    bits = static_cast<uint32_t>(__ldg(record)) |
           (static_cast<uint32_t>(__ldg(record + 1)) << 8) |
           (static_cast<uint32_t>(__ldg(record + 2)) << 16);
  }
  const half scale = __ushort_as_half(static_cast<uint16_t>(bits));
  const half zero = __int2half_rn(static_cast<int>((bits >> 16) & 0xff));
  const half bias = __hmul(__hneg(zero), scale);
  return (bits & 0xffffu) |
         (static_cast<uint32_t>(__half_as_ushort(bias)) << 16);
}

// Exact TurboMind U4 -> FP16 dequantization with FP16 FMA bias boundary.
__device__ __forceinline__ void dequant_awq_u4x8(uint32_t packed,
                                                 uint32_t stats,
                                                 half2* decoded) {
  uint32_t h[4];
  const uint32_t upper = __byte_perm(packed, 0, 0x4321);
  constexpr uint32_t lut = (0xf0 & 0xcc) | 0xaa;
  constexpr uint32_t bottom_mask = 0x000f000f;
  constexpr uint32_t top_mask = 0x00f000f0;
  constexpr uint32_t magic0 = 0x64006400;
  constexpr uint32_t magic1 = 0x54005400;
  asm("lop3.b32 %0, %1, %2, %3, %4;"
      : "=r"(h[0])
      : "r"(packed), "n"(bottom_mask), "n"(magic0), "n"(lut));
  asm("lop3.b32 %0, %1, %2, %3, %4;"
      : "=r"(h[1])
      : "r"(packed), "n"(top_mask), "n"(magic1), "n"(lut));
  asm("lop3.b32 %0, %1, %2, %3, %4;"
      : "=r"(h[2])
      : "r"(upper), "n"(bottom_mask), "n"(magic0), "n"(lut));
  asm("lop3.b32 %0, %1, %2, %3, %4;"
      : "=r"(h[3])
      : "r"(upper), "n"(top_mask), "n"(magic1), "n"(lut));
  asm("sub.f16x2 %0, %1, %2;" : "=r"(h[0]) : "r"(h[0]), "r"(magic0));
  asm("sub.f16x2 %0, %1, %2;" : "=r"(h[1]) : "r"(h[1]), "r"(magic1));
  asm("sub.f16x2 %0, %1, %2;" : "=r"(h[2]) : "r"(h[2]), "r"(magic0));
  asm("sub.f16x2 %0, %1, %2;" : "=r"(h[3]) : "r"(h[3]), "r"(magic1));
  const half scale = __ushort_as_half(static_cast<uint16_t>(stats));
  const half bias = __ushort_as_half(static_cast<uint16_t>(stats >> 16));
  const half2 s2 = __halves2half2(scale, scale);
  const half2 b2 = __halves2half2(bias, bias);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    decoded[i] = __hfma2(*reinterpret_cast<const half2*>(&h[i]), s2, b2);
  }
}

#define HY4_MMA(C, A0, A1, B0, B1)                                  \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};"                                  \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

// Single-tile K16 step across active row blocks (used by W2).
template <int RB>
__device__ __forceinline__ void mma_row_blocks(float (&accum)[RB][8],
                                               const half* const (&a)[RB],
                                               const bool (&on)[RB], int nrb,
                                               int k16, const half2* decoded) {
  const auto* b = reinterpret_cast<const uint32_t*>(decoded);
#pragma unroll
  for (int rb = 0; rb < RB; ++rb) {
    if (rb < nrb) {
      uint4 lo = make_uint4(0, 0, 0, 0);
      uint4 hi = make_uint4(0, 0, 0, 0);
      if (on[rb]) {
        lo = *reinterpret_cast<const uint4*>(a[rb] + k16 * 16);
        hi = *reinterpret_cast<const uint4*>(a[rb] + k16 * 16 + 8);
      }
      HY4_MMA(accum[rb], lo.x, lo.y, b[0], b[1]);
      HY4_MMA(accum[rb], lo.z, lo.w, b[2], b[3]);
      HY4_MMA(accum[rb], hi.x, hi.y, b[4], b[5]);
      HY4_MMA(accum[rb], hi.z, hi.w, b[6], b[7]);
    }
  }
}

// Dual-tile K16 step sharing each activation row load across gate and up (W13).
template <int RB>
__device__ __forceinline__ void mma_row_blocks_dual(
    float (&acc_g)[RB][8], float (&acc_u)[RB][8], const half* const (&a)[RB],
    const bool (&on)[RB], int nrb, int k16, const half2* dec_g,
    const half2* dec_u) {
  const auto* bg = reinterpret_cast<const uint32_t*>(dec_g);
  const auto* bu = reinterpret_cast<const uint32_t*>(dec_u);
#pragma unroll
  for (int rb = 0; rb < RB; ++rb) {
    if (rb < nrb) {
      uint4 lo = make_uint4(0, 0, 0, 0);
      uint4 hi = make_uint4(0, 0, 0, 0);
      if (on[rb]) {
        lo = *reinterpret_cast<const uint4*>(a[rb] + k16 * 16);
        hi = *reinterpret_cast<const uint4*>(a[rb] + k16 * 16 + 8);
      }
      HY4_MMA(acc_g[rb], lo.x, lo.y, bg[0], bg[1]);
      HY4_MMA(acc_g[rb], lo.z, lo.w, bg[2], bg[3]);
      HY4_MMA(acc_g[rb], hi.x, hi.y, bg[4], bg[5]);
      HY4_MMA(acc_g[rb], hi.z, hi.w, bg[6], bg[7]);
      HY4_MMA(acc_u[rb], lo.x, lo.y, bu[0], bu[1]);
      HY4_MMA(acc_u[rb], lo.z, lo.w, bu[2], bu[3]);
      HY4_MMA(acc_u[rb], hi.x, hi.y, bu[4], bu[5]);
      HY4_MMA(acc_u[rb], hi.z, hi.w, bu[6], bu[7]);
    }
  }
}

__device__ __forceinline__ int acc_row(int i, int lane) {
  return (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
}

__device__ __forceinline__ int acc_col(int i, int lane) {
  return (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
}

// Kernel 1: Deterministic, atomic-free expert-union plan builder.
__global__ void __launch_bounds__(kExperts)
    hy4_grouped_plan_kernel(const int32_t* __restrict__ ids, int routes,
                            int cap, int32_t* __restrict__ plan) {
  __shared__ int s_id[kMaxRoutes];
  __shared__ int s_ordinal[kMaxRoutes];
  __shared__ int s_count[kExperts];
  __shared__ int s_first_row[kExperts];
  __shared__ int s_warp_packs[kExperts / 32];
  __shared__ int s_warp_rows[kExperts / 32];
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int warp = t >> 5;
  s_count[t] = 0;
  if (t < kMaxRoutes) {
    int id = t < routes ? ids[t] : -1;
    if (id < 0 || id >= kExperts) id = -1;
    s_id[t] = id;
  }
  __syncthreads();
  if (warp == 0) {
    for (int base = 0; base < routes; base += 32) {
      const int r = base + lane;
      const int id = r < routes ? s_id[r] : -1;
      const unsigned peers = __match_any_sync(0xffffffffu, id);
      const unsigned lower = peers & ((1u << lane) - 1u);
      int ordinal = -1;
      if (id >= 0) ordinal = s_count[id] + __popc(lower);
      __syncwarp();
      if (id >= 0 && lower == 0) s_count[id] += __popc(peers);
      if (r < routes) s_ordinal[r] = ordinal;
      __syncwarp();
    }
  }
  __syncthreads();
  const int count = s_count[t];
  const int npacks = (count + cap - 1) / cap;
  int packs_incl = npacks;
  int rows_incl = count;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int packs = __shfl_up_sync(0xffffffffu, packs_incl, offset);
    const int rows = __shfl_up_sync(0xffffffffu, rows_incl, offset);
    if (lane >= offset) {
      packs_incl += packs;
      rows_incl += rows;
    }
  }
  if (lane == 31) {
    s_warp_packs[warp] = packs_incl;
    s_warp_rows[warp] = rows_incl;
  }
  __syncthreads();
  int packs_base = 0;
  int rows_base = 0;
  for (int w = 0; w < warp; ++w) {
    packs_base += s_warp_packs[w];
    rows_base += s_warp_rows[w];
  }
  const int first_pack = packs_base + packs_incl - npacks;
  const int first_row = rows_base + rows_incl - count;
  s_first_row[t] = first_row;
  for (int p = 0; p < npacks; ++p) {
    plan[kPlanExperts + first_pack + p] = t;
    plan[kPlanCounts + first_pack + p] = min(cap, count - p * cap);
    plan[kPlanStarts + first_pack + p] = first_row + p * cap;
  }
  if (t == kExperts - 1) plan[0] = packs_base + packs_incl;
  __syncthreads();
  if (t < routes) {
    const int id = s_id[t];
    if (id >= 0) plan[kPlanRows + s_first_row[id] + s_ordinal[t]] = t;
  }
}

// Kernel 2: Fused W13 (gate + up) + SwiGLU (+ optional clamp).
// Grid: (12, max_packs=routes). Each CTA owns 32 gate cols (tile) and 32 up
// cols (tile + 12) for one active expert pack.
template <int Format, int Split, int RB>
__global__ void __launch_bounds__(Split * 32)
    hy4_grouped_w13_swiglu_kernel(const half* __restrict__ x,
                                  const uint32_t* __restrict__ weights,
                                  const uint8_t* __restrict__ metadata,
                                  const int32_t* __restrict__ plan,
                                  half* __restrict__ intermediate) {
  // Partial buffer for 1 row block (8 rows) x 64 cols (32 gate + 32 up):
  // Split * 8 * 64 * 4 bytes (8 KB at Split=4, 12 KB at 6, 16 KB at 8).
  extern __shared__ float partial[];
  constexpr int kSteps = (kK13 / 16) / Split;  // 96 / Split
  static_assert((kK13 / 16) % Split == 0, "Split must divide 96");
  static_assert(kSteps % 2 == 0, "warps must start on an even K16 step");
  static_assert(RB >= 1 && RB <= kMaxRowBlocks, "unsupported row blocks");

  const int pack = blockIdx.y;
  if (pack >= __ldg(plan)) return;

  const int expert = __ldg(plan + kPlanExperts + pack);
  const int count = __ldg(plan + kPlanCounts + pack);
  const int32_t* rows = plan + kPlanRows + __ldg(plan + kPlanStarts + pack);
  const int nrb = (count + 7) >> 3;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int tile = blockIdx.x;  // 0..11
  const int quadpair = (lane >> 2) & 3;
  const int a_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int packed_col = quadpair * 8 + a_row;

  const half* a[RB];
  bool on[RB];
#pragma unroll
  for (int rb = 0; rb < RB; ++rb) {
    const int r = rb * 8 + a_row;
    on[rb] = r < count;
    const int route = on[rb] ? __ldg(rows + r) : 0;
    a[rb] = x + static_cast<size_t>(route / kTopK) * kK13;
  }

  const uint32_t* w = weights + static_cast<size_t>(expert) * (kK13 * kN13 / 8);
  constexpr size_t stats_bytes =
      static_cast<size_t>(kK13 / 32) * kN13 * (Format == 2 ? 4 : 3);
  const uint8_t* st = metadata + static_cast<size_t>(expert) * stats_bytes;

  float acc_g[RB][8];
  float acc_u[RB][8];
#pragma unroll
  for (int rb = 0; rb < RB; ++rb) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc_g[rb][i] = 0.f;
      acc_u[rb][i] = 0.f;
    }
  }

  constexpr size_t tile_stride_w = static_cast<size_t>(kK13 / 8) * 32;
  const uint32_t* wg = w + static_cast<size_t>(tile) * tile_stride_w;
  const uint32_t* wu =
      w + static_cast<size_t>(tile + kTilesInter) * tile_stride_w;

#pragma unroll 2
  for (int s = 0; s < kSteps; s += 2) {
    const int group = warp * kSteps + s;  // even K16 step
    const size_t off = static_cast<size_t>(group * 2) * 32 + packed_col;

    const uint32_t pg0 = __ldcs(wg + off);
    const uint32_t pg1 = __ldcs(wg + off + 32);
    const uint32_t pg2 = __ldcs(wg + off + 64);
    const uint32_t pg3 = __ldcs(wg + off + 96);
    const uint32_t st_g =
        read_awq_stats<Format>(st, group >> 1, tile, packed_col, kN13);

    const uint32_t pu0 = __ldcs(wu + off);
    const uint32_t pu1 = __ldcs(wu + off + 32);
    const uint32_t pu2 = __ldcs(wu + off + 64);
    const uint32_t pu3 = __ldcs(wu + off + 96);
    const uint32_t st_u = read_awq_stats<Format>(
        st, group >> 1, tile + kTilesInter, packed_col, kN13);

    half2 dg0[8], dg1[8], du0[8], du1[8];
    dequant_awq_u4x8(pg0, st_g, dg0);
    dequant_awq_u4x8(pg1, st_g, dg0 + 4);
    dequant_awq_u4x8(pu0, st_u, du0);
    dequant_awq_u4x8(pu1, st_u, du0 + 4);
    mma_row_blocks_dual<RB>(acc_g, acc_u, a, on, nrb, group, dg0, du0);

    dequant_awq_u4x8(pg2, st_g, dg1);
    dequant_awq_u4x8(pg3, st_g, dg1 + 4);
    dequant_awq_u4x8(pu2, st_u, du1);
    dequant_awq_u4x8(pu3, st_u, du1 + 4);
    mma_row_blocks_dual<RB>(acc_g, acc_u, a, on, nrb, group + 1, dg1, du1);
  }

#pragma unroll
  for (int rb = 0; rb < RB; ++rb) {
    if (rb < nrb) {
      if (rb > 0) __syncthreads();
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = acc_row(i, lane);
        const int c = quadpair * 8 + acc_col(i, lane);
        const int base = (warp * 8 + r) * 64 + c;
        partial[base] = acc_g[rb][i];
        partial[base + 32] = acc_u[rb][i];
      }
      __syncthreads();
      const int row0 = rb * 8;
      const int rb_rows = min(count - row0, 8);
      for (int idx = threadIdx.x; idx < rb_rows * 32; idx += blockDim.x) {
        const int r = idx >> 5;
        const int c = idx & 31;
        float gate_sum = 0.f;
        float up_sum = 0.f;
#pragma unroll
        for (int s = 0; s < Split; ++s) {
          const float* p = partial + (s * 8 + r) * 64;
          gate_sum += p[c];
          up_sum += p[32 + c];
        }
        const float g = fminf(__half2float(__float2half(gate_sum)), 10.f);
        const half up_h = __float2half(
            fmaxf(fminf(__half2float(__float2half(up_sum)), 10.f), -10.f));
        const half silu_h = __float2half(g / (1.0f + expf(-g)));
        const int route = __ldg(rows + row0 + r);
        intermediate[static_cast<size_t>(route) * kInter + tile * 32 + c] =
            __hmul(silu_h, up_h);
      }
    }
  }
}

// Kernel 3b: W2 SplitK=2 (2 warps per tile x 2 tiles per CTA = 4 warps).
// Grid: (24, max_packs=routes).
template <int Format, int RB>
__global__ void __launch_bounds__(128)
    hy4_grouped_w2_split2_kernel(const half* __restrict__ intermediate,
                                 const uint32_t* __restrict__ weights,
                                 const uint8_t* __restrict__ metadata,
                                 const int32_t* __restrict__ plan,
                                 half* __restrict__ route_out) {
  // 2 tiles x 2 splits x 8 rows x 32 cols x 4 bytes = 4096 bytes.
  __shared__ float partial[2][2][8][32];
  const int pack = blockIdx.y;
  if (pack >= __ldg(plan)) return;

  const int expert = __ldg(plan + kPlanExperts + pack);
  const int count = __ldg(plan + kPlanCounts + pack);
  const int32_t* rows = plan + kPlanRows + __ldg(plan + kPlanStarts + pack);
  const int nrb = (count + 7) >> 3;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int local_tile = warp >> 1;  // 0..1
  const int k_split = warp & 1;      // 0..1
  const int tile = blockIdx.x * 2 + local_tile;
  const int quadpair = (lane >> 2) & 3;
  const int a_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int packed_col = quadpair * 8 + a_row;

  const half* a[RB];
  bool on[RB];
#pragma unroll
  for (int rb = 0; rb < RB; ++rb) {
    const int r = rb * 8 + a_row;
    on[rb] = r < count;
    const int route = on[rb] ? __ldg(rows + r) : 0;
    a[rb] = intermediate + static_cast<size_t>(route) * kK2;
  }

  const uint32_t* w = weights + static_cast<size_t>(expert) * (kK2 * kN2 / 8) +
                      static_cast<size_t>(tile) * (kK2 / 8) * 32;
  constexpr size_t stats_bytes =
      static_cast<size_t>(kK2 / 32) * kN2 * (Format == 2 ? 4 : 3);
  const uint8_t* st = metadata + static_cast<size_t>(expert) * stats_bytes;

  float accum[RB][8];
#pragma unroll
  for (int rb = 0; rb < RB; ++rb) {
#pragma unroll
    for (int i = 0; i < 8; ++i) accum[rb][i] = 0.f;
  }

  const int g_start = k_split * 12;
#pragma unroll 2
  for (int s = 0; s < 12; s += 2) {
    const int group = g_start + s;
    const size_t off = static_cast<size_t>(group * 2) * 32 + packed_col;
    const uint32_t p0 = __ldcs(w + off);
    const uint32_t p1 = __ldcs(w + off + 32);
    const uint32_t p2 = __ldcs(w + off + 64);
    const uint32_t p3 = __ldcs(w + off + 96);
    const uint32_t stats =
        read_awq_stats<Format>(st, group >> 1, tile, packed_col, kN2);
    half2 d0[8], d1[8];
    dequant_awq_u4x8(p0, stats, d0);
    dequant_awq_u4x8(p1, stats, d0 + 4);
    mma_row_blocks<RB>(accum, a, on, nrb, group, d0);
    dequant_awq_u4x8(p2, stats, d1);
    dequant_awq_u4x8(p3, stats, d1 + 4);
    mma_row_blocks<RB>(accum, a, on, nrb, group + 1, d1);
  }

#pragma unroll
  for (int rb = 0; rb < RB; ++rb) {
    if (rb < nrb) {
      if (rb > 0) __syncthreads();
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        partial[local_tile][k_split][acc_row(i, lane)]
               [quadpair * 8 + acc_col(i, lane)] = accum[rb][i];
      }
      __syncthreads();
      const int row0 = rb * 8;
      const int rb_rows = min(count - row0, 8);
      for (int idx = threadIdx.x; idx < rb_rows * 64; idx += 128) {
        const int r = idx >> 6;
        const int lt = (idx >> 5) & 1;
        const int c = idx & 31;
        const float sum = partial[lt][0][r][c] + partial[lt][1][r][c];
        const int route = __ldg(rows + row0 + r);
        route_out[static_cast<size_t>(route) * kN2 +
                  (blockIdx.x * 2 + lt) * 32 + c] = __float2half(sum);
      }
    }
  }
}

// Kernel 4: Weighted reduction in fixed router slot order 0..15 with FP32 fmaf.
// Grid: (6, tokens), Block: 64 threads (each thread handles uint2 = 4 halves).
__global__ void __launch_bounds__(64)
    hy4_weighted_reduce_kernel(const half* __restrict__ route_out,
                               const int32_t* __restrict__ ids,
                               const float* __restrict__ topk,
                               half* __restrict__ out) {
  __shared__ float s_w[kTopK];
  __shared__ int s_valid[kTopK];
  const int token = blockIdx.y;
  const int tid = threadIdx.x;
  if (tid < kTopK) {
    const int id = __ldg(ids + token * kTopK + tid);
    s_valid[tid] = (id >= 0 && id < kExperts) ? 1 : 0;
    s_w[tid] = __ldg(topk + token * kTopK + tid);
  }
  __syncthreads();

  const int col4 = blockIdx.x * 64 + tid;  // 0..383 (4 halves each = 1536 cols)
  const auto* src4 = reinterpret_cast<const uint2*>(route_out);
  auto* dst4 = reinterpret_cast<uint2*>(out);

  float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
  const size_t base_route = static_cast<size_t>(token) * kTopK;
#pragma unroll
  for (int slot = 0; slot < kTopK; ++slot) {
    if (s_valid[slot]) {
      const float w = s_w[slot];
      const uint2 packed = __ldg(src4 + (base_route + slot) * (kN2 / 4) + col4);
      const half2 h01 = *reinterpret_cast<const half2*>(&packed.x);
      const half2 h23 = *reinterpret_cast<const half2*>(&packed.y);
      const float2 f01 = __half22float2(h01);
      const float2 f23 = __half22float2(h23);
      acc0 = fmaf(w, f01.x, acc0);
      acc1 = fmaf(w, f01.y, acc1);
      acc2 = fmaf(w, f23.x, acc2);
      acc3 = fmaf(w, f23.y, acc3);
    }
  }
  uint2 res;
  const half2 r01 = __floats2half2_rn(acc0, acc1);
  const half2 r23 = __floats2half2_rn(acc2, acc3);
  res.x = *reinterpret_cast<const uint32_t*>(&r01);
  res.y = *reinterpret_cast<const uint32_t*>(&r23);
  dst4[static_cast<size_t>(token) * (kN2 / 4) + col4] = res;
}

template <int W13Format, int W2Format, int RB>
void launch_stages(const at::Tensor& input, const at::Tensor& w13,
                   const at::Tensor& s13, const at::Tensor& w2,
                   const at::Tensor& s2, const at::Tensor& plan,
                   at::Tensor& intermediate, at::Tensor& route_out, int routes,
                   cudaStream_t stream) {
  constexpr int kSplit = 4;
  constexpr size_t kSmem = kSplit * 8 * 64 * sizeof(float);
  hy4_grouped_w13_swiglu_kernel<W13Format, kSplit, RB>
      <<<dim3(kTilesInter, routes), kSplit * 32, kSmem, stream>>>(
          reinterpret_cast<const half*>(input.const_data_ptr()),
          reinterpret_cast<const uint32_t*>(w13.const_data_ptr()),
          reinterpret_cast<const uint8_t*>(s13.const_data_ptr()),
          plan.const_data_ptr<int32_t>(),
          reinterpret_cast<half*>(intermediate.mutable_data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  hy4_grouped_w2_split2_kernel<W2Format, RB>
      <<<dim3(kTiles2 / 2, routes), 128, 0, stream>>>(
          reinterpret_cast<const half*>(intermediate.const_data_ptr()),
          reinterpret_cast<const uint32_t*>(w2.const_data_ptr()),
          reinterpret_cast<const uint8_t*>(s2.const_data_ptr()),
          plan.const_data_ptr<int32_t>(),
          reinterpret_cast<half*>(route_out.mutable_data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int W13Format, int W2Format>
void dispatch_stages(int rb, const at::Tensor& input, const at::Tensor& w13,
                     const at::Tensor& s13, const at::Tensor& w2,
                     const at::Tensor& s2, const at::Tensor& plan,
                     at::Tensor& intermediate, at::Tensor& route_out,
                     int routes, cudaStream_t stream) {
  using Fn = decltype(&launch_stages<W13Format, W2Format, 1>);
  constexpr Fn launches[] = {launch_stages<W13Format, W2Format, 1>,
                             launch_stages<W13Format, W2Format, 2>,
                             launch_stages<W13Format, W2Format, 3>,
                             launch_stages<W13Format, W2Format, 4>};
  launches[rb - 1](input, w13, s13, w2, s2, plan, intermediate, route_out,
                   routes, stream);
}

void hy4_awq_grouped_decode_sm70_out(
    at::Tensor out, at::Tensor intermediate, at::Tensor route_out,
    at::Tensor plan, const at::Tensor& input, const at::Tensor& w13,
    const at::Tensor& s13, const at::Tensor& w2, const at::Tensor& s2,
    const at::Tensor& ids, const at::Tensor& topk) {
  const c10::cuda::CUDAGuard guard(input.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int tokens = input.size(0);
  const int routes = tokens * kTopK;
  const int rb = (tokens + 7) / 8;
  hy4_grouped_plan_kernel<<<1, kExperts, 0, stream>>>(
      ids.const_data_ptr<int32_t>(), routes, rb * 8,
      plan.mutable_data_ptr<int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (s13.scalar_type() == at::kByte) {
    dispatch_stages<1, 0>(rb, input, w13, s13, w2, s2, plan, intermediate,
                          route_out, routes, stream);
  } else {
    dispatch_stages<2, 2>(rb, input, w13, s13, w2, s2, plan, intermediate,
                          route_out, routes, stream);
  }
  hy4_weighted_reduce_kernel<<<dim3(kN2 / 256, tokens), 64, 0, stream>>>(
      reinterpret_cast<const half*>(route_out.const_data_ptr()),
      ids.const_data_ptr<int32_t>(), topk.const_data_ptr<float>(),
      reinterpret_cast<half*>(out.mutable_data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(_C, m) {
  m.def(
      "hy4_awq_grouped_decode_sm70_out(Tensor(a!) out, Tensor(b!) "
      "intermediate, "
      "Tensor(c!) route_out, Tensor(d!) plan, Tensor input, Tensor w13, "
      "Tensor s13, Tensor w2, Tensor s2, Tensor ids, Tensor topk) -> ()");
}

TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("hy4_awq_grouped_decode_sm70_out", &hy4_awq_grouped_decode_sm70_out);
}
