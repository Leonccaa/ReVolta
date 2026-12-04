// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Register-list merging is inspired by NVIDIA FlashInfer's Apache-2.0
// moeTopKFuncs.cuh at c1af49ecbad5433d4332aaec986d1a3bd1e1e610.
#pragma once
#include <cuda_fp16.h>
#include "gguf_q8_1.cuh"

namespace vllm::sm70_router {
__device__ __forceinline__ unsigned key(half h, int id) {
  unsigned b = __half_as_ushort(h);
  if ((b & 0x7fff) == 0) b = 0;
  unsigned ordered = (b & 0x8000) ? (~b & 0xffff) : (b ^ 0x8000);
  return (ordered << 9) | (511 - id);
}
__device__ __forceinline__ unsigned warp_max(unsigned value) {
#pragma unroll
  for (int d = 16; d; d >>= 1)
    value = max(value, __shfl_xor_sync(0xffffffff, value, d));
  return value;
}
__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
  for (int d = 16; d; d >>= 1) value += __shfl_xor_sync(0xffffffff, value, d);
  return value;
}
__device__ __forceinline__ float unpack(unsigned packed) {
  const unsigned ordered = packed >> 9;
  return __half2float(__ushort_as_half(
      (ordered & 0x8000) ? (ordered ^ 0x8000) : (~ordered & 0xffff)));
}
__device__ __forceinline__ void select_row(const half* logits, float* weights,
                                           int* ids, int* source, int m,
                                           int row) {
  const int lane = threadIdx.x & 31;
  unsigned keys[16];
  bool invalid = false, finite_max = false;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const half h = logits[i * 32 + lane];
    unsigned b = __half_as_ushort(h);
    invalid |= (b & 0x7fff) > 0x7c00 || b == 0x7c00;
    finite_max |= b != 0xfc00;
    keys[i] = key(h, i * 32 + lane);
  }
  invalid =
      __any_sync(0xffffffff, invalid) || !__any_sync(0xffffffff, finite_max);
  if (invalid) {
    if (lane < 10) {
      weights[lane] = 0;
      ids[lane] = lane;
      source[lane] = lane * m + row;
    }
    return;
  }
  // Sort only each lane's sixteen keys, then merge the 32 list heads.
#pragma unroll
  for (int width = 2; width <= 16; width *= 2) {
#pragma unroll
    for (int distance = width / 2; distance; distance /= 2) {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int other = j ^ distance;
        if (other > j) {
          const unsigned a = keys[j], b = keys[other];
          const bool descending = (j & width) == 0;
          keys[j] = descending ? max(a, b) : min(a, b);
          keys[other] = descending ? min(a, b) : max(a, b);
        }
      }
    }
  }
  unsigned own_winner = 0;
  float largest = 0;
#pragma unroll
  for (int rank = 0; rank < 10; ++rank) {
    unsigned head = keys[0];
    const unsigned winner = warp_max(head);
    if (rank == 0) largest = unpack(winner);
    if (lane == rank) own_winner = winner;
    const bool pop = head == winner;
#pragma unroll
    for (int j = 0; j < 15; ++j) keys[j] = pop ? keys[j + 1] : keys[j];
    keys[15] = pop ? 0 : keys[15];
  }
  float exponential =
      lane < 10 ? exp2f((unpack(own_winner) - largest) * 1.4426950408889634f)
                : 0;
  const float denominator = warp_sum(exponential);
  if (lane < 10) {
    weights[lane] = exponential / denominator;
    ids[lane] = 511 - (own_winner & 511);
    source[lane] = lane * m + row;
  }
}
__global__ void select_kernel(const half* logits, float* weights, int* ids,
                              int* source, int m) {
  const int row = blockIdx.x;
  select_row(logits + row * 512, weights + row * 10, ids + row * 10,
             source + row * 10, m, row);
}

__device__ __forceinline__ void select_batch_row(const half* logits,
                                                 float* weights, int* ids,
                                                 int* source, int m, int row) {
  const int lane = threadIdx.x & 31;
  unsigned keys[16];
  bool invalid = false, finite_max = false;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const half h = logits[i * 32 + lane];
    unsigned b = __half_as_ushort(h);
    invalid |= (b & 0x7fff) > 0x7c00 || b == 0x7c00;
    finite_max |= b != 0xfc00;
    keys[i] = key(h, i * 32 + lane);
  }
  invalid =
      __any_sync(0xffffffff, invalid) || !__any_sync(0xffffffff, finite_max);
  if (invalid) {
    if (lane < 10) {
      weights[lane] = 0;
      ids[lane] = lane;
      source[lane] = lane * m + row;
    }
    return;
  }
  // Sort only each lane's sixteen keys, then merge the 32 list heads.
#pragma unroll
  for (int width = 2; width <= 16; width *= 2) {
#pragma unroll
    for (int distance = width / 2; distance; distance /= 2) {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int other = j ^ distance;
        if (other > j) {
          const unsigned a = keys[j], b = keys[other];
          const bool descending = (j & width) == 0;
          keys[j] = descending ? max(a, b) : min(a, b);
          keys[other] = descending ? min(a, b) : max(a, b);
        }
      }
    }
  }
  unsigned own_winner = 0;
  float largest = 0;
#pragma unroll
  for (int rank = 0; rank < 10; ++rank) {
    unsigned head = keys[0];
    const unsigned winner = warp_max(head);
    if (rank == 0) largest = unpack(winner);
    if (lane == rank) own_winner = winner;
    const bool pop = head == winner;
#pragma unroll
    for (int j = 0; j < 15; ++j) keys[j] = pop ? keys[j + 1] : keys[j];
    keys[15] = pop ? 0 : keys[15];
  }
  float exponential = 0.0f;
  if (lane < 10) {
    const float scaled = (unpack(own_winner) - largest) * 1.4426950408889634f;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exponential) : "f"(scaled));
  }
  const float e_even = __shfl_sync(0xffffffff, exponential, (lane * 2) & 31);
  const float e_odd = __shfl_sync(0xffffffff, exponential, (lane * 2 + 1) & 31);
  const float pair_sum = (lane < 5) ? (e_even + e_odd) : 0.0f;
  float denominator = warp_sum(pair_sum);
  denominator = __shfl_sync(0xffffffff, denominator, 0);
  if (lane < 10) {
    float norm_w;
    asm("div.full.f32 %0, %1, %2;"
        : "=f"(norm_w)
        : "f"(exponential), "f"(denominator));
    weights[lane] = norm_w;
    ids[lane] = 511 - (own_winner & 511);
    source[lane] = lane * m + row;
  }
}
__global__ void select_batch_kernel(const half* logits, float* weights,
                                    int* ids, int* source, int m) {
  const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (row < m)
    select_batch_row(logits + row * 512, weights + row * 10, ids + row * 10,
                     source + row * 10, m, row);
}

__device__ __forceinline__ void cswap_desc(unsigned& a, unsigned& b) {
  const unsigned hi = max(a, b);
  const unsigned lo = min(a, b);
  a = hi;
  b = lo;
}

__device__ __forceinline__ void select_row_e256_k8(const half* logits,
                                                   float* weights, int* ids) {
  const int lane = threadIdx.x & 31;
  unsigned keys[8];
  bool invalid = false, finite_max = false;
  // Each row is 256 FP16 elements (512B, >= 8B aligned); load 8 halves per lane
  // via two coalesced 8B uint2 loads instead of 8 scalar 2B loads.
  const int base_id = lane * 8;
  const uint2 v0 = *reinterpret_cast<const uint2*>(logits + base_id);
  const uint2 v1 = *reinterpret_cast<const uint2*>(logits + base_id + 4);
  const half* h0 = reinterpret_cast<const half*>(&v0);
  const half* h1 = reinterpret_cast<const half*>(&v1);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const half ha = h0[i];
    const unsigned ba = __half_as_ushort(ha);
    invalid |= (ba & 0x7fff) > 0x7c00 || ba == 0x7c00;
    finite_max |= ba != 0xfc00;
    keys[i] = key(ha, base_id + i);

    const half hb = h1[i];
    const unsigned bb = __half_as_ushort(hb);
    invalid |= (bb & 0x7fff) > 0x7c00 || bb == 0x7c00;
    finite_max |= bb != 0xfc00;
    keys[i + 4] = key(hb, base_id + 4 + i);
  }
  invalid =
      __any_sync(0xffffffff, invalid) || !__any_sync(0xffffffff, finite_max);
  if (invalid) {
    if (lane < 8) {
      weights[lane] = 0.0f;
      ids[lane] = lane;
    }
    return;
  }
  // Bitonic sort 8 keys per lane descending.
#pragma unroll
  for (int width = 2; width <= 8; width *= 2) {
#pragma unroll
    for (int distance = width / 2; distance; distance /= 2) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int other = j ^ distance;
        if (other > j) {
          const unsigned a = keys[j], b = keys[other];
          const bool descending = (j & width) == 0;
          keys[j] = descending ? max(a, b) : min(a, b);
          keys[other] = descending ? min(a, b) : max(a, b);
        }
      }
    }
  }
  unsigned own_winner = 0;
  float largest = 0.0f;
#pragma unroll
  for (int rank = 0; rank < 8; ++rank) {
    const unsigned head = keys[0];
    const unsigned winner = warp_max(head);
    if (rank == 0) largest = unpack(winner);
    if (lane == rank) own_winner = winner;
    const bool pop = head == winner;
#pragma unroll
    for (int j = 0; j < 7; ++j) keys[j] = pop ? keys[j + 1] : keys[j];
    keys[7] = pop ? 0u : keys[7];
  }
  float exponential = 0.0f;
  if (lane < 8) {
    const float scaled = (unpack(own_winner) - largest) * 1.4426950408889634f;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exponential) : "f"(scaled));
  }
  const float e_even = __shfl_sync(0xffffffff, exponential, (lane * 2) & 31);
  const float e_odd = __shfl_sync(0xffffffff, exponential, (lane * 2 + 1) & 31);
  const float pair_sum = (lane < 4) ? (e_even + e_odd) : 0.0f;
  float denominator = warp_sum(pair_sum);
  denominator = __shfl_sync(0xffffffff, denominator, 0);
  if (lane < 8) {
    float norm_w;
    asm("div.full.f32 %0, %1, %2;"
        : "=f"(norm_w)
        : "f"(exponential), "f"(denominator));
    weights[lane] = norm_w;
    ids[lane] = 511 - static_cast<int>(own_winner & 511u);
  }
}

// 2-warp-per-row fast Top-8 router for E=256, 1 <= m <= 8 (single CTA),
// fused with O(1) skinny route planning.
template <bool FourRows>
static __global__ void select_e256_k8_m8_kernel(const half* __restrict__ logits,
                                                float* __restrict__ weights,
                                                int* __restrict__ perm,
                                                int* __restrict__ gids,
                                                int* __restrict__ goff, int m) {
  __shared__ unsigned s_cand[8][16];
  __shared__ int s_flags[8][2];
  __shared__ int s_ids[64];
  __shared__ int s_counts[256];
  __shared__ int s_offsets[256];
  __shared__ int s_gidx[256];
  __shared__ int s_warp_cnt[8];
  __shared__ int s_warp_grp[8];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = warp >> 1;
  const int sub = warp & 1;

  if constexpr (!FourRows) {
    if (tid < 256) s_counts[tid] = 0;
  }

  if (row < m) {
    const int base_id = sub * 128 + lane * 4;
    const uint2 raw4 = *reinterpret_cast<const uint2*>(
        logits + static_cast<size_t>(row) * 256 + base_id);
    const half* h4 = reinterpret_cast<const half*>(&raw4);
    unsigned k[4];
    bool invalid = false, finite_max = false;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const half h = h4[i];
      const unsigned b = __half_as_ushort(h);
      invalid |= (b & 0x7fff) > 0x7c00 || b == 0x7c00;
      finite_max |= b != 0xfc00;
      k[i] = key(h, base_id + i);
    }
    const int w_invalid = __any_sync(0xffffffffu, invalid) ? 1 : 0;
    const int w_finite = __any_sync(0xffffffffu, finite_max) ? 1 : 0;
    if (lane == 0) s_flags[row][sub] = (w_invalid << 1) | w_finite;

    cswap_desc(k[0], k[1]);
    cswap_desc(k[2], k[3]);
    cswap_desc(k[0], k[2]);
    cswap_desc(k[1], k[3]);
    cswap_desc(k[1], k[2]);

#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
      const unsigned head = k[0];
      const unsigned winner = warp_max(head);
      if (lane == 0) s_cand[row][sub * 8 + rank] = winner;
      const bool pop = (head == winner);
      k[0] = pop ? k[1] : k[0];
      k[1] = pop ? k[2] : k[1];
      k[2] = pop ? k[3] : k[2];
      k[3] = pop ? 0u : k[3];
    }
  }
  __syncthreads();

  if (row < m && sub == 0) {
    const int f = s_flags[row][0] | s_flags[row][1];
    const bool row_invalid = ((f & 2) != 0) || ((f & 1) == 0);
    if (row_invalid) {
      if (lane < 8) {
        weights[row * 8 + lane] = 0.0f;
        s_ids[row * 8 + lane] = lane;
      }
    } else {
      unsigned own_winner = 0;
      float largest = 0.0f;
      if constexpr (FourRows) {
        // The two descending lists form a bitonic sequence when the second
        // is reversed. The maxima contain the best eight of the sixteen keys.
        const int rank = lane & 7;
        unsigned best = max(s_cand[row][rank], s_cand[row][15 - rank]);
#pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
          const unsigned other = __shfl_xor_sync(0xffffffffu, best, d, 8);
          best = (rank & d) ? min(best, other) : max(best, other);
        }
        own_winner = best;
        largest = unpack(__shfl_sync(0xffffffffu, best, 0, 8));
      } else {
        unsigned c0 = lane < 16 ? s_cand[row][lane] : 0u;
#pragma unroll
        for (int rank = 0; rank < 8; ++rank) {
          const unsigned winner = warp_max(c0);
          if (rank == 0) largest = unpack(winner);
          if (lane == rank) own_winner = winner;
          if (c0 == winner) c0 = 0u;
        }
      }
      float exponential = 0.0f;
      if (lane < 8) {
        const float scaled =
            (unpack(own_winner) - largest) * 1.4426950408889634f;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exponential) : "f"(scaled));
      }
      const float e_even =
          __shfl_sync(0xffffffffu, exponential, (lane * 2) & 31);
      const float e_odd =
          __shfl_sync(0xffffffffu, exponential, (lane * 2 + 1) & 31);
      const float pair_sum = (lane < 4) ? (e_even + e_odd) : 0.0f;
      float denominator = warp_sum(pair_sum);
      denominator = __shfl_sync(0xffffffffu, denominator, 0);
      if (lane < 8) {
        float norm_w;
        asm("div.full.f32 %0, %1, %2;"
            : "=f"(norm_w)
            : "f"(exponential), "f"(denominator));
        const int expert_id = 511 - static_cast<int>(own_winner & 511u);
        weights[row * 8 + lane] = norm_w;
        s_ids[row * 8 + lane] = expert_id;
      }
    }
  }

  if constexpr (FourRows) {
    // Sort the 32 slots by (expert, original slot). Every group start can
    // then write its offset and expert without a histogram or atomics.
    __syncthreads();
    if (warp == 0) {
      unsigned entry = (static_cast<unsigned>(s_ids[lane]) << 5) | lane;
#pragma unroll
      for (int size = 2; size <= 32; size <<= 1) {
#pragma unroll
        for (int d = size >> 1; d > 0; d >>= 1) {
          const unsigned other = __shfl_xor_sync(0xffffffffu, entry, d);
          const bool take_min = ((lane & size) == 0) == ((lane & d) == 0);
          entry = take_min ? min(entry, other) : max(entry, other);
        }
      }
      const unsigned expert = entry >> 5;
      const unsigned previous = __shfl_up_sync(0xffffffffu, expert, 1);
      const bool first = lane == 0 || expert != previous;
      const unsigned starts = __ballot_sync(0xffffffffu, first);
      perm[lane] = entry & 31u;
      if (first) {
        const int group = __popc(starts & ((1u << lane) - 1u));
        gids[group] = expert;
        goff[group] = lane;
      }
      if (lane >= __popc(starts)) {
        gids[lane] = 0;
        goff[lane] = 32;
      }
      if (lane == 0) goff[32] = 32;
    }
  } else {
    __syncthreads();
    const int num_slots = m * 8;
    if (tid < num_slots) {
      const int e = s_ids[tid];
      if (e >= 0 && e < 256) atomicAdd(&s_counts[e], 1);
    }
    __syncthreads();

    int cnt = 0;
    int act = 0;
    int w_cnt = 0;
    int w_grp = 0;
    if (tid < 256) {
      cnt = s_counts[tid];
      act = cnt > 0 ? 1 : 0;
      w_cnt = cnt;
      w_grp = act;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int n_cnt = __shfl_up_sync(0xffffffffu, w_cnt, off);
        const int n_grp = __shfl_up_sync(0xffffffffu, w_grp, off);
        if (lane >= off) {
          w_cnt += n_cnt;
          w_grp += n_grp;
        }
      }
      if (lane == 31) {
        s_warp_cnt[warp] = w_cnt;
        s_warp_grp[warp] = w_grp;
      }
    }
    __syncthreads();

    if (warp == 0) {
      int bc = lane < 8 ? s_warp_cnt[lane] : 0;
      int bg = lane < 8 ? s_warp_grp[lane] : 0;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const int nc = __shfl_up_sync(0xffffffffu, bc, off);
        const int ng = __shfl_up_sync(0xffffffffu, bg, off);
        if (lane >= off) {
          bc += nc;
          bg += ng;
        }
      }
      if (lane < 8) {
        s_warp_cnt[lane] = bc;
        s_warp_grp[lane] = bg;
      }
    }
    __syncthreads();

    if (tid < 256) {
      const int base_cnt = (warp > 0 ? s_warp_cnt[warp - 1] : 0) + w_cnt - cnt;
      const int base_grp = (warp > 0 ? s_warp_grp[warp - 1] : 0) + w_grp - act;
      s_offsets[tid] = base_cnt;
      s_gidx[tid] = base_grp;
      if (tid < num_slots) {
        gids[tid] = 0;
        goff[tid] = num_slots;
      }
      if (tid == 0) goff[num_slots] = num_slots;
    }
    __syncthreads();

    if (tid < 256) {
      if (cnt > 0) {
        const int g = s_gidx[tid];
        gids[g] = tid;
        goff[g] = s_offsets[tid];
      }
    }
    __syncthreads();

    if (tid < num_slots) {
      const int e = s_ids[tid];
      const int pos = atomicAdd(&s_offsets[e], 1);
      perm[pos] = tid;
    }
  }
}

// Single-CTA fused Top-8 selection + O(1) skinny route planning for E=256,
// 1 <= m <= 64 (num_slots <= 512). Supports up to 32 warps (1024 threads) so
// C=2/4/8 decode runs all/most rows in parallel waves before the 256-expert
// counting-sort plan.
static __global__
__launch_bounds__(1024) void select_and_plan_e256_k8_batch_kernel(
    const half* __restrict__ logits, float* __restrict__ weights,
    int* __restrict__ perm, int* __restrict__ gids, int* __restrict__ goff,
    int m) {
  __shared__ int s_ids[512];
  __shared__ int s_counts[256];
  __shared__ int s_offsets[256];
  __shared__ int s_gidx[256];
  __shared__ int s_warp_cnt[8];
  __shared__ int s_warp_grp[8];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int num_warps = blockDim.x >> 5;
  if (tid < 256) s_counts[tid] = 0;

  for (int row = warp; row < m; row += num_warps) {
    select_row_e256_k8(logits + row * 256, weights + row * 8, s_ids + row * 8);
  }
  __syncthreads();

  const int num_slots = m * 8;
  for (int i = tid; i < num_slots; i += blockDim.x) {
    const int e = s_ids[i];
    if (e >= 0 && e < 256) atomicAdd(&s_counts[e], 1);
  }
  __syncthreads();

  int cnt = 0;
  int act = 0;
  int w_cnt = 0;
  int w_grp = 0;
  if (tid < 256) {
    cnt = s_counts[tid];
    act = cnt > 0 ? 1 : 0;
    w_cnt = cnt;
    w_grp = act;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int n_cnt = __shfl_up_sync(0xffffffffu, w_cnt, off);
      const int n_grp = __shfl_up_sync(0xffffffffu, w_grp, off);
      if (lane >= off) {
        w_cnt += n_cnt;
        w_grp += n_grp;
      }
    }
    if (lane == 31) {
      s_warp_cnt[warp] = w_cnt;
      s_warp_grp[warp] = w_grp;
    }
  }
  __syncthreads();

  if (warp == 0) {
    int bc = lane < 8 ? s_warp_cnt[lane] : 0;
    int bg = lane < 8 ? s_warp_grp[lane] : 0;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      const int nc = __shfl_up_sync(0xffffffffu, bc, off);
      const int ng = __shfl_up_sync(0xffffffffu, bg, off);
      if (lane >= off) {
        bc += nc;
        bg += ng;
      }
    }
    if (lane < 8) {
      s_warp_cnt[lane] = bc;
      s_warp_grp[lane] = bg;
    }
  }
  __syncthreads();

  if (tid < 256) {
    const int base_cnt = (warp > 0 ? s_warp_cnt[warp - 1] : 0) + w_cnt - cnt;
    const int base_grp = (warp > 0 ? s_warp_grp[warp - 1] : 0) + w_grp - act;
    s_offsets[tid] = base_cnt;
    s_gidx[tid] = base_grp;
  }

  for (int i = tid; i < num_slots; i += blockDim.x) {
    gids[i] = 0;
    goff[i] = num_slots;
  }
  if (tid == 0) goff[num_slots] = num_slots;
  __syncthreads();

  if (tid < 256 && cnt > 0) {
    const int g = s_gidx[tid];
    gids[g] = tid;
    goff[g] = s_offsets[tid];
  }
  __syncthreads();

  for (int i = tid; i < num_slots; i += blockDim.x) {
    const int e = s_ids[i];
    const int pos = atomicAdd(&s_offsets[e], 1);
    perm[pos] = i;
  }
}

// Dense TurboMind variant of the E256/K8 plan in 1Cat-vLLM 7bab446f6d.
// One CTA keeps a dense offset for every expert and scatters all selected
// slots. Threads / 32 warps select rows in parallel; the first 256 threads own
// one expert each in the count, scan and offset stages.
template <int MaxRows, int Threads>
static __global__
__launch_bounds__(Threads) void select_and_plan_e256_k8_dense_kernel(
    const half* __restrict__ logits, float* __restrict__ weights,
    int* __restrict__ offsets, int* __restrict__ input_rows,
    int* __restrict__ inverse, int m) {
  __shared__ int ids[MaxRows * 8];
  __shared__ int counts[256];
  __shared__ int cursors[256];
  __shared__ int warp_counts[8];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int slots = m * 8;
  if (tid < 256) counts[tid] = 0;
  for (int row = warp; row < m; row += Threads / 32) {
    select_row_e256_k8(logits + row * 256, weights + row * 8, ids + row * 8);
  }
  __syncthreads();
#pragma unroll
  for (int base = 0; base < MaxRows * 8; base += Threads) {
    const int slot = base + tid;
    if (slot < slots) atomicAdd(&counts[ids[slot]], 1);
  }
  __syncthreads();

  int count = 0;
  int inclusive = 0;
  if (tid < 256) {
    count = counts[tid];
    inclusive = count;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int prev = __shfl_up_sync(0xffffffffu, inclusive, off);
      if (lane >= off) inclusive += prev;
    }
    if (lane == 31) warp_counts[warp] = inclusive;
  }
  __syncthreads();

  if (warp == 0) {
    int total = lane < 8 ? warp_counts[lane] : 0;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      const int prev = __shfl_up_sync(0xffffffffu, total, off);
      if (lane >= off) total += prev;
    }
    if (lane < 8) warp_counts[lane] = total;
  }
  __syncthreads();

  if (tid < 256) {
    const int first =
        (warp > 0 ? warp_counts[warp - 1] : 0) + inclusive - count;
    offsets[tid] = first;
    cursors[tid] = first;
  }
  if (tid == 0) offsets[256] = slots;
  __syncthreads();
#pragma unroll
  for (int base = 0; base < MaxRows * 8; base += Threads) {
    const int slot = base + tid;
    if (slot < slots) {
      const int sorted_slot = atomicAdd(&cursors[ids[slot]], 1);
      input_rows[sorted_slot] = slot / 8;
      inverse[slot] = sorted_slot;
    }
  }
}

// Single-CTA routing planner for E <= 256, num_slots <= 512.
// Groups have the same offsets as the stable sort. Slots within one group
// can arrive in any order and the expert kernels write by original slot.
static __global__ void plan_skinny_routes_e256_kernel(
    const int* __restrict__ flat_ids, int* __restrict__ perm,
    int* __restrict__ gids, int* __restrict__ goff, int num_slots) {
  __shared__ int s_ids[512];
  __shared__ int s_counts[256];
  __shared__ int s_offsets[256];
  __shared__ int s_gidx[256];
  __shared__ int s_warp_cnt[8];
  __shared__ int s_warp_grp[8];

  const int tid = threadIdx.x;  // 0..255
  const int warp = tid >> 5;
  const int lane = tid & 31;

  s_counts[tid] = 0;
  for (int i = tid; i < num_slots; i += 256) {
    s_ids[i] = flat_ids[i];
  }
  __syncthreads();

  for (int i = tid; i < num_slots; i += 256) {
    const int e = s_ids[i];
    if (e >= 0 && e < 256) atomicAdd(&s_counts[e], 1);
  }
  __syncthreads();

  // Warp-level inclusive scan of counts and active-group flags.
  const int cnt = s_counts[tid];
  const int act = cnt > 0 ? 1 : 0;
  int w_cnt = cnt;
  int w_grp = act;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int n_cnt = __shfl_up_sync(0xffffffffu, w_cnt, off);
    const int n_grp = __shfl_up_sync(0xffffffffu, w_grp, off);
    if (lane >= off) {
      w_cnt += n_cnt;
      w_grp += n_grp;
    }
  }
  if (lane == 31) {
    s_warp_cnt[warp] = w_cnt;
    s_warp_grp[warp] = w_grp;
  }
  __syncthreads();

  if (warp == 0) {
    int bc = lane < 8 ? s_warp_cnt[lane] : 0;
    int bg = lane < 8 ? s_warp_grp[lane] : 0;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      const int nc = __shfl_up_sync(0xffffffffu, bc, off);
      const int ng = __shfl_up_sync(0xffffffffu, bg, off);
      if (lane >= off) {
        bc += nc;
        bg += ng;
      }
    }
    if (lane < 8) {
      s_warp_cnt[lane] = bc;
      s_warp_grp[lane] = bg;
    }
  }
  __syncthreads();

  const int base_cnt = (warp > 0 ? s_warp_cnt[warp - 1] : 0) + w_cnt - cnt;
  const int base_grp = (warp > 0 ? s_warp_grp[warp - 1] : 0) + w_grp - act;
  s_offsets[tid] = base_cnt;
  s_gidx[tid] = base_grp;

  for (int i = tid; i < num_slots; i += 256) {
    gids[i] = 0;
    goff[i] = num_slots;
  }
  if (tid == 0) goff[num_slots] = num_slots;
  __syncthreads();

  if (cnt > 0) {
    const int g = s_gidx[tid];
    gids[g] = tid;
    goff[g] = s_offsets[tid];
  }
  __syncthreads();
  // O(1) parallel scatter into per-expert slot ranges (replaces O(num_slots)
  // serial scan).
  for (int i = tid; i < num_slots; i += 256) {
    const int e = s_ids[i];
    const int pos = atomicAdd(&s_offsets[e], 1);
    perm[pos] = i;
  }
}

// Preserve the quantizer's independent 256-column blocks. In the first
// block of each row, one warp also produces routing results. Both outputs
// become ready at the same kernel boundary; no cross-CTA handoff is needed.
__global__ void select_quantize_kernel(const half* logits, const half* x,
                                       float* weights, int* ids, int* source,
                                       vllm::sm70_gguf::Q8_1* q8, int m) {
  const int row = blockIdx.y, lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (blockIdx.x == 0 && warp == 0)
    select_row(logits + row * 512, weights + row * 10, ids + row * 10,
               source + row * 10, m, row);
  const int packet = row * 80 + blockIdx.x * 8 + warp;
  const int k = blockIdx.x * 256 + warp * 32 + lane;
  vllm::sm70_gguf::quantize_q8_1_warp(q8 + packet,
                                      __half2float(x[row * 2560 + k]));
}

// Fused FP32-accumulated weighted reduction across top_k routed expert outputs:
// out[row, col] = half(sum_{k=0..top_k-1} float(y2[row, k, col]) * weights[row,
// k]). Replaces 4 PyTorch launches (mul + sum + cast + copy_) with a single
// vectorized kernel.
static __global__ __launch_bounds__(256, 4) void skinny_weighted_reduce_kernel(
    half* __restrict__ out, const half* __restrict__ y2,
    const float* __restrict__ weights, int hidden, int top_k) {
  __shared__ float s_w[16];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (tid < top_k) {
    s_w[tid] = __ldg(weights + static_cast<size_t>(row) * top_k + tid);
  }
  __syncthreads();
  const int col = (blockIdx.y * 256 + tid) * 8;
  if (col >= hidden) return;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const half* row_base = y2 + static_cast<size_t>(row) * top_k * hidden + col;
  for (int k = 0; k < top_k; ++k) {
    const float w = s_w[k];
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
        row_base + static_cast<size_t>(k) * hidden));
    const half* vh = reinterpret_cast<const half*>(&v);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc[j] = __fmaf_rn(__half2float(vh[j]), w, acc[j]);
    }
  }
  uint4 dst;
  half* dh = reinterpret_cast<half*>(&dst);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    dh[j] = __float2half_rn(acc[j]);
  }
  *reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * hidden + col) =
      dst;
}

}  // namespace vllm::sm70_router
