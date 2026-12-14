// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Prefill operators from 1CatAI/1Cat-vLLM commit
// 50dbe39f629119c51d9d3e10fa84173a17992c1b.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <type_traits>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/library.h>
#include <torch/types.h>

namespace vllm_fn_sm70 {

template <typename WeightT>
__global__ __launch_bounds__(256, 4) void gdn_rmsnorm_gated_d128_sigmoid_kernel(
    half* __restrict__ out, const half* __restrict__ x,
    const half* __restrict__ z, const WeightT* __restrict__ weight, int64_t zs0,
    int num_heads, int total_heads, float eps) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  float wf[4];
  if constexpr (std::is_same_v<WeightT, float>) {
    const float4 wf4 =
        __ldg(reinterpret_cast<const float4*>(weight + lane * 4));
    wf[0] = wf4.x;
    wf[1] = wf4.y;
    wf[2] = wf4.z;
    wf[3] = wf4.w;
  } else {
    const uint2 wu2 = __ldg(reinterpret_cast<const uint2*>(weight + lane * 4));
    const half* wh = reinterpret_cast<const half*>(&wu2);
#pragma unroll
    for (int j = 0; j < 4; ++j) wf[j] = __half2float(wh[j]);
  }

  for (int idx = blockIdx.x * 8 + warp; idx < total_heads;
       idx += gridDim.x * 8) {
    const int m = idx / num_heads;
    const int h = idx - m * num_heads;
    const uint2 xu2 = __ldg(reinterpret_cast<const uint2*>(
        x + static_cast<int64_t>(idx) * 128 + lane * 4));
    const uint2 zu2 = __ldg(reinterpret_cast<const uint2*>(
        z + static_cast<int64_t>(m) * zs0 + h * 128 + lane * 4));
    const half* xh = reinterpret_cast<const half*>(&xu2);
    const half* zh = reinterpret_cast<const half*>(&zu2);

    float xf[4];
    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      xf[j] = __half2float(xh[j]);
      sq = __fmaf_rn(xf[j], xf[j], sq);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      sq += __shfl_xor_sync(0xffffffffu, sq, o);
    }
    const float rstd = rsqrtf(sq * (1.0f / 128.0f) + eps);

    uint2 yu2;
    half* yh = reinterpret_cast<half*>(&yu2);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float zf = __half2float(zh[j]);
      const float gate = 1.0f / (1.0f + expf(-zf));
      yh[j] = __float2half_rn((xf[j] * rstd * wf[j]) * gate);
    }
    *reinterpret_cast<uint2*>(out + static_cast<int64_t>(idx) * 128 +
                              lane * 4) = yu2;
  }
}

void gdn_rmsnorm_gated_d128_sigmoid_out(torch::Tensor out, torch::Tensor x,
                                        torch::Tensor z, torch::Tensor weight,
                                        double eps) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int M = static_cast<int>(x.size(0));
  const int H = static_cast<int>(x.size(1));
  if (M == 0 || H == 0) return;
  const int total_heads = M * H;
  const int ctas = std::min((total_heads + 7) / 8, 320);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (weight.scalar_type() == at::kFloat) {
    gdn_rmsnorm_gated_d128_sigmoid_kernel<float><<<ctas, 256, 0, stream>>>(
        reinterpret_cast<half*>(out.data_ptr()),
        reinterpret_cast<const half*>(x.data_ptr()),
        reinterpret_cast<const half*>(z.data_ptr()), weight.data_ptr<float>(),
        z.stride(0), H, total_heads, static_cast<float>(eps));
  } else {
    gdn_rmsnorm_gated_d128_sigmoid_kernel<half><<<ctas, 256, 0, stream>>>(
        reinterpret_cast<half*>(out.data_ptr()),
        reinterpret_cast<const half*>(x.data_ptr()),
        reinterpret_cast<const half*>(z.data_ptr()),
        reinterpret_cast<const half*>(weight.data_ptr()), z.stride(0), H,
        total_heads, static_cast<float>(eps));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace qsa_sm70 {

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

__device__ __forceinline__ float fast_exp2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

// Encode each block with a power-of-two microblock pitch. The cache
// itself can use a non-power-of-two block size (e.g. 400 tokens).
int qsa_page4_block_shift(int page_size) {
  return 31 - __builtin_clz(page_size / 2 - 1);
}

// Fast SMEM Hash-Union + Warp-Ballot Compact QSA Page4 Planner (SM70):
// Replaces 8192-slot 36-bit CUB radix sort (~9.6 ms/10L -> ~0.5 ms/10L = ~19x!)
// Supports Q_GROUP=8 (uint32_t masks, HASH_CAP=8192) and Q_GROUP=16 (uint64_t
// masks, HASH_CAP=4096 or 8192).
__device__ __forceinline__ int qsa_fast_phys_mb(
    int token, int request_idx, const int* __restrict__ block_table,
    int64_t bt_stride, int bt_width, int page_size, int pages_per_blk,
    int num_cache_blocks) {
  const int logical_blk = token / page_size;
  if (logical_blk < 0 || logical_blk >= bt_width) return -1;
  const int phys_blk =
      __ldg(block_table + static_cast<int64_t>(request_idx) * bt_stride +
            logical_blk);
  if (phys_blk < 0 || phys_blk >= num_cache_blocks) return -1;
  const int offset_in_blk = token - logical_blk * page_size;
  return phys_blk * pages_per_blk + (offset_in_blk >> 2);
}

template <int Q_GROUP, int HASH_CAP>
__global__
__launch_bounds__(256, HASH_CAP <= 4096 ? 2 : 1) void qsa_sparse_page4_plan_fast_kernel(
    const int* __restrict__ logical_indices,
    const int* __restrict__ request_block_table,
    const int* __restrict__ token_to_req,
    const int64_t* __restrict__ query_positions,
    const int* __restrict__ sequence_lengths,
    int32_t* __restrict__ output_blocks, void* __restrict__ output_masks_void,
    int32_t* __restrict__ output_seq_lens, int selection_width,
    int64_t logical_indices_stride, int64_t request_block_table_stride,
    int num_requests, int block_table_width, int output_width, int page_size,
    int pages_per_blk, int num_cache_blocks) {
  extern __shared__ __align__(16) uint32_t s_raw[];
  uint32_t* s_keys = s_raw;
  uint32_t* s_mlo = s_raw + HASH_CAP;
  uint32_t* s_mhi = (Q_GROUP == 16) ? (s_raw + 2 * HASH_CAP) : nullptr;

  const int group_idx = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;

  for (int slot = tid; slot < HASH_CAP; slot += 256) {
    s_keys[slot] = 0xffffffffu;
    s_mlo[slot] = 0u;
    if constexpr (Q_GROUP == 16) {
      s_mhi[slot] = 0u;
    }
  }
  if (tid == 0) {
    output_seq_lens[group_idx] = 0;
  }
  __syncthreads();

  // A single sequence can index masks by logical page. Prefix blocks
  // shared across requests are fine, but two logical blocks in this
  // sequence must not alias. Reuse the hash scratch for this check.
  bool ordered = false;
  if constexpr (Q_GROUP == 16) {
    if (num_requests == 1 && output_width <= HASH_CAP) {
      const int length = __ldg(sequence_lengths);
      const int blocks = (length + page_size - 1) / page_size;
      bool invalid = length <= 0 || length > output_width * 4 ||
                     blocks > block_table_width;
      if (!invalid) {
        for (int i = tid; i < blocks; i += 256) {
          const int block = __ldg(request_block_table + i);
          if (block < 0 || block >= num_cache_blocks) {
            invalid = true;
            break;
          }
          unsigned slot = static_cast<unsigned>(block) & (HASH_CAP - 1);
          while (true) {
            auto prev = atomicCAS(s_keys + slot, 0xffffffffu, block);
            if (prev == 0xffffffffu) break;
            if (prev == static_cast<unsigned>(block)) {
              invalid = true;
              break;
            }
            slot = (slot + 1) & (HASH_CAP - 1);
          }
        }
      }
      ordered = !__syncthreads_or(invalid);
      if (!ordered) {
        for (int slot = tid; slot < HASH_CAP; slot += 256)
          s_keys[slot] = 0xffffffffu;
        __syncthreads();
      }
    }
  }
  auto page_id = [&](int token, int req) {
    if (ordered) return token >> 2;
    return qsa_fast_phys_mb(token, req, request_block_table,
                            request_block_table_stride, block_table_width,
                            page_size, pages_per_blk, num_cache_blocks);
  };
  auto insert_mask = [&](int page, uint32_t mlo, uint32_t mhi) {
    if (page < 0) return;
    if (ordered) {
      if (mlo) atomicOr(s_mlo + page, mlo);
      if (mhi) atomicOr(s_mhi + page, mhi);
      return;
    }
    const uint32_t key = static_cast<uint32_t>(page);
    uint32_t slot = (key * 2654435761u) & (HASH_CAP - 1);
    for (int p = 0; p < HASH_CAP; ++p) {
      uint32_t prev = atomicCAS(&s_keys[slot], 0xffffffffu, key);
      if (prev == 0xffffffffu || prev == key) {
        if (mlo != 0u) atomicOr(&s_mlo[slot], mlo);
        if constexpr (Q_GROUP == 16) {
          if (mhi != 0u) atomicOr(&s_mhi[slot], mhi);
        }
        return;
      }
      slot = (slot + 1u) & (HASH_CAP - 1);
    }
    // Sixteen disjoint top-2048 selections can fill the entire hash.
    // A caller with room for the partial pages can emit any excess masks
    // directly. Compaction appends after them using the same counter.
    if (output_width > HASH_CAP) {
      const int pos = atomicAdd(&output_seq_lens[group_idx], 1);
      if (pos < output_width) {
        const int64_t i = static_cast<int64_t>(group_idx) * output_width + pos;
        output_blocks[i] = page;
        if constexpr (Q_GROUP == 16) {
          static_cast<uint64_t*>(output_masks_void)[i] =
              static_cast<uint64_t>(mlo) | (static_cast<uint64_t>(mhi) << 32);
        } else {
          static_cast<uint32_t*>(output_masks_void)[i] = mlo;
        }
      }
    }
  };

  const int full_page4_count = selection_width >> 2;
  for (int selected_page = tid; selected_page < full_page4_count;
       selected_page += 256) {
    for (int query = 0; query < Q_GROUP; ++query) {
      const int row = group_idx * Q_GROUP + query;
      const int req_idx = __ldg(token_to_req + row);
      if (req_idx < 0 || req_idx >= num_requests) continue;
      const int seq_len = __ldg(sequence_lengths + req_idx);
      const int64_t q_vis = __ldg(query_positions + row) + 1;
      const int vis =
          (q_vis <= 0)
              ? 0
              : ((q_vis < seq_len) ? static_cast<int>(q_vis) : max(seq_len, 0));
      const int row_p4 = min(min(vis >> 2, seq_len >> 2), full_page4_count);
      if (selected_page >= row_p4) continue;
      const int* sel = logical_indices +
                       static_cast<int64_t>(row) * logical_indices_stride +
                       selected_page * 4;
      const int t0 = __ldg(sel);
      if (t0 < 0) continue;
      const bool full_p4 =
          ((t0 & 3) == 0) && (t0 + 3 < seq_len) && (__ldg(sel + 1) == t0 + 1) &&
          (__ldg(sel + 2) == t0 + 2) && (__ldg(sel + 3) == t0 + 3);
      if (full_p4) {
        const int mb = page_id(t0, req_idx);
        if constexpr (Q_GROUP == 8) {
          insert_mask(mb, 0xFu << (query * 4), 0u);
        } else {
          if (query < 8) {
            insert_mask(mb, 0xFu << (query * 4), 0u);
          } else {
            insert_mask(mb, 0u, 0xFu << ((query - 8) * 4));
          }
        }
      } else {
#pragma unroll
        for (int off = 0; off < 4; ++off) {
          const int tok = __ldg(sel + off);
          if (tok >= 0 && tok < seq_len) {
            const int mb = page_id(tok, req_idx);
            if constexpr (Q_GROUP == 8) {
              insert_mask(mb, 1u << (query * 4 + (tok & 3)), 0u);
            } else {
              if (query < 8) {
                insert_mask(mb, 1u << (query * 4 + (tok & 3)), 0u);
              } else {
                insert_mask(mb, 0u, 1u << ((query - 8) * 4 + (tok & 3)));
              }
            }
          }
        }
      }
    }
  }

  // Handle tail tokens (visible_tokens % 4)
  if (tid < Q_GROUP) {
    const int query = tid;
    const int row = group_idx * Q_GROUP + query;
    const int req_idx = __ldg(token_to_req + row);
    if (req_idx >= 0 && req_idx < num_requests) {
      const int seq_len = __ldg(sequence_lengths + req_idx);
      const int64_t q_vis = __ldg(query_positions + row) + 1;
      const int vis =
          (q_vis <= 0)
              ? 0
              : ((q_vis < seq_len) ? static_cast<int>(q_vis) : max(seq_len, 0));
      const int p4_cnt = min(min(vis >> 2, seq_len >> 2), full_page4_count);
      const int tail_cnt = vis & 3;
      const int tail_idx = p4_cnt * 4;
      const int sel_tail =
          (tail_idx < selection_width)
              ? __ldg(logical_indices +
                      static_cast<int64_t>(row) * logical_indices_stride +
                      tail_idx)
              : -1;
      const int exp_tail = (vis >> 2) * 4;
      if (tail_cnt > 0 && sel_tail == exp_tail && sel_tail < seq_len) {
        const int mb = page_id(sel_tail, req_idx);
        const uint32_t tmask = (1u << tail_cnt) - 1u;
        if constexpr (Q_GROUP == 8) {
          insert_mask(mb, tmask << (query * 4), 0u);
        } else {
          if (query < 8) {
            insert_mask(mb, tmask << (query * 4), 0u);
          } else {
            insert_mask(mb, 0u, tmask << ((query - 8) * 4));
          }
        }
      }
    }
  }
  __syncthreads();

  // Warp-ballot compaction directly to output_blocks & output_masks (zero
  // sort!)
  int32_t* out_b =
      output_blocks + static_cast<int64_t>(group_idx) * output_width;
  uint32_t* out_m32 = reinterpret_cast<uint32_t*>(output_masks_void) +
                      static_cast<int64_t>(group_idx) * output_width;
  uint64_t* out_m64 = reinterpret_cast<uint64_t*>(output_masks_void) +
                      static_cast<int64_t>(group_idx) * output_width;

  if (ordered) {
    // Prefix-sum the eight contiguous warp ranges in logical order.
    // Physical block allocation and warp arrival order can both change
    // across runs. Neither should change the online softmax reduction.
    constexpr int span = HASH_CAP / 8;
    const int warp = tid / 32;
    const int end = (warp + 1) * span;
    int count = 0;
    for (int j = warp * span + lane; j < end; j += 32) {
      count += __popc(__ballot_sync(0xffffffffu, (s_mlo[j] | s_mhi[j]) != 0));
    }
    if (lane == 0) s_keys[warp] = count;
    __syncthreads();
    int pos = 0;
    for (int w = 0; w < warp; ++w) pos += s_keys[w];
    if (tid == 224) output_seq_lens[group_idx] = 4 * (pos + count);
    for (int j = warp * span + lane; j < end; j += 32) {
      const uint64_t mask = s_mlo[j] | (static_cast<uint64_t>(s_mhi[j]) << 32);
      const unsigned bits = __ballot_sync(0xffffffffu, mask != 0);
      if (mask) {
        const int index = pos + __popc(bits & ((1u << lane) - 1u));
        out_b[index] = qsa_fast_phys_mb(
            4 * j, 0, request_block_table, request_block_table_stride,
            block_table_width, page_size, pages_per_blk, num_cache_blocks);
        out_m64[index] = mask;
      }
      pos += __popc(bits);
    }
    return;
  }

  for (int base = 0; base < HASH_CAP; base += 256) {
    const int slot = base + tid;
    const uint32_t key = s_keys[slot];
    const uint32_t mlo = (key != 0xffffffffu) ? s_mlo[slot] : 0u;
    const uint32_t mhi =
        (Q_GROUP == 16 && key != 0xffffffffu) ? s_mhi[slot] : 0u;
    const bool valid = (key != 0xffffffffu) && ((mlo | mhi) != 0u);
    const uint32_t ballot = __ballot_sync(0xffffffffu, valid);
    if (ballot != 0u) {
      int warp_base = 0;
      if (lane == 0) {
        warp_base = atomicAdd(&output_seq_lens[group_idx], __popc(ballot));
      }
      warp_base = __shfl_sync(0xffffffffu, warp_base, 0);
      if (valid) {
        const int pos = warp_base + __popc(ballot & ((1u << lane) - 1u));
        if (pos < output_width) {
          out_b[pos] = static_cast<int32_t>(key);
          if constexpr (Q_GROUP == 8) {
            out_m32[pos] = mlo;
          } else {
            out_m64[pos] =
                static_cast<uint64_t>(mlo) | (static_cast<uint64_t>(mhi) << 32);
          }
        }
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
    const int pages = min(output_seq_lens[group_idx], output_width);
    output_seq_lens[group_idx] = pages * 4;
  }
}

void qsa_sparse_page4_plan_sm70_out(
    torch::Tensor logical_indices, torch::Tensor block_table,
    torch::Tensor token_to_req, torch::Tensor query_positions,
    torch::Tensor sequence_lengths, torch::Tensor output_blocks,
    torch::Tensor output_masks, torch::Tensor output_seq_lens,
    int64_t page_size, int64_t num_cache_blocks, int64_t q_group,
    bool use_small_hash) {
  const c10::cuda::CUDAGuard guard(logical_indices.device());
  const int pages_per_blk = 1 << qsa_page4_block_shift(page_size);
  const int num_rows = static_cast<int>(logical_indices.size(0));
  const int sel_width = static_cast<int>(logical_indices.size(1));
  TORCH_CHECK(q_group == 8 || q_group == 16);
  TORCH_CHECK(num_rows % q_group == 0);
  const int num_groups = num_rows / static_cast<int>(q_group);
  if (num_groups == 0) return;
  const int num_reqs = static_cast<int>(sequence_lengths.numel());
  const int bt_width = static_cast<int>(block_table.size(1));
  const int out_width = static_cast<int>(output_blocks.size(1));
  auto stream = at::cuda::getCurrentCUDAStream();

  if (q_group == 8) {
    constexpr size_t smem_8k = 8192 * 2 * sizeof(uint32_t);  // 64 KiB
    static bool cfg_q8 = false;
    if (!cfg_q8) {
      cudaFuncSetAttribute(qsa_sparse_page4_plan_fast_kernel<8, 8192>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           smem_8k);
      cudaFuncSetAttribute(qsa_sparse_page4_plan_fast_kernel<8, 8192>,
                           cudaFuncAttributePreferredSharedMemoryCarveout,
                           cudaSharedmemCarveoutMaxShared);
      cfg_q8 = true;
    }
    qsa_sparse_page4_plan_fast_kernel<8, 8192>
        <<<num_groups, 256, smem_8k, stream>>>(
            logical_indices.data_ptr<int32_t>(),
            block_table.data_ptr<int32_t>(), token_to_req.data_ptr<int32_t>(),
            query_positions.data_ptr<int64_t>(),
            sequence_lengths.data_ptr<int32_t>(),
            output_blocks.data_ptr<int32_t>(), output_masks.data_ptr(),
            output_seq_lens.data_ptr<int32_t>(), sel_width,
            logical_indices.stride(0), block_table.stride(0), num_reqs,
            bt_width, out_width, static_cast<int>(page_size),
            static_cast<int>(pages_per_blk),
            static_cast<int>(num_cache_blocks));
  } else if (use_small_hash) {
    constexpr size_t smem_4k =
        4096 * 3 * sizeof(uint32_t);  // 48 KiB -> 2 CTA/SM!
    static bool cfg_q16s = false;
    if (!cfg_q16s) {
      cudaFuncSetAttribute(qsa_sparse_page4_plan_fast_kernel<16, 4096>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           smem_4k);
      cudaFuncSetAttribute(qsa_sparse_page4_plan_fast_kernel<16, 4096>,
                           cudaFuncAttributePreferredSharedMemoryCarveout,
                           cudaSharedmemCarveoutMaxShared);
      cfg_q16s = true;
    }
    qsa_sparse_page4_plan_fast_kernel<16, 4096>
        <<<num_groups, 256, smem_4k, stream>>>(
            logical_indices.data_ptr<int32_t>(),
            block_table.data_ptr<int32_t>(), token_to_req.data_ptr<int32_t>(),
            query_positions.data_ptr<int64_t>(),
            sequence_lengths.data_ptr<int32_t>(),
            output_blocks.data_ptr<int32_t>(), output_masks.data_ptr(),
            output_seq_lens.data_ptr<int32_t>(), sel_width,
            logical_indices.stride(0), block_table.stride(0), num_reqs,
            bt_width, out_width, static_cast<int>(page_size),
            static_cast<int>(pages_per_blk),
            static_cast<int>(num_cache_blocks));
  } else {
    constexpr size_t smem_8k = 8192 * 3 * sizeof(uint32_t);  // 96 KiB exact!
    static bool cfg_q16l = false;
    if (!cfg_q16l) {
      cudaFuncSetAttribute(qsa_sparse_page4_plan_fast_kernel<16, 8192>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           smem_8k);
      cudaFuncSetAttribute(qsa_sparse_page4_plan_fast_kernel<16, 8192>,
                           cudaFuncAttributePreferredSharedMemoryCarveout,
                           cudaSharedmemCarveoutMaxShared);
      cfg_q16l = true;
    }
    qsa_sparse_page4_plan_fast_kernel<16, 8192>
        <<<num_groups, 256, smem_8k, stream>>>(
            logical_indices.data_ptr<int32_t>(),
            block_table.data_ptr<int32_t>(), token_to_req.data_ptr<int32_t>(),
            query_positions.data_ptr<int64_t>(),
            sequence_lengths.data_ptr<int32_t>(),
            output_blocks.data_ptr<int32_t>(), output_masks.data_ptr(),
            output_seq_lens.data_ptr<int32_t>(), sel_width,
            logical_indices.stride(0), block_table.stride(0), num_reqs,
            bt_width, out_width, static_cast<int>(page_size),
            static_cast<int>(pages_per_blk),
            static_cast<int>(num_cache_blocks));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

struct QsaInt8ScalePlane {
  const float* data;
  int64_t block_stride;
  int64_t token_stride;
};

// 2-CTA/SM (16 warps/SM!) D=256 half-streaming QSA sparse page4 kernel:
//   - G=8, Q_GROUP=8  (TP1/TP2, uint32_t masks, 64 Q-rows)
//   - G=4, Q_GROUP=16 (TP4,     uint64_t masks, 64 Q-rows -> 2x fewer KV
//   reads!)
// SMEM = Q[64][264] (33.8 KB) + KV[32][136] (8.7 KB) + P[64][40] (5.1 KB)
// = 47.6 KB <= 48 KiB! Includes warp-level empty-tile skip when a warp's
// queries attend to 0 pages in a BN=32 tile!
template <int G, typename KvT = half>
__global__ __launch_bounds__(256, 2) void qsa_sparse_page4_fwd_d256_2cta_kernel(
    const half* __restrict__ q, const KvT* __restrict__ k_cache,
    const KvT* __restrict__ v_cache, half* __restrict__ out,
    const int32_t* __restrict__ group_pages,
    const void* __restrict__ token_masks_void,
    const int32_t* __restrict__ group_seq_lens, int num_kv_heads, int max_pages,
    int ppb_shift, int ppb_mask, int64_t k_sb, int64_t k_st, int64_t k_sh,
    int64_t v_sb, int64_t v_st, int64_t v_sh, float log2_scale,
    QsaInt8ScalePlane sk, QsaInt8ScalePlane sv) {
  constexpr bool kInt8 = std::is_same_v<KvT, int8_t>;
  static_assert(!kInt8 || G == 4);
  constexpr int kQGroup = 64 / G;  // 8 for G=8, 16 for G=4
  constexpr int kThreads = 256;
  constexpr int kQRows = 64;
  constexpr int kStrideD = 264;
  constexpr int kStrideHalf = 136;  // 128 + 8 halves -> conflict-free uint4
  constexpr int kStrideP = 40;
  using MaskT = std::conditional_t<G == 4, uint64_t, uint32_t>;

  struct Smem2Cta {
    half Q[kQRows][kStrideD];  // 33,792 B
    half KV[32][kStrideHalf];  //  8,704 B
    half P[kQRows][kStrideP];  //  5,120 B
    MaskT masks[8];            // 32 or 64 B
  };  // <= 47,680 B -> 2 CTAs/SM <= 96 KiB!
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& smem = *reinterpret_cast<Smem2Cta*>(smem_raw);

  const int group_idx = blockIdx.x;
  const int kv_h = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;

  const int seq_len_tokens = group_seq_lens[group_idx];
  const int num_pages = min((seq_len_tokens + 3) >> 2, max_pages);
  const int total_q_heads = num_kv_heads * G;
  const int q_tok_base = group_idx * kQGroup;
  const int q_head_base = kv_h * G;

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int vid = tid + i * kThreads;
    const int qr = vid >> 5;
    const int dc8 = (vid & 31) * 8;
    const int q_loc = (G == 8) ? (qr >> 3) : (qr >> 2);
    const int h_loc = (G == 8) ? (qr & 7) : (qr & 3);
    const int64_t q_off =
        (static_cast<int64_t>(q_tok_base + q_loc) * total_q_heads +
         (q_head_base + h_loc)) *
            256 +
        dc8;
    *reinterpret_cast<uint4*>(&smem.Q[qr][dc8]) =
        __ldg(reinterpret_cast<const uint4*>(q + q_off));
  }

  const int32_t* g_pages_row =
      group_pages + static_cast<int64_t>(group_idx) * max_pages;
  const MaskT* g_masks_row = reinterpret_cast<const MaskT*>(token_masks_void) +
                             static_cast<int64_t>(group_idx) * max_pages;
  const KvT* k_head_base = k_cache + static_cast<int64_t>(kv_h) * k_sh;
  const KvT* v_head_base = v_cache + static_cast<int64_t>(kv_h) * v_sh;

  using KvLoadT = std::conditional_t<kInt8, uint2, uint4>;
  KvLoadT kv_r[2];
  float scales[2];
  uint4 kv_half[2];
  auto prefetch_half = [&](const KvT* base, int64_t sb, int64_t st,
                           int page_base, int d_off, QsaInt8ScalePlane plane) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int vid = tid + i * kThreads;
      const int tok32 = vid >> 4;
      const int dc8 = (vid & 15) * 8;
      const int pi = page_base + (tok32 >> 2);
      KvLoadT val{};
      float scale = 0.0f;
      if (pi < num_pages) {
        const MaskT mk = __ldg(g_masks_row + pi);
        if (mk != static_cast<MaskT>(0)) {
          const int mb = __ldg(g_pages_row + pi);
          const int pb = mb >> ppb_shift;
          const int sub_t = ((mb & ppb_mask) << 2) | (tok32 & 3);
          val = __ldg(reinterpret_cast<const KvLoadT*>(
              base + static_cast<int64_t>(pb) * sb +
              static_cast<int64_t>(sub_t) * st + d_off + dc8));
          if constexpr (kInt8) {
            scale = __ldg(plane.data +
                          static_cast<int64_t>(pb) * plane.block_stride +
                          static_cast<int64_t>(sub_t) * plane.token_stride);
          }
        }
      }
      kv_r[i] = val;
      if constexpr (kInt8) scales[i] = scale;
    }
  };
  // Convert signed bytes to exact floats before the store barrier. PRMT
  // forms 2^23 + (byte ^ 0x80), then subtraction recovers the signed value.
  auto convert_half = [&]() {
    if constexpr (kInt8) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const uint32_t w[2] = {kv_r[i].x ^ 0x80808080u,
                               kv_r[i].y ^ 0x80808080u};
        auto* packed = reinterpret_cast<uint32_t*>(&kv_half[i]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t word = w[j >> 1];
          const int byte = (j & 1) * 2;
          const uint32_t bits_a =
              __byte_perm(word, 0x4B000000u, 0x7540u | byte);
          const uint32_t bits_b =
              __byte_perm(word, 0x4B000000u, 0x7540u | (byte + 1));
          const float a = __int_as_float(static_cast<int>(bits_a)) - 8388736.0f;
          const float b = __int_as_float(static_cast<int>(bits_b)) - 8388736.0f;
          const half2 h =
              __halves2half2(__float2half_rn(__fmul_rn(a, scales[i])),
                             __float2half_rn(__fmul_rn(b, scales[i])));
          packed[j] = *reinterpret_cast<const uint32_t*>(&h);
        }
      }
    }
  };
  auto store_half = [&]() {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int vid = tid + i * kThreads;
      const int tok32 = vid >> 4;
      const int dc8 = (vid & 15) * 8;
      auto* dst = reinterpret_cast<uint4*>(&smem.KV[tok32][dc8]);
      if constexpr (kInt8) {
        *dst = kv_half[i];
      } else {
        *dst = kv_r[i];
      }
    }
  };

  if (num_pages > 0) {
    prefetch_half(k_head_base, k_sb, k_st, 0, 0, sk);
    convert_half();
    store_half();
    if (tid < 8) {
      smem.masks[tid] =
          (tid < num_pages) ? __ldg(g_masks_row + tid) : static_cast<MaskT>(0);
    }
  }
  __syncthreads();

  const int mma_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int r0 = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int r2 = r0 + 2;
  const int c_lo = quad * 8 + (lane & 2);
  const int c_hi = c_lo + 4;
  const int p_lo = c_lo >> 2;
  const int p_hi = c_hi >> 2;
  const int b_lo = c_lo & 3;
  const int q_loc_w = (G == 8) ? wid : (wid * 2 + (lane >> 4));
  const int qr_w = wid * 8 + mma_row;
  const int kn_w = quad * 8 + mma_row;
  const int vk = lane & 3;
  const int vn_off = quad * 8 + ((lane & 16) ? 4 : 0);

  float rmax0 = -1e30f, rmax2 = -1e30f;
  float rsum0 = 0.0f, rsum2 = 0.0f;
  float O[8][8] = {};

  for (int page_base = 0; page_base < num_pages; page_base += 8) {
    uint32_t wmask = 0u;
    if constexpr (G == 8) {
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        wmask |= static_cast<uint32_t>(smem.masks[p] >> (wid * 4)) & 0xFu;
      }
    } else {
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        wmask |= static_cast<uint32_t>(smem.masks[p] >> (wid * 8)) & 0xFFu;
      }
    }
    const bool warp_active = (wmask != 0u);

    prefetch_half(k_head_base, k_sb, k_st, page_base, 128, sk);
    float s[8] = {};
    if (warp_active) {
#pragma unroll 4
      for (int k = 0; k < 128; k += 8) {
        const uint4 qa = *reinterpret_cast<const uint4*>(&smem.Q[qr_w][k]);
        const uint4 kb = *reinterpret_cast<const uint4*>(&smem.KV[kn_w][k]);
        FN_MMA_884_RC(s, qa.x, qa.y, kb.x, kb.y);
        FN_MMA_884_RC(s, qa.z, qa.w, kb.z, kb.w);
      }
    }
    convert_half();
    __syncthreads();
    store_half();
    __syncthreads();

    prefetch_half(v_head_base, v_sb, v_st, page_base, 0, sv);
    if (warp_active) {
#pragma unroll 4
      for (int k = 0; k < 128; k += 8) {
        const uint4 qa =
            *reinterpret_cast<const uint4*>(&smem.Q[qr_w][128 + k]);
        const uint4 kb = *reinterpret_cast<const uint4*>(&smem.KV[kn_w][k]);
        FN_MMA_884_RC(s, qa.x, qa.y, kb.x, kb.y);
        FN_MMA_884_RC(s, qa.z, qa.w, kb.z, kb.w);
      }

      const uint32_t m_lo =
          static_cast<uint32_t>(smem.masks[p_lo] >> (q_loc_w * 4)) & 0xFu;
      const uint32_t m_hi =
          static_cast<uint32_t>(smem.masks[p_hi] >> (q_loc_w * 4)) & 0xFu;
      const bool vc0 = (m_lo >> (b_lo + 0)) & 1u;
      const bool vc1 = (m_lo >> (b_lo + 1)) & 1u;
      const bool vc4 = (m_hi >> (b_lo + 0)) & 1u;
      const bool vc5 = (m_hi >> (b_lo + 1)) & 1u;

      const float s0 = vc0 ? (s[0] * log2_scale) : -1e30f;
      const float s1 = vc1 ? (s[1] * log2_scale) : -1e30f;
      const float s4 = vc4 ? (s[4] * log2_scale) : -1e30f;
      const float s5 = vc5 ? (s[5] * log2_scale) : -1e30f;
      const float s2 = vc0 ? (s[2] * log2_scale) : -1e30f;
      const float s3 = vc1 ? (s[3] * log2_scale) : -1e30f;
      const float s6 = vc4 ? (s[6] * log2_scale) : -1e30f;
      const float s7 = vc5 ? (s[7] * log2_scale) : -1e30f;

      float cur_m0 = fmaxf(fmaxf(s0, s1), fmaxf(s4, s5));
      float cur_m2 = fmaxf(fmaxf(s2, s3), fmaxf(s6, s7));
      cur_m0 = fmaxf(cur_m0, __shfl_xor_sync(0xffffffffu, cur_m0, 2));
      cur_m0 = fmaxf(cur_m0, __shfl_xor_sync(0xffffffffu, cur_m0, 4));
      cur_m0 = fmaxf(cur_m0, __shfl_xor_sync(0xffffffffu, cur_m0, 8));
      cur_m2 = fmaxf(cur_m2, __shfl_xor_sync(0xffffffffu, cur_m2, 2));
      cur_m2 = fmaxf(cur_m2, __shfl_xor_sync(0xffffffffu, cur_m2, 4));
      cur_m2 = fmaxf(cur_m2, __shfl_xor_sync(0xffffffffu, cur_m2, 8));

      const bool has0 = (cur_m0 > -1e29f);
      const bool has2 = (cur_m2 > -1e29f);
      const float new_m0 = has0 ? fmaxf(rmax0, cur_m0) : rmax0;
      const float new_m2 = has2 ? fmaxf(rmax2, cur_m2) : rmax2;
      const float alpha0 =
          (has0 && rmax0 > -1e29f) ? fast_exp2(rmax0 - new_m0) : 1.0f;
      const float alpha2 =
          (has2 && rmax2 > -1e29f) ? fast_exp2(rmax2 - new_m2) : 1.0f;

      const float p0 = (vc0 && has0) ? fast_exp2(s0 - new_m0) : 0.0f;
      const float p1 = (vc1 && has0) ? fast_exp2(s1 - new_m0) : 0.0f;
      const float p4 = (vc4 && has0) ? fast_exp2(s4 - new_m0) : 0.0f;
      const float p5 = (vc5 && has0) ? fast_exp2(s5 - new_m0) : 0.0f;
      const float p2 = (vc0 && has2) ? fast_exp2(s2 - new_m2) : 0.0f;
      const float p3 = (vc1 && has2) ? fast_exp2(s3 - new_m2) : 0.0f;
      const float p6 = (vc4 && has2) ? fast_exp2(s6 - new_m2) : 0.0f;
      const float p7 = (vc5 && has2) ? fast_exp2(s7 - new_m2) : 0.0f;

      float sum0 = (p0 + p1) + (p4 + p5);
      float sum2 = (p2 + p3) + (p6 + p7);
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 4);
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 8);
      sum2 += __shfl_xor_sync(0xffffffffu, sum2, 2);
      sum2 += __shfl_xor_sync(0xffffffffu, sum2, 4);
      sum2 += __shfl_xor_sync(0xffffffffu, sum2, 8);

      rsum0 = rsum0 * alpha0 + sum0;
      rsum2 = rsum2 * alpha2 + sum2;
      rmax0 = new_m0;
      rmax2 = new_m2;

      *reinterpret_cast<half2*>(&smem.P[wid * 8 + r0][c_lo]) =
          __floats2half2_rn(p0, p1);
      *reinterpret_cast<half2*>(&smem.P[wid * 8 + r0][c_hi]) =
          __floats2half2_rn(p4, p5);
      *reinterpret_cast<half2*>(&smem.P[wid * 8 + r2][c_lo]) =
          __floats2half2_rn(p2, p3);
      *reinterpret_cast<half2*>(&smem.P[wid * 8 + r2][c_hi]) =
          __floats2half2_rn(p6, p7);

      if (alpha0 != 1.0f || alpha2 != 1.0f) {
#pragma unroll
        for (int db = 0; db < 8; ++db) {
          O[db][0] *= alpha0;
          O[db][1] *= alpha0;
          O[db][4] *= alpha0;
          O[db][5] *= alpha0;
          O[db][2] *= alpha2;
          O[db][3] *= alpha2;
          O[db][6] *= alpha2;
          O[db][7] *= alpha2;
        }
      }
    }

    convert_half();
    __syncthreads();
    store_half();
    __syncthreads();

    prefetch_half(v_head_base, v_sb, v_st, page_base, 128, sv);
    if (warp_active) {
#pragma unroll 4
      for (int k = 0; k < 32; k += 4) {
        const uint2 pa =
            *reinterpret_cast<const uint2*>(&smem.P[wid * 8 + mma_row][k]);
        const int tv = k + vk;
#pragma unroll
        for (int db = 0; db < 4; ++db) {
          const uint2 vb =
              *reinterpret_cast<const uint2*>(&smem.KV[tv][db * 32 + vn_off]);
          FN_MMA_884_RR(O[db], pa.x, pa.y, vb.x, vb.y);
        }
      }
    }
    convert_half();
    __syncthreads();
    store_half();
    __syncthreads();

    const int next_pb = page_base + 8;
    if (next_pb < num_pages) {
      prefetch_half(k_head_base, k_sb, k_st, next_pb, 0, sk);
    }
    if (warp_active) {
#pragma unroll 4
      for (int k = 0; k < 32; k += 4) {
        const uint2 pa =
            *reinterpret_cast<const uint2*>(&smem.P[wid * 8 + mma_row][k]);
        const int tv = k + vk;
#pragma unroll
        for (int db = 0; db < 4; ++db) {
          const uint2 vb =
              *reinterpret_cast<const uint2*>(&smem.KV[tv][db * 32 + vn_off]);
          FN_MMA_884_RR(O[4 + db], pa.x, pa.y, vb.x, vb.y);
        }
      }
    }
    if (next_pb < num_pages) {
      convert_half();
      __syncthreads();
      store_half();
      if (tid < 8) {
        const int pi = next_pb + tid;
        smem.masks[tid] =
            (pi < num_pages) ? __ldg(g_masks_row + pi) : static_cast<MaskT>(0);
      }
      __syncthreads();
    }
  }

  const float inv0 = (rsum0 > 0.0f) ? (1.0f / rsum0) : 0.0f;
  const float inv2 = (rsum2 > 0.0f) ? (1.0f / rsum2) : 0.0f;
  const int h0 = (G == 8) ? r0 : (r0 & 3);
  const int h2 = (G == 8) ? r2 : (r2 & 3);
  half* out0 =
      out + (static_cast<int64_t>(q_tok_base + q_loc_w) * total_q_heads +
             (q_head_base + h0)) *
                256;
  half* out2 =
      out + (static_cast<int64_t>(q_tok_base + q_loc_w) * total_q_heads +
             (q_head_base + h2)) *
                256;

#pragma unroll
  for (int db = 0; db < 8; ++db) {
    const int d_lo = db * 32 + c_lo;
    const int d_hi = db * 32 + c_hi;
    *reinterpret_cast<half2*>(out0 + d_lo) =
        __floats2half2_rn(O[db][0] * inv0, O[db][1] * inv0);
    *reinterpret_cast<half2*>(out0 + d_hi) =
        __floats2half2_rn(O[db][4] * inv0, O[db][5] * inv0);
    *reinterpret_cast<half2*>(out2 + d_lo) =
        __floats2half2_rn(O[db][2] * inv2, O[db][3] * inv2);
    *reinterpret_cast<half2*>(out2 + d_hi) =
        __floats2half2_rn(O[db][6] * inv2, O[db][7] * inv2);
  }
}

void qsa_sparse_page4_fwd_d256_sm70_out(
    torch::Tensor out, torch::Tensor q, torch::Tensor k_cache,
    torch::Tensor v_cache, torch::Tensor group_pages, torch::Tensor token_masks,
    torch::Tensor group_seq_lens, double softmax_scale) {
  const c10::cuda::CUDAGuard guard(q.device());
  TORCH_CHECK(q.is_cuda() && q.dtype() == torch::kHalf && q.is_contiguous() &&
              q.dim() == 3 && q.size(2) == 256);
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kHalf &&
              out.is_contiguous() && out.sizes() == q.sizes());
  TORCH_CHECK(k_cache.is_cuda() && k_cache.dtype() == torch::kHalf &&
              v_cache.is_cuda() && v_cache.dtype() == torch::kHalf &&
              k_cache.dim() == 4 && v_cache.sizes() == k_cache.sizes() &&
              k_cache.size(3) == 256 && (k_cache.size(1) % 4 == 0) &&
              k_cache.stride(3) == 1 && v_cache.stride(3) == 1);
  const int64_t M = q.size(0);
  const int64_t num_groups = group_pages.size(0);
  TORCH_CHECK(num_groups > 0 && (M % num_groups == 0));
  const int64_t q_group = M / num_groups;
  TORCH_CHECK(q_group == 8 || q_group == 16);
  const int64_t num_q_heads = q.size(1);
  const int64_t num_kv_heads = k_cache.size(2);
  TORCH_CHECK(num_kv_heads > 0 && (num_q_heads % num_kv_heads == 0));
  const int64_t G = num_q_heads / num_kv_heads;
  TORCH_CHECK(G == 4 || G == 8,
              "qsa_sparse_page4_fwd_d256_sm70 supports G=4 or G=8, got ", G);
  TORCH_CHECK(q_group == 64 / G);
  const int ppb_shift = qsa_page4_block_shift(k_cache.size(1));
  const int ppb_mask = (1 << ppb_shift) - 1;

  TORCH_CHECK(group_pages.is_cuda() && group_pages.dtype() == torch::kInt32 &&
              group_pages.is_contiguous() && group_pages.dim() == 2);
  TORCH_CHECK(token_masks.is_cuda() && token_masks.is_contiguous() &&
              token_masks.sizes() == group_pages.sizes());
  if (q_group == 16) {
    TORCH_CHECK(G == 4 && token_masks.dtype() == torch::kInt64);
  } else {
    TORCH_CHECK(token_masks.scalar_type() == at::ScalarType::UInt32 ||
                token_masks.dtype() == torch::kInt32);
  }
  TORCH_CHECK(
      group_seq_lens.is_cuda() && group_seq_lens.dtype() == torch::kInt32 &&
      group_seq_lens.is_contiguous() && group_seq_lens.numel() == num_groups);

  const int max_pages = static_cast<int>(group_pages.size(1));
  const float log2_scale =
      static_cast<float>(softmax_scale * 1.4426950408889634);
  auto stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid(static_cast<unsigned>(num_groups),
                  static_cast<unsigned>(num_kv_heads));

  if (G == 8) {
    constexpr size_t smem_bytes =
        (64 * 264 + 32 * 136 + 64 * 40) * sizeof(half) + 8 * sizeof(uint32_t);
    static bool attr_g8 = false;
    if (!attr_g8) {
      cudaFuncSetAttribute(qsa_sparse_page4_fwd_d256_2cta_kernel<8>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           smem_bytes);
      cudaFuncSetAttribute(qsa_sparse_page4_fwd_d256_2cta_kernel<8>,
                           cudaFuncAttributePreferredSharedMemoryCarveout,
                           cudaSharedmemCarveoutMaxShared);
      attr_g8 = true;
    }
    qsa_sparse_page4_fwd_d256_2cta_kernel<8><<<grid, 256, smem_bytes, stream>>>(
        reinterpret_cast<const half*>(q.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(k_cache.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(v_cache.data_ptr<at::Half>()),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()),
        group_pages.data_ptr<int32_t>(), token_masks.data_ptr(),
        group_seq_lens.data_ptr<int32_t>(), static_cast<int>(num_kv_heads),
        max_pages, ppb_shift, ppb_mask, k_cache.stride(0), k_cache.stride(1),
        k_cache.stride(2), v_cache.stride(0), v_cache.stride(1),
        v_cache.stride(2), log2_scale, {}, {});
  } else if (q_group == 16) {
    constexpr size_t smem_bytes =
        (64 * 264 + 32 * 136 + 64 * 40) * sizeof(half) + 8 * sizeof(uint64_t);
    static bool attr_q16 = false;
    if (!attr_q16) {
      cudaFuncSetAttribute(qsa_sparse_page4_fwd_d256_2cta_kernel<4>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           smem_bytes);
      cudaFuncSetAttribute(qsa_sparse_page4_fwd_d256_2cta_kernel<4>,
                           cudaFuncAttributePreferredSharedMemoryCarveout,
                           cudaSharedmemCarveoutMaxShared);
      attr_q16 = true;
    }
    qsa_sparse_page4_fwd_d256_2cta_kernel<4><<<grid, 256, smem_bytes, stream>>>(
        reinterpret_cast<const half*>(q.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(k_cache.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(v_cache.data_ptr<at::Half>()),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()),
        group_pages.data_ptr<int32_t>(), token_masks.data_ptr(),
        group_seq_lens.data_ptr<int32_t>(), static_cast<int>(num_kv_heads),
        max_pages, ppb_shift, ppb_mask, k_cache.stride(0), k_cache.stride(1),
        k_cache.stride(2), v_cache.stride(0), v_cache.stride(1),
        v_cache.stride(2), log2_scale, {}, {});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// 35B TP4 planar INT8. The caller supplies a Q16 plan on the current stream.
// Lengths count four tokens per active page entry. Each nonzero mask needs a
// valid physical microblock ID and finite dequantization for all four slots.
void qsa_sparse_page4_fwd_d256_int8_sm70_out(
    torch::Tensor out, torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor sk, torch::Tensor sv, torch::Tensor pages,
    torch::Tensor masks, torch::Tensor lengths, double scale) {
  const auto device = q.device();
  TORCH_CHECK(q.is_cuda() && out.device() == device && k.device() == device &&
                  v.device() == device && sk.device() == device &&
                  sv.device() == device && pages.device() == device &&
                  masks.device() == device && lengths.device() == device,
              "QSA INT8 tensors must be on the same CUDA device");
  TORCH_CHECK(q.dtype() == torch::kHalf && q.is_contiguous() && q.dim() == 3 &&
                  q.size(1) == 4 && q.size(2) == 256 && q.size(0) > 0 &&
                  q.size(0) % 16 == 0 && out.dtype() == torch::kHalf &&
                  out.is_contiguous() && out.sizes() == q.sizes(),
              "QSA INT8 requires contiguous FP16 Q/out [16*groups, 4, 256]");
  TORCH_CHECK(k.dtype() == torch::kInt8 && v.dtype() == torch::kInt8 &&
                  k.dim() == 4 && k.sizes() == v.sizes() && k.size(0) > 0 &&
                  (k.size(1) == 16 || k.size(1) == 32) && k.size(2) == 1 &&
                  k.size(3) == 256 && k.stride(3) == 1 && v.stride(3) == 1 &&
                  k.stride(1) == 256 && v.stride(1) == 256 &&
                  k.stride(0) == v.stride(0) && k.stride(0) % 16 == 0 &&
                  k.stride(0) >= k.size(1) * 256,
              "QSA INT8 requires planar K/V [blocks, 16 or 32, 1, 256]");
  const auto scale_shape = k.sizes().slice(0, 3);
  TORCH_CHECK(sk.dtype() == torch::kFloat && sv.dtype() == torch::kFloat &&
                  sk.sizes() == scale_shape && sv.sizes() == scale_shape,
              "QSA INT8 requires FP32 K/V scales [blocks, tokens, 1]");
  const int64_t groups = q.size(0) / 16;
  TORCH_CHECK(pages.dtype() == torch::kInt32 && pages.is_contiguous() &&
                  pages.dim() == 2 && pages.size(0) == groups &&
                  pages.size(1) > 0 && pages.size(1) <= 8192 &&
                  masks.dtype() == torch::kInt64 && masks.is_contiguous() &&
                  masks.sizes() == pages.sizes() &&
                  lengths.dtype() == torch::kInt32 && lengths.is_contiguous() &&
                  lengths.dim() == 1 && lengths.size(0) == groups,
              "QSA INT8 requires a contiguous Q16 plan of at most 8192 pages "
              "per group");
  TORCH_CHECK(
      reinterpret_cast<uintptr_t>(q.data_ptr()) % alignof(uint4) == 0 &&
          reinterpret_cast<uintptr_t>(out.data_ptr()) % alignof(half2) == 0 &&
          reinterpret_cast<uintptr_t>(k.data_ptr()) % alignof(uint2) == 0 &&
          reinterpret_cast<uintptr_t>(v.data_ptr()) % alignof(uint2) == 0,
      "QSA INT8 Q/out and K/V require aligned vector accesses");

  const c10::cuda::CUDAGuard guard(device);
  const int shift = qsa_page4_block_shift(k.size(1));
  constexpr size_t smem_bytes =
      (64 * 264 + 32 * 136 + 64 * 40) * sizeof(half) + 8 * sizeof(uint64_t);
  static thread_local int configured_device = -1;
  if (configured_device != device.index()) {
    C10_CUDA_CHECK(
        cudaFuncSetAttribute(qsa_sparse_page4_fwd_d256_2cta_kernel<4, int8_t>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared));
    configured_device = device.index();
  }
  const QsaInt8ScalePlane k_scale{sk.data_ptr<float>(), sk.stride(0),
                                  sk.stride(1)};
  const QsaInt8ScalePlane v_scale{sv.data_ptr<float>(), sv.stride(0),
                                  sv.stride(1)};
  qsa_sparse_page4_fwd_d256_2cta_kernel<4, int8_t>
      <<<static_cast<unsigned>(groups), 256, smem_bytes,
         at::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const half*>(q.data_ptr<at::Half>()),
          k.data_ptr<int8_t>(), v.data_ptr<int8_t>(),
          reinterpret_cast<half*>(out.data_ptr<at::Half>()),
          pages.data_ptr<int32_t>(), masks.data_ptr(),
          lengths.data_ptr<int32_t>(), 1, static_cast<int>(pages.size(1)),
          shift, (1 << shift) - 1, k.stride(0), k.stride(1), 0, v.stride(0),
          v.stride(1), 0, static_cast<float>(scale * 1.4426950408889634),
          k_scale, v_scale);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ==== NVFP4 KV port (P1.2a kernel 3): bn64 nvfp4 prefill, from 1cat v161 ====
// deps already in ReVolta flashnext_prefill: FN_MMA_884_RC/RR, fast_exp2
__device__ __forceinline__ uint4 decode_e2m1x8_u4(unsigned packed,
                                                  half2 scale) {
  // The positive E2M1 values all have a zero low byte in FP16. A pair
  // of adjacent nibbles selects the two high bytes via PRMT.
  uint4 r;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const unsigned byte = (packed >> (8 * i)) & 0xffu;
    const unsigned hi = __byte_perm(0x3e3c3800u, 0x46444240u, byte & 0x77u);
    const unsigned pair = ((hi & 0xffu) << 8) | ((hi & 0xff00u) << 16) |
                          ((byte & 8u) << 12) | ((byte & 0x80u) << 24);
    const half2 values = __hmul2(*reinterpret_cast<const half2*>(&pair), scale);
    reinterpret_cast<unsigned*>(&r)[i] =
        *reinterpret_cast<const unsigned*>(&values);
  }
  return r;
}

template <int G>
struct SmemQsaPage4Bn64 {
  using MaskT = std::conditional_t<G == 4, uint64_t, uint32_t>;
  alignas(16) half Q[64][264];   // 33,792 B
  alignas(16) uint4 KV[64][32];  // 32,768 B (XOR-swizzled: 0-conflict QK & PV!)
  alignas(16) float S_lo[64][64];  // 16,384 B
  alignas(16) half P[64][72];      //  9,216 B
  alignas(16) float alpha[64];     //    256 B
  alignas(16) MaskT masks[2][16];  //  128 / 256 B
  alignas(16) int32_t pb[2][16];   //    128 B
  alignas(16) int32_t sub[2][16];  //    128 B
};  // <= 92,928 B <= 98,304 B (96 KiB)

// Bijective 8-way XOR bank swizzle on uint4 column index (0..31):
// bit 2 flips on (row & 1) -> zero bank conflicts in PV across tv=0..3;
// bits 0..1 xor with ((row >> 1) & 3) -> zero bank conflicts in QK across
// row=0..31!
__device__ __forceinline__ int qsa_kv_swz_u4(int row, int col_u4) {
  return col_u4 ^ (((row & 1) << 2) | ((row >> 1) & 3));
}

__device__ __forceinline__ half nvfp4_kv_hmma_scale(uint8_t scale_code) {
  const unsigned code = scale_code;
  const unsigned mag = code & 0x7fU;
  if (mag == 0x7fU) return __ushort_as_half(0x0000U);
  const unsigned short bits =
      static_cast<unsigned short>(((code & 0x80U) << 8U) | (mag << 7U));
  return __float2half_rn(__half2float(__ushort_as_half(bits)) * 256.f);
}

template <int G>
__global__
__launch_bounds__(512, 1) void qsa_sparse_page4_fwd_d256_bn64_nvfp4_kernel(
    const half* __restrict__ q, const uint8_t* __restrict__ k_data,
    const uint8_t* __restrict__ v_data, const uint8_t* __restrict__ k_scale,
    const uint8_t* __restrict__ v_scale, half* __restrict__ out,
    const int32_t* __restrict__ group_pages,
    const void* __restrict__ token_masks_void,
    const int32_t* __restrict__ group_seq_lens, int num_kv_heads, int max_pages,
    int ppb_shift, int ppb_mask, int64_t kd_sb, int64_t kd_st, int64_t kd_sh,
    int64_t vd_sb, int64_t vd_st, int64_t vd_sh, int64_t ks_sb, int64_t ks_st,
    int64_t ks_sh, int64_t vs_sb, int64_t vs_st, int64_t vs_sh,
    float log2_scale) {
  constexpr int kQGroup = 64 / G;
  constexpr int kThreads = 512;
  using SmemT = SmemQsaPage4Bn64<G>;
  using MaskT = typename SmemT::MaskT;

  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& smem = *reinterpret_cast<SmemT*>(smem_raw);

  const int group_idx = blockIdx.x;
  const int kv_h = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int d_half = wid >> 3;
  const int d_base = d_half * 128;
  const int q_w = wid & 7;

  const int seq_len_tokens = group_seq_lens[group_idx];
  const int num_pages = min((seq_len_tokens + 3) >> 2, max_pages);
  const int total_q_heads = num_kv_heads * G;
  const int q_tok_base = group_idx * kQGroup;
  const int q_head_base = kv_h * G;

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int vid = tid + i * kThreads;
    const int qr = vid >> 5;
    const int dc8 = (vid & 31) * 8;
    const int q_loc = (G == 8) ? (qr >> 3) : (qr >> 2);
    const int h_loc = (G == 8) ? (qr & 7) : (qr & 3);
    const int64_t q_off =
        (static_cast<int64_t>(q_tok_base + q_loc) * total_q_heads +
         (q_head_base + h_loc)) *
            256 +
        dc8;
    *reinterpret_cast<uint4*>(&smem.Q[qr][dc8]) =
        __ldg(reinterpret_cast<const uint4*>(q + q_off));
  }

  const int32_t* g_pages_row =
      group_pages + static_cast<int64_t>(group_idx) * max_pages;
  const MaskT* g_masks_row = reinterpret_cast<const MaskT*>(token_masks_void) +
                             static_cast<int64_t>(group_idx) * max_pages;
  const uint8_t* kd_base = k_data + static_cast<int64_t>(kv_h) * kd_sh;
  const uint8_t* vd_base = v_data + static_cast<int64_t>(kv_h) * vd_sh;
  const uint8_t* ks_base = k_scale + static_cast<int64_t>(kv_h) * ks_sh;
  const uint8_t* vs_base = v_scale + static_cast<int64_t>(kv_h) * vs_sh;

  auto decode_pages = [&](int buf_idx, int page_base) {
    if (tid < 16) {
      const int pi = page_base + tid;
      if (pi < num_pages) {
        const MaskT mk = __ldg(g_masks_row + pi);
        smem.masks[buf_idx][tid] = mk;
        if (mk != static_cast<MaskT>(0)) {
          const int mb = __ldg(g_pages_row + pi);
          smem.pb[buf_idx][tid] = mb >> ppb_shift;
          smem.sub[buf_idx][tid] = (mb & ppb_mask) << 2;
        } else {
          smem.pb[buf_idx][tid] = -1;
          smem.sub[buf_idx][tid] = 0;
        }
      } else {
        smem.masks[buf_idx][tid] = static_cast<MaskT>(0);
        smem.pb[buf_idx][tid] = -1;
        smem.sub[buf_idx][tid] = 0;
      }
    }
  };

  auto prefetch_nvfp4_kv = [&](const uint8_t* d_base_ptr, int64_t d_sb,
                               int64_t d_st, const uint8_t* s_base_ptr,
                               int64_t s_sb, int64_t s_st, int buf_idx,
                               uint4(&r4)[4]) {
    const int tok64 = tid >> 3;
    const int seg32 = tid & 7;
    const int p_loc = tok64 >> 2;
    const int pb = smem.pb[buf_idx][p_loc];
    if (pb >= 0) {
      const int sub_t = smem.sub[buf_idx][p_loc] | (tok64 & 3);
      const uint4 packed32 = __ldg(reinterpret_cast<const uint4*>(
          d_base_ptr + static_cast<int64_t>(pb) * d_sb +
          static_cast<int64_t>(sub_t) * d_st + seg32 * 16));
      const uint16_t sc2 = __ldg(reinterpret_cast<const uint16_t*>(
          s_base_ptr + static_cast<int64_t>(pb) * s_sb +
          static_cast<int64_t>(sub_t) * s_st + seg32 * 2));
      const half2 s0 =
          __half2half2(nvfp4_kv_hmma_scale(static_cast<uint8_t>(sc2 & 0xffu)));
      const half2 s1 =
          __half2half2(nvfp4_kv_hmma_scale(static_cast<uint8_t>(sc2 >> 8)));
      r4[0] = decode_e2m1x8_u4(packed32.x, s0);
      r4[1] = decode_e2m1x8_u4(packed32.y, s0);
      r4[2] = decode_e2m1x8_u4(packed32.z, s1);
      r4[3] = decode_e2m1x8_u4(packed32.w, s1);
    } else {
      r4[0] = make_uint4(0, 0, 0, 0);
      r4[1] = make_uint4(0, 0, 0, 0);
      r4[2] = make_uint4(0, 0, 0, 0);
      r4[3] = make_uint4(0, 0, 0, 0);
    }
  };

  auto store_nvfp4_kv = [&](const uint4(&r4)[4]) {
    const int tok64 = tid >> 3;
    const int col_u4_base = (tid & 7) * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      smem.KV[tok64][qsa_kv_swz_u4(tok64, col_u4_base + i)] = r4[i];
    }
  };

  uint4 kv_r[4];
  if (num_pages > 0) {
    decode_pages(0, 0);
  }
  __syncthreads();
  if (num_pages > 0) {
    prefetch_nvfp4_kv(kd_base, kd_sb, kd_st, ks_base, ks_sb, ks_st, 0, kv_r);
    store_nvfp4_kv(kv_r);
  }
  __syncthreads();

  const int mma_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int r0 = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int r2 = r0 + 2;
  const int c_lo = quad * 8 + (lane & 2);
  const int c_hi = c_lo + 4;
  const int p_lo = c_lo >> 2;
  const int p_hi = c_hi >> 2;
  const int b_lo = c_lo & 3;
  const int q_loc_w = (G == 8) ? q_w : (q_w * 2 + (lane >> 4));
  const int qr_w = q_w * 8 + mma_row;
  const int kn_w0 = quad * 8 + mma_row;
  const int kn_w1 = 32 + kn_w0;
  const int vk = lane & 3;
  const int vn_u4 = quad;
  const int vn_u2 = (lane & 16) ? 1 : 0;
  const int d_u4_base = d_half * 16;
  const int row0_g = q_w * 8 + r0;
  const int row2_g = q_w * 8 + r2;

  float rmax0 = -1e30f, rmax2 = -1e30f;
  float rsum0 = 0.0f, rsum2 = 0.0f;
  float O[4][8] = {};

  for (int page_base = 0; page_base < num_pages; page_base += 16) {
    const int cur = (page_base >> 4) & 1;
    const int nxt = cur ^ 1;
    const int next_pb = page_base + 16;

    uint32_t wmask = 0u;
    if constexpr (G == 8) {
#pragma unroll
      for (int p = 0; p < 16; ++p) {
        wmask |= static_cast<uint32_t>(smem.masks[cur][p] >> (q_w * 4)) & 0xFu;
      }
    } else {
#pragma unroll
      for (int p = 0; p < 16; ++p) {
        wmask |= static_cast<uint32_t>(smem.masks[cur][p] >> (q_w * 8)) & 0xFFu;
      }
    }
    const bool warp_active = (wmask != 0u);

    prefetch_nvfp4_kv(vd_base, vd_sb, vd_st, vs_base, vs_sb, vs_st, cur, kv_r);
    float s0[8] = {};
    float s1[8] = {};
    if (warp_active) {
#pragma unroll 4
      for (int k_u4 = 0; k_u4 < 16; ++k_u4) {
        const int c_u4 = d_u4_base + k_u4;
        const uint4 qa =
            *reinterpret_cast<const uint4*>(&smem.Q[qr_w][c_u4 * 8]);
        const uint4 kb0 = smem.KV[kn_w0][qsa_kv_swz_u4(kn_w0, c_u4)];
        const uint4 kb1 = smem.KV[kn_w1][qsa_kv_swz_u4(kn_w1, c_u4)];
        FN_MMA_884_RC(s0, qa.x, qa.y, kb0.x, kb0.y);
        FN_MMA_884_RC(s1, qa.x, qa.y, kb1.x, kb1.y);
        FN_MMA_884_RC(s0, qa.z, qa.w, kb0.z, kb0.w);
        FN_MMA_884_RC(s1, qa.z, qa.w, kb1.z, kb1.w);
      }
      if (d_half == 0) {
        *reinterpret_cast<float2*>(&smem.S_lo[row0_g][c_lo]) =
            make_float2(s0[0], s0[1]);
        *reinterpret_cast<float2*>(&smem.S_lo[row0_g][c_hi]) =
            make_float2(s0[4], s0[5]);
        *reinterpret_cast<float2*>(&smem.S_lo[row2_g][c_lo]) =
            make_float2(s0[2], s0[3]);
        *reinterpret_cast<float2*>(&smem.S_lo[row2_g][c_hi]) =
            make_float2(s0[6], s0[7]);
        *reinterpret_cast<float2*>(&smem.S_lo[row0_g][32 + c_lo]) =
            make_float2(s1[0], s1[1]);
        *reinterpret_cast<float2*>(&smem.S_lo[row0_g][32 + c_hi]) =
            make_float2(s1[4], s1[5]);
        *reinterpret_cast<float2*>(&smem.S_lo[row2_g][32 + c_lo]) =
            make_float2(s1[2], s1[3]);
        *reinterpret_cast<float2*>(&smem.S_lo[row2_g][32 + c_hi]) =
            make_float2(s1[6], s1[7]);
      }
    }
    if (next_pb < num_pages) {
      decode_pages(nxt, next_pb);
    }
    __syncthreads();

    store_nvfp4_kv(kv_r);
    if (d_half == 1 && warp_active) {
      const uint32_t m0_lo =
          static_cast<uint32_t>(smem.masks[cur][p_lo] >> (q_loc_w * 4)) & 0xFu;
      const uint32_t m0_hi =
          static_cast<uint32_t>(smem.masks[cur][p_hi] >> (q_loc_w * 4)) & 0xFu;
      const uint32_t m1_lo =
          static_cast<uint32_t>(smem.masks[cur][p_lo + 8] >> (q_loc_w * 4)) &
          0xFu;
      const uint32_t m1_hi =
          static_cast<uint32_t>(smem.masks[cur][p_hi + 8] >> (q_loc_w * 4)) &
          0xFu;

      const uint32_t vmask =
          (((m0_lo >> b_lo) & 3u) << 0) | (((m0_hi >> b_lo) & 3u) << 2) |
          (((m1_lo >> b_lo) & 3u) << 4) | (((m1_hi >> b_lo) & 3u) << 6);

      float2 lo = *reinterpret_cast<const float2*>(&smem.S_lo[row0_g][c_lo]);
      s0[0] = (vmask & 1u) ? ((s0[0] + lo.x) * log2_scale) : -1e30f;
      s0[1] = (vmask & 2u) ? ((s0[1] + lo.y) * log2_scale) : -1e30f;
      lo = *reinterpret_cast<const float2*>(&smem.S_lo[row0_g][c_hi]);
      s0[4] = (vmask & 4u) ? ((s0[4] + lo.x) * log2_scale) : -1e30f;
      s0[5] = (vmask & 8u) ? ((s0[5] + lo.y) * log2_scale) : -1e30f;
      lo = *reinterpret_cast<const float2*>(&smem.S_lo[row2_g][c_lo]);
      s0[2] = (vmask & 1u) ? ((s0[2] + lo.x) * log2_scale) : -1e30f;
      s0[3] = (vmask & 2u) ? ((s0[3] + lo.y) * log2_scale) : -1e30f;
      lo = *reinterpret_cast<const float2*>(&smem.S_lo[row2_g][c_hi]);
      s0[6] = (vmask & 4u) ? ((s0[6] + lo.x) * log2_scale) : -1e30f;
      s0[7] = (vmask & 8u) ? ((s0[7] + lo.y) * log2_scale) : -1e30f;

      lo = *reinterpret_cast<const float2*>(&smem.S_lo[row0_g][32 + c_lo]);
      s1[0] = (vmask & 16u) ? ((s1[0] + lo.x) * log2_scale) : -1e30f;
      s1[1] = (vmask & 32u) ? ((s1[1] + lo.y) * log2_scale) : -1e30f;
      lo = *reinterpret_cast<const float2*>(&smem.S_lo[row0_g][32 + c_hi]);
      s1[4] = (vmask & 64u) ? ((s1[4] + lo.x) * log2_scale) : -1e30f;
      s1[5] = (vmask & 128u) ? ((s1[5] + lo.y) * log2_scale) : -1e30f;
      lo = *reinterpret_cast<const float2*>(&smem.S_lo[row2_g][32 + c_lo]);
      s1[2] = (vmask & 16u) ? ((s1[2] + lo.x) * log2_scale) : -1e30f;
      s1[3] = (vmask & 32u) ? ((s1[3] + lo.y) * log2_scale) : -1e30f;
      lo = *reinterpret_cast<const float2*>(&smem.S_lo[row2_g][32 + c_hi]);
      s1[6] = (vmask & 64u) ? ((s1[6] + lo.x) * log2_scale) : -1e30f;
      s1[7] = (vmask & 128u) ? ((s1[7] + lo.y) * log2_scale) : -1e30f;

      float cur_m0 = fmaxf(fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s0[4], s0[5])),
                           fmaxf(fmaxf(s1[0], s1[1]), fmaxf(s1[4], s1[5])));
      float cur_m2 = fmaxf(fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s0[6], s0[7])),
                           fmaxf(fmaxf(s1[2], s1[3]), fmaxf(s1[6], s1[7])));
      cur_m0 = fmaxf(cur_m0, __shfl_xor_sync(0xffffffffu, cur_m0, 2));
      cur_m0 = fmaxf(cur_m0, __shfl_xor_sync(0xffffffffu, cur_m0, 4));
      cur_m0 = fmaxf(cur_m0, __shfl_xor_sync(0xffffffffu, cur_m0, 8));
      cur_m2 = fmaxf(cur_m2, __shfl_xor_sync(0xffffffffu, cur_m2, 2));
      cur_m2 = fmaxf(cur_m2, __shfl_xor_sync(0xffffffffu, cur_m2, 4));
      cur_m2 = fmaxf(cur_m2, __shfl_xor_sync(0xffffffffu, cur_m2, 8));

      const bool has0 = (cur_m0 > -1e29f);
      const bool has2 = (cur_m2 > -1e29f);
      const float new_m0 = has0 ? fmaxf(rmax0, cur_m0) : rmax0;
      const float new_m2 = has2 ? fmaxf(rmax2, cur_m2) : rmax2;
      const float alpha0 =
          (has0 && rmax0 > -1e29f) ? fast_exp2(rmax0 - new_m0) : 1.0f;
      const float alpha2 =
          (has2 && rmax2 > -1e29f) ? fast_exp2(rmax2 - new_m2) : 1.0f;

      if (quad == 0 && (lane & 2) == 0) {
        smem.alpha[row0_g] = alpha0;
        smem.alpha[row2_g] = alpha2;
      }

      float sum0 = 0.0f;
      float sum2 = 0.0f;
      {
        const float p0 =
            ((vmask & 1u) && has0) ? fast_exp2(s0[0] - new_m0) : 0.0f;
        const float p1 =
            ((vmask & 2u) && has0) ? fast_exp2(s0[1] - new_m0) : 0.0f;
        const float p4 =
            ((vmask & 4u) && has0) ? fast_exp2(s0[4] - new_m0) : 0.0f;
        const float p5 =
            ((vmask & 8u) && has0) ? fast_exp2(s0[5] - new_m0) : 0.0f;
        *reinterpret_cast<half2*>(&smem.P[row0_g][c_lo]) =
            __floats2half2_rn(p0, p1);
        *reinterpret_cast<half2*>(&smem.P[row0_g][c_hi]) =
            __floats2half2_rn(p4, p5);
        sum0 += (p0 + p1) + (p4 + p5);
      }
      {
        const float p2 =
            ((vmask & 1u) && has2) ? fast_exp2(s0[2] - new_m2) : 0.0f;
        const float p3 =
            ((vmask & 2u) && has2) ? fast_exp2(s0[3] - new_m2) : 0.0f;
        const float p6 =
            ((vmask & 4u) && has2) ? fast_exp2(s0[6] - new_m2) : 0.0f;
        const float p7 =
            ((vmask & 8u) && has2) ? fast_exp2(s0[7] - new_m2) : 0.0f;
        *reinterpret_cast<half2*>(&smem.P[row2_g][c_lo]) =
            __floats2half2_rn(p2, p3);
        *reinterpret_cast<half2*>(&smem.P[row2_g][c_hi]) =
            __floats2half2_rn(p6, p7);
        sum2 += (p2 + p3) + (p6 + p7);
      }
      {
        const float p0 =
            ((vmask & 16u) && has0) ? fast_exp2(s1[0] - new_m0) : 0.0f;
        const float p1 =
            ((vmask & 32u) && has0) ? fast_exp2(s1[1] - new_m0) : 0.0f;
        const float p4 =
            ((vmask & 64u) && has0) ? fast_exp2(s1[4] - new_m0) : 0.0f;
        const float p5 =
            ((vmask & 128u) && has0) ? fast_exp2(s1[5] - new_m0) : 0.0f;
        *reinterpret_cast<half2*>(&smem.P[row0_g][32 + c_lo]) =
            __floats2half2_rn(p0, p1);
        *reinterpret_cast<half2*>(&smem.P[row0_g][32 + c_hi]) =
            __floats2half2_rn(p4, p5);
        sum0 += (p0 + p1) + (p4 + p5);
      }
      {
        const float p2 =
            ((vmask & 16u) && has2) ? fast_exp2(s1[2] - new_m2) : 0.0f;
        const float p3 =
            ((vmask & 32u) && has2) ? fast_exp2(s1[3] - new_m2) : 0.0f;
        const float p6 =
            ((vmask & 64u) && has2) ? fast_exp2(s1[6] - new_m2) : 0.0f;
        const float p7 =
            ((vmask & 128u) && has2) ? fast_exp2(s1[7] - new_m2) : 0.0f;
        *reinterpret_cast<half2*>(&smem.P[row2_g][32 + c_lo]) =
            __floats2half2_rn(p2, p3);
        *reinterpret_cast<half2*>(&smem.P[row2_g][32 + c_hi]) =
            __floats2half2_rn(p6, p7);
        sum2 += (p2 + p3) + (p6 + p7);
      }

      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 4);
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 8);
      sum2 += __shfl_xor_sync(0xffffffffu, sum2, 2);
      sum2 += __shfl_xor_sync(0xffffffffu, sum2, 4);
      sum2 += __shfl_xor_sync(0xffffffffu, sum2, 8);

      rsum0 = rsum0 * alpha0 + sum0;
      rsum2 = rsum2 * alpha2 + sum2;
      rmax0 = new_m0;
      rmax2 = new_m2;

      if (alpha0 != 1.0f || alpha2 != 1.0f) {
#pragma unroll
        for (int db = 0; db < 4; ++db) {
          O[db][0] *= alpha0;
          O[db][1] *= alpha0;
          O[db][4] *= alpha0;
          O[db][5] *= alpha0;
          O[db][2] *= alpha2;
          O[db][3] *= alpha2;
          O[db][6] *= alpha2;
          O[db][7] *= alpha2;
        }
      }
    }
    __syncthreads();

    if (next_pb < num_pages) {
      prefetch_nvfp4_kv(kd_base, kd_sb, kd_st, ks_base, ks_sb, ks_st, nxt,
                        kv_r);
    }
    if (warp_active) {
      if (d_half == 0) {
        const float alpha0 = smem.alpha[row0_g];
        const float alpha2 = smem.alpha[row2_g];
        if (alpha0 != 1.0f || alpha2 != 1.0f) {
#pragma unroll
          for (int db = 0; db < 4; ++db) {
            O[db][0] *= alpha0;
            O[db][1] *= alpha0;
            O[db][4] *= alpha0;
            O[db][5] *= alpha0;
            O[db][2] *= alpha2;
            O[db][3] *= alpha2;
            O[db][6] *= alpha2;
            O[db][7] *= alpha2;
          }
        }
      }
#pragma unroll 4
      for (int k = 0; k < 64; k += 4) {
        const uint2 pa =
            *reinterpret_cast<const uint2*>(&smem.P[q_w * 8 + mma_row][k]);
        const int tv = k + vk;
#pragma unroll
        for (int db = 0; db < 4; ++db) {
          const int col_u4 = qsa_kv_swz_u4(tv, d_u4_base + db * 4 + vn_u4);
          const uint2 vb =
              reinterpret_cast<const uint2*>(&smem.KV[tv][col_u4])[vn_u2];
          FN_MMA_884_RR(O[db], pa.x, pa.y, vb.x, vb.y);
        }
      }
    }
    if (next_pb < num_pages) {
      __syncthreads();
      store_nvfp4_kv(kv_r);
      __syncthreads();
    }
  }

  // Fold the 16.0f (2^4) V scale factor directly into the epilogue reciprocal!
  if (d_half == 1 && quad == 0 && (lane & 2) == 0) {
    smem.alpha[row0_g] = (rsum0 > 0.0f) ? (1.0f / rsum0) : 0.0f;
    smem.alpha[row2_g] = (rsum2 > 0.0f) ? (1.0f / rsum2) : 0.0f;
  }
  __syncthreads();

  const float inv0 = smem.alpha[row0_g];
  const float inv2 = smem.alpha[row2_g];
  const int h0 = (G == 8) ? r0 : (r0 & 3);
  const int h2 = (G == 8) ? r2 : (r2 & 3);
  half* out0 = out +
               (static_cast<int64_t>(q_tok_base + q_loc_w) * total_q_heads +
                (q_head_base + h0)) *
                   256 +
               d_base;
  half* out2 = out +
               (static_cast<int64_t>(q_tok_base + q_loc_w) * total_q_heads +
                (q_head_base + h2)) *
                   256 +
               d_base;

#pragma unroll
  for (int db = 0; db < 4; ++db) {
    const int d_lo = db * 32 + c_lo;
    const int d_hi = db * 32 + c_hi;
    *reinterpret_cast<half2*>(out0 + d_lo) =
        __floats2half2_rn(O[db][0] * inv0, O[db][1] * inv0);
    *reinterpret_cast<half2*>(out0 + d_hi) =
        __floats2half2_rn(O[db][4] * inv0, O[db][5] * inv0);
    *reinterpret_cast<half2*>(out2 + d_lo) =
        __floats2half2_rn(O[db][2] * inv2, O[db][3] * inv2);
    *reinterpret_cast<half2*>(out2 + d_hi) =
        __floats2half2_rn(O[db][6] * inv2, O[db][7] * inv2);
  }
}

void qsa_sparse_page4_fwd_d256_nvfp4_sm70_out(
    torch::Tensor out, torch::Tensor q, torch::Tensor k_data,
    torch::Tensor v_data, torch::Tensor k_scale, torch::Tensor v_scale,
    torch::Tensor group_pages, torch::Tensor token_masks,
    torch::Tensor group_seq_lens, double softmax_scale) {
  const c10::cuda::CUDAGuard guard(q.device());
  TORCH_CHECK(q.is_cuda() && q.dtype() == torch::kHalf && q.is_contiguous() &&
              q.dim() == 3 && q.size(2) == 256);
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kHalf &&
              out.is_contiguous() && out.sizes() == q.sizes());
  TORCH_CHECK(k_data.dtype() == torch::kUInt8 &&
              v_data.dtype() == torch::kUInt8 && k_data.dim() == 4 &&
              k_data.size(3) == 128 && k_scale.dtype() == torch::kUInt8 &&
              v_scale.dtype() == torch::kUInt8 && k_scale.dim() == 4 &&
              k_scale.size(3) == 16);
  const int64_t M = q.size(0);
  const int64_t num_groups = group_pages.size(0);
  const int64_t q_group = M / num_groups;
  const int64_t num_q_heads = q.size(1);
  const int64_t num_kv_heads = k_data.size(2);
  const int64_t G = num_q_heads / num_kv_heads;
  TORCH_CHECK((G == 8 && q_group == 8) || (G == 4 && q_group == 16));
  // The planner pads the physical page stride, including for Mamba-aligned
  // blocks whose number of four-token pages is not a power of two.
  TORCH_CHECK(k_data.size(1) >= 4 && k_data.size(1) % 4 == 0);
  const int ppb_shift = qsa_page4_block_shift(k_data.size(1));
  const int ppb_mask = (1 << ppb_shift) - 1;

  const int max_pages = static_cast<int>(group_pages.size(1));
  const float log2_scale =
      static_cast<float>(softmax_scale * 1.4426950408889634);
  auto stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid(static_cast<unsigned>(num_groups),
                  static_cast<unsigned>(num_kv_heads));
  const int cur_dev = q.device().index();

  if (G == 8) {
    constexpr size_t smem_bytes = sizeof(SmemQsaPage4Bn64<8>);
    static bool attr_nv4_g8[16] = {};
    if (cur_dev >= 0 && cur_dev < 16 && !attr_nv4_g8[cur_dev]) {
      cudaFuncSetAttribute(qsa_sparse_page4_fwd_d256_bn64_nvfp4_kernel<8>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           smem_bytes);
      cudaFuncSetAttribute(qsa_sparse_page4_fwd_d256_bn64_nvfp4_kernel<8>,
                           cudaFuncAttributePreferredSharedMemoryCarveout,
                           cudaSharedmemCarveoutMaxShared);
      attr_nv4_g8[cur_dev] = true;
    }
    qsa_sparse_page4_fwd_d256_bn64_nvfp4_kernel<8>
        <<<grid, 512, smem_bytes, stream>>>(
            reinterpret_cast<const half*>(q.data_ptr<at::Half>()),
            k_data.data_ptr<uint8_t>(), v_data.data_ptr<uint8_t>(),
            k_scale.data_ptr<uint8_t>(), v_scale.data_ptr<uint8_t>(),
            reinterpret_cast<half*>(out.data_ptr<at::Half>()),
            group_pages.data_ptr<int32_t>(), token_masks.data_ptr(),
            group_seq_lens.data_ptr<int32_t>(), static_cast<int>(num_kv_heads),
            max_pages, ppb_shift, ppb_mask, k_data.stride(0), k_data.stride(1),
            k_data.stride(2), v_data.stride(0), v_data.stride(1),
            v_data.stride(2), k_scale.stride(0), k_scale.stride(1),
            k_scale.stride(2), v_scale.stride(0), v_scale.stride(1),
            v_scale.stride(2), log2_scale);
  } else {
    constexpr size_t smem_bytes = sizeof(SmemQsaPage4Bn64<4>);
    static bool attr_nv4_g4[16] = {};
    if (cur_dev >= 0 && cur_dev < 16 && !attr_nv4_g4[cur_dev]) {
      cudaFuncSetAttribute(qsa_sparse_page4_fwd_d256_bn64_nvfp4_kernel<4>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           smem_bytes);
      cudaFuncSetAttribute(qsa_sparse_page4_fwd_d256_bn64_nvfp4_kernel<4>,
                           cudaFuncAttributePreferredSharedMemoryCarveout,
                           cudaSharedmemCarveoutMaxShared);
      attr_nv4_g4[cur_dev] = true;
    }
    qsa_sparse_page4_fwd_d256_bn64_nvfp4_kernel<4>
        <<<grid, 512, smem_bytes, stream>>>(
            reinterpret_cast<const half*>(q.data_ptr<at::Half>()),
            k_data.data_ptr<uint8_t>(), v_data.data_ptr<uint8_t>(),
            k_scale.data_ptr<uint8_t>(), v_scale.data_ptr<uint8_t>(),
            reinterpret_cast<half*>(out.data_ptr<at::Half>()),
            group_pages.data_ptr<int32_t>(), token_masks.data_ptr(),
            group_seq_lens.data_ptr<int32_t>(), static_cast<int>(num_kv_heads),
            max_pages, ppb_shift, ppb_mask, k_data.stride(0), k_data.stride(1),
            k_data.stride(2), v_data.stride(0), v_data.stride(1),
            v_data.stride(2), k_scale.stride(0), k_scale.stride(1),
            k_scale.stride(2), v_scale.stride(0), v_scale.stride(1),
            v_scale.stride(2), log2_scale);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace qsa_sm70

__global__ __launch_bounds__(320, 3) void shared_gate_mul_inplace_kernel(
    half* __restrict__ out, const half* __restrict__ gate_logits, int H) {
  __shared__ half s_sig;
  const int m = blockIdx.x;
  const int tx = threadIdx.x;
  if (tx == 0) {
    const float gf = __half2float(gate_logits[m]);
    s_sig = __float2half_rn(1.0f / (1.0f + expf(-gf)));
  }
  __syncthreads();
  const half2 sig2 = __halves2half2(s_sig, s_sig);
  for (int c8 = tx * 8; c8 < H; c8 += blockDim.x * 8) {
    uint4* row_ptr =
        reinterpret_cast<uint4*>(out + static_cast<size_t>(m) * H + c8);
    uint4 v = __ldg(row_ptr);
    half2* v2 = reinterpret_cast<half2*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v2[i] = __hmul2(v2[i], sig2);
    }
    *row_ptr = v;
  }
}

void shared_gate_mul_inplace_out(torch::Tensor out, torch::Tensor gate_logits) {
  const c10::cuda::CUDAGuard guard(out.device());
  const int M = static_cast<int>(out.size(0));
  const int H = static_cast<int>(out.size(1));
  if (M == 0 || H == 0) return;
  TORCH_CHECK((H & 7) == 0, "shared_gate_mul_inplace requires H % 8 == 0");
  auto stream = at::cuda::getCurrentCUDAStream();
  const int threads = (H <= 2560) ? (H >> 3) : 256;
  shared_gate_mul_inplace_kernel<<<M, threads, 0, stream>>>(
      reinterpret_cast<half*>(out.data_ptr()),
      reinterpret_cast<const half*>(gate_logits.data_ptr()), H);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Generalized fused SiLU*Mul + shared_expert_gate extraction from packed
// [M, raw_stride] = [shared_gate(inter_s); shared_up(inter_s); shared_eg(1);
// pad] Works for Qwen4-35B TP1 (512), TP2 (256), TP4 (128).
__global__ __launch_bounds__(256, 6) void silu_mul_split_gate_gen_kernel(
    half* __restrict__ act_out, half* __restrict__ gate_logits,
    const half* __restrict__ raw, int M, int inter_s, int raw_stride) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tx = threadIdx.x;
  const half* row = raw + static_cast<size_t>(m) * raw_stride;
  const int i_vecs = inter_s >> 3;
  for (int k = tx; k < i_vecs; k += blockDim.x) {
    const uint4 g8 = __ldg(reinterpret_cast<const uint4*>(row + k * 8));
    const uint4 u8 =
        __ldg(reinterpret_cast<const uint4*>(row + inter_s + k * 8));
    const half* gh = reinterpret_cast<const half*>(&g8);
    const half* uh = reinterpret_cast<const half*>(&u8);
    uint4 out8;
    half* oh = reinterpret_cast<half*>(&out8);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float gf = __half2float(gh[j]);
      const half act_h = __float2half_rn(gf / (1.0f + expf(-gf)));
      oh[j] = __hmul(act_h, uh[j]);
    }
    *reinterpret_cast<uint4*>(act_out + static_cast<size_t>(m) * inter_s +
                              k * 8) = out8;
  }
  if (tx == 0) {
    gate_logits[m] = __ldg(row + 2 * inter_s);
  }
}

void silu_mul_split_gate_gen_out(torch::Tensor act_out,
                                 torch::Tensor gate_logits, torch::Tensor raw) {
  const c10::cuda::CUDAGuard guard(raw.device());
  const int M = static_cast<int>(raw.size(0));
  if (M == 0) return;
  const int inter_s = static_cast<int>(act_out.size(1));
  const int raw_stride = static_cast<int>(raw.size(1));
  TORCH_CHECK((inter_s & 7) == 0 && raw_stride >= 2 * inter_s + 1);
  auto stream = at::cuda::getCurrentCUDAStream();
  const int threads = std::min(256, (((inter_s >> 3) + 31) / 32) * 32);
  silu_mul_split_gate_gen_kernel<<<M, threads, 0, stream>>>(
      reinterpret_cast<half*>(act_out.data_ptr()),
      reinterpret_cast<half*>(gate_logits.data_ptr()),
      reinterpret_cast<const half*>(raw.data_ptr()), M, inter_s, raw_stride);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace hc_p2p {

// Match the HC LL and HCX cold-start peer wait budget.
constexpr long long kPeerWaitCycles = 1000000000000LL;

struct PeerPtrs4 {
  uintptr_t p[4];
};

__device__ __forceinline__ void p2p_st_u32(unsigned* addr, unsigned val) {
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(addr), "r"(val)
               : "memory");
}

__device__ __forceinline__ unsigned p2p_ld_u32(const unsigned* addr) {
  unsigned v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(addr));
  return v;
}

__device__ __forceinline__ uint4 p2p_ld_cv_u4(const uint4* addr) {
  uint4 v;
  asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(addr));
  return v;
}

__device__ __forceinline__ void hc_p2p_signal_last_cta(
    PeerPtrs4 sync_ptrs, unsigned* __restrict__ local_ep_ptr, int my_rank) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    unsigned* done_cnt = reinterpret_cast<unsigned*>(sync_ptrs.p[my_rank]) + 4;
    const unsigned total_ctas = gridDim.x * gridDim.y * gridDim.z;
    if (atomicAdd(done_cnt, 1u) + 1u == total_ctas) {
      *done_cnt = 0u;
      const unsigned ep = *local_ep_ptr + 1u;
      *local_ep_ptr = ep;
      __threadfence_system();
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        p2p_st_u32(reinterpret_cast<unsigned*>(sync_ptrs.p[p]) + my_rank, ep);
      }
    }
  }
}

__device__ __forceinline__ void hc_p2p_wait_peers(uintptr_t my_sync_ptr,
                                                  unsigned ep) {
  if (threadIdx.x < 4) {
    const unsigned* my_flag =
        reinterpret_cast<const unsigned*>(my_sync_ptr) + threadIdx.x;
    const long long t0 = clock64();
    while (p2p_ld_u32(my_flag) < ep) {
      const long long w0 = clock64();
      while (clock64() - w0 < 64) {
      }
      if (w0 - t0 > kPeerWaitCycles) __trap();
    }
  }
  __syncthreads();
}

__global__ __launch_bounds__(32) void hc_p2p_signal_only_kernel(
    PeerPtrs4 sync_ptrs, unsigned* __restrict__ local_ep_ptr, int my_rank) {
  const int tx = threadIdx.x;
  if (tx >= 4) return;
  // One read and one increment: Volta lanes advance independently, so a lane
  // that read after lane 0's write-back would send the next epoch to a peer.
  unsigned ep = 0u;
  if (tx == 0) {
    ep = *local_ep_ptr + 1u;
    *local_ep_ptr = ep;
  }
  ep = __shfl_sync(0xfu, ep, 0);
  __threadfence_system();
  unsigned* peer_flag = reinterpret_cast<unsigned*>(sync_ptrs.p[tx]) + my_rank;
  p2p_st_u32(peer_flag, ep);
}

template <int HD, bool SUM2>
__global__ __launch_bounds__(256) void hc_stage_partials_f16_v3_kernel(
    half* __restrict__ dst_base, PeerPtrs4 sync_ptrs,
    unsigned* __restrict__ ep_ptr, int my_rank, int64_t bank_elems,
    const half* __restrict__ first, const half* __restrict__ second,
    int valid_rows, int padded_rows) {
  constexpr int kVecsPerRow = HD / 8;
  const int slot = static_cast<int>(*ep_ptr & 1u);
  half* dst = dst_base + static_cast<int64_t>(slot) * bank_elems;
  const int64_t total_vec = static_cast<int64_t>(padded_rows) * kVecsPerRow;
  const int64_t valid_vec = static_cast<int64_t>(valid_rows) * kVecsPerRow;
  for (int64_t v = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
       v < total_vec; v += static_cast<int64_t>(gridDim.x) * 256) {
    uint4 val = make_uint4(0, 0, 0, 0);
    if (v < valid_vec) {
      if constexpr (!SUM2) {
        val = __ldg(reinterpret_cast<const uint4*>(first + v * 8));
      } else {
        const uint4 a = __ldg(reinterpret_cast<const uint4*>(first + v * 8));
        const uint4 b = __ldg(reinterpret_cast<const uint4*>(second + v * 8));
        const half* ah = reinterpret_cast<const half*>(&a);
        const half* bh = reinterpret_cast<const half*>(&b);
        half* vh = reinterpret_cast<half*>(&val);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          vh[j] = __float2half_rn((__half2float(ah[j]) + __half2float(bh[j])) *
                                  0.125f);
        }
      }
    }
    *reinterpret_cast<uint4*>(dst + v * 8) = val;
  }
  hc_p2p_signal_last_cta(sync_ptrs, ep_ptr, my_rank);
}

template <int HD, bool SCALED8, bool NORMALIZE>
__global__ __launch_bounds__(HD / 8, 2) void hc_p2p_reduce_combine_norm_kernel(
    const half* __restrict__ ptr0, const half* __restrict__ ptr1,
    const half* __restrict__ ptr2, const half* __restrict__ ptr3,
    uintptr_t my_sync_ptr, const unsigned* __restrict__ ep_ptr,
    int64_t bank_elems, const half* __restrict__ hidden,
    const half* __restrict__ inj, const half* __restrict__ weight,
    half* __restrict__ updated, half* __restrict__ normalized, int my_rank,
    int local_rows, bool w_shared, float eps) {
  constexpr int kThreads = HD / 8;
  constexpr int kWarps = kThreads / 32;
  constexpr float kInvHd = 1.0f / static_cast<float>(HD);
  __shared__ uint4 s_w[4][kThreads];
  __shared__ float s_warp_sq[4][kWarps];
  __shared__ float s_rrms[4];

  const int tx = threadIdx.x;
  const int c8 = tx * 8;
  if constexpr (NORMALIZE) {
    if (w_shared) {
      const uint4 sw = __ldg(reinterpret_cast<const uint4*>(weight + c8));
      s_w[0][tx] = sw;
      s_w[1][tx] = sw;
      s_w[2][tx] = sw;
      s_w[3][tx] = sw;
    } else {
#pragma unroll
      for (int stream = 0; stream < 4; ++stream) {
        s_w[stream][tx] =
            __ldg(reinterpret_cast<const uint4*>(weight + stream * HD + c8));
      }
    }
  }

  const unsigned ep = *ep_ptr;
  hc_p2p_wait_peers(my_sync_ptr, ep);

  const int slot = static_cast<int>((ep - 1u) & 1u);
  int row = blockIdx.x;
  if (row >= local_rows) return;

  uint4 u0, u1, u2, u3;
  {
    const int global_row = my_rank * local_rows + row;
    const int64_t off = static_cast<int64_t>(slot) * bank_elems +
                        static_cast<int64_t>(global_row) * HD + c8;
    u0 = __ldg(reinterpret_cast<const uint4*>(ptr0 + off));
    u1 = p2p_ld_cv_u4(reinterpret_cast<const uint4*>(ptr1 + off));
    u2 = p2p_ld_cv_u4(reinterpret_cast<const uint4*>(ptr2 + off));
    u3 = p2p_ld_cv_u4(reinterpret_cast<const uint4*>(ptr3 + off));
  }

  for (; row < local_rows; row += gridDim.x) {
    const uint2 inj_u2 = __ldg(reinterpret_cast<const uint2*>(inj + row * 4));

    const half* h0 = reinterpret_cast<const half*>(&u0);
    const half* h1 = reinterpret_cast<const half*>(&u1);
    const half* h2 = reinterpret_cast<const half*>(&u2);
    const half* h3 = reinterpret_cast<const half*>(&u3);
    float blk[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float sum = (__half2float(h0[j]) + __half2float(h1[j])) +
                        (__half2float(h2[j]) + __half2float(h3[j]));
      const float s = SCALED8 ? (sum * 8.0f) : sum;
      blk[j] =
          __half2float(__float2half_rn(fminf(fmaxf(s, -65504.f), 65504.f)));
    }

    const half* inj_h = reinterpret_cast<const half*>(&inj_u2);

    uint4 upd_u4[4];
    float sq[4] = {};
#pragma unroll
    for (int stream = 0; stream < 4; ++stream) {
      const float factor =
          2.0f / (1.0f + expf(-__half2float(inj_h[stream]) * 0.25f));
      const int64_t h_off = (static_cast<int64_t>(row) * 4 + stream) * HD + c8;
      const uint4 res_v = __ldg(reinterpret_cast<const uint4*>(hidden + h_off));
      const half* res_h = reinterpret_cast<const half*>(&res_v);
      half* uh = reinterpret_cast<half*>(&upd_u4[stream]);
      float s_sq = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float combined = fminf(
            fmaxf(__half2float(res_h[j]) + factor * blk[j], -65504.f), 65504.f);
        const half hv = __float2half_rn(combined);
        uh[j] = hv;
        if constexpr (NORMALIZE) {
          const float fv = __half2float(hv);
          s_sq = __fmaf_rn(fv, fv, s_sq);
        }
      }
      *reinterpret_cast<uint4*>(updated + h_off) = upd_u4[stream];
      sq[stream] = s_sq;
    }

    // Issue next row's 3-link NVLink peer loads BEFORE __syncthreads() so
    // NVLink stays 100% saturated across row barriers and normalized HBM
    // stores!
    const int next_row = row + gridDim.x;
    if (next_row < local_rows) {
      const int next_glb = my_rank * local_rows + next_row;
      const int64_t n_off = static_cast<int64_t>(slot) * bank_elems +
                            static_cast<int64_t>(next_glb) * HD + c8;
      u0 = __ldg(reinterpret_cast<const uint4*>(ptr0 + n_off));
      u1 = p2p_ld_cv_u4(reinterpret_cast<const uint4*>(ptr1 + n_off));
      u2 = p2p_ld_cv_u4(reinterpret_cast<const uint4*>(ptr2 + n_off));
      u3 = p2p_ld_cv_u4(reinterpret_cast<const uint4*>(ptr3 + n_off));
    }

    if constexpr (NORMALIZE) {
      const int lane = tx & 31;
      const int warp = tx >> 5;
#pragma unroll
      for (int stream = 0; stream < 4; ++stream) {
        float v_sq = sq[stream];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          v_sq += __shfl_xor_sync(0xffffffffu, v_sq, o);
        }
        if (lane == 0) s_warp_sq[stream][warp] = v_sq;
      }
      __syncthreads();

      if (tx < 4) {
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) tot += s_warp_sq[tx][w];
        s_rrms[tx] = rsqrtf(tot * kInvHd + eps);
      }
      __syncthreads();

#pragma unroll
      for (int stream = 0; stream < 4; ++stream) {
        const float rrms = s_rrms[stream];
        const uint4 w_v = s_w[stream][tx];
        const half* wh = reinterpret_cast<const half*>(&w_v);
        const half* uh = reinterpret_cast<const half*>(&upd_u4[stream]);
        uint4 norm_u4;
        half* nh = reinterpret_cast<half*>(&norm_u4);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          float y = __half2float(uh[j]) * rrms;
          y = __fmaf_rn(y, __half2float(wh[j]), y);
          nh[j] = __float2half_rn(y);
        }
        const int64_t h_off =
            (static_cast<int64_t>(row) * 4 + stream) * HD + c8;
        *reinterpret_cast<uint4*>(normalized + h_off) = norm_u4;
      }
      if (next_row < local_rows) {
        __syncthreads();
      }
    }
  }
}

template <int HD>
void hc_p2p_reduce_combine_norm_dispatch(
    torch::Tensor updated, torch::Tensor normalized, torch::Tensor hidden,
    torch::Tensor first, std::optional<torch::Tensor> second,
    torch::Tensor injection, torch::Tensor weight, double eps, bool normalize,
    PeerPtrs4 rs_ptrs, PeerPtrs4 sync_ptrs, unsigned* ep_ptr,
    int64_t bank_elems, int rk, bool skip_stage, bool pre_scaled8,
    bool already_signaled, cudaStream_t stream) {
  constexpr int kThreads = HD / 8;
  const int local_rows = static_cast<int>(hidden.size(0));
  const int valid_rows = static_cast<int>(first.size(0));
  const int padded_rows = 4 * local_rows;
  const bool has_second = second.has_value() && second->defined();
  const int stage_ctas = std::min((padded_rows * kThreads + 255) / 256, 160);
  const bool w_shared = (weight.numel() == HD);
  const bool scaled8 = skip_stage ? pre_scaled8 : has_second;

  if (!skip_stage) {
    if (has_second) {
      hc_stage_partials_f16_v3_kernel<HD, true><<<stage_ctas, 256, 0, stream>>>(
          reinterpret_cast<half*>(rs_ptrs.p[rk]), sync_ptrs, ep_ptr, rk,
          bank_elems, reinterpret_cast<const half*>(first.data_ptr()),
          reinterpret_cast<const half*>(second->data_ptr()), valid_rows,
          padded_rows);
    } else {
      hc_stage_partials_f16_v3_kernel<HD, false>
          <<<stage_ctas, 256, 0, stream>>>(
              reinterpret_cast<half*>(rs_ptrs.p[rk]), sync_ptrs, ep_ptr, rk,
              bank_elems, reinterpret_cast<const half*>(first.data_ptr()),
              nullptr, valid_rows, padded_rows);
    }
  } else if (!already_signaled) {
    hc_p2p_signal_only_kernel<<<1, 32, 0, stream>>>(sync_ptrs, ep_ptr, rk);
  }
  const uintptr_t my_sync = sync_ptrs.p[rk];
  const half* ptr0 = reinterpret_cast<const half*>(rs_ptrs.p[rk]);
  const half* ptr1 = reinterpret_cast<const half*>(rs_ptrs.p[(rk + 1) & 3]);
  const half* ptr2 = reinterpret_cast<const half*>(rs_ptrs.p[(rk + 2) & 3]);
  const half* ptr3 = reinterpret_cast<const half*>(rs_ptrs.p[(rk + 3) & 3]);
  const int cur_dev = hidden.device().index();
  static bool configured_hc_rcn[16] = {};
  if (cur_dev >= 0 && cur_dev < 16 && !configured_hc_rcn[cur_dev]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        hc_p2p_reduce_combine_norm_kernel<HD, true, true>,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        hc_p2p_reduce_combine_norm_kernel<HD, false, true>,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    configured_hc_rcn[cur_dev] = true;
  }
  const int norm_ctas = std::min(local_rows, 240);
  if (scaled8) {
    if (normalize) {
      hc_p2p_reduce_combine_norm_kernel<HD, true, true>
          <<<norm_ctas, kThreads, 0, stream>>>(
              ptr0, ptr1, ptr2, ptr3, my_sync, ep_ptr, bank_elems,
              reinterpret_cast<const half*>(hidden.data_ptr()),
              reinterpret_cast<const half*>(injection.data_ptr()),
              reinterpret_cast<const half*>(weight.data_ptr()),
              reinterpret_cast<half*>(updated.data_ptr()),
              reinterpret_cast<half*>(normalized.data_ptr()), rk, local_rows,
              w_shared, static_cast<float>(eps));
    } else {
      hc_p2p_reduce_combine_norm_kernel<HD, true, false>
          <<<norm_ctas, kThreads, 0, stream>>>(
              ptr0, ptr1, ptr2, ptr3, my_sync, ep_ptr, bank_elems,
              reinterpret_cast<const half*>(hidden.data_ptr()),
              reinterpret_cast<const half*>(injection.data_ptr()),
              reinterpret_cast<const half*>(weight.data_ptr()),
              reinterpret_cast<half*>(updated.data_ptr()), nullptr, rk,
              local_rows, w_shared, static_cast<float>(eps));
    }
  } else {
    if (normalize) {
      hc_p2p_reduce_combine_norm_kernel<HD, false, true>
          <<<norm_ctas, kThreads, 0, stream>>>(
              ptr0, ptr1, ptr2, ptr3, my_sync, ep_ptr, bank_elems,
              reinterpret_cast<const half*>(hidden.data_ptr()),
              reinterpret_cast<const half*>(injection.data_ptr()),
              reinterpret_cast<const half*>(weight.data_ptr()),
              reinterpret_cast<half*>(updated.data_ptr()),
              reinterpret_cast<half*>(normalized.data_ptr()), rk, local_rows,
              w_shared, static_cast<float>(eps));
    } else {
      hc_p2p_reduce_combine_norm_kernel<HD, false, false>
          <<<norm_ctas, kThreads, 0, stream>>>(
              ptr0, ptr1, ptr2, ptr3, my_sync, ep_ptr, bank_elems,
              reinterpret_cast<const half*>(hidden.data_ptr()),
              reinterpret_cast<const half*>(injection.data_ptr()),
              reinterpret_cast<const half*>(weight.data_ptr()),
              reinterpret_cast<half*>(updated.data_ptr()), nullptr, rk,
              local_rows, w_shared, static_cast<float>(eps));
    }
  }
}

void hc_p2p_reduce_combine_norm_out(
    torch::Tensor updated, torch::Tensor normalized, torch::Tensor hidden,
    torch::Tensor first, std::optional<torch::Tensor> second,
    torch::Tensor injection, torch::Tensor weight, double eps, bool normalize,
    int64_t p0, int64_t p1, int64_t p2, int64_t p3, int64_t s0, int64_t s1,
    int64_t s2, int64_t s3, torch::Tensor ep_state, int64_t bank_bytes,
    int64_t my_rank, bool skip_stage = false, bool pre_scaled8 = false,
    bool already_signaled = false) {
  const c10::cuda::CUDAGuard guard(hidden.device());
  const int local_rows = static_cast<int>(hidden.size(0));
  if (local_rows == 0) return;
  const int hd = static_cast<int>(first.size(1));
  TORCH_CHECK(hd == 2048, "HC prefill peer reduce requires H2048");
  auto stream = at::cuda::getCurrentCUDAStream();
  PeerPtrs4 rs_ptrs{{static_cast<uintptr_t>(p0), static_cast<uintptr_t>(p1),
                     static_cast<uintptr_t>(p2), static_cast<uintptr_t>(p3)}};
  PeerPtrs4 sync_ptrs{{static_cast<uintptr_t>(s0), static_cast<uintptr_t>(s1),
                       static_cast<uintptr_t>(s2), static_cast<uintptr_t>(s3)}};
  unsigned* ep_ptr = reinterpret_cast<unsigned*>(ep_state.data_ptr<int32_t>());
  const int64_t bank_elems = bank_bytes / sizeof(half);
  const int rk = static_cast<int>(my_rank);
  hc_p2p_reduce_combine_norm_dispatch<2048>(
      updated, normalized, hidden, first, second, injection, weight, eps,
      normalize, rs_ptrs, sync_ptrs, ep_ptr, bank_elems, rk, skip_stage,
      pre_scaled8, already_signaled, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__device__ __forceinline__ int smem_idx17(int row, int slot4) {
  const int swz = slot4 ^ (row & 2) ^ ((row >> 3) & 1);
  return (row >> 2) * 17 + (row & 3) * 4 + swz;
}

__global__ __launch_bounds__(32) void hc_p2p_barrier_kernel(
    PeerPtrs4 sync_ptrs, unsigned* __restrict__ local_ep_ptr, int my_rank) {
  const int tx = threadIdx.x;
  if (tx >= 4) return;
  const unsigned ep = *local_ep_ptr + 1u;
  __threadfence_system();
  unsigned* peer_flag = reinterpret_cast<unsigned*>(sync_ptrs.p[tx]) + my_rank;
  p2p_st_u32(peer_flag, ep);

  const unsigned* my_flag =
      reinterpret_cast<const unsigned*>(sync_ptrs.p[my_rank]) + tx;
  const long long t0 = clock64();
  while (p2p_ld_u32(my_flag) < ep) {
    if (clock64() - t0 > kPeerWaitCycles) __trap();
  }
  __syncwarp(0xfu);
  if (tx == 0) {
    *local_ep_ptr = ep;
  }
}

__global__ __launch_bounds__(256, 3) void hc_p2p_gather_rows_kernel(
    PeerPtrs4 ag_ptrs, uintptr_t my_sync_ptr,
    const unsigned* __restrict__ ep_ptr, int64_t bank_elems,
    half* __restrict__ out, int my_rank, int local_rows, int out_rows,
    int row_width, int local_ctas = 16) {
  const unsigned ep = *ep_ptr;
  if (my_sync_ptr != 0) {
    hc_p2p_wait_peers(my_sync_ptr, ep);
  }
  const int slot = static_cast<int>((ep - 1u) & 1u);
  const int vec_per_row = row_width / 8;

  int owner = my_rank;
  int cta_idx = blockIdx.x;
  int num_ctas = local_ctas;
  const bool is_peer = (static_cast<int>(blockIdx.x) >= local_ctas);
  if (is_peer) {
    const int rel = static_cast<int>(blockIdx.x) - local_ctas;
    const int p = rel % 3;
    owner = (my_rank + 1 + p) & 3;
    cta_idx = rel / 3;
    num_ctas = (static_cast<int>(gridDim.x) - local_ctas) / 3;
  }

  const int g_base = owner * local_rows;
  const int valid_rows = max(0, min(local_rows, out_rows - g_base));
  const int64_t peer_vecs = static_cast<int64_t>(valid_rows) * vec_per_row;
  const int64_t stride = static_cast<int64_t>(num_ctas) * 256;
  const int64_t tid = static_cast<int64_t>(cta_idx) * 256 + threadIdx.x;

  const uintptr_t owner_ptr =
      (owner == 0)
          ? ag_ptrs.p[0]
          : ((owner == 1) ? ag_ptrs.p[1]
                          : ((owner == 2) ? ag_ptrs.p[2] : ag_ptrs.p[3]));
  const uint4* src =
      reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(owner_ptr) +
                                     static_cast<int64_t>(slot) * bank_elems);
  uint4* dst =
      reinterpret_cast<uint4*>(out + static_cast<int64_t>(g_base) * row_width);
  int64_t v = tid;
  const int64_t s3 = stride * 3;
  const int64_t s4 = stride * 4;
  if (is_peer) {
    for (; v + s3 < peer_vecs; v += s4) {
      const uint4 u0 = p2p_ld_cv_u4(src + v);
      const uint4 u1 = p2p_ld_cv_u4(src + v + stride);
      const uint4 u2 = p2p_ld_cv_u4(src + v + stride * 2);
      const uint4 u3 = p2p_ld_cv_u4(src + v + s3);
      dst[v] = u0;
      dst[v + stride] = u1;
      dst[v + stride * 2] = u2;
      dst[v + s3] = u3;
    }
    for (; v < peer_vecs; v += stride) {
      dst[v] = p2p_ld_cv_u4(src + v);
    }
  } else {
    for (; v + s3 < peer_vecs; v += s4) {
      const uint4 u0 = __ldg(src + v);
      const uint4 u1 = __ldg(src + v + stride);
      const uint4 u2 = __ldg(src + v + stride * 2);
      const uint4 u3 = __ldg(src + v + s3);
      dst[v] = u0;
      dst[v + stride] = u1;
      dst[v + stride * 2] = u2;
      dst[v + s3] = u3;
    }
    for (; v < peer_vecs; v += stride) {
      dst[v] = __ldg(src + v);
    }
  }
}

template <int HD>
__global__ __launch_bounds__(256, 3) void hc_p2p_gather_peers_only_kernel(
    PeerPtrs4 ag_ptrs, uintptr_t my_sync_ptr,
    const unsigned* __restrict__ ep_ptr, int64_t bank_elems, int my_rank,
    int local_rows, int out_rows) {
  constexpr int kVecsPerRow = HD / 8;
  const unsigned ep = *ep_ptr;
  if (my_sync_ptr != 0) {
    hc_p2p_wait_peers(my_sync_ptr, ep);
  }
  const int slot = static_cast<int>((ep - 1u) & 1u);
  const int p = blockIdx.x % 3;
  const int owner = (my_rank + 1 + p) & 3;
  const int cta_idx = blockIdx.x / 3;
  const int num_ctas = gridDim.x / 3;

  const int g_base = owner * local_rows;
  const int valid_rows = max(0, min(local_rows, out_rows - g_base));
  const int64_t peer_vecs = static_cast<int64_t>(valid_rows) * kVecsPerRow;
  const int64_t stride = static_cast<int64_t>(num_ctas) * 256;
  const int64_t tid = static_cast<int64_t>(cta_idx) * 256 + threadIdx.x;

  const int64_t region_off = static_cast<int64_t>(slot) * bank_elems +
                             static_cast<int64_t>(g_base) * HD;
  const uintptr_t owner_ptr =
      (owner == 0)
          ? ag_ptrs.p[0]
          : ((owner == 1) ? ag_ptrs.p[1]
                          : ((owner == 2) ? ag_ptrs.p[2] : ag_ptrs.p[3]));
  const uintptr_t my_ptr =
      (my_rank == 0)
          ? ag_ptrs.p[0]
          : ((my_rank == 1) ? ag_ptrs.p[1]
                            : ((my_rank == 2) ? ag_ptrs.p[2] : ag_ptrs.p[3]));
  const uint4* src = reinterpret_cast<const uint4*>(
      reinterpret_cast<const half*>(owner_ptr) + region_off);
  uint4* dst =
      reinterpret_cast<uint4*>(reinterpret_cast<half*>(my_ptr) + region_off);

  int64_t v = tid;
  const int64_t s3 = stride * 3;
  const int64_t s4 = stride * 4;
  for (; v + s3 < peer_vecs; v += s4) {
    const uint4 u0 = p2p_ld_cv_u4(src + v);
    const uint4 u1 = p2p_ld_cv_u4(src + v + stride);
    const uint4 u2 = p2p_ld_cv_u4(src + v + stride * 2);
    const uint4 u3 = p2p_ld_cv_u4(src + v + s3);
    dst[v] = u0;
    dst[v + stride] = u1;
    dst[v + stride * 2] = u2;
    dst[v + s3] = u3;
  }
  for (; v < peer_vecs; v += stride) {
    dst[v] = p2p_ld_cv_u4(src + v);
  }
}

void hc_p2p_gather_peers_async_h2048_out(int64_t out_rows, int64_t local_rows,
                                         int64_t a0, int64_t a1, int64_t a2,
                                         int64_t a3, int64_t my_sync,
                                         torch::Tensor ep_state,
                                         int64_t bank_bytes, int64_t my_rank,
                                         int64_t num_ctas) {
  const c10::cuda::CUDAGuard guard(ep_state.device());
  if (local_rows <= 0) return;
  const int64_t bank_elems = bank_bytes / sizeof(half);
  auto stream = at::cuda::getCurrentCUDAStream();

  PeerPtrs4 ag_ptrs{{static_cast<uintptr_t>(a0), static_cast<uintptr_t>(a1),
                     static_cast<uintptr_t>(a2), static_cast<uintptr_t>(a3)}};
  unsigned* ep_ptr = reinterpret_cast<unsigned*>(ep_state.data_ptr<int32_t>());
  const int rk = static_cast<int>(my_rank);
  const int ctas = std::max(3, ((static_cast<int>(num_ctas) + 2) / 3) * 3);
  hc_p2p_gather_peers_only_kernel<2048><<<ctas, 256, 0, stream>>>(
      ag_ptrs, static_cast<uintptr_t>(my_sync), ep_ptr, bank_elems, rk,
      static_cast<int>(local_rows), static_cast<int>(out_rows));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ __launch_bounds__(128, 8) void hc_split_silu_h256_kernel(
    half* __restrict__ lora, half* __restrict__ inj,
    const half* __restrict__ projected, int M, int proj_stride) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tx = threadIdx.x;  // 0..127 -> 2 halves each = 256
  const half* row_in = projected + static_cast<size_t>(m) * proj_stride;
  const half2 v = __ldg(reinterpret_cast<const half2*>(row_in + tx * 2));
  const float x0 = __half2float(__low2half(v)) * 0.25f;
  const float x1 = __half2float(__high2half(v)) * 0.25f;
  *reinterpret_cast<half2*>(lora + static_cast<size_t>(m) * 256 + tx * 2) =
      __floats2half2_rn(x0 / (1.0f + expf(-x0)), x1 / (1.0f + expf(-x1)));
  if (inj != nullptr && tx < 2) {
    *reinterpret_cast<half2*>(inj + static_cast<size_t>(m) * 4 + tx * 2) =
        __ldg(reinterpret_cast<const half2*>(row_in + 256 + tx * 2));
  }
}

void hc_split_silu_h256_out(torch::Tensor lora,
                            std::optional<torch::Tensor> inj,
                            torch::Tensor projected) {
  const c10::cuda::CUDAGuard guard(projected.device());
  const int M = static_cast<int>(projected.size(0));
  if (M == 0) return;
  const int proj_stride = static_cast<int>(projected.stride(0));
  half* inj_ptr = (inj.has_value() && inj->defined())
                      ? reinterpret_cast<half*>(inj->data_ptr())
                      : nullptr;
  auto stream = at::cuda::getCurrentCUDAStream();
  hc_split_silu_h256_kernel<<<M, 128, 0, stream>>>(
      reinterpret_cast<half*>(lora.data_ptr()), inj_ptr,
      reinterpret_cast<const half*>(projected.data_ptr()), M, proj_stride);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Computes CTA_M=64 rows x CTA_C=32 cols across ALL 4 STREAMS in ONE K=256 pass
// (loads lora ONCE instead of 4x!), stages exact FP16 gate into 16B-aligned
// s_gate[64][4][40], reads x via 100% coalesced uint4!
template <bool TO_IPC, bool INLINE_SIGNAL, bool OFFSET_BY_RANK>
__global__ __launch_bounds__(256, 2) void hc_up_all4_gate_mix_h2048_kernel(
    half* __restrict__ out_or_ag, PeerPtrs4 sync_ptrs,
    unsigned* __restrict__ ep_ptr, int64_t bank_elems,
    const half* __restrict__ x, const half* __restrict__ lora,
    const half* __restrict__ full_up, int my_rank, int local_rows) {
  const int c_blk = blockIdx.x;  // 0..63 -> 32 cols each = 2048 cols
  const int m_start = blockIdx.y * 64;
  const int m_count = max(0, min(64, local_rows - m_start));
  const int slot = TO_IPC ? static_cast<int>(*ep_ptr & 1u) : 0;

  if (m_count > 0) {
    constexpr int kHd = 2048;
    constexpr int kLora = 256;
    constexpr int kStepK = 32;
    constexpr int kNumStages = kLora / kStepK;  // 8

    union SharedHcUpAll4H2048 {
      struct {
        uint4 s_A[2][16 * 17];             //  8,704 B: [64, 32] lora
        uint4 s_B[2][32 * 17];             // 17,408 B: [4 * 32, 32] full_up
      } mainloop;                          // 26,112 B <= 48 KiB -> 2 CTAs/SM!
      alignas(16) half s_gate[64][4][40];  // 20,480 B
    };
    __shared__ __align__(16) SharedHcUpAll4H2048 smem;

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
        static_cast<size_t>((b_r0 >> 5) * kHd + c_blk * 32 + (b_r0 & 31)) *
            kLora +
        b_s * 8;
    const half* b_ptr1 =
        full_up +
        static_cast<size_t>((b_r1 >> 5) * kHd + c_blk * 32 + (b_r1 & 31)) *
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
            (static_cast<int64_t>(m_start + orow) * 4 + s) * kHd + col_glb;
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
      half* dst = out_or_ag;
      if constexpr (TO_IPC) {
        dst += static_cast<int64_t>(slot) * bank_elems;
        if constexpr (OFFSET_BY_RANK) {
          dst += static_cast<int64_t>(my_rank * local_rows) * kHd;
        }
      }
      *reinterpret_cast<uint4*>(
          dst + static_cast<int64_t>(m_start + orow) * kHd + col_glb) = out_u4;
    }
  }
  if constexpr (INLINE_SIGNAL) {
    hc_p2p_signal_last_cta(sync_ptrs, ep_ptr, my_rank);
  }
}

static void ensure_hc_up_all4_h2048_configured(int cur_dev) {
  static bool configured_h2048_all4[16] = {};
  if (cur_dev >= 0 && cur_dev < 16 && !configured_h2048_all4[cur_dev]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        hc_up_all4_gate_mix_h2048_kernel<false, false, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        hc_up_all4_gate_mix_h2048_kernel<true, false, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        hc_up_all4_gate_mix_h2048_kernel<true, true, true>,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    configured_h2048_all4[cur_dev] = true;
  }
}

void hc_up_gate_mix_h2048_out(torch::Tensor block_out, torch::Tensor x,
                              torch::Tensor lora, torch::Tensor full_up) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int rows = static_cast<int>(x.size(0));
  if (rows == 0) return;
  ensure_hc_up_all4_h2048_configured(x.device().index());
  auto stream = at::cuda::getCurrentCUDAStream();
  PeerPtrs4 dummy_sync{{0, 0, 0, 0}};
  hc_up_all4_gate_mix_h2048_kernel<false, false, false>
      <<<dim3(64, (rows + 63) / 64), 256, 0, stream>>>(
          reinterpret_cast<half*>(block_out.data_ptr()), dummy_sync, nullptr, 0,
          reinterpret_cast<const half*>(x.data_ptr()),
          reinterpret_cast<const half*>(lora.data_ptr()),
          reinterpret_cast<const half*>(full_up.data_ptr()), 0, rows);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hc_p2p_up_gate_mix_h2048_allgather_out(
    torch::Tensor block_out, torch::Tensor x, torch::Tensor lora,
    torch::Tensor full_up, int64_t a0, int64_t a1, int64_t a2, int64_t a3,
    int64_t s0, int64_t s1, int64_t s2, int64_t s3, torch::Tensor ep_state,
    int64_t bank_bytes, int64_t my_rank) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int local_rows = static_cast<int>(x.size(0));
  if (local_rows == 0) return;
  const int out_rows = static_cast<int>(block_out.size(0));
  const int64_t bank_elems = bank_bytes / sizeof(half);
  ensure_hc_up_all4_h2048_configured(x.device().index());
  auto stream = at::cuda::getCurrentCUDAStream();
  PeerPtrs4 ag_ptrs{{static_cast<uintptr_t>(a0), static_cast<uintptr_t>(a1),
                     static_cast<uintptr_t>(a2), static_cast<uintptr_t>(a3)}};
  PeerPtrs4 sync_ptrs{{static_cast<uintptr_t>(s0), static_cast<uintptr_t>(s1),
                       static_cast<uintptr_t>(s2), static_cast<uintptr_t>(s3)}};
  unsigned* ep_ptr = reinterpret_cast<unsigned*>(ep_state.data_ptr<int32_t>());
  const int rk = static_cast<int>(my_rank);
  hc_up_all4_gate_mix_h2048_kernel<true, false, false>
      <<<dim3(64, (local_rows + 63) / 64), 256, 0, stream>>>(
          reinterpret_cast<half*>(ag_ptrs.p[rk]), sync_ptrs, ep_ptr, bank_elems,
          reinterpret_cast<const half*>(x.data_ptr()),
          reinterpret_cast<const half*>(lora.data_ptr()),
          reinterpret_cast<const half*>(full_up.data_ptr()), rk, local_rows);
  hc_p2p_barrier_kernel<<<1, 32, 0, stream>>>(sync_ptrs, ep_ptr, rk);
  hc_p2p_gather_rows_kernel<<<256, 256, 0, stream>>>(
      ag_ptrs, 0, ep_ptr, bank_elems,
      reinterpret_cast<half*>(block_out.data_ptr()), rk, local_rows, out_rows,
      2048);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hc_p2p_up_gate_mix_h2048_local_only_out(
    torch::Tensor x, torch::Tensor lora, torch::Tensor full_up, int64_t a0,
    int64_t a1, int64_t a2, int64_t a3, int64_t s0, int64_t s1, int64_t s2,
    int64_t s3, torch::Tensor ep_state, int64_t bank_bytes, int64_t my_rank) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int local_rows = static_cast<int>(x.size(0));
  if (local_rows == 0) return;
  const int64_t bank_elems = bank_bytes / sizeof(half);
  ensure_hc_up_all4_h2048_configured(x.device().index());
  auto stream = at::cuda::getCurrentCUDAStream();
  PeerPtrs4 ag_ptrs{{static_cast<uintptr_t>(a0), static_cast<uintptr_t>(a1),
                     static_cast<uintptr_t>(a2), static_cast<uintptr_t>(a3)}};
  PeerPtrs4 sync_ptrs{{static_cast<uintptr_t>(s0), static_cast<uintptr_t>(s1),
                       static_cast<uintptr_t>(s2), static_cast<uintptr_t>(s3)}};
  unsigned* ep_ptr = reinterpret_cast<unsigned*>(ep_state.data_ptr<int32_t>());
  const int rk = static_cast<int>(my_rank);
  hc_up_all4_gate_mix_h2048_kernel<true, true, true>
      <<<dim3(64, (local_rows + 63) / 64), 256, 0, stream>>>(
          reinterpret_cast<half*>(ag_ptrs.p[rk]), sync_ptrs, ep_ptr, bank_elems,
          reinterpret_cast<const half*>(x.data_ptr()),
          reinterpret_cast<const half*>(lora.data_ptr()),
          reinterpret_cast<const half*>(full_up.data_ptr()), rk, local_rows);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hc_p2p_up_gate_mix_h2048_peers_pull_out(
    torch::Tensor x, torch::Tensor lora, torch::Tensor full_up,
    int64_t out_rows, int64_t a0, int64_t a1, int64_t a2, int64_t a3,
    int64_t s0, int64_t s1, int64_t s2, int64_t s3, torch::Tensor ep_state,
    int64_t bank_bytes, int64_t my_rank) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int local_rows = static_cast<int>(x.size(0));
  if (local_rows == 0) return;
  const int64_t bank_elems = bank_bytes / sizeof(half);
  ensure_hc_up_all4_h2048_configured(x.device().index());
  auto stream = at::cuda::getCurrentCUDAStream();
  PeerPtrs4 ag_ptrs{{static_cast<uintptr_t>(a0), static_cast<uintptr_t>(a1),
                     static_cast<uintptr_t>(a2), static_cast<uintptr_t>(a3)}};
  PeerPtrs4 sync_ptrs{{static_cast<uintptr_t>(s0), static_cast<uintptr_t>(s1),
                       static_cast<uintptr_t>(s2), static_cast<uintptr_t>(s3)}};
  unsigned* ep_ptr = reinterpret_cast<unsigned*>(ep_state.data_ptr<int32_t>());
  const int rk = static_cast<int>(my_rank);
  hc_up_all4_gate_mix_h2048_kernel<true, true, true>
      <<<dim3(64, (local_rows + 63) / 64), 256, 0, stream>>>(
          reinterpret_cast<half*>(ag_ptrs.p[rk]), sync_ptrs, ep_ptr, bank_elems,
          reinterpret_cast<const half*>(x.data_ptr()),
          reinterpret_cast<const half*>(lora.data_ptr()),
          reinterpret_cast<const half*>(full_up.data_ptr()), rk, local_rows);
  hc_p2p_gather_peers_only_kernel<2048>
      <<<240, 256, 0, stream>>>(ag_ptrs, sync_ptrs.p[rk], ep_ptr, bank_elems,
                                rk, local_rows, static_cast<int>(out_rows));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor wrap_ipc_half_2d(int64_t ptr, int64_t rows, int64_t cols,
                               int64_t device_idx) {
  auto opts = torch::TensorOptions()
                  .dtype(torch::kFloat16)
                  .device(torch::kCUDA, static_cast<int>(device_idx));
  return torch::from_blob(reinterpret_cast<void*>(static_cast<uintptr_t>(ptr)),
                          {rows, cols}, opts);
}

}  // namespace hc_p2p

}  // namespace vllm_fn_sm70

TORCH_LIBRARY_FRAGMENT(vllm_sm70_fn_prefill, m) {
  m.def(
      "hc_split_silu_h256(Tensor(a!) lora, Tensor(b!)? inj, Tensor projected) "
      "-> ()");
  m.impl("hc_split_silu_h256", torch::kCUDA,
         &vllm_fn_sm70::hc_p2p::hc_split_silu_h256_out);

  m.def(
      "hc_up_gate_mix_h2048(Tensor(a!) block_out, Tensor x, Tensor lora, "
      "Tensor full_up) -> ()");
  m.impl("hc_up_gate_mix_h2048", torch::kCUDA,
         &vllm_fn_sm70::hc_p2p::hc_up_gate_mix_h2048_out);

  m.def(
      "hc_p2p_up_gate_mix_h2048_allgather(Tensor(a!) block_out, Tensor x, "
      "Tensor lora, Tensor full_up, int a0, int a1, int a2, int a3, int s0, "
      "int s1, int s2, int s3, Tensor(b!) ep_state, int bank_bytes, "
      "int my_rank) -> ()");
  m.impl("hc_p2p_up_gate_mix_h2048_allgather", torch::kCUDA,
         &vllm_fn_sm70::hc_p2p::hc_p2p_up_gate_mix_h2048_allgather_out);

  m.def(
      "hc_p2p_up_gate_mix_h2048_local_only(Tensor x, Tensor lora, "
      "Tensor full_up, int a0, int a1, int a2, int a3, int s0, int s1, int s2, "
      "int s3, Tensor(a!) ep_state, int bank_bytes, int my_rank) -> ()");
  m.impl("hc_p2p_up_gate_mix_h2048_local_only", torch::kCUDA,
         &vllm_fn_sm70::hc_p2p::hc_p2p_up_gate_mix_h2048_local_only_out);

  m.def(
      "hc_p2p_up_gate_mix_h2048_peers_pull(Tensor x, Tensor lora, "
      "Tensor full_up, int out_rows, int a0, int a1, int a2, int a3, int s0, "
      "int s1, int s2, int s3, Tensor(a!) ep_state, int bank_bytes, "
      "int my_rank) -> ()");
  m.impl("hc_p2p_up_gate_mix_h2048_peers_pull", torch::kCUDA,
         &vllm_fn_sm70::hc_p2p::hc_p2p_up_gate_mix_h2048_peers_pull_out);

  m.def(
      "hc_p2p_gather_peers_async_h2048(int out_rows, int local_rows, int a0, "
      "int a1, int a2, int a3, int my_sync, Tensor ep_state, int bank_bytes, "
      "int my_rank, int num_ctas) -> ()");
  m.impl("hc_p2p_gather_peers_async_h2048", torch::kCUDA,
         &vllm_fn_sm70::hc_p2p::hc_p2p_gather_peers_async_h2048_out);

  m.def("shared_gate_mul_inplace(Tensor(a!) out, Tensor gate_logits) -> ()");
  m.impl("shared_gate_mul_inplace", torch::kCUDA,
         &vllm_fn_sm70::shared_gate_mul_inplace_out);
  m.def(
      "silu_mul_split_gate_gen(Tensor(a!) act_out, Tensor(b!) gate_logits, "
      "Tensor raw) -> ()");
  m.impl("silu_mul_split_gate_gen", torch::kCUDA,
         &vllm_fn_sm70::silu_mul_split_gate_gen_out);
  m.def(
      "hc_p2p_reduce_combine_norm(Tensor(a!) updated, Tensor(b!) normalized, "
      "Tensor hidden, Tensor first, Tensor? second, Tensor injection, "
      "Tensor weight, float eps, bool normalize, int p0, int p1, int p2, "
      "int p3, int s0, int s1, int s2, int s3, Tensor(c!) ep_state, "
      "int bank_bytes, int my_rank, bool skip_stage=False, "
      "bool pre_scaled8=False, bool already_signaled=False) -> ()");
  m.impl("hc_p2p_reduce_combine_norm", torch::kCUDA,
         &vllm_fn_sm70::hc_p2p::hc_p2p_reduce_combine_norm_out);
  m.def(
      "wrap_ipc_half_2d(int ptr, int rows, int cols, int device_idx) -> "
      "Tensor");
  m.impl("wrap_ipc_half_2d", &vllm_fn_sm70::hc_p2p::wrap_ipc_half_2d);
  m.def(
      "gdn_rmsnorm_gated_d128_sigmoid(Tensor(a!) out, Tensor x, Tensor z, "
      "Tensor weight, float eps) -> ()");
  m.impl("gdn_rmsnorm_gated_d128_sigmoid", torch::kCUDA,
         &vllm_fn_sm70::gdn_rmsnorm_gated_d128_sigmoid_out);
  m.def(
      "qsa_sparse_page4_plan_sm70(Tensor logical_indices, Tensor block_table, "
      "Tensor token_to_req, Tensor query_positions, Tensor sequence_lengths, "
      "Tensor(a!) output_blocks, Tensor(b!) output_masks, "
      "Tensor(c!) output_seq_lens, int page_size, int num_cache_blocks, "
      "int q_group, bool use_small_hash) -> ()");
  m.impl("qsa_sparse_page4_plan_sm70", torch::kCUDA,
         &vllm_fn_sm70::qsa_sm70::qsa_sparse_page4_plan_sm70_out);
  m.def(
      "qsa_sparse_page4_fwd_d256_nvfp4_sm70(Tensor(a!) out, Tensor q, "
      "Tensor k_data, Tensor v_data, Tensor k_scale, Tensor v_scale, "
      "Tensor group_pages, Tensor token_masks, Tensor group_seq_lens, "
      "float softmax_scale) -> ()");
  m.impl("qsa_sparse_page4_fwd_d256_nvfp4_sm70", torch::kCUDA,
         &vllm_fn_sm70::qsa_sm70::qsa_sparse_page4_fwd_d256_nvfp4_sm70_out);

  m.def(
      "qsa_sparse_page4_fwd_d256_sm70(Tensor(a!) out, Tensor q, Tensor "
      "k_cache, "
      "Tensor v_cache, Tensor group_pages, Tensor token_masks, "
      "Tensor group_seq_lens, float softmax_scale) -> ()");
  m.impl("qsa_sparse_page4_fwd_d256_sm70", torch::kCUDA,
         &vllm_fn_sm70::qsa_sm70::qsa_sparse_page4_fwd_d256_sm70_out);
  m.def(
      "qsa_sparse_page4_fwd_d256_int8_sm70(Tensor(a!) out, Tensor q, Tensor k, "
      "Tensor v, Tensor sk, Tensor sv, Tensor pages, Tensor masks, "
      "Tensor lengths, float scale) -> ()");
  m.impl("qsa_sparse_page4_fwd_d256_int8_sm70", torch::kCUDA,
         &vllm_fn_sm70::qsa_sm70::qsa_sparse_page4_fwd_d256_int8_sm70_out);
}
