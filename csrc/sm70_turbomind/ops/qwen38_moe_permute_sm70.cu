// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Adapted from 1CatAI/1Cat-vLLM#1369 for H2048/E256 and H2560/E512.
// One CTA places every routed slot stably by expert (counting sort), which
// equals the stable expert-only CUB sort of moe_permute, and writes the dense
// per-expert offsets the grouped GEMM consumes plus the inverse permutation the
// unpermute reduction reads. A second launch gathers the input rows. This
// replaces the generic route's copy, fill, radix sort, offset, expand and
// offset-narrowing launches for verification batches.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/library.h>
#include <torch/types.h>

namespace {
constexpr int kMaxSlots = 1024;  // one thread per routed slot

template <typename IdT, int Experts, int SlotsPerRow>
__device__ __forceinline__ void qwen38_moe_sort(
    const IdT* __restrict__ topk_ids, int slots, int* __restrict__ offsets,
    int* __restrict__ sorted_row_idx, int* __restrict__ inv_permuted_idx) {
  __shared__ int counts[Experts + 1];
  __shared__ int placed[Experts];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  for (int e = t; e <= Experts; e += blockDim.x) counts[e] = 0;
  for (int e = t; e < Experts; e += blockDim.x) placed[e] = 0;
  __syncthreads();
  // Out-of-range slots get distinct negative keys so they never match.
  const int expert = t < slots ? static_cast<int>(topk_ids[t]) : -1 - t;
  if (t < slots) atomicAdd(&counts[expert + 1], 1);
  __syncthreads();
  // The inclusive scan gives the start offset of every expert plus the end.
  for (int stride = 1; stride <= Experts; stride <<= 1) {
    int value = 0;
    if (t <= Experts && t >= stride) value = counts[t - stride];
    __syncthreads();
    if (t <= Experts && t >= stride) counts[t] += value;
    __syncthreads();
  }
  if (t <= Experts) offsets[t] = counts[t];
  // Stable placement: warps in slot order, lanes in slot order within a warp,
  // equals the stable expert-only sort of moe_permute.
  const int warps = (slots + 31) >> 5;
  const unsigned peers = __match_any_sync(0xffffffffu, expert);
  const int rank = __popc(peers & ((1u << lane) - 1u));
  for (int w = 0; w < warps; ++w) {
    if (warp == w && t < slots) {
      const int position = counts[expert] + placed[expert] + rank;
      sorted_row_idx[position] = t / SlotsPerRow;
      inv_permuted_idx[t] = position;
    }
    __syncthreads();
    if (warp == w && t < slots && rank == 0) placed[expert] += __popc(peers);
    __syncthreads();
  }
}

template <typename IdT, int Experts>
__global__ __launch_bounds__(kMaxSlots, 1) void qwen38_moe_sort_kernel(
    const IdT* topk_ids, int slots, int* offsets, int* sorted_row_idx,
    int* inv_permuted_idx) {
  qwen38_moe_sort<IdT, Experts, 1>(topk_ids, slots, offsets, sorted_row_idx,
                                   inv_permuted_idx);
}

template <typename IdT>
__global__ void qwen4_fp8_moe_indexed_plan_sm70_kernel(const IdT* topk_ids,
                                                       int slots, int* offsets,
                                                       int* input_rows,
                                                       int* inv_permuted_idx) {
  qwen38_moe_sort<IdT, 256, 8>(topk_ids, slots, offsets, input_rows,
                               inv_permuted_idx);
}

void qwen4_fp8_moe_indexed_plan(torch::Tensor topk_ids,
                                torch::Tensor expert_offsets,
                                torch::Tensor input_rows,
                                torch::Tensor inverse) {
  const at::cuda::OptionalCUDAGuard guard(device_of(topk_ids));
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int slots = topk_ids.numel();
  if (topk_ids.scalar_type() == at::kInt) {
    qwen4_fp8_moe_indexed_plan_sm70_kernel<int><<<1, 512, 0, stream>>>(
        topk_ids.data_ptr<int>(), slots, expert_offsets.data_ptr<int>(),
        input_rows.data_ptr<int>(), inverse.data_ptr<int>());
  } else {
    qwen4_fp8_moe_indexed_plan_sm70_kernel<int64_t><<<1, 512, 0, stream>>>(
        topk_ids.data_ptr<int64_t>(), slots, expert_offsets.data_ptr<int>(),
        input_rows.data_ptr<int>(), inverse.data_ptr<int>());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int Hidden>
__global__ void qwen38_moe_gather_rows_kernel(
    const uint4* __restrict__ input, const int* __restrict__ sorted_row_idx,
    int top_k, uint4* __restrict__ permuted_input) {
  constexpr int kVectors = Hidden * sizeof(half) / sizeof(uint4);
  const int row = blockIdx.x;
  const int source = sorted_row_idx[row] / top_k;
  for (int v = threadIdx.x; v < kVectors; v += blockDim.x)
    permuted_input[row * kVectors + v] = input[source * kVectors + v];
}

template <int Hidden, int Experts>
void qwen38_moe_permute_dense_impl(const torch::Tensor& input,
                                   const torch::Tensor& topk_ids,
                                   const torch::Tensor& permuted_input,
                                   const torch::Tensor& expert_offsets,
                                   const torch::Tensor& sorted_row_idx,
                                   const torch::Tensor& inv_permuted_idx) {
  TORCH_CHECK(
      input.is_cuda() && input.scalar_type() == at::kHalf &&
          input.is_contiguous() && input.dim() == 2 && input.size(1) == Hidden,
      "Dense MoE permute requires contiguous FP16 input with hidden ", Hidden);
  TORCH_CHECK(topk_ids.is_cuda() && topk_ids.is_contiguous() &&
                  topk_ids.dim() == 2 && topk_ids.size(0) == input.size(0) &&
                  (topk_ids.scalar_type() == at::kInt ||
                   topk_ids.scalar_type() == at::kLong),
              "Qwen3.8 MoE permute requires contiguous int32/int64 [T, K] ids");
  const int top_k = topk_ids.size(1);
  const int slots = topk_ids.numel();
  TORCH_CHECK(slots > 0 && slots <= kMaxSlots,
              "Qwen3.8 MoE permute supports 1..1024 routed slots");
  TORCH_CHECK(
      permuted_input.is_cuda() && permuted_input.scalar_type() == at::kHalf &&
          permuted_input.is_contiguous() && permuted_input.size(0) >= slots &&
          permuted_input.size(1) == Hidden,
      "Qwen3.8 MoE permute output rows are too small");
  for (const auto& t : {expert_offsets, sorted_row_idx, inv_permuted_idx})
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kInt && t.is_contiguous(),
                "Qwen3.8 MoE permute index buffers must be contiguous int32");
  TORCH_CHECK(expert_offsets.numel() >= Experts + 1 &&
                  sorted_row_idx.numel() >= slots &&
                  inv_permuted_idx.numel() >= slots,
              "Qwen3.8 MoE permute index buffers are too small");
  const at::cuda::OptionalCUDAGuard guard(device_of(input));
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (topk_ids.scalar_type() == at::kInt) {
    qwen38_moe_sort_kernel<int, Experts><<<1, kMaxSlots, 0, stream>>>(
        topk_ids.data_ptr<int>(), slots, expert_offsets.data_ptr<int>(),
        sorted_row_idx.data_ptr<int>(), inv_permuted_idx.data_ptr<int>());
  } else {
    qwen38_moe_sort_kernel<int64_t, Experts><<<1, kMaxSlots, 0, stream>>>(
        topk_ids.data_ptr<int64_t>(), slots, expert_offsets.data_ptr<int>(),
        sorted_row_idx.data_ptr<int>(), inv_permuted_idx.data_ptr<int>());
  }
  constexpr int vectors = Hidden * sizeof(half) / sizeof(uint4);
  qwen38_moe_gather_rows_kernel<Hidden><<<slots, vectors, 0, stream>>>(
      reinterpret_cast<const uint4*>(input.data_ptr()),
      sorted_row_idx.data_ptr<int>(), top_k,
      reinterpret_cast<uint4*>(permuted_input.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void qwen38_moe_permute_dense(torch::Tensor input, torch::Tensor topk_ids,
                              torch::Tensor permuted_input,
                              torch::Tensor expert_offsets,
                              torch::Tensor sorted_row_idx,
                              torch::Tensor inv_permuted_idx) {
  if (input.size(1) == 2048) {
    qwen38_moe_permute_dense_impl<2048, 256>(input, topk_ids, permuted_input,
                                             expert_offsets, sorted_row_idx,
                                             inv_permuted_idx);
  } else {
    qwen38_moe_permute_dense_impl<2560, 512>(input, topk_ids, permuted_input,
                                             expert_offsets, sorted_row_idx,
                                             inv_permuted_idx);
  }
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(_C, m) {
  m.def(
      "qwen38_moe_permute_dense_sm70_out(Tensor input, Tensor topk_ids, "
      "Tensor(a!) permuted_input, Tensor(b!) expert_offsets, "
      "Tensor(c!) sorted_row_idx, Tensor(d!) inv_permuted_idx) -> ()");
  m.def(
      "qwen4_fp8_moe_indexed_plan_sm70_out(Tensor topk_ids, "
      "Tensor(a!) expert_offsets, Tensor(b!) input_rows, "
      "Tensor(c!) inverse) -> ()");
}
TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("qwen38_moe_permute_dense_sm70_out", &qwen38_moe_permute_dense);
  m.impl("qwen4_fp8_moe_indexed_plan_sm70_out", &qwen4_fp8_moe_indexed_plan);
}
