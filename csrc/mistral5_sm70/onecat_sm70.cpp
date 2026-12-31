// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// PyTorch entries for the separately built 1CatRT attention kernels and the
// expert prefill of Flash-Next.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <torch/csrc/utils/pybind.h>

#include "onecat/ops.h"

namespace onecat::sm70::nvfp4_moe_detail {
OnecatStatus launch_moe_nvfp4_prefill(const OnecatMoeNvfp4GroupedDesc*, int,
                                      cudaStream_t);
}  // namespace onecat::sm70::nvfp4_moe_detail
namespace onecat::vision_detail {
OnecatStatus launch_varlen_flash_sdpa(const __half*, const __half*,
                                      const __half*, const int32_t*, __half*,
                                      int32_t, int32_t, int32_t, int32_t, float,
                                      int32_t, cudaStream_t);
}  // namespace onecat::vision_detail

namespace onecat::paged_attn_detail {
OnecatStatus try_launch_paged_prefill_d128(const OnecatPagedAttnDesc*, int,
                                           cudaStream_t, bool&, int64_t);
}  // namespace onecat::paged_attn_detail

namespace {
using at::Tensor;

// Codes hold 4-bit weights and scales one FP8 value per 16 of them, both in
// TurboMind's layout (nvfp4_turbomind.patch). W13 is [E, 2I, H], W2 [E, H, I].
Tensor nvfp4_prefill(const Tensor& x, const Tensor& ids, const Tensor& weights,
                     const Tensor& w13, const Tensor& w13_scales,
                     const Tensor& w13_globals, const Tensor& w2,
                     const Tensor& w2_scales, const Tensor& w2_globals) {
  const c10::cuda::CUDAGuard guard(x.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  // The patch covers the kernels for these widths and at least 512 rows.
  constexpr int64_t h = 2560, i = 160;
  const int64_t m = x.size(0), k = ids.size(1), e = w2_globals.numel();
  TORCH_CHECK(m >= 512, "NVFP4 prefill needs 512 rows");
  auto check = [&](const Tensor& t, at::ScalarType type, int64_t numel) {
    TORCH_CHECK(t.device() == x.device() && t.is_contiguous() &&
                    t.scalar_type() == type && t.numel() == numel,
                "Unexpected NVFP4 prefill tensor");
  };
  check(x, at::kHalf, m * h);
  check(ids, at::kInt, m * k);
  check(weights, at::kFloat, m * k);
  check(w13, at::kInt, e * i * h / 4);
  check(w2, at::kInt, e * i * h / 8);
  check(w13_scales, at::kByte, e * i * h / 8);
  check(w2_scales, at::kByte, e * i * h / 16);
  check(w13_globals, at::kFloat, e * 2);
  check(w2_globals, at::kFloat, e);
  auto out = at::empty_like(x);
  // Routed activations and outputs, and 1 MiB plus 12 bytes a slot of indices.
  auto scratch =
      at::empty({m * k * ((i + h) * 2 + 12) + (1 << 20)}, w2_scales.options());
  OnecatMoeNvfp4GroupedDesc d{};
  d.hidden_states = x.data_ptr();
  d.w13_codes = w13.data_ptr();
  d.w13_scales = w13_scales.data_ptr();
  d.w13_gscales = w13_globals.data_ptr<float>();
  d.w2_codes = w2.data_ptr();
  d.w2_scales = w2_scales.data_ptr();
  d.w2_gscales = w2_globals.data_ptr<float>();
  d.expert_ids = ids.data_ptr<int>();
  d.expert_weights = weights.data_ptr<float>();
  d.output = out.data_ptr();
  d.workspace = scratch.data_ptr();
  d.workspace_bytes = scratch.nbytes();
  d.num_tokens = m;
  d.num_experts = e;
  d.top_k = k;
  d.hidden_size = h;
  d.intermediate_size = i;
  TORCH_CHECK(onecat::sm70::nvfp4_moe_detail::launch_moe_nvfp4_prefill(
                  &d, stream.device_index(), stream.stream()) == ONECAT_OK,
              onecat_last_error());
  return out;
}

// Full attention inside each image: q, k and v are FP16 [tokens, heads, D] and
// image i holds the rows from seqlens[i] up to seqlens[i + 1].
Tensor vision_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                        const Tensor& seqlens, double scale) {
  const c10::cuda::CUDAGuard guard(q.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  auto half = [&](const Tensor& t) {
    TORCH_CHECK(t.device() == q.device() && t.scalar_type() == at::kHalf &&
                    t.dim() == 3 && t.sizes() == q.sizes() && t.is_contiguous(),
                "Unexpected vision attention tensor");
    return reinterpret_cast<const __half*>(t.data_ptr());
  };
  TORCH_CHECK(seqlens.device() == q.device() && seqlens.is_contiguous() &&
                  seqlens.scalar_type() == at::kInt && seqlens.numel() > 1,
              "Unexpected vision sequence lengths");
  auto out = at::empty_like(q);
  TORCH_CHECK(onecat::vision_detail::launch_varlen_flash_sdpa(
                  half(q), half(k), half(v), seqlens.data_ptr<int>(),
                  reinterpret_cast<__half*>(out.data_ptr()), q.size(0),
                  seqlens.numel() - 1, q.size(1), q.size(2), scale,
                  stream.device_index(), stream.stream()) == ONECAT_OK,
              onecat_last_error());
  return out;
}

// One request's causal prefill: q is FP16 [tokens, heads, 128] and the KV pages
// [pages, block, kv_heads, 128] already hold these tokens. INT8 pages come with
// FP32 scales [pages, block, kv_heads]. window counts the visible keys; 0 is
// unlimited.
Tensor prefill_d128(const Tensor& q, const Tensor& k, const Tensor& v,
                    const std::optional<Tensor>& k_scales,
                    const std::optional<Tensor>& v_scales, const Tensor& blocks,
                    const Tensor& seq_len, int64_t max_kv_len, int64_t window,
                    double scale) {
  const c10::cuda::CUDAGuard guard(q.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const int64_t heads = k.size(2);
  const bool int8 = k_scales.has_value();
  TORCH_CHECK(q.dim() == 3 && q.size(2) == 128 && q.is_contiguous() &&
                  q.scalar_type() == at::kHalf && q.size(1) % heads == 0,
              "Unexpected prefill query");
  for (const Tensor* t : {&k, &v}) {
    TORCH_CHECK(t->device() == q.device() && t->sizes() == k.sizes() &&
                    t->scalar_type() == (int8 ? at::kChar : at::kHalf) &&
                    t->size(3) == 128 && t->select(0, 0).is_contiguous() &&
                    t->stride(0) == k.stride(0),
                "Unexpected KV pages");
  }
  auto out = at::empty_like(q);
  // Partial results of a query that is split along the KV axis.
  auto scratch = at::empty({32 << 20}, q.options().dtype(at::kByte));
  OnecatPagedAttnDesc d{};
  d.q = q.data_ptr();
  d.k_cache = k.data_ptr();
  d.v_cache = v.data_ptr();
  d.k_scales = int8 ? k_scales->data_ptr() : nullptr;
  d.v_scales = int8 ? v_scales->data_ptr() : nullptr;
  d.block_table = blocks.data_ptr<int>();
  d.seq_lens = seq_len.data_ptr<int>();
  d.output = out.data_ptr();
  d.workspace = scratch.data_ptr();
  d.workspace_bytes = scratch.nbytes();
  d.num_seqs = 1;
  d.num_tokens = d.max_q_len = q.size(0);
  d.max_kv_len = max_kv_len;
  d.max_blocks_per_seq = blocks.size(0);
  d.num_q_heads = q.size(1);
  d.num_kv_heads = heads;
  d.head_dim = 128;
  d.block_size = k.size(1);
  d.sliding_window = window;
  d.softmax_scale = scale;
  d.kv_codec = int8 ? ONECAT_KV_INT8_PER_TOKEN_HEAD : ONECAT_KV_FP16;
  d.is_causal = true;
  bool handled = false;
  TORCH_CHECK(onecat::paged_attn_detail::try_launch_paged_prefill_d128(
                  &d, stream.device_index(), stream.stream(), handled,
                  k.stride(0)) == ONECAT_OK,
              onecat_last_error());
  TORCH_CHECK(handled, "Unsupported prefill shape");
  return out;
}
}  // namespace

PYBIND11_MODULE(_onecat_sm70, m) {
  m.def("nvfp4_prefill", &nvfp4_prefill);
  m.def("vision_attention", &vision_attention);
  m.def("prefill_d128", &prefill_d128);
}
