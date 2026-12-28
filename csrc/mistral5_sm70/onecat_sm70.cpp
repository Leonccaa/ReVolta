// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// PyTorch entry for the separately built 1CatRT vision attention.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <torch/csrc/utils/pybind.h>

#include "onecat/ops.h"

namespace onecat::vision_detail {
OnecatStatus launch_varlen_flash_sdpa(const __half*, const __half*,
                                      const __half*, const int32_t*, __half*,
                                      int32_t, int32_t, int32_t, int32_t, float,
                                      int32_t, cudaStream_t);
}  // namespace onecat::vision_detail

namespace {
using at::Tensor;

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
}  // namespace

PYBIND11_MODULE(_onecat_sm70, m) {
  m.def("vision_attention", &vision_attention);
}
