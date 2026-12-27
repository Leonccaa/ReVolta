// SPDX-License-Identifier: Apache-2.0
// PyTorch bindings for the 1CatRT SM70 kernels pinned in CMakeLists.txt.
// Borrow the current PyTorch stream and allocator, without a second runtime.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/utils/pybind.h>

#include "onecat/ops.h"
#include "runtime/internal.hpp"

struct OnecatSessionImpl {
  at::Tensor scratch;
};

namespace onecat::detail {
cudaStream_t unwrap_stream(OnecatStream s) { return s->stream; }
int unwrap_stream_device(OnecatStream s) { return s->device_id; }
int unwrap_device(OnecatSession) { return -1; }
void* unwrap_cublas_ws(OnecatSession s, size_t* bytes) {
  *bytes = s->scratch.nbytes();
  return s->scratch.data_ptr();
}
}  // namespace onecat::detail

namespace {
using at::Tensor;

OnecatStreamImpl current_stream() {
  const auto s = c10::cuda::getCurrentCUDAStream();
  return {s.stream(), s.device_index(), false};
}

void check(OnecatStatus status) {
  TORCH_CHECK(status == ONECAT_OK, onecat_last_error());
}

void require(const Tensor& x, const Tensor& t, at::ScalarType type,
             at::IntArrayRef shape) {
  TORCH_CHECK(t.is_cuda() && t.device() == x.device() && t.is_contiguous() &&
                  t.scalar_type() == type && t.sizes() == shape,
              "Invalid Nano SM70 tensor, expected contiguous CUDA ", type, " ",
              shape, ", got ", t.scalar_type(), " ", t.sizes());
}

Tensor pack(Tensor w, Tensor scales) {
  const c10::cuda::CUDAGuard guard(w.device());
  auto stream = current_stream();
  const int e = w.size(0), n = w.size(1), k = 2 * w.size(2);
  require(w, w, at::kByte, {e, n, k / 2});
  require(w, scales, at::kByte, {e, n, k / 32});
  auto global = at::empty({e}, w.options().dtype(at::kFloat));
  auto scratch = at::empty({32 << 20}, w.options());
  OnecatMoeMxfp4PrepackDesc d{w.data_ptr(),
                              scales.data_ptr(),
                              global.data_ptr<float>(),
                              scratch.data_ptr(),
                              scratch.nbytes(),
                              e,
                              n,
                              k};
  check(onecat_moe_mxfp4_qpn_prepack(nullptr, &d, &stream));
  return global;
}

Tensor moe(const Tensor& x, const Tensor& w1, const Tensor& s1,
           const Tensor& g1, const Tensor& w2, const Tensor& s2,
           const Tensor& g2, Tensor ids, Tensor weights,
           const std::optional<Tensor>& logits, const Tensor& bias, float scale,
           float clamp) {
  const c10::cuda::CUDAGuard guard(x.device());
  auto stream = current_stream();
  const int m = x.size(0), h = x.size(1), e = w1.size(0), i = w1.size(1);
  constexpr int k = 10;
  require(x, x, at::kHalf, {m, h});
  require(x, w1, at::kByte, {e, i, h / 2});
  require(x, w2, at::kByte, {e, h, i / 2});
  require(x, s1, at::kByte, {e, i, h / 32});
  require(x, s2, at::kByte, {e, h, i / 32});
  for (const auto& t : {g1, g2, bias}) require(x, t, at::kFloat, {e});
  require(x, ids, at::kInt, {m, k});
  require(x, weights, at::kFloat, {m, k});
  // The dispatcher chunks large prefills to fit this arena. Even a 64-row
  // verify pass fits in a single chunk (FP16 W1 and FP32 W2 intermediates).
  auto scratch = at::empty({32 << 20}, x.options().dtype(at::kByte));
  auto out = at::empty({m, h}, x.options().dtype(at::kFloat));
  OnecatMoeMxfp4LatentDesc d{};
  d.hidden_states = x.data_ptr();
  d.w1_qcodes = w1.data_ptr();
  d.w1_qscales = s1.data_ptr();
  d.w1_gscales = g1.data_ptr<float>();
  d.w2_qcodes = w2.data_ptr();
  d.w2_qscales = s2.data_ptr();
  d.w2_gscales = g2.data_ptr<float>();
  if (logits) {
    require(x, *logits, at::kFloat, {m, e});
    d.router_logits_fp32 = logits->data_ptr<float>();
    d.router_biases = bias.data_ptr<float>();
    d.out_expert_ids = ids.data_ptr<int>();
    d.out_expert_weights = weights.data_ptr<float>();
    d.routed_scale = scale;
  } else {
    d.expert_ids = ids.data_ptr<int>();
    d.expert_weights = weights.data_ptr<float>();
  }
  d.output = out.data_ptr();
  d.out_fp32 = true;
  d.workspace = scratch.data_ptr();
  d.workspace_bytes = scratch.nbytes();
  d.num_tokens = m;
  d.num_experts = e;
  d.top_k = k;
  d.hidden_size = h;
  d.intermediate_size = i;
  d.clamp_limit = clamp;
  check(onecat_moe_mxfp4_qpn_latent_forward(&d, &stream));
  return out;
}

Tensor gdp(const Tensor& x, const Tensor& filters, const Tensor& a,
           const Tensor& dt, const Tensor& norm, Tensor conv, Tensor state,
           const Tensor& starts, const Tensor& slots,
           const std::optional<Tensor>& snapshots, float eps) {
  const c10::cuda::CUDAGuard guard(x.device());
  auto stream = current_stream();
  const int m = x.size(0), h = a.numel(), n = slots.numel();
  const int c = h * (128 + 3 * (128 + 64)), v = h * 64;
  const int stride = c + v + 4 * h;
  require(x, x, at::kHalf, {m, stride});
  require(x, filters, at::kHalf, {c, 4});
  require(x, a, at::kFloat, {h});
  require(x, dt, at::kFloat, {h});
  require(x, norm, at::kHalf, {v});
  require(x, conv, at::kHalf, {conv.size(0), c, 3});
  require(x, state, at::kFloat, {conv.size(0), h, 64, 128});
  require(x, slots, at::kInt, {n});
  require(x, starts, at::kInt, {n + 1});
  auto mixed = at::empty({m, c}, x.options());
  auto raw = at::empty({m, v}, state.options());
  auto out = at::empty({m, v}, x.options());
  OnecatGdpStepDesc d{};
  auto* base = x.data_ptr<at::Half>();
  d.qkv_raw = base;
  d.gate_z = base + c;
  d.decay_raw = base + c + v;
  d.beta_raw = base + c + v + h;
  d.conv_weight = filters.data_ptr();
  d.a_log = a.data_ptr();
  d.dt_bias = dt.data_ptr();
  d.dt_bias_fp32 = true;
  d.o_norm_weight = norm.data_ptr();
  d.per_channel_norm_weight = true;
  d.conv_state = conv.data_ptr();
  d.ssm_state = state.data_ptr();
  d.state_slots = slots.data_ptr<int>();
  d.query_start_loc = starts.data_ptr<int>();
  if (snapshots) {
    require(x, *snapshots, at::kInt, {m});
    d.out_state_slots = snapshots->data_ptr<int>();
  }
  d.qkv_conv_scratch = mixed.data_ptr();
  d.o_f32_scratch = raw.data_ptr<float>();
  d.output = out.data_ptr();
  d.num_seqs = n;
  d.num_tokens = m;
  d.num_k_heads = d.num_v_heads = h;
  d.k_head_dim = 128;
  d.v_head_dim = 64;
  d.householder_rank = 3;
  d.conv_kernel = 4;
  d.qkv_row_stride = d.z_row_stride = d.decay_row_stride = d.beta_row_stride =
      stride;
  d.rms_eps = eps;
  d.qk_l2_eps = 1e-6f;
  OnecatSessionImpl session;
  if (!snapshots && m >= 64) {
    session.scratch = at::empty({32 << 20}, x.options().dtype(at::kByte));
  }
  check(onecat_gdp_forward(&session, &d, &stream));
  return out;
}
}  // namespace

PYBIND11_MODULE(_mistral5_sm70, m) {
  m.def("pack", &pack);
  m.def("moe", &moe);
  m.def("gdp", &gdp);
}
