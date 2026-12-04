// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Experimental multi-row native-NVFP4 decode. Python dispatch defaults off.
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/library.h>
#include <torch/types.h>

namespace {
constexpr int kMaxRoutes = 160;
constexpr int kPack = 8;
constexpr int kExperts = 512;
constexpr int kChunks = kMaxRoutes / kPack;

// Integer atomics only: route order within a pack is immaterial because both
// projections scatter back to the original route before the unchanged W2.
template <int Experts>
__global__ void plan_kernel(const int32_t* ids, int32_t* rows, int32_t* experts,
                            int32_t* sizes, int32_t* total, int routes) {
  __shared__ int counts[Experts + 1];
  __shared__ int groups[Experts + 1][kChunks];
  const int t = threadIdx.x;
  for (int e = t; e <= Experts; e += blockDim.x) counts[e] = 0;
  if (t == 0) *total = 0;
  __syncthreads();
  int expert = 0, ordinal = 0;
  if (t < routes) {
    expert = ids[t];
    if (expert < 0 || expert >= Experts) expert = Experts;
    ordinal = atomicAdd(counts + expert, 1);
  }
  __syncthreads();
  if (t < routes && ordinal % kPack == 0) {
    const int group = atomicAdd(total, 1);
    groups[expert][ordinal / kPack] = group;
    experts[group] = expert;
    sizes[group] = min(kPack, counts[expert] - ordinal);
  }
  __syncthreads();
  if (t < routes) {
    const int group = groups[expert][ordinal / kPack];
    rows[group * kPack + ordinal % kPack] = t;
  }
}

__device__ __forceinline__ void decode(unsigned packed, half2 scale,
                                       half2* out) {
  constexpr unsigned sign = 0x80008000u, em = 0x0e000e00u;
  unsigned v[4] = {((packed << 12) & sign) | ((packed << 9) & em),
                   ((packed << 8) & sign) | ((packed << 5) & em),
                   ((packed << 4) & sign) | ((packed << 1) & em),
                   (packed & sign) | ((packed >> 3) & em)};
#pragma unroll
  for (int i = 0; i < 4; ++i)
    out[i] = __hmul2(*reinterpret_cast<half2*>(v + i), scale);
}

#define PACKED_MMA(C, A0, A1, B0, B1)                               \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

template <int Split, bool Interleaved, int H, int I, int Experts, int TopK>
__global__ void w13_kernel(const half* x, const uint32_t* weights,
                           const half* scales, const int32_t* rows,
                           const int32_t* experts, const int32_t* sizes,
                           const int32_t* total, half* out) {
  // Split within the CTA: no floating-point atomics or global partial tensor.
  __shared__ float partial[2][Split][kPack][32];
  __shared__ half projected[2][kPack][32];
  const int group_id = blockIdx.y;
  if (group_id >= *total) return;
  const int count = sizes[group_id], expert = experts[group_id];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int projection = warp / Split, split = warp % Split;
  constexpr int Groups = H / 16;
  static_assert(H % (16 * Split) == 0 && I % 32 == 0);
  const int tile = Interleaved ? blockIdx.x * 2 + projection
                               : blockIdx.x + projection * (I / 32);
  const int mma_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int col = quad * 8 + mma_row;
  const int route = mma_row < count ? rows[group_id * kPack + mma_row] : 0;
  float accum[8] = {};
  if (expert < Experts) {
    const uint32_t* w = weights + static_cast<size_t>(expert) * H * (2 * I / 8);
    const half* s = scales + static_cast<size_t>(expert) * Groups * (2 * I);
    const half* input = x + static_cast<size_t>(route / TopK) * H;
#pragma unroll 4
    for (int g = split * (Groups / Split); g < (split + 1) * (Groups / Split);
         ++g) {
      const size_t offset =
          (static_cast<size_t>(tile) * (2 * Groups) + g * 2) * 32 + col;
      const half scalar =
          __hmul(__ldg(s + (g * (2 * I / 32) + tile) * 32 + col),
                 __float2half_rn(16384.0f));
      const half2 scale = __halves2half2(scalar, scalar);
      half2 decoded[8];
      decode(__ldcs(w + offset), scale, decoded);
      decode(__ldcs(w + offset + 32), scale, decoded + 4);
      const unsigned* b = reinterpret_cast<const unsigned*>(decoded);
      uint4 lo = make_uint4(0, 0, 0, 0), hi = make_uint4(0, 0, 0, 0);
      if (mma_row < count) {
        lo = *reinterpret_cast<const uint4*>(input + g * 16);
        hi = *reinterpret_cast<const uint4*>(input + g * 16 + 8);
      }
      PACKED_MMA(accum, lo.x, lo.y, b[0], b[1]);
      PACKED_MMA(accum, lo.z, lo.w, b[2], b[3]);
      PACKED_MMA(accum, hi.x, hi.y, b[4], b[5]);
      PACKED_MMA(accum, hi.z, hi.w, b[6], b[7]);
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int r = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
    const int c = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
    partial[projection][split][r][quad * 8 + c] = accum[i];
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < 2 * kPack * 32; idx += blockDim.x) {
    const int p = idx / (kPack * 32), r = idx / 32 % kPack, c = idx % 32;
    // FP16 materialization is retained before SiLU, then again before the
    // multiplication. Split>1 changes FP32 association, not quantization.
    float value = 0;
#pragma unroll
    for (int s = 0; s < Split; ++s) value += partial[p][s][r][c];
    projected[p][r][c] = __float2half_rn(value);
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < count * 32; idx += blockDim.x) {
    const int r = idx / 32, c = idx % 32;
    const int p = Interleaved ? c / 16 : 0;
    const int pc = Interleaved ? c % 16 * 2 : c;
    const half gate = projected[p][r][pc];
    const half up = Interleaved ? projected[p][r][pc + 1] : projected[1][r][c];
    const float gf = __half2float(gate);
    const half activated = __float2half_rn(gf / (1.0f + expf(-gf)));
    out[static_cast<size_t>(rows[group_id * kPack + r]) * I + blockIdx.x * 32 +
        c] = __hmul(activated, up);
  }
}

template <int H, int I, int Experts, int TopK>
void run_shape(torch::Tensor out, torch::Tensor x, torch::Tensor w,
               torch::Tensor s, torch::Tensor ids, torch::Tensor rows,
               torch::Tensor experts, torch::Tensor sizes, torch::Tensor total,
               int64_t split, bool interleaved) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int routes = x.size(0) * TopK;
  TORCH_CHECK(x.dim() == 2 && x.size(1) == H && routes > 0 &&
              routes <= 16 * TopK);
  for (const auto& t : {out, x, w, s, ids, rows, experts, sizes, total}) {
    TORCH_CHECK(t.is_cuda() && t.device() == x.device() && t.is_contiguous());
  }
  TORCH_CHECK(x.scalar_type() == at::kHalf && s.scalar_type() == at::kHalf &&
              out.scalar_type() == at::kHalf && w.scalar_type() == at::kInt);
  for (const auto& t : {ids, rows, experts, sizes, total})
    TORCH_CHECK(t.scalar_type() == at::kInt);
  TORCH_CHECK(ids.numel() == routes && rows.numel() >= routes * kPack &&
              experts.numel() >= routes && sizes.numel() >= routes &&
              total.numel() == 1 && out.numel() == routes * I &&
              w.numel() == Experts * H * (2 * I / 8) &&
              s.numel() == Experts * (H / 16) * (2 * I));
  const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
  plan_kernel<Experts><<<1, 256, 0, stream>>>(
      ids.data_ptr<int32_t>(), rows.data_ptr<int32_t>(),
      experts.data_ptr<int32_t>(), sizes.data_ptr<int32_t>(),
      total.data_ptr<int32_t>(), routes);
#define LAUNCH(S, INTERLEAVED)                                   \
  w13_kernel<S, INTERLEAVED, H, I, Experts, TopK>                \
      <<<dim3(I / 32, routes), 64 * S, 0, stream>>>(             \
          reinterpret_cast<const half*>(x.data_ptr()),           \
          reinterpret_cast<const uint32_t*>(w.data_ptr()),       \
          reinterpret_cast<const half*>(s.data_ptr()),           \
          rows.data_ptr<int32_t>(), experts.data_ptr<int32_t>(), \
          sizes.data_ptr<int32_t>(), total.data_ptr<int32_t>(),  \
          reinterpret_cast<half*>(out.data_ptr()))
#define CASE(S)         \
  case S:               \
    if (interleaved) {  \
      LAUNCH(S, true);  \
    } else {            \
      LAUNCH(S, false); \
    }                   \
    break
  if constexpr (H == 2048) {
    TORCH_CHECK(split == 4 && !interleaved);
    LAUNCH(4, false);
  } else {
    switch (split) {
      CASE(1);
      CASE(2);
      CASE(4);
      CASE(5);
      CASE(8);
      default:
        TORCH_CHECK(false, "Unsupported split");
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#undef CASE
#undef LAUNCH
}

void run(torch::Tensor out, torch::Tensor x, torch::Tensor w, torch::Tensor s,
         torch::Tensor ids, torch::Tensor rows, torch::Tensor experts,
         torch::Tensor sizes, torch::Tensor total, int64_t split,
         bool interleaved) {
  if (x.size(1) == 2048) {
    run_shape<2048, 128, 256, 8>(out, x, w, s, ids, rows, experts, sizes, total,
                                 split, interleaved);
  } else {
    run_shape<2560, 160, 512, 10>(out, x, w, s, ids, rows, experts, sizes,
                                  total, split, interleaved);
  }
}

// All groups, including singletons, use one kernel. The earlier prototype
// launched separate repeated/singleton kernels; their overhead erased reuse.
__global__ void w2_kernel(const half* x, const uint32_t* weights,
                          const half* scales, const int32_t* rows,
                          const int32_t* experts, const int32_t* sizes,
                          const int32_t* total, half* out) {
  const int group = blockIdx.y * 4 + threadIdx.x / 32;
  if (group >= *total) return;
  const int count = sizes[group], expert = experts[group];
  const int lane = threadIdx.x % 32, quad = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0), col = quad * 8 + r;
  const int route = r < count ? rows[group * kPack + r] : 0;
  float accum[8] = {};
  if (expert < kExperts) {
    const uint32_t* w = weights + static_cast<size_t>(expert) * 160 * 320;
    const half* s = scales + static_cast<size_t>(expert) * 10 * 2560;
    const half* input = x + static_cast<size_t>(route) * 160;
#pragma unroll
    for (int g = 0; g < 10; ++g) {
      const int offset = (blockIdx.x * 20 + g * 2) * 32 + col;
      const half scalar = __hmul(__ldg(s + (g * 80 + blockIdx.x) * 32 + col),
                                 __float2half_rn(16384.0f));
      const half2 scale = __halves2half2(scalar, scalar);
      half2 decoded[8];
      decode(__ldcs(w + offset), scale, decoded);
      decode(__ldcs(w + offset + 32), scale, decoded + 4);
      const unsigned* b = reinterpret_cast<const unsigned*>(decoded);
      uint4 lo = make_uint4(0, 0, 0, 0), hi = make_uint4(0, 0, 0, 0);
      if (r < count) {
        lo = *reinterpret_cast<const uint4*>(input + g * 16);
        hi = *reinterpret_cast<const uint4*>(input + g * 16 + 8);
      }
      PACKED_MMA(accum, lo.x, lo.y, b[0], b[1]);
      PACKED_MMA(accum, lo.z, lo.w, b[2], b[3]);
      PACKED_MMA(accum, hi.x, hi.y, b[4], b[5]);
      PACKED_MMA(accum, hi.z, hi.w, b[6], b[7]);
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
    const int c = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
    if (row < count) {
      const int dst = rows[group * kPack + row];
      out[static_cast<size_t>(dst) * 2560 + blockIdx.x * 32 + quad * 8 + c] =
          __float2half_rn(accum[i]);
    }
  }
}

__global__ void reduce_kernel(const half* routed, const float* weights,
                              half* out) {
  const int token = blockIdx.y, col = blockIdx.x * 256 + threadIdx.x;
  float result = 0;
#pragma unroll
  for (int slot = 0; slot < 10; ++slot)
    result = fmaf(__half2float(routed[(token * 10 + slot) * 2560 + col]),
                  weights[token * 10 + slot], result);
  out[token * 2560 + col] = __float2half_rn(result);
}

// Each CTA owns 32 output columns for the entire token batch. A warp reuses
// one expert's weights across up to eight routed rows, and loops over actual
// groups rather than token slots. Keep the FP16 W2 boundary in CTA memory;
// after one barrier, reduce each token in the original top-k order. No global
// scatter tensor, floating-point atomics, or inter-CTA synchronization.
template <int H, int I, int Experts, int TopK>
__global__ __launch_bounds__(1024) void w2_batch_reduce_kernel(
    const half* x, const uint32_t* weights, const half* scales,
    const float* topk, const int32_t* rows, const int32_t* experts,
    const int32_t* sizes, const int32_t* total, half* out, int tokens) {
  static_assert(I % 16 == 0 && H % 32 == 0);
  __shared__ half values[16 * TopK][32];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int quad = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int col = quad * 8 + r, tile = blockIdx.x;
  const int groups = *total;
  for (int group = warp; group < groups; group += 32) {
    const int count = sizes[group], expert = experts[group];
    const int route = r < count ? rows[group * kPack + r] : 0;
    float accum[8] = {};
    if (expert < Experts) {
      const uint32_t* w = weights + static_cast<size_t>(expert) * I * (H / 8);
      const half* s = scales + static_cast<size_t>(expert) * (I / 16) * H;
      const half* input = x + static_cast<size_t>(route) * I;
#pragma unroll
      for (int g = 0; g < I / 16; ++g) {
        const int offset = (tile * (I / 8) + g * 2) * 32 + col;
        const half scalar = __hmul(__ldg(s + (g * (H / 32) + tile) * 32 + col),
                                   __float2half_rn(16384.0f));
        const half2 scale = __halves2half2(scalar, scalar);
        half2 decoded[8];
        decode(__ldcs(w + offset), scale, decoded);
        decode(__ldcs(w + offset + 32), scale, decoded + 4);
        const unsigned* b = reinterpret_cast<const unsigned*>(decoded);
        uint4 lo = make_uint4(0, 0, 0, 0), hi = lo;
        if (r < count) {
          lo = *reinterpret_cast<const uint4*>(input + g * 16);
          hi = *reinterpret_cast<const uint4*>(input + g * 16 + 8);
        }
        PACKED_MMA(accum, lo.x, lo.y, b[0], b[1]);
        PACKED_MMA(accum, lo.z, lo.w, b[2], b[3]);
        PACKED_MMA(accum, hi.x, hi.y, b[4], b[5]);
        PACKED_MMA(accum, hi.z, hi.w, b[6], b[7]);
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int c = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      if (row < count) {
        values[rows[group * kPack + row]][quad * 8 + c] =
            __float2half_rn(accum[i]);
      }
    }
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < tokens * 32; idx += blockDim.x) {
    const int token = idx / 32, c = idx % 32;
    float weighted = 0.0f;
#pragma unroll
    for (int slot = 0; slot < TopK; ++slot) {
      weighted = fmaf(__half2float(values[token * TopK + slot][c]),
                      __ldg(topk + token * TopK + slot), weighted);
    }
    out[token * H + tile * 32 + c] = __float2half_rn(weighted);
  }
}

void w2_dispatch(torch::Tensor out, torch::Tensor routed, torch::Tensor x,
                 torch::Tensor w, torch::Tensor s, torch::Tensor topk,
                 torch::Tensor rows, torch::Tensor experts, torch::Tensor sizes,
                 torch::Tensor total, bool batch_reduce) {
  const c10::cuda::CUDAGuard guard(x.device());
  const bool qwen4 = batch_reduce && x.size(1) == 128;
  const int hidden = qwen4 ? 2048 : 2560;
  const int intermediate = qwen4 ? 128 : 160;
  const int num_experts = qwen4 ? 256 : 512;
  const int top_k = qwen4 ? 8 : 10;
  TORCH_CHECK(x.dim() == 2 && x.size(1) == intermediate &&
              x.size(0) % top_k == 0);
  const int routes = x.size(0), tokens = routes / top_k;
  TORCH_CHECK(tokens >= 1 && tokens <= 16);
  for (const auto& t :
       {out, routed, x, w, s, topk, rows, experts, sizes, total})
    TORCH_CHECK(t.is_cuda() && t.device() == x.device() && t.is_contiguous());
  for (const auto& t : {out, routed, x, s})
    TORCH_CHECK(t.scalar_type() == at::kHalf);
  for (const auto& t : {w, rows, experts, sizes, total})
    TORCH_CHECK(t.scalar_type() == at::kInt);
  TORCH_CHECK(topk.scalar_type() == at::kFloat && topk.numel() == routes &&
              out.numel() == tokens * hidden &&
              routed.numel() == routes * hidden && rows.numel() >= routes * 8 &&
              experts.numel() >= routes && sizes.numel() >= routes &&
              total.numel() == 1 &&
              w.numel() == num_experts * intermediate * (hidden / 8) &&
              s.numel() == num_experts * (intermediate / 16) * hidden);
  const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
  if (batch_reduce) {
    TORCH_CHECK(qwen4 || tokens == 5 || tokens == 8 || tokens == 16,
                "Grouped batch reduction is screened for M5/M8/M16 only");
#define LAUNCH_BATCH_REDUCE(H, I, E, K)                                    \
  w2_batch_reduce_kernel<H, I, E, K><<<H / 32, 1024, 0, stream>>>(         \
      reinterpret_cast<const half*>(x.data_ptr()),                         \
      reinterpret_cast<const uint32_t*>(w.data_ptr()),                     \
      reinterpret_cast<const half*>(s.data_ptr()), topk.data_ptr<float>(), \
      rows.data_ptr<int32_t>(), experts.data_ptr<int32_t>(),               \
      sizes.data_ptr<int32_t>(), total.data_ptr<int32_t>(),                \
      reinterpret_cast<half*>(out.data_ptr()), tokens)
    if (qwen4) {
      LAUNCH_BATCH_REDUCE(2048, 128, 256, 8);
    } else {
      LAUNCH_BATCH_REDUCE(2560, 160, 512, 10);
    }
#undef LAUNCH_BATCH_REDUCE
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  w2_kernel<<<dim3(80, (routes + 3) / 4), 128, 0, stream>>>(
      reinterpret_cast<const half*>(x.data_ptr()),
      reinterpret_cast<const uint32_t*>(w.data_ptr()),
      reinterpret_cast<const half*>(s.data_ptr()), rows.data_ptr<int32_t>(),
      experts.data_ptr<int32_t>(), sizes.data_ptr<int32_t>(),
      total.data_ptr<int32_t>(), reinterpret_cast<half*>(routed.data_ptr()));
  reduce_kernel<<<dim3(10, tokens), 256, 0, stream>>>(
      reinterpret_cast<const half*>(routed.data_ptr()), topk.data_ptr<float>(),
      reinterpret_cast<half*>(out.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void w2(torch::Tensor out, torch::Tensor routed, torch::Tensor x,
        torch::Tensor w, torch::Tensor s, torch::Tensor topk,
        torch::Tensor rows, torch::Tensor experts, torch::Tensor sizes,
        torch::Tensor total) {
  w2_dispatch(out, routed, x, w, s, topk, rows, experts, sizes, total, false);
}

void w2_batch_reduce(torch::Tensor out, torch::Tensor routed, torch::Tensor x,
                     torch::Tensor w, torch::Tensor s, torch::Tensor topk,
                     torch::Tensor rows, torch::Tensor experts,
                     torch::Tensor sizes, torch::Tensor total) {
  w2_dispatch(out, routed, x, w, s, topk, rows, experts, sizes, total, true);
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(_C, m) {
  m.def(
      "nvfp4_grouped_w13_sm70_out(Tensor(a!) out, Tensor x, Tensor w, Tensor "
      "s, Tensor ids, "
      "Tensor(b!) rows, Tensor(c!) experts, Tensor(d!) sizes, Tensor(e!) "
      "total, "
      "int split, bool interleaved) -> ()");
  m.def(
      "nvfp4_grouped_w2_sm70_out(Tensor(a!) out, Tensor(b!) routed, Tensor x, "
      "Tensor w, Tensor s, "
      "Tensor topk, Tensor rows, Tensor experts, Tensor sizes, Tensor total) "
      "-> ()");
  m.def(
      "nvfp4_grouped_w2_batch_reduce_sm70_out(Tensor(a!) out, Tensor routed, "
      "Tensor x, Tensor w, Tensor s, Tensor topk, Tensor rows, Tensor experts, "
      "Tensor sizes, Tensor total) -> ()");
}
TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("nvfp4_grouped_w13_sm70_out", &run);
  m.impl("nvfp4_grouped_w2_sm70_out", &w2);
  m.impl("nvfp4_grouped_w2_batch_reduce_sm70_out", &w2_batch_reduce);
}
