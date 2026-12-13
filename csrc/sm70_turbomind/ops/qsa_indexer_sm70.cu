// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Reuse each compressed key across a single request's speculative queries.
#include <algorithm>
#include <cstdint>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <torch/library.h>
#include <torch/types.h>
#include <pybind11/pybind11.h>

namespace {
#define QSA_MMA(C, A0, A1, B0, B1)                                  \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

template <typename Position>
__global__ void mqa_multiquery(const half* q, const half* cache,
                               const int* table, const int* requests,
                               const Position* positions, const int* lengths,
                               float* scores, int* visible, int m, int columns,
                               int pages, int page_size, int table_width,
                               int sq0, int sq1, int sq2, int sc0, int sc1,
                               int sc3, int st1, float divisor, int compress) {
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int quad = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int column_base = blockIdx.x * 32 + warp * 8;
  const int col = column_base + r;
  int end = 0;
  for (int row = 0; row < m; ++row) {
    const long long prefix = positions[row] + 1;
    const long long length = requests[row] == 0 ? lengths[0] : 0;
    const long long causal = prefix < length ? prefix : length;
    // Triton's signed integer division truncates toward zero, including
    // negative padded positions. Keep its visible-length metadata unchanged.
    const int n = causal / compress;
    end = max(end, min(n, columns));
    if (blockIdx.x == 0 && threadIdx.x == row) visible[row] = n;
  }
  if (blockIdx.x * 32 >= end) return;
  int page = col < end && col / page_size < table_width
                 ? table[(col / page_size) * st1]
                 : -1;
  const bool key_valid = col < end && page >= 0 && page < pages;
  const int qhead = quad * 8 + r, qrow = qhead / 4;
  float acc[8] = {};
#pragma unroll
  for (int g = 0; g < 8; ++g) {
    // General strides include transposed paged storage and sliced Q views.
    uint4 a = {}, b = {}, lo = {}, hi = {};
    half* av = reinterpret_cast<half*>(&a);
    half* bv = reinterpret_cast<half*>(&b);
    half* lv = reinterpret_cast<half*>(&lo);
    half* hv = reinterpret_cast<half*>(&hi);
    if (sc3 == 1 && sq2 == 1 && sc0 % 8 == 0 && sc1 % 8 == 0 && sq0 % 8 == 0 &&
        sq1 % 8 == 0 &&
        (reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(cache)) %
                16 ==
            0) {
      if (key_valid) {
        const half* k = cache + static_cast<int64_t>(page) * sc0 +
                        (col % page_size) * sc1 + g * 16;
        a = *reinterpret_cast<const uint4*>(k);
        b = *reinterpret_cast<const uint4*>(k + 8);
      }
      if (qrow < m) {
        const half* query = q + qrow * sq0 + (qhead % 4) * sq1 + g * 16;
        lo = *reinterpret_cast<const uint4*>(query);
        hi = *reinterpret_cast<const uint4*>(query + 8);
      }
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (key_valid) {
          const half* k = cache + static_cast<int64_t>(page) * sc0 +
                          (col % page_size) * sc1;
          av[j] = k[(g * 16 + j) * sc3];
          bv[j] = k[(g * 16 + 8 + j) * sc3];
        }
        if (qrow < m) {
          const half* query = q + qrow * sq0 + (qhead % 4) * sq1;
          lv[j] = query[(g * 16 + j) * sq2];
          hv[j] = query[(g * 16 + 8 + j) * sq2];
        }
      }
    }
    QSA_MMA(acc, a.x, a.y, lo.x, lo.y);
    QSA_MMA(acc, a.z, a.w, lo.z, lo.w);
    QSA_MMA(acc, b.x, b.y, hi.x, hi.y);
    QSA_MMA(acc, b.z, b.w, hi.z, hi.w);
  }
#pragma unroll
  for (int p = 0; p < 2; ++p) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int i = p * 4 + k * 2;
      const float h0 = fmaxf(acc[i], 0.f), h1 = fmaxf(acc[i + 1], 0.f);
      const float h2 = __shfl_xor_sync(0xffffffff, h0, 2);
      const float h3 = __shfl_xor_sync(0xffffffff, h1, 2);
      const float sum = __fadd_rn(__fadd_rn(__fadd_rn(h0, h1), h2), h3);
      const int row = quad * 2 + p;
      const int column =
          column_base + k * 2 + ((lane & 16) ? 4 : 0) + (lane & 1);
      // Keys for this output row reside in the lane with r==key-column.
      const int key_lane = (lane & ~3) | (k * 2 + (lane & 1));
      const bool valid =
          __shfl_sync(0xffffffff, static_cast<int>(key_valid), key_lane);
      if ((lane & 2) == 0 && row < m && requests[row] == 0 &&
          column < columns && column < (positions[row] + 1) / compress &&
          column < lengths[0] / compress) {
        scores[row * columns + column] = valid ? sum / divisor : -CUDART_INF_F;
      }
    }
  }
}

// INT8 index rows are [128 x int8 code][FP32 scale at byte 128], 4 B aligned.
// Restore eight codes as FP16(code * scale), the same rounding as the
// reference dequantization, so the HMMA consumes the reference FP16 keys.
__device__ __forceinline__ uint4 load_key8(const half* row, int offset) {
  return __ldg(reinterpret_cast<const uint4*>(row + offset));
}

__device__ __forceinline__ uint4 load_key8(const int8_t* row, int offset) {
  const auto* words = reinterpret_cast<const uint32_t*>(row) + offset / 4;
  const uint32_t w[2] = {__ldg(words), __ldg(words + 1)};
  const float scale = __ldg(reinterpret_cast<const float*>(row + 128));
  uint4 out;
  half* h = reinterpret_cast<half*>(&out);
#pragma unroll
  for (int i = 0; i < 8; ++i)
    h[i] = __float2half_rn(__fmul_rn(
        static_cast<float>(static_cast<int8_t>(w[i / 4] >> (8 * (i % 4)))),
        scale));
  return out;
}

// Request-major scoring adapted from the 1Cat SM70 indexer. The existing
// query-start offsets are already pointer-stable graph inputs.
template <typename Position, typename Cache>
__global__ void mqa_batched_decode(
    const half* __restrict__ q, const Cache* __restrict__ cache,
    const int* __restrict__ table, const int* __restrict__ starts,
    const Position* __restrict__ positions, const int* __restrict__ lengths,
    float* __restrict__ scores, int* __restrict__ visible, int rows,
    int columns, int pages, int page_size, int table_width, int sq0, int sq1,
    int sc0, int sc1, int st0, int st1, float divisor, int compress) {
  const int req = blockIdx.y, first = starts[req], last = starts[req + 1];
  // The direct Torch operator takes caller-owned device offsets.
  if (first < 0 || last < first || last > rows || last - first > 8) return;
  const int count = last - first;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int quad = (lane >> 2) & 3, r = (lane & 3) + ((lane & 16) ? 4 : 0);
  // M <= 64, so one 128-thread block covers all trailing padding.
  const int padding_row = last + threadIdx.x;
  if (req + 1 == gridDim.y && blockIdx.x == 0 && padding_row < rows)
    visible[padding_row] = 0;
  if (!count) return;
  __shared__ int limits[8], end;
  __shared__ __align__(16) half s_q[32][136];
  __shared__ __align__(16) half s_k[4][8][136];
  if (warp == 0) {
    int n = 0;
    if (lane < count) {
      const int64_t prefix = static_cast<int64_t>(positions[first + lane]) + 1;
      const int64_t length = lengths[req];
      n = (prefix < length ? prefix : length) / compress;
      limits[lane] = n;
      if (blockIdx.x == 0) visible[first + lane] = n;
    }
    n = max(0, min(n, columns));
#pragma unroll
    for (int delta = 4; delta > 0; delta >>= 1)
      n = max(n, __shfl_xor_sync(0xffffffff, n, delta));
    if (lane == 0) end = n;
  }
  for (int idx = threadIdx.x; idx < count * 64; idx += 128) {
    const int qhead = idx >> 4, offset = (idx & 15) * 8;
    const half* query = q + (first + qhead / 4) * sq0 + (qhead % 4) * sq1;
    *reinterpret_cast<uint4*>(&s_q[qhead][offset]) =
        __ldg(reinterpret_cast<const uint4*>(query + offset));
  }
  __syncthreads();
  if (blockIdx.x * 32 >= end) return;

  table += static_cast<int64_t>(req) * st0;
  const int key_sub = lane >> 2, vec_sub = lane & 3;
  const int64_t table_columns = static_cast<int64_t>(table_width) * page_size;
  const int readable = table_columns < end ? table_columns : end;
  auto page_at = [&](int col) {
    return col < readable ? __ldg(table + (col / page_size) * st1) : -1;
  };
  auto load_keys = [&](int tile, uint4(&key)[4]) {
    const int col = tile * 32 + warp * 8 + key_sub;
    const int page = page_at(col);
    const Cache* src =
        page >= 0 && page < pages
            ? cache + static_cast<int64_t>(page) * sc0 + (col % page_size) * sc1
            : nullptr;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      key[i] =
          src ? load_key8(src, (i * 4 + vec_sub) * 8) : make_uint4(0, 0, 0, 0);
  };

  const int qhead = quad * 8 + r;
  uint4 key[4];
  load_keys(blockIdx.x, key);
  for (int tile = blockIdx.x; tile * 32 < end; tile += gridDim.x) {
    const int column_base = tile * 32 + warp * 8;
    const int page = page_at(column_base + r);
    const bool valid_page = page >= 0 && page < pages;
    const int next = tile + gridDim.x;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      *reinterpret_cast<uint4*>(&s_k[warp][key_sub][(i * 4 + vec_sub) * 8]) =
          key[i];
    __syncwarp();
    if (next * 32 < end) load_keys(next, key);

    float acc[8] = {};
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      const int offset = g * 16;
      const auto* k = reinterpret_cast<const uint4*>(&s_k[warp][r][offset]);
      const uint4 a = k[0], b = k[1];
      uint4 lo = {}, hi = {};
      if (qhead / 4 < count) {
        const auto* query = reinterpret_cast<const uint4*>(&s_q[qhead][offset]);
        lo = query[0];
        hi = query[1];
      }
      QSA_MMA(acc, a.x, a.y, lo.x, lo.y);
      QSA_MMA(acc, a.z, a.w, lo.z, lo.w);
      QSA_MMA(acc, b.x, b.y, hi.x, hi.y);
      QSA_MMA(acc, b.z, b.w, hi.z, hi.w);
    }
#pragma unroll
    for (int p = 0; p < 2; ++p) {
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int i = p * 4 + k * 2;
        const float h0 = fmaxf(acc[i], 0.f), h1 = fmaxf(acc[i + 1], 0.f);
        const float h2 = __shfl_xor_sync(0xffffffff, h0, 2);
        const float h3 = __shfl_xor_sync(0xffffffff, h1, 2);
        const float sum = __fadd_rn(__fadd_rn(__fadd_rn(h0, h1), h2), h3);
        const int local = quad * 2 + p;
        const int col =
            column_base + k * 2 + ((lane & 16) ? 4 : 0) + (lane & 1);
        const int key_lane = (lane & ~3) | (k * 2 + (lane & 1));
        const bool valid = __shfl_sync(0xffffffff, int(valid_page), key_lane);
        if ((lane & 2) == 0 && local < count &&
            col < min(limits[local], columns))
          scores[static_cast<int64_t>(first + local) * columns + col] =
              valid ? sum / divisor : -CUDART_INF_F;
      }
    }
    __syncwarp();
  }
}

#undef QSA_MMA

void mqa_out(torch::Tensor scores, torch::Tensor visible, torch::Tensor q,
             torch::Tensor cache, torch::Tensor table, torch::Tensor requests,
             torch::Tensor positions, torch::Tensor lengths, double divisor,
             int64_t compress) {
  const c10::cuda::CUDAGuard guard(q.device());
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kHalf && q.dim() == 3 &&
                  q.size(0) > 0 && q.size(0) <= 8 && q.size(1) == 4 &&
                  q.size(2) == 128 && table.dim() == 2 && table.size(0) == 1,
              "Shared-key MQA requires FP16 M1..8/H4/D128 and one request");
  const int m = q.size(0), columns = scores.size(1);
  TORCH_CHECK(cache.dim() == 4 && cache.size(2) == 1 && cache.size(3) == 128 &&
                  cache.scalar_type() == at::kHalf &&
                  scores.scalar_type() == at::kFloat &&
                  scores.is_contiguous() && scores.size(0) == m &&
                  divisor > 0 && compress > 0,
              "Invalid MQA cache, scores, or scale");
  for (const auto& t : {table, requests, lengths, visible})
    TORCH_CHECK(t.device() == q.device() && t.scalar_type() == at::kInt,
                "MQA metadata must use same-device int32");
  TORCH_CHECK(scores.device() == q.device() && cache.device() == q.device() &&
                  requests.numel() >= m && positions.numel() >= m &&
                  visible.numel() >= m && lengths.numel() >= 1,
              "MQA tensor extent mismatch");
  TORCH_CHECK(positions.device() == q.device() && positions.is_contiguous() &&
                  (positions.scalar_type() == at::kLong ||
                   positions.scalar_type() == at::kInt),
              "Positions must use contiguous same-device int32/int64");
  TORCH_CHECK(requests.is_contiguous() && lengths.is_contiguous() &&
                  visible.is_contiguous(),
              "MQA row metadata must be contiguous");
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0, "SM70 required");
  if (!columns) return;
  if (positions.scalar_type() == at::kLong) {
    mqa_multiquery<int64_t>
        <<<(columns + 31) / 32, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const half*>(q.data_ptr()),
            reinterpret_cast<const half*>(cache.data_ptr()),
            table.data_ptr<int>(), requests.data_ptr<int>(),
            positions.data_ptr<int64_t>(), lengths.data_ptr<int>(),
            scores.data_ptr<float>(), visible.data_ptr<int>(), m, columns,
            cache.size(0), cache.size(1), table.size(1), q.stride(0),
            q.stride(1), q.stride(2), cache.stride(0), cache.stride(1),
            cache.stride(3), table.stride(1), divisor, compress);
  } else {
    mqa_multiquery<int32_t>
        <<<(columns + 31) / 32, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const half*>(q.data_ptr()),
            reinterpret_cast<const half*>(cache.data_ptr()),
            table.data_ptr<int>(), requests.data_ptr<int>(),
            positions.data_ptr<int>(), lengths.data_ptr<int>(),
            scores.data_ptr<float>(), visible.data_ptr<int>(), m, columns,
            cache.size(0), cache.size(1), table.size(1), q.stride(0),
            q.stride(1), q.stride(2), cache.stride(0), cache.stride(1),
            cache.stride(3), table.stride(1), divisor, compress);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template <typename Position, typename Cache>
void launch_batched_decode(torch::Tensor scores, torch::Tensor visible,
                           torch::Tensor q, torch::Tensor cache,
                           torch::Tensor table, torch::Tensor starts,
                           torch::Tensor positions, torch::Tensor lengths,
                           double divisor, int64_t compress) {
  const int nreq = table.size(0), columns = scores.size(1);
  const dim3 grid(std::min((columns + 31) / 32, std::max(16, 400 / nreq)),
                  nreq);
  mqa_batched_decode<Position, Cache>
      <<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const half*>(q.data_ptr()),
          reinterpret_cast<const Cache*>(cache.data_ptr()),
          table.data_ptr<int>(), starts.data_ptr<int>(),
          positions.data_ptr<Position>(), lengths.data_ptr<int>(),
          scores.data_ptr<float>(), visible.data_ptr<int>(), q.size(0), columns,
          cache.size(0), cache.size(1), table.size(1), q.stride(0), q.stride(1),
          cache.stride(0), cache.stride(1), table.stride(0), table.stride(1),
          divisor, compress);
}

void mqa_batched_decode_out(torch::Tensor scores, torch::Tensor visible,
                            torch::Tensor q, torch::Tensor cache,
                            torch::Tensor table, torch::Tensor starts,
                            torch::Tensor positions, torch::Tensor lengths,
                            double divisor, int64_t compress) {
  const c10::cuda::CUDAGuard guard(q.device());
  const int rows = q.size(0), nreq = table.size(0);
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kHalf && q.dim() == 3 &&
                  rows <= 64 && q.size(1) == 4 && q.size(2) == 128 &&
                  table.dim() == 2 && nreq >= 2 && nreq <= 32,
              "Batched MQA requires FP16 M<=64/H4/D128 and 2..32 requests");
  // FP16 keys need 16 B vectors; INT8 rows (D=128 plus a trailing FP32
  // scale, 132 B) are read as 4 B words.
  const bool int8 = cache.scalar_type() == at::kChar;
  const int key_align = int8 ? 4 : 8, ptr_align = int8 ? 4 : 16;
  TORCH_CHECK(
      cache.dim() == 4 && cache.size(2) == 1 &&
          cache.size(3) == (int8 ? 132 : 128) &&
          (int8 || cache.scalar_type() == at::kHalf) && q.stride(2) == 1 &&
          cache.stride(3) == 1 && q.stride(0) % 8 == 0 &&
          q.stride(1) % 8 == 0 && cache.stride(0) % key_align == 0 &&
          cache.stride(1) % key_align == 0 &&
          reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(cache.data_ptr()) % ptr_align == 0,
      "Batched MQA requires an aligned query and FP16 or INT8 cache");
  for (const auto& t : {starts, lengths, visible})
    TORCH_CHECK(t.device() == q.device() && t.scalar_type() == at::kInt &&
                    t.is_contiguous(),
                "Batched MQA metadata must be contiguous same-device int32");
  TORCH_CHECK(starts.numel() == nreq + 1 && lengths.numel() >= nreq &&
                  positions.numel() >= rows && visible.numel() >= rows &&
                  scores.dim() == 2 && scores.size(0) == rows &&
                  scores.scalar_type() == at::kFloat &&
                  scores.is_contiguous() && table.scalar_type() == at::kInt &&
                  divisor > 0 && compress > 0,
              "Invalid batched MQA extent or scale");
  TORCH_CHECK(table.device() == q.device() && cache.device() == q.device() &&
                  scores.device() == q.device() &&
                  positions.device() == q.device() &&
                  positions.is_contiguous() &&
                  (positions.scalar_type() == at::kLong ||
                   positions.scalar_type() == at::kInt),
              "Invalid batched MQA device or positions");
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0, "SM70 required");
  if (!scores.size(1)) return;
  const bool wide = positions.scalar_type() == at::kLong;
  auto* launch = int8 ? (wide ? &launch_batched_decode<int64_t, int8_t>
                              : &launch_batched_decode<int32_t, int8_t>)
                      : (wide ? &launch_batched_decode<int64_t, half>
                              : &launch_batched_decode<int32_t, half>);
  launch(scores, visible, q, cache, table, starts, positions, lengths, divisor,
         compress);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// --- NVFP4 KV port (P1.2a): FP8 indexer key gather, from 1cat v161 ---
__global__ __launch_bounds__(128, 4) void gather_fp8_indexer_keys_sm70_kernel(
    const uint8_t* __restrict__ k_cache,     // [num_pages, page_size, 1, 128]
    const int32_t* __restrict__ page_table,  // [page_table_width]
    half* __restrict__ keys_out,             // [columns, 128]
    uint8_t* __restrict__ valid_out,         // [columns]
    int64_t sb_page, int64_t sb_tok, int num_pages, int page_size,
    int page_table_width, int columns, float k_scale_x256) {
  const int col = blockIdx.x * 8 + (threadIdx.x >> 4);
  const int sub16 = threadIdx.x & 15;
  if (col >= columns) return;

  const int lpage = col / page_size;
  const int poff = col % page_size;
  int ppage = -1;
  if (lpage < page_table_width) {
    ppage = __ldg(page_table + lpage);
  }
  const bool ok = (ppage >= 0 && ppage < num_pages);
  if (sub16 == 0) {
    valid_out[col] = ok ? uint8_t{1} : uint8_t{0};
  }
  uint4 out_u4 = make_uint4(0, 0, 0, 0);
  if (ok) {
    const uint64_t raw8 = __ldg(reinterpret_cast<const uint64_t*>(
        k_cache + static_cast<int64_t>(ppage) * sb_page +
        static_cast<int64_t>(poff) * sb_tok + sub16 * 8));
    half* h = reinterpret_cast<half*>(&out_u4);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t c = (raw8 >> (j * 8)) & 0xffu;
      const uint32_t mag = c & 0x7fu;
      const uint16_t hbits =
          (mag == 0x7fu)
              ? uint16_t{0}
              : static_cast<uint16_t>(((c & 0x80u) << 8) | (mag << 7));
      h[j] =
          __float2half_rn(__half2float(__ushort_as_half(hbits)) * k_scale_x256);
    }
  }
  *reinterpret_cast<uint4*>(keys_out + static_cast<int64_t>(col) * 128 +
                            sub16 * 8) = out_u4;
}

void gather_fp8_indexer_keys_sm70_out(torch::Tensor k_cache,
                                      torch::Tensor page_table_row,
                                      torch::Tensor keys_fp16_out,
                                      torch::Tensor valid_out, double k_scale) {
  const c10::cuda::CUDAGuard guard(k_cache.device());
  const int columns = static_cast<int>(keys_fp16_out.size(0));
  if (columns <= 0) return;
  TORCH_CHECK(k_cache.is_cuda() && k_cache.dim() == 4 &&
              k_cache.size(3) == 128);
  TORCH_CHECK(keys_fp16_out.dtype() == torch::kHalf &&
              keys_fp16_out.is_contiguous() && keys_fp16_out.size(1) == 128);
  TORCH_CHECK(valid_out.dtype() == torch::kUInt8 && valid_out.is_contiguous());
  const float k_scale_x256 = static_cast<float>(k_scale * 256.0);
  const int grid = (columns + 7) / 8;
  gather_fp8_indexer_keys_sm70_kernel<<<grid, 128, 0,
                                        at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint8_t*>(k_cache.data_ptr()),
      page_table_row.data_ptr<int32_t>(),
      reinterpret_cast<half*>(keys_fp16_out.data_ptr<at::Half>()),
      valid_out.data_ptr<uint8_t>(), k_cache.stride(0), k_cache.stride(1),
      static_cast<int>(k_cache.size(0)), static_cast<int>(k_cache.size(1)),
      static_cast<int>(page_table_row.size(0)), columns, k_scale_x256);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace
TORCH_LIBRARY(vllm_sm70_qsa_indexer, m) {
  m.def(
      "run(Tensor(a!) scores, Tensor(b!) visible, Tensor q, Tensor cache, "
      "Tensor table, Tensor requests, Tensor positions, Tensor lengths, "
      "float divisor, int compress) -> ()");
  m.impl("run", torch::kCUDA, &mqa_out);
  m.def(
      "run_batched_decode(Tensor(a!) scores, Tensor(b!) visible, Tensor q, "
      "Tensor cache, Tensor table, Tensor starts, Tensor positions, "
      "Tensor lengths, float divisor, int compress) -> ()");
  m.impl("run_batched_decode", torch::kCUDA, &mqa_batched_decode_out);
  m.def(
      "gather_fp8_indexer_keys_sm70(Tensor k_cache, Tensor page_table_row, "
      "Tensor(a!) keys_fp16_out, Tensor(b!) valid_out, float k_scale) -> ()");
  m.impl("gather_fp8_indexer_keys_sm70", torch::kCUDA,
         &gather_fp8_indexer_keys_sm70_out);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
