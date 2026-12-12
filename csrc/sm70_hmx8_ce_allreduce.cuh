#pragma once

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace vllm {
namespace sm70_hmx8_ce {

#define HMX8_CUDACHECK(cmd)                                         \
  do {                                                              \
    cudaError_t e = cmd;                                            \
    if (e != cudaSuccess) {                                         \
      printf("HMX8-CE CUDA error %s:%d '%s'\n", __FILE__, __LINE__, \
             cudaGetErrorString(e));                                \
      std::abort();                                                 \
    }                                                               \
  } while (0)

constexpr int kBlockElems = 64;
constexpr int kWarpsPerCta = 8;
constexpr int kThreadsPerCta = kWarpsPerCta * 32;  // 256
constexpr int kMaxGridBlocks = 320;  // 4 CTAs/SM on GV100 (80 SMs)

// Process prefill payloads in 20-MiB FP16 chunks (10,485,760 elements = 4096 x
// 2560). Fits a full half-batch (M=4096, H=2560) in 1 chunk (4 barriers instead
// of 8) and a full 8192-token chunk (40 MiB) in 2 exact chunks (~36.1 MiB/GPU
// workspace).
constexpr size_t kMaxChunkBlocks = 163840;                       // 20 MiB FP16
constexpr size_t kMaxHalfBlocks = (kMaxChunkBlocks + 1) / 2;     // 81920
constexpr size_t kMaxQuarterBlocks = (kMaxChunkBlocks + 3) / 4;  // 40960

constexpr size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

// Packet layout for N blocks (N * 64 FP16 elements):
//   [0 .. N*64 - 1]           : int8_t q[N * 64]   (64B aligned)
//   [N*64 .. N*64 + N*2 - 1]  : half   scales[N]   (64B aligned)
// Total contiguous DMA bytes = align256(N * 66) -> 1.939x wire compression.
//
// With 6 bits per element (H-MX6, VLLM_SM70_HMX8_CE_BITS=6) q takes 48 bytes
// per block, four element pairs fill three 16-bit words: 50 bytes per block,
// 2.56x. The buffers below are sized for 8 bits and hold either.
constexpr size_t packet_q_bytes(int bits) { return bits == 6 ? 48u : 64u; }

constexpr size_t packet_bytes(size_t num_blocks, int bits = 8) {
  return num_blocks == 0 ? 0
                         : align256(num_blocks * (packet_q_bytes(bits) + 2u));
}

// Bits per element of the packets of this process: 8, or 6.
inline int packet_bits() {
  static const int bits = [] {
    const char* env = std::getenv("VLLM_SM70_HMX8_CE_BITS");
    return (env != nullptr && std::atoi(env) == 6) ? 6 : 8;
  }();
  return bits;
}

constexpr size_t kMaxHalfPacketBytes = packet_bytes(kMaxHalfBlocks);
constexpr size_t kMaxQuarterPacketBytes = packet_bytes(kMaxQuarterBlocks);

enum StageIdx : int {
  kStageRsPix = 0,
  kStageRsPxb = 1,
  kStageAgPxb = 2,
  kStageAgPix = 3,
  kNumStages = 4,
};

constexpr int kNumEpochs = 2;
constexpr size_t kFlagsBytes =
    align256(kNumEpochs * kNumStages * sizeof(uint32_t));

// Fixed IPC workspace layout per GPU (~36.1 MiB total):
constexpr size_t kOffsetFlags = 0;
constexpr size_t kOffsetSendBuf = kOffsetFlags + kFlagsBytes;
constexpr size_t kOffsetRsPixRecv = kOffsetSendBuf + kMaxHalfPacketBytes;
constexpr size_t kOffsetRsPxbRecv =
    kOffsetRsPixRecv + kNumEpochs * kMaxHalfPacketBytes;
constexpr size_t kOffsetAgPxbRecv =
    kOffsetRsPxbRecv + kNumEpochs * kMaxQuarterPacketBytes;
constexpr size_t kOffsetAgPixRecv =
    kOffsetAgPxbRecv + kNumEpochs * kMaxQuarterPacketBytes;
constexpr size_t kWorkspaceTotalBytes =
    kOffsetAgPixRecv + kNumEpochs * (2 * kMaxQuarterPacketBytes);

// Runtime loader for CUDA Driver Stream Memory Ops (0-SM front-end sync).
// Uses dlopen("libcuda.so.1") so sidecar builds never require linking -lcuda.
struct StreamMemOps {
  using Wait32Fn = CUresult (*)(CUstream, CUdeviceptr, cuuint32_t,
                                unsigned int);
  using Write32Fn = CUresult (*)(CUstream, CUdeviceptr, cuuint32_t,
                                 unsigned int);
  using GetAttrFn = CUresult (*)(int*, CUdevice_attribute, CUdevice);

  Wait32Fn wait32 = nullptr;
  Write32Fn write32 = nullptr;
  unsigned int wait_flags = CU_STREAM_WAIT_VALUE_GEQ;
  bool available = false;

  static StreamMemOps probe_for_current_device() {
    StreamMemOps r;
    const char* env = std::getenv("VLLM_SM70_HMX8_CE_STREAM_MEM_OPS");
    if (env != nullptr && (env[0] == '0' || env[0] == 'f' || env[0] == 'F')) {
      return r;
    }
    void* lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) return r;

    auto get_attr =
        reinterpret_cast<GetAttrFn>(dlsym(lib, "cuDeviceGetAttribute"));
    r.wait32 = reinterpret_cast<Wait32Fn>(dlsym(lib, "cuStreamWaitValue32_v2"));
    if (!r.wait32) {
      r.wait32 = reinterpret_cast<Wait32Fn>(dlsym(lib, "cuStreamWaitValue32"));
    }
    r.write32 =
        reinterpret_cast<Write32Fn>(dlsym(lib, "cuStreamWriteValue32_v2"));
    if (!r.write32) {
      r.write32 =
          reinterpret_cast<Write32Fn>(dlsym(lib, "cuStreamWriteValue32"));
    }
    if (!get_attr || !r.wait32 || !r.write32) return r;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return r;
    int can_mem_ops = 0;
    if (get_attr(&can_mem_ops, static_cast<CUdevice_attribute>(83), dev) !=
            CUDA_SUCCESS ||
        can_mem_ops == 0) {
      return r;
    }
    int can_flush = 0;
#ifdef CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES
    if (get_attr(&can_flush, CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES,
                 dev) == CUDA_SUCCESS &&
        can_flush != 0) {
      r.wait_flags = CU_STREAM_WAIT_VALUE_GEQ | CU_STREAM_WAIT_VALUE_FLUSH;
    }
#endif
    r.available = true;
    return r;
  }
};

// Orthonormal 64-point Walsh-Hadamard transform in a 32-thread warp.
// Lane l holds (e[2*l], e[2*l + 1]). Self-inverse: WHT(WHT(x)) == x.
__device__ __forceinline__ void wht64_warp(float& a, float& b, int lane) {
  float t = a;
  a = t + b;
  b = t - b;

#pragma unroll
  for (int delta = 1; delta <= 16; delta <<= 1) {
    const float oa = __shfl_xor_sync(0xffffffffu, a, delta);
    const float ob = __shfl_xor_sync(0xffffffffu, b, delta);
    const bool hi = (lane & delta) != 0;
    a = hi ? (oa - a) : (a + oa);
    b = hi ? (ob - b) : (b + ob);
  }
  a *= 0.125f;
  b *= 0.125f;
}

// `bits` is 8 or 6, the same for every lane of the warp. With 6, lane l holds
// 12 bits and lanes 4g .. 4g + 3 fill the 16-bit words 3g .. 3g + 2 of the
// block.
__device__ __forceinline__ void quantize_block64_warp(
    float a, float b, int lane, int blk, int8_t* __restrict__ dst_q,
    half* __restrict__ dst_s, float& deq_a, float& deq_b, int bits) {
  float amax = fmaxf(fabsf(a), fabsf(b));
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
  }

  const float qmax = (bits == 6) ? 31.0f : 127.0f;
  half scale_h = __float2half_rn(amax / qmax);
  float scale_f = __half2float(scale_h);
  if (amax > 0.0f && scale_f == 0.0f) {
    scale_h = __ushort_as_half(0x0001u);
    scale_f = __half2float(scale_h);
  }
  const float inv_s = (scale_f > 0.0f) ? (1.0f / scale_f) : 0.0f;

  const int qa = __float2int_rn(fmaxf(-qmax, fminf(qmax, a * inv_s)));
  const int qb = __float2int_rn(fmaxf(-qmax, fminf(qmax, b * inv_s)));

  if (bits == 6) {
    const uint32_t mine = (static_cast<uint32_t>(qa) & 0x3fu) |
                          ((static_cast<uint32_t>(qb) & 0x3fu) << 6);
    const uint32_t next = __shfl_down_sync(0xffffffffu, mine, 1);
    auto* words =
        reinterpret_cast<uint16_t*>(dst_q) + blk * 24 + (lane >> 2) * 3;
    const int j = lane & 3;
    if (j == 0) {
      words[0] = static_cast<uint16_t>(mine | ((next & 0xfu) << 12));
    } else if (j == 1) {
      words[1] = static_cast<uint16_t>((mine >> 4) | ((next & 0xffu) << 8));
    } else if (j == 2) {
      words[2] = static_cast<uint16_t>((mine >> 8) | (next << 4));
    }
  } else {
    const uint16_t packed =
        static_cast<uint16_t>(static_cast<uint8_t>(qa)) |
        (static_cast<uint16_t>(static_cast<uint8_t>(qb)) << 8);
    reinterpret_cast<uint16_t*>(dst_q)[blk * 32 + lane] = packed;
  }
  if (lane == 0) {
    dst_s[blk] = scale_h;
  }
  deq_a = static_cast<float>(qa) * scale_f;
  deq_b = static_cast<float>(qb) * scale_f;
}

__device__ __forceinline__ void dequantize_block64_warp(
    const int8_t* __restrict__ src_q, const half* __restrict__ src_s, int lane,
    int blk, float& a, float& b, int bits) {
  int qa, qb;
  if (bits == 6) {
    const auto* words =
        reinterpret_cast<const uint16_t*>(src_q) + blk * 24 + (lane >> 2) * 3;
    const int j = lane & 3;
    uint32_t mine;
    if (j == 0) {
      mine = words[0] & 0xfffu;
    } else if (j == 1) {
      mine = (words[0] >> 12) | ((words[1] & 0xffu) << 4);
    } else if (j == 2) {
      mine = (words[1] >> 8) | ((words[2] & 0xfu) << 8);
    } else {
      mine = words[2] >> 4;
    }
    // Sign-extend the two 6-bit values.
    qa = static_cast<int>(mine << 26) >> 26;
    qb = static_cast<int>(mine << 20) >> 26;
  } else {
    const uint16_t packed =
        reinterpret_cast<const uint16_t*>(src_q)[blk * 32 + lane];
    qa = static_cast<int8_t>(packed & 0xffu);
    qb = static_cast<int8_t>(packed >> 8);
  }
  const float scale_f = __half2float(src_s[blk]);
  a = static_cast<float>(qa) * scale_f;
  b = static_cast<float>(qb) * scale_f;
}

static __global__ void __launch_bounds__(32, 1)
    hmx8_signal_kernel(uint32_t* flag_ptr, uint32_t seq) {
  if (threadIdx.x == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile(
        "membar.sys; st.release.sys.global.u32 [%0], %1;" ::"l"(flag_ptr),
        "r"(seq)
        : "memory");
#else
    asm volatile("membar.sys; st.volatile.global.u32 [%0], %1;" ::"l"(flag_ptr),
                 "r"(seq)
                 : "memory");
#endif
  }
}

static __global__ void __launch_bounds__(32, 1)
    hmx8_wait_kernel(const uint32_t* flag_ptr, uint32_t seq) {
  if (threadIdx.x == 0) {
    uint32_t observed = 0;
    do {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
      asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                   : "=r"(observed)
                   : "l"(flag_ptr)
                   : "memory");
#else
      asm volatile("ld.volatile.global.u32 %0, [%1]; membar.sys;"
                   : "=r"(observed)
                   : "l"(flag_ptr)
                   : "memory");
#endif
    } while (static_cast<int32_t>(observed - seq) < 0);
  }
}

static __global__ void __launch_bounds__(kThreadsPerCta)
    hmx8_encode_kernel(const half* __restrict__ src, int8_t* __restrict__ dst_q,
                       half* __restrict__ dst_s, int num_blocks, int bits) {
  const int warp_id = (blockIdx.x * kWarpsPerCta) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int stride = gridDim.x * kWarpsPerCta;
  const auto* src2 = reinterpret_cast<const half2*>(src);

  for (int blk = warp_id; blk < num_blocks; blk += stride) {
    const half2 v = src2[blk * 32 + lane];
    float a = __half2float(v.x);
    float b = __half2float(v.y);
    wht64_warp(a, b, lane);
    float da, db;
    quantize_block64_warp(a, b, lane, blk, dst_q, dst_s, da, db, bits);
  }
}

static __global__ void __launch_bounds__(kThreadsPerCta)
    hmx8_decode_kernel(const int8_t* __restrict__ src_q,
                       const half* __restrict__ src_s, half* __restrict__ dst,
                       int num_blocks, int bits) {
  const int warp_id = (blockIdx.x * kWarpsPerCta) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int stride = gridDim.x * kWarpsPerCta;
  auto* dst2 = reinterpret_cast<half2*>(dst);

  for (int blk = warp_id; blk < num_blocks; blk += stride) {
    float a, b;
    dequantize_block64_warp(src_q, src_s, lane, blk, a, b, bits);
    wht64_warp(a, b, lane);
    dst2[blk * 32 + lane] = __floats2half2_rn(a, b);
  }
}

static __global__ void __launch_bounds__(kThreadsPerCta)
    hmx8_reduce_tp2_final_kernel(const half* __restrict__ local_src,
                                 const int8_t* __restrict__ peer_q,
                                 const half* __restrict__ peer_s,
                                 int8_t* __restrict__ send_q,
                                 half* __restrict__ send_s,
                                 half* __restrict__ out_dst, int num_blocks,
                                 int bits) {
  const int warp_id = (blockIdx.x * kWarpsPerCta) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int stride = gridDim.x * kWarpsPerCta;
  const auto* src2 = reinterpret_cast<const half2*>(local_src);
  auto* dst2 = reinterpret_cast<half2*>(out_dst);

  for (int blk = warp_id; blk < num_blocks; blk += stride) {
    const half2 v = src2[blk * 32 + lane];
    float la = __half2float(v.x);
    float lb = __half2float(v.y);
    wht64_warp(la, lb, lane);

    float pa, pb;
    dequantize_block64_warp(peer_q, peer_s, lane, blk, pa, pb, bits);

    float da, db;
    quantize_block64_warp(la + pa, lb + pb, lane, blk, send_q, send_s, da, db,
                          bits);
    wht64_warp(da, db, lane);
    dst2[blk * 32 + lane] = __floats2half2_rn(da, db);
  }
}

static __global__ void __launch_bounds__(kThreadsPerCta)
    hmx8_reduce_pix_tp4_kernel(
        const half* __restrict__ local_src, const int8_t* __restrict__ peer_q,
        const half* __restrict__ peer_s, float* __restrict__ keep_fp32,
        int8_t* __restrict__ send_q, half* __restrict__ send_s, int split_blk,
        int total_half_blocks, bool keep_first, int bits) {
  const int warp_id = (blockIdx.x * kWarpsPerCta) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int stride = gridDim.x * kWarpsPerCta;
  const auto* src2 = reinterpret_cast<const half2*>(local_src);
  auto* keep2 = reinterpret_cast<float2*>(keep_fp32);

  for (int blk = warp_id; blk < total_half_blocks; blk += stride) {
    const half2 v = src2[blk * 32 + lane];
    float la = __half2float(v.x);
    float lb = __half2float(v.y);
    wht64_warp(la, lb, lane);

    float pa, pb;
    dequantize_block64_warp(peer_q, peer_s, lane, blk, pa, pb, bits);
    const float sa = la + pa;
    const float sb = lb + pb;

    const bool is_first = blk < split_blk;
    if (is_first == keep_first) {
      const int kblk = keep_first ? blk : (blk - split_blk);
      keep2[kblk * 32 + lane] = make_float2(sa, sb);
    } else {
      const int sblk = keep_first ? (blk - split_blk) : blk;
      float da, db;
      quantize_block64_warp(sa, sb, lane, sblk, send_q, send_s, da, db, bits);
    }
  }
}

static __global__ void __launch_bounds__(kThreadsPerCta)
    hmx8_reduce_pxb_final_kernel(const float* __restrict__ keep_fp32,
                                 const int8_t* __restrict__ peer_q,
                                 const half* __restrict__ peer_s,
                                 int8_t* __restrict__ send_q,
                                 half* __restrict__ send_s,
                                 half* __restrict__ out_dst, int num_blocks,
                                 int bits) {
  const int warp_id = (blockIdx.x * kWarpsPerCta) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int stride = gridDim.x * kWarpsPerCta;
  const auto* keep2 = reinterpret_cast<const float2*>(keep_fp32);
  auto* dst2 = reinterpret_cast<half2*>(out_dst);

  for (int blk = warp_id; blk < num_blocks; blk += stride) {
    const float2 lv = keep2[blk * 32 + lane];
    float pa, pb;
    dequantize_block64_warp(peer_q, peer_s, lane, blk, pa, pb, bits);

    float da, db;
    quantize_block64_warp(lv.x + pa, lv.y + pb, lane, blk, send_q, send_s, da,
                          db, bits);
    wht64_warp(da, db, lane);
    dst2[blk * 32 + lane] = __floats2half2_rn(da, db);
  }
}

// ---------------------------------------------------------------------------
// Reduce-scatter / all-gather kernels (sequence-parallel prefill).
//
// A reduce-scatter owner never forwards its final sum, so it is written from
// the FP32 accumulator without a second quantization. An all-gather owner
// writes its own rows from the packet it sends, so every rank holds bitwise
// the same gathered tensor.

// Encode `src` into a packet and write the packet's decoded value to `out`.
static __global__ void __launch_bounds__(kThreadsPerCta)
    hmx8_encode_local_kernel(const half* __restrict__ src,
                             int8_t* __restrict__ dst_q,
                             half* __restrict__ dst_s, half* __restrict__ out,
                             int num_blocks, int bits) {
  const int warp_id = (blockIdx.x * kWarpsPerCta) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int stride = gridDim.x * kWarpsPerCta;
  const auto* src2 = reinterpret_cast<const half2*>(src);
  auto* out2 = reinterpret_cast<half2*>(out);

  for (int blk = warp_id; blk < num_blocks; blk += stride) {
    const half2 v = src2[blk * 32 + lane];
    float a = __half2float(v.x);
    float b = __half2float(v.y);
    wht64_warp(a, b, lane);
    float da, db;
    quantize_block64_warp(a, b, lane, blk, dst_q, dst_s, da, db, bits);
    wht64_warp(da, db, lane);
    out2[blk * 32 + lane] = __floats2half2_rn(da, db);
  }
}

// out = local + peer (peer packet), no forwarding. TP2 reduce-scatter.
static __global__ void __launch_bounds__(kThreadsPerCta)
    hmx8_scatter_tp2_kernel(const half* __restrict__ local_src,
                            const int8_t* __restrict__ peer_q,
                            const half* __restrict__ peer_s,
                            half* __restrict__ out_dst, int num_blocks,
                            int bits) {
  const int warp_id = (blockIdx.x * kWarpsPerCta) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int stride = gridDim.x * kWarpsPerCta;
  const auto* src2 = reinterpret_cast<const half2*>(local_src);
  auto* dst2 = reinterpret_cast<half2*>(out_dst);

  for (int blk = warp_id; blk < num_blocks; blk += stride) {
    const half2 v = src2[blk * 32 + lane];
    float la = __half2float(v.x);
    float lb = __half2float(v.y);
    wht64_warp(la, lb, lane);
    float pa, pb;
    dequantize_block64_warp(peer_q, peer_s, lane, blk, pa, pb, bits);
    float sa = la + pa;
    float sb = lb + pb;
    wht64_warp(sa, sb, lane);
    dst2[blk * 32 + lane] = __floats2half2_rn(sa, sb);
  }
}

// TP4 reduce-scatter after the PIX exchange. The peer packet holds
// [rows for this rank | rows for this rank's PXB peer], `num_blocks` each.
// The first part is added to `src_keep` and kept in FP32; the second is added
// to `src_fwd` and packed for the PXB peer.
static __global__ void __launch_bounds__(kThreadsPerCta)
    hmx8_scatter_pix_tp4_kernel(
        const half* __restrict__ src_keep, const half* __restrict__ src_fwd,
        const int8_t* __restrict__ peer_q, const half* __restrict__ peer_s,
        float* __restrict__ keep_fp32, int8_t* __restrict__ send_q,
        half* __restrict__ send_s, int num_blocks, int bits) {
  const int warp_id = (blockIdx.x * kWarpsPerCta) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int stride = gridDim.x * kWarpsPerCta;
  const auto* keep_src2 = reinterpret_cast<const half2*>(src_keep);
  const auto* fwd_src2 = reinterpret_cast<const half2*>(src_fwd);
  auto* keep2 = reinterpret_cast<float2*>(keep_fp32);

  for (int blk = warp_id; blk < 2 * num_blocks; blk += stride) {
    const bool keep = blk < num_blocks;
    const int lblk = keep ? blk : (blk - num_blocks);
    const half2 v = (keep ? keep_src2 : fwd_src2)[lblk * 32 + lane];
    float la = __half2float(v.x);
    float lb = __half2float(v.y);
    wht64_warp(la, lb, lane);

    float pa, pb;
    dequantize_block64_warp(peer_q, peer_s, lane, blk, pa, pb, bits);
    const float sa = la + pa;
    const float sb = lb + pb;
    if (keep) {
      keep2[lblk * 32 + lane] = make_float2(sa, sb);
    } else {
      float da, db;
      quantize_block64_warp(sa, sb, lane, lblk, send_q, send_s, da, db, bits);
    }
  }
}

// TP4 reduce-scatter after the PXB exchange: out = FP32 partial + peer packet.
static __global__ void __launch_bounds__(kThreadsPerCta)
    hmx8_scatter_final_tp4_kernel(const float* __restrict__ keep_fp32,
                                  const int8_t* __restrict__ peer_q,
                                  const half* __restrict__ peer_s,
                                  half* __restrict__ out_dst, int num_blocks,
                                  int bits) {
  const int warp_id = (blockIdx.x * kWarpsPerCta) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int stride = gridDim.x * kWarpsPerCta;
  const auto* keep2 = reinterpret_cast<const float2*>(keep_fp32);
  auto* dst2 = reinterpret_cast<half2*>(out_dst);

  for (int blk = warp_id; blk < num_blocks; blk += stride) {
    const float2 lv = keep2[blk * 32 + lane];
    float pa, pb;
    dequantize_block64_warp(peer_q, peer_s, lane, blk, pa, pb, bits);
    float sa = lv.x + pa;
    float sb = lv.y + pb;
    wht64_warp(sa, sb, lane);
    dst2[blk * 32 + lane] = __floats2half2_rn(sa, sb);
  }
}

class Sm70Hmx8CeAllreduce {
 public:
  int rank_ = 0;
  int world_size_ = 0;
  int logical_rank_ = 0;
  int pix_peer_ = 0;
  int pxb_peer_ = 0;
  int diag_peer_ = 0;  // the PIX peer's PXB peer (TP4)
  uint32_t seq_ = 0;
  int bits_ = packet_bits();
  std::array<char*, 4> peer_bases_{};
  float* local_fp32_accum_ = nullptr;
  uint32_t* local_seq_slots_ = nullptr;
  StreamMemOps mem_ops_{};

  Sm70Hmx8CeAllreduce(const std::vector<void*>& ipc_ptrs, int rank,
                      const std::vector<int>& pix_order)
      : rank_(rank), world_size_(static_cast<int>(ipc_ptrs.size())) {
    if (world_size_ != 2 && world_size_ != 4) {
      throw std::invalid_argument(
          "SM70 H-MX8-CE supports world_size 2 or 4 only.");
    }
    if (rank_ < 0 || rank_ >= world_size_) {
      throw std::invalid_argument("Invalid rank for SM70 H-MX8-CE.");
    }
    if (static_cast<int>(pix_order.size()) != world_size_) {
      throw std::invalid_argument("pix_order size must match world_size.");
    }
    for (int i = 0; i < world_size_; ++i) {
      if (ipc_ptrs[i] == nullptr) {
        throw std::invalid_argument(
            "Null IPC pointer passed to SM70 H-MX8-CE.");
      }
      peer_bases_[i] = reinterpret_cast<char*>(ipc_ptrs[i]);
    }

    logical_rank_ = -1;
    for (int i = 0; i < world_size_; ++i) {
      if (pix_order[i] == rank_) {
        logical_rank_ = i;
        break;
      }
    }
    if (logical_rank_ < 0) {
      throw std::invalid_argument("rank missing from pix_order.");
    }

    pix_peer_ = pix_order[logical_rank_ ^ 1];
    if (world_size_ == 4) {
      pxb_peer_ = pix_order[logical_rank_ ^ 2];
      diag_peer_ = pix_order[logical_rank_ ^ 3];
      HMX8_CUDACHECK(cudaMalloc(
          &local_fp32_accum_, kMaxQuarterBlocks * kBlockElems * sizeof(float)));
    }
    HMX8_CUDACHECK(
        cudaMalloc(&local_seq_slots_, kNumEpochs * sizeof(uint32_t)));
    HMX8_CUDACHECK(
        cudaMemset(local_seq_slots_, 0, kNumEpochs * sizeof(uint32_t)));
    HMX8_CUDACHECK(
        cudaMemset(peer_bases_[rank_] + kOffsetFlags, 0, kFlagsBytes));
    mem_ops_ = StreamMemOps::probe_for_current_device();
  }

  ~Sm70Hmx8CeAllreduce() {
    if (local_fp32_accum_ != nullptr) {
      cudaFree(local_fp32_accum_);
      local_fp32_accum_ = nullptr;
    }
    if (local_seq_slots_ != nullptr) {
      cudaFree(local_seq_slots_);
      local_seq_slots_ = nullptr;
    }
  }

  void all_reduce_fp16(cudaStream_t stream, const half* inp, half* out,
                       size_t numel) {
    if (numel == 0) return;
    if (numel % kBlockElems != 0) {
      throw std::invalid_argument(
          "SM70 H-MX8-CE requires numel to be a multiple of 64.");
    }
    const size_t total_blocks = numel / kBlockElems;
    for (size_t blk_off = 0; blk_off < total_blocks;
         blk_off += kMaxChunkBlocks) {
      const size_t chunk_blocks =
          std::min(kMaxChunkBlocks, total_blocks - blk_off);
      const half* c_inp = inp + blk_off * kBlockElems;
      half* c_out = out + blk_off * kBlockElems;
      if (world_size_ == 2) {
        run_chunk_tp2(stream, c_inp, c_out, chunk_blocks);
      } else {
        run_chunk_tp4(stream, c_inp, c_out, chunk_blocks);
      }
    }
  }

  // Blocks of one rank's rows that one reduce-scatter / all-gather round
  // carries: the same bytes per round as one all-reduce chunk.
  inline size_t max_part_blocks() const {
    return world_size_ == 2 ? kMaxHalfBlocks : kMaxQuarterBlocks;
  }

  // `inp` holds world_size parts of `part_numel` elements; part p is meant
  // for rank p. `out` (part_numel) gets the sum over ranks of this rank's
  // part.
  void reduce_scatter_fp16(cudaStream_t stream, const half* inp, half* out,
                           size_t part_numel) {
    if (part_numel == 0) return;
    if (part_numel % kBlockElems != 0) {
      throw std::invalid_argument(
          "SM70 H-MX8-CE reduce-scatter requires each rank's part to be a "
          "multiple of 64 elements.");
    }
    const size_t part_blocks = part_numel / kBlockElems;
    const size_t step = max_part_blocks();
    for (size_t off = 0; off < part_blocks; off += step) {
      const size_t n = std::min(step, part_blocks - off);
      const size_t eoff = off * kBlockElems;
      const half* parts[4] = {nullptr, nullptr, nullptr, nullptr};
      for (int r = 0; r < world_size_; ++r) {
        parts[r] = inp + static_cast<size_t>(r) * part_numel + eoff;
      }
      if (world_size_ == 2) {
        scatter_chunk_tp2(stream, parts, out + eoff, n);
      } else {
        scatter_chunk_tp4(stream, parts, out + eoff, n);
      }
    }
  }

  // `inp` is this rank's `part_numel` elements; `out` holds world_size parts
  // and part p gets rank p's input, bitwise the same on every rank.
  void all_gather_fp16(cudaStream_t stream, const half* inp, half* out,
                       size_t part_numel) {
    if (part_numel == 0) return;
    if (part_numel % kBlockElems != 0) {
      throw std::invalid_argument(
          "SM70 H-MX8-CE all-gather requires each rank's part to be a "
          "multiple of 64 elements.");
    }
    const size_t part_blocks = part_numel / kBlockElems;
    const size_t step = max_part_blocks();
    for (size_t off = 0; off < part_blocks; off += step) {
      const size_t n = std::min(step, part_blocks - off);
      const size_t eoff = off * kBlockElems;
      half* parts[4] = {nullptr, nullptr, nullptr, nullptr};
      for (int r = 0; r < world_size_; ++r) {
        parts[r] = out + static_cast<size_t>(r) * part_numel + eoff;
      }
      if (world_size_ == 2) {
        gather_chunk_tp2(stream, inp + eoff, parts, n);
      } else {
        gather_chunk_tp4(stream, inp + eoff, parts, n);
      }
    }
  }

 private:
  static inline int grid_for_blocks(size_t num_blocks) {
    const int needed =
        static_cast<int>((num_blocks + kWarpsPerCta - 1) / kWarpsPerCta);
    return std::max(1, std::min(needed, kMaxGridBlocks));
  }

  inline uint32_t* flag_ptr(int peer, int epoch, StageIdx stage) const {
    auto* base = reinterpret_cast<uint32_t*>(peer_bases_[peer] + kOffsetFlags);
    return base + epoch * kNumStages + static_cast<int>(stage);
  }

  inline void prepare_epoch_seq(cudaStream_t stream, int epoch,
                                uint32_t seq) const {
    if (mem_ops_.available) {
      CUresult rc = mem_ops_.write32(
          static_cast<CUstream>(stream),
          static_cast<CUdeviceptr>(
              reinterpret_cast<uintptr_t>(local_seq_slots_ + epoch)),
          seq, CU_STREAM_WRITE_VALUE_DEFAULT);
      if (rc != CUDA_SUCCESS) {
        printf("HMX8-CE cuStreamWriteValue32 error %d\n", static_cast<int>(rc));
        std::abort();
      }
    }
  }

  inline void signal_peer(cudaStream_t stream, int peer, int epoch,
                          StageIdx stage, uint32_t seq) const {
    if (mem_ops_.available) {
      // Strictly in-order on the same Copy Engine FIFO as preceding data DMA (0
      // SMs).
      HMX8_CUDACHECK(cudaMemcpyAsync(flag_ptr(peer, epoch, stage),
                                     local_seq_slots_ + epoch, sizeof(uint32_t),
                                     cudaMemcpyDeviceToDevice, stream));
    } else {
      hmx8_signal_kernel<<<1, 32, 0, stream>>>(flag_ptr(peer, epoch, stage),
                                               seq);
    }
  }

  inline void wait_self(cudaStream_t stream, int epoch, StageIdx stage,
                        uint32_t seq) const {
    if (mem_ops_.available) {
      // Polls in GPU Front-End command processor (0 SMs).
      CUresult rc = mem_ops_.wait32(
          static_cast<CUstream>(stream),
          static_cast<CUdeviceptr>(
              reinterpret_cast<uintptr_t>(flag_ptr(rank_, epoch, stage))),
          seq, mem_ops_.wait_flags);
      if (rc != CUDA_SUCCESS) {
        printf("HMX8-CE cuStreamWaitValue32 error %d\n", static_cast<int>(rc));
        std::abort();
      }
    } else {
      hmx8_wait_kernel<<<1, 32, 0, stream>>>(flag_ptr(rank_, epoch, stage),
                                             seq);
    }
  }

  inline char* send_buf() const { return peer_bases_[rank_] + kOffsetSendBuf; }

  inline char* rs_pix_buf(int peer, int epoch) const {
    return peer_bases_[peer] + kOffsetRsPixRecv + epoch * kMaxHalfPacketBytes;
  }

  inline char* rs_pxb_buf(int peer, int epoch) const {
    return peer_bases_[peer] + kOffsetRsPxbRecv +
           epoch * kMaxQuarterPacketBytes;
  }

  inline char* ag_pxb_buf(int peer, int epoch) const {
    return peer_bases_[peer] + kOffsetAgPxbRecv +
           epoch * kMaxQuarterPacketBytes;
  }

  inline char* ag_pix_buf(int peer, int epoch, int sub) const {
    return peer_bases_[peer] + kOffsetAgPixRecv +
           (epoch * 2 + sub) * kMaxQuarterPacketBytes;
  }

  inline void split_packet_ptrs(char* base, size_t num_blocks, int8_t*& q_ptr,
                                half*& s_ptr) const {
    q_ptr = reinterpret_cast<int8_t*>(base);
    s_ptr = reinterpret_cast<half*>(base + num_blocks * packet_q_bytes(bits_));
  }

  void run_chunk_tp2(cudaStream_t stream, const half* inp, half* out,
                     size_t chunk_blocks) {
    const uint32_t seq = ++seq_;
    const int epoch = static_cast<int>(seq & 1u);
    prepare_epoch_seq(stream, epoch, seq);

    const size_t h0_len = (chunk_blocks + 1) / 2;
    const size_t h1_len = chunk_blocks - h0_len;
    const size_t h_start[2] = {0, h0_len};
    const size_t h_len[2] = {h0_len, h1_len};

    const int own_h = logical_rank_;
    const int send_h = logical_rank_ ^ 1;

    int8_t* sq = nullptr;
    half* ss = nullptr;

    // Stage 1: PIX Reduce-Scatter
    if (h_len[send_h] > 0) {
      split_packet_ptrs(send_buf(), h_len[send_h], sq, ss);
      hmx8_encode_kernel<<<grid_for_blocks(h_len[send_h]), kThreadsPerCta, 0,
                           stream>>>(inp + h_start[send_h] * kBlockElems, sq,
                                     ss, static_cast<int>(h_len[send_h]),
                                     bits_);
      HMX8_CUDACHECK(cudaMemcpyAsync(rs_pix_buf(pix_peer_, epoch), send_buf(),
                                     packet_bytes(h_len[send_h], bits_),
                                     cudaMemcpyDeviceToDevice, stream));
    }
    signal_peer(stream, pix_peer_, epoch, kStageRsPix, seq);
    wait_self(stream, epoch, kStageRsPix, seq);

    if (h_len[own_h] > 0) {
      int8_t* pq = nullptr;
      half* ps = nullptr;
      split_packet_ptrs(rs_pix_buf(rank_, epoch), h_len[own_h], pq, ps);
      split_packet_ptrs(send_buf(), h_len[own_h], sq, ss);
      hmx8_reduce_tp2_final_kernel<<<grid_for_blocks(h_len[own_h]),
                                     kThreadsPerCta, 0, stream>>>(
          inp + h_start[own_h] * kBlockElems, pq, ps, sq, ss,
          out + h_start[own_h] * kBlockElems, static_cast<int>(h_len[own_h]),
          bits_);

      // Stage 2: PIX All-Gather
      HMX8_CUDACHECK(cudaMemcpyAsync(
          ag_pix_buf(pix_peer_, epoch, 0), send_buf(),
          packet_bytes(h_len[own_h], bits_), cudaMemcpyDeviceToDevice, stream));
    }
    signal_peer(stream, pix_peer_, epoch, kStageAgPix, seq);
    wait_self(stream, epoch, kStageAgPix, seq);

    if (h_len[send_h] > 0) {
      int8_t* pq = nullptr;
      half* ps = nullptr;
      split_packet_ptrs(ag_pix_buf(rank_, epoch, 0), h_len[send_h], pq, ps);
      hmx8_decode_kernel<<<grid_for_blocks(h_len[send_h]), kThreadsPerCta, 0,
                           stream>>>(pq, ps,
                                     out + h_start[send_h] * kBlockElems,
                                     static_cast<int>(h_len[send_h]), bits_);
    }
  }

  void run_chunk_tp4(cudaStream_t stream, const half* inp, half* out,
                     size_t chunk_blocks) {
    const uint32_t seq = ++seq_;
    const int epoch = static_cast<int>(seq & 1u);
    prepare_epoch_seq(stream, epoch, seq);

    const size_t base_q = chunk_blocks / 4;
    const size_t rem_q = chunk_blocks % 4;
    size_t q_len[4];
    size_t q_start[4];
    size_t acc = 0;
    for (int i = 0; i < 4; ++i) {
      q_start[i] = acc;
      q_len[i] = base_q + (static_cast<size_t>(i) < rem_q ? 1u : 0u);
      acc += q_len[i];
    }

    const size_t h_start[2] = {q_start[0], q_start[2]};
    const size_t h_len[2] = {q_len[0] + q_len[1], q_len[2] + q_len[3]};

    const int own_h = logical_rank_ & 1;
    const int other_h = own_h ^ 1;
    const bool keep_first = logical_rank_ < 2;
    const int q_first = own_h * 2;
    const int q_second = own_h * 2 + 1;
    const int q_keep = keep_first ? q_first : q_second;
    const int q_send = keep_first ? q_second : q_first;

    const int peer_q_first = other_h * 2;
    const int peer_q_second = other_h * 2 + 1;

    int8_t* sq = nullptr;
    half* ss = nullptr;
    int8_t* pq = nullptr;
    half* ps = nullptr;

    // Stage 1: PIX Reduce-Scatter (full-duplex inside {0,1} and {2,3})
    if (h_len[other_h] > 0) {
      split_packet_ptrs(send_buf(), h_len[other_h], sq, ss);
      hmx8_encode_kernel<<<grid_for_blocks(h_len[other_h]), kThreadsPerCta, 0,
                           stream>>>(inp + h_start[other_h] * kBlockElems, sq,
                                     ss, static_cast<int>(h_len[other_h]),
                                     bits_);
      HMX8_CUDACHECK(cudaMemcpyAsync(rs_pix_buf(pix_peer_, epoch), send_buf(),
                                     packet_bytes(h_len[other_h], bits_),
                                     cudaMemcpyDeviceToDevice, stream));
    }
    signal_peer(stream, pix_peer_, epoch, kStageRsPix, seq);
    wait_self(stream, epoch, kStageRsPix, seq);

    if (h_len[own_h] > 0) {
      split_packet_ptrs(rs_pix_buf(rank_, epoch), h_len[own_h], pq, ps);
      split_packet_ptrs(send_buf(), q_len[q_send], sq, ss);
      hmx8_reduce_pix_tp4_kernel<<<grid_for_blocks(h_len[own_h]),
                                   kThreadsPerCta, 0, stream>>>(
          inp + h_start[own_h] * kBlockElems, pq, ps, local_fp32_accum_, sq, ss,
          static_cast<int>(q_len[q_first]), static_cast<int>(h_len[own_h]),
          keep_first, bits_);
    }

    // Stage 2: PXB Reduce-Scatter (0.25M per GPU across inter-switch link)
    if (q_len[q_send] > 0) {
      HMX8_CUDACHECK(cudaMemcpyAsync(rs_pxb_buf(pxb_peer_, epoch), send_buf(),
                                     packet_bytes(q_len[q_send], bits_),
                                     cudaMemcpyDeviceToDevice, stream));
    }
    signal_peer(stream, pxb_peer_, epoch, kStageRsPxb, seq);
    wait_self(stream, epoch, kStageRsPxb, seq);

    if (q_len[q_keep] > 0) {
      split_packet_ptrs(rs_pxb_buf(rank_, epoch), q_len[q_keep], pq, ps);
      split_packet_ptrs(send_buf(), q_len[q_keep], sq, ss);
      hmx8_reduce_pxb_final_kernel<<<grid_for_blocks(q_len[q_keep]),
                                     kThreadsPerCta, 0, stream>>>(
          local_fp32_accum_, pq, ps, sq, ss,
          out + q_start[q_keep] * kBlockElems, static_cast<int>(q_len[q_keep]),
          bits_);
    }

    // Stage 3: PXB All-Gather (0.25M per GPU across inter-switch link)
    if (q_len[q_keep] > 0) {
      HMX8_CUDACHECK(cudaMemcpyAsync(ag_pxb_buf(pxb_peer_, epoch), send_buf(),
                                     packet_bytes(q_len[q_keep], bits_),
                                     cudaMemcpyDeviceToDevice, stream));
    }
    signal_peer(stream, pxb_peer_, epoch, kStageAgPxb, seq);
    wait_self(stream, epoch, kStageAgPxb, seq);

    // Stage 4: PIX All-Gather (0 SMs between Stage 3 and Stage 4 DMA!)
    const char* src_first = keep_first ? send_buf() : ag_pxb_buf(rank_, epoch);
    const char* src_second = keep_first ? ag_pxb_buf(rank_, epoch) : send_buf();

    if (q_len[q_first] > 0) {
      HMX8_CUDACHECK(cudaMemcpyAsync(ag_pix_buf(pix_peer_, epoch, 0), src_first,
                                     packet_bytes(q_len[q_first], bits_),
                                     cudaMemcpyDeviceToDevice, stream));
    }
    if (q_len[q_second] > 0) {
      HMX8_CUDACHECK(cudaMemcpyAsync(ag_pix_buf(pix_peer_, epoch, 1),
                                     src_second,
                                     packet_bytes(q_len[q_second], bits_),
                                     cudaMemcpyDeviceToDevice, stream));
    }
    signal_peer(stream, pix_peer_, epoch, kStageAgPix, seq);

    if (q_len[q_send] > 0) {
      split_packet_ptrs(ag_pxb_buf(rank_, epoch), q_len[q_send], pq, ps);
      hmx8_decode_kernel<<<grid_for_blocks(q_len[q_send]), kThreadsPerCta, 0,
                           stream>>>(pq, ps,
                                     out + q_start[q_send] * kBlockElems,
                                     static_cast<int>(q_len[q_send]), bits_);
    }

    wait_self(stream, epoch, kStageAgPix, seq);

    if (q_len[peer_q_first] > 0) {
      split_packet_ptrs(ag_pix_buf(rank_, epoch, 0), q_len[peer_q_first], pq,
                        ps);
      hmx8_decode_kernel<<<grid_for_blocks(q_len[peer_q_first]), kThreadsPerCta,
                           0, stream>>>(
          pq, ps, out + q_start[peer_q_first] * kBlockElems,
          static_cast<int>(q_len[peer_q_first]), bits_);
    }
    if (q_len[peer_q_second] > 0) {
      split_packet_ptrs(ag_pix_buf(rank_, epoch, 1), q_len[peer_q_second], pq,
                        ps);
      hmx8_decode_kernel<<<grid_for_blocks(q_len[peer_q_second]),
                           kThreadsPerCta, 0, stream>>>(
          pq, ps, out + q_start[peer_q_second] * kBlockElems,
          static_cast<int>(q_len[peer_q_second]), bits_);
    }
  }

  inline void encode(cudaStream_t stream, const half* src, int8_t* q, half* s,
                     size_t n) const {
    hmx8_encode_kernel<<<grid_for_blocks(n), kThreadsPerCta, 0, stream>>>(
        src, q, s, static_cast<int>(n), bits_);
  }

  inline void decode(cudaStream_t stream, char* packet, half* dst,
                     size_t n) const {
    int8_t* pq = nullptr;
    half* ps = nullptr;
    split_packet_ptrs(packet, n, pq, ps);
    hmx8_decode_kernel<<<grid_for_blocks(n), kThreadsPerCta, 0, stream>>>(
        pq, ps, dst, static_cast<int>(n), bits_);
  }

  inline void copy_packet(cudaStream_t stream, char* dst, const char* src,
                          size_t n) const {
    HMX8_CUDACHECK(cudaMemcpyAsync(dst, src, packet_bytes(n, bits_),
                                   cudaMemcpyDeviceToDevice, stream));
  }

  // One round: each rank sends the peer's part and adds what it receives.
  void scatter_chunk_tp2(cudaStream_t stream, const half* const* parts,
                         half* out, size_t n) {
    const uint32_t seq = ++seq_;
    const int epoch = static_cast<int>(seq & 1u);
    prepare_epoch_seq(stream, epoch, seq);

    int8_t* sq = nullptr;
    half* ss = nullptr;
    split_packet_ptrs(send_buf(), n, sq, ss);
    encode(stream, parts[pix_peer_], sq, ss, n);
    copy_packet(stream, rs_pix_buf(pix_peer_, epoch), send_buf(), n);
    signal_peer(stream, pix_peer_, epoch, kStageRsPix, seq);
    wait_self(stream, epoch, kStageRsPix, seq);

    int8_t* pq = nullptr;
    half* ps = nullptr;
    split_packet_ptrs(rs_pix_buf(rank_, epoch), n, pq, ps);
    hmx8_scatter_tp2_kernel<<<grid_for_blocks(n), kThreadsPerCta, 0, stream>>>(
        parts[rank_], pq, ps, out, static_cast<int>(n), bits_);
  }

  // Recursive halving, PIX first: only the already reduced quarter crosses
  // the inter-switch link.
  void scatter_chunk_tp4(cudaStream_t stream, const half* const* parts,
                         half* out, size_t n) {
    const uint32_t seq = ++seq_;
    const int epoch = static_cast<int>(seq & 1u);
    prepare_epoch_seq(stream, epoch, seq);

    int8_t* sq = nullptr;
    half* ss = nullptr;
    int8_t* pq = nullptr;
    half* ps = nullptr;

    // Stage 1 (PIX): the parts of the PIX peer and of its PXB peer.
    split_packet_ptrs(send_buf(), 2 * n, sq, ss);
    encode(stream, parts[pix_peer_], sq, ss, n);
    encode(stream, parts[diag_peer_], sq + n * packet_q_bytes(bits_), ss + n,
           n);
    copy_packet(stream, rs_pix_buf(pix_peer_, epoch), send_buf(), 2 * n);
    signal_peer(stream, pix_peer_, epoch, kStageRsPix, seq);
    wait_self(stream, epoch, kStageRsPix, seq);

    split_packet_ptrs(rs_pix_buf(rank_, epoch), 2 * n, pq, ps);
    split_packet_ptrs(send_buf(), n, sq, ss);
    hmx8_scatter_pix_tp4_kernel<<<grid_for_blocks(2 * n), kThreadsPerCta, 0,
                                  stream>>>(parts[rank_], parts[pxb_peer_], pq,
                                            ps, local_fp32_accum_, sq, ss,
                                            static_cast<int>(n), bits_);

    // Stage 2 (PXB): the PXB peer's part, summed over this PIX pair.
    copy_packet(stream, rs_pxb_buf(pxb_peer_, epoch), send_buf(), n);
    signal_peer(stream, pxb_peer_, epoch, kStageRsPxb, seq);
    wait_self(stream, epoch, kStageRsPxb, seq);

    split_packet_ptrs(rs_pxb_buf(rank_, epoch), n, pq, ps);
    hmx8_scatter_final_tp4_kernel<<<grid_for_blocks(n), kThreadsPerCta, 0,
                                    stream>>>(local_fp32_accum_, pq, ps, out,
                                              static_cast<int>(n), bits_);
  }

  void gather_chunk_tp2(cudaStream_t stream, const half* inp,
                        half* const* parts, size_t n) {
    const uint32_t seq = ++seq_;
    const int epoch = static_cast<int>(seq & 1u);
    prepare_epoch_seq(stream, epoch, seq);

    int8_t* sq = nullptr;
    half* ss = nullptr;
    split_packet_ptrs(send_buf(), n, sq, ss);
    hmx8_encode_local_kernel<<<grid_for_blocks(n), kThreadsPerCta, 0, stream>>>(
        inp, sq, ss, parts[rank_], static_cast<int>(n), bits_);
    copy_packet(stream, ag_pix_buf(pix_peer_, epoch, 0), send_buf(), n);
    signal_peer(stream, pix_peer_, epoch, kStageAgPix, seq);
    wait_self(stream, epoch, kStageAgPix, seq);
    decode(stream, ag_pix_buf(rank_, epoch, 0), parts[pix_peer_], n);
  }

  // Recursive doubling, PXB first: one packet crosses the inter-switch link,
  // then both go to the PIX peer.
  void gather_chunk_tp4(cudaStream_t stream, const half* inp,
                        half* const* parts, size_t n) {
    const uint32_t seq = ++seq_;
    const int epoch = static_cast<int>(seq & 1u);
    prepare_epoch_seq(stream, epoch, seq);

    int8_t* sq = nullptr;
    half* ss = nullptr;
    split_packet_ptrs(send_buf(), n, sq, ss);
    hmx8_encode_local_kernel<<<grid_for_blocks(n), kThreadsPerCta, 0, stream>>>(
        inp, sq, ss, parts[rank_], static_cast<int>(n), bits_);

    // Stage 1 (PXB)
    copy_packet(stream, ag_pxb_buf(pxb_peer_, epoch), send_buf(), n);
    signal_peer(stream, pxb_peer_, epoch, kStageAgPxb, seq);
    wait_self(stream, epoch, kStageAgPxb, seq);

    // Stage 2 (PIX): this rank's packet and the PXB peer's.
    copy_packet(stream, ag_pix_buf(pix_peer_, epoch, 0), send_buf(), n);
    copy_packet(stream, ag_pix_buf(pix_peer_, epoch, 1),
                ag_pxb_buf(rank_, epoch), n);
    signal_peer(stream, pix_peer_, epoch, kStageAgPix, seq);

    decode(stream, ag_pxb_buf(rank_, epoch), parts[pxb_peer_], n);
    wait_self(stream, epoch, kStageAgPix, seq);
    decode(stream, ag_pix_buf(rank_, epoch, 0), parts[pix_peer_], n);
    decode(stream, ag_pix_buf(rank_, epoch, 1), parts[diag_peer_], n);
  }
};

}  // namespace sm70_hmx8_ce
}  // namespace vllm
