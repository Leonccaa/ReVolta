// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// C ABI bridge wrapping MFlashKV CUDA local NVMe transport
// (https://github.com/inscora-oss/MFlashKV-PLE-sm70, forked from
// MiniMax-AI/MFlashKV under MIT license).
#include "mflashkv_bridge.h"

#include <cuda_runtime.h>

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <new>
#include <vector>

#include "mflashkv/cuda.hpp"

namespace {

using namespace mflashkv;
using namespace mflashkv::cuda;

struct BridgeHandle {
  int gpu = 0;
  uint32_t chunk_blocks = 32;
  IoLink link{};
  cudaStream_t own_stream = nullptr;
  std::mutex mu;

  SlabRequest* d_reqs = nullptr;
  uint32_t req_cap = 0;
  SlabBatch* d_batch = nullptr;
  IoStatus* d_res = nullptr;

  uint8_t* d_stage = nullptr;
  uint8_t* h_stage = nullptr;
  size_t stage_bytes = 0;

  std::chrono::steady_clock::time_point async_t0{};
  bool async_pending = false;
  Operation async_op = Operation::Read;

  MFlashKVStats stats{};

  int ensure_req_cap(uint32_t n) {
    if (n <= req_cap) return 0;
    if (d_reqs) {
      cudaFree(d_reqs);
      d_reqs = nullptr;
      req_cap = 0;
    }
    const uint32_t next_cap = n < 64u ? 64u : n;
    if (cudaMalloc(&d_reqs, next_cap * sizeof(SlabRequest)) != cudaSuccess)
      return -ENOMEM;
    req_cap = next_cap;
    return 0;
  }

  int ensure_stage(size_t bytes) {
    if (bytes <= stage_bytes) return 0;
    if (d_stage) {
      cudaFree(d_stage);
      d_stage = nullptr;
    }
    if (h_stage) {
      cudaFreeHost(h_stage);
      h_stage = nullptr;
    }
    stage_bytes = 0;
    if (cudaMalloc(&d_stage, bytes) != cudaSuccess) return -ENOMEM;
    if (cudaHostAlloc(&h_stage, bytes, cudaHostAllocDefault) != cudaSuccess) {
      cudaFree(d_stage);
      d_stage = nullptr;
      return -ENOMEM;
    }
    stage_bytes = bytes;
    return 0;
  }
};

static int run_slabs_impl(BridgeHandle* h, const uint64_t* first_blocks,
                          const uint32_t* block_counts,
                          const uint64_t* gpu_ptrs, uint32_t num_slabs,
                          void* raw_stream, Operation op, bool fua, bool sync) {
  if (!h || !num_slabs || !first_blocks || !block_counts || !gpu_ptrs)
    return -EINVAL;
  if (cudaSetDevice(h->gpu) != cudaSuccess) return -EIO;
  if (int rc = h->ensure_req_cap(num_slabs)) return rc;

  std::vector<SlabRequest> h_reqs(num_slabs);
  uint64_t total_blocks = 0;
  for (uint32_t i = 0; i < num_slabs; ++i) {
    h_reqs[i] = {
        first_blocks[i], block_counts[i], 0u,
        reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(gpu_ptrs[i]))};
    total_blocks += block_counts[i];
  }

  cudaStream_t stream =
      raw_stream ? reinterpret_cast<cudaStream_t>(raw_stream) : h->own_stream;
  SlabBatch h_batch{h->link.device, h->d_reqs, num_slabs, h->chunk_blocks,
                    h->d_res};

  const auto t0 = std::chrono::steady_clock::now();
  if (cudaMemcpyAsync(h->d_reqs, h_reqs.data(), num_slabs * sizeof(SlabRequest),
                      cudaMemcpyHostToDevice, stream) != cudaSuccess)
    return -EIO;
  if (cudaMemcpyAsync(h->d_batch, &h_batch, sizeof(SlabBatch),
                      cudaMemcpyHostToDevice, stream) != cudaSuccess)
    return -EIO;

  const int rc = run_slab_batches(h->d_batch, 1u, stream, op, fua);
  if (rc) return rc;

  if (sync) {
    IoStatus h_res{};
    if (cudaMemcpyAsync(&h_res, h->d_res, sizeof(IoStatus),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess)
      return -EIO;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return -EIO;
    if (h_res.code != IoCode::Success) {
      std::fprintf(
          stderr, "mflashkv_bridge: slab I/O failed code=%u sct=%u sc=%u\n",
          static_cast<unsigned>(h_res.code), h_res.nvme_sct, h_res.nvme_sc);
      return -EIO;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const uint64_t elapsed_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    if (op == Operation::Read)
      h->stats.total_read_ns += elapsed_ns;
    else
      h->stats.total_write_ns += elapsed_ns;
    h->async_pending = false;
  } else {
    h->async_t0 = t0;
    h->async_op = op;
    h->async_pending = true;
  }

  ++h->stats.batches_submitted;
  if (op == Operation::Read) {
    h->stats.blocks_read += total_blocks;
    h->stats.bytes_read += total_blocks * kBlockBytes;
  } else {
    h->stats.blocks_written += total_blocks;
    h->stats.bytes_written += total_blocks * kBlockBytes;
  }
  return 0;
}

}  // namespace

extern "C" {

void* mflashkv_bridge_open(int gpu, uint32_t target_index, uint32_t qid,
                           const char* device_path, uint32_t chunk_blocks) {
  auto* h = new (std::nothrow) BridgeHandle();
  if (!h) return nullptr;
  h->gpu = gpu;
  h->chunk_blocks = chunk_blocks ? chunk_blocks : 32u;

  if (cudaSetDevice(gpu) != cudaSuccess) {
    delete h;
    return nullptr;
  }

  LocalLinkOptions opt;
  opt.gpu = gpu;
  opt.index = target_index;
  opt.qid = qid;
  opt.target_device =
      (device_path && *device_path) ? device_path : "/dev/mflashkv_target";

  const int rc = open_local_link(opt, &h->link);
  if (rc) {
    std::fprintf(stderr,
                 "mflashkv_bridge_open: open_local_link failed: %d (%s)\n", rc,
                 std::strerror(-rc));
    delete h;
    return nullptr;
  }

  if (cudaStreamCreateWithFlags(&h->own_stream, cudaStreamNonBlocking) !=
          cudaSuccess ||
      cudaMalloc(&h->d_batch, sizeof(SlabBatch)) != cudaSuccess ||
      cudaMalloc(&h->d_res, sizeof(IoStatus)) != cudaSuccess ||
      h->ensure_req_cap(64u) != 0) {
    (void)mflashkv_bridge_close(h);
    return nullptr;
  }

  h->stats.block_count = h->link.remote.nvme.block_count;
  h->stats.depth = h->link.remote.nvme.depth;
  h->stats.chunk_blocks = h->chunk_blocks;
  return h;
}

int mflashkv_bridge_close(void* handle) {
  auto* h = static_cast<BridgeHandle*>(handle);
  if (!h) return 0;
  (void)cudaSetDevice(h->gpu);
  if (h->own_stream) {
    (void)cudaStreamSynchronize(h->own_stream);
    (void)cudaStreamDestroy(h->own_stream);
    h->own_stream = nullptr;
  }
  if (h->d_stage) cudaFree(h->d_stage);
  if (h->h_stage) cudaFreeHost(h->h_stage);
  if (h->d_reqs) cudaFree(h->d_reqs);
  if (h->d_batch) cudaFree(h->d_batch);
  if (h->d_res) cudaFree(h->d_res);
  const int rc = close_link(&h->link);
  delete h;
  return rc;
}

int mflashkv_bridge_read_slabs_gpu(void* handle, const uint64_t* first_blocks,
                                   const uint32_t* block_counts,
                                   const uint64_t* gpu_ptrs, uint32_t num_slabs,
                                   void* cuda_stream, int sync) {
  return run_slabs_impl(static_cast<BridgeHandle*>(handle), first_blocks,
                        block_counts, gpu_ptrs, num_slabs, cuda_stream,
                        Operation::Read, false, sync != 0);
}

int mflashkv_bridge_sync_stream(void* handle, void* cuda_stream) {
  auto* h = static_cast<BridgeHandle*>(handle);
  if (!h) return -EINVAL;
  if (!h->async_pending) return 0;
  if (cudaSetDevice(h->gpu) != cudaSuccess) return -EIO;
  cudaStream_t stream =
      cuda_stream ? reinterpret_cast<cudaStream_t>(cuda_stream) : h->own_stream;
  IoStatus h_res{};
  if (cudaMemcpyAsync(&h_res, h->d_res, sizeof(IoStatus),
                      cudaMemcpyDeviceToHost, stream) != cudaSuccess)
    return -EIO;
  if (cudaStreamSynchronize(stream) != cudaSuccess) return -EIO;
  const auto t1 = std::chrono::steady_clock::now();
  const uint64_t elapsed_ns = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - h->async_t0)
          .count());
  if (h->async_op == Operation::Read)
    h->stats.total_read_ns += elapsed_ns;
  else
    h->stats.total_write_ns += elapsed_ns;
  h->async_pending = false;
  if (h_res.code != IoCode::Success) {
    std::fprintf(
        stderr, "mflashkv_bridge: async slab I/O failed code=%u sct=%u sc=%u\n",
        static_cast<unsigned>(h_res.code), h_res.nvme_sct, h_res.nvme_sc);
    return -EIO;
  }
  return 0;
}

int mflashkv_bridge_write_slabs_gpu(void* handle, const uint64_t* first_blocks,
                                    const uint32_t* block_counts,
                                    const uint64_t* gpu_ptrs,
                                    uint32_t num_slabs, void* cuda_stream,
                                    int fua, int sync) {
  return run_slabs_impl(static_cast<BridgeHandle*>(handle), first_blocks,
                        block_counts, gpu_ptrs, num_slabs, cuda_stream,
                        Operation::Write, fua != 0, sync != 0);
}

int mflashkv_bridge_read_host(void* handle, uint64_t first_block,
                              uint32_t block_count, void* host_dst) {
  auto* h = static_cast<BridgeHandle*>(handle);
  if (!h || !block_count || !host_dst) return -EINVAL;
  std::lock_guard<std::mutex> lock(h->mu);
  if (cudaSetDevice(h->gpu) != cudaSuccess) return -EIO;
  constexpr uint32_t kMaxStageBlocks = 1024u;  // 4 MiB VRAM cap per queue
  const uint32_t stage_blocks =
      block_count < kMaxStageBlocks ? block_count : kMaxStageBlocks;
  if (int rc = h->ensure_stage(static_cast<size_t>(stage_blocks) * kBlockBytes))
    return rc;
  const uint64_t gpu_ptr =
      static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h->d_stage));
  uint8_t* dst = static_cast<uint8_t*>(host_dst);
  uint32_t done = 0;
  while (done < block_count) {
    const uint32_t n = (block_count - done) < kMaxStageBlocks
                           ? (block_count - done)
                           : kMaxStageBlocks;
    const uint64_t lba = first_block + done;
    const int rc = run_slabs_impl(h, &lba, &n, &gpu_ptr, 1u, h->own_stream,
                                  Operation::Read, false, true);
    if (rc) return rc;
    const size_t bytes = static_cast<size_t>(n) * kBlockBytes;
    if (cudaMemcpyAsync(h->h_stage, h->d_stage, bytes, cudaMemcpyDeviceToHost,
                        h->own_stream) != cudaSuccess ||
        cudaStreamSynchronize(h->own_stream) != cudaSuccess)
      return -EIO;
    std::memcpy(dst + static_cast<size_t>(done) * kBlockBytes, h->h_stage,
                bytes);
    done += n;
  }
  return 0;
}

int mflashkv_bridge_write_host(void* handle, uint64_t first_block,
                               uint32_t block_count, const void* host_src,
                               int fua) {
  auto* h = static_cast<BridgeHandle*>(handle);
  if (!h || !block_count || !host_src) return -EINVAL;
  std::lock_guard<std::mutex> lock(h->mu);
  if (cudaSetDevice(h->gpu) != cudaSuccess) return -EIO;
  constexpr uint32_t kMaxStageBlocks = 1024u;  // 4 MiB VRAM cap per queue
  const uint32_t stage_blocks =
      block_count < kMaxStageBlocks ? block_count : kMaxStageBlocks;
  if (int rc = h->ensure_stage(static_cast<size_t>(stage_blocks) * kBlockBytes))
    return rc;
  const uint64_t gpu_ptr =
      static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h->d_stage));
  const uint8_t* src = static_cast<const uint8_t*>(host_src);
  uint32_t done = 0;
  while (done < block_count) {
    const uint32_t n = (block_count - done) < kMaxStageBlocks
                           ? (block_count - done)
                           : kMaxStageBlocks;
    const size_t bytes = static_cast<size_t>(n) * kBlockBytes;
    std::memcpy(h->h_stage, src + static_cast<size_t>(done) * kBlockBytes,
                bytes);
    if (cudaMemcpyAsync(h->d_stage, h->h_stage, bytes, cudaMemcpyHostToDevice,
                        h->own_stream) != cudaSuccess)
      return -EIO;
    const uint64_t lba = first_block + done;
    const int rc = run_slabs_impl(h, &lba, &n, &gpu_ptr, 1u, h->own_stream,
                                  Operation::Write, fua != 0, true);
    if (rc) return rc;
    done += n;
  }
  return 0;
}

int mflashkv_bridge_get_stats(void* handle, MFlashKVStats* out) {
  auto* h = static_cast<BridgeHandle*>(handle);
  if (!h || !out) return -EINVAL;
  std::lock_guard<std::mutex> lock(h->mu);
  *out = h->stats;
  return 0;
}

void mflashkv_bridge_reset_stats(void* handle) {
  auto* h = static_cast<BridgeHandle*>(handle);
  if (!h) return;
  std::lock_guard<std::mutex> lock(h->mu);
  const uint64_t blocks = h->stats.block_count;
  const uint32_t depth = h->stats.depth;
  const uint32_t chunk = h->stats.chunk_blocks;
  std::memset(&h->stats, 0, sizeof(h->stats));
  h->stats.block_count = blocks;
  h->stats.depth = depth;
  h->stats.chunk_blocks = chunk;
}

}  // extern "C"
