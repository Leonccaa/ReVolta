// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// C ABI bridge wrapping MFlashKV CUDA local NVMe transport
// (https://github.com/inscora-oss/MFlashKV-PLE-sm70, forked from
// MiniMax-AI/MFlashKV under MIT license).
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MFlashKVStats {
  uint64_t blocks_read;
  uint64_t blocks_written;
  uint64_t bytes_read;
  uint64_t bytes_written;
  uint64_t batches_submitted;
  uint64_t total_read_ns;
  uint64_t total_write_ns;
  uint64_t block_count;
  uint32_t depth;
  uint32_t chunk_blocks;
} MFlashKVStats;

void* mflashkv_bridge_open(int gpu, uint32_t target_index, uint32_t qid,
                           const char* device_path, uint32_t chunk_blocks);
int mflashkv_bridge_close(void* handle);

int mflashkv_bridge_read_slabs_gpu(void* handle, const uint64_t* first_blocks,
                                   const uint32_t* block_counts,
                                   const uint64_t* gpu_ptrs, uint32_t num_slabs,
                                   void* cuda_stream, int sync);

int mflashkv_bridge_sync_stream(void* handle, void* cuda_stream);

int mflashkv_bridge_write_slabs_gpu(void* handle, const uint64_t* first_blocks,
                                    const uint32_t* block_counts,
                                    const uint64_t* gpu_ptrs,
                                    uint32_t num_slabs, void* cuda_stream,
                                    int fua, int sync);

int mflashkv_bridge_read_host(void* handle, uint64_t first_block,
                              uint32_t block_count, void* host_dst);

int mflashkv_bridge_write_host(void* handle, uint64_t first_block,
                               uint32_t block_count, const void* host_src,
                               int fua);

int mflashkv_bridge_get_stats(void* handle, MFlashKVStats* out);
void mflashkv_bridge_reset_stats(void* handle);

#ifdef __cplusplus
}
#endif
