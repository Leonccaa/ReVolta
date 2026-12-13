// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// PyTorch caches graph blocks per stream. Each seed gets its own address,
// but the two mutually exclusive streams can back them with the same pages.
// A mapping holds a reference to its backing until that mapping is freed.
#include <cuda.h>
#include <cstddef>
#include <utility>

// Set only while seeding the second stream's large block in a fresh pool.
static thread_local void* alias_source = nullptr;
extern "C" void lane_graph_alias(void* ptr) { alias_source = ptr; }

extern "C" void* lane_graph_alloc(size_t bytes, int device, CUstream) {
  void* source = std::exchange(alias_source, nullptr);
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device;
  CUmemGenericAllocationHandle handle;
  CUresult status = source ? cuMemRetainAllocationHandle(&handle, source)
                           : cuMemCreate(&handle, bytes, &prop, 0);
  if (status != CUDA_SUCCESS) return nullptr;
  CUdeviceptr addr = 0;
  status = cuMemAddressReserve(&addr, bytes, 0, 0, 0);
  if (status == CUDA_SUCCESS) {
    status = cuMemMap(addr, bytes, 0, handle, 0);
    if (status == CUDA_SUCCESS) {
      CUmemAccessDesc access{};
      access.location = prop.location;
      access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
      status = cuMemSetAccess(addr, bytes, &access, 1);
      if (status != CUDA_SUCCESS) cuMemUnmap(addr, bytes);
    }
    if (status != CUDA_SUCCESS) cuMemAddressFree(addr, bytes);
  }
  cuMemRelease(handle);
  return status == CUDA_SUCCESS ? reinterpret_cast<void*>(addr) : nullptr;
}

extern "C" void lane_graph_free(void* ptr, size_t bytes, int, CUstream) {
  auto addr = reinterpret_cast<CUdeviceptr>(ptr);
  cuMemUnmap(addr, bytes);
  cuMemAddressFree(addr, bytes);
}
