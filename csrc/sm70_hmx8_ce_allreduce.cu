#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/all.h>

#include <cstdint>
#include <vector>

#if !defined(USE_ROCM)
  #include "sm70_hmx8_ce_allreduce.cuh"
#endif

using fptr_t = int64_t;
static_assert(sizeof(void*) == sizeof(fptr_t));

int64_t sm70_hmx8_ce_buffer_size() {
#if defined(USE_ROCM)
  return 0;
#else
  return static_cast<int64_t>(vllm::sm70_hmx8_ce::kWorkspaceTotalBytes);
#endif
}

fptr_t init_sm70_hmx8_ce(const std::vector<int64_t>& fake_ipc_ptrs,
                         int64_t rank, const std::vector<int64_t>& pix_order) {
#if defined(USE_ROCM)
  TORCH_CHECK(false, "SM70 H-MX8-CE all-reduce is unavailable on ROCm");
#else
  std::vector<void*> ptrs;
  ptrs.reserve(fake_ipc_ptrs.size());
  for (int64_t p : fake_ipc_ptrs) {
    ptrs.push_back(reinterpret_cast<void*>(p));
  }
  std::vector<int> order;
  order.reserve(pix_order.size());
  for (int64_t r : pix_order) {
    order.push_back(static_cast<int>(r));
  }
  auto* comm = new vllm::sm70_hmx8_ce::Sm70Hmx8CeAllreduce(
      ptrs, static_cast<int>(rank), order);
  return reinterpret_cast<fptr_t>(comm);
#endif
}

void sm70_hmx8_ce_all_reduce(fptr_t handle, torch::Tensor& inp,
                             torch::Tensor& out) {
#if defined(USE_ROCM)
  TORCH_CHECK(false, "SM70 H-MX8-CE all-reduce is unavailable on ROCm");
#else
  TORCH_CHECK(handle != 0, "Invalid SM70 H-MX8-CE handle");
  TORCH_CHECK(inp.is_cuda() && out.is_cuda(),
              "SM70 H-MX8-CE requires CUDA tensors");
  TORCH_CHECK(inp.device() == out.device(),
              "SM70 H-MX8-CE input and output must be on the same device");
  TORCH_CHECK(inp.scalar_type() == at::ScalarType::Half &&
                  out.scalar_type() == at::ScalarType::Half,
              "SM70 H-MX8-CE supports float16 only");
  TORCH_CHECK(inp.numel() == out.numel(),
              "SM70 H-MX8-CE input and output numel mismatch");
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous(),
              "SM70 H-MX8-CE requires contiguous tensors");
  TORCH_CHECK(inp.numel() % vllm::sm70_hmx8_ce::kBlockElems == 0,
              "SM70 H-MX8-CE requires numel divisible by 64");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(inp.data_ptr()) % 4 == 0 &&
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % 4 == 0,
              "SM70 H-MX8-CE requires 4-byte aligned FP16 pointers");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(inp));
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture_status));
  TORCH_CHECK(capture_status == cudaStreamCaptureStatusNone,
              "SM70 H-MX8-CE is eager-only and must not run during "
              "CUDA graph capture");

  auto* comm =
      reinterpret_cast<vllm::sm70_hmx8_ce::Sm70Hmx8CeAllreduce*>(handle);
  comm->all_reduce_fp16(stream, reinterpret_cast<const half*>(inp.data_ptr()),
                        reinterpret_cast<half*>(out.data_ptr()),
                        static_cast<size_t>(inp.numel()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
}

#if !defined(USE_ROCM)
namespace {

// Shared checks of the reduce-scatter and all-gather entry points. `whole`
// holds world_size parts of `part`'s size, one per rank, one after another.
vllm::sm70_hmx8_ce::Sm70Hmx8CeAllreduce* check_sm70_hmx8_ce_parts(
    fptr_t handle, const torch::Tensor& whole, const torch::Tensor& part,
    cudaStream_t stream) {
  TORCH_CHECK(handle != 0, "Invalid SM70 H-MX8-CE handle");
  auto* comm =
      reinterpret_cast<vllm::sm70_hmx8_ce::Sm70Hmx8CeAllreduce*>(handle);
  TORCH_CHECK(whole.is_cuda() && part.is_cuda(),
              "SM70 H-MX8-CE requires CUDA tensors");
  TORCH_CHECK(whole.device() == part.device(),
              "SM70 H-MX8-CE input and output must be on the same device");
  TORCH_CHECK(whole.scalar_type() == at::ScalarType::Half &&
                  part.scalar_type() == at::ScalarType::Half,
              "SM70 H-MX8-CE supports float16 only");
  TORCH_CHECK(whole.is_contiguous() && part.is_contiguous(),
              "SM70 H-MX8-CE requires contiguous tensors");
  TORCH_CHECK(whole.numel() == part.numel() * comm->world_size_,
              "SM70 H-MX8-CE needs one equal part per rank");
  TORCH_CHECK(part.numel() % vllm::sm70_hmx8_ce::kBlockElems == 0,
              "SM70 H-MX8-CE requires each rank's part divisible by 64");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(whole.data_ptr()) % 4 == 0 &&
                  reinterpret_cast<uintptr_t>(part.data_ptr()) % 4 == 0,
              "SM70 H-MX8-CE requires 4-byte aligned FP16 pointers");
  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture_status));
  TORCH_CHECK(capture_status == cudaStreamCaptureStatusNone,
              "SM70 H-MX8-CE is eager-only and must not run during "
              "CUDA graph capture");
  return comm;
}

}  // namespace
#endif

void sm70_hmx8_ce_reduce_scatter(fptr_t handle, torch::Tensor& inp,
                                 torch::Tensor& out) {
#if defined(USE_ROCM)
  TORCH_CHECK(false, "SM70 H-MX8-CE reduce-scatter is unavailable on ROCm");
#else
  const at::cuda::OptionalCUDAGuard device_guard(device_of(inp));
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  auto* comm = check_sm70_hmx8_ce_parts(handle, inp, out, stream);
  comm->reduce_scatter_fp16(stream,
                            reinterpret_cast<const half*>(inp.data_ptr()),
                            reinterpret_cast<half*>(out.data_ptr()),
                            static_cast<size_t>(out.numel()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
}

void sm70_hmx8_ce_all_gather(fptr_t handle, torch::Tensor& inp,
                             torch::Tensor& out) {
#if defined(USE_ROCM)
  TORCH_CHECK(false, "SM70 H-MX8-CE all-gather is unavailable on ROCm");
#else
  const at::cuda::OptionalCUDAGuard device_guard(device_of(inp));
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  auto* comm = check_sm70_hmx8_ce_parts(handle, out, inp, stream);
  comm->all_gather_fp16(stream, reinterpret_cast<const half*>(inp.data_ptr()),
                        reinterpret_cast<half*>(out.data_ptr()),
                        static_cast<size_t>(inp.numel()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
}

void dispose_sm70_hmx8_ce(fptr_t handle) {
#if !defined(USE_ROCM)
  delete reinterpret_cast<vllm::sm70_hmx8_ce::Sm70Hmx8CeAllreduce*>(handle);
#endif
}
