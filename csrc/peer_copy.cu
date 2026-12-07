// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Native path of vllm/distributed/device_communicators/peer_copy.py: one whole
// collective per call, so the calling thread gives up the GIL once instead of
// once per copy and per wait. The protocol and the layout of the shared header
// page are those of the Python module, which stays the reference.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <torch/all.h>

#include <semaphore.h>
#include <time.h>

#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

namespace {
constexpr int64_t kEventsAt = 1024;
constexpr int64_t kStatsAt = 1280;
constexpr int64_t kStatsBytes = 48;
constexpr int64_t kSemaphoresAt = 2048;
constexpr int64_t kSemaphoreBytes = 64;
constexpr double kSpinSeconds = 1e-4;
constexpr long kWaitSliceNs = 50000000;

constexpr int kMaxFusedParts = 8;

using Clock = std::chrono::steady_clock;

int64_t ns_since(Clock::time_point start) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() -
                                                              start)
      .count();
}

// Per rank, cumulative; read through PeerCopyCommunicator.stats().
struct Stats {
  int64_t calls;
  int64_t call_ns;
  int64_t rounds;
  int64_t local_ns;  // waiting for this device's own queued work
  int64_t peer_ns;   // waiting for the peers to arrive
  int64_t unused;
};
static_assert(sizeof(Stats) == kStatsBytes);

struct Sources {
  const void* data[kMaxFusedParts];
  int count;
};

__device__ __forceinline__ __half add(__half a, __half b) {
  return __float2half(__half2float(a) + __half2float(b));
}
__device__ __forceinline__ float add(float a, float b) { return a + b; }

// out[i] = ((in0[i] + in1[i]) + in2[i]) + ..., rounded after every step like
// the element-wise adds it replaces.
template <typename T>
__global__ void sum_kernel(T* out, Sources sources, int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  T total = static_cast<const T*>(sources.data[0])[i];
  for (int part = 1; part < sources.count; ++part) {
    total = add(total, static_cast<const T*>(sources.data[part])[i]);
  }
  out[i] = total;
}

struct Group {
  char* header;
  int64_t rank;
  double timeout_s;
  int64_t capacity;
  int64_t one_step_bytes;
  const std::vector<torch::Tensor>& staging;

  int64_t world() const { return static_cast<int64_t>(staging.size()); }
  int64_t* seq() const { return reinterpret_cast<int64_t*>(header); }
  int64_t* aborted() const { return seq() + 3 * world(); }
  sem_t* semaphore(int64_t rank) const {
    return reinterpret_cast<sem_t*>(header + kSemaphoresAt +
                                    rank * kSemaphoreBytes);
  }
  // One CUDA event of this rank, reused: the last work queued that touches
  // staging memory. Next to it, the stream it was recorded on.
  cudaEvent_t* event() const {
    return reinterpret_cast<cudaEvent_t*>(header + kEventsAt + rank * 16);
  }
  Stats* stats() const {
    return reinterpret_cast<Stats*>(header + kStatsAt + rank * kStatsBytes);
  }
  cudaStream_t* event_stream() const {
    return reinterpret_cast<cudaStream_t*>(header + kEventsAt + rank * 16 + 8);
  }
  bool cuda() const { return staging[0].is_cuda(); }
};

int64_t load(const int64_t* value) {
  return __atomic_load_n(value, __ATOMIC_ACQUIRE);
}

void abort_group(const Group& g) {
  __atomic_store_n(g.aborted(), int64_t{1}, __ATOMIC_RELEASE);
  for (int64_t rank = 0; rank < g.world(); ++rank) sem_post(g.semaphore(rank));
}

// Record that work touching staging memory was just queued.
void mark(const Group& g) {
  if (!g.cuda()) return;
  if (*g.event() == nullptr) {
    C10_CUDA_CHECK(cudaEventCreateWithFlags(g.event(), cudaEventDisableTiming));
  }
  *g.event_stream() =
      at::cuda::getCurrentCUDAStream(g.staging[0].get_device()).stream();
  C10_CUDA_CHECK(cudaEventRecord(*g.event(), *g.event_stream()));
}

void wait_local(const Group& g) {
  if (g.cuda() && *g.event() != nullptr) {
    C10_CUDA_CHECK(cudaEventSynchronize(*g.event()));
  }
}

bool arrived(const Group& g, int64_t round) {
  for (int64_t rank = 0; rank < g.world(); ++rank) {
    if (load(g.seq() + rank) < round) return false;
  }
  return true;
}

// Announce this rank's round and sleep until every rank has.
void confirm(const Group& g, int64_t round) {
  sem_t* mine = g.semaphore(g.rank);
  while (sem_trywait(mine) == 0) {
  }
  __atomic_store_n(g.seq() + g.rank, round, __ATOMIC_RELEASE);
  for (int64_t rank = 0; rank < g.world(); ++rank) {
    if (rank != g.rank) sem_post(g.semaphore(rank));
  }
  const auto start = Clock::now();
  while (true) {
    const bool finished = arrived(g, round);
    // Checked after the round: a rank must not carry on with a round that a
    // peer has already given up on.
    TORCH_CHECK(load(g.aborted()) == 0, "peer-copy group was aborted");
    if (finished) return;
    const double waited =
        std::chrono::duration<double>(Clock::now() - start).count();
    if (waited < kSpinSeconds) {
#if defined(__x86_64__) || defined(__i386__)
      __builtin_ia32_pause();
#endif
      continue;
    }
    if (waited > g.timeout_s) {
      abort_group(g);
      TORCH_CHECK(false,
                  "peer-copy group timed out waiting for its peers in "
                  "round ",
                  round);
    }
    timespec until;
    clock_gettime(CLOCK_REALTIME, &until);
    until.tv_nsec += kWaitSliceNs;
    if (until.tv_nsec >= 1000000000) {
      until.tv_nsec -= 1000000000;
      until.tv_sec += 1;
    }
    sem_timedwait(mine, &until);
  }
}

torch::Tensor slot(const Group& g, int64_t rank, int64_t offset, int64_t numel,
                   const torch::Tensor& like) {
  return g.staging[rank]
      .narrow(0, offset, numel * static_cast<int64_t>(like.element_size()))
      .view(like.scalar_type());
}

// Publish `payload` (at most one slot) and return the slot offset. On return
// every rank's payload of this round is readable at that offset.
int64_t exchange(const Group& g, const torch::Tensor& payload) {
  const int64_t round = load(g.seq() + g.rank) + 1;
  const int64_t offset = (round % 2) * g.capacity;
  // The event is about to move to the current stream: the pulls of the
  // previous round, if queued on another one, have to finish first.
  auto start = Clock::now();
  if (g.cuda() && *g.event() != nullptr &&
      *g.event_stream() !=
          at::cuda::getCurrentCUDAStream(g.staging[0].get_device()).stream()) {
    wait_local(g);
  }
  slot(g, g.rank, offset, payload.numel(), payload)
      .view(payload.sizes())
      .copy_(payload);
  mark(g);
  wait_local(g);
  g.stats()->local_ns += ns_since(start);
  start = Clock::now();
  confirm(g, round);
  g.stats()->peer_ns += ns_since(start);
  g.stats()->rounds += 1;
  return offset;
}

// One kernel instead of one per addend, for the usual types.
bool fused_sum(torch::Tensor& out, const std::vector<torch::Tensor>& parts) {
  const auto type = out.scalar_type();
  if (!out.is_cuda() || (type != at::kHalf && type != at::kFloat) ||
      parts.size() > kMaxFusedParts || !out.is_contiguous()) {
    return false;
  }
  Sources sources;
  sources.count = static_cast<int>(parts.size());
  for (size_t i = 0; i < parts.size(); ++i) {
    if (!parts[i].is_contiguous()) return false;
    sources.data[i] = parts[i].data_ptr();
  }
  const int64_t n = out.numel();
  if (n == 0) return true;
  const int threads = 256;
  const unsigned blocks = static_cast<unsigned>((n + threads - 1) / threads);
  const auto stream = at::cuda::getCurrentCUDAStream(out.get_device()).stream();
  if (type == at::kHalf) {
    sum_kernel<__half><<<blocks, threads, 0, stream>>>(
        static_cast<__half*>(out.data_ptr()), sources, n);
  } else {
    sum_kernel<float><<<blocks, threads, 0, stream>>>(
        static_cast<float*>(out.data_ptr()), sources, n);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return true;
}

struct CallTimer {
  Stats* stats;
  Clock::time_point start = Clock::now();
  ~CallTimer() {
    stats->calls += 1;
    stats->call_ns += ns_since(start);
  }
};

void sum(torch::Tensor out, const std::vector<torch::Tensor>& parts) {
  // Rank order on every rank keeps the result bitwise identical.
  if (fused_sum(out, parts)) return;
  at::add_out(out, parts[0], parts[1]);
  for (size_t i = 2; i < parts.size(); ++i) out.add_(parts[i]);
}

void reduce(const Group& g, const torch::Tensor& flat, torch::Tensor out) {
  const int64_t world = g.world();
  const int64_t n = flat.numel();
  const int64_t itemsize = static_cast<int64_t>(flat.element_size());
  auto reduce_range = [&](int64_t lo, int64_t hi, int64_t offset) {
    std::vector<torch::Tensor> parts;
    for (int64_t rank = 0; rank < world; ++rank) {
      parts.push_back(rank == g.rank ? flat.narrow(0, lo, hi - lo)
                                     : slot(g, rank, offset + lo * itemsize,
                                            hi - lo, flat));
    }
    sum(out.narrow(0, lo, hi - lo), parts);
  };
  if (n * itemsize <= g.one_step_bytes) {
    reduce_range(0, n, exchange(g, flat));
    return;
  }
  // Each rank reduces one share of the elements, then the shares are
  // gathered: the same traffic as a ring all-reduce.
  auto bound = [&](int64_t rank) { return n * rank / world; };
  const int64_t lo = bound(g.rank), hi = bound(g.rank + 1);
  reduce_range(lo, hi, exchange(g, flat));
  const int64_t offset = exchange(g, out.narrow(0, lo, hi - lo));
  for (int64_t rank = 0; rank < world; ++rank) {
    if (rank == g.rank) continue;
    const int64_t count = bound(rank + 1) - bound(rank);
    out.narrow(0, bound(rank), count).copy_(slot(g, rank, offset, count, out));
  }
}

template <typename Body>
void for_pieces(const Group& g, int64_t numel, int64_t element_bytes,
                Body body) {
  const int64_t step = std::max<int64_t>(1, g.capacity / element_bytes);
  for (int64_t lo = 0; lo < numel; lo += step) {
    body(lo, std::min(numel, lo + step));
  }
}

// For `parts` of shape (world, n), where row p is meant for rank p: hand
// `body`, piece by piece, the rows meant for this rank, one per source rank.
template <typename Body>
void exchange_parts(const Group& g, const torch::Tensor& parts, Body body) {
  const int64_t world = g.world();
  const int64_t itemsize = static_cast<int64_t>(parts.element_size());
  for_pieces(g, parts.size(1), world * itemsize, [&](int64_t lo, int64_t hi) {
    const int64_t offset = exchange(g, parts.narrow(1, lo, hi - lo));
    const int64_t mine = offset + g.rank * (hi - lo) * itemsize;
    std::vector<torch::Tensor> rows;
    for (int64_t rank = 0; rank < world; ++rank) {
      rows.push_back(rank == g.rank
                         ? parts.select(0, rank).narrow(0, lo, hi - lo)
                         : slot(g, rank, mine, hi - lo, parts));
    }
    body(lo, hi, rows);
  });
}

torch::Tensor all_reduce(int64_t header, int64_t rank, double timeout_s,
                         int64_t capacity, int64_t one_step_bytes,
                         std::vector<torch::Tensor> staging,
                         torch::Tensor input) {
  const Group g{reinterpret_cast<char*>(header),
                rank,
                timeout_s,
                capacity,
                one_step_bytes,
                staging};
  const CallTimer timer{g.stats()};
  torch::Tensor flat = input.reshape({-1});
  torch::Tensor out = at::empty_like(flat);
  for_pieces(g, flat.numel(), static_cast<int64_t>(flat.element_size()),
             [&](int64_t lo, int64_t hi) {
               reduce(g, flat.narrow(0, lo, hi - lo),
                      out.narrow(0, lo, hi - lo));
             });
  mark(g);
  return out.view(input.sizes());
}

// The ranks' inputs concatenated along `dim` (not negative).
torch::Tensor all_gather(int64_t header, int64_t rank, double timeout_s,
                         int64_t capacity, std::vector<torch::Tensor> staging,
                         torch::Tensor input, int64_t dim) {
  const Group g{
      reinterpret_cast<char*>(header), rank, timeout_s, capacity, 0, staging};
  const CallTimer timer{g.stats()};
  const int64_t world = g.world();
  torch::Tensor flat = input.reshape({-1});
  torch::Tensor out = at::empty({world, flat.numel()}, flat.options());
  for_pieces(g, flat.numel(), static_cast<int64_t>(flat.element_size()),
             [&](int64_t lo, int64_t hi) {
               const int64_t offset = exchange(g, flat.narrow(0, lo, hi - lo));
               for (int64_t peer = 0; peer < world; ++peer) {
                 out.select(0, peer)
                     .narrow(0, lo, hi - lo)
                     .copy_(peer == g.rank
                                ? flat.narrow(0, lo, hi - lo)
                                : slot(g, peer, offset, hi - lo, flat));
               }
             });
  mark(g);
  std::vector<int64_t> stacked = input.sizes().vec();
  std::vector<int64_t> joined = stacked;
  stacked.insert(stacked.begin(), world);
  joined[dim] *= world;
  return out.reshape(stacked).movedim(0, dim).reshape(joined);
}

// `input` and `output` are contiguous, of one dtype and length, divisible by
// the number of ranks.
void all_to_all(int64_t header, int64_t rank, double timeout_s,
                int64_t capacity, std::vector<torch::Tensor> staging,
                torch::Tensor output, torch::Tensor input) {
  const Group g{
      reinterpret_cast<char*>(header), rank, timeout_s, capacity, 0, staging};
  const CallTimer timer{g.stats()};
  const int64_t world = g.world();
  torch::Tensor received = output.view({world, -1});
  exchange_parts(
      g, input.view({world, -1}),
      [&](int64_t lo, int64_t hi, const std::vector<torch::Tensor>& rows) {
        for (int64_t peer = 0; peer < world; ++peer) {
          received.select(0, peer).narrow(0, lo, hi - lo).copy_(rows[peer]);
        }
      });
  mark(g);
}

// `input` splits into one equal part per rank along `dim` (not negative);
// returns the sum over ranks of the part meant for this rank.
torch::Tensor reduce_scatter(int64_t header, int64_t rank, double timeout_s,
                             int64_t capacity,
                             std::vector<torch::Tensor> staging,
                             torch::Tensor input, int64_t dim) {
  const Group g{
      reinterpret_cast<char*>(header), rank, timeout_s, capacity, 0, staging};
  const CallTimer timer{g.stats()};
  const int64_t world = g.world();
  torch::Tensor moved = input.movedim(dim, 0).contiguous();
  torch::Tensor parts = moved.view({world, -1});
  torch::Tensor out = at::empty({parts.size(1)}, parts.options());
  exchange_parts(
      g, parts,
      [&](int64_t lo, int64_t hi, const std::vector<torch::Tensor>& rows) {
        sum(out.narrow(0, lo, hi - lo), rows);
      });
  mark(g);
  std::vector<int64_t> shape = moved.sizes().vec();
  shape[0] /= world;
  return out.view(shape).movedim(0, dim).contiguous();
}

// Wait for this rank's queued work on staging memory and drop its event.
void close_group(int64_t header, int64_t rank) {
  auto* event = reinterpret_cast<cudaEvent_t*>(reinterpret_cast<char*>(header) +
                                               kEventsAt + rank * 16);
  if (*event != nullptr) {
    C10_CUDA_CHECK(cudaEventSynchronize(*event));
    C10_CUDA_CHECK(cudaEventDestroy(*event));
    *event = nullptr;
  }
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(_C, m) {
  m.def(
      "peer_copy_all_reduce(int header, int rank, float timeout_s, "
      "int capacity, int one_step_bytes, Tensor[] staging, Tensor input) "
      "-> Tensor",
      &all_reduce);
  m.def(
      "peer_copy_all_gather(int header, int rank, float timeout_s, "
      "int capacity, Tensor[] staging, Tensor input, int dim) -> Tensor",
      &all_gather);
  m.def(
      "peer_copy_all_to_all(int header, int rank, float timeout_s, "
      "int capacity, Tensor[] staging, Tensor(a!) output, Tensor input) -> ()",
      &all_to_all);
  m.def(
      "peer_copy_reduce_scatter(int header, int rank, float timeout_s, "
      "int capacity, Tensor[] staging, Tensor input, int dim) -> Tensor",
      &reduce_scatter);
  m.def("peer_copy_close(int header, int rank) -> ()", &close_group);
}
