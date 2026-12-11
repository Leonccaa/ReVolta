// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Native path of vllm/distributed/device_communicators/peer_copy.py: one whole
// collective per call, so the calling thread gives up the GIL once instead of
// once per copy and per wait. The protocol and the layout of the shared header
// page are those of the Python module, which stays the reference.
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/all.h>

#include <semaphore.h>
#include <time.h>

#include <algorithm>
#include <chrono>
#include <string>
#include <utility>
#include <vector>

#include "sm70_hmx8_ce_allreduce.cuh"

namespace {
namespace hmx8 = vllm::sm70_hmx8_ce;

constexpr int64_t kEventsAt = 1024;
constexpr int64_t kStatsAt = 1280;
constexpr int64_t kStatsBytes = 40;
constexpr int64_t kSemaphoresAt = 2048;
constexpr int64_t kSemaphoreBytes = 64;
constexpr double kSpinSeconds = 1e-4;
constexpr long kWaitSliceNs = 50000000;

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
};
static_assert(sizeof(Stats) == kStatsBytes);

struct Group {
  char* header;
  int64_t rank;
  double timeout_s;
  int64_t capacity;
  int64_t one_step_bytes;
  // Negative: never pair ranks up.
  int64_t pairwise_min_bytes;
  // Bytes per peer from which the peers are read at the same time, one copy
  // stream each. Negative: never.
  int64_t concurrent_min_bytes;
  // Bytes from which float16 payloads of 2 or 4 ranks cross the link as
  // H-MX8 packets: 8 bits per element of the block-64 Walsh-Hadamard
  // transform and one float16 scale per block. Negative: never.
  int64_t hmx8_min_bytes;
  // Bits per element of those packets: 8, or 6 (H-MX6).
  int hmx8_bits;
  const std::vector<torch::Tensor>& staging;
  // world - 2 copy streams of this rank (cudaStream_t), for reading the
  // peers at the same time, or none. They only ever wait for the caller's
  // stream.
  const std::vector<int64_t>& side_streams;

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
  // The caller passes copy streams only where reading peers at the same time
  // can help: on CUDA, with more than one peer, and the feature enabled.
  bool concurrent(int64_t nbytes) const {
    return !side_streams.empty() && nbytes >= concurrent_min_bytes;
  }
  bool pairwise(int64_t nbytes) const {
    const int64_t w = world();
    return pairwise_min_bytes >= 0 && nbytes >= pairwise_min_bytes &&
           (w & (w - 1)) == 0;
  }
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

struct AddElapsed {
  int64_t& total;
  Clock::time_point start = Clock::now();
  ~AddElapsed() { total += ns_since(start); }
};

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
    // The last slice ends at the timeout.
    const long slice = std::min<long>(
        kWaitSliceNs, static_cast<long>((g.timeout_s - waited) * 1e9) + 1);
    timespec until;
    clock_gettime(CLOCK_REALTIME, &until);
    until.tv_nsec += slice;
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

struct Round {
  int64_t number;
  // Where this rank's slot of the round starts in its staging buffer.
  int64_t offset;
  Clock::time_point start;
};

// Open this rank's next round: work queued on the current stream may write
// the round's slot from now on.
Round begin_round(const Group& g) {
  Round round;
  round.number = load(g.seq() + g.rank) + 1;
  round.offset = (round.number % 2) * g.capacity;
  round.start = Clock::now();
  // The event is about to move to the current stream: the pulls of the
  // previous round, if queued on another one, have to finish first.
  if (g.cuda() && *g.event() != nullptr &&
      *g.event_stream() !=
          at::cuda::getCurrentCUDAStream(g.staging[0].get_device()).stream()) {
    wait_local(g);
  }
  return round;
}

// Publish what was queued into the round's slot. On return every rank's
// payload of this round is readable at the round's offset.
void finish_round(const Group& g, const Round& round) {
  mark(g);
  wait_local(g);
  g.stats()->local_ns += ns_since(round.start);
  {
    // Counted also when the round times out or is aborted.
    const AddElapsed peer{g.stats()->peer_ns};
    confirm(g, round.number);
  }
  g.stats()->rounds += 1;
}

// Publish `payload` (at most one slot) and return the slot offset. On return
// every rank's payload of this round is readable at that offset.
int64_t exchange(const Group& g, const torch::Tensor& payload) {
  const Round round = begin_round(g);
  slot(g, g.rank, round.offset, payload.numel(), payload)
      .view(payload.sizes())
      .copy_(payload);
  finish_round(g, round);
  return round.offset;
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
  at::add_out(out, parts[0], parts[1]);
  for (size_t i = 2; i < parts.size(); ++i) out.add_(parts[i]);
}

// dst.copy_(src) for every pair: the peers' data, read one after another on
// the current stream, or at the same time: the first copy on the current
// stream, each other one on a copy stream of its own. Either way, work queued
// next on the current stream comes after all of them.
void pull(const Group& g,
          const std::vector<std::pair<torch::Tensor, torch::Tensor>>& copies) {
  const torch::Tensor& first = copies[0].second;
  if (!g.concurrent(first.numel() * first.element_size())) {
    for (const auto& [dst, src] : copies) dst.copy_(src);
    return;
  }
  const c10::DeviceIndex device = g.staging[0].get_device();
  const at::cuda::CUDAStream current = at::cuda::getCurrentCUDAStream(device);
  at::cuda::CUDAEvent start;
  start.record(current);
  std::vector<at::cuda::CUDAEvent> done(copies.size() - 1);
  for (size_t i = 1; i < copies.size(); ++i) {
    const at::cuda::CUDAStream side = c10::cuda::getStreamFromExternal(
        reinterpret_cast<cudaStream_t>(g.side_streams[i - 1]), device);
    start.block(side);
    {
      const c10::cuda::CUDAStreamGuard guard(side);
      copies[i].first.copy_(copies[i].second);
    }
    done[i - 1].record(side);
  }
  copies[0].first.copy_(copies[0].second);
  for (auto& event : done) event.block(current);
}

// sum(out, parts), where the parts of the other ranks are peer memory. Read
// concurrently, they are first copied here: reading three peers at once from
// a kernel is slower than the copy engines.
void sum_peers(const Group& g, torch::Tensor out,
               std::vector<torch::Tensor> parts) {
  const int64_t nbytes = out.numel() * out.element_size();
  if (!g.concurrent(nbytes)) {
    sum(out, parts);
    return;
  }
  torch::Tensor scratch =
      at::empty({g.world() - 1, out.numel()}, out.options());
  std::vector<std::pair<torch::Tensor, torch::Tensor>> copies;
  int64_t row = 0;
  for (int64_t rank = 0; rank < g.world(); ++rank) {
    if (rank == g.rank) continue;
    torch::Tensor dst = scratch.select(0, row++);
    copies.emplace_back(dst, parts[rank]);
    parts[rank] = dst;
  }
  pull(g, copies);
  sum(out, parts);
}

// Recursive halving, then doubling: in round d rank r trades half of its
// range with rank r ^ d, so every rank talks to one peer per round. Partial
// sums put the lower ranks first: every rank ends with ((x0 + x1) + (x2 + x3)).
void reduce_pairwise(const Group& g, const torch::Tensor& flat,
                     torch::Tensor out) {
  int64_t lo = 0, hi = flat.numel();
  torch::Tensor source = flat;
  std::vector<std::pair<int64_t, int64_t>> parents;
  int64_t distance = 1;
  for (; distance < g.world(); distance <<= 1) {
    parents.emplace_back(lo, hi);
    const int64_t mid = lo + (hi - lo) / 2;
    const bool upper = (g.rank & distance) != 0;
    const int64_t keep_lo = upper ? mid : lo, keep_hi = upper ? hi : mid;
    const int64_t send_lo = upper ? lo : mid, send_hi = upper ? mid : hi;
    const int64_t offset =
        exchange(g, source.narrow(0, send_lo, send_hi - send_lo));
    torch::Tensor theirs =
        slot(g, g.rank ^ distance, offset, keep_hi - keep_lo, flat);
    torch::Tensor mine = source.narrow(0, keep_lo, keep_hi - keep_lo);
    sum(out.narrow(0, keep_lo, keep_hi - keep_lo),
        upper ? std::vector<torch::Tensor>{theirs, mine}
              : std::vector<torch::Tensor>{mine, theirs});
    source = out;
    lo = keep_lo;
    hi = keep_hi;
  }
  while (!parents.empty()) {
    distance >>= 1;
    const int64_t offset = exchange(g, out.narrow(0, lo, hi - lo));
    const auto [parent_lo, parent_hi] = parents.back();
    parents.pop_back();
    const int64_t mid = parent_lo + (parent_hi - parent_lo) / 2;
    const bool upper = (g.rank & distance) != 0;
    const int64_t other_lo = upper ? parent_lo : mid;
    const int64_t other_hi = upper ? mid : parent_hi;
    out.narrow(0, other_lo, other_hi - other_lo)
        .copy_(slot(g, g.rank ^ distance, offset, other_hi - other_lo, out));
    lo = parent_lo;
    hi = parent_hi;
  }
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
    sum_peers(g, out.narrow(0, lo, hi - lo), std::move(parts));
  };
  if (n * itemsize <= g.one_step_bytes) {
    reduce_range(0, n, exchange(g, flat));
    return;
  }
  if (g.pairwise(n * itemsize)) {
    reduce_pairwise(g, flat, out);
    return;
  }
  // Each rank reduces one share of the elements, then the shares are
  // gathered: the same traffic as a ring all-reduce.
  auto bound = [&](int64_t rank) { return n * rank / world; };
  const int64_t lo = bound(g.rank), hi = bound(g.rank + 1);
  reduce_range(lo, hi, exchange(g, flat));
  const int64_t offset = exchange(g, out.narrow(0, lo, hi - lo));
  std::vector<std::pair<torch::Tensor, torch::Tensor>> copies;
  for (int64_t rank = 0; rank < world; ++rank) {
    if (rank == g.rank) continue;
    const int64_t count = bound(rank + 1) - bound(rank);
    copies.emplace_back(out.narrow(0, bound(rank), count),
                        slot(g, rank, offset, count, out));
  }
  pull(g, copies);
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

void check_out(const torch::Tensor& input, const torch::Tensor& out,
               int64_t numel) {
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == input.scalar_type() &&
                  out.device() == input.device() && out.numel() == numel,
              "peer_copy: `out` must be contiguous, on the input's device, of "
              "its dtype and hold ",
              numel, " elements");
}

// ---------------------------------------------------------------------
// H-MX8 packets (csrc/sm70_hmx8_ce_allreduce.cuh) through the staging slots.
//
// The rounds are those of the pairwise collectives, and so is the rule that
// no kernel waits for a peer: a rank packs into its own slot, the ranks meet
// on the CPU, and each then copies its peer's packet to local memory before a
// kernel unpacks it. A packet is 66 bytes per 128 bytes of float16, or 50
// with 6 bits per element (Group::hmx8_bits).
//
// A reduce-scatter result is written from float32 partial sums, so it is
// rounded once. An all-gather writes this rank's own rows from the packet it
// sends, so every rank holds the same bits.

using Half = __half;

constexpr int64_t kBlock = hmx8::kBlockElems;

// Bytes of one block's elements in a packet; its scale adds two.
int64_t block_q_bytes(const Group& g) {
  return static_cast<int64_t>(hmx8::packet_q_bytes(g.hmx8_bits));
}

int64_t packet_bytes(const Group& g, int64_t blocks) {
  return static_cast<int64_t>(
      hmx8::packet_bytes(static_cast<size_t>(blocks), g.hmx8_bits));
}

// Blocks of one row that a round carries when it carries `rows` rows.
int64_t hmx8_piece_blocks(const Group& g, int64_t rows) {
  return (g.capacity / rows - 256) / (block_q_bytes(g) + 2);
}

// Whether `rows` (the per-rank rows, `row_numel` elements each, read from
// `first`) cross the link packed.
bool use_hmx8(const Group& g, const torch::Tensor& first, int64_t row_numel) {
  const int64_t world = g.world();
  if (g.hmx8_min_bytes < 0 || !g.cuda() || (world != 2 && world != 4)) {
    return false;
  }
  if (first.scalar_type() != at::kHalf || row_numel <= 0 ||
      row_numel % kBlock != 0) {
    return false;
  }
  // The kernels read and write pairs of elements.
  if (reinterpret_cast<uintptr_t>(first.data_ptr()) % 4 != 0) return false;
  return world * row_numel * 2 >= g.hmx8_min_bytes &&
         hmx8_piece_blocks(g, world / 2) >= 1;
}

int hmx8_grid(int64_t blocks) {
  const int64_t needed = (blocks + hmx8::kWarpsPerCta - 1) / hmx8::kWarpsPerCta;
  return static_cast<int>(
      std::max<int64_t>(1, std::min<int64_t>(needed, hmx8::kMaxGridBlocks)));
}

struct Packet {
  int8_t* q;
  Half* s;
};

Packet packet_at(const Group& g, char* base, int64_t blocks) {
  return {reinterpret_cast<int8_t*>(base),
          reinterpret_cast<Half*>(base + blocks * block_q_bytes(g))};
}

char* staging_at(const Group& g, int64_t rank, int64_t offset) {
  return static_cast<char*>(g.staging[rank].data_ptr()) + offset;
}

void copy_bytes(cudaStream_t stream, char* dst, const char* src,
                int64_t nbytes) {
  C10_CUDA_CHECK(cudaMemcpyAsync(dst, src, static_cast<size_t>(nbytes),
                                 cudaMemcpyDeviceToDevice, stream));
}

void hmx8_decode(const Group& g, cudaStream_t stream, char* packet, Half* dst,
                 int64_t blocks) {
  const Packet p = packet_at(g, packet, blocks);
  hmx8::hmx8_decode_kernel<<<hmx8_grid(blocks), hmx8::kThreadsPerCta, 0,
                             stream>>>(p.q, p.s, dst, static_cast<int>(blocks),
                                       g.hmx8_bits);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Row p of `parts` (contiguous float16, `world` rows) is meant for rank p;
// `out` (contiguous, one row long) gets the sum over ranks of this rank's
// row. Recursive halving: with four ranks, rank r first trades the rows of
// r ^ 1 and r ^ 3 with r ^ 1, then the half-reduced row of r ^ 2 with r ^ 2.
void reduce_scatter_hmx8(const Group& g, const torch::Tensor& parts,
                         torch::Tensor out) {
  const int64_t world = g.world();
  const int64_t row_numel = parts.size(1);
  const int64_t row_blocks = row_numel / kBlock;
  const int64_t step = std::min(row_blocks, hmx8_piece_blocks(g, world / 2));
  const c10::DeviceIndex device = parts.get_device();
  const at::cuda::CUDAGuard guard(device);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
  const auto* src = reinterpret_cast<const Half*>(parts.data_ptr());
  auto* dst = reinterpret_cast<Half*>(out.data_ptr());
  auto row = [&](int64_t rank, int64_t block) {
    return src + rank * row_numel + block * kBlock;
  };
  const auto bytes = parts.options().dtype(at::kByte);
  torch::Tensor received =
      at::empty({packet_bytes(g, step * world / 2)}, bytes);
  char* recv = static_cast<char*>(received.data_ptr());
  torch::Tensor partial;
  if (world == 4) {
    partial = at::empty({step * kBlock}, parts.options().dtype(at::kFloat));
  }
  for (int64_t block = 0; block < row_blocks; block += step) {
    const int64_t n = std::min(step, row_blocks - block);
    const int grid = hmx8_grid(n);
    const int blocks = static_cast<int>(n);
    if (world == 2) {
      const int64_t peer = g.rank ^ 1;
      const Round round = begin_round(g);
      const Packet send = packet_at(g, staging_at(g, g.rank, round.offset), n);
      hmx8::hmx8_encode_kernel<<<grid, hmx8::kThreadsPerCta, 0, stream>>>(
          row(peer, block), send.q, send.s, blocks, g.hmx8_bits);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      finish_round(g, round);
      copy_bytes(stream, recv, staging_at(g, peer, round.offset),
                 packet_bytes(g, n));
      const Packet theirs = packet_at(g, recv, n);
      hmx8::hmx8_scatter_tp2_kernel<<<grid, hmx8::kThreadsPerCta, 0, stream>>>(
          row(g.rank, block), theirs.q, theirs.s, dst + block * kBlock, blocks,
          g.hmx8_bits);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      continue;
    }
    const int64_t near = g.rank ^ 1, far = g.rank ^ 2, diagonal = g.rank ^ 3;
    // Round 1: [the row of `near` | the row of `diagonal`] to `near`.
    const Round first = begin_round(g);
    Packet send = packet_at(g, staging_at(g, g.rank, first.offset), 2 * n);
    hmx8::hmx8_encode_kernel<<<grid, hmx8::kThreadsPerCta, 0, stream>>>(
        row(near, block), send.q, send.s, blocks, g.hmx8_bits);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    hmx8::hmx8_encode_kernel<<<grid, hmx8::kThreadsPerCta, 0, stream>>>(
        row(diagonal, block), send.q + n * block_q_bytes(g), send.s + n, blocks,
        g.hmx8_bits);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    finish_round(g, first);
    copy_bytes(stream, recv, staging_at(g, near, first.offset),
               packet_bytes(g, 2 * n));
    // Round 2: the row of `far`, summed over this rank and `near`, to `far`.
    // This rank's own row stays here in float32.
    const Round second = begin_round(g);
    Packet theirs = packet_at(g, recv, 2 * n);
    send = packet_at(g, staging_at(g, g.rank, second.offset), n);
    hmx8::hmx8_scatter_pix_tp4_kernel<<<hmx8_grid(2 * n), hmx8::kThreadsPerCta,
                                        0, stream>>>(
        row(g.rank, block), row(far, block), theirs.q, theirs.s,
        partial.data_ptr<float>(), send.q, send.s, blocks, g.hmx8_bits);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    finish_round(g, second);
    copy_bytes(stream, recv, staging_at(g, far, second.offset),
               packet_bytes(g, n));
    theirs = packet_at(g, recv, n);
    hmx8::hmx8_scatter_final_tp4_kernel<<<grid, hmx8::kThreadsPerCta, 0,
                                          stream>>>(
        partial.data_ptr<float>(), theirs.q, theirs.s, dst + block * kBlock,
        blocks, g.hmx8_bits);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

// Row r of `out` (contiguous, `world` rows as long as `input`) gets the
// input of rank r (contiguous float16), as unpacked from its packet.
// Recursive doubling: with four ranks, rank r first trades its packet with
// r ^ 2, then both packets it holds with r ^ 1, so the round that carries
// two rows is the one between neighbours.
void gather_hmx8(const Group& g, const torch::Tensor& input,
                 torch::Tensor out) {
  const int64_t world = g.world();
  const int64_t row_numel = input.numel();
  const int64_t row_blocks = row_numel / kBlock;
  const int64_t step = std::min(row_blocks, hmx8_piece_blocks(g, world / 2));
  const c10::DeviceIndex device = input.get_device();
  const at::cuda::CUDAGuard guard(device);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
  const auto* src = reinterpret_cast<const Half*>(input.data_ptr());
  auto* dst = reinterpret_cast<Half*>(out.data_ptr());
  auto row = [&](int64_t rank, int64_t block) {
    return dst + rank * row_numel + block * kBlock;
  };
  torch::Tensor received = at::empty({world / 2 * packet_bytes(g, step)},
                                     input.options().dtype(at::kByte));
  char* recv = static_cast<char*>(received.data_ptr());
  for (int64_t block = 0; block < row_blocks; block += step) {
    const int64_t n = std::min(step, row_blocks - block);
    const int64_t nbytes = packet_bytes(g, n);
    const Round first = begin_round(g);
    char* mine = staging_at(g, g.rank, first.offset);
    const Packet send = packet_at(g, mine, n);
    hmx8::hmx8_encode_local_kernel<<<hmx8_grid(n), hmx8::kThreadsPerCta, 0,
                                     stream>>>(
        src + block * kBlock, send.q, send.s, row(g.rank, block),
        static_cast<int>(n), g.hmx8_bits);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    finish_round(g, first);
    if (world == 2) {
      copy_bytes(stream, recv, staging_at(g, g.rank ^ 1, first.offset), nbytes);
      hmx8_decode(g, stream, recv, row(g.rank ^ 1, block), n);
      continue;
    }
    const int64_t near = g.rank ^ 1, far = g.rank ^ 2;
    // Round 2: the packets of this rank and of `far`, the lower rank first.
    const Round second = begin_round(g);
    char* both = staging_at(g, g.rank, second.offset);
    char* from_far = both + (far > g.rank ? nbytes : 0);
    copy_bytes(stream, both + (far > g.rank ? 0 : nbytes), mine, nbytes);
    copy_bytes(stream, from_far, staging_at(g, far, first.offset), nbytes);
    hmx8_decode(g, stream, from_far, row(far, block), n);
    finish_round(g, second);
    copy_bytes(stream, recv, staging_at(g, near, second.offset), 2 * nbytes);
    hmx8_decode(g, stream, recv, row(near & 1, block), n);
    hmx8_decode(g, stream, recv + nbytes, row(near | 2, block), n);
  }
}

// `flat` and `out` are contiguous float16 of one length, a multiple of
// `world` rows of whole blocks: the sum of the ranks' inputs, the same bits
// on every rank. A reduce-scatter, then an all-gather of the shares.
void all_reduce_hmx8(const Group& g, const torch::Tensor& flat,
                     torch::Tensor out) {
  const int64_t world = g.world();
  torch::Tensor share = at::empty({flat.numel() / world}, flat.options());
  reduce_scatter_hmx8(g, flat.view({world, -1}), share);
  gather_hmx8(g, share, out.view({world, -1}));
}

// The *_out ops: `out` must not share memory with `input`.

// `out` is contiguous, of the dtype and length of `input`.
void all_reduce_into(const Group& g, const torch::Tensor& input,
                     torch::Tensor out) {
  torch::Tensor flat = input.reshape({-1});
  out = out.view({-1});
  if (flat.numel() % g.world() == 0 &&
      use_hmx8(g, flat, flat.numel() / g.world()) &&
      reinterpret_cast<uintptr_t>(out.data_ptr()) % 4 == 0) {
    // The kernels read the memory as it lies; `flat` may be a strided view.
    all_reduce_hmx8(g, flat.contiguous(), out);
    mark(g);
    return;
  }
  for_pieces(g, flat.numel(), static_cast<int64_t>(flat.element_size()),
             [&](int64_t lo, int64_t hi) {
               reduce(g, flat.narrow(0, lo, hi - lo),
                      out.narrow(0, lo, hi - lo));
             });
  mark(g);
}

torch::Tensor all_reduce(int64_t header, int64_t rank, double timeout_s,
                         int64_t capacity, int64_t one_step_bytes,
                         int64_t pairwise_min_bytes,
                         int64_t concurrent_min_bytes, int64_t hmx8_min_bytes,
                         int64_t hmx8_bits, std::vector<torch::Tensor> staging,
                         std::vector<int64_t> side_streams,
                         torch::Tensor input) {
  const Group g{reinterpret_cast<char*>(header),
                rank,
                timeout_s,
                capacity,
                one_step_bytes,
                pairwise_min_bytes,
                concurrent_min_bytes,
                hmx8_min_bytes,
                static_cast<int>(hmx8_bits),
                staging,
                side_streams};
  const CallTimer timer{g.stats()};
  torch::Tensor out = at::empty(input.sizes(), input.options());
  all_reduce_into(g, input, out);
  return out;
}

void all_reduce_out(int64_t header, int64_t rank, double timeout_s,
                    int64_t capacity, int64_t one_step_bytes,
                    int64_t pairwise_min_bytes, int64_t concurrent_min_bytes,
                    int64_t hmx8_min_bytes, int64_t hmx8_bits,
                    std::vector<torch::Tensor> staging,
                    std::vector<int64_t> side_streams, torch::Tensor input,
                    torch::Tensor out) {
  check_out(input, out, input.numel());
  const Group g{reinterpret_cast<char*>(header),
                rank,
                timeout_s,
                capacity,
                one_step_bytes,
                pairwise_min_bytes,
                concurrent_min_bytes,
                hmx8_min_bytes,
                static_cast<int>(hmx8_bits),
                staging,
                side_streams};
  const CallTimer timer{g.stats()};
  all_reduce_into(g, input, out);
}

// Row r of `out` (contiguous, world times the length of `input`) is the
// input of rank r.
void gather_rows(const Group& g, const torch::Tensor& input,
                 torch::Tensor out) {
  const int64_t world = g.world();
  torch::Tensor flat = input.reshape({-1});
  out = out.view({world, flat.numel()});
  const int64_t itemsize = static_cast<int64_t>(flat.element_size());
  if (use_hmx8(g, flat, flat.numel()) &&
      reinterpret_cast<uintptr_t>(out.data_ptr()) % 4 == 0) {
    // As in all_reduce_into: a strided view is copied before it is packed.
    gather_hmx8(g, flat.contiguous(), out);
  } else if (g.pairwise(out.numel() * itemsize)) {
    // Recursive doubling: in round d rank r trades the d rows it has with
    // rank r ^ d. A round carries up to world / 2 rows of a piece.
    out.select(0, g.rank).copy_(flat);
    for_pieces(g, flat.numel(), itemsize * world / 2,
               [&](int64_t lo, int64_t hi) {
                 for (int64_t distance = 1; distance < world; distance <<= 1) {
                   const int64_t mine = g.rank & ~(distance - 1);
                   const int64_t theirs = mine ^ distance;
                   const int64_t offset = exchange(
                       g, out.narrow(0, mine, distance).narrow(1, lo, hi - lo));
                   out.narrow(0, theirs, distance)
                       .narrow(1, lo, hi - lo)
                       .copy_(slot(g, g.rank ^ distance, offset,
                                   distance * (hi - lo), out)
                                  .view({distance, hi - lo}));
                 }
               });
  } else {
    for_pieces(
        g, flat.numel(), static_cast<int64_t>(flat.element_size()),
        [&](int64_t lo, int64_t hi) {
          const int64_t offset = exchange(g, flat.narrow(0, lo, hi - lo));
          out.select(0, g.rank)
              .narrow(0, lo, hi - lo)
              .copy_(flat.narrow(0, lo, hi - lo));
          std::vector<std::pair<torch::Tensor, torch::Tensor>> copies;
          for (int64_t peer = 0; peer < world; ++peer) {
            if (peer == g.rank) continue;
            copies.emplace_back(out.select(0, peer).narrow(0, lo, hi - lo),
                                slot(g, peer, offset, hi - lo, flat));
          }
          pull(g, copies);
        });
  }
  mark(g);
}

// The ranks' inputs concatenated along `dim` (not negative).
torch::Tensor all_gather(int64_t header, int64_t rank, double timeout_s,
                         int64_t capacity, int64_t pairwise_min_bytes,
                         int64_t concurrent_min_bytes, int64_t hmx8_min_bytes,
                         int64_t hmx8_bits, std::vector<torch::Tensor> staging,
                         std::vector<int64_t> side_streams, torch::Tensor input,
                         int64_t dim) {
  const Group g{reinterpret_cast<char*>(header),
                rank,
                timeout_s,
                capacity,
                0,
                pairwise_min_bytes,
                concurrent_min_bytes,
                hmx8_min_bytes,
                static_cast<int>(hmx8_bits),
                staging,
                side_streams};
  const CallTimer timer{g.stats()};
  const int64_t world = g.world();
  std::vector<int64_t> stacked = input.sizes().vec();
  std::vector<int64_t> joined = stacked;
  stacked.insert(stacked.begin(), world);
  joined[dim] *= world;
  torch::Tensor out = at::empty(stacked, input.options());
  gather_rows(g, input, out);
  return out.movedim(0, dim).reshape(joined);
}

// The ranks' inputs concatenated along a dim with nothing but sizes 1 before
// it, so that `out` (contiguous) holds them one after another in rank order.
void all_gather_out(int64_t header, int64_t rank, double timeout_s,
                    int64_t capacity, int64_t pairwise_min_bytes,
                    int64_t concurrent_min_bytes, int64_t hmx8_min_bytes,
                    int64_t hmx8_bits, std::vector<torch::Tensor> staging,
                    std::vector<int64_t> side_streams, torch::Tensor input,
                    torch::Tensor out) {
  const Group g{reinterpret_cast<char*>(header),
                rank,
                timeout_s,
                capacity,
                0,
                pairwise_min_bytes,
                concurrent_min_bytes,
                hmx8_min_bytes,
                static_cast<int>(hmx8_bits),
                staging,
                side_streams};
  const CallTimer timer{g.stats()};
  check_out(input, out, g.world() * input.numel());
  gather_rows(g, input, out);
}

// `input` and `output` are contiguous, of one dtype and length, divisible by
// the number of ranks.
void all_to_all(int64_t header, int64_t rank, double timeout_s,
                int64_t capacity, int64_t concurrent_min_bytes,
                std::vector<torch::Tensor> staging,
                std::vector<int64_t> side_streams, torch::Tensor output,
                torch::Tensor input) {
  const Group g{reinterpret_cast<char*>(header),
                rank,
                timeout_s,
                capacity,
                0,
                -1,
                concurrent_min_bytes,
                -1,
                8,
                staging,
                side_streams};
  const CallTimer timer{g.stats()};
  const int64_t world = g.world();
  torch::Tensor received = output.view({world, -1});
  exchange_parts(
      g, input.view({world, -1}),
      [&](int64_t lo, int64_t hi, const std::vector<torch::Tensor>& rows) {
        received.select(0, g.rank).narrow(0, lo, hi - lo).copy_(rows[g.rank]);
        std::vector<std::pair<torch::Tensor, torch::Tensor>> copies;
        for (int64_t peer = 0; peer < world; ++peer) {
          if (peer == g.rank) continue;
          copies.emplace_back(received.select(0, peer).narrow(0, lo, hi - lo),
                              rows[peer]);
        }
        pull(g, copies);
      });
  mark(g);
}

// Recursive halving over the rows of `parts` (row p is meant for rank p): in
// round d rank r keeps the rows that agree with r in bit d and sends the
// others to rank r ^ d. The rounds and sums are those of reduce_pairwise, so
// the result is bitwise this rank's share of the pairwise all-reduce.
void reduce_scatter_pairwise(const Group& g, const torch::Tensor& parts,
                             torch::Tensor out, torch::Tensor work) {
  const int64_t world = g.world();
  const int64_t itemsize = static_cast<int64_t>(parts.element_size());
  // Partial sums of the rounds before the last; the last writes `out`. The
  // caller may pass it (of the shape of `parts`), else it is allocated here.
  // A round carries up to world / 2 rows of a piece.
  for_pieces(
      g, parts.size(1), itemsize * world / 2, [&](int64_t lo, int64_t hi) {
        torch::Tensor source = parts;
        for (int64_t distance = 1; distance < world; distance <<= 1) {
          const int64_t step = 2 * distance;
          const int64_t keep = g.rank & (step - 1);
          const int64_t send = keep ^ distance;
          const int64_t count = world / step;
          const int64_t offset = exchange(
              g, source.slice(0, send, world, step).narrow(1, lo, hi - lo));
          torch::Tensor theirs =
              slot(g, g.rank ^ distance, offset, count * (hi - lo), parts)
                  .view({count, hi - lo});
          torch::Tensor mine =
              source.slice(0, keep, world, step).narrow(1, lo, hi - lo);
          torch::Tensor target;
          if (step >= world) {
            target = out.narrow(0, lo, hi - lo).view({1, hi - lo});
          } else {
            if (!work.defined()) work = at::empty_like(parts);
            target = work.slice(0, keep, world, step).narrow(1, lo, hi - lo);
            source = work;
          }
          const bool upper = (g.rank & distance) != 0;
          sum(target, upper ? std::vector<torch::Tensor>{theirs, mine}
                            : std::vector<torch::Tensor>{mine, theirs});
        }
      });
}

// Row p of `parts` (contiguous, `world` rows) is meant for rank p; `out`
// (contiguous, one row long) gets the sum over ranks of this rank's row.
void reduce_scatter_rows(const Group& g, const torch::Tensor& parts,
                         torch::Tensor out, torch::Tensor work = {}) {
  out = out.view({-1});
  if (use_hmx8(g, parts, parts.size(1)) &&
      reinterpret_cast<uintptr_t>(out.data_ptr()) % 4 == 0) {
    // The packed rounds keep their partial sums in float32 scratch of their
    // own; `work` belongs to the exact pairwise exchange below.
    reduce_scatter_hmx8(g, parts, out);
  } else if (g.pairwise(parts.numel() *
                        static_cast<int64_t>(parts.element_size()))) {
    reduce_scatter_pairwise(g, parts, out, work);
  } else {
    exchange_parts(
        g, parts,
        [&](int64_t lo, int64_t hi, const std::vector<torch::Tensor>& rows) {
          sum_peers(g, out.narrow(0, lo, hi - lo), rows);
        });
  }
  mark(g);
}

// `input` splits into one equal part per rank along `dim` (not negative);
// returns the sum over ranks of the part meant for this rank.
torch::Tensor reduce_scatter(int64_t header, int64_t rank, double timeout_s,
                             int64_t capacity, int64_t pairwise_min_bytes,
                             int64_t concurrent_min_bytes,
                             int64_t hmx8_min_bytes, int64_t hmx8_bits,
                             std::vector<torch::Tensor> staging,
                             std::vector<int64_t> side_streams,
                             torch::Tensor input, int64_t dim) {
  const Group g{reinterpret_cast<char*>(header),
                rank,
                timeout_s,
                capacity,
                0,
                pairwise_min_bytes,
                concurrent_min_bytes,
                hmx8_min_bytes,
                static_cast<int>(hmx8_bits),
                staging,
                side_streams};
  const CallTimer timer{g.stats()};
  const int64_t world = g.world();
  torch::Tensor moved = input.movedim(dim, 0).contiguous();
  std::vector<int64_t> shape = moved.sizes().vec();
  shape[0] /= world;
  torch::Tensor out = at::empty(shape, moved.options());
  reduce_scatter_rows(g, moved.view({world, -1}), out);
  return out.movedim(0, dim).contiguous();
}

// `input` splits into one equal part per rank along a dim with nothing but
// sizes 1 before it; `out` (contiguous) gets the sum of this rank's part.
// `work`, if given, holds the pairwise exchange's partial sums (contiguous,
// of the input's dtype and length).
void reduce_scatter_out(int64_t header, int64_t rank, double timeout_s,
                        int64_t capacity, int64_t pairwise_min_bytes,
                        int64_t concurrent_min_bytes, int64_t hmx8_min_bytes,
                        int64_t hmx8_bits, std::vector<torch::Tensor> staging,
                        std::vector<int64_t> side_streams, torch::Tensor input,
                        torch::Tensor out, std::optional<torch::Tensor> work) {
  const Group g{reinterpret_cast<char*>(header),
                rank,
                timeout_s,
                capacity,
                0,
                pairwise_min_bytes,
                concurrent_min_bytes,
                hmx8_min_bytes,
                static_cast<int>(hmx8_bits),
                staging,
                side_streams};
  const CallTimer timer{g.stats()};
  const int64_t world = g.world();
  check_out(input, out, input.numel() / world);
  torch::Tensor parts = input.contiguous().view({world, -1});
  torch::Tensor rows;
  if (work.has_value()) {
    check_out(input, *work, input.numel());
    rows = work->view({world, -1});
  }
  reduce_scatter_rows(g, parts, out, rows);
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
      "int capacity, int one_step_bytes, int pairwise_min_bytes, "
      "int concurrent_min_bytes, int hmx8_min_bytes, int hmx8_bits, Tensor[] "
      "staging, "
      "int[] side_streams, Tensor input) -> Tensor",
      &all_reduce);
  m.def(
      "peer_copy_all_reduce_out(int header, int rank, float timeout_s, "
      "int capacity, int one_step_bytes, int pairwise_min_bytes, "
      "int concurrent_min_bytes, int hmx8_min_bytes, int hmx8_bits, Tensor[] "
      "staging, "
      "int[] side_streams, Tensor input, Tensor(a!) out) -> ()",
      &all_reduce_out);
  m.def(
      "peer_copy_all_gather(int header, int rank, float timeout_s, "
      "int capacity, int pairwise_min_bytes, int concurrent_min_bytes, "
      "int hmx8_min_bytes, int hmx8_bits, Tensor[] staging, int[] "
      "side_streams, Tensor input, "
      "int dim) -> Tensor",
      &all_gather);
  m.def(
      "peer_copy_all_gather_out(int header, int rank, float timeout_s, "
      "int capacity, int pairwise_min_bytes, int concurrent_min_bytes, "
      "int hmx8_min_bytes, int hmx8_bits, Tensor[] staging, int[] "
      "side_streams, Tensor input, "
      "Tensor(a!) out) -> ()",
      &all_gather_out);
  m.def(
      "peer_copy_all_to_all(int header, int rank, float timeout_s, "
      "int capacity, int concurrent_min_bytes, Tensor[] staging, int[] "
      "side_streams, Tensor(a!) output, Tensor input) -> ()",
      &all_to_all);
  m.def(
      "peer_copy_reduce_scatter(int header, int rank, float timeout_s, "
      "int capacity, int pairwise_min_bytes, int concurrent_min_bytes, "
      "int hmx8_min_bytes, int hmx8_bits, Tensor[] staging, int[] "
      "side_streams, Tensor input, "
      "int dim) -> Tensor",
      &reduce_scatter);
  m.def(
      "peer_copy_reduce_scatter_out(int header, int rank, float timeout_s, "
      "int capacity, int pairwise_min_bytes, int concurrent_min_bytes, "
      "int hmx8_min_bytes, int hmx8_bits, Tensor[] staging, int[] "
      "side_streams, Tensor input, "
      "Tensor(a!) out, Tensor(b!)? work=None) -> ()",
      &reduce_scatter_out);
  m.def("peer_copy_close(int header, int rank) -> ()", &close_group);
}
