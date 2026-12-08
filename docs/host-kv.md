# Host KV: how it works and when to use it

Host KV keeps the attention history of every active session in system RAM instead of GPU memory. The GPU keeps the model, the attention index and a small pool of the pages it reads right now. On four V100 32 GB GPUs this lets **eight 512K sessions run at the same time** with a 98 GiB store (eight 1M sessions with 192 GiB), where GPU KV runs two or three and queues the rest. It costs **2–4 ms per decode round**. An optional SSD keeps the pages across restarts.

![Host KV: the GPU keeps the model, the attention index and hot pages; RAM keeps the full K/V history of every session; an optional SSD keeps pages across restarts](images/host-kv.svg)

This page explains the idea, the numbers and the use cases. Settings, requirements and checks are in [KV offload: Host KV](kv-offload.md#host-kv-long-context).

## Why we built it

- **GPU memory runs out first.** After the model and runtime buffers, a 32 GB V100 has about 6.3 GiB left for the KV cache. Across four GPUs that holds 1.2–1.9 million tokens: two or three full 512K sessions at a time. The other requests wait in the queue (see [below](#eight-long-sessions-at-once)).
- **Teams keep long sessions open.** A small team working all day with coding agents and long documents keeps many long sessions open and comes back to them hours or days later. When the GPU pool is full, older sessions are evicted, and coming back to a 32K document then costs **8.5 s** of recomputation (33 s at 128K).
- **The memory is already in the server.** V100 servers usually have far more system RAM and NVMe storage than VRAM.
- **The model does not read the whole history.** Qwen3.8 Flash-Next uses sparse attention (QSA): a compressed index scores the past tokens, and each step reads only the selected groups. Most of the history can therefore stay off the GPU without being touched.

## Eight long sessions at once

A GPU KV pool of 1.2–1.8 million tokens does not mean that eight long sessions run at once. Every request that is decoding needs **all of its K/V in GPU memory**, and the scheduler admits a request only when its blocks fit. The number of long requests that run together is therefore at most the pool size divided by the context length, and in practice lower: each running request also takes its own recurrent-state and drafter blocks from the same pool, the pool is allocated in whole blocks, and it has to absorb each request's growth while it decodes. Even eight requests of 150–230K each start to queue or get preempted before the pool is nominally full. A CPU KV pool does not change this limit: it keeps the K/V of evicted or preempted requests so that they do not have to be recomputed when they get their turn, but they still wait for that turn.

**Idle sessions get pushed out.** The GPU pool is shared by every session the team has open, not only by the requests that are running. Two or three long requests at full length fill it, and the cached K/V of the other sessions is evicted to the CPU pool, or dropped once that is full too. When such a session sends its next turn, its whole prefix has to be loaded back to the GPU first: about **0.6 s for 32K and 0.9 s for 128K** from CPU memory, or **8.6 s and 33 s** of recomputation if it was dropped ([measured](performance.md#coming-back-to-a-document) on PCIe with DFlash2). With Host KV every session's K/V stays where it is, in RAM. A returning session continues without copying its K/V back to the GPU; at most its compressed index and recurrent state are restored, which are much smaller.

With Host KV the full history is in RAM and the GPU only needs the index and the hot pages, so the limit becomes the host store:

| Sessions running at once, each at full length | 256K | 512K | 1M |
| --- | ---: | ---: | ---: |
| GPU KV, AWQ + MTP4 (1,194,816-token pool) | at most 4 | 2 | 1 |
| GPU KV, AWQ + DFlash2 (1,851,676-token pool) | at most 7 | 3 | 1 |
| Host KV, 98 GiB store | **8** | **8** | 6–7 |
| Host KV, 192 GiB store | **8** | **8** | **8** |

- GPU KV rows: the 512K column is the startup log's "Maximum concurrency" (2.28× and 3.53×), which counts every request at the full 512K plus its own recurrent-state and drafter blocks. The 256K column is only an upper bound (the pool divided by 256K): the block pool is shared by attention K/V and those per-request state blocks, so each extra running request takes room from the attention tokens and fewer 256K requests fit in practice. The pool itself is sized at startup from `--max-num-seqs`, the CUDA graph capture sizes and the draft width, so a configuration with more concurrency starts with a smaller pool. A 1M context needs the 1M checkpoint view and `--max-model-len 1048576`.
- Host KV rows: the engine's startup plan at 512K with 98 GiB (measured; eight is set by the GPU recurrent-state slots and `--max-num-seqs 8`) and the planner arithmetic of 0.2.0rc15 for 1M (seven with DFlash2 and six with MTP4 at 98 GiB, eight at 192 GiB). In this setup eight is the limit of those slots and of `--max-num-seqs`, not of the host store.
- When a session does not fit, it waits in the queue. Host KV never rejects a request or returns an error for lack of memory; it waits like a full GPU pool does.

## How it works

### Where everything lives

| Part | Where | Notes |
| --- | --- | --- |
| Model weights | GPU | The PLE embedding tables stay in RAM in every mode (about 48 GiB for AWQ). |
| Attention index | GPU, split across the four GPUs | Decides which past tokens each step reads. |
| Recurrent (linear attention) state | GPU | Checkpoints are kept in RAM so a conversation can resume at the end of its last turn. |
| Hot pages | GPU, in the free part of the index region | Holds the pages that attention reads now. Grows and shrinks with load and always holds every admitted request's working set (see below). |
| Full main K/V history | RAM (`/dev/shm`) | INT8 by default. This is where the capacity comes from. |
| MTP draft K/V | RAM by default | Read through the hot pages like the target. Can be kept on the GPU instead. |
| SSD copy | Optional | Pages are written after 300 s and read back after a restart. |

### How GPU memory is divided

In Host KV mode the GPU memory left for KV after the weights, activations and CUDA graphs is split into three parts. The numbers are the startup plans of the 0.2.0 acceptance (per GPU, INT8, 98 GiB store, eight sequences, 512K):

| Part | PCIe, AWQ + MTP5 | NVLink, NVFP4 + MTP5 | What it holds |
| --- | ---: | ---: | --- |
| Recurrent-state segment | 0.54 GiB (9%) | 1.67 GiB (28%) | The linear-attention state of every sequence slot, reserved for `--max-num-seqs` at startup. Asynchronous MTP without state replay keeps a state per draft position, hence the larger NVLink share. |
| Prefill staging | 0.15 GiB (3%) | 0.15 GiB (2%) | Buffers for writing new K/V to RAM during prefill. |
| Shared index and hot region | **4.98 GiB (88%)** | **4.24 GiB (70%)** | The attention index of running requests, the index of recently used sessions, and the hot pages. |
| Total KV budget | 5.68 GiB | 6.08 GiB | |

The hot pages have no fixed share. They live in the index pages that are not in use (a fixed scratch of about 0.01 GiB aside), so their size depends on the load:

- **Light load:** almost the whole shared region serves as hot pages: up to about 190,000 four-token groups per layer on each GPU on PCIe (160,000 on NVLink). Most selected tokens are then already on the GPU, and little crosses PCIe.
- **Eight 512K sessions running:** the region holds the index of 45 such sessions on PCIe (38 on NVLink), so eight take about **18% (21%)** of it. The other ~80% is still available for hot pages and for the index of idle sessions.
- **Never below the working set:** a floor keeps enough hot pages for every admitted request's current selection.

When running requests grow, space is taken in this order: first the index of idle sessions, then hot pages down to the floor, and only then a request is preempted.

**Why this design:**

- **About 20× less GPU memory per session.** With GPU KV one 512K session takes 44% of the KV pool (MTP4); with Host KV its index takes about 2% of the shared region, because the K/V itself is in RAM.
- **Nothing is reserved and left idle.** The same pages serve the running requests, recently used sessions and the hot pages, so a lightly loaded server reads almost everything from GPU memory and a busy one still fits eight long sessions.
- **Running requests come first.** Idle sessions and hot pages give way before any running request is preempted.
- **Returning sessions resume fast.** If a session's index is still on the GPU it continues at once; otherwise only its index is copied back from RAM, not its K/V.

### One decode step

1. **Select.** Each GPU scores its part of the attention index and the GPUs agree on the top groups of past tokens for every row in the batch.
2. **Fetch only what is missing.** Groups already in the hot pages are read in place. Each missing group (four tokens of one layer on one GPU) is copied from RAM over PCIe once, even if several rows selected it.
3. **Attend.** Attention runs on the hot pages, exactly as it would on GPU KV.
4. **Write.** New K/V is written through to RAM as it is generated.

The traffic per step is small. For example, if two verify rows select groups `[834, 846]` and `[835, 846, 864]`, one GPU needs three distinct local groups. If one is already hot, it copies two groups of 2,080 bytes each: **4,160 bytes** for that layer.

### Prefill, revisits and restarts

- **Prefill** computes on the GPU as usual and writes the new K/V to RAM in coalesced copies.
- **Revisits** find their prefix in RAM. Recurrent-state checkpoints let a conversation continue from the end of its last turn without recomputing it.
- **Restarts:** with an SSD tier, pages are written after a 300 s delay, so pages that are replaced or evicted in that window are never written. After a restart they are read back into RAM.

## How much fits

| Four V100 32 GB, INT8 KV | GPU KV only | Host KV, 98 GiB store |
| --- | ---: | ---: |
| NVLink, NVFP4 + MTP5 (same launch) | 1,305,719 tokens | **7,330,944 tokens (5.6×)** |
| PCIe, AWQ | 1,194,816 tokens (MTP4) | **7,329,312 tokens** (MTP5) |

- **Per token,** the host store takes about 13.2 KB with DFlash2 and 14.4 KB with MTP4 (INT8, all four GPUs together), so 1 GiB holds about 81,000 or 75,000 tokens. The main K/V of eight sessions needs:

| Eight sessions of | DFlash2 | MTP4 |
| ---: | ---: | ---: |
| 256K | 26 GiB | 28 GiB |
| 512K | 52 GiB | 56 GiB |
| 1M | 104 GiB | 112 GiB |

  The store also holds recurrent-state checkpoints and drafter pages, so leave headroom; the Host KV plan in the startup log gives the real limits for your settings.

- **FP16 KV** holds about half as many tokens (3,832,192 in the same 98 GiB) and is slower (see [Limits](#limits-in-020)); keep the INT8 default.
- **Long contexts** (planner arithmetic in 0.2.0rc15, AWQ, INT8, 8 sequences):

| Context per session | Host store | Sessions that fit at full length |
| ---: | ---: | ---: |
| 512K | 98 GiB | 8 |
| 1M | 98 GiB | 7 with DFlash2, 6 with MTP4 |
| 1M | 192 GiB | 8 |

Eight 1M-token sessions need 24.38 GiB of main K/V per GPU if kept in VRAM, against about 6.3 GiB available; in RAM they need 103.66 GiB ([#321](https://github.com/Leonccaa/ReVolta/pull/321)). A public report ran one request with **1,041,485 prompt tokens** in Host KV mode on four NVLink V100s with a 256 GiB store ([#199](https://github.com/Leonccaa/ReVolta/issues/199)).

## Plan the server

| Part | Size | Notes |
| --- | --- | --- |
| PLE embedding tables | about 48 GiB (AWQ), 27 GiB (FP4-Local) | In RAM in every KV mode. |
| Host KV store | from the table above | `host_store_gib`; lives in `/dev/shm`, so give the container a larger `--shm-size`. |
| Operating system, page cache, other processes | leave 16–32 GiB | |
| SSD tier (optional) | about the same bytes per token as the store | For eight 1M sessions, about 110–120 GB of pages. Use a local NVMe drive. |

As a rule of thumb: about 128 GiB of RAM for eight 256K sessions, 160 GiB for eight 512K and 256 GiB or more for eight 1M with AWQ. The reference 128 GiB host runs the 48 GiB example store from [KV offload](kv-offload.md#configure-host-kv).

## What it costs

Same launch on fully connected NVLink, 0.2.0, NVFP4 + MTP5, INT8 KV, only the KV mode differs:

| Requests | GPU KV, ms per round | Host KV, ms per round | GPU KV, output tok/s | Host KV, output tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 16.43 | 19.68 (+3.3) | 136.1 | 113.6 |
| 4 | 23.45 | 27.58 (+4.1) | 370.9 | 314.1 |
| 8 | 32.81 | 35.11 (+2.3) | 532.4 | 503.3 (−5.5%) |

Accepted draft length was the same in both modes. On PCIe with AWQ + DFlash2 (0.2.0rc15), Host KV added 1.8 / 2.7 / 4.1 ms per round at 1 / 4 / 8 requests, and total output at eight requests fell from 338.1 to 316.3 tok/s (−6.4%). Both tests use short prompts; with long contexts the cost also depends on how many selected pages are not yet hot.

## When to use it

**Host KV fits when:**

- A small or medium team shares one server for long-running work: coding agents, long documents and research sessions that stay open for hours and are revisited over days.
- The active sessions together need more context than the GPU pool holds, for example eight 512K sessions (4.2 million tokens) against a 1.3 million-token GPU pool.
- The server has plenty of RAM and an NVMe SSD. Plan the RAM as in [Plan the server](#plan-the-server).

**Stay with GPU KV when:**

- A few sessions at a time fit in the GPU pool (about 1.2–1.9 million tokens in total).
- The lowest latency per token matters most; Host KV adds 2–4 ms per round.
- The server has little RAM beyond the PLE table.

GPU KV with the CPU and SSD prefix cache sits in between: active sessions stay on the GPU, and a 32K prefix that was pushed out comes back in **0.6 s** from CPU memory or **1.0 s** from SSD after a restart. See [Choose a mode](kv-offload.md#choose-a-mode).

## Turn it on

Start from the [reference launch](getting-started.md) and replace `--kernel-config` and `--kv-transfer-config`:

```bash
--kernel-config '{"ple_disk_cascade": false,
    "long_context_kv": {"enabled": true, "host_store_gib": 98}}' \
--kv-transfer-config '{"kv_connector": "OffloadingConnector", "kv_role": "kv_both"}' \
```

Give the container a `--shm-size` larger than the store. At startup each worker logs the Host KV plan with the pool sizes and how many full-length requests fit; the engine refuses to start, and says what to change, if one request of `--max-model-len` does not fit. Requirements, the SSD tier and every setting: [KV offload: Host KV](kv-offload.md#host-kv-long-context) and the [reference](kv-offload-reference.md).

## INT8 index keys (0.2.1)

On NVIDIA SM70 the compressed index keys of the QSA layers are stored as INT8 by default ([#414](https://github.com/Leonccaa/ReVolta/pull/414)). Each 128-wide key becomes a 132-byte row: 128 signed codes and one FP32 scale (`absmax / 127`). The readers dequantize to FP16 before the unchanged scoring. The index pages shrink by about 48%, so in Host KV mode the GPU history segment holds about **1.8 times as many blocks** in the same memory. The raw key ring and the main K/V are unchanged.

Offline on real queries and keys (12 prompts from 8K to 989K tokens, all 12 QSA layers), top-k recall at decode was 0.994 on average (p1 0.984, minimum 0.982), and the groups that flipped were almost all at the selection boundary. End to end, 10 of 11 greedy prompts matched and the mean KL stayed at or below 0.013. Set `"qsa_index_int8": false` in `--kernel-config` to keep FP16 index pages. The page format is part of the SSD page identity: pages written in one format are not read back by a launch that uses the other.

## 16 concurrent sessions

For 16 concurrent requests with Host KV, use `--max-num-seqs 16`, `"num_speculative_tokens": 5` in `--speculative-config` (the reference launch uses 4, which caps the schedule's 5 at 4) and the MTP schedule `"num_speculative_tokens_per_batch_size": [[1,3,5],[4,8,3],[9,16,3]]`. Measurements and trade-offs: [Performance](performance.md#16-concurrent-requests).

## DCP1 replica dedup

With decode context parallel 1 (DCP1) and a tensor-parallel size of twice the model's KV heads, every KV head is held by two ranks, and both write the same main K/V to the host store. Replica dedup lets the two ranks share one half-row host copy of the target's main K/V instead of each keeping a full row ([#495](https://github.com/Leonccaa/ReVolta/pull/495)). MTP draft data stays private to each rank, and recurrent-state pages keep full rows.

- **When it applies:** Host KV with `main_kv_placement: "host"` (the default), DCP1, and tensor parallel equal to twice the KV heads, for example TP4 with Qwen3.8 Flash-Next or Qwen4-35B-A3B. Other configurations, including the TP4 + DCP2 forms in the [support matrix](known-limits.md#support-matrix), are not affected.
- **Default:** on. Set `"host_kv_dedup_replicas": false` inside `long_context_kv` in `--kernel-config` to keep full rows per rank.
- **Capacity:** on the same host budget the store holds more main K/V tokens: 7,002,128 instead of 3,994,752 for Qwen3.8 Flash-Next with 107 GiB (+75%), and 4,593,520 instead of 2,823,648 for Qwen4-35B-A3B with 64 GiB (+63%). Sixteen 1M-token Qwen4-35B-A3B sessions need a store of at least about 215 GiB, which leaves almost no spare pages; 240 GiB is comfortable.
- **Speed:** decode at 1, 4 and 8 requests was within run-to-run noise of full rows.
- **SSD tier:** the setting changes the persistent page layout. Pages written with the other setting are not read back, and the new pages go to a new subdirectory of `root_dir`. After switching, remove the old subdirectories or point `root_dir` at an empty directory; until then they count as old-namespace orphan bytes and use quota.
- **Validated:** four V100 32 GB GPUs, TP4 DCP1 with INT8 Host KV, on PCIe: Qwen3.8 Flash-Next and Qwen4-35B-A3B with decode speed, GSM8K, needle retrieval and full-length concurrent decode, and with SSD read-back after a host-pool eviction and after a restart (outputs token-exact against the first answers). Qwen4-35B-A3B (MTP3) on NVLink with decode speed, GSM8K, needle retrieval and host-page reuse. Qwen3.8 Flash-Next was not run on NVLink with dedup; the setting changes only the host storage layout, not the GPU interconnect path.

## Qwen4-35B-A3B

Host KV also serves Qwen4-35B-A3B: TP4 with DCP1 or DCP2 is supported, TP2 runs but is not optimized. Which weight and KV formats were run in each form is in the table there. How to turn it on, which configurations were tested and what they measured: [Qwen4-35B-A3B: Host KV](qwen4-35b-a3b.md#host-kv).

## Shutdown order

With Host KV, a stop first drains requests and the Host KV traffic, then shuts the scheduler down, which runs the final SSD flush, publishes the pages atomically and closes the pool, and only then stops the executor ([#415](https://github.com/Leonccaa/ReVolta/pull/415)). Releasing a large registered host pool can take longer than the shutdown budget; it used to run inside that budget and could skip the final flush. The executor is always stopped afterwards, also when the flush times out. With `--shutdown-timeout 0` requests are aborted and the final flush is skipped, as before. A real Host KV + SSD stop and the read-back after a restart were not run for this change. See [Shutdown and diagnostics](configuration.md#shutdown-and-diagnostics).

## Limits in 0.2.0

- With FP16 main K/V in Host KV mode, 0.2.0 read the hot pages with the generic Triton reader; the native reader it added for Host KV covered INT8 only. In the 0.2.0 NVLink test FP16 Host KV took 0.8–2.9 ms more per round than INT8 and held half the tokens, so keep the INT8 default.
- A public 1M-context report compared the two Host KV formats in 0.2.0 on one NVLink machine: the same launch with `--kv-cache-dtype` and the host pool size changed together (192 GiB INT8 against 384 GiB FP16) ([#398](https://github.com/Leonccaa/ReVolta/issues/398)). Against the INT8 run, FP16's output throughput came in 9.9–11.5% lower at concurrency 1, 4 and 8 and level at 2 (195.0 against 194.3 tok/s). On long requests FP16 took longer: 40.7 s against 29.3 s on a 211K five-needle retrieval (+39%), 241.0 s against 160.1 s on a 978,264-token request (+51%). Half the host memory held a pool that was close, not equal: 14,363,232 host tokens in 191.98 GiB of INT8 against 15,016,768 in 383.98 GiB of FP16. FP16 accepted 1.6 percentage points more draft tokens (48.1% against 46.5%); that report observed no answer-quality difference.
- Since 0.2.1 the FP16 hot pool is read with the native paged H12 reader by default ([#400](https://github.com/Leonccaa/ReVolta/pull/400), [#406](https://github.com/Leonccaa/ReVolta/pull/406)); `"sm70_qsa_paged_fp16_h12": false` in `--kernel-config` turns it off. The target layer admits it only on a V100 under Model Runner V2, TP4 with main K/V sharded over DCP2, an FP16 model and `--kv-cache-dtype float16`; a launch that keeps the reference `--kv-cache-dtype auto` resolves to INT8 and uses the INT8 reader. Reader alone on one V100 at 8K–128K, against the Triton FP16 reader: 3.1–3.4× faster. On 4×V100 PCIe (TP4/DCP2), same window, option off against on, time per round with FP16 Host KV fell from 25.21 to 24.44 ms at 32K and from 25.08 to 24.09 ms at 128K (NVFP4 + MTP5), and from 25.98 to 24.80 ms and 25.50 to 24.36 ms (AWQ + DFlash2). Prefill was unchanged. INT8 stays the default choice.
- Host KV with DFlash2 is supported but was not tested separately in the 0.2.0 acceptance.
- Reading Host KV pages back from SSD after a restart was not measured in the 0.2.0 acceptance.
- Changing `qsa_dcp_index_shard` changes the page layout; SSD pages written with the other value are not read back.
