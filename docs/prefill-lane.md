# Prefill lane

The prefill lane prefills long prompts beside the running decodes. Each worker runs a second model runner on a side thread, on a partition of the GPU's SMs, while the main path keeps decoding the other requests on the rest. Without it, a 64K prefill holds the main path's steps and every running decode waits behind it; with it, the decodes keep their speed. On four PCIe V100s with Qwen4-35B-A3B FP8 (two 48–64K prefills and four decodes running), the decodes' time per output token went from about 135 ms to 7–9 ms.

## On by default

From 0.3.0 the lane is on by default for Qwen4-35B-A3B and Qwen3.8 Flash-Next: no argument is needed. Turn it off with:

```bash
vllm serve <model> ... --prefill-lane-config '{"enabled": false}'
```

At start-up the log says `Prefill lane ready: ...` when it runs, and the server logs `Prefill lane job N: ...` for each completed lane job. A prompt can span several jobs.

What happens when the lane cannot run depends on how it was turned on:

| `--prefill-lane-config` | Lane cannot run at start-up |
|---|---|
| not given (the model profile turns it on) | the lane turns itself off, the log says `Prefill lane disabled: <reason>` (WARNING), and the server runs without it (see below) |
| `'{"enabled": true}'` | start-up fails with the reason and what to change |
| `'{"enabled": false}'` | the lane is off |

On by the profile, when the KV cache would not hold one `--max-model-len` request with the lane, the lane turns itself off before the KV cache is allocated and gives its memory back to it. With `{"enabled": true}` start-up fails there instead. The error gives the reason, how much a GPU's KV cache would grow at most without the lane (profiled again, so it can differ a little from `Prefill lane takes X GiB from the KV cache`; not given with a fixed `--kv-cache-memory-bytes`), and what to change: raise `--gpu-memory-utilization` (or `--kv-cache-memory-bytes`), lower `--max-model-len`, lower `chunk_tokens` and `chunk_tokens_full`, or turn the lane off. Smaller chunks leave more KV cache but make an idle long prompt slower (see [PCIe and NVLink](#pcie-and-nvlink)); with a fixed `--kv-cache-memory-bytes` they and turning the lane off help only with Host KV. Fix the settings the reason names first (such as `host_pool_gib` or `state_blocks` under `long_context_kv` in `--kernel-config`).

Start-up then profiles the main path again without the lane (a fixed KV cache size stays as given), so the KV cache gets back nearly all the memory the lane held; the log says `Prefill lane off: KV cache memory profiled again without it: <size> GiB (<size> GiB with it).` With Qwen4-35B-A3B at TP2 on a 16 GB budget with Host KV, the KV cache was 0.99 GiB per GPU after the lane turned itself off (0.55 GiB with the lane), against 1.04 GiB with the lane off from the start ([Qwen4, 16 GB cards](qwen4-35b-a3b.md#16-gb-cards-experimental)).

**Turned off by itself or off from the start.** When the lane turns itself off during KV cache planning, the main path keeps the scheduling limit it already has. If the lane's `main_step_tokens` lowered that limit (it is below `--max-num-batched-tokens` and you did not set `max_num_scheduled_tokens`), the main path's per-token buffers have already been sized and its memory profiled for that step, so it does not go back to `--max-num-batched-tokens`; the log starts with `The main path keeps the prefill lane's step of <n> tokens`. A long prompt then prefills in chunks of up to that limit, subject to block alignment and other requests. With `{"enabled": false}` from the start, the main path runs the full step. In one test (4 V100 32 GB, Qwen4-35B-A3B NVFP4 with MTP, TP4, GPU KV cache, `--max-model-len 262144`, `--max-num-seqs 8`, `--max-num-batched-tokens 8192`, `--gpu-memory-utilization` 0.39, mean of two runs) a 100,000-token prompt took 21.05 s to its first token after the lane turned itself off (a step of 1,200 tokens, 2.74 GiB of KV cache per GPU) and 15.12 s with the lane off from the start (2.17 GiB, 21% less). A 16 GB Host KV test differs: it used `--max-num-batched-tokens 1024`, below the 1,200-token step, so the lane lowered no limit and the step was the same either way, and the KV cache was about the same (0.99 and 1.04 GiB, see above). There a long prompt first waited for GPU hot-page pool space behind three running short requests (the log starts with `Long-context admission is holding requests back: the GPU hot-page pool is full`), so its first token took 260.6 s after the lane turned itself off against 66.9 s with the lane off from the start; that wait, not the step, made the difference. If prompt speed matters more than KV cache, or you serve long prompts beside other requests on a 16 GB card, set `{"enabled": false}`; otherwise leave the lane to the profile. With the default `peer_copy` backend and `device` staging, a lane the profile turned on also turns itself off before the main path's buffers are sized when the GPUs lack peer access, and the main path then gets its normal step back. The experimental `peer_copy_staging: "host"` needs no peer access, so there the lane can still run and everything above still applies.

The lane cannot run at start-up, with the reason in the log or the error, when:

- the TP GPUs have no CUDA peer access between them (the lane's collectives copy through peer memory), unless `peer_copy_staging` is `host` (experimental, see below). The log says `Prefill lane disabled: the GPUs have no peer-to-peer access between them (the tensor-parallel GPUs cannot all map each other's memory ...)`. Not run on a machine without peer access: the test machines have it; unit tests cover that every rank turns the lane off;
- `--max-num-seqs` is under 2 (a lane job takes a request slot);
- its chunks would be under 257 tokens (`--max-num-batched-tokens` or `chunk_tokens` too small);
- the KV cache would not hold one `--max-model-len` request with the lane;
- after the KV cache is allocated, less than the lane's activation peak plus `post_kv_reserve_mib` is free, or the lane needs more than it set aside (the log gives the value to set);
- a setting it does not cover is on: a KV connector other than the OffloadingConnector, the long-context KV mode with the main K/V on the GPU, the host KV static hot pool, the SM70 FP8 visible dense prefill MM, online QPN8, AWQ g128 exact-dense prefill, or a draft method other than MTP and DFlash.

None of these is on in the default configurations; the published Flash-Next AWQ checkpoints are g32. With the PLE CPU offload worker (`VLLM_PLE_CPU_OFFLOAD=1`, the table in its memory or on disk) the lane runs and is experimental; see [Whole PLE table on disk](known-limits.md#whole-ple-table-on-disk-experimental). Prompt embeddings, pooling and requests with prompt logprobs always take the main path. Prompts with images or video take the lane; see [Images and video](#images-and-video).

### A lane job that fails stops the server

If a lane job fails while serving, the engine stops with an error, however the lane was turned on; requests do not fall back to the main path. Every GPU's worker stops with it. The error names the job, the request and the prompt length; the failing worker's log has an ERROR line `Prefill lane job N (...) failed on rank R at ...` with the chunk and the SM tier, followed by `Lane prefill_lane: job N failed` with the traceback. This is a bug in the lane or a configuration it does not handle: please open an issue with that log. To serve meanwhile, start with `--prefill-lane-config '{"enabled": false}'`.

## Options

Every option has a default from the model profile; set them in the same JSON object.

Three limits decide where a prompt goes and how much each path takes per step. They are set independently; none caps another.

| Limit | Option | Qwen4-35B | Flash-Next | What it does |
|---|---|---|---|---|
| Main path's step | `main_step_tokens` | 1200 | 1760 | The most tokens the main path runs in one step (decodes, short prompts and the tail a lane job leaves). Its memory profile runs a forward of this size, so the KV cache sets aside the main path's activations for it rather than for `--max-num-batched-tokens`. |
| Lane's chunk | `chunk_tokens`, `chunk_tokens_full` | 8192, `--max-num-batched-tokens` | [PCIe twin limits](#choosing-a-chunk-size), otherwise 8192, `--max-num-batched-tokens` | The most tokens the lane runs in one forward while the main path is busy, and while it is idle. Chunks follow the model's state blocks. |
| Threshold | `min_prompt_tokens` | 2144 | 3264 | Prompts with at least this many tokens left after the prefix cache take the lane. |

The profiles set the main step to one state block (1072 or 1632 tokens) beside 16 decodes with up to 7 draft tokens each, and the threshold to two blocks, so that a prompt under the threshold, and the one or two blocks a lane job leaves to the main path, take about two main steps; with more than 16 requests at once, raise `main_step_tokens` with `--max-num-seqs`. The threshold counts what the lane would run (up to the last state block before the prompt's end, one block earlier with a draft model), not the whole prompt, and the main step is shared with decodes and other prompts, so two steps is the aim, not a bound. A main step you set without a threshold sets the threshold to what the main path reads in two steps. A step or chunk you set above `--max-num-batched-tokens`, which sizes both paths' buffers, fails at start-up; a profile default above it is lowered to it. A smaller main step makes a long prompt that stays on the main path (see below) take more steps. While the main path still encodes images (the multimodal lane is off or does not take them), its profile also keeps the image encoder's peak, so a smaller main step saves little memory on a server with images enabled.

Other options:

- `host_hot_wait_steps` (32) limits how many times a prompt can wait for Active Host KV hot slots while the lane is idle and the main path is busy. Each admission check that defers the prompt for this reason counts as one step. Set `--prefill-lane-config '{"host_hot_wait_steps": 0}'` to take the main path immediately when those slots are short. Waiting for a running lane job to return its slots does not count.
- `max_jobs` (none): how many long prompts the lane holds at once. They take turns one chunk at a time, so a medium prompt does not wait for a long one to finish. Each job holds a request slot, as a prompt queued on the main path would, so `--max-num-seqs` bounds them; set it to hold fewer (1: one long prompt at a time). A long prompt that comes while the lane holds `max_jobs` waits for the lane, keeping its place, while later requests are still admitted; it does not take the main path. More jobs take turns, so each long prompt's first token comes later. By default the lane runs every long prompt the hot pool can lend its history to, so long prompts that come together finish together: the total time is the same as one at a time, but the first one finishes much later (Qwen4-35B TP4/DCP2 Host KV, 8 prompts of 200K tokens: first done at 220 s against 31 s with `max_jobs` 1, last at 238 s in both). Set `{"max_jobs": 1}` when the first prompt should finish first.
- `cuda_graphs` (on for Qwen4-35B where every pair of TP GPUs has NVLink, else off): capture the full-GPU tier's chunks as CUDA graphs; see [PCIe and NVLink](#pcie-and-nvlink).
- `multimodal_max_jobs` (1): how many prompts with images or video left to encode the lane runs at once. Each adds to the lane's memory, taken from the KV cache, the encoder outputs one prompt may have (at 1, those one full-tier chunk may hold); when the lane encodes for the main path, also the encoder batch it is saving to the EC host region.
- [`graph_sm_tiers`](configuration.md#prefill-lane-graph-storage) (experimental, default `[]`) selects restricted SM counts to capture when `cuda_graphs` is enabled. These streams share physical scratch pages with the full tier. Unselected tiers and sizes that use the plain model stay eager. Main-path graphs keep their own storage.
- `post_kv_reserve_mib` (64; 192 for Qwen4-35B on TP2): GPU memory set aside for what the lane allocates once the KV cache exists. The lane's activations, buffers and attention workspaces are counted before the KV cache; only block tables and attention metadata are left after it.
- `peer_copy_staging_mib` (64; 32 for Qwen4-35B): the size of one staging slot of the lane's collectives. Each GPU holds two slots for the TP group, and two more for the DCP group when DCP > 1. A collective larger than a slot is sent in several rounds.
- `peer_copy_staging` (`device`): where those slots live. `device` keeps them in GPU memory and needs peer access between the TP GPUs. `host` (experimental) keeps them in host shared memory, so the lane can run on GPUs without peer access, at about twice the PCIe traffic. The slots take 2 × `peer_copy_staging_mib` of /dev/shm per GPU and group, so a container needs `--ipc=host` or a large enough `--shm-size`. Each GPU's slots are preferably placed on its NUMA node, which a container applies only where it allows `mbind` (as with `--security-opt seccomp=unconfined` in the [reference launch](getting-started.md)). We recommend `host` only for GPUs without peer access. Where they have it, `host` can still be chosen explicitly, but it is slower, so keep `device`, which avoids the extra PCIe traffic. On four V100 PCIe GPUs with peer access, each limited to 16 GB, with Qwen4-35B (NVFP4) at TP4 and Active Host KV, a prompt of about 120K tokens was sent while three requests were decoding. Its first token came after 50 s with the lane off, 92 s with the lane on and `device` staging, and 163 s with the lane on and `host` staging. While the prompt prefilled, the three requests decoded at a median of 74–79 ms per token with the lane off, about 9 ms with `device` staging and about 14 ms with `host` staging. Each setting was run once, and the three runs were not in the same time window, so treat the figures as indicative.

Long prompts that stay on the main path: prompts with images or video the lane does not take (see [Images and video](#images-and-video)), prompt embeddings, pooling, requests with prompt logprobs, and a prompt the lane cannot plan into chunks. They are prefilled correctly, in main steps. With Mamba state caching, a lane job ends where another request's shared prefix ends inside the prompt, or at a state checkpoint of `--prefix-cache-retention-interval`, so the state there is cached as on the main path; the rest of the prompt takes the lane again as a further job of the same request, and so on; a rest below the threshold is the tail the main path prefills, as after any lane job. When the stretch up to such a boundary is itself below the threshold, the prompt takes the main path from there, counted under that boundary. The state at the boundary is cached when the job is back (with Active Host KV, its pages can be hit then too, before the main path seals them). Whether another prompt then hits the full prefix up to the boundary depends on the existing prefix-cache rules: with MTP or DFlash a speculative group may need the block after the boundary, so such a prompt can hit less until more of the prompt is cached. With Active Host KV, a lane job borrows hot slots for its whole history while other lane jobs hold slots; a long prompt the hot pool cannot lend that many waits for the lane at the head of the queue while lane jobs run (no later request is admitted before it, so none takes the slots they give back). With no lane job running it takes what the hot pool has; when that is less than one pass's working set, the prompt can wait up to `host_hot_wait_steps` while main-path requests run and later requests can pass. If slots are still short at the next check or the main path becomes idle, the prompt takes the main path. When the limit is reached, the admission log includes the number of deferred steps. At start-up, a hot pool that cannot lend even an idle lane one pass's working set beside one `max_model_len` request (above the floor once that request has committed, after the history and ring IDs it allocates, and within `host_hot_lane_share` in the shared mode) turns a lane the model profile enabled off, with the reason in the log, and makes start-up fail when the lane was turned on explicitly. When the lane turns itself off at start-up, the main path keeps its step, as its memory was profiled for it. Its per-token buffers are sized for that step too. A long prompt then takes more main steps than with the lane turned off explicitly, so its first token comes later; for full steps, start with `--prefill-lane-config '{"enabled": false}'`. When the hot pool check turns it off, the KV cache has already been sized beside the lane: the memory the lane holds (its buffers and activation peak) is not given back to the KV cache. Each lane job's log line counts the long prompts that took the main path, by reason: a request counts once, when it takes the main path, however many lane jobs ran before; `jobs` counts every lane job.

### Choosing a chunk size

On four PCIe V100s with peer access, Flash-Next defaults to **4896 tokens on both tiers with INT8 KV** and **4992 with FP16 KV** when configured for the eager twin pipeline with peer-copy communication and automatic KV sizing. A shared Host KV hot map disables the twin pipeline and retains the single-runner limits. With automatic KV dtype selection the limits follow the chosen format, including FP16 when automatic quantization is off. These limits leave the main step, lane threshold and global token budget unchanged.

Setting either chunk limit overrides this pair. Unset fields then keep the original defaults of 8192 on the restricted tier and `--max-num-batched-tokens` on the full tier. To adjust memory use, set both. The lane sizes shared buffers for the larger limit and warms up each tier at its configured limit. With 1632-token state blocks, use these settings for three blocks per forward.

```sh
--prefill-lane-config '{"chunk_tokens": 4896, "chunk_tokens_full": 4896}'
```

The state block size depends on the model, KV dtype, parallel layout and speculative decoding settings. For automatic alignment, look for `Setting attention block size to ... tokens` in the start-up log. For example, on Flash-Next with TP4/DCP2 and a maximum of five MTP draft tokens:

- With 1632-token INT8 KV blocks, a limit of 8192 fits five whole blocks (8160 tokens). A limit of 4896 fits three.
- With 832-token FP16 KV blocks, 8192 fits nine whole blocks (7488 tokens) and 4992 fits six. Both 4896 and 4160 fit five, so 4160 can save memory without reducing the number of whole blocks per forward.

On four PCIe V100s in the INT8 example (NVFP4 weights, Host KV and the twin pipeline), lowering both limits from 8192 to 4896 gave the KV cache 1036 MiB more per GPU. A 32K prompt generating one token took 6.85 s instead of 6.62 s. With four decodes running, the slower of two 64K prompts took 42.3–43.1 s instead of 39.5–39.6 s to return the first nonempty text, including reasoning. Compare `Available KV cache memory` in the start-up log and measure your own workload, especially on NVLink or with lane graphs.

## Images and video

While the lane runs, it prefills prompts with images or video it can plan, whatever their length: each chunk encodes the images and video it reaches, then prefills. On an `ec_both` instance with the ECCPUConnector (the Qwen3.8 Flash-Next and Qwen4-35B-A3B profiles' default; a single instance is one without a remote peer), the lane is the instance's encoder: it writes every output it encodes to the connector's host region, and the main path never encodes. The inputs the main path computes itself (the last tokens of a prompt, and prompts the lane does not prefill, short or preempted ones for example) get a lane job that only encodes them into the host region before the main path prefills; the main path then copies each step's rows from there. The main path reserves no encoder peak of its own, and nothing is handed over to its GPU encoder cache. At start-up, when the KV cache is sized by profiling, the log says `The prefill lane encodes images and video for the main path: the main path keeps no encoder memory.`, and `Prefill lane takes X GiB from the KV cache` includes the encoder's share. These lines come from profiling: whether the lane runs is given by `Prefill lane ready` or `Prefill lane disabled` after them.

Where the lane does not run, images and video are encoded on the main path as without it:

- lane off (`{"enabled": false}`) or turned off at start-up, including when the KV cache would not hold one `--max-model-len` request with it (as on 16 GB GPUs): the main path keeps its own encoder reserve;
- lane turned off after the KV cache is allocated: the main path encodes in the memory the lane gave back.

With an [encoder instance](encoder-disaggregation.md), an `ec_consumer` server runs no local encoder: the ECCPUConnector keeps the outputs in host memory and copies each step's rows to the GPU, and the shared-directory `ECExampleConnector` loads them into a GPU encoder cache; both load them into the lane chunk by chunk. With another connector, prompts with images or video take the main path. On an `ec_both` instance the lane loads the outputs the connector has, encodes the rest and saves each output it encodes to the connector, so other instances can load it: once with the ECCPUConnector, whose entry being saved is not loaded or saved again; with the shared-directory connector two jobs or ranks may each write the same file, which is replaced whole. Only with the ECCPUConnector is the lane the instance's encoder as above; with the shared-directory connector, and without an encoder connector, the main path encodes the inputs it computes itself and keeps its own encoder reserve. Models with DeepStack features, or served with `disable_chunked_mm_input`, keep images and video on the main path. Limits are in [Known limits](known-limits.md).

## Keeping the last full block off the decode path

With MTP and Active Host KV, you can set `--prefill-lane-config '{"mtp_tail": true}'` to reduce pauses in an ongoing decode. The option is off by default. It applies to text prompts with synchronous scheduling and aligned state caching when the main path has a prefill pressure budget in effect. Leave `max_jobs` unset or at least as large as `--max-num-seqs`.

The lane keeps the usual replay checkpoint and can then finish one more full block as a second job. For example, with 1,632-token blocks and a 65,536-token prompt, the first job stops at 63,648. The second job ends at 65,280, leaving 256 tokens for the main path. If pressure subsides or the lane cannot take the extra job, the main path handles the remainder as usual. The extra job borrows hot slots again and can reread the prompt history, delaying the long request's first token.

A matching resend during the extra job waits to look up the prefix until that job settles. A resend during the first job can still recompute the prompt. Waiting does not reserve a running slot, so a resend can queue behind other requests when all slots are in use.

## Memory

The lane takes from the KV cache its start-up activation peak, its buffers and workspaces, and the reserve above; the start-up log line `Prefill lane takes X GiB from the KV cache` gives the amount per GPU. On four PCIe V100s, Qwen4-35B FP8 TP4 held 1,938,192 KV tokens with the lane on.

## PCIe and NVLink

On PCIe the lane's prefill is bound by the GPU: an idle 64K prompt takes about as long as without the lane (about 10.0 s against 9.8 s, Qwen4-35B FP8 TP4), and the gain is for everything that runs beside it.

On NVLink the lane waits on the CPU launching its kernels, so an idle long prompt is slower with the lane than without it, and more so on a slower CPU. Capturing the lane's full-GPU chunks as CUDA graphs removes part of that wait. The Qwen4-35B profile turns them on where every pair of TP GPUs has NVLink and leaves them off elsewhere; `"cuda_graphs": false` or `true` overrides it. Measured on two machines with four V100-SXM2 32 GB, Qwen4-35B FP8 TP4, MTP3, 8192-token chunks, the same image on both (first token of an idle prompt, median; mixed load: requests completed in 4 minutes):

| Lane | 16K | 32K | 64K | Mixed load | KV cache per GPU | KV tokens |
|---|---|---|---|---|---|---|
| off | 1.37-1.42 s | 2.88-2.95 s | 6.34-6.46 s | 24-25 | 13.99 GiB | 2,135,265 |
| on | 1.71-1.85 s | 3.43-3.70 s | 7.46-8.09 s | 111-114 | 13.42 GiB | 2,054,390 |
| on, CUDA graphs | 1.57-1.70 s | 3.17-3.37 s | 6.82-7.32 s | 113-115 | 12.76 GiB | 1,953,065 |

The graphs gave back 0.63-0.77 s of an idle 64K prompt (8.5-9.5%; 16K and 32K 8-9%), about half of what the lane costs it, with mixed load the same, for 0.66 GiB of KV cache per GPU (5%). The start-up log line `Prefill lane CUDA graphs: X MiB set aside` gives the memory; capturing takes about 3 s. Halving the chunks (`chunk_tokens` and `chunk_tokens_full` 4288) leaves more KV cache but made idle prompts slower than the default with or without graphs. On four PCIe V100s the graphs gave back 0.09 s (1%) of the same prompt for 0.6 GiB, so they stay off there. They take effect only with the peer-copy communicator, TP4, the lane's sequence-parallel view and a model with state blocks; elsewhere the lane runs eager and the log says why.

Not measured on 16 GB cards; the 16 GB configurations were checked on 32 GB cards limited to the same memory.

## Known limitations

- A cancelled long prompt that is already in the lane is prefilled to the end before its memory is freed.
- `"comm_backend": "nccl"` is for comparison only: if one rank fails in the middle of a job, the other ranks may wait for it until the engine stops them.
