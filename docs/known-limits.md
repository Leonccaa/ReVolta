# Support and known limits

This reference lists what ReVolta 0.2.0 supports and tests, and the limits you may hit. Check it before you change hardware, checkpoints, the speculative method, the KV mode or request limits. To install and launch, follow the [getting-started tutorial](getting-started.md).

Measurements on this page come from earlier releases, which used scalar E4M3 KV, unless the text gives another release or format. The 0.2.0 reference launch uses planar INT8 KV (`--kv-cache-dtype auto`); see [KV cache format](configuration.md#kv-cache-format).

## Support matrix

ReVolta is built for four or more V100 32 GB GPUs and validated on four. We recommend and test two interconnects: NVLink, or all GPUs under one PCIe switch with P2P enabled.

| Hardware | Status |
| --- | --- |
| 4 × V100 32 GB PCIe under one PCIe switch (PIX/PXB in `nvidia-smi topo -m`), P2P enabled | Reference system, with a 128 GiB container memory limit. Release acceptance runs here. |
| 4 × V100-SXM2 32 GB, all six pairs directly connected by NVLink | Passed [0.2.0 acceptance](performance.md#nvlink-tp4-acceptance). Also tested by the community: [@jttdev](https://github.com/jttdev) ([#2](https://github.com/Leonccaa/ReVolta/issues/2)): speed, retrieval to about 490K tokens, vision (0.1.2); also [#37](https://github.com/Leonccaa/ReVolta/issues/37) and [#38](https://github.com/Leonccaa/ReVolta/issues/38) |
| 4 × V100-SXM2 32 GB with all six NVLink pairs, on a host whose NVML does not report them (for example GPUs handed over through a device cgroup), with `VLLM_SM70_INTERCONNECT=nvlink` | Experimental: takes the NVLink TP4 profile; not yet run on such a host ([#623](https://github.com/Leonccaa/ReVolta/issues/623)) |
| The reference system with P2P disabled | Correct output; about 30–55% of P2P throughput (0.1.0 release test) |
| Qwen4-35B-A3B on two V100 16 GB, TP2 | Experimental: a smoke test on two V100 32 GB cards limited to a 16 GB budget, not on 16 GB cards; the prefill lane is off there. See [16 GB cards (experimental)](qwen4-35b-a3b.md#16-gb-cards-experimental) |
| Qwen4-35B-A3B on one V100 32 GB, TP1 | Runs, not optimized: the NVFP4 checkpoint with Host KV or GPU KV; the prefill lane is on by default. See [One 32 GB card](qwen4-35b-a3b.md#one-32-gb-card-tp1) |
| Qwen3.8 Flash-Next on V100 16 GB, other 16 GB setups, TP8, other GPU counts | Not tested |

The release builds for SM70 only. Other GPU architectures, ROCm, CPU, XPU, TPU and GGUF are outside the build. There is no GPU CI. The 0.2.0 package was tested on both the PCIe reference system and the fully connected NVLink system.

The supported model is Qwen3.8 Flash-Next. Checkpoints and their test status are in [Checkpoints](checkpoints.md#choose-a-checkpoint). The 0.2.0 release acceptance covers only Qwen3.8 Flash-Next; Hy4-flash has validation support (below). The supported serving forms run tensor parallel 4 with decode context parallel 2 (DCP2) and combine:

- **Weights:** AWQ g32 or NVFP4.
- **Speculative decoding:** MTP with dynamic speculative decoding (DSD), or DFlash2.
- **KV placement:** GPU KV, optionally with CPU and disk offload, or Host KV.

| KV mode | Status in 0.2.0 |
| --- | --- |
| GPU KV with the CPU KV pool | Stable; the [reference launch](getting-started.md#4-launch) uses a 48 GiB pool |
| `revolta_fs` disk tier below the CPU KV pool | Supported; the production form in the acceptance table below runs it. The on-disk format can change between releases, and pages are reused only by the same configuration; see [Disk tier](kv-offload.md#disk-tier-revolta_fs) |
| Host KV (Active Host KV) with MTP | Supported, off by default; tested with AWQ + MTP5 on PCIe and NVFP4 + MTP5 on NVLink |
| Host KV with DFlash2 | Supported combination; not tested separately in the 0.2.0 release acceptance |
| Host KV with DCP1 (experimental) | TP4 with decode context parallel 1; replica dedup is on by default. Tested on Qwen3.8 Flash-Next (PCIe), not part of a release acceptance; Qwen4-35B-A3B is not part of 0.2.0 (below); see [DCP1 replica dedup](host-kv.md#dcp1-replica-dedup) |

The modes are described in [KV offload](kv-offload.md).

PCIe release acceptance covers these configurations:

| Weights | Speculative decoding | KV | Tests | Result |
| --- | --- | --- | --- | --- |
| AWQ g32 | DFlash2, 7 drafts with DSD | GPU KV, INT8, CPU and disk offload | Full core tests (the maintainer's production form) | Passed, including CPU and cross-restart SSD readback |
| AWQ g32 | MTP, 4 drafts with DSD | GPU KV, INT8, 48 GiB CPU pool | Reduced core tests (the [reference launch](getting-started.md#4-launch)) | Passed; see the [GSM8K cap comparison](performance.md#task-accuracy) |
| AWQ g32 | MTP, 4 drafts with DSD | GPU KV, scalar E4M3 | Functional check only | Passed on an earlier 0.2.0 candidate build |
| AWQ | MTP, 5 drafts | Host KV | Serving, concurrency, cold prefill and quality | Passed; SSD readback after restart not measured |
| NVFP4 | MTP, 5 drafts | GPU KV | Reduced core tests | Passed |
| NVFP4 | DFlash2 | GPU KV | Reduced core tests | Passed |

The PCIe FP4-Local + MTP5 smoke test also passed; it did not run the full acceptance suite.

[NVLink release acceptance](performance.md#nvlink-tp4-acceptance) covers these configurations:

| Weights | Speculative decoding | KV | Tests |
| --- | --- | --- | --- |
| NVFP4 | MTP, 5 drafts with DSD | GPU KV, INT8 | Passed output speed, cold TTFT, quality and RevBench checks |
| AWQ g32 | DFlash2, 7 drafts with DSD | GPU KV, INT8 | Passed output speed, cold TTFT, quality and RevBench checks |
| NVFP4 | MTP, 5 drafts with DSD | Host KV, INT8 and FP16 | Startup, capacity and short-prompt timing; no separate quality gate or SSD-backed restart test |

A community report ran FP4-Local with MTP, 4 drafts, and Host KV with INT8 and asynchronous scheduling on this hardware at 200 W, 256K context ([#377](https://github.com/Leonccaa/ReVolta/issues/377)): output speed at one, four and eight requests, cold prefill to about 131K tokens, a 187K-token prompt, a coherence check with sampled concurrent requests and a one-hour mixed soak with no errors. This combination is outside the release acceptance.

Hy4-flash is supported from 0.2.1rc2 on four V100 GPUs (AWQ and NVFP4, text, image and video input); its status and limits are in [Hy4-flash](hy4-flash.md).

Muse Glimmer 1.5 30B is supported from 0.3.3 on four V100 32 GB GPUs (NVFP4, text and image input, video off by default); its status and limits are in [Muse Glimmer 1.5](muse-glimmer.md).

Qwen4-35B-A3B is experimental (from 0.2.2rc1); the validated configuration, its speed and its limits are in [Qwen4-35B-A3B](qwen4-35b-a3b.md). Host KV is supported for it with TP4 at DCP1 or DCP2 and runs, not optimized, with TP2; one 32 GB GPU (TP1) runs the NVFP4 checkpoint with Host KV or GPU KV ([One 32 GB card](qwen4-35b-a3b.md#one-32-gb-card-tp1)); the tested configurations are in [its Host KV section](qwen4-35b-a3b.md#host-kv).

[Mistral 5 Nano 95B-A7B Preview](mistral5-nano.md) is experimental from 0.3.4 on four V100 32 GB GPUs. The release image includes the optional SM70 kernels.

## Known limits

With eight concurrent requests mixing text, images and video, Qwen4-35B-A3B FP8 can omit an answer on either the Python or Rust frontend. See [#861](https://github.com/Leonccaa/ReVolta/issues/861).

### Output reproducibility

A single greedy request is reproducible bit for bit with a fixed configuration. Sampled requests are reproducible only with a request `seed`; without one, each request gets a random seed. When several requests are prefilled together, the result can differ from the same request run alone, so greedy outputs at 2–8 concurrent requests can change between runs. The cause is the tensor-parallel all-reduce: the order in which it sums each value depends on where the request's tokens sit in the batch. Where expert routing or sparse-attention block selection is close to a tie, the rounding-level difference can grow. In 0.1.1 tests, the prompt NLL changed by less than 0.015 nat/token on most text, and by up to about 0.3 on highly repetitive or table-like text. Against a BF16 reference, a request run alone and the same request in a batch were equally close. Fresh compiler autotuning can also change outputs; restarts that reuse the compile cache do not.

The same rounding effect crosses launches, not only batches. Changing the prefill chunk size (`--max-num-batched-tokens`), or switching prefix caching on or off, changes the row count each step feeds to the matrix multiplications, and some GEMMs accumulate in a different order for a different shape. That is a last-bit difference on its own; where two candidate answers in a long-context retrieval task are nearly tied, it is enough to pick the other one, with the same prompt bytes and the same sampling settings (reported upstream as 1CatAI/1Cat-vLLM#1003). It is not stale or carried-over state: the result is deterministic under a fixed configuration, and the same launch keeps reproducing the same answer. Keep the chunk size and the prefix-cache switch fixed, as part of the launch, when you compare retrieval scores.

### Memory and host requirements

- **GPU memory.** The reference launch uses `--gpu-memory-utilization 0.956`; see [Memory and capacity](configuration.md#memory-and-capacity). Retest memory use when you change concurrency or media limits.
- **Host memory.** By default the AWQ PLE table needs about 48 GiB of pinned host memory. 80 GiB is the smallest tested container limit that passed memory stress on that path, with KV offload off (0.1.0). Budgets are in [System memory and storage](configuration.md#system-memory-and-storage).
- **PLE cascade.** Cascade (`"ple_disk_cascade": true` in `--kernel-config`) spills the part of the PLE table that does not fit in host memory to the checkpoint files. It is not supported in 0.2.0, and the ReVolta profile keeps it off.
- **Sleep level 2.** Not supported on the reference system (128 GiB host, PLE tables in host memory): it needs more free host memory for the model buffers than is left. Sleep level 1 works.
- **Small KV pools.** Startup rejects a KV pool that cannot hold one maximum-length request.
- **First start.** With an empty compile cache, the reported GPU KV capacity can be one allocation unit lower than on later starts.
- **First start on a fully connected NVLink machine.** On 0.2.0, one public report on four V100-SXM2 in a full NVLink mesh (NVFP4 with MTP, TP4 + DCP2, asynchronous scheduling) saw cold-cache starts fail with `CUDA error: unspecified launch failure` during warmup and CUDA graph capture ([#398](https://github.com/Leonccaa/ReVolta/issues/398)). The cause was ranks entering the SM70 peer kernels at different times while one rank was still compiling; 0.2.1 lets those waits tolerate the skew ([#409](https://github.com/Leonccaa/ReVolta/pull/409)), and the same configuration that failed 9 of 9 cold starts on 0.2.0 started cleanly on 0.2.1rc1. Each worker logs `SM70 HC LL enabled: ... peer waits tolerate cold-start rank skew (~650 s)` when the fix is present.
- **Cold starts can exceed the engine-ready wait.** With empty compile caches, the first start on V100 can take far longer than a warm start while kernels compile; the report above measured about 1,950 s for engine initialization. The API server stops waiting for the engine after `VLLM_ENGINE_READY_TIMEOUT_S` seconds; 0.2.1 raises the default from 600 to 3600, and on 0.2.0 or older you need to set it yourself for a cold first start (for example `-e VLLM_ENGINE_READY_TIMEOUT_S=3600`). Later starts reuse the caches and are much shorter.

#### Whole PLE table on disk (experimental)

Instead of pinned host memory, the whole PLE table can stay as file-backed mappings of the checkpoint's safetensors files on a local SSD, read by a separate PLE process. This is a different path from cascade and is off by default. To try it:

- Set `VLLM_PLE_CPU_OFFLOAD=1`, `VLLM_PLE_DISK_OFFLOAD=1` and `VLLM_SM70_QWEN38_HYBRID_PLE=0`.
- Add `--safetensors-load-strategy lazy`.
- Keep `"ple_disk_cascade": false` in `--kernel-config`.
- CPU KV offload (`--kv-transfer-config`) can stay on, with a smaller pool.
- Run the container with `--cap-add SYS_PTRACE`, or set the host's `kernel.yama.ptrace_scope` to 0. This applies to `VLLM_PLE_CPU_OFFLOAD=1` with or without the disk. With `expandable_segments:True` in `PYTORCH_CUDA_ALLOC_CONF`, the PLE process receives the workers' GPU buffers by file descriptor (`pidfd_getfd`), and the kernel allows that only with ptrace rights over the worker. Without them, startup fails with `pidfd_getfd: Operation not permitted`. This was seen at tensor parallel 2 in 0.3.0; other layouts were not rechecked. A way of sharing these buffers that does not need ptrace rights, for example plain CUDA IPC handles or no expandable segments for these buffers, is follow-up work.

Measured in 0.1.4 (Uncensored AWQ, DFlash2, E4M3 KV, 250 W, table on a local NVMe or SATA SSD): the engine started and served under 64 GiB and 32 GiB container memory limits, also with a 32 GiB CPU KV pool under 64 GiB, and greedy outputs matched the pinned-memory path. Single-request decoding was about 23–25% slower (101.5–104.9 against 135.5 tokens/s), and a cold first token took 1.6–2.3 times as long; once the table pages for a prompt had been read, the first token was within 2–8% of the pinned path. Peak memory of the serving container was about 57 GiB under the 64 GiB limit and 30 GiB under 32 GiB. Not measured: a machine with little physical RAM (the limits were set on the container) and long-running stability.

With the prefill lane and the PLE CPU offload worker (experimental in 0.3.0): the lane runs with the table on disk as above. Before it queues each chunk, it waits on the CPU for the PLE process's results. The same code serves `VLLM_PLE_CPU_OFFLOAD=1` without the disk, where the PLE process holds the table in its memory. Tested on Qwen4-35B-A3B NVFP4 at TP2 with MTP, one run per arm, with the PLE files dropped from the page cache before each arm: first with the checkpoint on a network file system, then with the PLE shards on a local SSD.

- Greedy outputs of nine fixed prompts matched the pinned-memory path text for text.
- Long-prompt retrieval passed 8/8.
- 32 lane jobs: none hung or failed.
- An idle 64K-token prompt took 14–14.5 s to its first token from the local SSD and 24–27 s from the network file system, with or without the lane, against 11.6 s with the table in pinned memory. The PLE pages are read from disk as the prompt needs them; the same prompt again took 11.7 s.
- While the lane prefilled a 44K-token prompt, four decoding requests averaged about 85 tokens/s each from the network file system (81–147 from the local SSD), against about 21 with the lane off.

Known limit: the PLE process serves one request at a time. A lane chunk's lookup (up to 8192 tokens) runs to its end before the next decoding step's lookup, so a decoding step can stall for about half a second. With the table on disk the longest gap was 0.40 s with the lane, against 0.61–0.70 s with it off, on either disk. With the table in the PLE process's memory it was 0.55 s, against 0.28 s. Not tested: the PLE cascade, other models and TP sizes, and long-running stability.

### Long context

Release retrieval was tested at 211K tokens, and the production build retrieved 20/20 needles at 489K (0.1.0). At 512K, the test covers capacity and the input/output boundary. In 0.2.0, the PCIe DFlash2 production configuration served 32K and 128K contexts and reused both prompts from CPU memory and after an SSD-backed restart; see [measured readback times](performance.md#coming-back-to-a-document).

### Speculative decoding

- **CUDA graph reserve.** The profile sizes the graph reserve for the speculative method by itself ([values](configuration.md#cuda-graph-reserve)). If you set `VLLM_V2_CUDAGRAPH_MEM_MIB` yourself, keep it at or above the graph size the startup log reports; a smaller reserve can run out of GPU memory under concurrent long prompts.
- **Standard NVFP4 draft.** Use the Uncensored FP8 MTP draft, which the NVFP4 scale pack includes, as in validation. See [MTP drafts](checkpoints.md#mtp-drafts).
- **16 concurrent requests.** The profile default is `--max-num-seqs 8`; for 16 see [Performance](performance.md#16-concurrent-requests). Prefill speed does not rise with concurrency.
- **Reasoning end-of-turn mask.** On by default since 0.2.1 ([configuration](configuration.md#chat-control-tokens-and-the-reasoning-end-of-turn-mask)). In the PR evaluation (NVFP4 + MTP5 + INT8 Host KV), replayed agent turns that stopped with reasoning only fell from 15/90 to 0/90. On prompts that deliberately ask the model to write the end-of-turn marker in its reasoning, reaching the length limit inside reasoning rose from 5/100 to 19/100 ([#407](https://github.com/Leonccaa/ReVolta/pull/407)).
- **Structured output with MTP.** GPU tests produced valid JSON and tool outputs, also at the zero-draft step, where the grammar leaves no draft tokens.

### Checkpoints

- **NVFP4 scales.** The raw-scale path does not support different gate and up global scales. Both documented NVFP4 checkpoints use equal scales.
- **compressed-tensors NVFP4.** Their experts run on the native SM70 MoE when the layer matches the native geometry ([#390](https://github.com/Leonccaa/ReVolta/pull/390)); with expert parallelism or MoE LoRA they keep the generic path. The PR ran on CPU only: loading a real checkpoint, speed and quality were not measured. SM70 has no native path for a BF16 PLE table, so a compressed-tensors checkpoint whose PLE is BF16 needs an FP8 PLE table.
- **FP4-Local vision.** Keep the default vision-tower TP4. Forcing data parallelism removes the tested memory arrangement.

### API behaviour

- **Request-level media options.** Non-empty request-level `mm_processor_kwargs` and `media_io_kwargs` are rejected with HTTP 400 by default. Enable `--trust-request-mm-kwargs` only for trusted API clients: their image settings can raise preprocessing resource use.
- **Stop strings and thinking.** With thinking on, a `stop` string matches only after the reasoning ends, and the reasoning/content split uses the `</think>` token, not its spelling. A `stop` of `</think>` therefore does not end a request at the end of the reasoning. With thinking off, everything is content, also in non-streaming responses.
- **Tool calls.** In `qwen3_coder` tool calls, a string argument that contains the literal text `</function>` is cut at that point, and a complete call written after it in the same string is read as another call. String arguments are streamed as they are generated. A failed `required` parse can still report `finish_reason="tool_calls"`. Stop tokens inside JSON strings and very large parallel-call deltas remain problematic. What `tool_choice` guarantees is described in [Forced tool calls](configuration.md#forced-tool-calls).
- **Anthropic endpoint.** On `/v1/messages`, a response that `max_tokens` cuts inside a tool call streams the partial `tool_use` input, but a non-streaming response returns no `tool_use` block. `/v1/messages` and `/v1/messages/count_tokens` return HTTP 400 for a prompt longer than `--max-model-len` and HTTP 404 for an unknown model (#32); internal errors stay HTTP 500.
- **Chat template.** The model's own chat template rejects a system message that is not the first message (`System message must be at the beginning.`). Agent stacks that send several system messages need to merge them.
- **Image placeholder text.** Text that contains the literal image placeholder `<|image_pad|>` can take the place of a real image in the same request. Upstream vLLM and Hugging Face behave the same (vllm-project/vllm#57740), and ReVolta follows them. Remove such tokens from untrusted text.
- **Prompt log-probabilities.** Long prompts are processed in chunks; `prompt_logprobs=20` took about 2.3 times the ordinary prefill time (0.1.0). On the V1 model runner (`VLLM_USE_V2_MODEL_RUNNER=0`) a request with `prompt_logprobs` scores the whole prefill chunk at once: it can run out of GPU memory and takes the engine down with it. Keep `--gpu-memory-utilization` lower on that path, or do not send `prompt_logprobs` ([#399](https://github.com/Leonccaa/ReVolta/issues/399)). Model Runner V2 bounds the memory, and Qwen4Exp and Hy4-flash always use it, so their reference launches are not affected.
- **Dashboard.** The [dashboard](dashboard.md) is optional and off by default (`--enable-dashboard`). It was tested with CPU-only suites; its cost while a model serves requests on GPUs has not been measured.

### Multimodal input

- A launch without `--limit-mm-per-prompt` allows 128 images and 1 video per request, as in the [reference launch](getting-started.md#4-launch); the count includes images resent with earlier chat messages, and the context and media budgets usually bound a request first ([Item counts per request](multimodal.md#item-counts-per-request)). The model has no audio input.
- Large images are resized to at most 1,048,576 pixels, so small text can become blurry; video sampling defaults to 8 frames of about 0.5 MP each on Flash-Next and Qwen4-35B-A3B (16 frames on Hy4-flash). Limits, budgets and how to change them are in [Multimodal input limits](multimodal.md).
- With a [separate vision encoder](encoder-disaggregation.md), both instances must use the same media processing options, a CPU encoder takes seconds per image, and its libmtmd backend works with the shared-directory connector only; see [its known limits](encoder-disaggregation.md#known-limits).
- Prefill lane with images and video. While the lane runs, a prompt with images or video left to encode takes the lane whatever its length, and waits for the lane when it is full or already runs `multimodal_max_jobs` prompts with inputs to encode (default 1, so fewer prompts with images or video prefill at once than with text) instead of taking the main path. Inputs inside the prefix cache hit are not encoded again, so a prompt whose images all lie there is treated as text. The lane encodes the inputs each chunk reaches, at most the main path's per-step encoder budget at a time, and keeps an output until the job has passed its last place. On an `ec_both` instance with the ECCPUConnector the lane is the instance's encoder: it writes the outputs to the connector's host region, from which the main path copies each step's rows, and a prompt the lane does not prefill (fewer than 257 tokens past the prefix hit, no state checkpoint before the end, a resumed or preempted request, prompt logprobs, pooling or prompt embeddings) waits for a lane job that only encodes into that region. Otherwise the main path encodes the inputs it computes itself. How images and video are encoded with the lane on, off or turned off, and with an encoder instance, is in [Images and video](prefill-lane.md#images-and-video). With an encoder connector other than the ECCPUConnector and the shared-directory `ECExampleConnector`, prompts with images or video take the main path. A prompt waiting for a lane slot to prefill fetches nothing from the encoder instance before it takes the lane (on an `ec_both` instance, a prompt the lane only encodes for fetches before it waits), so, as for any waiting prompt, the instance may evict an output meanwhile and a consumer without a local encoder then fails the request. Not for models with DeepStack features or with `disable_chunked_mm_input`: their prompts with images or video take the main path.
- Qwen3.8 Flash-Next and Qwen4-35B-A3B: with `videos_kwargs.do_resize: false`, the video processor does not apply the pixel budget, so the startup estimate for video can be smaller than what it produces: 16 unresized 1536 × 1280 frames give 15,360 tokens against an encoder cache of 12,288 tokens with the reference 8,192-token batch, and such a request is rejected. Sample fewer or smaller frames, or raise `--max-num-batched-tokens`.

### Prefill lane

- On by default for Qwen4-35B-A3B and Qwen3.8 Flash-Next; `--prefill-lane-config '{"enabled": false}'` turns it off. Where it cannot run (no CUDA peer access and the other cases in [Prefill lane](prefill-lane.md#on-by-default)), or where the KV cache would not hold one `--max-model-len` request with it, it turns itself off at start-up and logs why. Turned on explicitly with `'{"enabled": true}'`, start-up fails there instead, with the reason and what to change.
- A lane job that fails while serving stops the engine; see [Prefill lane](prefill-lane.md#a-lane-job-that-fails-stops-the-server).
- With the PLE CPU offload worker it is experimental; see [Whole PLE table on disk](#whole-ple-table-on-disk-experimental).
- Without CUDA peer access the lane is off by default. `{"peer_copy_staging": "host"}` runs it through host shared memory instead; this is experimental and not yet run on a machine without peer access. See [Prefill lane](prefill-lane.md).
- On NVLink, the turn-taking lane has run in one external test: 0.3.0.dev20261210, Qwen4-35B-A3B NVFP4, TP4 with MTP and the lane's CUDA graphs on, six cold starts, each with two bursts of five ~149K-token prompts sent at once, with no lane failure. Its speed there against the lane off has not been measured, and the lane has not been measured on 16 GB cards; see [Prefill lane](prefill-lane.md#pcie-and-nvlink).
- Some long prompts stay on the main path (multimodal ones the multimodal lane does not take, prompt embeddings, pooling, prompt logprobs, a shared prefix that ends inside the prompt before it is cached, a retention-interval checkpoint inside it, no chunk plan); they are prefilled correctly but in main-path steps, so their first token comes later than through the lane. When the lane turns itself off at start-up, the main path keeps its step limit. See [Prefill lane](prefill-lane.md#options).

## See also

- [Prefill lane](prefill-lane.md)
- [Reference launch tutorial](getting-started.md)
- [Configuration reference](configuration.md)
- [Checkpoints, KV scales and MTP drafts](checkpoints.md)
- [Report an issue](../README.md#getting-help)
