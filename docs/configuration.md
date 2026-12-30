# Configuration reference

This page is the reference for ReVolta 0.2.0 settings: what the ReVolta profile sets automatically, the launch options you may change, sampling defaults, memory budgets and every documented environment variable. For the installation and launch sequence, follow the [getting-started tutorial](getting-started.md). Its reference launch needs no hand-tuned values: the profile fills in the tuned defaults.

Terms used in the tables:

- **Scope.** *Deployment* settings are fixed at launch for the whole server: environment variables, command-line options and the fields of their JSON configs. *Request* settings are chosen per API request.
- **Status.** *Stable* settings are part of the supported forms. *Experimental* settings are off by default or outside release acceptance, and can change between releases. *Optional* features are off by default and do not affect serving while off. *Deprecated* settings still work and will be removed.
- **Since.** The first ReVolta release with the setting. *upstream* means inherited from vLLM; *1Cat* means inherited from 1Cat-vLLM.

## Environment settings

<a id="settings-used-by-the-reference-deployment"></a>

The engine turns on the ReVolta profile when all of these hold: every visible GPU is SM70 (V100), `--tensor-parallel-size 4` (Qwen4-35B-A3B and Muse Glimmer also 2 and 1), the model has QSA selector metadata (Qwen3.8 Flash-Next or Hy4-flash) or is Muse Glimmer, and `--dtype half`. Hy4-flash and Muse Glimmer get their own, smaller sets of values; see [Hy4-flash](hy4-flash.md#default-configuration) and [Muse Glimmer 1.5](muse-glimmer.md#launch). The profile then sets tuned kernel switches and serving defaults for that server. A value you set yourself, as an environment variable or a launch option, always takes precedence.

To check it, look for `ReVolta profile {"enabled": true, ...}` in the startup log. The line lists the audited settings with their values and sources (`profile`, `environment` or `upstream_default`); not every setting the profile applies is in that list.

With the profile, the reference deployment needs only these environment settings. All are deployment scope.

| Name | Type | Default | Range | Since | Status | Effect and trade-offs |
| --- | --- | --- | --- | --- | --- | --- |
| `TILELANG_CACHE_DIR` | path | TileLang default, inside the container | directory | - | stable | Where TileLang keeps compiled kernels. Point it at persistent storage; otherwise a recreated container compiles them again. |
| `VLLM_PLE_OFFLOAD_READY_TIMEOUT` | float | `600` | seconds | 1Cat | stable | How long startup waits for the PLE worker. The reference deployment uses `1200`; raise it on slow storage. |
| `VLLM_QWEN4EXP_PLE_HOST_GIB` | float | unset (automatic) | GiB per TP rank | 1Cat | stable | Optional cap on pinned host memory for the FP8 PLE table. Rows above the cap stay on the GPU. See [System memory and storage](#system-memory-and-storage). |

The profile also sets these process settings, so you do not need to export them:

- `PYTORCH_CUDA_ALLOC_CONF` and `PYTORCH_ALLOC_CONF` to `expandable_segments:True` when neither is set. It skips this when a configured KV connector is not marked safe for expandable segments; the CPU offload connector `OffloadingConnector` is marked safe.
- `NCCL_GRAPH_REGISTER=0` whenever expandable segments are on and the variable is unset, also when you export the allocator setting yourself. Do not set it to `1` with expandable segments: NCCL graph registration assumes one physical allocation per buffer.
- `VLLM_SM70_AWQ_MOE_INT4_ZERO=1` for AWQ g32 checkpoints with compact MoE metadata (on by default), which stores the AWQ zero points as 4-bit values.

The full list of profile values is in [Values applied by the ReVolta profile](#values-applied-by-the-revolta-profile). Use other `VLLM_SM70_*` settings only for troubleshooting.

## ReVolta serving defaults

The profile applies these defaults to the OpenAI-compatible server (`vllm serve`) for the FP16 TP4 QSA model, with or without speculative decoding. All are deployment scope and new in 0.2.0. Explicit values take precedence.

| Option | Profile default | Effect |
| --- | --- | --- |
| `--speculative-config` | [Automatic MTP](speculative-decoding.md#automatic-mtp) for verified built-in drafts | MTP3 on Qwen4-35B-A3B or MTP4 on Flash-Next FP4-Local and NVFP4-QAD. Pass `--speculative-config '{}'` to disable speculative decoding. |
| `--enable-prefix-caching` | `true` | Reuses cached prompt prefixes. With speculative decoding, the hybrid model checks then select `--mamba-cache-mode align`. |
| `--max-num-seqs` | `8` | Maximum number of scheduled sequences. |
| `--max-num-batched-tokens` | `8192`, unless chunked prefill is disabled | Total token budget per scheduler step. |
| `--long-prefill-token-threshold` | `4896`, capped at `--max-model-len` | Caps one long prefill when other requests may need the step. |
| `--attention-backend` | `FLASH_ATTN_V100` | Selects the V100 FlashAttention backend for the target model. |
| `gdn_state_replay` in `--speculative-config` | `true` for MTP with prefix caching, except by default on NVLink and for Qwen4-35B-A3B, which use async scheduling | Replays accepted GDN tokens instead of storing one state per draft position. Replay needs synchronous scheduling; pass `--no-async-scheduling` to select it where the default is async. |
| `num_speculative_tokens_per_batch_size` | A schedule for automatic Qwen4 MTP3, MTP with K=4 (also K=5 on fully connected NVLink TP4) with prefix caching, and for DFlash2 with K=7 | Chooses the number of drafts from the number of scheduled requests. The schedules are in [Default schedules](dynamic-speculative-decoding.md#default-schedules). |
| `dflash2_lookup` and the `sm70_dflash2` verifier options | Native history lookup for single requests and the verifier fast paths, for the DFlash2 selector | See [What the profile sets](dflash2.md#what-the-profile-sets). |
| `sm70_sparse_target_sampling` in `--kernel-config` | `"device_top64"` for MTP | Samples MTP verification on the GPU from the exact 64-candidate window (`compact_window`) instead of the full vocabulary, at any batch size and number of drafts, also while a request is reasoning. It applies to requests with a `top_k` of at most `compact_window` (2 less while the request is still reasoning), any positive `temperature` and `top_p`, and no penalties, logit bias, bad words or logprobs; a batch with any other request samples over the full vocabulary. `true` selects the same mode, `false` turns it off. Before 0.2.2 this default applied only with the NVLink profile. |
| `qsa_index_int8` in `--kernel-config` | `true` | Stores each 128-wide FP16 NVIDIA QSA compressed index key in 132 bytes: 128 signed codes and one FP32 scale. Set `false` to retain FP16 index pages. Does not change the raw key ring or main K/V. |
| `qsa_dcp_index_shard` in `--kernel-config` | `true` for DFlash2, and for MTP with Host KV (`long_context_kv.enabled`), when the model selects 512 index groups (Qwen3.8 Flash-Next) | Splits the target QSA indexer keys over all tensor-parallel ranks; it takes effect at DCP2. MTP with GPU KV keeps the replicated layout. It is part of the SSD page identity; see [Configure Host KV](kv-offload.md#configure-host-kv). |
| `VLLM_SM70_QSA_GROUPED_LPT`, `VLLM_SM70_GDN_SKINNY_MPLAN` | `1` | Longest-first grouped QSA work and row-count-based GDN input plans. |
| `VLLM_SM70_DFLASH2_FUSED_QKV_PACK` | `1` for DFlash2 | Fuses eligible post-convolution QKV packing. |

Outside the fully connected [NVLink TP4 profile](#nvlink-tp4-auto-configuration), omitted `--async-scheduling` is resolved from the executor and the speculative settings. A dynamic schedule and MTP's GDN state replay select synchronous scheduling. An explicit `--async-scheduling` keeps the existing compatibility checks. What async scheduling does to the GDN state depends on the deployment; see [DFlash2 scheduling](dflash2.md#scheduling).

### NVLink TP4 auto-configuration

With `VLLM_SM70_INTERCONNECT=auto` (the default), the SM70 profile selects NVLink defaults for AWQ or NVFP4 with MTP or DFlash2 when all six pairs among the four TP ranks have direct NVLink. Some hosts cannot report links that are there, for example a Slurm job that hands the GPUs over through a device cgroup, where `nvidia-smi topo -m` shows no `NV#` entries for them. On such a host, `VLLM_SM70_INTERCONNECT=nvlink` declares the mesh and takes the same defaults. Declaring the mesh is experimental: it has not yet been run on a host whose NVML does not report its links. Either way a worker still admits each NVLink path on its own checks: P2P for the group, and native peer atomics for HC LL. This is a single-node, single-replica setup with pipeline parallelism 1. Explicit environment, CLI and JSON settings take precedence.

| Default | What it enables |
| --- | --- |
| `VLLM_SM70_NVLINK_HC=1` and `sm70_hc_ll_async: true` | HyperConnection low-latency (HC LL) communication, including with async scheduling. Workers still require P2P access and peer atomics for HC LL. |
| Asynchronous scheduling for MTP | Remove `--no-async-scheduling` from the reference launch. DFlash2 with its default draft schedule stays synchronous. |
| `--enable-hc-sp` | HyperConnection sequence parallelism for eligible prefill batches. |
| Paged QSA readers | The [INT8 readers](#kv-cache-format) also apply on NVLink. With FP16 KV at DCP2, H12 applies to eligible GPU main KV and H6 to an eligible FP16 MTP draft without Host KV. FP16 main KV in host memory uses the Triton reader. |
| MTP draft schedule | With prefix caching and a configured maximum of four or five drafts, the default is `[[1, 8, 3]]` without changing the maximum. |

On hosts with more than four GPUs, set `CUDA_DEVICE_ORDER=PCI_BUS_ID` or select the intended GPUs by UUID in `CUDA_VISIBLE_DEVICES` so each TP4 group uses the intended links.

See [NVLink TP4 acceptance](performance.md#nvlink-tp4-acceptance) for the measured configurations and the automatic versus manual comparisons.

With the default `auto`, if the selected GPUs do not form a six-pair direct mesh, startup warns that they are not fully connected and does not apply the NVLink profile. Check `nvidia-smi topo -m` and select a fully connected group in `CUDA_VISIBLE_DEVICES`, or declare the mesh with `VLLM_SM70_INTERCONNECT=nvlink` where NVML does not report links that are there.

When HC LL is active, the final HyperConnection mixers in the target and MTP draft use the fused down/up projection for up to 64 rows. Larger batches and sequence-parallel prefill keep the generic projection.

The MTP draft FC residual add and all-gather can also run in one peer kernel. This is off by default; add `"sm70_nvlink_mtp_fc_peer": true` to `--kernel-config` to enable it on Model Runner V2 with fully connected NVLink TP4 and HC LL active. It works with AWQ or NVFP4 and GPU or Host KV, for up to 64 rows. It does not apply to DFlash2.

### Mixed prefill scheduling

For AWQ or NVFP4 weights with MTP or DFlash2, the profile also sets these scheduler defaults. Explicit values take precedence.

| Option | Type | Profile default | Default without the profile | Since | Effect and trade-offs |
| --- | --- | ---: | ---: | --- | --- |
| `--prefill-pressure-token-budget` | integer tokens, ≥ 0 | `1024` with chunked prefill | `0` (off) | 0.1.0 | Caps the total prefill tokens in a step while decoding is runnable and at least `--prefill-pressure-threshold` prefills (default `1`) are running or waiting. Lower values protect decode latency; higher values finish long prompts sooner. |
| `--mixed-prefill-step-latency-ms` | float ms, ≥ 0 | `0` | `250` | 0.1.0 | `0` disables adaptive step latency control and keeps the standard CUDA graph capture sizes. A positive target adapts the prefill budget to measured GPU step time. |

### Batching after idle

For short requests that arrive together, try `--idle-batch-wait-ms 6` with `--no-async-scheduling` and one data-parallel rank. The default is `0` (off). Both the Python and Rust API servers use the same engine option. With asynchronous scheduling or multiple data-parallel ranks it has no effect.

After accepting the first request on an idle engine, the engine waits up to the configured number of milliseconds for more requests. The deadline stays fixed. Reaching `--max-num-seqs` or receiving a control message ends the wait early. Active decoding and pending lane work do not start a window. An isolated request can pay the full wait. Compare first-token latency and subsequent streaming gaps on your workload before enabling it.

### AWQ MTP4 wide verifier

The profile turns on a wider MTP verifier for one qualified form. All of these must hold:

- An AWQ g32 checkpoint with the Flash-Next shape (hidden size 2560, 512 experts, 10 experts per token, MoE intermediate size 640) on TP4.
- MTP with `"num_speculative_tokens": 4` and GDN state replay (on by default with prefix caching).
- DCP2, one data-parallel replica and synchronous scheduling.
- GPU KV: Host KV (`long_context_kv`) is off. A CPU KV pool or disk tier in `--kv-transfer-config` is allowed, so the [reference launch](getting-started.md#4-launch) qualifies.
- The interconnect resolves to PCIe switch P2P (`SM70 interconnect=pex_p2p`). NVLink and NCCL-only systems keep the standard verifier.

When all hold, it sets the following. Explicit values take precedence.

| Setting | Value | Effect |
| --- | --- | --- |
| `VLLM_SM70_MTP_GDN_NATIVE_VERIFY` | `1` | Native GDN verification and accepted-state replay for eligible batches. |
| `VLLM_SM70_QWEN38_NATIVE_ROUTER_TOPK` | `1` | Native router for 17–64 eligible FP16 router rows. |
| `VLLM_SM70_AWQ_QWEN38_GROUPED_QPN_MAX_TOKENS` | `48` | Raises the grouped AWQ MoE row limit from 40 to 48. |
| `"sm70_gdn_input_v154"` in `--kernel-config` | `true` | Packed FP16 GDN input projections for 2–64 rows in FULL verification graphs, and the 3–4 row FULL decode route. It covers AWQ g32 and standard NVFP4 FP16 projections, not FP4-Local or NVFP4-QAD MXFP8 projections. |

These kernels change the reduction order, so floating-point rounding and near-tie token choices can differ from the standard verifier. To keep the standard verifier, set the three variables to `0`, `0` and `40` and add `"sm70_gdn_input_v154": false` to `--kernel-config`.

Since 0.2.1 (0.2.0 does not have this key and fails to start with it), for Flash-Next on SM70 under Model Runner V2, `"sm70_hc_down_fixed_order": true` in `--kernel-config` computes the HyperConnection down projection of prefill rows with a fixed-order two-segment FP32 kernel ([#403](https://github.com/Leonccaa/ReVolta/pull/403)). It is off by default. The default path uses cuBLAS, which picks its split-K from the number of rows in the batch, so the same row can round differently when `--max-num-batched-tokens` or the chunk boundaries change. If long-context retrieval is sensitive to the prefill chunking, you can try the option to remove this row-count-dependent rounding change in the HyperConnection down projection. It does not guarantee end-to-end identical results. The fixed-order kernel gives every row the same result at any row count and chunk offset (zero differing bits in the PR's single-GPU operator check). It does not improve accuracy against an FP64 reference: 99.2–99.3% correctly rounded, against 99.2–99.6% for cuBLAS. It applies only to batches that contain prefill rows, and those batches run without piecewise CUDA graph replay. On one GPU the kernel was slower than cuBLAS at 1024 rows and below, and faster from 1600 rows up. Measured on PCIe 4×V100, option on against off:

| Setup | Cold prefill 1K / 32K | Mixed batch, two long decodes | 4 concurrent requests |
| --- | --- | --- | --- |
| NVFP4, MTP5, Host INT8 KV | +7.3% / +3.4% time | −6.4% / −3.5% tok/s | −5.7% tok/s overall |
| AWQ, DFlash2, GPU KV | +6.1% / +5.1% time | −3.6% / −5.0% tok/s | unchanged, within 4% noise |

Both setups got slower in prefill and in mixed batches, which is why the option stays off. NVLink was not measured.

The experimental `VLLM_SM70_QWEN4_FP8_MOE_FUSED_DECODE` switch defaults to `0`. Set it to `1` before loading Qwen4-35B-A3B on SM70 TP4 to fuse the routed block-FP8 expert stages for 4–16 decode rows.

The experimental `VLLM_SM70_QWEN4_HC_ALLREDUCE_COMBINE` switch defaults to `0`. Set it to `1` before loading Qwen4-35B-A3B on SM70 TP4 to hand each attention and MLP block output to the next HyperConnection module unreduced; inside a captured CUDA graph with 1–16 rows, one kernel then performs the TP4 push all-reduce together with the HyperConnection combine and RMSNorm. Other shapes keep the separate all-reduce and combine.

For Qwen4-35B-A3B with MTP or DFlash2 on SM70 TP4, the ReVolta profile turns on the routes that were measured together: in `--kernel-config`, `sm70_qsa_device_history`, `sm70_qsa_input_batch`, `sm70_hc_down_fixed_order` and, for NVFP4 weights, `sm70_skinny_moe`; in the environment, `VLLM_SM70_QWEN4_HC_ALLREDUCE_COMBINE=1` and `VLLM_SM70_QWEN38_GDN_NO_PACK=0`. MTP adds `VLLM_SM70_MTP_DRAFT_SINGLE_GRAPH=1` and `VLLM_SM70_MTP_STATIC_DRAFT_VOCAB_RANKING=qwen4_bpe_special`. With FP8 weights, both methods add `VLLM_SM70_QWEN4_FP8_MOE_FUSED_DECODE=1` with `VLLM_SM70_FP8_MOE_LEGACY_SINGLE_TOKEN_COMPACT=0`. A value given explicitly always wins, and the startup profile line reports each one with its source.

One form keeps `sm70_hc_down_fixed_order` off instead: NVFP4 weights, MTP3 with its per-batch-size schedule and a planar KV cache on four PCIe GPUs, with no more requests than the MTP graph request cap (16 by default) and piecewise graphs for mixed steps. There the default MTP capture sizes also extend to 256 tokens (96, 128, 160, 192 and 256 are added), so the steps of a short prompt replay piecewise graphs. The first token at 32 to 256 prompt tokens then takes about 87 ms instead of about 160 ms. Greedy outputs can differ from the fixed-order kernel's.

### Qwen4 DFlash2 context projection

For Qwen4-35B-A3B with an unquantized FP16 DFlash2 drafter, set `"qwen4_sharded_context_fc": true` in the `sm70_dflash2` object of `--speculative-config` to split the 10240-to-2048 projection across four SM70 GPUs. This requires fully connected NVLink and the active HC low-latency communicator. Each rank loads 512 output rows from the full checkpoint and gathers the projected columns on its current TP group.

To test the push buffer, also set `"qwen4_context_push": true` in the same object. This applies to eager main-group calls with 1–256 rows. The prefill lane uses its own all-gather. Graph capture, larger batches and a missing buffer use the ordinary all-gather. Both options default to `false`. Setting only the push option leaves the projection replicated.

## Launch options

All options in this section are deployment scope.

### KV cache format

`--kv-cache-dtype` selects the target KV storage format.

| Value | Status | Storage format |
| --- | --- | --- |
| `auto` (default) | stable | Planar INT8 for the QSA target on SM70 (the reference setting). Planar E4M3 for an eligible QSA target on other CUDA devices. `int8_ds_mla` for Hy4-flash under the ReVolta profile (see [Hy4-flash](hy4-flash.md)). |
| `int8`, `int8_per_token_head` | stable | Planar INT8 with round-to-nearest-even and dynamic FP32 scales per token and head. For the QSA target, both names select the same format. |
| `fp8_per_token_head` | experimental | Planar E4M3FN with dynamic FP32 scales per token and head. No KV scale pack is needed. |
| `fp8`, `fp8_e4m3` | stable, frozen | Scalar E4M3 with calibrated per-layer K/V scales. It still works and is functionally tested, but it is no longer optimized (#348). On SM70 with FlashAttention-V100, `fp8` resolves to `fp8_e4m3`. Setup: [Scalar E4M3 KV](checkpoints.md#scalar-e4m3-kv-frozen). |
| `float16` | stable | Model-precision storage. Uses the most GPU memory per token. |

`auto` selects planar INT8 only when the model has QSA selector metadata, `--calculate-kv-scales` is not set and prefill context parallelism is 1. Otherwise the generic vLLM rules apply. Planar formats use four page regions `[K | V | sK | sV]`, not upstream vLLM's inline FP8 page layout. The old name `fp8_e4m3_per_token_head` is removed without an alias.

The ReVolta profile enables native paged QSA decode by default with Model Runner V2 on SM70 TP4/DCP2 when main KV resolves to planar INT8, on both PCIe and NVLink. This covers eligible target decode (H12), including reads from the GPU hot pool in Host KV mode, and eligible INT8 MTP draft decode (H6). FP16 DFlash2 draft reads are unchanged. To keep the previous decode readers, add `"sm70_qsa_paged_int8_h12": false` to `--kernel-config`.

With DCP1, the ReVolta profile turns on the paged H6 reader for Qwen3.8 Flash-Next (`sm70_qsa_paged_h6_dcp1`). It covers target and MTP draft decode with INT8 or FP16 main KV, on the GPU or in Host KV, where the Triton reader ran before; a batch wider than 64 rows (five MTP drafts at 16 requests) is split into reader calls of at most 64 rows. On four PCIe V100s with INT8 Host KV and five MTP drafts, each request ran 8% more decode steps per second at 4 requests and 13% more at 8. GSM8K gave 29, 30 and 29 of 30 at 1, 8 and 16 requests (29, 30 and 30 with the Triton reader), and retrieval at 32K and 128K tokens passed 6 of 6 with both. To keep the Triton reader, add `"sm70_qsa_paged_h6_dcp1": false` to `--kernel-config`.

Draft KV:

- **MTP** inherits the target format, with GPU KV and with Host KV. To override it, set `"kv_cache_dtype"` in `--speculative-config`; `"float16"` keeps an FP16 draft with an 8-bit target, and the INT8 names are accepted when the target uses INT8. Host KV placement of the draft is described in [KV offload](kv-offload.md).
- **DFlash2** with the SM70 QSA target uses FP16 draft KV by default, with GPU KV and with Host KV.

### Speculative decoding

These fields go in `--speculative-config`.

| Field | Type | Default | Range | Since | Status | Effect and trade-offs |
| --- | --- | --- | --- | --- | --- | --- |
| `draft_sample_method` | string | `greedy` | `greedy`, `probabilistic` | 1Cat | stable | How the drafter picks proposals. MTP must stay `greedy`: a probabilistic MTP draft corrupts output above `max_num_seqs=2` at temperature above 0 (1CatAI/1Cat-vLLM#656). For DFlash2, `probabilistic` is recommended; it passed the 0.1.4 release gate at 1–8 concurrent requests, temperature 1 with thinking, tool calls and structured output. This setting affects drafting and draft verification only; clients can still use any sampling parameters. |
| `num_speculative_tokens_per_batch_size` | list of `[first, last, drafts]` | profile default ([Default schedules](dynamic-speculative-decoding.md#default-schedules)) | inclusive ranges of the scheduled request count | 0.2.0 | stable | Chooses the number of drafts from the number of scheduled requests. See [Dynamic speculative decoding](dynamic-speculative-decoding.md). |
| `kv_cache_dtype` | string | unset (inherit) | see [KV cache format](#kv-cache-format) | upstream | stable | Draft KV format; see the draft KV notes above. |

For eligible greedy Flash-Next MTP target batches on SM70 TP4 with Model Runner V2, `"sm70_mtp_bounded_target_head": true` in `--kernel-config` enables a bounded QPN8 vocabulary search. It is experimental and off by default. The search runs for up to 12 rows on the greedy target fast path: it rescores 128 candidates per rank with the original FP16 head and runs the full FP16 head for rows where the bound cannot establish the winner. Larger batches keep the existing target head.

DFlash2 options are in [DFlash2 speculative decoding](dflash2.md) and [speculative_config.sm70_dflash2 keys](#speculative_configsm70_dflash2-keys).

### Memory and capacity

| Option | Type | Reference value | Default | Since | Status | Effect and trade-offs |
| --- | --- | --- | --- | --- | --- | --- |
| `--gpu-memory-utilization` | float | `0.956` | `0.92` | upstream | stable | Share of each GPU's memory the engine may use; the rest of the reserve sizes the KV cache. Keep the GPUs free of other processes that use GPU memory. 0.2.0 acceptance runs at `0.956` without multimodal stress. Measure again if you raise concurrency or media limits. |
| `cpu_bytes_to_use` in `--kv-transfer-config` | integer bytes | `51539607552` (48 GiB) | none | upstream | stable | Size of the CPU KV pool, summed over all four workers (48 GiB = 12 GiB per worker). It needs host memory on top of the PLE table; see [System memory and storage](#system-memory-and-storage) and [KV offload](kv-offload.md). |

### CUDA graph reserve

Model Runner V2 cannot measure CUDA graph memory before it sizes the KV cache, so the ReVolta profile reserves graph memory per GPU through `VLLM_V2_CUDAGRAPH_MEM_MIB`. The value depends on the speculative method, the draft schedule, the checkpoint and the KV format. Planar KV means `int8` (including `auto` on V100) or `fp8_per_token_head`.

| Speculative method | KV format | Reserve per GPU |
| --- | --- | ---: |
| MTP, fixed draft count | Planar | 600 MiB |
| MTP with a dynamic draft schedule, `num_speculative_tokens` up to 4 (the reference configuration) | Planar | 705 MiB |
| MTP with a dynamic draft schedule, `num_speculative_tokens` 5 or more | Planar | 800 MiB |
| MTP | Scalar E4M3 or FP16 | 700 MiB |
| None | Any | 700 MiB |
| DFlash2, AWQ | Planar | 1000 MiB (1150 MiB with a positive `--mixed-prefill-step-latency-ms`) |
| DFlash2, NVFP4 or FP8 | Planar | 1024 MiB (FP8 takes the NVFP4 value; not measured with FP8) |
| DFlash2 | Scalar E4M3 or FP16 | 1200 MiB |
| DFlash2, Muse Glimmer | Any | 1200 MiB |

With DFlash2 the profile also turns off the single-request verifier tail graphs. An explicit `VLLM_V2_CUDAGRAPH_MEM_MIB` takes precedence.

If the startup log shows `CUDA graphs took … more than the reserve the KV cache was sized with`, set `VLLM_V2_CUDAGRAPH_MEM_MIB` to at least the value in the message, or lower `--gpu-memory-utilization`. Otherwise the KV cache uses memory that the graphs need, and a large mixed step can run out of GPU memory. A reserve that is too high wastes KV capacity.

### Prefill lane graph storage

`--prefill-lane-config` accepts the experimental `graph_sm_tiers` list (default `[]`, unreleased). With `cuda_graphs` enabled, set `"graph_sm_tiers": [56, 48]` to capture eligible shapes on existing 56 and 48 SM tiers. Counts refer to the actual [prefill lane](prefill-lane.md) partitions after rounding. Each selected tier records the full tier's sequence-parallel sizes that fit the restricted chunk limit. Serial streams share physical scratch pages. Graph instances and allocations beyond the shared block still consume device memory. Compare the startup log's graph reserve, retained memory and available KV capacity. Rebuild the CUDA allocator extension and use the native PyTorch CUDA allocator.

### Multimodal input

| Option | Type | Reference value | Default on V100 | Since | Status | Effect and trade-offs |
| --- | --- | --- | --- | --- | --- | --- |
| `--limit-mm-per-prompt` | JSON | `{"image": 128, "video": 1}` | 128 images, 1 video (Hy4-flash: 16 images) | upstream | stable | Media items per request, counted when the request arrives ([what bounds a request first](multimodal.md#item-counts-per-request)). A modality left out keeps its default. A lower image count leaves more host memory for bursts of large images. |
| `--mm-max-new-images` | integer ≥ 0 | not set | off | 0.3.0 | stable | Limits each request to this many images the frontend process has not seen before; a request over the limit gets HTTP 400. It bounds the frontend memory one request can need, because new images are preprocessed in the API server process. The set of seen images is per frontend process and is lost on restart, so a long chat that resends its earlier images can be rejected: use it with a single API server process only. See [Memory use](multimodal.md#memory-use). |

Image resizing, video frames and per-request media budgets are in [Multimodal input limits](multimodal.md).

### API server

Python remains the default. Set `VLLM_USE_RUST_FRONTEND=auto` to try Rust with the configurations below. Use a single local engine and HTTP server with `--enable-auto-tool-choice`. Check the startup log for `frontend=rust` or the Python fallback reason.

| Local model | TP | DCP | Reasoning parser | Tool call parser | Additional settings |
| --- | --- | --- | --- | --- | --- |
| Flash-Next AWQ-g32 or NVFP4 | 4 | 2 | `qwen3` | `qwen3_coder` | Use the [reference launch](getting-started.md) with the cache settings below. |
| [Qwen4-35B-A3B](qwen4-35b-a3b.md#launch) | FP8 2 or 4, NVFP4 1, 2 or 4 | 1 | `qwen4` | `qwen4` | Set `--tokenizer-mode qwen4` and point `--tokenizer` to the native tokenizer. |
| [Hy4-flash VL AWQ-g32](hy4-flash.md) | 4 | 4 | `hy_v4` | `hy_v4` | The built-in template uses Python string formatting. Use `--chat-template-content-format openai` to preserve interleaved media and text. |

For local images and video, keep `--no-language-model-only`. You can leave the default LRU cache enabled, select `--mm-processor-cache-type shm` or disable the cache with `--mm-processor-cache-gb 0`. If the installed Rust binary cannot honor the requested cache, `auto` keeps Python. For text only, use `--language-model-only` and omit media options.

With `auto`, standalone `vllm serve` keeps Python for external encoding. For [same-host `serve-epd`](encoder-disaggregation.md#same-host-one-command), use the inference settings above with a single CPU encoder and the official vLLM Router. The launcher selects both frontends and the router together. A failed startup probe selects Python before workers start.

To require Rust for local Flash-Next image input, set `VLLM_USE_RUST_FRONTEND=1`, keep `--no-language-model-only` and pass `--limit-mm-per-prompt '{"image":16,"video":0}'`. Use the Rust executable from the same build. The launcher passes the image count and pixel limit from the model profile or your overrides. Use `--mm-processor-kwargs` to set `min_pixels` and `max_pixels` for both modalities or under `images_kwargs` and `videos_kwargs` separately. The aliases `size.shortest_edge` and `size.longest_edge` also specify pixel counts. The launcher applies the [same precedence as Python](multimodal.md#how-settings-are-merged). On Hy4-flash, the video processor uses only the upper pixel bound when resizing. Rust processes images individually and checks the request's encoded and decoded byte budgets. The engine can still reuse encoded embeddings.

For image and video chat, install `ffmpeg` and `ffprobe` on `PATH` and set `--limit-mm-per-prompt '{"image":16,"video":1}'`. On CUDA, Flash-Next, Qwen4-35B-A3B and Hy4-flash default to one video per prompt on both frontends. To allow two clips, set `--limit-mm-per-prompt '{"image":16,"video":2}'`. Frame and pixel settings apply to each clip. Images and videos share the request's item, encoded byte and decode budgets. Raising the count can increase host memory and encoder work. The default frame limit is eight for the two Qwen models and sixteen for Hy4-flash. On Hy4-flash, to sample up to 32 frames, set both `--media-io-kwargs '{"video":{"num_frames":32}}'` and `--mm-processor-kwargs '{"videos_kwargs":{"max_frames":32}}'`. Raising the processor limit alone keeps the loader at 16 frames. The loader count must fit both the processor limit and `VLLM_MAX_VIDEO_FRAMES` when enabled. Set `videos_kwargs.max_pixels` under `--mm-processor-kwargs` for a separate video limit. For [a separate vision encoder](encoder-disaggregation.md#same-host-one-command), the Rust inference server uses the encoder's grid and timestamps to build the prompt.

The supervised Rust frontend honors the default `lru` policy. Use `--mm-processor-cache-gb` to set the processed input budget or set it to zero to disable reuse. Regular generation and render-only requests (including tokenization) keep independent histories, each with that budget. Beam search bypasses the processor cache, so include the media with each beam search request. A UUID can be reused without the media while its entry is resident. Without a UUID, the frontend reads the media to identify it. Resetting the multimodal cache clears both histories. Keep each UUID bound to one immutable input. When a batch exceeds capacity, the entries retained can differ between frontends because they compute different content hashes for inputs without UUIDs.

When enough space is available in `/dev/shm` at startup, the frontend can send LRU entries to the local engine by shared memory. If space is limited, it keeps the LRU and sends tensors inline. To select FIFO shared memory caching explicitly, use `--mm-processor-cache-type shm --mm-processor-cache-gb 1`. Reserve room for the buffer alongside other engine allocations. Items larger than `--mm-shm-cache-max-object-size-mb` (default 128 MiB) or unable to fit in the ring travel inline. EngineCore copies shared features before scheduling. These copies and in-flight requests use additional host memory. The engine manages its encoder cache separately.

The Rust HTTP body limit defaults to 32 MiB, including base64 overhead. Set `VLLM_HTTP_MAX_REQUEST_BODY_SIZE` in bytes for larger inline requests. The media budgets still apply after parsing the request. Downloads and inline images share a request byte budget. Remote images count the body bytes read on every attempt, including interrupted transfers. The per-response limit resets on retry. Each attempt uses `VLLM_IMAGE_FETCH_TIMEOUT` (default 5 seconds). All attempts and backoff for one URL share a deadline of twice that value. A single image must fit the engine's encoder budget, even with chunked prefill.

Set `VLLM_MEDIA_URL_ALLOW_REDIRECTS=0` to read the original HTTP response without following its `Location` header. Both frontends follow redirects by default.

For trusted clients, set `--allowed-local-media-path` to a directory to allow `file:` URLs for images and videos. File reads share the request byte budget with downloads and inline media. Supplying the file again with a warm UUID still counts its bytes. A UUID-only reference skips the read. The Rust connector also limits each file to 256 MiB by default, independently of the request budget.

For `serve-epd`, include the directory in `--engine-args` and make it available to both services. The byte budget applies to each encoder request. Images sent together share one budget. The router sends each video separately.

Use Python for raw embedding tensors, media I/O options other than `video.num_frames`, per-request processor overrides, stored Responses, Responses output log probabilities or the dashboard. The startup probe cannot inspect future requests. To switch back, restart with `VLLM_USE_RUST_FRONTEND=0`. See [build and selection modes](../BUILDING.md#testing-the-optional-rust-frontend).

| Option | Type | Default | Since | Status | Effect and trade-offs |
| --- | --- | --- | --- | --- | --- |
| `--enable-dashboard` | boolean | `false` | 0.2.0 | optional | Serves the built-in aggregate metrics page at `/dashboard/`. Off by default. Calculations run in the browser; the data routes follow the API key. See [Dashboard](dashboard.md). |
| `--structured-outputs-config` | JSON | `{"backend": "auto"}` | upstream | stable | `{"backend": "xgrammar"}` pins the structured-output backend. With `auto`, the engine keeps the backend it chose for the first structured-output request. |
| `--sse-keep-alive-interval` | integer seconds, ≥ 0 | `0` (off) | 0.1.2 | stable | Sends an SSE comment line (`: keep-alive`) after this many idle seconds on streaming responses, so proxies with read timeouts keep the connection open during queueing and prefill. The reference launch uses `15`. |
| `--sanitize-control-tokens` | boolean | `false` | 0.2.0 | stable | See [Chat control tokens](#chat-control-tokens-and-the-reasoning-end-of-turn-mask). |

### Forced tool calls

`tool_choice` set to `required` or to a named function is enforced while the model generates, on Chat Completions and Responses, streaming and not. `auto` and `none` are not affected.

| `--tool-call-parser` | How a forced call is written |
| --- | --- |
| `glm47`, `hy_v4`, `muse_glimmer`, `qwen3_coder`, `qwen4` | In the model's own call format |
| `glm45` | Not enforced: the model can answer in text or call another function |

- The function name is always one the request allows. A named choice, or `parallel_tool_calls: false`, gives exactly one call.
- `qwen3_coder` and `qwen4` follow the parameter schema. If xgrammar cannot compile the schema of a tool, the server logs a warning and leaves the arguments of that tool free.
- `glm47`, `hy_v4` and `muse_glimmer` fix the parameter names, their order, the required ones, `enum` and number or boolean values. Strings, arrays and objects are free text. A schema that uses `anyOf` or similar at its top level leaves the parameter names free as well. If it allows additional properties, their names are not checked against the declared ones. Validate the arguments before you use them.
- A call that `max_tokens` cuts off is incomplete.
- The rules apply after the reasoning, also with `enable_in_reasoning`. `glm47` and `hy_v4` return no call if the model writes one inside its reasoning and then ends the turn. `muse_glimmer` constrains the reasoning as well: it allows one reasoning message and one short message to the user, which is returned as `content`, before the calls.
- `muse_glimmer` does not constrain a request that continues the last assistant message.
- These parsers need the `xgrammar` backend. Start the server with `--structured-outputs-config '{"backend": "xgrammar"}'`: with `auto`, a first request that falls back to another backend makes later forced calls fail.

### Chat control tokens and the reasoning end-of-turn mask

`--sanitize-control-tokens` (boolean, default `false`, deployment scope) encodes selected control tokens in chat messages, tool results and documents as plain text. This covers special tokens and the added tokens listed in the tokenizer’s `chat_control_tokens`. Without that list, only added tokens written literally in the template are selected alongside special tokens. A template can construct other tokens dynamically. For example, Hy4-flash builds `<think:opensource>` and `<tool_call:opensource>` this way, so both HF frontends can still encode those spellings as single tokens. On Python it applies to the Hugging Face chat template path. A tokenizer that does not forward the option, for example the Mistral tokenizer, ignores it. The setting cannot be turned off per request. For Flash-Next and Hy4-flash the managed Rust frontend supports the flag with the Hugging Face renderer (tokenizer mode `auto` or `hf`). An older Rust binary fails the startup probe so automatic selection keeps Python. For multimodal requests with the flag enabled, set `--chat-template-content-format openai`. Both Hugging Face renderers reject media in `string` format because the placeholders would be treated as client text. This includes the default Hy4-flash format. The native `--tokenizer-mode qwen4` renderer always encodes client text separately from template controls. See [#157](https://github.com/Leonccaa/ReVolta/issues/157).

`VLLM_QWEN_REASONING_EOS_MASK` (boolean, default `1`, deployment scope, since 0.2.0) suppresses the model's end-of-turn token while a request is still inside its reasoning block. It stops a Qwen chat model that writes the end-of-turn marker in its reasoning from ending the turn with reasoning only and no answer. On by default since 0.2.1; set `0` to disable it. It acts only when the request asks for reasoning content, uses the Qwen3 reasoning parser with thinking enabled, runs on Model Runner V2 and has a prompt that already contains an unclosed thinking start tag. A request that restricts sampling to an explicit `allowed_token_ids` list is not masked, because the mask could otherwise leave no selectable token. A template that lets the model write the thinking start tag itself is not masked at the start of the request. See [#157](https://github.com/Leonccaa/ReVolta/issues/157).

### QSA index keys, QPN8 and M48

- `qsa_index_int8` in `--kernel-config` (default `true`, since 0.2.1, [#414](https://github.com/Leonccaa/ReVolta/pull/414)) stores the compressed index keys as 132-byte INT8 rows, about 48% smaller than FP16. With Host KV the GPU history segment holds about 1.8 times as many blocks. Offline top-k recall was 0.994 on average. `false` keeps FP16 pages. The format is part of the SSD page identity, so the two are never mixed across restarts. See [Host KV](host-kv.md#int8-index-keys-021).
- `sm70_mtp_draft_qpn8` (default on) stores the MTP draft projections as per-channel INT8 since 0.2.1, except `fc_hidden`, which stays FP8 ([#410](https://github.com/Leonccaa/ReVolta/pull/410)). The SSD identity of MTP draft pages records the scheme.
- To try six-way split-K on the Qwen4 GDN and QSA input projections, set both `sm70_qwen4_qpn8_projections` and `sm70_qwen4_qpn8_split_k` to `true` in `--kernel-config`. Both default to `false`. Split-K applies to 33–40 decode rows on four fully NVLink-connected V100s (TP4), with input width 2048 and output width 3072 or 3200. Other batch sizes and PCIe systems keep the existing projection path.
- With 49–64 target rows (16 requests with three drafts each), the native H12 paged reader and the GDN input projection now serve up to 64 rows instead of 48 ([#411](https://github.com/Leonccaa/ReVolta/pull/411), [#412](https://github.com/Leonccaa/ReVolta/pull/412)). `VLLM_SM70_NVFP4_RAW_GROUPED_M48_V154` is on by default and, for NVFP4 deployments that meet its admission conditions, applies from 41 to 64 rows ([#413](https://github.com/Leonccaa/ReVolta/pull/413)). AWQ is not affected by it.

### Prefix-cache hashing in Rust (research)

`REVOLTA_RESEARCH_PREFIX_HASH_RUST=1` (default `0`, experimental) computes the prefix-cache block hashes of plain-text requests in the optional `vllm._prefix_hash` extension instead of Python. It applies only with `--prefix-caching-hash-algo sha256` (the default). The hashes are byte-identical, so cache hits, KV events and the Host KV SSD page identity do not change. Requests with images, LoRA, a cache salt or prompt embeds, and token IDs that are not plain integers in the 32-bit range keep the Python hasher. Startup compares the extension with Python on fixed inputs. A missing extension or a failed comparison logs a warning and keeps Python hashing. The startup log states which hasher is active. The extension is built from `rust/prefix-hash` (see its README); a build without Rust omits it.

### Shutdown and diagnostics

| Option | Type | Default | Since | Status | Effect and trade-offs |
| --- | --- | --- | --- | --- | --- |
| `--shutdown-timeout` | integer seconds, ≥ 0 | `0` | upstream | stable | With `0`, a stop aborts in-flight requests immediately and skips the host KV SSD final flush. A positive value lets in-flight requests run for up to that many seconds (with host KV, that value minus 5 s), then aborts the rest, which end with `finish_reason: "abort"`. The host KV SSD tier uses the rest of that window for a best-effort final flush. Pages that were not written are misses on the next start. The reference launch uses `30`. |
| `--shutdown-engine-grace` | float seconds, ≥ 0 | `5.0` | 0.3.0 | stable | Extra time for the local EngineCore to finish cleanup and report retirement during a normal shutdown. Adds to the outer engine manager's remaining request-drain budget. Use `0` to disable the extra wait. |
| `--shutdown-reap-timeout` | float seconds, ≥ 0 | `--shutdown-timeout` | 0.2.0 | stable | Extra wait for processes to exit after a worker or the local engine core reports that it has retired. Capped by `--shutdown-timeout`; `0` disables the wait. It does not change request draining or SSD flush deadlines. Missing reports still lead to signal escalation. |
| `--watchdog-config` | JSON | watchdog off | 0.1.4 | stable | Stack-dump watchdog (#33). Fields: `dump_dir` (empty default disables it), `timeout` (seconds without progress, default `300`, greater than 0) and `check_interval` (seconds between checks, default `10`). |

A stop first lets in-flight requests run for up to `--shutdown-timeout`. The host KV SSD tier uses the rest of that window for its final flush, then workers clean up and report retirement. With a positive timeout, the engine core waits for unreported workers until its own request time plus `--shutdown-timeout`, then sends SIGTERM and, 4 s later, SIGKILL. Retired workers retain their existing exit grace and `--shutdown-reap-timeout` allowance.

- **Without an EngineCore retirement receipt**, the outer manager waits for `--shutdown-timeout` plus `--shutdown-engine-grace`. With multiple API processes, the manager adds the grace to the time left after stopping the API processes within the shared request-drain budget. With `--shutdown-timeout 0`, the outer manager still waits for `--shutdown-engine-grace`. At the deadline it sends SIGKILL to the engine process tree and waits up to 1 s more for the EngineCore to exit. The reference `--shutdown-timeout 30` with the default grace gives a 35 s wait before SIGKILL when the full drain budget is available.
- **With an EngineCore retirement receipt**, `--shutdown-reap-timeout` still starts at the receipt timestamp and remains capped by `--shutdown-timeout`. The outer manager waits until the later of the original deadline including engine grace and the receipt-based exit deadline.

The `docker stop` grace covers the entire container exit, including process exit after retirement, release of page-locked host memory, and API cleanup. The reference deployment uses `docker run --stop-timeout 120`. Use at least 120 s for the reference configuration when overriding the budget with `docker stop --time` or setting `TimeoutStopSec` in systemd. Allow for request drain, EngineCore cleanup, any post-receipt exit wait, and API cleanup when setting a different budget. The default 10 s Docker grace can expire after EngineCore finishes resource cleanup while the processes are still exiting. When Docker has the shorter deadline, it can terminate the container with exit code 137 before the engine manager's own deadline. The multi-port data-parallel supervisor also has its own child shutdown deadline of `--shutdown-timeout` plus 5 s.

When an independent local EngineCore loses its owning frontend process, it stops draining requests and starts resource cleanup. MoE data parallel deployments require the supervisor to stop the whole replica group together. Outside a container, run the service under a supervisor that can stop the entire process group if any descendant stays blocked during cleanup.

When the watchdog is enabled, a background thread runs in the engine core process (`engine_<dp_rank>`) and in each worker (`worker_<rank>`). If that process makes no progress for `timeout` seconds, it appends a numbered dump of all its Python thread stacks to `<dump_dir>/VLLM_STACK_DUMP_for_<name>_<pid>.log`, at most once per stall, and logs `[Watchdog]Dumped stack to ...`. The engine core also dumps its stacks on SIGTERM. Waiting for incoming work does not count as a stall. The watchdog only records stacks: it does not restart or kill the process. Example:

```bash
--watchdog-config '{"timeout": 300, "check_interval": 10, "dump_dir": "/data/revolta/dumps"}'
```

## Interconnect

The engine selects the interconnect automatically and each worker logs `SM70 interconnect=<mode>`: `pex_p2p` (all GPUs under one PCIe switch with P2P), `nvlink` or `no_p2p`. On a PCIe switch, custom all-reduce runs inside CUDA graphs and larger payloads use NCCL.

Disabling custom all-reduce (`--disable-custom-all-reduce`, or `VLLM_SM70_INTERCONNECT=nccl` on an SM70 TP4 group) also yields `no_p2p`, and the logs then say `P2P not checked`, for example `no_p2p (custom all-reduce disabled; P2P not checked)` in the `ReVolta profile` line. That says nothing about whether the GPUs have peer access; the prefill lane runs its own peer probe.

For a four-V100 tensor-parallel group, a missing peer path does not by itself block the start: with the default `auto` the whole group ends up on NCCL, and each worker's `SM70 interconnect=no_p2p` line reports why. A topology screen runs first: a group that is neither a full NVLink mesh nor four GPUs under one PCIe switch is not given a custom all-reduce candidate, so no peer probe runs and the reason reads `upstream excludes more than two PCIe-only GPUs`. `VLLM_SM70_INTERCONNECT=pex` or `nvlink` skips that screen but not the probes after it. Then every rank checks peer access to the other ranks of the group, and the group takes the common answer, so one failing rank moves the whole group: `P2P unavailable on at least one rank; entire group uses NCCL`. A PCIe-switch group can pass that driver check and still fail the fresh IPC probe, which reads `fresh IPC failed; entire group uses NCCL`. A group that lands on `no_p2p` gives up more than the all-reduce kernel: the SM70 push all-reduce buffers, the fused HC path and the QSA DCP2 peer exchange are all created from this same decision, so without them that traffic uses the ordinary NCCL collectives too. No partly connected board has been measured.

| Name | Type | Default | Range | Since | Status | Effect and trade-offs |
| --- | --- | --- | --- | --- | --- | --- |
| `VLLM_SM70_INTERCONNECT` | string | `auto` | `auto`, `pex`, `nccl`, `nvlink` | 0.1.0 | stable | `auto` detects NVLink, then a PCIe switch topology (PIX/PXB) with a fresh P2P check. `pex` skips the topology query but still checks P2P. `nccl` disables custom all-reduce. `nvlink` forces the fully connected path and still checks P2P; on a local single-replica TP4 group it also takes the [NVLink TP4 profile](#nvlink-tp4-auto-configuration), which is how a host whose NVML cannot report its links reaches it (experimental). `--disable-custom-all-reduce` overrides all of them. |
| `VLLM_SM70_PCIE_SWITCH_CAR_MAX_BYTES` | integer bytes | `327680` (320 KiB) | ≥ 0 | 0.1.0 | stable | Largest payload the PCIe switch custom all-reduce handles; larger payloads use NCCL. `0` removes the byte cap but keeps the other custom all-reduce limits. On a PCIe switch TP4 group, an explicit value also sets both TP4 push limits below (`sm70_tp4_push_max_bytes` and `sm70_tp4_push_sum2_max_bytes`) and takes precedence over them. |
| `sm70_tp4_push_max_bytes`, `sm70_tp4_push_sum2_max_bytes` in `--kernel-config` | integer bytes | PCIe switch TP4: `245760` (240 KiB) for both; NVLink TP4: `327680` (320 KiB) for both | ≥ 0; `0` means the whole 327680-byte slot | 0.2.2 | stable | Largest captured FP16 payload that the SM70 TP4 one-stage push all-reduce takes for an ordinary all-reduce and for the fused residual add plus all-reduce (sum2); larger payloads use NCCL or a local add first. Push also needs a contiguous tensor with 16-byte aligned address and length. 327680 is the size of the registered push buffer slot. The PCIe defaults come from a four-GPU microbenchmark in which push is faster than NCCL up to 240 KiB and slower from 260 KiB. On four NVLink V100s (all six pairs connected) push was faster than the pull kernel and NCCL, and the fused sum2 faster than a local add followed by push, at every size up to the slot, so the NVLink defaults are the slot size. All ranks must use the same values. |
| `VLLM_SM70_PCIE_SWITCH_CAR_GRAPH_ONLY` | boolean | `1` | `0`, `1` | 0.1.0 | stable | `1` uses custom all-reduce only inside CUDA graphs; eager calls use NCCL. With `0`, eager calls also use it, within the same byte cap. |
| `VLLM_SM70_NVLINK_HC` | boolean | `0` | `0`, `1` | 0.2.0 | experimental | Flash-Next HC sharding, fused all-reduce and HC, and the QSA DCP2 query exchange and output merge over NVLink. All six GPU pairs must have direct NVLink and native peer atomics. `VLLM_SM70_INTERCONNECT=nvlink` declares the pairs where NVML cannot report them, but it does not bypass the atomics or the group's P2P check. The [NVLink TP4 profile](#nvlink-tp4-auto-configuration) sets it to `1` and sets `sm70_hc_ll_async: true` to allow it with asynchronous scheduling. The QSA route takes FP16 queries with six 256-element heads per rank and up to 64 rows. It can change floating-point rounding. |
| `sm70_hc_chain_max_rows` in `--kernel-config` | integer rows | `48` | 2–64 | 0.2.2 | stable | Largest batch that the Qwen3.8 Flash-Next SM70 TP4 FP32 concurrent HyperConnection chain takes; larger batches use the dense projections. The chain sends every row's output over the TP links, so its cost grows with the row count. On four PCIe V100s with MTP5 it was faster than the dense projections at 32 and 48 rows (8 and 12 requests) and slower at 64 (16 requests). 64 is the kernel's row capacity. |
| `sm70_mtp_graph_max_requests` in `--kernel-config` | integer requests | unset (16) | 1 or more | 0.2.2 | stable | Largest number of requests for which the SM70 Flash-V100 compile graph captures the split MTP verifier and draft CUDA graphs when no capture sizes are given; larger batches run without these graphs. The capture table uses `sm70_graph_sizes.speculative_request_sizes` up to this value, plus the limit itself, at most `--max-num-seqs`. |
| `VLLM_SM70_DCP2_P2P` | boolean | `0` | `0`, `1` | 0.2.0 | experimental | QSA DCP2 query and packed output/LSE exchange through the registered PCIe switch push buffers, with the A2A DCP backend (the Flash-Next default). It covers eager uniform decode and dedicated FULL decode graphs up to 53 rows; PIECEWISE graphs keep NCCL. In 0.2.0 tests with four GPUs and AWQ, it gave no stable gain in cold time to first token or decode, and fixed-prompt outputs matched the NCCL path token for token. Needs the native extension from the same build. |

### SM70 MoE, head, and graph sizing

Set these tuning groups in `--kernel-config`. They do not enable the underlying kernels. Flash-Next, Hy4 and Qwen4-35B-A3B use the defaults below on their applicable routes across interconnects. Explicit `--compilation-config` capture sizes take precedence over the automatic SM70 verifier and prefill tables.

| Group | Member | Type and range | Default | Effect |
| --- | --- | --- | --- | --- |
| `sm70_grouped_moe` | `qfn_grouped_min_rows`, `qfn_grouped_max_rows` | integer rows, 2–48, minimum ≤ maximum | 9, `null` (legacy environment value, normally 20) | QFN AWQ grouped TurboMind band. Outside it, keep the existing MoE routes. |
| `sm70_grouped_moe` | `qfn_dflash_max_chunks`, `hy4_max_chunks` | positive integers | 2, 2 | Allow more calls to cover larger batches, or use ordinary MoE above the budget. The single-call native limits are 48 QPN rows and 32 Hy4 rows. The QFN profile's existing QPN row bands still apply. |
| `sm70_head` | `mtp_bounded_max_rows` | positive integer | 12 | Above this row count, MTP target scoring keeps the dense head. |
| `sm70_graph_sizes` | `decode_request_sizes` | array of positive integers | `[1,2,4,8,16,32]` | Automatic decode buckets without speculation, up to 32 requests (the largest concurrency with SM70 graph validation) and the minimum shapes. |
| `sm70_graph_sizes` | `speculative_request_sizes` | array of positive integers | `[1,2,3,4,6,8,12,16]` | Automatic verifier request buckets. The single-request shape and the largest graphed request count are retained. The legacy wide-capture setting still adds 5 and 7. |
| `sm70_graph_sizes` | `speculative_aux_token_sizes` | array of positive integers | `[1,2,4,8,9,18]` | Auxiliary token buckets in the shared speculative capture table. |
| `sm70_graph_sizes` | `mixed_prefill_token_sizes` | array of positive integers | `[64,96,128,160,192,256]` | Extra mixed-prefill token buckets with piecewise graphs. |
| `sm70_graph_sizes` | `dfly2_draft_request_sizes` | array of positive integers | `[1,2,4,8,16,32]` | Hy4 DFly2 draft buckets, clipped to and always including scheduler capacity. |
| `sm70_graph_sizes` | `dflash2_tail_query_sizes` | array of integers 1–7 | `[7,6,5,4,3,2,1]` | Extra single-request target tail widths for the SM70 q8 path. The full q8 shape and widths selected by the speculative scheduler are independent. |

For example, add exact buckets for five and seven verifier requests:

```bash
--kernel-config '{"sm70_graph_sizes":{"speculative_request_sizes":[1,2,3,4,5,6,7,8,12,16]}}'
```

### Measured all-reduce route selection (experimental)

`topology_all_reduce` in `--kernel-config` opts a single-node tensor-parallel group into the measured peer all-reduce ported from 1CatAI/1Cat-vLLM#1245 ([#280](https://github.com/Leonccaa/ReVolta/pull/280)). Before the first model compilation and graph capture it maps which ranks reach each other directly, generates peer-reduction schedules for the activation widths this model and draft serve, compiles and qualifies them, and times each against the path the group already uses. It installs a schedule only when that measurement is more than 1% faster, so a group whose existing path wins keeps it; the winner is cached and requalified on later starts. It is off by default and the ReVolta profile never turns it on. TP1 groups, multi-node groups and tensors that do not match a tuned width, dtype or alignment keep the ordinary dispatch.

| Key | Type | Default | Effect |
| --- | --- | --- | --- |
| `enabled` | bool | `false` | Qualify, measure and install at startup. |
| `precision` | `fp16`, `fp32` | `fp16` | `fp32` sums and partial transfers round less, at the cost of conversions and more bytes on the wire. Inputs and outputs stay FP16 in both. |
| `cache_dir` | path | `null` | Where to keep selections; `null` uses a `topology-selections` directory under PyTorch's extension build root. |

```bash
--kernel-config '{"topology_all_reduce": {"enabled": true}}'
```

Qualification needs `nvidia-smi`, CUDA IPC and a CUDA/Ninja toolchain, and it costs about a minute of startup. The `Topology all-reduce rank=... setup=... widths=[...]` line reports the time and which method won each width. On the two interconnects ReVolta is validated on (four GPUs under one PCIe switch with P2P, and four GPUs whose six pairs are directly connected by NVLink), the measurement kept the existing path at every width, so we see no gain on either.

The layouts it was written for are ones we have not measured: a two-GPU NVLink group, two GPUs under one PCIe switch, eight GPUs mixing NVLink and PCIe peer links, and PCIe peer access across switches. The gains there are upstream estimates from collective timings, not served-model measurements. If you serve on such a board, try it and tell us in [an issue](https://github.com/Leonccaa/ReVolta/issues) what the startup line reported and how your tokens/s changed.

## Sampling parameters

These are request-scope settings. The server takes default sampling values from the checkpoint's `generation_config.json` (`temperature` 1.0, `top_p` 0.95, `top_k` 20), but only for fields that a request leaves out. Many chat clients send their own `temperature` and `top_p`, so check the client settings. Qwen recommends:

| Mode | `temperature` | `top_p` | `top_k` | `min_p` | `presence_penalty` | `repetition_penalty` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Thinking (default) | 1.0 | 0.95 | 20 | 0.0 | 0.0 | 1.0 |
| Non-thinking | 0.7 | 0.80 | 20 | 0.0 | 1.5 | 1.0 |

- **Endless repetition:** Qwen suggests a `presence_penalty` between 0 and 2. Higher values can mix languages and slightly lower quality.
- `presence_penalty` can only be set per request. `--override-generation-config` sets server defaults for `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty` and `max_new_tokens` only.
- `top_k` and `min_p` are not standard OpenAI fields. With the OpenAI Python SDK, pass them in `extra_body`.
- These are the model vendor's values. The `draft_sample_method` in the launch command applies only to drafting and draft verification, not to these request settings.
- With MTP, requests with a `top_k` of at most `compact_window` (2 less while the request is still reasoning) and no penalties sample from a compact candidate window (`sm70_sparse_target_sampling`, see [ReVolta serving defaults](#revolta-serving-defaults)). The non-thinking values above include `presence_penalty`, so those requests sample over the full vocabulary.

## YaRN and native context

YaRN in vLLM is static: it applies the same scaling to every request, short or long. Qwen's model card notes that this can lower quality on shorter texts and advises enabling YaRN only when long contexts are needed. ReVolta's quality measurements compare against a BF16 reference that also uses YaRN, so they do not show this effect. Release acceptance runs with the 512K views.

If your requests stay within 262,144 tokens, do not make YaRN views: use `--max-model-len 262144` and serve the checkpoint directory itself (the materialized directory for Standard NVFP4 and FP4-Local). For the MTP draft, use the AWQ checkpoint's own `mtp-fp8/`, the scale pack's `mtp-fp8/` for Standard NVFP4, or FP4-Local's built-in MTP layer with no draft `model` field.

## System memory and storage

**128 GiB of RAM is recommended** for the default 48 GiB CPU KV pool. The AWQ PLE table uses about 47.7 GiB of pinned host memory even with KV offload disabled.

Automatic FP8 PLE placement pins the whole table in host memory when the disk cascade is inactive. Startup reports an error if available host memory cannot hold the table across local ranks plus the host reserve. Free host memory, or set `VLLM_QWEN4EXP_PLE_HOST_GIB` to a smaller per-rank cap to keep the remaining rows on the GPU. FP4-Local keeps its full NVFP4 PLE table in host memory, about 26.8 GiB across four ranks.

The startup host memory check (`VLLM_HOST_MEMORY_PREFLIGHT`) reads the limits it can see from inside the serving process: the container's cgroup memory limit, the memory of the NUMA nodes the process may use, and `/proc/meminfo` when LXCFS shows a limit there. **When Docker runs inside an LXC container or a VM, give the Docker container a `--memory` limit no larger than the outer limit.** The outer LXC or VM limit is outside the Docker container's view, so without `--memory` the check can accept a CPU KV pool or PLE table that the outer limit then cannot hold. For a hidden outer limit, set `VLLM_HOST_MEMORY_LIMIT_GIB` to the total memory this container may use, in GiB. Preflight subtracts the container's cgroup usage, excluding active and inactive file cache when reported. If preflight cannot read the cgroup's `memory.current` counter, set `VLLM_HOST_MEMORY_LIMIT_GIB` to the remaining allowance in GiB instead. Parent limits still apply independently. This setting does not enforce a runtime memory limit.

| Container memory limit | KV offload | Result | Release |
| --- | --- | --- | --- |
| 128 GiB | Off, or 48 GiB CPU pool | Full acceptance passed | 0.1.0 |
| 80 GiB | Off | Memory stress passed; full acceptance not run | 0.1.0 |
| 64 GiB | Off | Out of memory during startup | 0.1.0 |

With the default pinned PLE table, 80 GiB is the smallest tested limit that passed memory stress, with KV offload off and without full acceptance. With less than 128 GiB, reduce or disable the CPU KV pool. For smaller hosts, the experimental option that keeps the whole PLE table on disk is described in [Whole PLE table on disk](known-limits.md#whole-ple-table-on-disk-experimental).

Image and video preprocessing also uses host memory, in the API server process. In a 0.1.1 test, 8 concurrent requests with 8 different 2048-pixel images each used about 33 GB at peak. With a 32 GiB CPU KV pool on a 125 GiB host, the kernel then killed a worker. The same burst passed with a 16 GiB pool. If you expect bursts of large images or videos, use a smaller CPU KV pool or limit the image size and the number of concurrent requests.

The AWQ checkpoint is 137 GB at the pinned revision:

| Part | Format | Size | Where it runs |
| --- | --- | ---: | --- |
| Routed experts | 4-bit AWQ, group size 32 | 74.9 GB | GPU |
| PLE n-gram tables | FP8 E4M3 | 51.3 GB | Pinned host memory |
| Other weights (attention, embeddings, `lm_head`, vision tower, shared experts) | 16-bit | 10.9 GB | GPU |
| Optional MTP draft (`mtp-fp8/`) | FP8 | 5.3 GB | GPU |

Allow extra disk space for compilation caches and the optional disk KV tier. Structured long-context Host KV settings (`kernel_config.long_context_kv.*`) are in [KV offload](kv-offload.md).

<a id="promoted-research-switches"></a><a id="pregraph-preparation-research-switches"></a><a id="host-decode-fast-path"></a><a id="dflash2-and-dflash-draft-settings"></a><a id="optional-mtp-draft-vocabulary-in-model-runner-v2"></a><a id="optional-mtp-draft-vocabulary-experimental"></a><a id="deprecated-removed-in-020rc6"></a>

<!-- BEGIN GENERATED: tools/gen_env_docs.py -->
<!-- Edit tools/env_docs_notes.py, then run python tools/gen_env_docs.py -->

## Environment variable reference

Every variable below is read once per process (deployment scope). Columns: type and default as registered in `vllm/envs.py`; *Since* is the first release with the variable (1Cat = inherited from 1Cat-vLLM); *Category* is configuration, tuning or experimental. Developer variables are listed by name at the end.

### Kernel and path switches

| Name | Type | Default | Range | Category | Since | Effect and trade-off |
|---|---|---|---|---|---|---|
| `VLLM_DFLASH_COMPACT_AUX_HIDDEN` | bool | `True` | 0, 1 | configuration | 1Cat | Builds the DFlash and DFlash2 draft inputs from the target's hidden states without an extra full-precision copy. Leave on. |
| `VLLM_SM70_CHECKPOINT_CACHE_DROP` | bool | `True` | 0, 1 | configuration | 0.2.0 | At startup, after every rank has loaded the model, drops the checkpoint files from the page cache before the host KV pools are allocated. Files still mapped and the PLE disk modes are skipped. Set 0 if other processes read the same checkpoint and need it cached. |
| `VLLM_SM70_GDN_CPU_SPEC_QSL` | bool | `False` | 0, 1 | tuning | 0.2.0 | Set 1 to remove two host synchronizations per step in batches that mix prefill and speculative decoding; output is unchanged. |
| `VLLM_SM70_GDN_NATIVE_PREFILL` | bool | `True` | 0, 1 | tuning | 0.2.0 | Runs eligible GDN prefill chunks with the native SM70 kernel (Model Runner V2). It can change floating-point rounding. Set 0 to use the TileLang kernel. |
| `VLLM_SM70_HOST_DECODE_FAST` | bool | `True` | 0, 1 | tuning | 0.2.0 | Host KV only: fused decode kernels for the history in host memory. Set 0 to use the original kernels. |
| `VLLM_SM70_MTP_KV_ONLY_PREFILL` | bool | `True` | 0, 1 | tuning | 0.2.0 | Lets the MTP draft skip work during chunked prefill; see [MTP settings](speculative-decoding.md#mtp-settings-you-can-change). It can change floating-point rounding. Set 0 for full draft prefill. |
| `VLLM_SM70_NVFP4_RAW_GROUPED_M48_V154` | bool | `True` | 0, 1 | tuning | 0.2.0 | NVFP4 MoE decode kernel for 41–64 rows, on by default from 0.2.1. Applies only with raw grouped decode, Model Runner V2 and equal gate/up global scales; other deployments are unchanged. Set 0 to use the ordinary route. |
| `VLLM_SM70_QSA_LOCAL_INPUTS_FUSED` | bool | `True` | 0, 1 | tuning | 0.2.0 | One fused kernel for the index metadata of the DCP-sharded QSA scorer. Set 0 to use the reference implementation. |
| `VLLM_SM70_QSA_SHORT_APPEND` | bool | `True` | 0, 1 | tuning | 0.2.0 | Lets short prompt continuations on a long cached context use the faster cuBLAS QSA scorer. Near-tied block selection can differ from the paged scorer. Set 0 to keep the paged scorer. |

### Deployment settings

| Name | Type | Default | Range | Category | Since | Effect and trade-off |
|---|---|---|---|---|---|---|
| `VLLM_1CAT_ADAPTIVE_MTP` | str | `off` | off/0/false/no, on/1/true/yes, auto | experimental | 0.2.0 | Adapts the draft width of a single decoding request to its recent acceptance. Needs a draft-width schedule and synchronous scheduling; `auto` acts only on SM70 with at least 5 draft tokens. See [Adaptive MTP depth](dynamic-speculative-decoding.md#adaptive-mtp-depth). |
| `VLLM_HOST_MEMORY_LIMIT_GIB` | float \| None | `None` | non-negative GiB or unset | configuration | 0.3.1 | Caps the host memory budget for the service cgroup. Preflight subtracts visible usage and still honors tighter limits. |
| `VLLM_HOST_MEMORY_PREFLIGHT` | str | `'error'` | error, warn, off | configuration | 0.2.2 | Checks the CPU KV pool, explicit PLE host budget, and reserves before workers start. `error` stops startup on shortage, `warn` logs it, and `off` skips the combined check. The separate automatic full-table PLE check still applies. |
| `VLLM_HOST_MEMORY_WORKER_RESERVE_GIB` | float | `0.0` | non-negative GiB per local worker | configuration | 0.2.2 | Adds host-memory headroom for each local worker's runtime growth in the combined startup check. The default 0 adds no reserve. |
| `VLLM_PLE_OFFLOAD_READY_TIMEOUT` | float | `600.0` | seconds | configuration | 1Cat | How long startup waits for the PLE offload worker. Raise it on slow storage; the reference deployment uses 1200. |
| `VLLM_QWEN4EXP_PLE_HOST_GIB` | float \| None | `None` | GiB per TP rank; unset = automatic | configuration | 1Cat | Per-rank cap on pinned host memory for the FP8 PLE table. Unset pins the whole table; with a cap, the remaining rows stay on the GPU. |
| `VLLM_QWEN4EXP_PLE_HOST_RESERVE_GIB` | float \| None | `None` | non-negative GiB or unset | configuration | 1Cat | Host memory that PLE placement keeps free. Unset reserves the smaller of a quarter of the host limit and 8 GiB. |
| `VLLM_QWEN_REASONING_EOS_MASK` | bool | `True` | 0, 1 | configuration | 0.2.0 | Keeps a request from ending its turn while it is still inside its reasoning block; on by default since 0.2.1, set 0 to disable. See [the reasoning end-of-turn mask](#chat-control-tokens-and-the-reasoning-end-of-turn-mask). |
| `VLLM_SM70_AWQ_MOE_INT4_ZERO` | bool | `False` | 0, 1 | experimental | 0.1.0 | Stores AWQ zero points as 4-bit values: less GPU memory, same results. Under `vllm serve` the profile sets 1 for AWQ g32 checkpoints with compact metadata. |
| `VLLM_SM70_FLASH_ATTN_V100` | bool | `True` | 0, 1 | configuration | 1Cat | The V100 FlashAttention path; set in the image. Set 0 only to diagnose backend selection; use `--attention-backend` to choose a backend. |
| `VLLM_SM70_FLASH_V100_0DOT3_COMPILE_GRAPH` | bool | `False` | 0, 1 | configuration | 1Cat | Set to 1 in the image: torch.compile with FULL_AND_PIECEWISE CUDA graphs and small decode capture sizes. Leave as is. |
| `VLLM_SM70_HOST_KV_STATIC_HOT_POOL` | bool | `False` | 0, 1 | configuration | 0.2.0 | Host KV only: 1 restores the separate static hot-page pool; the default lets hot pages share GPU memory with unused index pages. |
| `VLLM_SM70_IDLE_CLOCK_SECONDS` | int | `0` | non-negative integer seconds | configuration | 0.2.0 | Locks exclusively assigned V100 GPUs at 405 MHz after this many idle seconds; 0 disables it. Needs root: CAP_SYS_ADMIN alone is not enough, a non-root service holding it still got Insufficient Permissions from NVML. Otherwise the call is refused, logged once, and serving continues without idle clocks ([#334](https://github.com/Leonccaa/ReVolta/issues/334)). Needs one engine with TP1 or TP4 on one host. After an abnormal exit, reset the GPU clocks before reusing the GPUs. |
| `VLLM_SM70_MTP_PLE_CONV` | bool | `True` | 0, 1 | configuration | 1Cat | Fused PLE state update for MTP and DFlash2 batches. Set 0 only to diagnose a suspected kernel problem. |
| `VLLM_SM70_PLE_GATE_NORM` | bool | `False` | 0, 1 | experimental | 0.2.0 | Opt-in fusion of the PLE gate and norm in decode graphs. It can change FP16 rounding. |
| `VLLM_WORKER_MALLOC_MMAP_THRESHOLD` | int | `0` | bytes, up to 2147483647; 0 = glibc default | configuration | 0.3.0 | Host allocations of at least this size in a multiprocessing GPU worker get their own mapping, returned to the system when freed; each such allocation pays its page faults again. Over 40 turns of a 300-image dialogue (Qwen3.8 Flash-Next, TP4) the TP rank 0 worker's RSS grew by 477 MiB at 1 MiB against 1,513 MiB with glibc's default. The Qwen QSA profiles set 1 MiB; set 0 for glibc's behaviour. |

### Values applied by the ReVolta profile

The ReVolta profiles (`vllm/revolta_profiles/`) set these on SM70 + TP4 + FP16 + QSA models when they are unset; explicit values win. The profile column shows the value it applies (AWQ-only and NVFP4-only entries apply to that checkpoint family only).

| Name | Type | Default | Profile | Range | Category | Since | Effect and trade-off |
|---|---|---|---|---|---|---|---|
| `VLLM_1CAT_DISABLE_SM70_MTP_DEFAULTS` | bool | `False` | `1` | 0, 1 | configuration | 1Cat | Turns off the inherited 1Cat MTP launch defaults; the ReVolta profile supplies its own. |
| `VLLM_EARLY_MODEL_INPUTS` | bool | `False` | `1` | 0, 1 | experimental | 0.1.0 | Prepares model inputs earlier in CUDA graph steps, overlapping host work. |
| `VLLM_PLE_ASYNC_REQUEST_INDICES` | bool | `False` | `1` | 0, 1 | experimental | 0.1.0 | Removes a host wait per step for the PLE inputs. |
| `VLLM_QWEN3NEXT_ENABLE_SHARED_MOE_OVERLAP` | bool | `False` | `0`, `1` (AWQ+DFlash2) | 0, 1 | configuration | 1Cat | Runs shared and routed experts on separate CUDA streams. The profile sets 1 for AWQ g32 with DFlash2 when expert parallelism and dual-batch overlap are off. |
| `VLLM_SM70_AWQ_QWEN38_GROUPED_QPN` | bool | `False` | `1` (AWQ) | 0, 1 | experimental | 0.1.0 | Grouped AWQ MoE decode kernel for small batches: each active expert is read once per step. |
| `VLLM_SM70_AWQ_QWEN38_GROUPED_QPN_MAX_TOKENS` | int | `20` | `40` (AWQ), `48` (AWQ MTP4 wide verifier) | 2..48 | tuning | 0.1.0 | Largest batch, in rows, for the grouped AWQ MoE kernel; larger batches use TurboMind. DFlash2 uses its own row cap. |
| `VLLM_SM70_AWQ_QWEN38_GROUPED_QPN_PACK_ROWS` | int | `0` | `24` (AWQ) | 0 or 8..48 step 8 | tuning | 0.1.0 | Tuning of the grouped AWQ kernel (rows per expert pack). Keep the profile value. |
| `VLLM_SM70_AWQ_QWEN38_GROUPED_QPN_SPLIT` | int | `16` | `8` (AWQ) | 4, 8, 16 | tuning | 0.1.0 | Tuning of the grouped AWQ kernel (warps per expert). Keep the profile value. |
| `VLLM_SM70_AWQ_QWEN38_QPN_M1` | bool | `True` | `1` (AWQ) | 0, 1 | configuration | 1Cat | Single-request AWQ MoE kernel. Set 0 for the older route. |
| `VLLM_SM70_AWQ_TUNE_SMALL_SHAPES` | bool | `False` | `1` (AWQ) | 0, 1 | configuration | 1Cat | Tunes small AWQ batch shapes at startup: longer warm-up, faster small batches. |
| `VLLM_SM70_CAR_VMM_SAFE` | bool | `False` | `1` (P2P/NVLink) | 0, 1 | experimental | 0.1.0 | Lets custom all-reduce CUDA graphs work with expandable segments (P2P or NVLink only). |
| `VLLM_SM70_DFLASH2_FUSED_QKV_PACK` | bool | `False` | `1` (DFlash2, vllm serve) | 0, 1 | configuration | 1Cat | One kernel for the Q/K/V packing of the DFlash2 verifier. |
| `VLLM_SM70_DFLASH2_TAIL_CUDAGRAPHS` | bool | `True` | `0` (DFlash2) | 0, 1 | configuration | 1Cat | Single-request DFlash2 verifier tail graphs. The profile sets 0 for DFlash2 so that their memory goes to the KV cache; with 1, also raise `VLLM_V2_CUDAGRAPH_MEM_MIB`. |
| `VLLM_SM70_GDN_SKINNY_MPLAN` | bool | `False` | `1` (vllm serve) | 0, 1 | tuning | 0.2.0 | Faster GDN projection plans for some batch sizes; needs `VLLM_SM70_QWEN38_GDN_NO_PACK`. |
| `VLLM_SM70_GREEDY_VERIFY` | bool | `False` | `1` | 0, 1 | experimental | 0.1.0 | Faster MTP verification when every request in the batch is greedy. |
| `VLLM_SM70_MOE_GEMM_LAUNCHES` | str \| None | `None` | - | `;`-separated `desc\|cta_m x cta_n x cta_k:splits:swizzle:mgroup` entries | tuning | 0.2.2 | Fixes the TurboMind launch of the listed grouped (MoE) GEMM descriptors instead of measuring them at startup; dense GEMMs keep their own selection. An explicit value replaces the whole table, so copy the entries you want to keep. Set `TM_GEMM_TRACE=1` to see each descriptor string and the chosen launch. The fused Qwen4 FP8 MoE W13 decode goes through TurboMind up to 16 rows and launches 17 to 64 rows directly; its indexed prefill uses a usable entry when it is dispatched with more than one group. |
| `VLLM_SM70_MTP_GDN_NATIVE_VERIFY` | bool | `False` | `1` (AWQ MTP4 wide verifier), `1` (Qwen4-35B-A3B with MTP or DFlash2) | 0, 1 | configuration | 0.2.0 | Native GDN verification for the [AWQ MTP4 wide verifier](#awq-mtp4-wide-verifier). Set 0 to disable. |
| `VLLM_SM70_MTP_Q8_PREFILL_MMQ` | bool | `False` | `1` (NVFP4) | 0, 1 | configuration | 0.2.0 | Grouped kernel for large MTP draft prefill batches (above 64 rows). It uses more temporary GPU memory and can change rounding. Set 0 for the smaller per-row kernel. |
| `VLLM_SM70_NVFP4_MOE_GROUPED_DECODE` | bool | `False` | `0` (NVFP4) | 0, 1 | experimental | 1Cat | Alternative NVFP4 MoE decode kernel; needs `VLLM_SM70_NVFP4_QWEN38_MOE_RAW_SCALE=0`. The profile keeps it off because its quality is not validated. |
| `VLLM_SM70_NVFP4_MOE_GROUPED_PREFILL` | bool | `True` | `1` (NVFP4) | 0, 1 | configuration | 1Cat | One grouped call for all routed experts in NVFP4 prefill. |
| `VLLM_SM70_NVFP4_QWEN38_MOE_QPN_DYNAMIC_DECODE` | bool | `False` | `1` (NVFP4) | 0, 1 | experimental | 1Cat | NVFP4 MoE decode kernel for 2–16 rows. |
| `VLLM_SM70_NVFP4_QWEN38_MOE_RAW_GROUPED_DECODE` | bool | `False` | `1` (NVFP4) | 0, 1 | experimental | 0.1.0 | Grouped NVFP4 MoE decode for 2–40 rows; needs raw scales (`VLLM_SM70_NVFP4_QWEN38_MOE_RAW_SCALE=1`). |
| `VLLM_SM70_NVFP4_QWEN38_MOE_RAW_SCALE` | bool | `False` | `1` (NVFP4) | 0, 1 | experimental | 1Cat | Keeps NVFP4 block scales in their compact E4M3 form instead of a second FP16 copy, which saves GPU memory. Set 0 for FP16 scales, for example to use dual-batch overlap or microbatching, which raw scales do not support. |
| `VLLM_SM70_NVFP4_TUNE_SMALL_SHAPES` | bool | `True` | `1` (NVFP4) | 0, 1 | configuration | 1Cat | Tunes small NVFP4 shapes at startup. |
| `VLLM_SM70_NVFP4_TURBOMIND` | bool | `True` | `1` (NVFP4) | 0, 1 | configuration | 1Cat | TurboMind kernels for NVFP4 and MXFP4 dense layers. Set 0 only to diagnose. |
| `VLLM_SM70_PLE_INPUT_PREPARE` | bool | `False` | `1` | 0, 1 | experimental | 0.1.0 | Fused PLE input preparation for up to 4 requests. |
| `VLLM_SM70_PLE_NGRAM_BATCH` | bool | `False` | `1` | 0, 1 | experimental | 0.1.0 | Fused PLE n-gram preprocessing for 2–32 rows. |
| `VLLM_SM70_PLE_PREFILL_CONV_CHUNK` | bool | `False` | `1` | 0, 1 | experimental | 0.1.0 | Bounds the PLE prefill buffers when several prefills share a step; needed at `--max-num-seqs 8`. |
| `VLLM_SM70_QSA_COMPACT_TOPK` | bool | `False` | `1` | 0, 1 | experimental | 0.1.0 | Faster QSA block selection for up to 32 rows at long contexts; it selects the same blocks. |
| `VLLM_SM70_QSA_GROUPED_LPT` | bool | `False` | `1` (vllm serve) | 0, 1 | tuning | 0.2.0 | Starts the longest QSA work first, which shortens uneven decode batches. |
| `VLLM_SM70_QSA_REQUEST_SEGMENTS` | bool | `False` | `1` | 0, 1 | experimental | 0.2.0 | Reads the QSA keys once per request in multi-request decode. |
| `VLLM_SM70_QSA_SHARED_KEY` | bool | `False` | `1` | 0, 1 | experimental | 0.1.0 | Faster QSA indexer for the 2–8 verification queries of one request. |
| `VLLM_SM70_QWEN38_GDN_NO_PACK` | bool | `False` | `1`, `0` (Qwen4-35B-A3B with MTP or DFlash2) | 0, 1 | experimental | 0.1.0 | Skips a packed copy of the GDN weights (about 0.7 GiB per GPU), which frees memory for the KV cache. |
| `VLLM_SM70_QWEN38_HYBRID_PLE` | bool | `False` | `0` | 0, 1 | configuration | 1Cat | Per-rank pinned PLE shards for decode. The profile sets 0 (one shared PLE placement). |
| `VLLM_SM70_QWEN38_NATIVE_ROUTER_TOPK` | bool | `False` | `1` (AWQ MTP4 wide verifier) | 0, 1 | experimental | 0.1.0 | Native MoE router for 17–64 rows in the [AWQ MTP4 wide verifier](#awq-mtp4-wide-verifier). Set 0 to disable. |
| `VLLM_SM70_QWEN38_WIDE_M` | bool | `False` | `1` | 0, 1 | experimental | 0.1.0 | Extends the fast Qwen3.8 decode and verify kernels from 4 to 8 requests. |
| `VLLM_SM70_SKIP_REJECTED_BATCH_PACKS` | bool | `False` | `1` | 0, 1 | experimental | 0.1.0 | Skips weight packs that are never used, about 199 MiB per GPU. |
| `VLLM_USE_AOT_COMPILE` | bool | `False` | `0` | 0, 1 | configuration | 1Cat | Ahead-of-time compile reuse. The profile sets 0. |
| `VLLM_V2_CUDAGRAPH_MEM_MIB` | float | `0.0` | `700` (AWQ), `700` (NVFP4), `1200` (DFlash2), `1000` (AWQ+DFlash2, planar KV), `1150` (AWQ+DFlash2, planar KV, positive mixed-prefill target), `1024` (NVFP4/FP8+DFlash2, planar KV), `600` (fixed MTP, planar KV), `705` (dynamic MTP, planar KV), `800` (dynamic MTP with 5+ drafts, planar KV) | MiB | configuration | 1Cat | CUDA graph memory reserved per GPU before the KV cache is sized. The profile picks the value by method, checkpoint and KV format; see [CUDA graph reserve](#cuda-graph-reserve). Raise it if the startup log warns that the graphs took more than the reserve. |

### Experimental switches (off by default)

| Name | Type | Default | Range | Category | Since | Effect and trade-off |
|---|---|---|---|---|---|---|
| `VLLM_SM70_HMX8_CE_ALLREDUCE` | bool | `False` | 0, 1 | experimental | 0.3.1 | Sends eager FP16 all-reduce payloads between PCIe V100s (TP2, TP4) as 8-bit block-scaled packets: about 1.94x fewer bytes on the link, with quantization noise in the result. Routing is decided per eager payload, not per phase: with `--enforce-eager` and a low `VLLM_SM70_HMX8_CE_MIN_BYTES`, decode payloads are compressed too, and decode rows of a mixed batch are quantized with their chunk. Uses about 29 MiB per GPU, plus 8 MiB on TP4. |
| `VLLM_SM70_HMX8_CE_MIN_BYTES` | int | `524288` | integer bytes | experimental | 0.3.1 | Smallest FP16 payload routed to SM70 H-MX8-CE; smaller payloads keep the custom push all-reduce or NCCL. The crossover depends on the PCIe link width of the host. |
| `VLLM_SM70_MTP_DRAFT_SINGLE_GRAPH` | bool | `False` | 0, 1 | experimental | 0.2.2 | Replays all MTP draft decode steps of a full-width round (three or more drafts) as one CUDA graph. Adds one graph per draft decode size to the pool. |
| `VLLM_SM70_NVFP4_RAW_GROUPED_NARROW_V154` | bool | `False` | 0, 1 | experimental | 0.2.0 | Opt-in NVFP4 MoE decode kernel for 3–5 rows. Needs raw grouped decode, Model Runner V2 and equal gate/up global scales. |

### Anonymous usage statistics

| Name | Type | Default | Range | Category | Since | Effect and trade-off |
|---|---|---|---|---|---|---|
| `VLLM_DO_NOT_TRACK` | bool | `False` | 0, 1 | configuration | 1Cat | Honours the cross-project Do Not Track convention (DO_NOT_TRACK counts too): 1 turns the usage report off. |
| `VLLM_NO_USAGE_STATS` | bool | `False` | 0, 1 | configuration | 1Cat | Upstream opt-out, honoured as-is: 1 turns the usage report off. The Do Not Track variables and the do_not_track file have the same effect. |
| `VLLM_USAGE_SOURCE` | str | `'production'` | short label | configuration | 1Cat | Deployment label sent as `source` (`production` by default). A value with `/`, `\`, `:`, a space or more than 64 characters is sent as `custom`. Do not put identifying text in it. |
| `VLLM_USAGE_STATS_SERVER` | str | `'https://usage.19b.net/api/'` | URL, empty to disable sending | configuration | 1Cat | Where the report goes. ReVolta defaults to its own collector; an empty string keeps the local log file but sends nothing. |

### DFlash2 legacy lookup

The legacy `ngram_assist` lookup for DFlash2 (off by default). These variables still work, with no removal release set, and setting any of them turns off the profile's default native lookup. New setups use `dflash2_lookup`; see [Native history lookup](dflash2.md#native-history-lookup).

| Name | Default | Effect |
|---|---|---|
| `VLLM_DFLASH2_LOOKUP_ADAPTIVE` | `True` | Adaptive q8/q16 lookup width. |
| `VLLM_DFLASH2_LOOKUP_AGREE` | `0` | Leading tokens the lookup and the draft must agree on (0 = none). |
| `VLLM_DFLASH2_LOOKUP_CHEAP_CONTEXT` | `0` | Context length below which lookup is always tried (0 = off). |
| `VLLM_DFLASH2_LOOKUP_ENTRY_STREAK` | `2` | Consecutive hits before lookup mode starts. |
| `VLLM_DFLASH2_LOOKUP_LONG_MIN` | `6` | Minimum length of a long match. |
| `VLLM_DFLASH2_LOOKUP_NMIN_TAIL` | `4` | Smallest n-gram accepted for the lookup tail. |
| `VLLM_DFLASH2_LOOKUP_NSTRONG` | `6` | n-gram length that counts as a strong prompt match. |
| `VLLM_DFLASH2_LOOKUP_SEARCH` | `1073741824` | Context searched for matches (default unbounded). |
| `VLLM_DFLASH2_LOOKUP_STICKY` | `3` | Steps lookup mode stays on after a hit. |

### Developer diagnostics

These variables log, dump or switch internal paths for development. Leave them unset when serving.

- `VLLM_DFLASH_DEBUG_CONTEXT_KV`, `VLLM_DFLASH_DEBUG_PROPOSAL_STAGES`, `VLLM_DFLASH_DEBUG_STATE_TABLE`, `VLLM_DFLASH_DEBUG_TARGET_LAYER_TRACE`, `VLLM_DFLASH_DEBUG_TARGET_LOGITS`, `VLLM_DFLASH_DEBUG_TARGET_TRACE_MIN_POSITION`, `VLLM_DFLASH_DEBUG_TENSOR_DUMP_DIR`, `VLLM_DFLASH_DEBUG_TENSOR_DUMP_LIMIT`: DFlash debug logs, traces and tensor dumps
- `VLLM_DFLASH_DEBUG_CORRUPTION`, `VLLM_DFLASH_DISABLE_AUX_OUTPUTS`, `VLLM_DFLASH_DUMP_DRAFT_LOGITS`, `VLLM_DFLASH_DUMP_FIRST_PASS`: DFlash diagnostics for Model Runner V1 only; no effect on Qwen3.8 Flash-Next, which runs Model Runner V2
- `VLLM_DFLASH_PROFILE`, `VLLM_DFLASH_PROFILE_LOG_INTERVAL`: DFlash and DFlash2 proposal timing log and its interval
- `VLLM_SM70_GDN_CPU_SPEC_QSL_CHECK_FILE`: validation file for `VLLM_SM70_GDN_CPU_SPEC_QSL`; do not set it for timing runs
- `VLLM_SM70_HOST_KV_COMPARE_REPLICAS`: Set 1 to log mismatches between encoded K/V and scale rows from same-head DCP1 Host KV replicas. Works with either host layout. The readback adds latency.
- `VLLM_SM70_HOST_KV_HOT_MODE`: `lend` or `shared`: overrides `kernel_config.long_context_kv.host_hot_mode`, the prefill lane's hot map with the shared GPU region.
- `VLLM_SM70_HOST_KV_SHARED_CHECK`: Set 1 with `host_hot_mode=shared` to check the shared hot map's invariants at every main step head and log violations (the lane side is not checked). Adds one synchronization per step.
- `VLLM_SM70_MTP_DYNAMIC_DRAFT_VOCAB_FULL_REFRESH_INTERVAL`, `VLLM_SM70_MTP_DYNAMIC_DRAFT_VOCAB_FUSED_PROPOSAL`, `VLLM_SM70_MTP_DYNAMIC_DRAFT_VOCAB_GPU_LRU`, `VLLM_SM70_MTP_DYNAMIC_DRAFT_VOCAB_PREFILL_TOPK`: Model Runner V1 only; setting one with Model Runner V2 is an error
- `VLLM_SM70_MTP_DYNAMIC_DRAFT_VOCAB_TAIL_SIZE`, `VLLM_SM70_MTP_STATIC_DRAFT_VOCAB_RANKING`, `VLLM_SM70_MTP_STATIC_DRAFT_VOCAB_SIZE`: experimental MTP draft vocabulary shortlist, outside release acceptance; it needs a ranking file that ReVolta does not provide
- `VLLM_SM70_QWEN_GDN_DISABLE_FULL_FORWARD`, `VLLM_SM70_QWEN_GDN_FULL_FORWARD`, `VLLM_SM70_QWEN_GDN_SPEC_CORE_OP`: GDN compile-boundary diagnostics; the image sets 0

### speculative_config.sm70_dflash2 keys

Pass these inside `--speculative-config '{..., "sm70_dflash2": {...}}'` (see [DFlash2](dflash2.md)). `None` (unset) takes the built-in default when the DFlash2 verifier qualifies (Flash-Next on SM70 under the ReVolta serving profile), otherwise the value of the matching legacy `VLLM_SM70_DFLASH2_*` environment variable; shape, dtype and native checks still decide each dispatch.

| Key | Type | Default | Effect and trade-off |
|---|---|---|---|
| `context_kv_graph` | bool \| None | `None` | Capture the drafter's context-KV writes in CUDA graphs per token count instead of running them eagerly. |
| `context_pipeline` | bool \| None | `None` | Pipeline the drafter context-KV refresh with the verifier; accepted slots are refreshed before each replay. |
| `fused_gdn_metadata` | bool \| None | `None` | Build the GDN verify metadata with one fused launch. |
| `fused_smallq_metadata` | bool \| None | `None` | Fused Flash-V100 metadata for small-query verify batches. |
| `grouped_smallq_metadata` | bool \| None | `None` | Grouped small-query Flash-V100 metadata across requests. |
| `sparse_target_rejection` | bool \| None | `None` | Avoid gathering full-vocabulary target logits for eligible sampled DFlash2 rounds. On by default for the qualifying Flash-Next serving profile with a DFlash2 selector (AWQ and NVFP4). Greedy and unsupported sampling stay dense. Set false to use dense verification for all requests; the legacy VLLM_SM70_DFLASH2_SPARSE_TARGET_REJECTION alias is used only when the config value is unset. |
| `spec_state_replay` | bool \| None | `None` | Replay the accepted prefix to rebuild recurrent state instead of storing every speculative state: more GPU KV capacity at a small per-step cost. The serving profile turns it on for DFlash2 unless fused_gdn_verify is set explicitly; Host KV mode also turns it on. Explicit false disables replay. See [State replay](dflash2.md#state-replay). |
| `verify_fastpath` | bool \| None | `None` | Fast metadata path for verify steps in the hybrid (GDN + attention) model state. |

<!-- END GENERATED: tools/gen_env_docs.py -->

## Removed in 0.3.0

These variables are no longer read. Remove them from the startup environment: a removed `VLLM_*` variable is reported as unknown at startup (an error with `--fail-on-environ-validation`) and still changes the compile cache key. A removed `REVOLTA_*` name is ignored without a message, and the switches it named are on by default under `vllm serve`: if you set one to `0` to turn a switch off, set the new name to `0` instead.

| Removed | Use instead |
| --- | --- |
| `REVOLTA_QSA_GROUPED_LPT` | `VLLM_SM70_QSA_GROUPED_LPT` |
| `REVOLTA_RESEARCH_CHECKPOINT_CACHE_DROP` | `VLLM_SM70_CHECKPOINT_CACHE_DROP` |
| `REVOLTA_RESEARCH_HOST_DECODE_FAST` | `VLLM_SM70_HOST_DECODE_FAST` |
| `REVOLTA_RESEARCH_QSA_LOCAL_INPUTS_FUSED` | `VLLM_SM70_QSA_LOCAL_INPUTS_FUSED` |
| `REVOLTA_SKINNY_MPLAN` | `VLLM_SM70_GDN_SKINNY_MPLAN` |
| `VLLM_DFLASH_DDTREE_*` (39 variables), `VLLM_DFLASH_DEBUG_COORD_TRACE`, `VLLM_DFLASH_DEBUG_PP_AUX_DUMP_LIMIT` | None |

## See also

- [Reference launch tutorial](getting-started.md)
- [Checkpoints, KV scales and MTP drafts](checkpoints.md)
- [DFlash2 speculative decoding](dflash2.md)
- [Dynamic speculative decoding](dynamic-speculative-decoding.md)
- [KV offload modes](kv-offload.md)
- [Support and known limits](known-limits.md)
