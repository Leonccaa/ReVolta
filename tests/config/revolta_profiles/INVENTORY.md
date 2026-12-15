# ReVolta model default inventory

Source baseline `3ad0729cd8`. QFN denotes Qwen3.8 Flash-Next
(`Qwen4ExpForCausalLM` and `Qwen4ExpForConditionalGeneration`).
Qwen4-35B denotes Qwen4-35B-A3B (`Qwen4MoeForConditionalGeneration`).
Hy4 denotes Hy4-flash (`HYV4FlashForCausalLM` and
`HYV4FlashVLForConditionalGeneration`). “Qwen” below means QFN and Qwen4-35B.
The scope is their generation paths and the adjacent SM70 defaults that
affect those paths.

## Admission, order and precedence

- The common gate is all visible devices SM70, TP4, FP16 activation dtype
  and sparse-selector metadata. Qwen needs positive indexer dimensions,
  budget and compression ratio and an attention layer. Hy4 uses
  `hy_v4_flash` text metadata, positive `index_n_heads`, `index_head_dim`
  and `index_topk`, and an indexed or DeepSeek sparse-attention layer.
  [Profile admission](../../../vllm/revolta_profile.py#L296)
- Qwen4-35B is recognized by hidden size 2048, 16 key heads, 32 value
  heads and 128-wide GDN key and value heads. The AWQ QPN gate instead
  requires TP4, hidden size 2560, intermediate size 640, 512 experts,
  top-10 routing and 4-bit group-32 metadata. NVFP4 means
  `modelopt_fp4` or `modelopt_mixed` with NVFP4 or W4A16_NVFP4 metadata.
  [Qwen4-35B and NVFP4 gates](../../../vllm/revolta_profile.py#L497)
  [AWQ gate](../../../vllm/revolta_profile.py#L331)
- The engine call uses the raw speculative method and no resolved KV
  dtype or schedule. The early target VllmConfig call reapplies the
  profile with the resolved method and serving flags. Qwen then calls
  it again with resolved KV, maximum draft count, schedule and mixed
  prefill target. That third call omits the serving flag. Earlier
  serving writes persist unless a later rule writes the same key.
  Derived speculative configs inherit target environment defaults.
  [Engine call](../../../vllm/engine/arg_utils.py#L2162)
  [Early VllmConfig call](../../../vllm/config/vllm.py#L2080)
  [KV refinement](../../../vllm/config/vllm.py#L2184)
- “API” means the OpenAI API usage context, with hybrid generation for
  Qwen or Hy4 admission. “NVLink auto” requires the NVLink mode (detected,
  or declared with `VLLM_SM70_INTERCONNECT=nvlink`) and AWQ, ModelOpt NVFP4
  or Qwen4-35B FP8.
  “Planar” in the graph reserve means the resolved target dtype
  `int8` or `fp8_per_token_head`. K is the maximum configured draft
  count. DFlash2 uses method `dflash`.
  [Serving flags](../../../vllm/engine/arg_utils.py#L2162)
  [NVLink auto gate](../../../vllm/revolta_profile.py#L468)
  [Planar gate](../../../vllm/revolta_profile.py#L151)
- The profile fills unset environment keys and can refine its own values.
  Explicit environment values win. Present promoted research aliases
  suppress the corresponding API defaults. In Hy4, the explicit
  format-specific TurboMind switch suppresses `VLLM_SM70_QUANT_BACKEND`.
  Kernel and speculative settings have separate explicit-field rules.
  `VLLM_REVOLTA_PROFILE_PROVENANCE` records value and source for the
  transported keys. The audit also reads deployment and upstream keys,
  so an audited key alone does not imply a profile write.
  [Environment resolution](../../../vllm/revolta_profile.py#L552)
  [Provenance](../../../vllm/revolta_profile.py#L249)
  [Audit](../../../vllm/revolta_profile.py#L840)

## Environment defaults

The following tables list environment strings. A row with several names
assigns the indicated value to each name. A dash in the evidence column
means the source gives no measured result for that row.

### Engine and early VllmConfig

| Models and condition | Names | Value | Source comment or measurement |
| --- | --- | --- | --- |
| Qwen, common | `VLLM_SM70_QWEN38_WIDE_M`, `VLLM_SM70_PLE_PREFILL_CONV_CHUNK`, `VLLM_SM70_QWEN38_GDN_NO_PACK`, `VLLM_SM70_GREEDY_VERIFY`, `VLLM_SM70_SKIP_REJECTED_BATCH_PACKS`, `VLLM_SM70_QSA_SHARED_KEY`, `VLLM_SM70_QSA_REQUEST_SEGMENTS`, `VLLM_SM70_QSA_COMPACT_TOPK`, `VLLM_SM70_PLE_NGRAM_BATCH`, `VLLM_SM70_PLE_INPUT_PREPARE`, `VLLM_PLE_ASYNC_REQUEST_INDICES`, `VLLM_EARLY_MODEL_INPUTS` | `1` | — |
| Qwen, common | `VLLM_SM70_QWEN38_HYBRID_PLE`, `VLLM_USE_AOT_COMPILE`, `VLLM_QWEN3NEXT_ENABLE_SHARED_MOE_OVERLAP` | `0` | — |
| Qwen, common | `VLLM_1CAT_DISABLE_SM70_MTP_DEFAULTS` | `1` | Suppresses inherited MTP defaulting. Explicit `dflash` still enters the inherited routine. |
| Qwen, common | `VLLM_WORKER_MALLOC_MMAP_THRESHOLD` | `1048576` | Over the 40 turns of a 300-image dialogue (Qwen3.8 Flash-Next, TP4, lane on), the TP rank 0 worker's anonymous RSS grew by 1,513 MiB with glibc's default and by 477 MiB at 1 MiB. Set in the worker process at start. |
| QFN, AWQ QPN geometry | `VLLM_SM70_AWQ_QWEN38_QPN_M1`, `VLLM_SM70_AWQ_QWEN38_GROUPED_QPN`, `VLLM_SM70_AWQ_TUNE_SMALL_SHAPES` | `1` | The native QPN bank was measured for E512, K=2560 and shard N=160. Writing QPN_M1 preserves explicit kernel admission. |
| QFN, AWQ QPN geometry | `VLLM_SM70_AWQ_QWEN38_GROUPED_QPN_MAX_TOKENS`, `VLLM_SM70_AWQ_QWEN38_GROUPED_QPN_SPLIT`, `VLLM_SM70_AWQ_QWEN38_GROUPED_QPN_PACK_ROWS` | `40`, `8`, `24`, respectively | — |
| QFN, AWQ QPN geometry, API and AWQ compact metadata enabled | `VLLM_SM70_AWQ_MOE_INT4_ZERO` | `1` | — |
| QFN, AWQ QPN geometry and DFlash2, EP and DBO off | `VLLM_QWEN3NEXT_ENABLE_SHARED_MOE_OVERLAP` | `1` | Overrides the common value. |
| Qwen, ModelOpt NVFP4 | `VLLM_SM70_MTP_Q8_PREFILL_MMQ`, `VLLM_SM70_NVFP4_QWEN38_MOE_RAW_SCALE`, `VLLM_SM70_NVFP4_QWEN38_MOE_RAW_GROUPED_DECODE`, `VLLM_SM70_NVFP4_QWEN38_MOE_QPN_DYNAMIC_DECODE`, `VLLM_SM70_NVFP4_TURBOMIND`, `VLLM_SM70_NVFP4_MOE_GROUPED_PREFILL`, `VLLM_SM70_NVFP4_TUNE_SMALL_SHAPES` | `1` | — |
| Qwen, ModelOpt NVFP4 | `VLLM_SM70_NVFP4_MOE_GROUPED_DECODE` | `0` | — |
| Qwen, DFlash2 with admitted AWQ QPN, ModelOpt NVFP4 or FP8 | `VLLM_SM70_DFLASH2_TAIL_CUDAGRAPHS` | `0` | Tail graphs cost about 0.3 GiB per GPU on AWQ TP4 with identical greedy tokens and unchanged 256K decode. |
| Qwen, API | `VLLM_SM70_QSA_GROUPED_LPT`, `VLLM_SM70_GDN_SKINNY_MPLAN` | `1` | — |
| Qwen, API and DFlash2 | `VLLM_SM70_DFLASH2_FUSED_QKV_PACK` | `1` | — |
| Qwen4-35B, MTP or DFlash2 | `VLLM_SM70_QWEN38_HC_PREFER_REPLICATED`, `VLLM_SM70_MTP_GDN_NATIVE_VERIFY`, `VLLM_SM70_QWEN4_HC_ALLREDUCE_COMBINE` | `1` | Replicated packs enable fused HC at 2–64 rows for hidden 2048 and cost about 688.5 MiB per target rank. Admitted NVLink HC LL uses shard packs. The FP8 MTP3 native verifier on four PCIe V100s improved single-request decode from 50.8 to 51.9 verify steps/s. The combined routes with NVFP4 and INT8 KV on the same topology improved single-request MTP3 from 17.2 to 10.8 ms/step and DFlash2 K7 from 21.6 to 13.4 ms/step. |
| Qwen4-35B, MTP or DFlash2 | `VLLM_SM70_QWEN38_GDN_NO_PACK` | `0` | Split-K4 saves 6 μs per GDN layer and costs about 364 MiB/rank to pack the weights. |
| Qwen4-35B, MTP | `VLLM_SM70_MTP_STATIC_DRAFT_VOCAB_RANKING`, `VLLM_SM70_MTP_DRAFT_SINGLE_GRAPH` | `qwen4_bpe_special`, `1`, respectively | Vocabulary narrowing affects the drafter only. The target still verifies over its full vocabulary. |
| Qwen4-35B, FP8 with MTP or DFlash2 | `VLLM_SM70_QWEN4_FP8_MOE_FUSED_DECODE`, `VLLM_SM70_FP8_MOE_LEGACY_SINGLE_TOKEN_COMPACT` | `1`, `0`, respectively | The block-level decode route requires a different weight layout from the legacy compact route. |
| Qwen, MTP or DFlash2 and NVLink auto | `VLLM_SM70_NVLINK_HC` | `1` | — |
| Qwen or Hy4, frontend mode other than `no_p2p` | `VLLM_SM70_CAR_VMM_SAFE` | `1` | — |
| Hy4, API | `VLLM_SM70_QUANT_BACKEND`, `OMP_NUM_THREADS`, `TOKENIZERS_PARALLELISM` | `turbomind`, `4`, `false`, respectively | Matches the AWQ and NVFP4 acceptance environment. Without OMP_NUM_THREADS the multiprocessing executor reduces Torch threads to one. |

[Constants and measurement comments](../../../vllm/revolta_profile.py#L27)
[Overlay order](../../../vllm/revolta_profile.py#L552)

### CUDA graph reserve by resolved KV and speculation

All rows write `VLLM_V2_CUDAGRAPH_MEM_MIB`. The base values can be
written in the engine and early VllmConfig calls. Planar refinements occur
in VllmConfig after KV resolution. A missing row leaves the variable
untouched by the profile.

The tiers were measured with graphs that call the custom all-reduce. When the
frontend mode is `no_p2p` no row applies except the Qwen4-35B TP2 row, and the
reserve is the profiled peak: the same Qwen4 FP8 MTP3 graphs took 0.84 GiB/GPU
with NCCL against 0.48 GiB with the custom all-reduce.

| Models and condition | MiB/GPU | Source comment or measurement |
| --- | ---: | --- |
| QFN, AWQ QPN geometry, or Qwen with ModelOpt NVFP4, before refinement | 700 | Measured for AWQ TP4. |
| Qwen, DFlash2 with admitted AWQ QPN, ModelOpt NVFP4 or FP8, before refinement or with scalar KV | 1200 | About 1.1 GiB after disabling the tail graphs. MTP-sized reserve left too little memory for a large mixed step. FP8 reuses the NVFP4 value without FP8-weight measurement. |
| QFN, AWQ QPN DFlash2 with planar KV | 1000 | 0.92 GiB with planar versus 1.13 GiB with scalar E4M3 on TP4. |
| QFN, AWQ QPN DFlash2 with planar KV and positive mixed-prefill latency target | 1150 | 1094, 1094, 1074 and 1094 MiB with the target enabled, versus 800 MiB at target zero for that measurement. The fixed-prefill default uses zero. |
| Qwen, ModelOpt NVFP4 or FP8 DFlash2 with planar KV | 1024 | 0.95 GiB with NVFP4 on TP4. FP8 inherits the NVFP4 tier. |
| Qwen, admitted AWQ QPN or ModelOpt NVFP4 MTP with planar KV and no schedule | 600 | MTP4 measured 0.53 GiB with AWQ and 0.51 GiB with NVFP4. |
| Same MTP with planar KV and a schedule, K < 5 | 705 | Dynamic MTP captured 0.64 GiB/rank with AWQ on TP4. |
| Same MTP with planar KV and a schedule, K >= 5 | 800 | NVFP4 MTP5 DSD captured 0.73 GiB/rank on TP4. The global K sets the widest captured graph. |
| Qwen4-35B, ModelOpt NVFP4 MTP with planar KV on TP2, any frontend mode | 350 for capture sizes up to 16, else 1500 | Two V100s with the INT8 cache captured 0.22-0.23 GiB at four requests on the GPU cache and 0.29 GiB with Host KV (graphs up to 16 tokens); the default sizes took 1.34-1.39 GiB. On NCCL (`--disable-custom-all-reduce`, `no_p2p`) the same 16-token graphs took 0.29 GiB with Host KV, where the profiled peak was 0.10 GiB; larger sizes were not measured on NCCL. |
| Qwen4-35B, ModelOpt NVFP4 MTP with an explicit `float16` KV cache on TP2, any frontend mode | 450 for capture sizes up to 16, 850 up to 32, else 1200 | Two 32 GB V100s on NCCL with the prefill lane off, per rank: graphs up to 16 tokens took 0.29-0.36 GiB at four requests, sizes 4 to 32 took 0.80 GiB at eight requests, and sizes up to 64 tokens took 0.98 GiB at sixteen. 850 is the eight-request measurement rounded up; 450 and 1200 are maintainer values for the other two. Only NCCL was measured. |
| Qwen4-35B, FP8 MTP with planar KV on TP4, frontend mode other than `no_p2p` | 600, 705 or 800, as for the three rows above | FP8 MTP3 with a schedule and the INT8 cache captured 0.48 GiB/rank on four PCIe V100s with the custom all-reduce (graphs up to 64 tokens); without a row the reserve was the 8192-token profile peak, 0.93 GiB. With NCCL (`no_p2p`) the same graphs took 0.84 GiB, so that mode, like FP8 on TP2 (not measured), keeps the profiled peak. |
| Hy4, API, any topology or supported KV | 384 | AWQ and NVFP4 acceptance environment. |

[Reserve measurements](../../../vllm/revolta_profile.py#L113)
[Reserve selection](../../../vllm/revolta_profile.py#L601)

### Late VllmConfig environment defaults

| Models and condition | Names | Value | Source comment or measurement |
| --- | --- | --- | --- |
| QFN, AWQ QPN MTP4, effective GDN replay, sync scheduler, DP1, DCP2, no Host KV, PCIe P2P verifier admission | `VLLM_SM70_MTP_GDN_NATIVE_VERIFY`, `VLLM_SM70_QWEN38_NATIVE_ROUTER_TOPK`, `VLLM_SM70_AWQ_QWEN38_GROUPED_QPN_MAX_TOKENS` | `1`, `1`, `48`, respectively | Dedicated wide verifier. Replaces the earlier QPN cap of 40. |
| Qwen and Hy4, API, neither allocator variable set, absent or VMM-safe KV connector | `PYTORCH_ALLOC_CONF`, `PYTORCH_CUDA_ALLOC_CONF`, `NCCL_GRAPH_REGISTER` | `expandable_segments:True`, `expandable_segments:True`, `0`, respectively | NCCL graph registration assumes one physical allocation. An explicit NCCL value wins. |

[Wide verifier admission](../../../vllm/revolta_profile.py#L673)
[Allocator write](../../../vllm/revolta_profile.py#L714)
[Allocator timing and connector gate](../../../vllm/config/vllm.py#L3639)
[NCCL allocator interaction](../../../vllm/env_override.py#L128)

## Engine argument and speculative defaults

| Models and condition | Field | Value | Source comment or measurement |
| --- | --- | --- | --- |
| Qwen and Hy4, API, unset | `enable_prefix_caching`, `max_num_seqs` | `true`, `8` | — |
| Qwen API, unset, chunked prefill not explicitly off | `max_num_batched_tokens` | `8192` | — |
| Hy4 API, same condition | `max_num_batched_tokens` | `2048` | — |
| Qwen API, unset | `long_prefill_token_threshold` | `min(4896, max_model_len)` | — |
| Qwen API, unset | `attention_config.backend` | `FLASH_ATTN_V100` | — |
| Qwen with AWQ or ModelOpt NVFP4, resolved MTP or DFlash2, unset | `mixed_prefill_step_latency_ms`, `prefill_pressure_token_budget` | `0.0`, `1024` with chunked prefill or the stock `0` without | Applies in API and library mode. All other rows take the stock `250.0` ms and `0`. |
| Qwen with requested `fp8` and Flash-V100 on SM70 | `cache_config.cache_dtype` | `fp8_e4m3` | Explicit `fp8_e5m2` keeps the legacy format. |
| Any selected method, omitted field | `speculative_config.enforce_eager` | `false` | Enables drafter CUDA graphs. |
| Qwen API, MTP with prefix caching, omitted field, outside NVLink auto and Qwen4-35B or with explicit synchronous scheduling | `speculative_config.gdn_state_replay` | `true` | GDN replay saves state blocks, but synchronous replay makes host scheduling and input preparation part of the step. On NVLink and Qwen4-35B the host work weighs more heavily. |
| QFN API, selector DFlash2 K7, no legacy ngram assist | `num_speculative_tokens_per_batch_size` | `[[1,3,7],[4,4,3],[5,8,4]]` | — |
| Qwen4-35B API, selector DFlash2 K7, no legacy ngram assist | `num_speculative_tokens_per_batch_size` | `[[1,1,7],[2,16,3]]` | Fastest in the four-PCIe-V100 thinking sweep. Without thinking, K=1 is faster at C3 and above. The code uses the same table across topologies. |
| Qwen API, MTP K4 or K5 with prefix caching and NVLink auto | `num_speculative_tokens_per_batch_size` | `[[1,8,3]]` | — |
| Qwen API, MTP K4 with prefix caching outside NVLink auto | `num_speculative_tokens_per_batch_size` | `[[1,3,4],[4,8,3]]` | — |
| Qwen API, selector DFlash2 K7 with no legacy ngram assist, lookup root absent, no lookup prompt fields or environment overrides | `dflash2_lookup` | `enabled=true`, `policy=longest`, `nmin=5`, `nmax=16`, `search_window=65536`, `gate=first_token`, `collect_stats=true`, `max_requests=1` | — |

The four schedule rows require PP1 and the absence of both the schedule
key and its deprecated `dflash_concurrency_drafts` input. Explicit
`null` blocks schedule or lookup insertion because those are presence
checks. DFlash2 K7 takes its native K from the draft block size minus
one if K is omitted. For a draft with `n_predict`, speculative
configuration can derive K from that field. With the Qwen API profile, `{}` disables speculation.
Omitting the option selects [automatic MTP](../../../docs/speculative-decoding.md#automatic-mtp)
when the built-in draft can be verified. The snapshot simulates the
Qwen4 BF16, NVFP4 and FP8 with BF16 MTP checkpoints (MTP3) and
Flash-Next FP4-Local (MTP4). Explicit MTP3 still needs an explicit
schedule to use dynamic widths.

[Engine scheduler and backend](../../../vllm/engine/arg_utils.py#L2185)
[Fixed prefill](../../../vllm/engine/arg_utils.py#L2484)
[KV alias](../../../vllm/engine/arg_utils.py#L147)
[Speculative arguments](../../../vllm/engine/arg_utils.py#L1818)
[Checkpoint-derived K](../../../vllm/config/speculative.py#L1495)
[Qwen4-35B MTP launch](../../../docs/qwen4-35b-a3b.md#L138)

### Inherited 1Cat SM70 defaults invoked by EngineArgs

These run on a CUDA-like platform at SM70 with the disable flags
clear. Explicit DFlash enters even with the disable flags set.
This makes the DFlash defaults reachable in ReVolta Qwen rows while
the common ReVolta environment suppresses the MTP defaults.

| Models and condition | Fields | Values and basis |
| --- | --- | --- |
| SM70 API, linear attention, prefix setting absent | `enable_prefix_caching` | `true`. |
| SM70, prefix on, linear attention and stock Mamba mode | `mamba_cache_mode` | `align`. |
| SM70, raw MTP or DFlash, fields omitted | `draft_sample_method`, `attention_backend` | MTP `greedy` for vocab-parallel local argmax, DFlash `probabilistic`. Both use `FLASH_ATTN_V100`. |
| SM70, raw MTP, field absent | `use_local_argmax_reduction` | `true`. |
| SM70, raw MTP, native MTP layers, field unset | `compilation_config.fast_moe_cold_start` | `true`. Native layers encode MoE ordering independently of target forward context. |
| SM70 API, native MTP, non-MoE, two inherited auto-MTP enable flags ORed, no spec input | `speculative_config` | MTP with K4 and local argmax. The target checkpoints in this inventory are MoE. |
| SM70 MTP when that helper requests graph defaults, sequence limit known and neither size list nor cap supplied | `compilation_config.cudagraph_capture_sizes`, `max_cudagraph_capture_size` | Derived from K+1 and request counts. Mixed-prefill sizes require a positive target and piecewise graphs. See the graph rules below. |

[Inherited helper](../../../vllm/engine/arg_utils.py#L1946)
[Engine graph sizing](../../../vllm/engine/arg_utils.py#L2073)

With no profile scheduler override, V100 uses the stock batch defaults.
For the LLM-class context these are 256 sequences and 8192 tokens
before normal scheduler adjustments. The stock API context uses 256
and 2048. Generic chunking and prefix defaults come from the model's
declared support. These generic policies also apply when the profile
is inactive.
[Batch and chunking fallback](../../../vllm/engine/arg_utils.py#L2820)

## VllmConfig defaults after target admission

| Models and condition | Fields | Value | Source comment or measurement |
| --- | --- | --- | --- |
| Hy4, common gate admitted and cache dtype `auto` | `cache_config.cache_dtype` | `int8_ds_mla` | FP16 remains available as an explicit override. |
| Qwen, QSA capability and auto cache policy admitted | `cache_config.cache_dtype`, `cache_dtype_from_checkpoint`, `kernel_config.qsa_auto_e4m3_active` | On SM70, `int8`, `false`, `false`. A qualified non-SM70 target takes `fp8_per_token_head`, `false`, `true`. | Requires `qsa_auto_e4m3`, selector metadata, no runtime scale calculation, PCP1 and supported platform/dtype. |
| Qwen with QSA metadata, target or MTP draft INT8 alias | `cache_config.cache_dtype` or `speculative_config.kv_cache_dtype` | `int8_per_token_head` resolves to `int8` | Both use the planar RNE codec and share cache identity. |
| Any model whose automatic cache dtype came from checkpoint quantization, a participating device is pre-Ampere | `cache_config.cache_dtype`, `cache_dtype_from_checkpoint` | `auto`, `false` | FP8 hardware is absent. The source reports +4.82 ms/round on four V100s with Qwen3.8-27B, 4.5 times the FP8 weights' cost. |
| Qwen, profile admitted, kernel policy unset | `ple_disk_cascade`, `ple_disk_cascade_source` | `false`, `profile` | Outside the Qwen profile the unset value resolves to `true` with source `upstream_default`. Programmatic and configured overrides have source `explicit`. |
| Qwen, profile admitted, target INT8, DCP2, V2, unset | `sm70_qsa_paged_int8_h12` | `true`. Other unset cases resolve to `false` | Shared PCIe and NVLink INT8 reader. Host KV uses it for the hot GPU pool. |
| Qwen, profile admitted, MTP, DCP2, GPU KV, unset | `sm70_qsa_paged_fp16_h6` | `true` for async ModelOpt NVFP4 with target `auto`/FP16, or NVLink auto with effective draft `auto`/FP16. Otherwise `false`. | NVLink's test uses draft dtype when provided, otherwise target dtype. |
| Qwen, API, unset | `qsa_dcp_index_shard` | `true` for DFlash2 or Host KV MTP when `indexer_budget // indexer_compress_ratio == 512`. Other cases use `false` | Host KV MTP keeps draft main K/V on host only with a sharded index. |
| Qwen, ModelOpt NVFP4 profile with auto MoE backend and no explicit policy | `sm70_skinny_moe` | `true` for Qwen4-35B MTP or DFlash2. Other cases use `false` | Keeps most NVFP4 experts on TurboMind. Qwen4-35B uses block-level Skinny decode. Outside this rule the audit reports the generic `true` default. |
| Qwen4-35B, TP4, NVFP4 weights, unset | `sm70_skinny_pf_prefill` | `true` | Eligible Skinny MoE prefills use per-route writes and a weighted reduction. Explicit `false` keeps the previous path. |
| Qwen4-35B, profile admitted, MTP or DFlash2, unset | `sm70_qsa_device_history`, `sm70_qsa_input_batch`, `sm70_hc_down_fixed_order` | `true` | With NVFP4 M64 expert prefill, long-chunk HC increased 4K-prompt processing from 5,821 to 6,307 tokens/s. |
| Qwen4-35B, profile admitted, NVFP4 weights, MTP3 with a per-batch-size schedule, planar KV cache, TP4 with the frontend topology `pex_p2p`, `max_num_seqs` within the MTP graph request cap (16 by default) and piecewise graphs for mixed steps, unset | `sm70_hc_down_fixed_order` | `false` | The fixed-order kernel keeps steps with prefill rows out of graph replay: about 160 ms to the first token at 32 to 256 prompt tokens, against about 87 ms with it off and the default capture sizes extended to 256 tokens. 4096 and 16384 token prompts were not slower. Other forms, including more requests than the cap, a FULL mixed mode, `--enforce-eager`, `VLLM_SM70_MTP_SPLIT_DRAFT_CUDAGRAPHS=0`, an unknown topology, `no_p2p`, MTP with another draft count or no schedule, and a non-planar cache, keep `true`. |
| Same form, `sm70_hc_down_fixed_order` false, default MTP capture sizes | `cudagraph_capture_sizes` | Default sizes plus 64, 96, 128, 160, 192, 256 | Steps with prefill rows replay piecewise graphs only at captured sizes. The graphs took 0.61 GiB per rank on four PCIe V100s, inside the 705 MiB reserve of this form. An explicit capture list or cap is not extended (the switch still turns off), and an explicit switch outside the form adds no sizes. |
| Qwen, NVLink auto with MTP or DFlash2, unset | `parallel_config.enable_hc_sp`, `sm70_hc_ll_async` | `true` | Outside these rules unset `enable_hc_sp` resolves to `false`. |
| Qwen4-35B and Flash-Next, MTP or DFlash2, local single-replica TP4 on PCIe (`pex_p2p` or `no_p2p`), unset | `parallel_config.enable_hc_sp` | `true` | Not where the frontend does not see the placement (TP2, DP, PP): its PCIe modes are fallbacks there, also on NVLink. |
| Qwen, NVLink auto MTP, unset | `sm70_sparse_target_sampling` | `device_top64` | — |
| QFN, AWQ MTP4 wide verifier admitted, unset | `sm70_gdn_input_v154` | `true`. Other unset cases resolve to `false` | Same eligibility as the late environment writes above. |
| Qwen and Hy4, generation with one of the architecture names above | `use_v2_model_runner` | `true` on the supported path | Qwen needs the QSA ring cache and PLE raw-token inputs. Hy4 needs Engram lookback. DFlash forces V2. |
| QFN VL, Qwen4-35B and Hy4 VL, CUDA or CPU encoder-only, for each omitted modality | `multimodal_config.limit_per_prompt` | Image `16`, video `1`. Size and frame overrides remain unset | The processing configs default images to 1 MP. CPU encoder-only uses the same per-prompt limits as the CUDA backend. |

[Target admission and cache refinement](../../../vllm/config/vllm.py#L2080)
[QSA KV policy](../../../vllm/models/qwen4_exp/common/kv_policy.py#L13)
[Checkpoint directive](../../../vllm/config/vllm.py#L584)
[Kernel overlays](../../../vllm/revolta_profile.py#L727)
[Resolved kernel policies](../../../vllm/config/vllm.py#L2470)
[V2 and multimodal defaults](../../../vllm/config/vllm.py#L1581)
[Multimodal limits](../../../vllm/config/vllm.py#L497)

### VllmConfig speculative resolution

| Models and condition | Fields | Value and basis |
| --- | --- | --- |
| Qwen API with linear DFlash2 and a selector (positive `selector_top_k`), unset | `sm70_dflash2.context_kv_graph`, `verify_fastpath`, `fused_gdn_metadata`, `fused_smallq_metadata`, `grouped_smallq_metadata`, `sparse_target_rejection` | `true`. If `context_kv_graph` is on, `context_pipeline` also defaults to `true`. Either context switch can trigger full KV graph capture. |
| Qwen API with DFlash, or DFlash with Host KV, unset | `sm70_dflash2.spec_state_replay` | `true`. The API branch skips this assignment when packed `fused_gdn_verify` was explicitly enabled. |
| Qwen MTP or linear DFlash, unset | `gdn_deferred_commit_metadata` | `false`, except qualified AWQ DFlash with async scheduling, GPU KV and no KV connector, no replay opt-out or explicit packed verifier. That branch enables next-round native commit. Requires recurrent layers, SM70, V2, align mode, PP1, FP16 TP4, FP32 SSM, compatible GDN layout and up to seven speculative state tokens. |
| Qwen MTP or linear DFlash, effective replay | `gdn_spec_state_replay` | `true` when admitted and requested. Unset DFlash replay follows the stock on policy but yields to the packed verifier. MTP replay or explicit DFlash replay disables a conflicting automatic packed verifier. Replay holds two recurrent blocks per running request. Post-sampling replay requires sync, while next-round native commit supports async. |
| Qwen MTP, `mtp_expert_quantization` unset, SM70, eligible draft | `mtp_expert_quantization` | `q8_0`. Eligible drafts are FP16 with standard rejection, supported expert geometry and floating-point or block-FP8 expert weights. Already quantized incompatible expert layouts leave the choice unset. |
| Qwen speculative target, FP8 and unset QPN8 config, verifier-qualified or explicit `target_fp8_qpn8` | `kernel_config.sm70_fp8.qpn8` | Copies the verifier policy before the normal FP8 resolver. The legacy verifier qualification is for the Qwen3.5 5120-wide architecture, so these five architecture rows only reach this copy through an explicit verifier field. |
| Qwen targets, unset scheduler preference | `async_scheduling` | `false` for adaptive DFlash lookup, DFlash with a schedule, or Qwen API MTP with GDN replay and align mode. Else follows the generic executor/method admission. |
| Any path with async speculation | `disable_cascade_attn` | `true`. Cascade attention and async speculation are incompatible in this implementation. |
| Any path, unset DP synchronization option | `disable_nccl_for_dp_synchronization` | Follows `async_scheduling`. |

[Spec resolution and scheduling](../../../vllm/config/vllm.py#L2305)
[DFlash2 policy resolution](../../../vllm/config/vllm.py#L2900)
[Replay selection](../../../vllm/config/vllm.py#L273)
[Replay admission](../../../vllm/config/vllm.py#L415)
[MTP expert default](../../../vllm/models/qwen4_exp/nvidia/mtp.py#L328)
[Legacy verifier contract](../../../vllm/model_executor/models/config.py#L932)

## Adjacent SM70 config defaults

These target-reachable settings are resolved in VllmConfig by the
shared SM70 lane or by a delegated model hook.

| Models and condition | Settings | Values and basis |
| --- | --- | --- |
| Any model on CUDA with at least one participating SM70 device | `VLLM_SM70_BATCH_GEMM_LAYOUTS`, `VLLM_SM70_AWQ_WARMUP_MAX_M`, `VLLM_SM70_FP8_DENSE_TUNE_MAX_M`, `VLLM_SM70_NVFP4_DENSE_TUNE_MAX_M` | `1`, `64`, `64`, `64` when unset. Operators keep their own local dtype, shape and layout gates. |
| Flash-V100 baseline, CUDA with a participating pre-Ampere device, Flash-V100 enabled, backend unset/Flash-V100/FlashInfer-SM70 | `VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE`, `VLLM_SM70_GDN_KKT_SCHEDULE`, `VLLM_SM70_GDN_DELTA_H_SCHEDULE`, `VLLM_SM70_GDN_CHUNK_O_SCHEDULE`, `VLLM_SM70_FLA_RECURRENT_SCHEDULE`, `VLLM_SM70_FUSED_SIGMOID_GATING_SCHED`, `VLLM_SM70_GEMMA_RMS_NORM_COMPILE_NATIVE`, `VLLM_SM70_GDN_DECODE_FLASHQLA` | Each `1` when unset. |
| Same baseline, compilation allowed and no no-compile graph requested | `VLLM_SM70_FLASH_V100_0DOT3_COMPILE_GRAPH` | `1` when unset. |
| Same baseline, all participating devices SM70, compile graph active and FP16 Qwen decode contract | `VLLM_SM70_QWEN38_FP16_GEMV`, `VLLM_SM70_QWEN38_FUSED_GDN_INPUT_FP16`, `VLLM_SM70_QWEN38_FUSED_HC_FP16` | Each `1` when unset. Admission covers QFN text and the VL Qwen models in language-model-only mode or with the multimodal contract enabled (its default). Operators check their own geometry. |
| Same Qwen FP16 contract, EP and DBO off | `VLLM_QWEN3NEXT_ENABLE_SHARED_MOE_OVERLAP`, `VLLM_SM70_MOE_ADD_ALLREDUCE` | Each `1` when unset. The earlier profile's `0` overlap setting takes precedence unless the AWQ DFlash profile itself sets it to `1`. |
| Same Qwen FP16 contract, MTP | `VLLM_SM70_MTP_SPLIT_DRAFT_CUDAGRAPHS` | `1` when unset. The separate M=1 drafter graphs reach the single-token projection operators. |
| Same baseline with FP16 Qwen decode contract and compile graph active, at least one of the three FP16 projection switches enabled | `VLLM_SM70_QWEN38_DUAL_COMPILE` | `1` when unset unless no speculation and the largest FULL decode capture is one token. That shape cannot be traced dynamically by the decode lane. |
| Same baseline with Qwen decode contract, dual compile, PP1 and all DP ranks local with mp | `VLLM_SM70_QWEN38_HYBRID_PLE`, `VLLM_PLE_CPU_OFFLOAD`, `VLLM_PLE_DISK_OFFLOAD` | Each `1` only when all three are absent, with the PLE IPC endpoint initialized. This is the async disk-mmap prefill plus local pinned-UVA decode lane. The admitted Qwen profile already writes hybrid PLE `0`, so it skips the auto-enable. |
| SM70 requested breakable CUDA graphs, global choice absent | `VLLM_USE_BREAKABLE_CUDAGRAPH`, `compilation_config.mode` | `1` and `NONE`, respectively. Explicit global `0` takes precedence. |
| CUDA SM70 Flash-V100 compile graph active and compile allowed | `compilation_config.mode`, `cudagraph_mode`, `use_inductor_graph_partition` | Unset values become `VLLM_COMPILE`, `FULL_AND_PIECEWISE`, `false`. |
| Same compile graph path | `kernel_config.ir_op_priority.rms_norm`, `ir_op_priority.fused_add_rms_norm` | Both `["vllm_c","native"]` for graph quality parity. |
| Same compile graph path | `inductor_compile_config.combo_kernels`, `benchmark_combo_kernel` | `combo_kernels` `true` for graph quality parity. `benchmark_combo_kernel` `true`, except `false` when the smallest participating card the front end sees has memory times `gpu_memory_utilization` of at most 18 GiB (16 GB V100s), where its trial inputs can run the compile after the KV cache allocation out of memory; on that budget `triton.autotune_at_compile_time` is also `false` (standalone compile otherwise turns it on), so kernels tune on their first run; explicit values are kept. Data-parallel replicas on one machine using cards of different sizes are outside the supported configurations: a replica can keep the default computed by the front end; set `inductor_compile_config.benchmark_combo_kernel` explicitly there. |
| Same compile graph path, optional eliminate-noops switch on | `pass_config.eliminate_noops` | `true` for graph parity. |
| Same compile graph path | `VLLM_MQ_BROADCASTER_MAX_CHUNKS`, `VLLM_SM70_LM_HEAD_TOP1`, `VLLM_USE_AOT_COMPILE` | If absent, `64` for startup, `0` for quality parity and `1` for compile-graph parity, respectively. Greedy decode still has the local-logits shortcut. Qwen's profile provides AOT `0` earlier. The qualified compressed-tensors E4M3 DFlash graph-cache branch can also supply AOT `0` and is separate from the target profiles here. |
| Same compile graph path, target V1 only | `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS` | `0` if absent. V2 retains the graph reserve. |
| Same compile graph path, speculative verify width exceeds current small-query cutoff | `VLLM_FLASH_V100_SMALLQ_DECODE_MAX_Q` | If absent, speculative state tokens + 1. This sizes the graph-safe small-query branch. |
| Flash-V100 opted-in no-compile decode graphs, CUDA SM70, not eager and compile graph inactive | `mode`, `cudagraph_mode`, `cudagraph_capture_sizes`, `max_cudagraph_capture_size` | When unset, `NONE`, `FULL_DECODE_ONLY`, integer range from 1 to configured capture cap, and the largest viable size within the batch token budget. |
| Flash-V100 baseline multimodal fallback | `limit_per_prompt.image`, `limit_per_prompt.video` | `1`, `0` for an empty map or insert only missing video `0` for a partial map. For the three VL architectures here, the earlier 16/1 rule has filled both entries. |
| Qwen FP16 decode contract with no speculation, MTP or DFlash | `sm70_rmsnorm_gated_exact` | `true` if neither the field nor its legacy env is set. Other routes use the qualified boolean rather than copying an unrelated model's default. |
| Target model config resolution | `sm70_nvfp4`, `sm70_awq`, `sm70_fp8` | NVFP4's resolver runs via VllmConfig and enables QPN2 and its prefill policy for selector-top-16 K7 DFlash, PP1 with no DBO or multiple ubatches. Its unset sharing fields are `true` and prefill threshold is 256. |
| AWQ target | `sm70_awq.enabled`, `prefill_exact_dense`, `fused_silu` | Default backend preference is TurboMind, with exact-dense prefill enabled and fused SiLU off. Explicit config wins over the legacy environment. |
| FP8 target | `sm70_fp8.enabled`, `block_qpn8`, `dequant_fallback`, `prescaled_decode`, `prescaled_shared_gate`, `prefill_prescaled`, `prefill_exact_dense`, `gated_silu` | `true` by default with the default quant backend. Legacy grouped-BMM decode and prefill fast selector also default to on. |
| FP8 target | `sm70_fp8.qpn8`, `qpn8_pp2_tp4`, `qpn8_shared_gate`, `prefill_visible_dense_mm` | `false` by default. If explicitly provided at the generic QPN8 level, the legacy/config choice can also set the otherwise automatic PP2 variant. The verifier rule above can supply QPN8 before default resolution. |
| Qwen hybrid hook | `mamba_ssm_cache_dtype`, `mamba_cache_mode`, `mamba_block_size` | With `auto` take the checkpoint's `mamba_ssm_dtype` if provided. With prefix caching choose `align` under speculation or when `all` is unsupported. Use `all` in the remaining prefix-caching cases. Use KV block size when prefix caching is on, otherwise cache mode `none` and max model length for the Mamba block size, if unset. |
| Qwen QSA with DCP > 1, and supported Hy4 DCP2/DCP4 | `parallel_config.dcp_comm_backend` | `a2a` if unset. On Qwen TP4/DCP2 V100 that reduced the combine from 31.9 to 19.9 μs per layer. Hy4 requires A2A. |
| Hy4 model hook, unset compilation fields | `compilation_config.mode`, `cudagraph_mode` | `NONE` and, for optimization above O0, `FULL_DECODE_ONLY`. DFly2 verify rows fit the same uniform decode graphs. |
| Qwen VL and Qwen4-35B, weight TP geometry incompatible with quantized encoder | `multimodal_config.mm_encoder_tp_mode` | Can become `data` when legal and the user did not explicitly choose weights. Eligible quantized FC2 layers that can be expanded to FP16 retain `weights`. |
| Configured Qwen/GPU SM70 DFlash | Effective draft KV | `auto` (FP16 with these drafts) for a QSA target when draft dtype is omitted. Explicit draft dtype wins. MTP inherits target KV when its draft dtype is omitted. |

[Batch defaults](../../../vllm/config/vllm.py#L100)
[Flash-V100 baseline](../../../vllm/config/vllm.py#L2692)
[FP16 decode defaults](../../../vllm/config/vllm.py#L243)
[Compile config and graph defaults](../../../vllm/config/vllm.py#L2955)
[Quantization policy adapters](../../../vllm/config/kernel.py#L162)
[Hybrid cache hook](../../../vllm/model_executor/models/config.py#L507)
[Qwen and Hy4 DCP](../../../vllm/model_executor/models/config.py#L251)
[Qwen A2A and RoPE hook](../../../vllm/model_executor/models/config.py#L782)
[Vision encoder TP](../../../vllm/config/mm_encoder_tp.py#L64)
[Effective draft KV](../../../vllm/config/speculative_kv.py#L13)

### Derived graph sizes

The SM70 graph helpers fill an unspecified capture list and cap:

- Ordinary decode keeps request sizes from `[1, 2, 4, 8, 16, 32]`
  within the capacity capped at 32 and includes 1, 2 and the capped
  capacity. B32 is the largest end-to-end validated capture.
- Split MTP keeps request sizes from `[1, 2, 3, 4, 6, 8, 12, 16]`
  within the capacity capped at 16 and includes that capacity. The
  wide-M capture switch adds 5 and 7 to avoid padding to 6 or 8.
  Its unset value follows the profile's wide-M switch. These request
  sizes are multiplied by the decode query length.
- Other speculation uses the same request bins with a cap of 32 and
  adds auxiliary token sizes `[1, 2, 4, 8, 9, 18]`. With a positive
  mixed-prefill target and PIECEWISE graphs it also adds
  `[64, 96, 128, 160, 192, 256]` token shapes. The DFlash source
  cites B32 attention/layout coverage.
- VllmConfig computes the query length as speculative state tokens + 1
  and caps captures at the largest size within the batch token budget.
  The inherited EngineArgs MTP helper uses the raw K + 1.

[Capture shapes](../../../vllm/config/vllm.py#L91)
[SM70 graph helpers](../../../vllm/config/vllm.py#L698)
[Bounded speculative graphs](../../../vllm/config/vllm.py#L914)

With no SM70-specific list, the generic cap starts at
`min(max_num_seqs * query_len * 2, 512, max_num_batched_tokens)`.
The generic list starts with 1, 2 and 4, uses intervals of 8 below 256
and 16 from 256, and includes the token budget whenever it fits.
The SM70 dense-capture option fills every size up to 64, and
interactivity mode fills every size up to 32. Eager or disabled CUDA
graphs resolve to an empty list and cap zero.
[Generic sizing](../../../vllm/config/vllm.py#L3852)

Architecture-specific defaults for GLM, DeepSeek and the Qwen3.5/3.6-27B
BFLA geometry lie outside the five target architecture rows.

## CPU baseline snapshot

The matrix crosses the five architecture names above with the checkpoint
formats in `test_baseline.py`, omitted speculative config (`none`), MTP K=1–5 and DFlash2 K=1–7
(including omission of K for the native DFlash2 width), the listed target
KV dtype and placement pairs, three interconnects and API versus library
use. K=5 covers the highest MTP default-policy tier. The matrix uses FP16
activations and local TP4, with DCP2 for QFN, DCP1 for Qwen4-35B and
DCP4 for Hy4. Hy4 DFly2 is outside the requested speculative methods.
Qwen4-35B's KV scope follows its INT8 and FP16 documentation. Its Host
KV is unsupported. A passing cell establishes CPU config resolution.

The local JSON files retain the metadata needed by the configuration
paths. The mocked SM70 platform reports four 32 GiB devices. NVLink
and PCIe use auto topology. The no-P2P case disables custom all-reduce
explicitly. Host KV uses the built-in offload connector with a 48 GiB
host store. The test invokes `EngineArgs.create_engine_config`, saves the
inputs at the `VllmConfig` constructor and saves the resulting config
when the engine returns. Each case starts with only CPU and offline test settings in the environment.
The snapshot uses relative labels for draft paths. It omits the generated
connector engine ID and the PyTorch Inductor cache directory, which is
chosen by PyTorch for the local machine. The profile provenance environment
value is stored as decoded JSON fields.

In the JSON, `cases` groups rows by architecture. Each row key specifies
weight format, method, K, placement, dtype, interconnect and API usage.
The row's indices are in `columns` order. Each column names a stage and
a section. In `sections`, that section's row holds per-field indices in
sorted field order. Each index selects a JSON value in the named field's
pool. A null index denotes an absent field. `skipped` counts excluded
cells by the first matching rule in the test.

Run the comparison from the repository root in the CPU test environment.

```sh
VLLM_TARGET_DEVICE=cpu CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 \
  python -m pytest tests/config/revolta_profiles/test_baseline.py
```

To reproduce the checked-in snapshot from the baseline revision with
the test files present, use the same environment.

```sh
VLLM_TARGET_DEVICE=cpu CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 PYTHONPATH=. \
  python tests/config/revolta_profiles/test_baseline.py
```

[QFN checkpoint and KV formats](../../../docs/checkpoints.md)
[Qwen4-35B formats and limits](../../../docs/qwen4-35b-a3b.md)
[Hy4 checkpoints, KV and speculation](../../../docs/hy4-flash.md)
