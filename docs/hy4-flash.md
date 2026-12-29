# Hy4-flash

This page shows how to serve [tencent/Hy4-flash](https://huggingface.co/tencent/Hy4-flash) on four V100 32 GB GPUs, with text, image and video input.

**Status.** Supported from 0.2.1rc2: AWQ and NVFP4 checkpoints, TP4 with decode context parallelism over the four GPUs (DCP4), contexts up to 512K tokens, an INT8 MLA KV cache kept in a host-memory pool (Host KV), prefix caching with optional SSD persistence, DFly2 speculative decoding, and image and video input. Speed and memory figures come from 0.2.1 release candidates on four V100 32 GB PCIe GPUs; the KL and top-1 quality figures come from 0.2.0rc13.

Not supported: BF16 weights (the BF16 checkpoint does not fit in four V100 32 GB GPUs), pipeline parallelism, and GPU counts other than four.

## Checkpoints

| Checkpoint | Format | Status |
| --- | --- | --- |
| [leoncca/Hy4-flash-AWQ-g32](https://huggingface.co/leoncca/Hy4-flash-AWQ-g32) **(recommended)** | 4-bit AWQ g32 routed experts; FP8 Engram tables; other weights 16-bit; vision tower BF16 (runs in FP16) | Release tests passed: serving, long context, quality, Host KV, prefix cache, SSD restart, image and video input |
| [atakans/Hy4-flash-NVFP4](https://huggingface.co/atakans/Hy4-flash-NVFP4) | ModelOpt NVFP4 routed experts, shared experts and first dense layer; FP8 Engram tables | Serving, quality, image and video checks passed; lower quality than AWQ |
| [AngelSlim/Hy4-flash-DFly2-B6](https://huggingface.co/AngelSlim/Hy4-flash-DFly2-B6) | DFly2 draft model | Used for speculative decoding with either checkpoint |

V100 has no FP4 units, so NVFP4 weights run as W4A16 (FP16 activations; the checkpoint's activation scales are not used). The checkpoints' built-in DFly2 draft layers are skipped at load; speculative decoding uses the separate draft model above.

Quality against the BF16 parent (exact full-vocabulary KL and top-1 agreement on 8,675 teacher-forced positions from 28 held-out English, Chinese, code and math records, measured on 0.2.0rc13): AWQ KL 0.123 / top-1 92.2%, NVFP4 KL 0.244 / top-1 88.6%. On 0.2.1 candidates a smaller teacher-forced check (4,071 positions, top-1 against the BF16 parent) gave 0.71 for AWQ and 0.67 for NVFP4, the same as earlier builds.

The Engram tables stay in pinned host memory: about 60 GiB in total, split across the four ranks.

## Launch

<a id="default-configuration"></a>

The recommended setup is the AWQ checkpoint with an INT8 MLA KV cache in the Host KV pool, DCP4, 512K tokens, up to eight concurrent requests, DFly2, and image and video input enabled.

```bash
hf download leoncca/Hy4-flash-AWQ-g32 --local-dir /data/revolta/models/hy4-flash-awq-g32
hf download AngelSlim/Hy4-flash-DFly2-B6 --local-dir /data/revolta/models/hy4-flash-dfly2-b6

vllm serve /data/revolta/models/hy4-flash-awq-g32 --served-model-name hy4-flash \
  --tensor-parallel-size 4 --decode-context-parallel-size 4 \
  --dtype half \
  --max-model-len 524288 --gpu-memory-utilization 0.95 \
  --enable-prompt-tokens-details --shutdown-timeout 20 \
  --speculative-config '{"method":"dfly2","model":"/data/revolta/models/hy4-flash-dfly2-b6"}' \
  --kernel-config '{"long_context_kv":{"enabled":true,"host_store_gib":48,"prefill_gather":"passes","staged_writethrough":false}}' \
  --kv-transfer-config '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"cpu.draft_offload":"window"}}' \
  --reasoning-parser hy_v4 --tool-call-parser hy_v4 --enable-auto-tool-choice \
  --structured-outputs-config '{"backend": "xgrammar"}'
```

In a container, give `--shm-size` at least the Host KV pool plus some margin (64g for the 48 GiB pool above).

No environment variables are needed. When `vllm serve` starts on four V100 GPUs with `--tensor-parallel-size 4` and `--dtype half`, the ReVolta profile sets the tuned Hy4-flash values for both checkpoints, unless you set them yourself:

| Name | Value | Effect |
| --- | --- | --- |
| `VLLM_SM70_QUANT_BACKEND` | `turbomind` | Quantized linear layers use the TurboMind kernels. Not set when you set the switch for your checkpoint format yourself (`VLLM_SM70_AWQ_TURBOMIND` or `VLLM_SM70_NVFP4_TURBOMIND`). |
| `VLLM_V2_CUDAGRAPH_MEM_MIB` | `384` | GPU memory reserved for CUDA graphs, measured for this launch. |
| `OMP_NUM_THREADS` | `4` | CPU threads per GPU worker; without it vLLM uses one. |
| `TOKENIZERS_PARALLELISM` | `false` | Same as the release image. |
| `PYTORCH_CUDA_ALLOC_CONF`, `PYTORCH_ALLOC_CONF` | `expandable_segments:True` | Set only when neither is set and the KV connector is safe for expandable segments (`OffloadingConnector` is). `NCCL_GRAPH_REGISTER` is then set to `0`. |

The profile also fills in these launch options when you leave them out: `--enable-prefix-caching`, `--max-num-seqs 8` and `--max-num-batched-tokens 2048` (the last only while chunked prefill, on by default, stays on). It applies them to `vllm serve` only. Pass an option to choose another value.

The profile applies these values to the default single-node launch, where `vllm serve` starts its GPU workers as local processes. Offline use through the `LLM` class does not get them, and a Ray deployment uses the environment its worker processes were started with; export the values there.

The release image sets `CUDA_DEVICE_ORDER=PCI_BUS_ID`; the profile does not set it. On a node with other GPUs besides the four V100s, select the V100s in `CUDA_VISIBLE_DEVICES` by UUID (from `nvidia-smi -L`) rather than by index.

A value you export takes precedence. The startup log line `ReVolta profile {"enabled": true, ...}` lists the audited settings with their values and sources (`profile` or `environment`). See [Environment settings](configuration.md#environment-settings).

- **Sampling** follows the official recommendation (`temperature=0.9`, `top_p=1.0`). The server reads these values from the checkpoint's `generation_config.json`, so requests that do not set them use them.
- **Thinking** is on by default. Set it per request in `chat_template_kwargs` (with the OpenAI SDK, through `extra_body`):
    - `reasoning_effort`: `"high"` (default, thinking on), `"no_think"` (direct answer) or `"max"`. The chat template accepts `"max"`, but the official model card documents only the first two, and ReVolta has not tested it. The template rejects any other value.
    - `preserved_thinking`: whether earlier turns keep their reasoning in the prompt. When unset, it is `false` without tools and `true` with tools.
- **KV cache.** On four V100 GPUs with TP4 and `--dtype half`, Hy4-flash uses `int8_ds_mla` when `--kv-cache-dtype` is left out or set to `auto`. It stores the 512-wide sparse MLA latent as INT8 with one FP32 scale per 128 values; the RoPE part stays FP16. The 128-wide index is stored separately as INT8 codes with one FP32 scale per key, controlled by `kernel_config.qsa_index_int8` (on by default). Pass `--kv-cache-dtype float16` for an FP16 cache or `--kv-cache-dtype fp8_ds_mla` for E4M3. Prefixes saved to the SSD tier with an explicit `int8_ds_mla` setting stay valid.
- **Host KV.** With `long_context_kv` enabled, the main KV of long requests lives in a pinned host-memory pool (`host_store_gib`, split across the four ranks) and the GPUs keep only the pages each step needs. This is what makes 512K tokens with eight requests fit beside the weights: on the AWQ checkpoint the GPU KV budget is about 1 GiB per GPU, while the 48 GiB host pool holds about 6.2 M tokens. Decode speed is the same as with the KV on the GPUs. See [Host KV](host-kv.md).
- **Prefix cache and SSD.** Prefix caching covers GPU KV and the Host KV pool, including image prompts (the image content is part of the cache key). The SSD tier (`host_kv.ssd` in `kv_connector_extra_config`) is optional and keeps prefixes across restarts; see [KV offload](kv-offload.md). Keep `--shutdown-timeout 20` when you enable it: with the default of 0 the server skips the final write-back of pending pages at shutdown, and those pages miss after a restart.
- **DCP4** splits the main KV cache of the sparse MLA layers across the four GPUs; the sliding-window layers keep their KV on every GPU. DCP requires TP4 and DCP2 or DCP4. DFly2 is the only speculative method supported with DCP.
- **DFly2** drafts with the separate draft model. It honors `--enforce-eager` and `cudagraph_mode=NONE`.
- **Model runner.** Hy4-flash runs on Model Runner V2, which is selected automatically; setting `VLLM_USE_V2_MODEL_RUNNER=0` stops the server at startup.
- **NVFP4 checkpoint.** Use the same command with the NVFP4 checkpoint path.

### Image and video input

The recommended command enables image and video input with the [out-of-the-box defaults](multimodal.md#defaults-and-overrides): up to 16 images and one video per request, 1,048,576 pixels per image as on Qwen3.8 Flash-Next, 16 sampled video frames, and a video pixel budget of 12,582,912 pixels (about 12,288 visual tokens; one visual token covers about 1,024 pixels). The startup memory profile uses the same limits. Image and video tokens get 3D MRoPE positions in the language model, and DFly2 drafts with the same positions.

To try the [Rust frontend](configuration.md) with the same model, install a matching `vllm-rs`, put `ffmpeg` and `ffprobe` on `PATH`, and start the server with `VLLM_USE_RUST_FRONTEND=1`. For images only, set `--limit-mm-per-prompt.video=0`. To switch back, restart with `VLLM_USE_RUST_FRONTEND=0`.

For [automatic frontend selection](configuration.md#api-server) with the AWQ-g32 launch above, set `VLLM_USE_RUST_FRONTEND=auto` and add `--mm-processor-cache-type shm --mm-processor-cache-gb 1`. For text only, add `--language-model-only` to the original launch command and omit the media cache options.

With the built-in template, both automatic selection and forced Rust use Python's string format. This changes the order of interleaved text and media for existing forced Rust launches. Text parts are joined with newlines. Media placeholders go before the text in each message, grouped by the order in which each modality first appears. To preserve interleaved order, use `--interleave-mm-strings` for newline-separated parts or `--chat-template-content-format openai` for structured content. If you supply a custom template or enable `--trust-request-chat-template` and leave the content format at `auto`, automatic selection keeps Python. Forced Rust then detects the format for every template, including the built-in template on requests without an override. This can join text parts without newlines and change image positions. To preserve Python formatting when mixing these requests, keep `VLLM_USE_RUST_FRONTEND=auto`.

For portable prompts, send media as structured parts and let the frontend insert the markers. In Rust, a literal `<image>` or `<video>` in an earlier message without that attachment stays text. Python can bind a later attachment to that earlier marker. With `--interleave-mm-strings`, Rust keeps typed markers as text alongside the attachment, while Python can reject the duplicate marker.

If generation reaches EOS before the closing thinking marker, Python counts that final token in `completion_tokens_details.reasoning_tokens` and Rust excludes it. Both count it in `completion_tokens`.

The image default was previously the checkpoint's 4,194,304 pixels. Small text in large images can now be blurrier; crop the relevant region, or restore the previous budget with `--mm-processor-kwargs '{"images_kwargs": {"max_pixels": 4194304}}'`. Earlier versions needed `--limit-mm-per-prompt '{"image":16,"video":1}'`, `--media-io-kwargs` and `--mm-processor-kwargs` for these limits; they are now the defaults, and existing settings keep working.

On Python, per-request `mm_processor_kwargs` are rejected unless the server is started with `--trust-request-mm-kwargs`, so clients cannot raise these limits. See [Multimodal input limits](multimodal.md).

For text-only serving, add `--limit-mm-per-prompt '{"image":0,"video":0}'`. This added about 0.3 GiB of GPU KV budget per GPU (0.97 to 1.28 GiB on AWQ, measured with the previous 4,194,304-pixel image default), and short-request decode with the AWQ checkpoint was about 5% faster.

## Measurements

<a id="measured-on-four-v100-32-gb-gpus"></a>

0.2.1 release candidates, four V100 32 GB PCIe GPUs, the recommended launch above with the AWQ checkpoint. The 128K decode, SSD and NVFP4 rows come from an earlier 0.2.1 candidate with the same launch (the SSD row with the SSD tier added); the other rows come from the candidate just before 0.2.1rc2.

| | AWQ |
| --- | ---: |
| Time to first token, 32K / 128K prompt | 20.3 s / 83.8 s (about 1,600 / 1,560 tok/s) |
| Decode, one 128K request | 46.4 tok/s |
| Decode, short requests: 1 / 4 / 8 concurrent (total) | 52.6 / 126.1 / 175.5 tok/s |
| Eight 32K requests at once (wall time) | 271 s |
| Prefix hit after restart from SSD, 128K prompt | 130,816 tokens cached, request done in 4.3 s |

The NVFP4 checkpoint decodes a 128K request at 45.7 tok/s and eight short requests at 167.8 tok/s in total; its time to first token (35.4 s at 32K) was measured before the sliding-window prefill kernel landed and has not been measured again since.

**GPU memory with image and video input.** Measured with the previous 4,194,304-pixel image default. With eight concurrent requests at the limits above (each with 16 images of 2048 × 2048 pixels or one 1080p video), the highest per-GPU use while serving (as reported by `nvidia-smi`, after the startup memory profile) was 32,084 MiB for AWQ (684 MiB free) and 32,272 MiB for NVFP4 (496 MiB free), with no out-of-memory errors. The same AWQ launch in text-only mode peaked at 31,572 MiB while serving. The startup memory profile briefly reaches about 32,480 MiB.

## Known limits

- Four V100 GPUs only (TP4 + DCP4); BF16 weights do not fit.
- Long prefill is slow compared with decode: a 128K-token prompt takes about 84 s before the first token.
- GPU memory headroom is thin when many large images or videos arrive together (see above). Lower `--gpu-memory-utilization` if you raise the multimodal limits.
- `reasoning_effort: "max"` is untested.

## See also

- [Host KV](host-kv.md)
- [KV offload](kv-offload.md)
- [Multimodal input limits](multimodal.md)
- [Support and known limits](known-limits.md)
- [Configuration reference](configuration.md)
