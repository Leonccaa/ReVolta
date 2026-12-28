# Mistral 5 Nano 95B-A7B Preview

Experimental support in ReVolta 0.3.4 targets [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/001e8a39c5a0559a4da5683056bcc5547f0a2a18). Use the native checkpoint directory with `params.json`, `tekken.json`, the safetensors index and all four shards. Obtain the checkpoint separately under its own terms. Keep the routed experts in their original packed MXFP4 format. Use FP16 for dense and vision weights. The last vision MLP projects and sums across GPUs in FP32 to avoid overflow on images such as charts. The residual and normalization keep that precision until patch merging.

The example uses four 32 GB V100 GPUs, Model Runner V2, INT8 KV, one MTP draft token and up to two images per prompt. It enables the prefill lane and aligned prefix caching with GPU-resident history. The example allows 8,192 tokens including output. See [capacity and speed](#capacity-and-speed) for longer contexts and the Host KV option.

## Serve

Set `MODEL_DIR` to the absolute path of the checkpoint directory. The published Docker image includes the SM70 extension. For a custom image or wheel, see the [source build](#build-the-optional-extension-from-source).

```bash
docker run --rm --gpus all --shm-size 16g -p 127.0.0.1:8000:8000 \
  -v "${MODEL_DIR:?}:/model:ro" \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e VLLM_SM70_MTP4_SHARED_GDN_METADATA=0 -e VLLM_SM70_MTP4_FUSED_GDN_METADATA=0 \
  ghcr.io/leonccaa/revolta:0.3.4 /model --served-model-name mistral5-nano \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --tensor-parallel-size 4 --dtype half --kv-cache-dtype int8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1}' \
  --limit-mm-per-prompt '{"image":2}' \
  --max-model-len 8192 --max-num-batched-tokens 2112 --max-num-seqs 8 \
  --prefill-lane-config '{"enabled":true,"multimodal":true,"min_prompt_tokens":1024,"main_step_tokens":704,"chunk_tokens":512,"chunk_tokens_full":2112,"twin_pipeline":false,"cuda_graphs":false}' \
  --enable-prefix-caching --mamba-cache-mode align \
  --additional-config '{"mistral5_sm70":true}' \
  -cc '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[2,4,6,8,12,16]}' \
  --gpu-memory-utilization 0.85 --enable-prompt-tokens-details --reasoning-parser mistral
```

Send a chat completion to `/v1/chat/completions` with model `mistral5-nano`. To check reuse, send the same long prompt twice and inspect `usage.prompt_tokens_details.cached_tokens`. In an 8K test with Host KV enabled, an 8,186-token text prompt reused 7,744 tokens on repeat. MTP consumes the successor of the final token in each page, so a page is reusable only when that successor and any relevant image content also match. The runner restores a compatible GDP state and recomputes the tail.

## Capacity and speed

Keep KV on the GPUs when the prompts fit. To move active history to host memory with the 8K example, add `--kernel-config '{"long_context_kv":{"enabled":true,"host_pool_tokens":67584}}'`. This uses about 1.17 GiB of logical history across four GPUs. The pinned allocator can reserve more RAM than the tensor sizes suggest.

For active Host KV, add `"hot_pool_gib":"auto"` inside `long_context_kv` to cache selected INT8 K/V rows on each GPU. For example, use `--kernel-config '{"long_context_kv":{"enabled":true,"host_pool_tokens":67584,"hot_pool_gib":"auto"}}'`. Nano reserves 8,192 slots per configured sequence per sparse layer, shared across the batch. Eight sequences with eight target layers and one MTP layer use 288 MiB per GPU for payload plus the page directory and scratch. The memory check includes these buffers. Omit `hot_pool_gib` to read host pages directly. Numeric budgets and ratios are unsupported for Nano.

Decode and MTP verification share the pool. Reused prefix pages keep their slots until eviction. A new allocation invalidates all layers for that history page. The prefill lane reads host pages directly and publishes its new rows before the main runner resumes the request.

With the native preview checkpoint, four 32 GB PCIe V100s, TP4, INT8 KV, one MTP draft and `--max-model-len 262144`, the two configurations processed eight independent prompts of 65,280 tokens each. The Host KV test used `--kernel-config '{"long_context_kv":{"enabled":true,"host_pool_tokens":2097920,"state_blocks":256}}'`. The pool held 5,960 usable history pages of 352 tokens. Allow about 72 GiB of host RAM for those allocations alone on the tested build, even though the tensor sizes total about 36 GiB.

| History | Median time to first token, cold | Aggregate decode after prefix hits |
| --- | ---: | ---: |
| GPU | 312 s | 312–322 tokens/s |
| Host | 340 s | 106–111 tokens/s |

These are text measurements from the 0.3.4 development cycle before the vision fix. The cold batch retrieved a different six-digit value from each document. The two timed follow-ups per configuration shared 64,768 prompt tokens per request, changed the instruction and generated 192 or 256 tokens per request. Throughput covers the interval when all eight streams were generating. Cold prefill can dominate total latency.

Cancelling a long prefill can leave the lane working and KV memory occupied until the job settles. Monitor KV occupancy even after the waiting queue empties. Follow [#803](https://github.com/Leonccaa/ReVolta/issues/803).

## Configuration boundaries

- For three MTP drafts, set `num_speculative_tokens` to `3` and `cudagraph_capture_sizes` to `[4,8,12,16,24,32]`. Keep V2 for MTP. The fast path supports TP4 on SM70 with INT8 KV, compilation mode 0 and either no graphs or decode-only full graphs.
- Active Host KV uses the shared state and history pools. It stores target and draft K/V in pinned host memory and keeps indices, scales and recurrent state on the GPU. Use DP1 without a transfer connector. Omit `--kernel-config` for GPU-resident history.
- With prefix caching, the example aligns GDP checkpoints to 352-token pages. The idle lane can process six pages per chunk. To disable caching, replace `--enable-prefix-caching --mamba-cache-mode align` with `--no-enable-prefix-caching`.
- For a slower eager reference without the extension, remove `--additional-config`, `-cc`, `--speculative-config` and `--prefill-lane-config`. Disable prefix caching as above, add `--enforce-eager` and set `--max-num-batched-tokens 512`.
- Coverage is limited to text and images with the native preview weights. Other checkpoints, video and other GPU topologies have no validation here.

## Build the optional extension from source

Build both Docker stages from this source tree following [Building ReVolta](../BUILDING.md#build-the-wheel-and-the-image). Keep the same `version` variable and use a fresh output directory. The regular wheel has the Nano model code. The optional `_mistral5_sm70` module adds attention, GDP and MXFP4 expert kernels from [1CatRT](https://github.com/1CatAI/1CatRT/tree/008994d2ff25cc0134afeb4c6f8beeb722221082) through C++ bindings. It needs no Rust runtime. CMake checks the source revision and the tracked kernel files. The same build makes `_onecat_sm70`, which speeds up [vision encoding](multimodal.md#faster-vision-encoding-on-v100) for several models, [long prompts](muse-glimmer.md#faster-long-prompts) for Muse Glimmer and [NVFP4 prefill](checkpoints.md#faster-nvfp4-prefill) for Flash-Next. The 1CatRT kernels use the [MITNC-1.0 license](../LICENSES/1catrt-mitnc.txt), which also applies to the built modules. See the [third-party notices](../NOTICE).

Run these commands from the ReVolta repository root. Use a standalone Git clone so its metadata is available inside the build container.

```bash
nano=$(mktemp -d)
git clone --no-checkout https://github.com/1CatAI/1CatRT.git "$nano/1catrt"
git -C "$nano/1catrt" checkout --detach 008994d2ff25cc0134afeb4c6f8beeb722221082
mkdir "$nano/out"
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$PWD:/src:ro" -v "$nano/1catrt:/onecat:ro" -v "$nano/out:/out" \
  -e HOME=/out -w /out --entrypoint bash "local/revolta-build:$version" -ec '
    cmake -S /src/csrc/mistral5_sm70 -B /out/build -G Ninja \
      -DONECAT_SOURCE=/onecat -DCMAKE_BUILD_TYPE=Release
    cmake --build /out/build -j 4
    cmake --install /out/build --prefix /out
    cuobjdump --list-elf /out/vllm/_mistral5_sm70.so
  '
```

For the local image, replace the published image name in the serve command with `"local/revolta:$version"` and add `-v "$nano/out/vllm/_mistral5_sm70.so:/usr/local/lib/python3.12/dist-packages/vllm/_mistral5_sm70.so:ro"` before the image name. Mount `_onecat_sm70.so` the same way. For the wheel, install the extensions in the same directory as `vllm/__init__.py`. Rebuild them when you update ReVolta or when the PyTorch or CUDA build changes.
