# Mistral 5 Nano 95B-A7B Preview

Experimental source support targets [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/001e8a39c5a0559a4da5683056bcc5547f0a2a18). Use the native checkpoint directory with `params.json`, `tekken.json`, the safetensors index and all four shards. Obtain the checkpoint separately under its own terms. Keep the routed experts in their original packed MXFP4 format. Dense and vision weights run in FP16.

The example uses four 32 GB V100 GPUs, Model Runner V2, INT8 KV, one MTP draft token and up to two images per prompt. It enables the prefill lane, active Host KV and aligned prefix caching. The tested context limit is 8,192 tokens including output.

## Build the fast path

Build both Docker stages from this source tree following [Building ReVolta](../BUILDING.md#build-the-wheel-and-the-image). Keep the same `version` variable and use a fresh output directory. The regular wheel has the Nano model code. The optional `_mistral5_sm70` module adds GDP and MXFP4 expert kernels from [1CatRT](https://github.com/1CatAI/1CatRT/tree/2c1fdd7dd5edd9cb9912ad006eb70be787c5a74b) through C++ bindings. It needs no Rust runtime. CMake checks the source revision and the tracked SM70 files. See the [third-party notices](../NOTICE).

Run these commands from the ReVolta repository root. Use a standalone Git clone so its metadata is available inside the build container.

```bash
nano=$(mktemp -d)
git clone --no-checkout https://github.com/1CatAI/1CatRT.git "$nano/1catrt"
git -C "$nano/1catrt" checkout --detach 2c1fdd7dd5edd9cb9912ad006eb70be787c5a74b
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

## Serve

Set `MODEL_DIR` to the absolute path of the checkpoint directory. Mount just the extension file into the Python 3.12 runtime built above. Rebuild it when changing the PyTorch or CUDA build.

```bash
docker run --rm --gpus all --shm-size 16g -p 127.0.0.1:8000:8000 \
  -v "${MODEL_DIR:?}:/model:ro" \
  -v "$nano/out/vllm/_mistral5_sm70.so:/usr/local/lib/python3.12/dist-packages/vllm/_mistral5_sm70.so:ro" \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e VLLM_SM70_MTP4_SHARED_GDN_METADATA=0 -e VLLM_SM70_MTP4_FUSED_GDN_METADATA=0 \
  "local/revolta:$version" /model --served-model-name mistral5-nano \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --tensor-parallel-size 4 --dtype half --kv-cache-dtype int8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1}' \
  --limit-mm-per-prompt '{"image":2}' \
  --max-model-len 8192 --max-num-batched-tokens 2112 --max-num-seqs 8 \
  --prefill-lane-config '{"enabled":true,"multimodal":true,"min_prompt_tokens":1024,"main_step_tokens":704,"chunk_tokens":512,"chunk_tokens_full":2112,"twin_pipeline":false,"cuda_graphs":false}' \
  --kernel-config '{"long_context_kv":{"enabled":true,"host_pool_tokens":67584}}' \
  --enable-prefix-caching --mamba-cache-mode align \
  --additional-config '{"mistral5_sm70":true}' \
  -cc '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[2,4,6,8,12,16]}' \
  --gpu-memory-utilization 0.85 --enable-prompt-tokens-details --reasoning-parser mistral
```

Send a chat completion to `/v1/chat/completions` with model `mistral5-nano`. To check reuse, send the same long prompt twice and inspect `usage.prompt_tokens_details.cached_tokens`. With the settings above, an 8,186-token text prompt reused 7,744 tokens in the repeat test. MTP consumes the successor of the final token in each page, so a page is reusable only when that successor and any relevant image content also match. The runner restores a compatible GDP state and recomputes the tail.

## Configuration boundaries

- For three MTP drafts, set `num_speculative_tokens` to `3` and `cudagraph_capture_sizes` to `[4,8,12,16,24,32]`. Keep V2 for MTP. The fast path supports TP4 on SM70 with INT8 KV, compilation mode 0 and either no graphs or decode-only full graphs.
- Active Host KV uses the shared state and history pools. It stores target and draft K/V in pinned host memory and keeps indices, scales and recurrent state on the GPU. This configuration needs about 1.17 GiB of pinned history across the four ranks. Use DP1 without a transfer connector or hot pool. Omit `--kernel-config` for GPU-resident history.
- With prefix caching, the example aligns GDP checkpoints to 352-token pages. The idle lane can process six pages per chunk. To disable caching, replace `--enable-prefix-caching --mamba-cache-mode align` with `--no-enable-prefix-caching`.
- For a slower eager reference without the extension, remove its mount, `--additional-config`, `-cc`, `--speculative-config`, `--kernel-config` and `--prefill-lane-config`. Disable prefix caching as above, add `--enforce-eager` and set `--max-num-batched-tokens 512`.
- Coverage is limited to text and images with the native preview weights. Other checkpoints, video, longer contexts and other GPU topologies have no validation here.
