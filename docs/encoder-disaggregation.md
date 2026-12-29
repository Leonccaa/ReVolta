# Separate vision encoder (EPD)

With encoder disaggregation, a separate **encoder instance** turns images and video into embeddings, and the **inference server** that generates text does not load the vision encoder at all. A small proxy in front receives the requests, so clients still talk to one OpenAI-compatible endpoint. The encoder instance can run on the same GPU host, on its CPU, or on another machine, including a Mac.

Use it when:

- **The GPU memory is better spent on the KV cache.** The inference server skips the vision encoder's weights and activations.
- **Image bursts should hold up text requests less.** The vision encoder runs in another process, so the GPU no longer stops decoding to encode an image; it still prefills the image tokens.
- **Only a few images arrive.** A CPU encoder on the same host handles occasional images without using GPU memory, at the speeds listed [below](#how-fast-is-a-cpu-or-mac-encoder).

It applies to Qwen3.8 Flash-Next, Qwen4-35B-A3B and Hy4-flash. Text-only requests skip the encoder. The extra hop through the Python proxy added about 60–120 ms to the first token in our tests.

## How a request flows

1. The proxy receives the chat request and sends its images and videos to the encoder instance.
2. The encoder instance computes the embeddings and stores them through an **EC connector**: a shared directory by default, or CPU memory with NIXL for GPU encoders on another host.
3. The encoder reports, for each item, the few numbers that size its place in the prompt: the patch grid, and for a video also its frame timestamps.
4. The proxy replaces each image and video with a reference that carries only these numbers and sends the request to the inference server. The inference server builds the prompt from them and loads the stored embeddings, so it neither receives nor decodes, resizes or runs the vision encoder on the media.

On encoder-only instances, the shared-memory processor cache keeps the model's placeholder fields alongside the handle. The scheduler can report the grid and timestamps on a cache hit while the pixels stay in shared memory.

The Rust consumer requires complete metadata. An explicit empty metadata report returns HTTP 500 before streaming starts. If an encoding disappears after streaming starts, check for an SSE `error` event even when the HTTP status is 200. The caller decides whether to retry. With the Python frontend, the Python proxy can forward the original media when metadata is missing, for example after a NIXL eviction. Use Python for this fallback and for comparisons with `vllm epd-proxy --no-rewrite`.

The official Router uses the client's `uuid` as the media identity. If it is absent, the Router hashes the URL string, including the payload of a data URL. If you supply a UUID, change it when the content changes, even if the URL changes too. Without a UUID, use an immutable or versioned URL. Keep the Python deployment if you need to refresh a changing URL without versioning it. Send a nonempty URL even when supplying a UUID. The Python proxy can instead derive the key from the loaded media and processing options.

An encoder on an NVIDIA GPU can also run the image and video transform on the GPU with `--mm-processor-device cuda` (with `serve-epd`: in `--encoder-args`). The default, `auto`, does so only when the encoder also uses `--mm-tensor-ipc torch_shm`, and otherwise keeps the transform on the CPU. The inference server refuses the option, since it shares its GPU with the language model.

Both instances must run releases with the **same EC protocol version**, use the **same `--model` path string** and dtype, and apply the **same media processing options** (image size limit, video frames and so on). The protocol version, path and dtype form a compatibility fingerprint (with NIXL also the size of each transfer block), and the inference server rejects embeddings with another one, failing each image or video request. Upgrade both instances together if the EC protocol, shared directory layout or media defaults change. Unlike upstream vLLM, whose CPU connector fingerprint includes the full vLLM version, the fingerprint here leaves the release out. The media options are not part of the fingerprint: see [Known limits](#known-limits).

**Shared directory upgrade.** This release uses the `v2` layout with a digest of each complete encoder key as its directory name. Stop both instances, upgrade them together and point them at the same empty cache directory. The EC protocol version alone does not identify the directory layout. Old files are ignored because two different URL keys could previously refer to the same file. Expect a cold cache after the upgrade. This layout change does not affect NIXL.

The Python proxy does not pass the client's `Authorization` header to the instances. Start them without `--api-key` and without `VLLM_API_KEY` in their environment, and protect the proxy's port instead.

## Same host: one command

`vllm serve-epd` starts the inference server, the encoder instance and the proxy together. The simplest way to pass the inference server's options is a YAML file with the options of the [reference launch](getting-started.md#4-launch), one per line, without the model path and `--dtype`:

```yaml
# engine.yaml
served-model-name: Qwen3.8-Flash-Next
tensor-parallel-size: 4
decode-context-parallel-size: 2
max-model-len: 524288
limit-mm-per-prompt: '{"image": 128, "video": 1}'
media-io-kwargs: '{"video": {"num_frames": 8}}'
attention-backend: FLASH_ATTN_V100
# ...the other options of the reference launch
```

```bash
vllm serve-epd /data/revolta/views/target-512k --encoder-device cpu --dtype half --port 8000 \
  --engine-args='--config /data/revolta/engine.yaml'
```

To use Rust, put the same ReVolta build of `vllm-rs` on both backends and install the official [vLLM Router](https://github.com/vllm-project/router/tree/6e43dd58e1a12ebe499f684b245a9eaffb5614c4) on `PATH`. For example, to build the tested router revision and run the local CPU encoder with the configuration above:

```bash
cargo install --locked --git https://github.com/vllm-project/router \
  --rev 6e43dd58e1a12ebe499f684b245a9eaffb5614c4 --bin vllm-router vllm_router_rs
VLLM_USE_RUST_FRONTEND=1 vllm serve-epd /data/models/model \
  --encoder-device cpu --engine-args='--config /data/revolta/engine.yaml'
```

The launcher runs the official HTTP router, one Rust encoder frontend and one Rust inference frontend. Both use the shared directory connector. The launcher waits for encoder health before starting the Router, which checks the inference server. Each startup wait uses `VLLM_ENGINE_READY_TIMEOUT_S` (default 3600 seconds). Set `--router-metrics-port` to move the router's loopback metrics listener from port 29000. Install `ffmpeg` and `ffprobe` on both backends for video, or set `video` to `0` for image-only use. The Rust JPEG decoder uses `libturbojpeg.so.0` when available. Install it to match Pillow's JPEG pixels. Set `VLLM_USE_RUST_FRONTEND=0` to return to the default Python deployment.

For automatic selection, set `VLLM_USE_RUST_FRONTEND=auto` and `--encoder-device cpu`. Pass the [model-specific inference settings](configuration.md#api-server) in `--engine-args`, including the native tokenizer for Qwen4-35B-A3B or `--chat-template-content-format openai` for Hy4-flash. Leave encoder TP, PP and PCP at 1. Let the launcher set `--ec-transfer-config` so that both services use the same directory. Set `--mm-processor-cache-type shm` or `--mm-processor-cache-gb 0` in **both** `--encoder-args` and `--engine-args`. Each service has its own processor cache. The launcher checks the router for HTTP EPD support and probes both backends before starting them. A missing router, a positive LRU cache on either side, a nonzero `ENCODER_MAX_BATCH_SIZE` or an unsupported backend selects Python for the whole deployment. Look for `EPD frontend=rust` or `EPD frontend=python` in the startup log. With the official Router, use immutable URLs or change the UUID when media changes. Runtime errors do not switch frontends.

- **Pass the inference server's options in `--engine-args`**, as a config file or as you would to `vllm serve`. Inside `--engine-args`, write JSON values in dotted form (`--limit-mm-per-prompt.image=16`), since the string is split like a shell command and loses its inner quotes. Media processing options set there, also inside the config file, (`--mm-processor-kwargs`, `--media-io-kwargs`, `--limit-mm-per-prompt`, `--trust-remote-code` and the other options that change how media are processed) are passed to the encoder automatically. Setting one of them to a non-default value in `--encoder-args` is a startup error, and so is `--model` in either argument: the model is the positional `MODEL`.
- **Limit new images** with `--mm-max-new-images N` in `--engine-args`. The launcher forwards the limit to the encoder, which sees the original images. Keep `ENCODER_MAX_BATCH_SIZE=0` (the default) for a positive limit so all images count toward one request. An encoder-only setting in `--encoder-args` still applies per encoder batch.
- **`--encoder-device cpu`** runs the encoder instance on the CPU; leave it out to run it on the GPU. With a CPU encoder, `--dtype auto` picks `bfloat16` when the GPU supports it and `half` otherwise (V100 uses `half`).
- **Only the proxy listens on `--host` and `--port`.** The encoder and the inference server bind to loopback on `--encoder-port` (8001) and `--engine-port` (8002). The embeddings go through a temporary directory under `TMPDIR`.
- **If any of the three processes exits, the launcher stops the other two** (SIGTERM, then SIGKILL after 105 seconds) and exits with status 1; after SIGTERM or SIGINT it exits with 0. Allow at least 120 seconds for the outer supervisor to stop the service when using large Host KV mappings. The launcher does not restart failed processes.
- **Other GET requests** that the Python proxy does not handle itself, such as `/version` and `/metrics`, are answered by the inference server.

## Separate hosts

1. **Make the encoder directory** on the inference host. It holds the model's configuration, tokenizer and processor files and only the tensors the encoder instance loads, about 1 GB for Flash-Next or Hy4-flash:

   ```bash
   vllm extract-encoder --model /data/revolta/views/target-512k --output-dir /data/revolta/views/target-512k-encoder
   ```

   Add `--video-pruning` if a Flash-Next encoder will run with `--video-pruning-rate` above 0; only the PyTorch backend supports that. Copy the directory to the encoder host and **serve it under the same path string** that the inference server uses as `--model` (here `/data/revolta/views/target-512k`), for example by mounting it at that path in a container.

2. **Install on the encoder host.** On a host without an NVIDIA GPU, install `revolta-encoder`, the pure-Python package matching `revolta` on the inference server. On Linux, install the CPU build of PyTorch first so that pip does not fetch the CUDA build, then the package from PyPI:

   ```bash
   version=0.3.0   # the version of the inference server
   pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
   pip install revolta-encoder==$version
   ```

   Install it in its own environment, not the one that has `revolta`: both provide the `vllm` package.

   When you install 0.3.0, keep both pins in the first command: that `revolta-encoder` asks for `torchvision` without a version, so without `torchvision==0.25.0` pip fetches the newest torchvision and upgrades `torch` with it, to a version that was not tested with ReVolta. From 0.3.1 the package requires `torchvision==0.25.0` itself; the first command still installs the CPU builds.

   To build the package from a checkout instead (for a release candidate or a commit that is not on PyPI), install the build tools and build it from the release tag. The source build works on Linux only:

   ```bash
   version=0.3.0   # the release tag of the inference server, without the leading v
   pip install "setuptools>=77.0.3,<81" "setuptools-scm>=8.0" "setuptools-rust>=1.9.0" "packaging>=24.2" wheel jinja2 "cmake>=3.26.1" ninja "patchelf>=0.19.1.0"
   git clone --depth 1 --branch "v$version" https://github.com/Leonccaa/ReVolta.git
   cd ReVolta
   VLLM_TARGET_DEVICE=empty SETUPTOOLS_SCM_PRETEND_VERSION=$version pip install . --no-build-isolation
   ```

   `VLLM_TARGET_DEVICE=empty` makes the build produce the `revolta-encoder` package instead of `revolta`; it compiles nothing and needs no CUDA Toolkit. **Do not run this on macOS:** `setup.py` replaces `empty` with `cpu` there and then fails on a requirements file that the release does not contain. To install a source build on a Mac, build the wheel on a Linux machine instead, with the same commands but `VLLM_TARGET_DEVICE=empty SETUPTOOLS_SCM_PRETEND_VERSION=$version pip wheel . --no-build-isolation --no-deps -w dist` as the last one, copy the `revolta_encoder-<version>-py3-none-any.whl` file from `dist` (the package is pure Python) to the Mac, and install it there with `pip install revolta_encoder-<version>-py3-none-any.whl`.

   `revolta-encoder` selects the CPU platform when no accelerator is present. To run a CPU encoder on a host that has NVIDIA GPUs and the full `revolta` package, start it with `VLLM_TARGET_DEVICE=cpu`.

3. **Start the three parts.** Both instances use the same model path, `--served-model-name`, `--dtype` and media options; the proxy forwards the request's `model` to the encoder, which rejects a name it does not serve.

   ```bash
   # Inference host: the reference launch plus the consumer connector
   vllm serve /data/revolta/views/target-512k --config /data/revolta/engine.yaml --dtype half --port 8000 \
     --ec-transfer-config '{"ec_connector":"ECExampleConnector","ec_role":"ec_consumer","ec_connector_extra_config":{"shared_storage_path":"/shared/ec"}}'

   # Encoder host: the encoder directory mounted at the same path
   vllm serve /data/revolta/views/target-512k --mm-encoder-only --dtype half --port 8001 \
     --served-model-name Qwen3.8-Flash-Next \
     --limit-mm-per-prompt '{"image": 128, "video": 1}' --media-io-kwargs '{"video": {"num_frames": 8}}' \
     --ec-transfer-config '{"ec_connector":"ECExampleConnector","ec_role":"ec_producer","ec_connector_extra_config":{"shared_storage_path":"/shared/ec"}}'

   # Proxy
   vllm epd-proxy --encode-servers-urls http://encoder-host:8001 \
     --decode-servers-urls http://inference-host:8000 --prefill-servers-urls none --port 9000
   ```

   With the shared-directory connector, `/shared/ec` must be one directory that both hosts see (for example over NFS) and that **both** processes can write: the inference server also creates entries when it looks one up. GPU encoders on another host can use `ECCPUConnector` with NIXL instead: see [Choosing the transfer](#choosing-the-transfer-shared-directory-or-nixl). CPU encoder instances have been tested with the shared-directory connector only.

## Choosing the transfer: shared directory or NIXL

The encoder hands its embeddings to the inference server through one of two connectors. Both are about equally fast: in our tests, the pause that a new image request causes in the streams already running was 422 ms with NIXL and 431 ms with the shared directory.

| | Shared directory (`ECExampleConnector`) | CPU memory with NIXL (`ECCPUConnector`, `ec_enable_nixl`) |
| --- | --- | --- |
| Needs | storage that both hosts can read and write, such as NFS | a network path between the two hosts that UCX can use |
| Memory | none beyond the file cache | a resident `ec_cpu_bytes` region on each side, plus process memory and a peak while large images are transferred |
| Upkeep | old entries accumulate and must be deleted | none |
| Encoders tested | GPU and CPU (PyTorch and libmtmd) | GPU |

**Choose NIXL when shared storage is hard to set up**: across hosts or sites without a common file system, or when you do not want to manage a directory that fills up. Its costs:

- **Host memory on both sides.** Each side keeps an `ec_cpu_bytes` region in shared memory for as long as it runs. On the inference server it must hold the encoder outputs of one request of the full context, plus those of the encoder cache tokens it keeps pinned (see [multimodal](multimodal.md)): a Flash-Next 512K consumer with an 8,192-token encoder cache needs about 2.54 GiB, whatever the number or size of the images. A 0.2.x setup with 2 GiB therefore stops at startup after upgrading, and lowering the image limit does not help: raise the consumer's `ec_cpu_bytes` (4 GiB, the default at 512K), or lower `--max-model-len` or `--encoder-cache-size`. The server refuses to start when the region is too small and gives the size it needs. We run the encoder with 8 GiB. The processes take up to about 2 GiB more, and the transfer of large images adds a short peak, more than 8 GiB in our tests. Leave this headroom under the container's memory limit. If it does not fit, make the Host KV store smaller, or `ec_cpu_bytes` as long as it stays above the size the consumer needs; we lowered Host KV from 115 to about 107 GiB for this.
- **A reachable network path.** Both hosts' UCX interfaces must reach each other: set `UCX_NET_DEVICES` to an interface on the shared network, not to a host-only bridge (otherwise the transfer fails with "No route to host"). The encoder announces its control address through `VLLM_EC_SIDE_CHANNEL_HOST` and `VLLM_EC_SIDE_CHANNEL_PORT`.
- **A pause on the first connection.** The first transfer, and the first one after the encoder restarts, waits while the two sides exchange their memory descriptors.
- **A larger encoder cache on the encoder.** With NIXL the encoder does not look up its own `ec_cpu_bytes` region to skip an image it has already encoded; it reuses an image only while the image is in its GPU encoder cache, whose size follows the encoder's `--max-num-batched-tokens`. At 8,192 tokens that cache holds about one large image, so the images of a multi-image request push each other out and are all encoded again on every request: in our tests with 16 MP images, a six-image request took 72–79 s, against 22 s with the shared directory. Start the encoder with `--max-num-batched-tokens 131072` or another value large enough for a request's images; the same request then took 21.9 s, with already-seen images encoded in about 0.2 s, for about 5 GB more GPU memory on an RTX 3090. The shared directory does not need this, since its encoder skips an image whose file already exists, and `serve-epd` always uses the shared directory.

**NIXL is not installed with ReVolta.** The public image and the `revolta` and `revolta-encoder` wheels do not include it. To use `ec_enable_nixl`, install it on both hosts yourself with `pip install nixl`. ReVolta imports `nixl._api`, which the `nixl` package provides; it picks the matching backend package (`nixl-cu12` or `nixl-cu13`) from the CUDA major version of the PyTorch in your environment. Installing `nixl-cu12` alone does not provide that module, and the connector then fails at startup.

The [proxy README](../examples/disaggregated/disaggregated_encoder/README.md) has the sizing rules and NIXL's open issues.

**The shared directory's costs**:

- **Shared storage that both instances can write.** A directory that one side cannot write stops that instance (see [Known limits](#known-limits)).
- **Cleanup.** Entries are not deleted while the instances run. Delete old ones on a schedule, for example every hour the entries older than a few hours; keep anything younger than your longest request, or that request fails. `serve-epd` uses a temporary directory and removes it when it exits.

## Encoder backends

The encoder instance has two ways to run the vision encoder. Both are selected on the encoder instance only; the inference server is the same.

| | PyTorch (default) | libmtmd |
| --- | --- | --- |
| Install | nothing extra | the `revolta-mtmd-libs` package, built from source for now: see [Installing libmtmd](#installing-libmtmd) |
| Select | nothing to set | `--mm-encoder-backend mtmd` on the encoder (with `serve-epd`: `--encoder-args='--mm-encoder-backend mtmd'`) |
| Runs on | NVIDIA GPUs with `revolta`; the CPU on Linux x86_64 and macOS arm64, computing in FP32 | Linux x86_64 with glibc 2.34 or later (CPU), macOS 14 or later on Apple Silicon (Metal) |
| Extra files | none | none to download: the first start writes a small vocabulary file and an F16 projector file from your checkpoint to `VLLM_CACHE_ROOT` |
| Precision | CPU: FP32, published in the serving dtype | the same class as V100 FP16 encoding |
| Connectors | all | shared directory only |

libmtmd is the multimodal library of [llama.cpp](https://github.com/ggml-org/llama.cpp). The optional `revolta-mtmd-libs` package carries its official prebuilt b12931 libraries unchanged (MIT license). Do not install `revolta-encoder` into the same environment as `revolta`: both provide the `vllm` package. On Debian and Ubuntu libmtmd also needs the system package `libgomp1`; the encoder names a missing system library at startup. Its precision, its limits and how to raise the image budget for it are in [Multimodal input limits](multimodal.md#libmtmd-for-cpu-encoder-only-instances).

The two backends produce embeddings that differ by a few percent, a difference of the same order as FP16 against FP32 encoding. On one of our test images, FP16 rounding of the input alone changes a single image token strongly, in V100 PyTorch FP16 as much as in libmtmd. For Hy4-flash, libmtmd uses the tanh approximation of GELU in the vision MLP, where the reference uses the exact function ([llama.cpp #33573](https://github.com/ggml-org/llama.cpp/issues/33573)).

### Installing libmtmd

`revolta-mtmd-libs` is on PyPI: `pip install revolta-mtmd-libs==0.12931.0` (the version follows the llama.cpp build, b12931). To build the wheel yourself from the official llama.cpp archive, use the script in the source checkout (the `ReVolta` directory of [Separate hosts](#separate-hosts); on a host with `revolta`, clone the same tag). The script checks the archive's SHA-256 against the pinned value. It works in an environment with `revolta-encoder` or with `revolta`:

```bash
mkdir llama-archive
curl -L -o llama-archive/llama-b12931-bin-ubuntu-x64.tar.gz https://github.com/ggml-org/llama.cpp/releases/download/b12931/llama-b12931-bin-ubuntu-x64.tar.gz
python tools/mtmd_libs/build.py llama-archive mtmd-wheels linux
pip install mtmd-wheels/revolta_mtmd_libs-0.12931.0-*.whl
```

On macOS arm64, download `llama-b12931-bin-macos-arm64.tar.gz` instead (same URL pattern) and pass `macos` as the last argument.

## How fast is a CPU or Mac encoder

Seconds to encode **one image** with the Qwen3.8 Flash-Next vision encoder, single request, libmtmd b12931 with the F16 projector (the PyTorch CPU backend is within about 5%: 7.7 s against 8.1 s for 1 MP on 16 EPYC threads). Hy4-flash takes about as long. NVIDIA rows are PyTorch FP16 measurements of the vision encoder alone.

| Encoder | 0.26 MP (512²) | 0.59 MP (768²) | 1 MP (1024²) | 2 MP (1440²) | 4 MP (2048²) |
| --- | ---: | ---: | ---: | ---: | ---: |
| NVIDIA V100 16 GB | 0.03 | | 0.17 | 0.54 | 2.0 |
| NVIDIA RTX 3090 | | | 0.11 | | 0.93 |
| NVIDIA RTX 5060 Ti | | | 0.16 | | 1.4 |
| Apple M1, Metal | 1.1 | 3.0 | 6.4 | 18 | 52 |
| Apple M1, CPU, 8 threads | 3.0 | 7.9 | 17 | 47 | 148 |
| AMD Ryzen 9 7950X3D, 32 threads | 1.3 | 3.2 | 6.2 | 15 | 43 |
| AMD Ryzen 9 7950X3D, 16 threads | 1.5 | 3.7 | 7.4 | 19 | 55 |
| AMD EPYC 7542 (VM), 32 threads | 0.93 | 2.5 | 5.3 | 13 | 40 |
| AMD EPYC 7542 (VM), 16 threads | 1.9 | 4.8 | 8.8 | 23 | 72 |
| AMD EPYC 7542 (VM), 8 threads | 3.2 | 8.2 | 17 | 46 | 132 |

How to read it:

- **An image becomes about one token per 1,024 pixels**: 0.26 MP is about 256 image tokens, 1 MP about 1,024. The inference server still prefills these tokens like text of the same length.
- **Time grows faster than the pixel count** within one image: from 1 MP to 4 MP, about 7–8 times on CPUs. Lowering the image size limit saves more than sending fewer images.
- **Several images add up**: four 1 MP images take about four times one. A video costs about as much as its frames as images: Qwen3.8 Flash-Next pairs consecutive frames, so half the frame count; Hy4-flash encodes every frame.
- **Threads help up to the number of physical cores**: 4 to 8 threads is about 1.8 times faster and 8 to 16 about 1.7 times. On the 32-core EPYC, 16 to 32 threads is another 1.7 times; on the 16-core Ryzen, 32 threads with SMT gain only 1.2 times over 16. Leave enough cores for the inference server.
- Times are for one request at a time. The encoder processes one batch at a time, so concurrent requests wait.

**Suggested image size limits for a CPU encoder**, from the table above (an Apple M1 with Metal is close to the 32-thread rows):

| Target time per image | 16 threads | 32 physical cores |
| --- | --- | --- |
| about 1 s | 0.15 MP (`max_pixels` 147,456, 384 × 384) | 0.25 MP (262,144, 512 × 512) |
| about 3 s | 0.4 MP (409,600, 640 × 640) | 0.6 MP (589,824, 768 × 768) |
| about 10 s | 1 MP (1,048,576, the default) | 1.5 MP (1,572,864) |

Set the limit in the inference server's options, for example `--engine-args='--config /data/revolta/engine.yaml --mm-processor-kwargs.images_kwargs.max_pixels=589824'` with `serve-epd` (one `--engine-args` holds all of the inference server's options); on separate hosts set the same value on both instances. On an NVIDIA encoder, 1 MP takes 0.1–0.2 s and needs no extra limit. With a separate encoder you can also raise the limit above the default: see [Raising media limits](../examples/disaggregated/disaggregated_encoder/README.md#raising-media-limits-with-a-separate-encoder).

## Tested platforms

| Encoder host | Status |
| --- | --- |
| NVIDIA GPU (V100, RTX 3090) with `revolta` | Tested with Flash-Next and Hy4-flash, shared directory and `ECCPUConnector` with NIXL. |
| CPU on the GPU host, `serve-epd --encoder-device cpu` | Tested end to end on one V100 with a small model of the same architecture: same output as the single server for text and images; PyTorch and libmtmd backends. Not yet tested with the full model on four GPUs. |
| Linux x86_64 CPU, `revolta-encoder` | Encoding tested with Flash-Next and Hy4-flash, PyTorch and libmtmd (AMD EPYC 7542); libmtmd speed also measured on an AMD Ryzen 9 7950X3D under WSL2. |
| macOS arm64 (Apple M1), `revolta-encoder` | Encoding tested with Flash-Next and Hy4-flash, PyTorch CPU and libmtmd Metal; not yet tested with a remote inference server. |
| Linux aarch64, Windows without WSL2, PyTorch for ROCm or Intel XPU | Not tested. Windows hosts can use WSL2 with the Linux package. |
| Other GPUs through Vulkan | Not supported: `revolta-mtmd-libs` does not include the Vulkan backend. In our tests an Intel UHD 730 and an AMD RX 6600 XT returned wrong results without an error through llama.cpp's Vulkan backend. Use the CPU. |

## Known limits

- **Media options must match on both instances.** The key omits server defaults. Python includes request-specific processing options in the key. Rust chat rejects nonempty per-request media options. `serve-epd` passes the inference server's options to the encoder. With metadata references the inference server sizes each item from the encoder's report. When the proxy sends the original media instead, instances started separately with different options can disagree: with the shared-directory connector, the inference server rejects an embedding whose row count does not match and fails that request with an error in its log; differences that keep the row count are not detected.
- **Media defaults changed in 0.3.0.** Flash-Next and Qwen4-35B-A3B now sample 8 video frames, resize a video to at most 4,194,304 pixels and pad an odd frame count before resizing, so the same video gives fewer rows than under 0.2.x. The embedding key does not include server defaults, so with the shared-directory connector an embedding stored by 0.2.x can be found again, and when its row count differs, that request keeps failing. Upgrade both instances together and start with an empty shared directory. Keeping the old frame count and pixel budget does not avoid this, because a video with an odd frame count is now resized differently. `serve-epd` creates a new directory at each start and is not affected.
- **The shared directory must be writable by both instances.** An instance that cannot write it stops when it has to create an entry there, for example when it looks up an embedding that is missing.
- **libmtmd does not support `--video-pruning-rate` above 0** for Flash-Next; the encoder refuses to start with it.
- **libmtmd works with the shared-directory connector only.** When it rejects an output (wrong token count, all zeros or non-finite values), it does not store it and the inference server fails that request; only the shared-directory connector ends such a request cleanly. Requests with the same embedding key keep failing until the encoder evicts the entry from its cache or restarts.
- **Leave host memory headroom for the CPU connector.** With `ECCPUConnector` (with or without NIXL), the inference server's container memory limit must leave room for its `ec_cpu_bytes` region and for the short peak while a large image is transferred, on top of the PLE table and any Host KV store.
- **The launcher does not restart processes.** `serve-epd` stops everything when one part exits; use a supervisor.
- The proxy's other limits, including NIXL and request batching, are listed in the [proxy README](../examples/disaggregated/disaggregated_encoder/README.md#known-limitations).

## See also

- [Multimodal input limits](multimodal.md): default image and video limits and how to change them
- [Proxy README](../examples/disaggregated/disaggregated_encoder/README.md): `vllm epd-proxy` options, dynamic registration and connectors
- [Support and known limits](known-limits.md)
