# ReVolta

**Stable, fast inference on multi-GPU NVIDIA V100 servers.**

ReVolta runs large language models on servers with four or more V100 32 GB GPUs and plenty of system memory. It is built on vLLM, so you start it with the usual `vllm` command and talk to it through the OpenAI-compatible API. The main model is Qwen3.8 Flash-Next (text, images and video) with a 512K-token context and eight concurrent requests. It works with NVLink, or with PCIe when all GPUs sit under one switch with P2P enabled; the profile detects which one you have and applies tuned settings by itself. Every release passes the same fixed tests on our own server, which runs ReVolta every day.

**You need:**

- Four or more V100 32 GB GPUs (validated on four), on NVLink or with all GPUs under one PCIe switch with P2P.
- 128 GiB of system memory recommended; 80 GiB is the smallest tested limit (0.1.0, KV offload off). For less, see the [experimental PLE disk option](https://github.com/Leonccaa/ReVolta/blob/main/docs/known-limits.md#whole-ple-table-on-disk-experimental).
- Linux x86-64 and an NVIDIA driver for CUDA 12.8.
- Docker with GPU support, or Python 3.12 with glibc 2.34 or newer.
- About 142 GB of disk for the default checkpoint.

## What is new in 0.3.3

**Current release: [0.3.3](https://github.com/Leonccaa/ReVolta/releases/tag/v0.3.3).** It adds one model and makes forced tool calls reliable. Qwen4-35B-A3B stays experimental.

- **Muse Glimmer 1.5 30B.** Text and image input, reasoning, tool calls and DFlash2 speculative decoding with the NVFP4 checkpoint on four V100 32 GB GPUs. In our test, one request decoded at 89–122 tok/s and eight requests at 366–380 tok/s in total. [Muse Glimmer 1.5](https://github.com/Leonccaa/ReVolta/blob/main/docs/muse-glimmer.md)
- **Forced tool calls.** `tool_choice` set to `required` or to a named function is now enforced in the model's own call format while it generates, for Qwen3 Coder, Qwen4, GLM 4.7, Hy4 and Muse Glimmer, on Chat Completions and Responses. [Forced tool calls](https://github.com/Leonccaa/ReVolta/blob/main/docs/configuration.md#forced-tool-calls)
- **Tool-call fixes.** GLM streaming no longer drops a one-line call without arguments or the closing brace after a number such as `19.90`, and parameters declared through `$ref` are returned with their declared type.

**Upgrading from 0.3.2:** no default changes for existing models. A forced call with the Qwen parsers is now written in the native format instead of JSON, so a string argument that contains `</function>` is cut off there. A streamed call to a named function now ends with `finish_reason` `stop`, as the non-streamed one does, and `include_reasoning: false` only hides the reasoning: a request with a JSON format still thinks first.

**Upgrading from 0.3.1:** also read the [0.3.2 release notes](https://github.com/Leonccaa/ReVolta/releases/tag/v0.3.2): on four PCIe V100s with peer access, Flash-Next's twin chunk limits change from 8,192 to 4,896 tokens with INT8 KV and 4,992 with FP16 KV, and the compact Host KV directory is on; `--prefill-lane-config '{"compact_buffers": false}'` restores the previous layout. The smaller chunks leave more room for the KV cache but make very long prefills slower: in our acceptance runs, a 945K-token prompt reached first output in 312 s instead of 274 s, four 200K-token prompts sent together took 4 to 16 s longer, and a 64K-token prompt about 2% longer. `--prefill-lane-config '{"chunk_tokens": 8192, "chunk_tokens_full": 8192}'` keeps the previous chunk limits. For Qwen4-35B-A3B NVFP4, `--prefill-lane-config '{"twin_pipeline": false}'` restores the single runner for decode-heavy workloads. NVLink systems keep their defaults.

**Upgrading from 0.3.0:** also read the [0.3.1 release notes](https://github.com/Leonccaa/ReVolta/releases/tag/v0.3.1): a Qwen model started without `--speculative-config` now runs with MTP when its checkpoint has a draft layer, and the twin pipeline for Flash-Next is on by default; `--prefill-lane-config '{"twin_pipeline": false}'` turns it off.

**Upgrading from 0.2.1:** five old `REVOLTA_*` environment variable names are removed and are now ignored without a message. If you used one to turn a feature off, set its new name instead, or the feature is back on. 41 older `VLLM_DFLASH_*` variables, mostly DDTree and debugging switches, are removed too and have no replacement. The list is in [Configuration](https://github.com/Leonccaa/ReVolta/blob/main/docs/configuration.md#removed-in-030) and the [release notes](https://github.com/Leonccaa/ReVolta/releases/tag/v0.3.0).

## At a glance

| ReVolta 0.2.0 | 4 × V100 32 GB PCIe, one switch with P2P, 200 W | 4 × V100-SXM2 32 GB NVLink, 300 W |
| --- | ---: | ---: |
| Single request, real prompts (coding) | 168 tok/s (217) | **194 tok/s (245)** |
| 4 / 8 requests at once, real prompts | 341 / 452 tok/s | 8 requests: **812 tok/s**¹ |
| Cold prefill, 32K prompt | 3,787 tok/s (8.5 s) | **7,892 tok/s (4.2 s)** |
| GPU KV pool, MTP / DFlash2 | 1.19M / **1.85M** tokens | 1.31M / 1.78M tokens |
| Host KV pool, 98 GiB of RAM | **7.33M tokens** | **7.33M tokens** |
| 512K sessions running at once | 2–3 with GPU KV, **8** with Host KV | 2–3 with GPU KV, **8** with Host KV |
| GSM8K / MMLU | 90.0% / 87.7% | 90.5% / 88.0% |

These are the 0.2.0 measurements; the 0.3.0 release did not repeat this table. Single request: median decode speed over 97 sampled prompts, with the coding prompts in brackets. ¹ Measured with a different tool, on a 0.2.0 development build. Conditions and every configuration: [Performance](https://github.com/Leonccaa/ReVolta/blob/main/docs/performance.md#real-prompt-speed).

**Host KV** keeps every session's full K/V history in system memory; the GPU keeps the model, the attention index and the pages it reads right now. Flash-Next's sparse attention reads only a few past tokens each step, so this costs just 2–4 ms per decode step, and eight 512K sessions run at once instead of two or three. An optional SSD keeps the history across restarts. [Host KV](https://github.com/Leonccaa/ReVolta/blob/main/docs/host-kv.md)

![Host KV: the GPU keeps the model, the attention index and hot pages; RAM keeps the full K/V history of every session; an optional SSD keeps pages across restarts](https://raw.githubusercontent.com/Leonccaa/ReVolta/main/docs/images/host-kv.svg)

## Models

| Model | Status | Weights | Speculative decoding | GPUs |
| --- | --- | --- | --- | --- |
| Qwen3.8 Flash-Next (text, image, video) | Supported; the release tests run on it | AWQ g32, NVFP4 (standard, NVIDIA FP4-Local) | MTP or DFlash2, with dynamic draft length | 4 × V100 32 GB, TP4 |
| Hy4-flash (text, image, video) | Supported since 0.2.1 | AWQ, NVFP4 | DFly2 | 4 × V100 32 GB, TP4 |
| Muse Glimmer 1.5 30B (text, image; video off by default) | Supported since 0.3.3 | NVFP4 | DFlash2, with dynamic draft length | 4 × V100 32 GB, TP4 |
| Qwen4-35B-A3B (text, image) | Experimental | FP8, NVFP4 | MTP or DFlash2 | TP4; also TP2, and NVFP4 on one 32 GB card |

KV cache: GPU KV in INT8 by default, optionally with CPU memory and an SSD for evicted prefixes, or Host KV. The exact tested combinations, and what is not tested, are in [Support and known limits](https://github.com/Leonccaa/ReVolta/blob/main/docs/known-limits.md).

The source tree also includes experimental [Mistral 5 Nano 95B-A7B](https://github.com/Leonccaa/ReVolta/blob/main/docs/mistral5-nano.md) support for text and images. The TP4 setup uses native MXFP4 experts, MTP and a separately built SM70 extension.

Tested Qwen3.8 Flash-Next checkpoints:

| Checkpoint | Download | PLE table in host memory | Quality vs its BF16 parent: KL ↓ / top-1 ↑ |
| --- | ---: | ---: | ---: |
| [Uncensored AWQ g32](https://huggingface.co/leoncca/Qwen3.8-Flash-Next-Uncensored-AWQ-g32) **(recommended; the reference setup)** | 142 GB, MTP draft included | 48 GiB | 0.0214 / 97.1% |
| [Base AWQ g32](https://huggingface.co/leoncca/Qwen3.8-Flash-Next-AWQ-g32) | 142 GB, MTP draft included | 48 GiB | 0.0207 / 97.1% |
| [Standard NVFP4](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4) | 135 GB + 5 GB draft pack | 48 GiB | 0.0303 / 96.4% |
| [NVIDIA FP4-Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local) | 102 GB, MTP layer built in | **27 GiB** | 0.0380 / 95.9% |

The PLE tables stay in host memory by default. Quality is measured against each checkpoint's own BF16 parent ([method](https://github.com/Leonccaa/ReVolta/blob/main/docs/performance.md#quality-measurements)); preparation and test status are in [Checkpoints](https://github.com/Leonccaa/ReVolta/blob/main/docs/checkpoints.md).

## Quick start

1. Pull the image, or install the package (the Python import and the CLI stay `vllm`):

   ```bash
   docker pull ghcr.io/leonccaa/revolta:0.3.3
   # or, in a Python 3.12 virtual environment:
   pip install revolta==0.3.3   # the first start also needs the CUDA 12.8 Toolkit (nvcc)
   ```

2. Download the checkpoint and make its 512K views with [step 2 of Getting started](https://github.com/Leonccaa/ReVolta/blob/main/docs/getting-started.md#2-download-the-checkpoint-and-make-512k-views).
3. Launch with the reference command in [Getting started](https://github.com/Leonccaa/ReVolta/blob/main/docs/getting-started.md#4-launch) (pip) or its [Docker command](https://github.com/Leonccaa/ReVolta/blob/main/docs/getting-started.md#docker). The first start takes about 10–15 minutes (weights, PLE table, compilation).
4. Check that the server answers: `curl http://localhost:8000/v1/models` lists the model.

For another checkpoint, follow its [preparation guide](https://github.com/Leonccaa/ReVolta/blob/main/docs/checkpoints.md).

<a id="moved-sections"></a><a id="measurements"></a><a id="checkpoints-kv-scales-and-mtp-drafts"></a><a id="dflash2-speculative-decoding-optional"></a><a id="kv-offload-modes"></a><a id="weight-and-kv-formats"></a><a id="standard-nvfp4"></a><a id="performance"></a><a id="quality-measurements"></a><a id="support-and-known-limits"></a><a id="support-matrix"></a><a id="reporting-issues"></a>

## Documentation

| I want to… | Read |
| --- | --- |
| Install and launch the reference configuration | [Getting started](https://github.com/Leonccaa/ReVolta/blob/main/docs/getting-started.md) |
| Choose and prepare a checkpoint, and choose the KV format | [Checkpoints and KV formats](https://github.com/Leonccaa/ReVolta/blob/main/docs/checkpoints.md) |
| Choose between MTP and DFlash2, or set the number of draft tokens | [Speculative decoding](https://github.com/Leonccaa/ReVolta/blob/main/docs/speculative-decoding.md), [DFlash2](https://github.com/Leonccaa/ReVolta/blob/main/docs/dflash2.md), [Dynamic speculative decoding](https://github.com/Leonccaa/ReVolta/blob/main/docs/dynamic-speculative-decoding.md) |
| Understand Host KV, or keep prefixes in CPU memory or on disk | [Host KV](https://github.com/Leonccaa/ReVolta/blob/main/docs/host-kv.md), [KV offload](https://github.com/Leonccaa/ReVolta/blob/main/docs/kv-offload.md) |
| Look up launch options, environment variables and memory budgets | [Configuration](https://github.com/Leonccaa/ReVolta/blob/main/docs/configuration.md) |
| Compare measured speed, KV capacity and quantization quality | [Performance](https://github.com/Leonccaa/ReVolta/blob/main/docs/performance.md) |
| Check the support scope and known limitations | [Known limits](https://github.com/Leonccaa/ReVolta/blob/main/docs/known-limits.md) |
| Set image and video limits, or run the vision encoder separately | [Images and video](https://github.com/Leonccaa/ReVolta/blob/main/docs/multimodal.md), [Separate vision encoder](https://github.com/Leonccaa/ReVolta/blob/main/docs/encoder-disaggregation.md) |
| Understand the prefill lane | [Prefill lane](https://github.com/Leonccaa/ReVolta/blob/main/docs/prefill-lane.md) |
| Run Hy4-flash, Muse Glimmer 1.5 or Qwen4-35B-A3B | [Hy4-flash](https://github.com/Leonccaa/ReVolta/blob/main/docs/hy4-flash.md), [Muse Glimmer 1.5](https://github.com/Leonccaa/ReVolta/blob/main/docs/muse-glimmer.md), [Qwen4-35B-A3B](https://github.com/Leonccaa/ReVolta/blob/main/docs/qwen4-35b-a3b.md) |
| Watch a running service, or see what the anonymous usage report contains | [Dashboard](https://github.com/Leonccaa/ReVolta/blob/main/docs/dashboard.md), [Usage statistics](https://github.com/Leonccaa/ReVolta/blob/main/docs/usage-stats.md) |

## Known limits

- **Scope.** Only four-GPU setups are tested, apart from Qwen4-35B-A3B (experimental), which also runs on one 32 GB card and, in a smoke test, on two cards limited to a 16 GB budget. Qwen3.8 Flash-Next on 16 GB cards, TP8 and other GPU counts are untested. Only SM70 is built (not other GPUs, ROCm, CPU, XPU, TPU or GGUF), except for the [separate vision encoder](https://github.com/Leonccaa/ReVolta/blob/main/docs/encoder-disaggregation.md), which can run on a CPU or a Mac.
- **Reproducibility.** A single greedy request is reproducible bit for bit with a fixed configuration; with 2–8 concurrent requests, greedy outputs can change between runs.
- **Host memory.** The whole PLE table is pinned in host memory by default (about 48 GiB for AWQ and standard NVFP4, 27 GiB for FP4-Local); if it does not fit, startup stops and reports the required and available memory.
- **DFlash2 depends on the workload.** English and code gain the most, Chinese is often faster with MTP4; see [Choosing a method](https://github.com/Leonccaa/ReVolta/blob/main/docs/speculative-decoding.md#choosing-a-method).
- **Prefill lane.** On an idle server one long prompt is not faster with the lane. If the start-up log says `Prefill lane disabled`, start with `--prefill-lane-config '{"enabled": false}'`, or long prompts prefill more slowly ([#670](https://github.com/Leonccaa/ReVolta/issues/670)). See [Prefill lane](https://github.com/Leonccaa/ReVolta/blob/main/docs/prefill-lane.md).

The complete list and the test boundaries are in [Support and known limits](https://github.com/Leonccaa/ReVolta/blob/main/docs/known-limits.md). There is no GPU CI; releases are checked on the reference machine.

## Project direction

ReVolta focuses on dependable daily service on V100. Releases check output correctness, long-context retrieval, concurrent use, cache recovery and speed on the reference machine.

After 0.3.3, work continues on faster decoding with several concurrent requests, wider testing of the prefill lane and further tuning for NVLink systems. Longer-term work includes lower host-memory use and fewer runtime dependencies. There are no release dates.

## Getting help

Use [GitHub Issues](https://github.com/Leonccaa/ReVolta/issues). Include the launch command, relevant environment, ReVolta version, model revision, host or container memory limits, offload settings, `nvidia-smi topo -m`, and the `ReVolta profile` and `SM70 interconnect=` log lines. Remove credentials. Report security issues through GitHub private vulnerability reporting.

Reports from NVLink V100 owners are especially welcome; share measured results with the [test results template](https://github.com/Leonccaa/ReVolta/issues/new?template=test_results.md). Thanks to [@jttdev](https://github.com/jttdev), [@That80-20](https://github.com/That80-20) and [@vincentyan2023](https://github.com/vincentyan2023) for sharing their results ([#2](https://github.com/Leonccaa/ReVolta/issues/2), [#38](https://github.com/Leonccaa/ReVolta/issues/38), [#37](https://github.com/Leonccaa/ReVolta/issues/37)).

For project status and development background, read the [pinned overview (#1)](https://github.com/Leonccaa/ReVolta/issues/1). See [CONTRIBUTING.md](https://github.com/Leonccaa/ReVolta/blob/main/CONTRIBUTING.md) before preparing a contribution, and the [support scope](https://github.com/Leonccaa/ReVolta/blob/main/.github/SUPPORT.md) for supported versions.

## Building from source

See [BUILDING.md](https://github.com/Leonccaa/ReVolta/blob/main/BUILDING.md). Builds use Docker BuildKit, CUDA 12.8 and SM70 only; CUDA 13 cannot compile SM70. No GPU is needed to compile. Debug symbols are published separately.

## License and acknowledgements

ReVolta's engine code and project changes are licensed under the [Apache License 2.0](https://github.com/Leonccaa/ReVolta/blob/main/LICENSE), except for third-party files that state another license. [NOTICE](https://github.com/Leonccaa/ReVolta/blob/main/NOTICE) lists component attributions and known source-history gaps. [LICENSES/](https://github.com/Leonccaa/ReVolta/blob/main/LICENSES/README.md) contains the upstream license texts with their source revisions. Model weights have their own licenses; see each model card.

ReVolta is built on [1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM), a V100-focused fork of [vLLM](https://github.com/vllm-project/vllm), so the `vllm` command, its options and its OpenAI-compatible API work as usual. Thanks to the vLLM and 1Cat-vLLM contributors, and to the authors of the attention, quantization, communication and GPU kernel components included here (see NOTICE).

NVIDIA, Volta and Tesla are trademarks of NVIDIA Corporation and are used here only to identify hardware. ReVolta is not affiliated with or endorsed by NVIDIA.
