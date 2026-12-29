# Qwen4-35B-A3B

This page shows how to serve [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on four V100 32 GB GPUs, with text and image input. Two GPUs and, with the NVFP4 checkpoint, [one 32 GB GPU](#one-32-gb-card-tp1) are also covered.

**Status.** Experimental from 0.2.2rc1. The model uses the architecture Qwen3.8 Flash-Next introduced, at smaller dimensions, and runs on the same implementation with Model Runner V2. From 0.2.2rc2 it has its own SM70 kernels for decode and prompt processing, covering verification batches of up to 64 rows (16 concurrent requests), and with MTP or DFlash2 the ReVolta profile selects them without any extra option. The configuration on this page (FP8 checkpoint with the BF16 MTP layer, MTP) was validated on 4 × Tesla V100-PCIE-32GB at TP4 with a functional smoke test (text, reasoning split and every way of turning thinking off, streamed and non-streamed tool calls on Chat Completions and Responses, one and several images, 4, 8 and 16 concurrent requests, retrieval from a long prompt, prefix caching), 30 GSM8K problems at 1, 8 and 16 requests and three log-likelihood texts, and on four V100-SXM2 cards with NVLink. There is no quality benchmark against a BF16 reference yet, and video input was not tested.

## Checkpoints

| Checkpoint | Weights per GPU (TP4), as loaded | KV pool, INT8 / FP16 | Notes |
|---|---|---|---|
| [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | 8.9 GiB | 2.70 / 1.52 million tokens (prefill lane off) | Third-party quantization with the Skinny NVFP4 expert kernels; the only one that leaves room on 16 GB cards. Not measured on the final build of 0.2.2rc2. |
| [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) with the BF16 MTP layer (below) | 12.3 GiB | 1.94 million tokens (INT8) with the prefill lane on (the default), 2.23 million with it off | The configuration on this page. The routed experts and the n-gram table are FP8; the rest is BF16 and runs as FP16; the MTP experts are quantized to Q8_0 at load (204 MiB per GPU). |
| [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 17.7 GiB | not measured in this release | BF16, served as FP16. It has no SM70 expert kernels of its own and is much slower. |

The KV pools are for four 32 GB cards at `--gpu-memory-utilization 0.90`. The [prefill lane](prefill-lane.md), on by default from 0.3.0, takes its memory from the KV cache: about 1.6 GiB per GPU with FP8 at TP4 (its start-up log line `Prefill lane takes X GiB from the KV cache` gives the amount). It was not measured with NVFP4.

V100 has no FP8 or FP4 units, so FP8 and NVFP4 weights run with FP16 activations. The sizes include the packed copies the SM70 kernels keep next to the weights. The n-gram table stays in pinned host memory (about 19 GiB for the quantized checkpoints).

## Prepare the checkpoint

The validated configuration serves the FP8 checkpoint with the MTP layer of the BF16 release. The FP8 release stores the MTP routed experts as block FP8, and the engine quantizes MTP experts to Q8_0 on V100, so they would be quantized twice; with the BF16 MTP tensors and the MTP experts marked as not converted, they are quantized once. The same view carries the compatibility tokenizer (`tokenizer-compat/`, a regular Hugging Face tokenizer with a Jinja template) with the reasoning and tool-call tags not flagged as special, so that the existing Qwen3 parsers see them, and a two-line addition to its template that maps the OpenAI effort names. Weights are hard links, so the view costs no extra disk.

Download the whole FP8 release, and from the BF16 release only the index, the shards that hold the `mtp.*` tensors (three at the tested revision; the script checks the index), the compatibility tokenizer and the two processor configs:

```bash
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir fp8
hf download Qwen/Qwen4-35B-A3B --local-dir bf16 \
  --include "model.safetensors.index.json" --include "tokenizer-compat/*" \
  --include "preprocessor_config.json" --include "video_preprocessor_config.json" \
  --include "model-00031-of-00033.safetensors" \
  --include "model-00032-of-00033.safetensors" \
  --include "model-00033-of-00033.safetensors"
```

Then build the view in a new directory on the same file system:

```python
import json, os, shutil, struct

fp8, bf16, out = "fp8", "bf16", "qwen4-fp8-mtpbf16"
TAG_IDS = ("248058", "248059", "248066", "248067", "248068", "248069")

def tensors(path):
    with open(path, "rb") as fh:
        h = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
    h.pop("__metadata__", None)
    return h

fidx = json.load(open(f"{fp8}/model.safetensors.index.json"))["weight_map"]
bidx = json.load(open(f"{bf16}/model.safetensors.index.json"))["weight_map"]
missing = sorted({f for n, f in bidx.items() if n.startswith("mtp.")
                  and not os.path.exists(f"{bf16}/{f}")})
assert not missing, f"download these BF16 shards first: {missing}"
os.makedirs(out)
weight_map, linked, total = {}, {}, 0
for src, idx, keep, prefix in ((fp8, fidx, False, ""), (bf16, bidx, True, "bf16mtp-")):
    for name, f in sorted(idx.items()):
        if name.startswith("mtp.") != keep:
            continue
        if (src, f) not in linked:
            dst = prefix + f
            os.link(f"{src}/{f}", f"{out}/{dst}")
            linked[(src, f)] = (dst, tensors(f"{src}/{f}"))
        dst, hdr = linked[(src, f)]
        b, e = hdr[name]["data_offsets"]
        weight_map[name], total = dst, total + e - b
json.dump({"metadata": {"total_size": total}, "weight_map": weight_map},
          open(f"{out}/model.safetensors.index.json", "w"), indent=1)

cfg = json.load(open(f"{fp8}/config.json"))
cfg["quantization_config"]["modules_to_not_convert"].append("mtp.layers.0.mlp.experts")
json.dump(cfg, open(f"{out}/config.json", "w"), indent=2)
shutil.copy(f"{fp8}/generation_config.json", out)

tok = f"{bf16}/tokenizer-compat"
for f in ("vocab.json", "merges.txt"):
    shutil.copy(f"{tok}/{f}", out)
anchor = "{%- set reasoning_effort = reasoning_effort | default(none) -%}\n"
add = ("{%- set reasoning_effort = {'none': 'off', 'minimal': 'low', 'medium': 'high', "
       "'max': 'xhigh'}.get(reasoning_effort, reasoning_effort) -%}\n")
template = open(f"{tok}/chat_template.jinja").read()
assert template.count(anchor) == 1, "template revision changed"
open(f"{out}/chat_template.jinja", "w").write(template.replace(anchor, anchor + add))
tj = json.load(open(f"{tok}/tokenizer.json"))
for t in tj["added_tokens"]:
    if str(t["id"]) in TAG_IDS:
        t["special"] = False
json.dump(tj, open(f"{out}/tokenizer.json", "w"), ensure_ascii=False)
tc = json.load(open(f"{tok}/tokenizer_config.json"))
tags = {tc["added_tokens_decoder"][i]["content"] for i in TAG_IDS}
for i in TAG_IDS:
    tc["added_tokens_decoder"][i]["special"] = False
tc["additional_special_tokens"] = [t for t in tc["additional_special_tokens"] if t not in tags]
json.dump(tc, open(f"{out}/tokenizer_config.json", "w"), ensure_ascii=False, indent=2)
for f in ("preprocessor_config.json", "video_preprocessor_config.json"):
    p = json.load(open(f"{bf16}/{f}"))
    p.pop("auto_map", None)
    p["processor_class"] = "Qwen3VLProcessor"
    json.dump(p, open(f"{out}/{f}", "w"), indent=2)
```

The view holds 62,796 FP8-checkpoint tensors and 31 BF16 MTP tensors (56.8 GiB indexed). The startup log reports `Defaulting SM70 Qwen4Exp MTP routed experts to Q8_0`.

## Launch

```bash
vllm serve /path/to/qwen4-fp8-mtpbf16 \
  --trust-remote-code \
  --tokenizer /path/to/fp8 \
  --tokenizer-mode qwen4 \
  --served-model-name Qwen4-35B-A3B \
  --dtype half \
  --tensor-parallel-size 4 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 131072 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 8192 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --prefix-cache-retention-interval 0 \
  --mamba-cache-mode align \
  --no-language-model-only \
  --limit-mm-per-prompt '{"image": 128, "video": 1}' \
  --media-io-kwargs '{"video": {"num_frames": 8}}' \
  --compilation-config '{"mode": 3, "cudagraph_mode": "FULL_AND_PIECEWISE"}' \
  --structured-outputs-config '{"backend": "xgrammar"}' \
  --seed 0 \
  --attention-backend FLASH_ATTN_V100 \
  --prefill-pressure-token-budget 1024 \
  --prefill-pressure-threshold 1 \
  --long-prefill-token-threshold 0 \
  --mixed-prefill-step-latency-ms 0 \
  --kernel-config '{"ple_disk_cascade": false}' \
  --shutdown-timeout 30 \
  --sanitize-control-tokens \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --default-chat-template-kwargs '{}' \
  --enable-prompt-tokens-details \
  --sse-keep-alive-interval 15 \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3, "draft_sample_method": "greedy", "attention_backend": "FLASH_ATTN_V100", "num_speculative_tokens_per_batch_size": [[1, 1, 3], [2, 4, 2], [5, 16, 1]]}' \
  --host 0.0.0.0 --port 8000
```

The command above defaults to Python. To test the experimental [Rust frontend](configuration.md), set `VLLM_USE_RUST_FRONTEND=1` and install `ffmpeg` and `ffprobe` for video. Keep both `--tokenizer-mode qwen4` and [`--sanitize-control-tokens`](configuration.md#chat-control-tokens-and-the-reasoning-end-of-turn-mask). The native renderer always encodes client text separately from template controls. Use Python if you need this flag with the Hugging Face entry below. CPU tests covered both tokenizers and a separate vision encoder. A four-V100 FP8 comparison omitted the sanitization flag and used the native tokenizer, local vision encoding and `--chat-template-content-format openai` on both frontends. The Python run used a 1 GiB LRU processor cache and the Rust run used 1 GiB of shared memory. Both reused visual encodings when the text prefix changed.

For [automatic frontend selection](configuration.md#api-server) with the native tokenizer, set `VLLM_USE_RUST_FRONTEND=auto` and add `--mm-processor-cache-type shm --mm-processor-cache-gb 1`. Keep `--tokenizer-mode qwen4` explicit. With DCP1 the frontend accepts TP2 or TP4 for FP8 and TP1, TP2 or TP4 for NVFP4. The Hugging Face launch below stays on Python in automatic mode.

The command uses the native entry: the checkpoint's own tokenizer and chat encoder, which Qwen recommends. `--tokenizer` points to the FP8 release downloaded above (`fp8`), whose root holds the native tokenizer and encoder files; the view carries only the compatibility tokenizer, and without `--tokenizer` chat requests fail with "requires native chat encoding". The native tokenizer is remote code and needs `--trust-remote-code` and `tiktoken` (installed with ReVolta). Without `--tokenizer-mode`, this architecture selects `qwen4` automatically. The other checkpoints run with the same command; point `--tokenizer` at a Qwen4-35B-A3B release whose root holds the native tokenizer files.

Earlier release candidates recommended the Hugging Face entry, the compatibility tokenizer with the Qwen3 parsers, because until 0.2.2rc3 the native entry was covered by CPU tests only. On the 0.2.2rc3 image (TP4, the FP8 view above, MTP, INT8 KV, four PCIe V100 32GB) the two entries gave the same token IDs for seven prompts (Chinese, English with a system message, multi-turn, thinking off, tool definitions, a tool result and code), the same greedy outputs and the same parsed tool calls. With the native entry, the functional smoke test passed 19 of 19, GSM8K gave 29 of 30 at 1, 8 and 16 requests, and decode ran at the same speed (183 / 938 / 1,236 tokens per second at 1 / 8 / 16 requests).

The Hugging Face entry remains an alternative. Replace the three tokenizer lines and the two parser lines with:

```bash
  --tokenizer-mode hf \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
```

With the view prepared above it needs neither `--tokenizer` nor `--trust-remote-code`; the speeds on this page were measured with it. With the NVFP4 checkpoint, the FP8 checkpoint as released or the BF16 checkpoint, add `--tokenizer /path/to/checkpoint/tokenizer-compat --trust-remote-code`. `--tokenizer` selects the compatibility tokenizer and its Jinja template for chat; the image processor the engine builds at startup still loads the tokenizer at the checkpoint root, which in these releases is the native `Qwen4Tokenizer` and needs `--trust-remote-code`. The checkpoint's unmodified compatibility template rejects the OpenAI effort names (see Thinking).

- **Sampling.** The server reads `temperature=1.0, top_p=0.95, top_k=20` from the checkpoint's `generation_config.json`; requests that do not set them use them.
- **Model runner and scheduling.** Qwen4-35B-A3B runs on Model Runner V2, which is selected automatically. With MTP it schedules asynchronously by default; pass `--no-async-scheduling` to compare.
- **KV cache.** On V100 the engine stores the main KV cache as INT8 by default for this architecture. Pass `--kv-cache-dtype float16` to keep it in FP16; the pool then holds about 0.56 times the tokens (table above). FP16 KV was not measured on the final build of 0.2.2rc2. `auto` resolves to INT8.
- **What the profile turns on.** With MTP the startup line `ReVolta profile {...}` lists every route the profile selected for this model and its source. A value you give explicitly always wins; see [the configuration reference](configuration.md).

### Settings to keep

The speeds on this page were measured with the command above, and most of its options decide which kernels run. A deployment that changes them is usually slower and is not comparable with these figures. Keep the following as shown unless you are measuring the difference:

- **Scheduling.** No `--no-async-scheduling` with MTP: MTP schedules asynchronously by default, and synchronous scheduling was about 6% slower at one request on PCIe (an earlier build of 0.2.2rc2). DFlash2 is the exception and needs it (see DFlash2).
- **Speculative decoding.** The explicit MTP3 configuration above matches the [automatic MTP](#mtp) settings for 16 requests.
- **Kernels and graphs.** `--dtype half`, `--tensor-parallel-size 4`, `--attention-backend FLASH_ATTN_V100`, `--compilation-config '{"mode": 3, "cudagraph_mode": "FULL_AND_PIECEWISE"}'` and `--kernel-config '{"ple_disk_cascade": false}'` without further keys.
- **Prompt scheduling.** `--max-num-batched-tokens 8192`, `--enable-chunked-prefill`, `--prefill-pressure-token-budget 1024`, `--prefill-pressure-threshold 1`, `--long-prefill-token-threshold 0` and `--mixed-prefill-step-latency-ms 0`.
- **Checkpoint.** The view prepared above. The FP8 release as published quantizes the MTP experts twice (see Prepare the checkpoint).
- **Environment.** No `VLLM_SM70_*` or `VLLM_1CAT_*` variables beyond those the image sets. In particular, leave `VLLM_SM70_INTERCONNECT` unset: the automatic detection selects the NVLink paths. Where NVML cannot report links that are there (for example a Slurm job that hands the GPUs over through a device cgroup, where `nvidia-smi topo -m` shows no `NV#` entries for them), that variable set to `nvlink` selects the same paths (experimental, not yet run on such a host); see [NVLink TP4 auto-configuration](configuration.md#nvlink-tp4-auto-configuration).

These can be changed for the deployment: `--max-model-len` (validated up to 131072 with the GPU KV cache; [Host KV](#host-kv) was run at 262144), `--gpu-memory-utilization` (it sets the KV pool), `--max-num-seqs` 8 or 16 with the matching schedule, the model name, host, port and API key, `--limit-mm-per-prompt`, `--enable-prefix-caching`, the tool and reasoning parsers, and `--default-chat-template-kwargs` (thinking changes which schedule is fastest, see MTP). `--kv-cache-dtype float16` holds about 0.56 times the tokens and was not measured on the final build of 0.2.2rc2.

After startup, check the log for:

- `ReVolta profile {...}`: the routes the profile selected, each with its source. A value you set explicitly shows `"source": "explicit"`.
- `Asynchronous scheduling is enabled.` (MTP).
- `Prepared N Qwen4 SM70 fused checkpoint-FP16 HC modules`.
- `GPU KV cache size`: about the pool in the checkpoint table for 32 GB cards at `--gpu-memory-utilization 0.90`, with the lane on or off as in the table.
- `Prefill lane ready` and `Prefill lane takes X GiB from the KV cache`, or `Prefill lane disabled: <reason>` when the lane turned itself off.
- On NVLink machines: `SM70 interconnect=nvlink source=auto; NVML: NVLink=True; P2P: driver all peers=passed; group consensus passed` and `SM70 HC LL enabled: six direct NVLink pairs and peer atomics`. With a declared mesh the first line reads `source=env:nvlink`, and its NVML part shows what NVML reported (`NVLink=False` or a failed query) rather than `NVLink=True`; the second reads `SM70 HC LL enabled: declared NVLink and peer atomics`.

### Thinking

- Qwen4 is meant to think by default (`reasoning_effort="high"`), while ReVolta's server default turns thinking off. Start the server with `--default-chat-template-kwargs '{}'` as above: the empty object removes that default and leaves the decision to the chat template, which thinks when the request says nothing. Do not use `'{"enable_thinking": true}'` as the server default (the 0.2.2rc1 notes recommended it): a request that turns thinking off with `chat_template_kwargs: {"reasoning_effort": "off"}`, as the model card shows, is then rejected with HTTP 400, because the template refuses `enable_thinking=true` together with `reasoning_effort=off`. With thinking off, tool calling was unreliable in our tests: on a Chinese prompt the model wrote a made-up tool result instead of calling the tool in 2 of 5 runs.
- The model supports the effort levels `xhigh`, `high`, `low` and `off`. The native entry also accepts the OpenAI names and maps `none` to `off`, `minimal` to `low`, `medium` to `high` and `max` to `xhigh`. So does the view prepared above. The checkpoint's unmodified compatibility template does not: with it, `reasoning_effort` set to `none`, `minimal`, `medium` or `max` is rejected with HTTP 400; use `chat_template_kwargs: {"enable_thinking": false}` to turn thinking off there.
- Qwen recommends `temperature=1.0, top_p=0.95, top_k=20` with thinking (the checkpoint's defaults, which the server applies) and `temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5` without.

### MTP

With the [serving profile](speculative-decoding.md#automatic-mtp), omitting `--speculative-config` selects greedy MTP3 on the BF16 checkpoint, RadixArk NVFP4 and the [FP8 view with BF16 MTP experts](#prepare-the-checkpoint). The original FP8 checkpoint needs that view for automatic MTP. To disable speculative decoding, pass `--speculative-config '{}'`.

The automatic schedule stops at `--max-num-seqs` (default 8) and keeps one draft per request above four. For four requests it is `[[1,1,3],[2,4,2]]`. The TP2 NVFP4 default also sets `use_local_argmax_reduction` to `false` to save memory. If you specify MTP3 yourself, include the schedule to get dynamic widths.

The checkpoints include an MTP layer; no separate draft model is needed. The best number of drafts depends on the concurrency and on whether the requests think. The schedule in the command above is the one measured best for thinking requests (the server default with `--default-chat-template-kwargs '{}'`): 3 drafts for one running request, 2 for 2 to 4 and 1 for 5 to 16. For a deployment that turns thinking off for every request, use 1 draft at every concurrency: `"num_speculative_tokens": 1` without a schedule.

Keep `num_speculative_tokens` at 3 with this schedule. A round that uses the maximum runs all its draft steps as one CUDA graph (the ReVolta profile turns this on for this model), and on a coding request with a 3,858-token prompt that round decodes at about 305 tokens per second, against about 270 when the same rounds replay one graph per draft step (measured with `VLLM_SM70_MTP_DRAFT_SINGLE_GRAPH=0`; a larger maximum makes 3-draft rounds narrower, which also replays one graph per step).

How the schedule was chosen: FP8 weights, a sweep of 1 to 4 drafts at 1, 2, 3, 4, 6, 8, 12 and 16 concurrent requests on thinking coding requests with a 4K-token repository context, thinking GSM8K problems and short non-thinking essays, then normal starts of the candidate schedules. With thinking, 2 drafts beat 1 by 3 to 13% at 1 to 4 requests and above 4 requests 1 draft was best. At one request, 3 drafts in one graph per round decoded thinking GSM8K problems at 300.5 tokens per second and the coding request at 305, against 292.6 and 266 with 2 drafts; at four requests, 2 drafts decoded at 548 against 492 with 3. Without thinking, 1 draft was best at every concurrency. Turning drafting off (0 drafts) at 12 and 16 requests was slower than 1 draft.

The schedule's ranges count running requests; widths without a captured CUDA graph (5, 7, 9 to 11 and 13 to 15 requests with `--max-num-seqs 16`) run in the next captured graph, so their best setting is that of the next measured width.

With `--max-num-seqs 8`, use `[[1, 1, 3], [2, 4, 2], [5, 8, 1]]`.

### DFlash2

[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) is a separate draft model with blocks of 7 drafts. Startup refuses a drafter that does not declare how it reads the target's hyper-connection streams; this drafter reads the gated stream mix that enters the next attention block (`hc_block_input`). Make a view of the downloaded drafter whose `config.json` declares it; the view links the weights:

```bash
python - <<'EOF'
import json
from pathlib import Path

src = Path("/path/to/Qwen4-35B-A3B-Dflash2")
dst = Path("/path/to/Qwen4-35B-A3B-Dflash2-view")
dst.mkdir(parents=True, exist_ok=True)
for item in src.iterdir():
    if item.name not in ("config.json", ".cache", ".git") and not (dst / item.name).exists():
        (dst / item.name).symlink_to(item.resolve(), target_is_directory=item.is_dir())
config = json.loads((src / "config.json").read_text())
config["dflash_config"]["target_feature_reduction"] = "hc_block_input"
(dst / "config.json").write_text(json.dumps(config, indent=2) + "\n")
EOF
```

With `hc_mean` instead, the drafter runs but accepts about a quarter fewer tokens per step (see [DFlash2](dflash2.md#enable-dflash2)). The view holds links, so with Docker mount the downloaded drafter at the same path inside the container as well. Then replace the `--speculative-config` line with:

```bash
  --speculative-config '{"method": "dflash", "model": "/path/to/Qwen4-35B-A3B-Dflash2-view", "num_speculative_tokens": 7}' \
  --no-async-scheduling \
```

Without a schedule, the profile drafts 7 tokens for one request and 3 from 2 requests up (`[[1,1,7],[2,16,3]]`), the fastest for thinking requests in a sweep of 1, 3, 5 and 7 drafts at 1 to 16 requests; see [Dynamic speculative decoding](dynamic-speculative-decoding.md#default-schedules). For a deployment that turns thinking off for every request, pass `"num_speculative_tokens_per_batch_size": [[1, 2, 3], [3, 16, 1]]`: without thinking, 1 draft is faster from 3 requests up. DFlash2 keeps its GDN states by replaying the accepted tokens and needs synchronous scheduling. DFlash2 and MTP were not compared on the same checkpoint in this release; DFlash2 was measured with the NVFP4 checkpoint.

## Speed

4 × Tesla V100-PCIE-32GB, TP4, 128K context, the command above with no further option (0.2.2rc2 as deployed). Throughput is greedy 512-token outputs without thinking, the decode rate summed over the requests.

How the decode figures were measured: N concurrent streamed chat requests, each a short essay prompt of about 38 tokens, thinking off (`"chat_template_kwargs": {"enable_thinking": false}`), `"temperature": 0`, `"max_tokens": 512` and `"ignore_eos": true`. Each request's decode rate is its completion tokens divided by the time between its first and last streamed chunk, and the table sums the rates over the requests. It does not include prompt processing or the wait for the first token. Requests that sample (the checkpoint default is `temperature=1.0`), think or have long prompts take other paths and were not measured this way.

`vllm bench serve` no longer sends `temperature` 0 unless asked to, so without `--temperature 0` its requests use the checkpoint's sampling defaults. Its output throughput also includes prompt processing. For a run closer to the table, pass `--temperature 0 --extra-body '{"chat_template_kwargs": {"enable_thinking": false}}' --ignore-eos --random-output-len 512` with a short `--random-input-len`, and divide the concurrency by the mean TPOT. Random-token prompts can accept a different number of drafts than an essay, so the result is not identical to the table.

| | 1 | 4 | 8 | 12 | 16 requests |
|---|---|---|---|---|---|
| Greedy 512-token decode, tokens per second | 183 | 563 | 866 | 1,039 | 1,234 |
| Thinking GSM8K problems, tokens per second | 301 | 541 | 716 | | 859 |

- A coding request with a 3,858-token prompt decodes at 305 tokens per second (3.1 tokens per verification step, 10.2 ms per step).
- Prompt processing: 6,170 tokens per second for a 4K-token prompt and 6,750 for a 16K-token prompt (3,344 and 13,246 tokens on average; measured on an earlier build of 0.2.2rc2 with the same kernels).
- Compared with 0.2.2rc1: with the same tool on the same machine (greedy 512-token outputs without thinking, total tokens per second over the wave), the deployed configuration serves 172.3 / 501.1 / 799.1 tokens per second at 1 / 4 / 8 requests, against 83.2 / 248.8 / 430.6 for the rc1 deployment (`--max-num-seqs 8`, MTP schedule `[[1,4,3],[5,8,1]]`).

Prompt processing on PCIe is bounded by the two full-width all-reduces per layer: they already run at about the rate of the links and take about 30% of a 4K prefill.

HyperConnection sequence parallelism (`--enable-hc-sp`) is on by default on PCIe, as on NVLink: prompt chunks of at least 4,096 tokens without decode rows split the HyperConnection rows across the GPUs. On the machine above with the FP8 checkpoint and MTP3, it took the first token of an idle 16K and 64K prompt from 2.61 and 11.05 s to 2.40 and 10.09 s. Decode, a mixed load of long prompts and decoding requests (time per output token), GSM8K, GPU memory and the KV cache were unchanged; a start with warm compile caches took about 20 s longer. `--no-enable-hc-sp` turns it off. The default applies to local single-replica TP4, whose interconnect the launcher detects, also without PCIe P2P (then the collectives go through NCCL; not measured). In other layouts, such as TP2, it stays off unless `--enable-hc-sp` is given.

### NVLink

On four V100s with direct NVLink between all six GPU pairs, the profile also takes the NVLink paths for this model with NVFP4 and FP8 weights: the low-latency hyper-connection projection for 1 to 64 rows (with smaller shard packs instead of the replicated packs) and, for long prompts, a TP4 peer reduction with an overlapped all-gather. The startup lines `SM70 HC LL enabled: six direct NVLink pairs and peer atomics` and `HC prefill TP4 peer reduction enabled` show that the paths were admitted.

Measured on 4 × Tesla V100-SXM2-32GB with the command above:

| | 1 | 4 | 8 | 12 | 16 requests |
|---|---|---|---|---|---|
| Greedy 512-token decode, tokens per second | 228.9 | 703.1 | 1,117.2 | 1,405.3 | 1,726.5 |
| Same, with `VLLM_SM70_NVLINK_HC=0` | 228.5 | 685.4 | 1,089.6 | 1,380.4 | 1,672.5 |

The low-latency path also leaves 61,353 more tokens of KV pool (2,142,701). With `sm70_skinny_pf_prefill`, the peer reduction processed prompts of 6.7K and 13.2K tokens about 15% faster than without it (`--no-enable-hc-sp`) but prompts of 3.3K tokens slower ([#456](https://github.com/Leonccaa/ReVolta/issues/456)); for short prompts, `--no-enable-hc-sp` may be faster. Other NVLink topologies, such as rings, do not take these paths and were not measured.

### 16 GB cards (experimental)

**Two cards (TP2), experimental.** Two 16 GB cards with the NVFP4 checkpoint are experimental in this release: they passed a smoke test, not the full acceptance of the 32 GB configuration, and they were run on two V100 32 GB cards limited to the budget of a 16 GB card (`--gpu-memory-utilization 0.473` of 32 GB, the same as 0.95 of 16 GB), not on 16 GB cards. The prefill lane is not supported on 16 GB cards in this release, so the recipe turns it off. Without `--prefill-lane-config` the lane turns itself off at startup when the KV cache cannot hold a request with it (the log shows `Prefill lane disabled: <reason>`), and the server starts if the KV cache then holds one; with `{"enabled": true}` startup stops with an error instead.

The recipe keeps the main K/V history in host memory ([Host KV](#host-kv)) and is configured for four requests of up to 262,144 tokens (the smoke test below used prompts of about 200K tokens), with MTP and image input. It was measured with the Hugging Face entry. Start from the command above with the NVFP4 checkpoint, replace the three tokenizer lines and the two parser lines as shown here, and change or add the rest:

```bash
  --tokenizer /path/to/nvfp4/tokenizer-compat \
  --trust-remote-code \
  --tokenizer-mode hf \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.95 \
  --max-model-len 262144 \
  --max-num-seqs 4 \
  --max-num-batched-tokens 1024 \
  --kv-cache-dtype int8 \
  --limit-mm-per-prompt '{"image": 1, "video": 0}' \
  --compilation-config '{"mode": 3, "cudagraph_mode": "FULL_AND_PIECEWISE", "cudagraph_capture_sizes": [4, 8, 16], "max_cudagraph_capture_size": 16}' \
  --kernel-config '{"ple_disk_cascade": false, "long_context_kv": {"enabled": true, "host_store_gib": 28, "main_kv_placement": "host", "draft_main_placement": "host", "prefill_gather": "union"}}' \
  --kv-transfer-config '{"kv_connector": "OffloadingConnector", "kv_role": "kv_both", "kv_connector_extra_config": {"spec_name": "TieringOffloadingSpec", "eviction_policy": "lru", "cpu.draft_offload": "window", "demote_superseded_states": true, "superseded_state_rule": "extend", "host_kv.ssd": {"enabled": false}}}' \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3, "draft_sample_method": "greedy", "attention_backend": "FLASH_ATTN_V100", "use_local_argmax_reduction": false, "num_speculative_tokens_per_batch_size": [[1, 1, 3], [2, 4, 2]]}' \
  --cpu-offload-gb 1 \
  --cpu-offload-params embed_tokens \
  --prefill-lane-config '{"enabled": false}' \
```

with these environment variables set for the server process:

```bash
export VLLM_SM70_QWEN38_BATCH_FASTPATH=0
export VLLM_SM70_QWEN38_GDN_NO_PACK=1
export VLLM_SM70_MTP_HC_BATCH=0
export VLLM_SM70_MTP_ROUTER_BATCH=0
export VLLM_SM70_MTP_SHARED_BATCH=0
export VLLM_SM70_INTERCONNECT=nccl
export VLLM_SM70_MTP_STATIC_DRAFT_VOCAB_RANKING=
```

- `host_store_gib` 28 is the host memory for the four requests' K/V, summed over both workers; give the container a `--shm-size` larger than it.
- `"use_local_argmax_reduction": false` leaves out the drafter's INT8 code table, about 144 MiB per card. One request decodes about 5% slower without it (97.1 against 101.8 tokens per second, measured on the GPU KV cache with the lane off).
- The schedule drafts 3 tokens at one request and 2 at two to four.
- `--max-num-batched-tokens 1024` and one image without video keep the profiled activations small; long prompts prefill 1024 tokens per step.

The recipe sets two options that give weight memory back to the KV cache. Both are off by default:

- `--cpu-offload-gb 1 --cpu-offload-params embed_tokens` keeps the input embedding in pinned host memory, read in place over PCIe (UVA). The MTP drafter shares the embedding, so it reads the host copy too. This takes 0.47 GiB off each card at TP2 and leaves the results unchanged.
- `VLLM_SM70_MTP_STATIC_DRAFT_VOCAB_RANKING=` (set to empty) turns off the drafter's static vocabulary. The drafter then reads the main `lm_head` over the full vocabulary instead of its own 147,456-row FP16 copy, which gives back 0.28 GiB per card.

Measured on the simulated budget, recipe as above with the lane off, RevBench-Accept prompts:

| Options | Weights (GiB/card) | KV budget (GiB/card) | 1 request (tokens/s) | 4 requests (tokens/s) |
|---|---|---|---|---|
| none | 13.14 | 1.17 | 108.6 | 316.0 |
| embedding in host memory | 12.66 | 1.66 | 107.8 | 322.3 |
| both | 12.38 | 1.98 | 103.2 | 314.7 |

Acceptance stayed about the same: 2.19 tokens per round at one request in all three rows, and 2.11–2.12 at four. The embedding costs no measurable speed. The full-vocabulary draft head adds about 1 ms per round at one request (5% slower); at four requests the difference is within noise.

Keep both options on 16 GB cards. Builds after 0.3.0.dev20261208 count more of the Host KV plan's GPU buffers (the union readers and the prefill lane's write staging). Without the options, an external test of 0.3.0.dev20261209 at a slightly smaller budget (`--gpu-memory-utilization 0.468` of 32 GB) stopped at startup with `--max-model-len 262144`: the plan held requests of at most about 143,000 tokens, with or without the lane. With both options and the lane left to decide at startup (no `--prefill-lane-config`), a development build started with the lane on and served four requests of about 250K tokens on the simulated budget, but device memory peaked at about 16,470 MiB per card, above what a 16 GB card has free (most of the excess was the allocator's cache), so the recipe keeps the lane off. Whether the startup plan holds a 262,144-token request with the lane on in this release is estimated from the plan's accounting, not measured.

A lane that turns itself off at startup gives the memory it held back to the KV cache: startup profiles the main path again without it. At `--gpu-memory-utilization 0.468` with Host KV at 262,144 tokens, the 13.14 GiB weights (without the options above), `--max-num-batched-tokens 1024` and `VLLM_V2_CUDAGRAPH_MEM_MIB=300`, the GPU budget for Host KV was 0.99 GiB per card after the lane turned itself off, against 1.04 GiB with the lane off from the start. Development builds up to 0.3.0.dev20261209 did not profile again and kept less (0.95 against 1.09 GiB in an external test at the same budget).

The memory reserved for CUDA graphs before the KV cache is sized follows the largest capture size, configured or resolved from the defaults: with 16 or less, as here, the profile reserves 450 MiB per card, and 1500 MiB for larger sizes. Capture sizes [4, 8, 16] took 0.22–0.23 GiB per card at four requests on the GPU KV cache and 0.29 GiB in this Host KV configuration with the custom all-reduce, and about 369 MiB on NCCL, all measured when the graphs were captured at startup; sizes [4, 8, 12, 16] took about 414 MiB on NCCL in a 32 GB TP2 run with 16 requests. The reserve covers both all-reduce paths, since the front end cannot always tell which one the workers use. `VLLM_V2_CUDAGRAPH_MEM_MIB` overrides it. A value below what the graphs take lets them grow past the KV budget and can run out of memory on a 16 GB card.

The first five variables turn off packed weight copies that the decode batch kernels read. Each trades memory for decode speed: on 32 GB cards they stay on, and on 16 GB cards they do not fit (with them, the KV cache budget was negative).

- `VLLM_SM70_QWEN38_GDN_NO_PACK=1`: the packed GDN input projection, about 0.7 GiB per card at TP2. `VLLM_SM70_QWEN38_BATCH_FASTPATH=0` also leaves it out, so with both set it stays off; the tested runs set only `VLLM_SM70_QWEN38_BATCH_FASTPATH=0` for it. (`VLLM_SM70_QWEN38_GDN_INPUT_BATCH` acts on Qwen3.8 Flash-Next only.)
- `VLLM_SM70_QWEN38_BATCH_FASTPATH=0` and `VLLM_SM70_MTP_HC_BATCH=0`: the replicated hyper-connection packs. Since the profile keeps one copy of the hyper-connection weights (`sm70_hc_single_copy`, on by default), the packs replace the checkpoint copy instead of adding a second one, so `VLLM_SM70_QWEN38_HC_PREFER_REPLICATED=0` no longer saves a whole copy, only the packs' padding and workspace.
- `VLLM_SM70_MTP_ROUTER_BATCH=0` and `VLLM_SM70_MTP_SHARED_BATCH=0`: the router and shared-expert batch packs; these and the remaining batch packs take about 0.2 GiB together.

`VLLM_SM70_INTERCONNECT=nccl` keeps the all-reduce on NCCL on PCIe, the path these figures were measured with. At TP2 it applies on PCIe only: two cards joined by NVLink take the NVLink all-reduce regardless (not measured on 16 GB cards). With the PCIe push all-reduce, startup used about 2.4 GiB more for a few seconds. Prefix caching stays on. The figures below were measured with the Hugging Face tokenizer entry (`--tokenizer-mode hf`, the `qwen3_coder` tool parser and the `qwen3` reasoning parser on the compatibility tokenizer); the tokenizer entry does not change GPU memory.

Smoke test, per card, on the simulated budget with the lane off and a 300 MiB graph reserve (before the profile default above): 13.14 GiB of weights and a 1.22 GiB GPU budget for Host KV, which the startup plan divides into GPU state for 4 requests, a history segment for 5 and a hot-page pool for 3 (arithmetic bounds at 262,144 tokens each); the CUDA graphs took 0.29 GiB. The server started in 241 s with no errors. Retrieval: 3 of 3 short prompts, and 4 of 4 prompts of about 200K tokens sent at once. Four requests decoding after prompts of about 200K tokens: 292.6 tokens per second in total. Acceptance prompts: 107.9 tokens per second at 1 request and 174.5 at 4. Three decodes with a 120K prompt arriving: its first token after 65 s, the decodes at about 111–123 ms per token while it prefilled (without the lane, the prefill shares the main path's steps).

- **Memory margin.** Memory in use peaked at 15,870 MiB during startup, but at 16,318 MiB per card (device memory, including the allocator's cache) after the first long prefill, above the about 16,144 MiB a 16 GB V100 has free. Most of the rise after startup is the allocator caching temporary attention buffers (the QSA indexer's logits and score tiles), which it can free; the memory in use at once peaked with all four requests at about 200K tokens, at the edge of a 16 GB card (about 20 MiB above what it has free). The shorter contexts of this smoke test stayed within a 16 GB card. For more margin, `--gpu-memory-utilization 0.93` with `--max-num-seqs 3` (three requests of 262,144 tokens) gives an estimated peak of about 15,940 MiB; this was not run. Neither setting was run on 16 GB cards.
- A first start with an empty compile cache needed more memory for a few seconds (up to about 17.5 GB in our runs) and may run out of memory on a 16 GB card; start it again.
- **GPU KV cache instead of Host KV.** It starts with one request of 131,072 tokens (`--max-num-seqs 1`, a 1.38 GiB KV cache of 181,862 tokens, measured with an earlier build) but holds far fewer tokens; Host KV is the recommended form on 16 GB cards.

**Four cards (TP4).** Not run. From the pool sizes measured on 32 GB cards, the NVFP4 checkpoint needs about 10.9 GiB per card outside the KV cache, which leaves about 3.3 GiB of a 16 GB card at `--gpu-memory-utilization 0.90`: about 0.50 million tokens with INT8 KV and 0.28 million with FP16, that is, about 3.8 and 2.2 requests at the full 131K context, with the prefill lane off. The lane, on by default, takes its memory from that remainder (about 1.6 GiB per card with FP8 on 32 GB cards; not measured with NVFP4 on 16 GB), so turn it off with `--prefill-lane-config '{"enabled": false}'` to keep these figures. `VLLM_SM70_QWEN38_GDN_NO_PACK=1` gives back about 0.36 GiB per card for under 2% of decode speed. The FP8 checkpoint does not fit.

## One 32 GB card (TP1)

One V100 32 GB card serves Qwen4-35B-A3B with the NVFP4 checkpoint at `--tensor-parallel-size 1`; the FP8 and BF16 weights do not fit one 32 GB card. Other models keep their own tensor-parallel sizes. The main K/V history stays in host memory ([Host KV](#host-kv)). The recipe below is set for four requests of up to 262,144 tokens each (see [Measured on one card](#measured-on-one-card)):

```bash
vllm serve /path/to/nvfp4 \
  --trust-remote-code \
  --tokenizer /path/to/native-tokenizer \
  --tokenizer-mode qwen4 \
  --served-model-name Qwen4-35B-A3B \
  --dtype half \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.95 \
  --max-model-len 262144 \
  --max-num-seqs 4 \
  --max-num-batched-tokens 1024 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --prefix-cache-retention-interval 0 \
  --mamba-cache-mode align \
  --no-language-model-only \
  --limit-mm-per-prompt '{"image": 1, "video": 0}' \
  --compilation-config '{"mode": 3, "cudagraph_mode": "FULL_AND_PIECEWISE", "cudagraph_capture_sizes": [4, 8, 16], "max_cudagraph_capture_size": 16}' \
  --structured-outputs-config '{"backend": "xgrammar"}' \
  --seed 0 \
  --attention-backend FLASH_ATTN_V100 \
  --long-prefill-token-threshold 0 \
  --mixed-prefill-step-latency-ms 0 \
  --kv-cache-dtype int8 \
  --kernel-config '{"ple_disk_cascade": false, "long_context_kv": {"enabled": true, "host_store_gib": 28, "main_kv_placement": "host", "draft_main_placement": "host", "prefill_gather": "union"}}' \
  --kv-transfer-config '{"kv_connector": "OffloadingConnector", "kv_role": "kv_both", "kv_connector_extra_config": {"spec_name": "TieringOffloadingSpec", "eviction_policy": "lru", "cpu.draft_offload": "window", "demote_superseded_states": true, "superseded_state_rule": "extend", "host_kv.ssd": {"enabled": false}}}' \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3, "draft_sample_method": "greedy", "attention_backend": "FLASH_ATTN_V100", "num_speculative_tokens_per_batch_size": [[1, 1, 3], [2, 4, 2]]}' \
  --cpu-offload-gb 1 \
  --cpu-offload-params embed_tokens \
  --shutdown-timeout 30 \
  --sanitize-control-tokens \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --default-chat-template-kwargs '{}' \
  --enable-prompt-tokens-details \
  --sse-keep-alive-interval 15 \
  --host 0.0.0.0 --port 8000
```

- `--tokenizer`: a Qwen4-35B-A3B release whose root holds the native tokenizer files, as in [Launch](#launch).
- `host_store_gib` 28 is the host memory for the four requests' K/V. It lives in `/dev/shm`, and so does the image encoder cache (ECCPU, on by default, about 2 GiB for this `--max-model-len`). Give the container room for both, for example `--shm-size 40g`.
- Without Host KV, the GPU KV cache holds far fewer tokens: leave out the `long_context_kv` key and `--kv-transfer-config`, and set `--max-model-len 65536`. The image encoder cache still needs a few GiB of `--shm-size`. At startup the engine refuses to start when the KV cache does not hold one `--max-model-len` request.
- `--cpu-offload-gb 1 --cpu-offload-params embed_tokens` keeps the input embedding in host memory (about 0.9 GiB less on the card), as on [16 GB cards](#16-gb-cards-experimental).

At `--tensor-parallel-size 1` the ReVolta profile applies the TP2 and TP4 values with these differences; each can be overridden:

- **Packed weight copies off.** One 32 GB card has the memory of two 16 GB cards, where the packed copies did not fit. The profile sets `VLLM_SM70_QWEN38_GDN_NO_PACK=1`, `VLLM_SM70_QWEN38_BATCH_FASTPATH=0`, `VLLM_SM70_MTP_HC_BATCH=0`, `VLLM_SM70_MTP_ROUTER_BATCH=0`, `VLLM_SM70_MTP_SHARED_BATCH=0` and `VLLM_SM70_MTP_STATIC_DRAFT_VOCAB_RANKING=` (empty: the drafter reads the main `lm_head`). Setting one of them in the environment overrides it.
- **CUDA graph reserve.** With NVFP4 weights, MTP and a planar KV cache (INT8 or `fp8_per_token_head`) only: 400 MiB with capture sizes up to 16, as above (the graphs took about 0.29 GiB on one card), and 3000 MiB for larger or default sizes (twice the TP2 value, not measured). `VLLM_V2_CUDAGRAPH_MEM_MIB` overrides it.
- **Prefill lane on by default.** The lane lets active requests keep decoding while a long prompt is processed. It uses part of the GPU KV budget and can increase the long prompt's time to first token. To disable it, pass `--prefill-lane-config '{"enabled": false}'`. Lane CUDA graphs require TP4. One measurement of the option, with Host KV and the NVFP4 checkpoint on one V100 32 GB card, one run for each setting: while a prompt of about 101K tokens was prefilled, three decoding requests had a median time per output token of 211 ms with the lane off and 19.9 ms with it on. The lane has a cost. The time to the first token of that long prompt went from 72.0 s to 82.6 s, four prompts of about 157K tokens sent together were all answered after 489 s instead of 385 s, and the GPU KV budget went from 5.91 GiB to 5.40 GiB.

At one GPU the shape-specific SM70 kernels measured at TP4 and TP2 do not apply and the general kernels run, so expect lower speed per request than at TP2. There is no all-reduce.

### Measured on one card

One V100 32 GB PCIe card, NVFP4, MTP3, INT8 KV, the command above (Host KV) and its GPU KV variant (`--max-model-len 65536`), on a 0.3.0 candidate with the prefill lane off:

| | Host KV, `--max-model-len 262144` | GPU KV, `--max-model-len 65536` |
| --- | --- | --- |
| Startup peak on the card | 31,580 of 32,510 MiB | 31,568 of 32,510 MiB |
| Weights / graph reserve / GPU KV | 23.4 / 0.7 / 5.6 GiB | 23.4 / 0.7 / 5.6 GiB (318,317 tokens) |
| Text and image smoke | Correct | Correct |
| Needle, one request | About 157K tokens, found | About 47K tokens, found |
| Needle, four at once | 4 of 4 (about 157K each) | 4 of 4 (about 47K each) |
| Four-request decode, total | 250 tok/s | 263 tok/s |
| Long prompt alongside three decodes | About 101K tokens, first token 71.6 s; longest decode stall 0.69 s | About 30K tokens, first token 20.4 s; longest decode stall 0.66 s |

The graph reserve in the table is the 700 MiB this run started with; the profile now reserves 400 MiB, which leaves about 0.3 GiB more for KV.

## Host KV

Host KV keeps every request's main K/V history in host RAM; the GPU keeps the weights, the attention index, the GDN states and a small pool of the pages it reads right now. The KV cache then no longer limits how many long requests run at once: host memory does. How it works and how to size it: [Host KV](host-kv.md).

Use it when you need more or longer requests than the GPU KV cache holds, for example several requests at 256K. For a few requests that fit the GPU KV cache, Host KV decodes slower than GPU KV. With TP4 DCP2 FP8 INT8 on PCIe, both measured together on one build, at 1 to 8 requests each request made 7–13% fewer steps per second and the total throughput was 11–20% lower. At TP4 DCP1 the Measured table below is 15–22% below Speed (different builds).

### Turn it on

Start from the command in Launch and change or add:

```bash
  --max-model-len 262144 \
  --decode-context-parallel-size 1 \
  --kernel-config '{"ple_disk_cascade": false, "long_context_kv": {"enabled": true, "host_store_gib": 64}}' \
  --kv-transfer-config '{"kv_connector": "OffloadingConnector", "kv_role": "kv_both", "kv_connector_extra_config": {"spec_name": "TieringOffloadingSpec", "cpu.draft_offload": "window", "superseded_state_rule": "extend"}}' \
```

- The prefill lane stays on by default with Host KV and takes its memory from the GPU budget that the Host KV history segment and hot page pool are sized from.
- `host_store_gib` is the host memory for Host KV (K/V, recurrent states and draft pages), summed over all workers. Give the container a `--shm-size` larger than it.
- `--decode-context-parallel-size` 1 or 2 are both supported (below).
- `--kv-cache-dtype` INT8 (the default) or `float16`. FP16 keeps about half the tokens in the same host memory.
- With TP2, also set `--tensor-parallel-size 2`, `--max-model-len 131072`, `host_store_gib` 32 and `--gpu-memory-utilization` 0.95 (NVFP4) or 0.96 (FP8), as in the tested runs. With the FP8 checkpoint, MTP and a planar KV cache, the profile reserves 600 MiB per card for CUDA graphs at capture sizes up to 16 and 1200 MiB above.
- At startup the engine logs a Host KV plan for each worker: the pool sizes and, for each resource (host store, GPU history segment, hot page pool, GPU state slots, `--max-num-seqs`), an upper bound on how many requests of `--max-model-len` it allows. The engine refuses to start if one such request does not fit. When the host store is too small the message names `host_pool_gib`; with `host_store_gib` set, raise `host_store_gib` instead.

### Which configurations

| Cards | DCP | Weights | KV | Status |
| --- | --- | --- | --- | --- |
| TP4 | 1 | FP8 (NVFP4 not run) | INT8, FP16 | Supported. Replica dedup is on: the two cards that hold one KV head share one host copy, so the same host memory holds about 63% more tokens ([DCP1 replica dedup](host-kv.md#dcp1-replica-dedup)) |
| TP4 | 2 | FP8; NVFP4 | INT8, FP16; INT8 (PCIe, MTP), FP16 (NVLink, DFlash2) | Supported |
| TP4 | 1 | BF16 | INT8 | Runs; not optimized |
| TP2 | 1 | NVFP4; FP8 | INT8 (FP16 not run on this build); INT8, FP16 | Runs, not optimized: attention reads fall back to generic kernels |
| TP2 | 2 | — | — | Not possible: with 2 KV heads, DCP can be at most TP ÷ 2 |
| TP1 | 1 | NVFP4 | INT8 | Runs, not optimized; see [One 32 GB card](#one-32-gb-card-tp1) |

MTP and DFlash2 both work with Host KV. Interconnect: PCIe, and NVLink (TP4 DCP1 FP8 INT8 and TP4 DCP2 FP8 INT8 with MTP; TP4 DCP2 NVFP4 FP16 with DFlash2).

### Measured

Four V100 32 GB cards on PCIe, MTP with three drafts unless noted, `--max-model-len 262144` on four cards (131072 for BF16) and 131072 on two, `host_store_gib` 64 on four cards and 32 on two. Every run had 0 server errors. Every run except TP2 FP16, which checked startup and the needle only, passed all 19 API checks (text, thinking split, tools, structured output, streaming, a 30K needle).

| Cards · DCP | Weights | KV | GSM8K-30 at 1 / 8 / 16 requests | Needle prompt, tokens (3 depths each) | Decode tok/s, all requests, at 1 / 8 / 16 |
| --- | --- | --- | --- | --- | --- |
| TP4 · 1 | FP8 | INT8 | 29 / 29–30 / 30 | ~25K, ~94K, ~188K | 143 / 735 / 1073 |
| TP4 · 2 | NVFP4 | INT8 | 30 / 28 / 30 | ~25K, ~94K, ~188K | 139 / 679 / 1031 |
| TP4 · 1 | FP8 | FP16 | 29–30 / 29 / 28–29 | ~94K | 150 / 775 / 1080 |
| TP4 · 1, DFlash2 | FP8 | FP16 | 29–30 / 28–29 / 29–30 | ~94K | 114 / 488 / 635 |
| TP4 · 2 | FP8 | FP16 | 29 / 28–29 / 30 | ~94K | 137 / 684 / 964 |
| TP4 · 1 | BF16 | INT8 | 28–29 / 30 / – | – | – |
| TP2 · 1 (cards 0, 1) | NVFP4 | INT8 | 28–29 / 29 / 29–30 | ~94K | 128 / 607 / 825 |
| TP2 · 1 (cards 2, 3) | FP8 | INT8 | 30 / 28–29 / 27–29 | ~94K | 95 / 493 / 703 |
| TP2 · 1 | FP8 | FP16 | – | ~25K | – |

- GSM8K-30 is greedy without thinking. The harness of these runs missed a boxed answer with a unit inside (`\boxed{160 \text{ minutes}}`) and counted it wrong; a range gives the score as counted and with every such missed answer counted right. The TP4 DCP2 NVFP4 row is re-graded from the saved answers of a third run of that form (the first two runs counted 26 at 8 requests, with the same misses).
- Each needle row is 3 of 3 at every listed length. The longest prompt was about 188K tokens, within the 262144 limit.
- The two TP2 INT8 runs ran at the same time on the two halves of one machine: they check function, not speed. The TP2 rows were measured before the prefill lane was on by default; with the lane on, TP2 Host KV has less GPU budget for the KV pools.
- Decode is a short prompt with 512 output tokens. The DFlash2 drafter accepts more on real text than on this prompt: 5.5 tokens per step at 1 request on the acceptance prompts (372 tok/s), against 2.9 for MTP.
- TP4 DCP2 NVFP4 at 8 requests answered two questions wrong, the same two in every run. One of them flips between two readings in most forms and at every request count. The other appears only in this form at 8 requests: the answer reads the question differently, with complete reasoning. The same model and settings on the GPU KV cache, without Host KV, gave the same answers at 8 requests and 30 of 30 at 1 and 16; at 1 request the Host KV and GPU KV answers were the same text for all 30 questions. This is greedy decoding taking another path in that batch shape, not Host KV.
- Host page reuse after other requests filled the host store (TP4 DCP2 FP8 INT8): 4 of 4 requests found their host pages again and gave the same text as the first time. Restoring a prefix from the host store into a fresh GPU cache was not reached in this DCP2 setup; it was checked on Qwen4 at TP4 DCP1 FP8 INT8 with an earlier build, and on Qwen3.8 Flash-Next.
- SSD tier under the host store (TP4 DCP1 FP8 INT8, a 16 GiB host store over a 10 GiB SSD quota that stayed full): 4 of 4 sessions asked again after the host store had evicted them gave token-exact answers, reading 130 pages back from SSD; after a restart, 4 of 4 again, reading 284 pages.

## Known limits

- Greedy output for a long prompt can differ between the first request and later requests that hit the prefix cache. The part of the prompt that is not cached is recomputed in a smaller chunk, which takes different kernels with a different accumulation order.
- Greedy output with several concurrent requests is not identical from run to run or between batch sizes: the kernels are chosen by batch shape, so the accumulation order depends on which requests share a step, and near-ties can flip. Answers agree within the usual tolerance (28 to 30 of 30 GSM8K answers between 1, 8 and 16 requests).
- With the recommended MTP schedule, 8 requests decode slower than with a maximum of 2 drafts, although both draft one token there: 3.6% on PCIe with thinking, 7.6% on PCIe without thinking and 8.7% on NVLink without thinking ([#454](https://github.com/Leonccaa/ReVolta/issues/454)).
- Switching between DFlash2 at low concurrency and MTP at high concurrency within one server is not supported; choose one per deployment.
- A separate vision-encoder instance (encoder disaggregation) recognizes this architecture, covered by CPU tests only; it has not been run with this model. With a separate encoder, an image request that has no embedding from the encoder stops the engine ([#450](https://github.com/Leonccaa/ReVolta/issues/450), seen with Qwen3.8 Flash-Next).
- The GPU KV cache was validated up to 128K context. Host KV was run with `--max-model-len 262144` and prompts up to about 188K tokens in the configurations listed in [Host KV](#host-kv). KV offloading to CPU memory through the OffloadingConnector works.

## See also

- [Checkpoints and KV formats](checkpoints.md)
- [Prefill lane](prefill-lane.md)
- [Speculative decoding](speculative-decoding.md)
- [Dynamic speculative decoding](dynamic-speculative-decoding.md)
- [Support and known limits](known-limits.md)
- [Configuration reference](configuration.md)
