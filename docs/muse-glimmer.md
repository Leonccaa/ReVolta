# Muse Glimmer 1.5

This page shows how to serve [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) on V100 GPUs, with text and image input, tool calls and DFlash2 speculative decoding.

**Status.** Supported from 0.3.3 on four V100 32 GB GPUs with the NVFP4 checkpoint. Video input works but is off by default.

## Checkpoints

| Checkpoint | Format | Use |
| --- | --- | --- |
| [meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) | ModelOpt NVFP4 language model, embeddings and LM head; quantized vision encoder | Target model |
| [meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) | DFlash2 draft, five layers, up to 15 draft tokens | Speculative decoding |

V100 has no FP4 or FP8 units, so the NVFP4 weights of the language model run as W4A16 with FP16 activations. The vision encoder is expanded and runs in FP32, because its residual stream overflows FP16.

## Launch

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --local-dir /data/revolta/models/muse-glimmer-1.5-nvfp4
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --local-dir /data/revolta/models/muse-glimmer-1.5-draft

vllm serve /data/revolta/models/muse-glimmer-1.5-nvfp4 --served-model-name muse-glimmer \
  --tensor-parallel-size 4 --dtype half --max-model-len 262144 \
  --speculative-config '{"method":"dflash","model":"/data/revolta/models/muse-glimmer-1.5-draft","num_speculative_tokens":15}' \
  --reasoning-parser muse_glimmer --tool-call-parser muse_glimmer --enable-auto-tool-choice \
  --structured-outputs-config '{"backend": "xgrammar"}'
```

When `vllm serve` starts on V100 with `--dtype half` and `--tensor-parallel-size` 1, 2 or 4, the ReVolta profile fills in these values unless you set them:

| Setting | Value |
| --- | --- |
| `--enable-prefix-caching` | on |
| `--max-num-seqs` | 8 |
| `--max-num-batched-tokens` | 2048 |
| `--limit-mm-per-prompt` | 16 images, no video |
| `VLLM_V2_CUDAGRAPH_MEM_MIB` | 1200, with DFlash2; left to the estimate when the profile finds that the GPUs of a TP2 or TP4 group cannot use peer-to-peer |
| `num_speculative_tokens_per_batch_size` in `--speculative-config` | `[[1,2,7],[3,4,4],[5,8,3]]`, with DFlash2 |

- **Thinking** is always on. Set its length per request with `reasoning_effort`: `low`, `medium`, `high` or `xhigh` (default). The template rejects other values. The reasoning is returned in the `reasoning` field.
- **Sampling** follows the checkpoint's `generation_config.json` (`temperature=1.0`, `top_p=0.95`, `top_k=64`) when a request does not set it.
- **KV cache.** The default is FP16. `--kv-cache-dtype int8` also works, but without the [optional prefill kernel](#faster-long-prompts) it is much slower on long prompts, and with DFlash2 it holds fewer tokens than FP16 (see [Known limits](#known-limits)).
- **Speculative decoding.** The draft model always proposes 15 tokens. The schedule decides how many of them the target verifies: 7 for 1–2 running requests, 4 for 3–4 and 3 for 5–8. More verified tokens cost more per step than they return. Set `num_speculative_tokens_per_batch_size` to use another schedule, or to `null` to always verify `num_speculative_tokens`.
- **Video.** Start the server with `--limit-mm-per-prompt '{"image":16,"video":1}'`. The processor accepts up to 600 frames, so the startup memory profile takes about eight minutes longer and reserves about 6 GiB more per GPU: the KV cache then held about 1.7 million tokens instead of 2.5 million, measured before the [change of the NVFP4 projections](#measurements). The prompt states the source time of the frames, so offline callers have to pass `fps` and `frames_indices` with the frames.

## Measurements

Measured on 2026-12-23 on four V100 32 GB PCIe GPUs (TP4, P2P) with a pre-release build of 0.3.3 without the [optional prefill kernel](#faster-long-prompts), the launch command above, FP16 KV and `temperature=1.0`. Decode rates are totals over all running requests, for eight short prompts with 512 output tokens each; with DFlash2 they are the range of two runs.

| | Without a draft | DFlash2, default schedule |
| --- | ---: | ---: |
| Decode, 1 request | 61 tok/s | 89–122 tok/s |
| Decode, 2 requests | 117 tok/s | 154–180 tok/s |
| Decode, 4 requests | 218 tok/s | 254–278 tok/s |
| Decode, 8 requests | 340 tok/s | 366–380 tok/s |
| Time to first token, 34,000 / 212,000-token prompt | 18.0 s / 215 s | 18.4 s / 218 s |
| Decode after a 212,000-token prompt | 27 tok/s | 37 tok/s |

- **Acceptance.** On the 97 sampled prompts of RevBench-Accept v1, one request at a time, each step advanced 3.27 tokens on average and the median request decoded at 103 tok/s. Tool calls and math gain most, open-ended chat least.
- **NVFP4 projections.** After these measurements the attention and MLP projections moved to the kernels that compressed-tensors NVFP4 checkpoints already use: QPN2 for up to 32 rows, and weights expanded to FP16 for the duration of the call from 256 rows. In a same-day comparison, one start each and with a faster attention kernel than the table, the time to first token fell from 15.0 to 13.6 s for 34,000 tokens and from 109 to 101 s for 212,000 tokens. Decode speed showed no consistent change.
- **Capacity.** The GPU KV cache holds about 2.3 million tokens with DFlash2, against 2.5 million before the change above.
- **Quality.** 28 checks passed with the default limits: text, reasoning, code, tool calls and images, streaming and not. The two video checks passed with video enabled. All three facts were found in prompts of 34,000, 212,000 and 952,575 tokens; the longest needed `--max-model-len 1048576` and took 49 minutes to the first token.

## Faster long prompts

The optional `_onecat_sm70` module has an attention kernel for causal prefill with 128-channel heads. Muse Glimmer uses it for long prompts, with FP16 and INT8 KV. With FP16 KV, a step in which no request has cached tokens keeps the dense kernel. It needs no setting once installed: [Build the optional extension from source](mistral5-nano.md#build-the-optional-extension-from-source).

On four V100 32 GB PCIe GPUs (TP4, P2P) with DFlash2, the time to first token was, with nothing cached:

| Prompt | FP16 KV, before / after | INT8 KV, before / after |
| --- | ---: | ---: |
| 34,000 tokens | 18.3 / 15.0 s | 50.5 / 15.0 s |
| 34,000 tokens, 4 requests at once, median | 48.4 / 40.2 s | 128.4 / 40.0 s |
| 212,000 tokens | 216.9 / 109.2 s | not repeated / 108.8 s |

The module was the only difference between before and after. All facts were found in every prompt, the same 28 checks passed as in [Measurements](#measurements), and decode speed showed no consistent change. These runs predate the [change of the NVFP4 projections](#measurements).

On one 16 GB V100 with random inputs, the attention kernel of one layer took this long for 2,048 new tokens on one rank of four (eight query heads, one KV head):

| Layer | Context | FP16 KV, before / after | INT8 KV, before / after |
| --- | ---: | ---: | ---: |
| Full attention | 32,768 | 24.6 / 4.1 ms | 205.9 / 4.6 ms |
| Full attention | 129,024 | 104.2 / 16.3 ms | 828.5 / 16.2 ms |
| 2,048-token window | 32,768 and up | 1.7 / 0.4 ms | 14.4 / 0.6 ms |

With FP16 KV and up to 32,768 tokens, the largest error against an FP32 reference stayed close to that of the earlier kernel.

## Known limits

- Tested on four V100 32 GB PCIe GPUs only. The profile also covers `--tensor-parallel-size` 1 and 2, but the full model was not run there, and NVLink was not tested.
- The checkpoint accepts up to 1,048,576 tokens, but set `--max-model-len` no higher than you need. The FP16 decode kernels split their work by this limit, not by the prompt: with 1,048,576 instead of 262,144, four and eight running requests decoded about 20% slower, also with short prompts.
- Without the `_onecat_sm70` module, `--kv-cache-dtype int8` reads the full-attention layers through a generic kernel whose cost grows with the square of the prompt length. The first token took 51 s for a 34,000-token prompt and 1,171 s for a 212,000-token prompt, against 18 s and 215 s with FP16.
- With `--kv-cache-dtype int8` and DFlash2, the draft model keeps FP16 KV and shares the page pool with the target. The pages are padded to one size, so the pool held about 1.3 million tokens, against 2.5 million with FP16, before the [change of the NVFP4 projections](#measurements).
- `tool_choice` set to `required` or to a named function constrains the output to a call. It does not check every argument: see [Forced tool calls](configuration.md#forced-tool-calls).
- Decode attention, the MLP and the vision encoder use the general V100 paths.

## See also

- [DFlash2 speculative decoding](dflash2.md)
- [Multimodal input limits](multimodal.md)
- [Support and known limits](known-limits.md)
- [Configuration reference](configuration.md)
