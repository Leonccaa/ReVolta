# Multimodal input limits

<a id="defaults-and-overrides"></a><a id="allocation-boundaries"></a>

This page lists the limits that apply to image and video input and how an operator changes them: how many items a request may contain, how large images are resized, how many video frames are sampled, and the per-request byte and pixel budgets. It applies to Qwen3.8 Flash-Next and Hy4-flash, which take images and video but not audio. The sections after the defaults describe Qwen3.8 Flash-Next; the merge rules, request budgets and per-request override policy apply to both models.

## Out-of-the-box defaults

When neither the operator (`--mm-processor-kwargs`) nor a trusted request (`mm_processor_kwargs`) sets a limit, these defaults apply. The startup memory profile uses the same effective values as processing.

| | Qwen3.8 Flash-Next | Hy4-flash |
| --- | --- | --- |
| Image pixel budget | 1,048,576 (1024 × 1024 in area) | 1,048,576 (1024 × 1024 in area) |
| Sampled video frames | 16 (video loader) | 16 (video loader); the processor accepts up to 16 (`max_frames`) |
| Video pixel budget, all frames together | From the checkpoint (not changed) | 12,582,912 (about 12,288 visual tokens) |
| Startup log | `Qwen4Exp image max_pixels=... source=...` | `HYV4 image max_pixels=... source=...`, `HYV4 video max_pixels=... source=...`, `HYV4 video max_frames=... source=...` |

The log `source` is `default`, `operator` or `request`. Only `max_pixels` or `size.longest_edge` replaces a pixel default; `min_pixels` and `do_resize` keep it. With `do_resize` false, Hy4-flash rejects input above the budget, while the Qwen3.8 Flash-Next processor keeps the input size and an image above the budget can be rejected at admission (see [Per-request overrides](#per-request-overrides)).

On Hy4-flash, the video processor rejects a video with more frames than `max_frames`. If you raise the loader's frame count with `--media-io-kwargs '{"video": {"num_frames": N}}'`, raise the processor limit with it, for example `--mm-processor-kwargs '{"videos_kwargs": {"max_frames": N}}'`. To restore the Hy4-flash checkpoint limits:

```bash
--mm-processor-kwargs '{"images_kwargs": {"max_pixels": 4194304}, "videos_kwargs": {"max_frames": 2048, "max_pixels": 61440000}}'
```

## How settings are merged

Operator and request `mm_processor_kwargs` are merged as in upstream vLLM ([#56372](https://github.com/vllm-project/vllm/pull/56372)):

- Nested values merge field by field: a request that sets one field keeps the operator's other fields.
- Each processor scope (`images_kwargs`, `videos_kwargs`) is merged separately. For a key in that scope the precedence is operator top-level < operator scoped < request top-level < request scoped.
- A top-level key goes to every scope whose processor accepts it, so a top-level `max_pixels` changes both images and video. Use `images_kwargs` or `videos_kwargs` to change one of them.
- `min_pixels` / `max_pixels` and `size.shortest_edge` / `size.longest_edge` are the same setting. Within one source, the scoped value wins even when the two use different names.

## Item counts per request

On V100 the engine allows only **1 image and no video** per request unless you set `--limit-mm-per-prompt`. This V100 default applies on pre-Ampere GPUs when the V100 attention path is active (`VLLM_SM70_FLASH_ATTN_V100=1`, the default) and the attention backend is unset, `FLASH_ATTN_V100` or `FLASHINFER_SM70`. The engine then logs `Using SM70 Flash-V100 multimodal default: image=1, video=0`, and a second image is rejected with `At most 1 image(s) may be provided in one prompt`.

So always set `--limit-mm-per-prompt` on V100, and include `"video"`: a value that leaves out `"video"` sets video to 0 (disabled).

- The [reference launch](getting-started.md#4-launch) uses `--limit-mm-per-prompt '{"image": 16, "video": 1}'`.
- `--limit-mm-per-prompt '{"image": 8, "video": 1}'` gives the generic vLLM counts. A lower image count leaves more host memory for bursts of large images.

Other rules:

- The count covers the **whole request**, including images in earlier chat messages, not only the latest message.
- A count of zero disables that modality.
- Images left out of the option default to 8, and video to 1 except on V100, where it becomes 0. For example, `'{"video": 1}'` allows 8 images.
- These counts are separate from the request-wide item ceiling `VLLM_MAX_MEDIA_REQUEST_ITEMS` (below). Count overrides cannot bypass the byte, pixel or frame ceilings.
- Embedding-only and UUID-only cache references do not fetch raw media and are outside the raw-media byte accounting. The count limits still apply to them, except for precomputed embeddings with `--enable-mm-embeds` when that modality's count is 0.

## Image size

The model's image processor resizes each image to at most **1,048,576 pixels (1024 × 1024 in area)**. Larger decoded images are resized, not rejected. HF's `smart_resize` keeps the aspect ratio and aligns both sides to multiples of 32 pixels, and the checkpoint's other preprocessing rules still apply; for example, 800 × 600 becomes 800 × 608. Near the limit, even a smaller image can change size because of the 32-pixel rounding: 977 × 1073 becomes 960 × 1056 under this budget, against 992 × 1088 under the checkpoint's own budget.

Small text can become blurry when a large image is reduced. Crop the relevant region, or raise the budget when fine detail matters. To restore the checkpoint's 16,777,216-pixel budget:

```bash
--mm-processor-kwargs '{"images_kwargs": {"size": {"longest_edge": 16777216, "shortest_edge": 65536}}}'
```

- An omitted or empty `--mm-processor-kwargs` selects the 1,048,576-pixel default. An explicit `max_pixels` or `size.longest_edge`, top-level or inside `images_kwargs`, replaces it; `min_pixels` and `do_resize` do not.
- The startup log reports the effective budget and its source: `Qwen4Exp image max_pixels=<value> source=<default|operator|request>`.
- The default changes only images. Top-level size settings also reach the video processor; use `images_kwargs` for an image-only change.
- Memory profiling uses the same budget: at most 1,024 image tokens per image by default, against 16,384 with the checkpoint's budget. A smaller image budget does not by itself guarantee a larger KV cache; encoder and KV memory also depend on video input and the measured GPU allocations.

## Video frames

The video loader samples **16 frames** per video by default. The reference launch states this explicitly with `--media-io-kwargs '{"video": {"num_frames": 16}}'`. An operator can also set `fps`; the loader then samples the smaller of `num_frames` and the frames that `fps` gives, and `num_frames` stays 16 unless you set it too. When a trusted request overrides one of them, the other inherited field is cleared. `num_frames=-1` loads all frames only when that count fits the frame ceiling and the decode budget; this is checked before the frames are allocated.

The frame ceiling (`VLLM_MAX_VIDEO_FRAMES`, default 64) and the decode budget apply after these settings are merged. Video backends that cannot account for frames before decoding are rejected while the decode budget is enabled.

In 0.2.0 with Transformers 5.x, every Qwen3-VL video request failed with HTTP 400: the HF processor saw video placeholder tokens in the prompt text and no videos with them. The startup multimodal warmup failed the same way, so images were never warmed either; image-only and text-only requests were unaffected. Fixed in 0.2.1 ([#397](https://github.com/Leonccaa/ReVolta/pull/397)).

## Request budgets

These server environment variables bound the media in one request. Set a variable to zero to disable that ceiling. Requests cannot raise them.

| Variable | Default | Scope |
| --- | ---: | --- |
| `VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB` | 256 MiB | One remote response, including decompressed HTTP content and cached response bytes |
| `VLLM_MAX_MEDIA_REQUEST_BYTES` | 268435456 B (256 MiB) | All encoded bytes in the request, from HTTP, data URLs, files and download-cache hits |
| `VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES` | 536870912 B (512 MiB) | All decoded image and sampled-video rasters in the request, counted at four bytes per pixel |
| `VLLM_MAX_MEDIA_REQUEST_ITEMS` | 32 | All fetched raw-media items in the request, across modalities |
| `VLLM_MAX_IMAGE_PIXELS` | 16777216 | Pixels per image or video frame, before resizing |
| `VLLM_MAX_VIDEO_FRAMES` | 64 | Sampled frames per video |

- The single-response limit stops one large download; the request limits stop many smaller inputs.
- Images are charged at their original size, before resizing. The default decode budget fits 16 frames of 3840 × 2160 (530,841,600 B) or several 12-megapixel images. The budget is a request total: 16 images of the same size can each have at most 8,388,608 pixels (536,870,912 B / 16 / 4 B per pixel), while a single image may have up to the 16,777,216 pixels of `VLLM_MAX_IMAGE_PIXELS`; raise `VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES` if your clients send many large photos.
- The decode budget does not promise that a long source video fits the separate 256 MiB download limit.
- Repeated URLs and cache hits are charged again. Failed attempts keep their charges for the current request; a new request starts with a fresh budget.
- Size errors are validation failures: the server returns HTTP 400 and the client should not retry unchanged.

## Per-request overrides

Requests that carry a non-empty `mm_processor_kwargs` or `media_io_kwargs` are rejected with HTTP 400 by default. Enable `--trust-request-mm-kwargs` only when all API clients are trusted. Omitted values, `null` and empty dictionaries are accepted. The server-level `--mm-processor-kwargs` and `--media-io-kwargs` remain operator settings. The same policy applies to the render, tokenize, pooling and `run-batch` frontends; the local Python `LLM` API keeps accepting caller-controlled overrides.

Operator settings are part of the startup estimate; request settings are not. The operator's limits recompute the logical budgets for preprocessing and the encoder cache at startup. Only paths that support and enable vision memory profiling also reserve GPU memory from them (the Hy4-flash weights tensor-parallel path does not profile the vision encoder). Neither guarantees that serving never runs out of GPU memory. With `--trust-request-mm-kwargs`, a request can raise image or video size above the operator's limits:

- An item larger than the encoder cache budget is rejected before scheduling, and only that request fails.
- An item within that budget is not rejected by this check, even when it is far above the size estimated at startup. The vision encoder processes the whole item at once; if the GPU runs out of memory there, the engine can stop and fail the other requests on the same server.

When you need larger images or videos, raise the limits with the server-level `--mm-processor-kwargs` instead of relying on per-request overrides.

## Image decoding

- EXIF orientation is applied when encoded images are loaded.
- Transparent images (RGBA, LA, palette transparency and PNG tRNS) are composited onto white before RGB conversion. This matches the Qwen example workflow's [`qwen_vl_utils.to_rgb`](https://github.com/QwenLM/Qwen3-VL/blob/main/qwen-vl-utils/src/qwen_vl_utils/vision_process.py); the generic Transformers RGB converter does not composite alpha. `rgba_background_color` in the image `--media-io-kwargs` selects another RGB color.

## Memory use

The budgets limit admitted and retained media data; they are not a hard ceiling on process memory. Decoders and image conversion make temporary copies, and each concurrent request has its own budget. Image and video preprocessing runs in the API server process; see [System memory and storage](configuration.md#system-memory-and-storage) for a measured burst. Also bound HTTP request bodies, concurrent requests and process or container memory.

## See also

- [Getting started](getting-started.md): the reference multimodal launch options
- [Multimodal launch options](configuration.md#multimodal-input)
- [Support and known limits](known-limits.md#multimodal-input)
