# Multimodal input limits

<a id="allocation-boundaries"></a>

This page lists the limits that apply to image and video input and how an operator changes them: how many items a request may contain, how large images are resized, how many video frames are sampled, and the per-request byte and pixel budgets. It applies to Qwen3.8 Flash-Next, Qwen4-35B-A3B (same processor and defaults as Flash-Next) and Hy4-flash, which take images and video but not audio. The sections after the defaults describe Qwen3.8 Flash-Next; the merge rules, request budgets and per-request override policy apply to all three models.

<a id="defaults-and-overrides"></a>

## Out-of-the-box defaults and how to change them

ReVolta uses the upstream vLLM and Hugging Face settings and keeps their upstream meaning: `max_pixels` / `size.longest_edge`, `min_pixels`, `do_resize`, `max_frames`, `--limit-mm-per-prompt` and `--mm-processor-kwargs`. It only fills in a default for a setting that neither the operator (`--mm-processor-kwargs`, `--limit-mm-per-prompt`) nor a trusted request (`mm_processor_kwargs`) sets. Setting a value replaces that default and nothing else; other keys, such as `min_pixels` or `do_resize`, do not change whether a default applies, except that the Flash-Next video pixel default is not used when the operator turns video resizing off (below).

| | Qwen3.8 Flash-Next | Hy4-flash |
| --- | --- | --- |
| Items per request | 128 images and 1 video | 16 images and 1 video |
| Image pixel budget (`max_pixels`) | 1,048,576 (1024 × 1024 in area) | 1,048,576 (1024 × 1024 in area) |
| Sampled video frames | 8 (model profile) | 16 (video loader); the processor accepts up to 16 (`max_frames`) |
| Video pixel budget, all frames together | 4,194,304 (8 frames of 0.5 MP, about 2,048 visual tokens) | 12,582,912 (about 12,288 visual tokens) |
| Decoded pixels per image or frame (`VLLM_MAX_IMAGE_PIXELS`) | 16,777,216 | 16,777,216 |
| Startup log | `Qwen4Exp image max_pixels=... source=...`, `Qwen4Exp video max_pixels=... source=...`, `Multimodal video num_frames=... source=...` | `HYV4 image max_pixels=... source=...`, `HYV4 video max_pixels=... source=...`, `HYV4 video max_frames=... source=...` |

The startup memory profile uses the same effective values as processing. All three models also log `Multimodal limit image=... source=...` and `Multimodal limit video=... source=...` for the item counts. The log `source` is `default`, `operator` or `request`. The item-count and frame defaults apply on CUDA GPUs, including V100, and on a CPU encoder-only instance, which takes the inference server's defaults; on other platforms, and for other models, the counts in [Item counts per request](#item-counts-per-request) apply.

### Differences from upstream defaults

| Setting | ReVolta default | Upstream default |
| --- | --- | --- |
| Image pixel budget (`max_pixels`) on Flash-Next and Hy4-flash | 1,048,576 | The model's image processor: 16,777,216 for Flash-Next (Qwen3-VL processor), 4,194,304 for Hy4-flash |
| Items per request on Flash-Next and Hy4-flash | 128 images (Hy4-flash: 16) and 1 video | vLLM: 999 per modality. ReVolta for other models: 8 images and 1 video, and on V100 1 image and no video |
| Flash-Next video (`num_frames`, video `max_pixels`) | 8 frames, 4,194,304 pixels | The video loader's 32 frames and the processor's 25,165,824 pixels |
| `VLLM_MAX_IMAGE_PIXELS` | 16,777,216 | 178,956,970 |
| Hy4-flash video (`max_frames`, video `max_pixels`) | 16 frames, 12,582,912 pixels | The processor's 2,048 frames and 61,440,000 pixels |

The upstream 1Cat release scripts disable video and do not set an image pixel limit explicitly; the image processor default still applies.

### Changing a default

Set the value at server level with `--mm-processor-kwargs` or `--limit-mm-per-prompt`. For example, to restore the image budget of the model's processor:

```bash
# Qwen3.8 Flash-Next
--mm-processor-kwargs '{"images_kwargs": {"max_pixels": 16777216}}'
# Hy4-flash
--mm-processor-kwargs '{"images_kwargs": {"max_pixels": 4194304}}'
```

On Hy4-flash, the video processor rejects a video with more frames than `max_frames`. If you raise the loader's frame count with `--media-io-kwargs '{"video": {"num_frames": N}}'`, raise the processor limit with it, for example `--mm-processor-kwargs '{"videos_kwargs": {"max_frames": N}}'`. To restore all Hy4-flash checkpoint limits:

```bash
--mm-processor-kwargs '{"images_kwargs": {"max_pixels": 4194304}, "videos_kwargs": {"max_frames": 2048, "max_pixels": 61440000}}'
```

`--limit-mm-per-prompt '{"image": 4}'` changes only the image count; the video count keeps its default of 1. `'{"image": 16, "video": 0}'` disables video.

A request can change processor settings only when the server runs with `--trust-request-mm-kwargs`, and such a request is not covered by the startup estimate; see [Per-request overrides](#per-request-overrides). Prefer the server-level settings.

### Turning off resizing

`do_resize: false` turns off resizing as each image processor defines it, and the two processors differ:

- **Qwen3.8 Flash-Next** (Qwen2-VL image processor): the image is neither resized nor checked against `max_pixels`, so only the media loader limits bound it: `VLLM_MAX_IMAGE_PIXELS` (16,777,216 by default) per image and the request decode budget `VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES`. One image can then take up to about 16,000 visual tokens (16,384 at 4096 × 4096) instead of 1,024. The startup estimate assumes the largest image that `VLLM_MAX_IMAGE_PIXELS` allows, so the encoder cache and memory profile grow to match and less memory is left for the KV cache. With `VLLM_MAX_IMAGE_PIXELS=0` (no per-image limit), the estimate uses the request decode budget instead, `VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES` / 4 pixels (131,072 tokens by default); with both set to 0, it uses the checkpoint's `max_pixels` (16,777,216), not a configured `max_pixels`, and a larger image is rejected when its tokens exceed the encoder cache. The image sides must still be multiples of 32 (patch size × merge size); for example, 1280 × 720 fails with an error.
- **Hy4-flash**: the image processor still checks `max_pixels` without resizing. With only `do_resize: false`, an image above 1,048,576 pixels is rejected with `Image exceeds max_pixels with resizing disabled`, and an image whose sides are not multiples of 32 is rejected with `Image dimensions must align with patch_size * merge_size`. To accept larger images, also set `max_pixels`, for example `{"images_kwargs": {"do_resize": false, "max_pixels": 4194304}}`. The startup estimate uses the largest aligned image within `max_pixels`.

For video on Hy4-flash, `do_resize: false` stops per-frame resizing, but the processor still checks the video pixel budget: 16 frames of 1024 × 1024 are rejected with `Processed video exceeds its total max_pixels budget`. To accept larger video, set the video `max_pixels` explicitly. On Qwen3.8 Flash-Next, video without resizing is not covered by the startup estimate; see [Support and known limits](known-limits.md#multimodal-input).

### Profiling options in `--limit-mm-per-prompt`

`--limit-mm-per-prompt` also accepts a mapping per modality, for example `'{"image": {"count": 16, "width": 1024, "height": 1024}, "video": {"count": 1, "num_frames": 16}}'` (Hy4-flash). `width`, `height` and `num_frames` set the dummy input of the startup memory profile only. They do not resize or limit real input; use `--mm-processor-kwargs` and `--media-io-kwargs` for that. Values smaller than the real limits make the profile underestimate memory use. The Qwen3.8 Flash-Next dummy video has 2 frames, and a larger `num_frames` is ignored with a warning.

### With a separate encoder

When the vision encoder runs as a separate deployment, you can raise these defaults. The vision encoder then runs on the encoder GPUs, so larger images mainly cost prefill time and KV cache on the main model's GPUs. The main model's server receives each image and video as a reference with its patch grid (and, for a video, its frame timestamps) instead of the media, so it does not decode or resize them again. Both deployments must use the same processing settings; see [Raising media limits with a separate encoder](../examples/disaggregated/disaggregated_encoder/README.md#raising-media-limits-with-a-separate-encoder).

## How settings are merged

Operator and request `mm_processor_kwargs` are merged as in upstream vLLM ([#56372](https://github.com/vllm-project/vllm/pull/56372)):

- Nested values merge field by field: a request that sets one field keeps the operator's other fields.
- Each processor scope (`images_kwargs`, `videos_kwargs`) is merged separately. For a key in that scope the precedence is operator top-level < operator scoped < request top-level < request scoped.
- A top-level key goes to every scope whose processor accepts it, so a top-level `max_pixels` changes both images and video. Use `images_kwargs` or `videos_kwargs` to change one of them.
- `min_pixels` / `max_pixels` and `size.shortest_edge` / `size.longest_edge` are the same setting. On Flash-Next, as on the other Qwen-VL models, a request's missing alias is completed before the merge, so a request value wins over the operator's in either form. Hy4-flash, as upstream, does not complete aliases. When a merged scope holds both forms, both processors use `max_pixels` / `min_pixels`. Give each limit in one form to avoid surprises.

## Item counts per request

On CUDA and on a CPU encoder-only instance, Flash-Next and Qwen4-35B-A3B allow 128 images and Hy4-flash 16 images, each with 1 video, and Muse Glimmer 16 images and no video, per request unless you set `--limit-mm-per-prompt` (see [above](#defaults-and-overrides)).

The count is checked when the request arrives, and it is the loosest of the limits on a request with many images:

- **Context.** At the default 1,048,576-pixel budget an image takes up to about 1,024 tokens, so 128 images take up to about 131,000 tokens of `--max-model-len`, before any text. A chat that resends its earlier images sends them, and counts them, again.
- **Decode budget.** `VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES` counts original images before resizing; see [Request budgets](#request-budgets).
- **Raw-media items.** `VLLM_MAX_MEDIA_REQUEST_ITEMS` (129) holds 128 images and 1 video.

The count does not change the GPU memory profile. With the ECCPUConnector it sizes the host region; see [Encoder output cache in host memory](#encoder-output-cache-in-host-memory).

The rest of this section is about other models.

For other models on V100, the engine allows only **1 image and no video** per request unless you set `--limit-mm-per-prompt`. This V100 default applies on pre-Ampere GPUs when the V100 attention path is active (`VLLM_SM70_FLASH_ATTN_V100=1`, the default) and the attention backend is unset, `FLASH_ATTN_V100` or `FLASHINFER_SM70`. The engine then logs `Using SM70 Flash-V100 multimodal default: image=1, video=0`, and a second image is rejected with `At most 1 image(s) may be provided in one prompt`.

So for other models, always set `--limit-mm-per-prompt` on V100, and include `"video"`: a value that leaves out `"video"` sets video to 0 (disabled).

- `--limit-mm-per-prompt '{"image": 128, "video": 1}'` gives the Flash-Next counts.
- `--limit-mm-per-prompt '{"image": 8, "video": 1}'` gives the generic counts. A lower image count leaves more host memory for bursts of large images.

Other rules:

- The count covers the **whole request**, including images in earlier chat messages, not only the latest message.
- A count of zero disables that modality.
- For other models, images left out of the option default to 8, and video to 1 except on V100, where it becomes 0. For example, `'{"video": 1}'` allows 8 images.
- These counts are separate from the request-wide item ceiling `VLLM_MAX_MEDIA_REQUEST_ITEMS` (below). Count overrides cannot bypass the byte, pixel or frame ceilings.
- Embedding-only and UUID-only cache references do not fetch raw media and are outside the raw-media byte accounting. The count limits still apply to them, except for precomputed embeddings with `--enable-mm-embeds` when that modality's count is 0.

## Image size

The model's image processor resizes each image to at most **1,048,576 pixels (1024 × 1024 in area)**. Larger decoded images are resized, not rejected. HF's `smart_resize` keeps the aspect ratio and aligns both sides to multiples of 32 pixels, and the checkpoint's other preprocessing rules still apply; for example, 800 × 600 becomes 800 × 608. Near the limit, even a smaller image can change size because of the 32-pixel rounding: 977 × 1073 becomes 960 × 1056 under this budget, against 992 × 1088 under the checkpoint's own budget.

Small text can become blurry when a large image is reduced. Crop the relevant region, or raise the budget when fine detail matters. The default, how to change it and the startup log are described [above](#defaults-and-overrides).

- Memory profiling uses the same budget: at most 1,024 image tokens per image by default, against 16,384 with the checkpoint's budget. A smaller image budget does not by itself guarantee a larger KV cache; encoder and KV memory also depend on video input and the measured GPU allocations.

## Video frames

The Python and Rust frontends accept pre-sampled frames as a single `video_url` with the form `data:video/jpeg;base64,<frame1>,<frame2>,...`. Encode each JPEG separately and use the same dimensions for every frame. The loader takes the first `num_frames` frames in order and defaults to one frame per second. All supplied frames count toward the encoded byte limit, including frames past the cutoff.

Flash-Next and Qwen4-35B-A3B sample at most **8 frames** per video by default, and the video processor resizes all frames together to at most **4,194,304 pixels** (8 frames of about 724 × 724 in area). The vision encoder pairs consecutive frames, so 8 frames give 4 temporal positions; 4 frames gave only 2, too few to keep three scenes of a video apart. An 8-frame video takes at most about 2,048 visual tokens, which the startup profile assumes, so the per-step encoder budget stays at `--max-num-batched-tokens` (8,192 in the reference launch). A video with an odd frame count, a single frame included, gets its last frame repeated to an even count before resizing, so its frames are sized for the padded count and it stays within that estimate (except when the budget per frame is small and the video very wide or tall: each frame side is at least 32 pixels). The estimate uses the server's budget; a trusted request that raises the video budget is not covered by it. With video resizing off at server level (`do_resize: false`, flat or in `videos_kwargs`, which wins), a video is not resized at all; the startup estimate then uses an explicit video `max_pixels` or the checkpoint's 25,165,824 pixels (12,288 tokens), and does not cover every unresized video. Other models, Hy4-flash included, keep the video loader's 16 frames. The reference launch states the frame count with `--media-io-kwargs '{"video": {"num_frames": 8}}'`. To sample more frames, set a larger `num_frames` there (up to `VLLM_MAX_VIDEO_FRAMES`) and raise the video budget with it, for example `--mm-processor-kwargs '{"videos_kwargs": {"max_pixels": 8388608}}'` for 16 frames of 0.5 MP; otherwise the frames are made smaller to fit. An operator can also set `fps`; the loader then samples the smaller of `num_frames` and the frames that `fps` gives. When a trusted request overrides one of them, the other inherited field is cleared; a request that sets only `fps` therefore samples up to the loader's own 16 frames, not 8. `num_frames=-1` loads all frames only when that count fits the frame ceiling and the decode budget; this is checked before the frames are allocated.

The frame ceiling (`VLLM_MAX_VIDEO_FRAMES`, default 64) and the decode budget apply after these settings are merged. Video backends that cannot account for frames before decoding are rejected while the decode budget is enabled.

In 0.2.0 with Transformers 5.x, every Qwen3-VL video request failed with HTTP 400: the HF processor saw video placeholder tokens in the prompt text and no videos with them. The startup multimodal warmup failed the same way, so images were never warmed either; image-only and text-only requests were unaffected. Fixed in 0.2.1 ([#397](https://github.com/Leonccaa/ReVolta/pull/397)).

## Request budgets

These server environment variables bound the media in one request. Set a variable to zero to disable that ceiling. Requests cannot raise them.

With [disaggregated encoding](encoder-disaggregation.md), the byte limits apply to each request **received by the encoder**. The Router can batch images and send each video separately. A chat request can therefore exceed the combined input or decode budget even when each encoder request fits. Use a single frontend with local encoding if you need one byte budget across the entire chat request.

| Variable | Default | Scope |
| --- | ---: | --- |
| `VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB` | 256 MiB | One remote response, including decompressed HTTP content and cached response bytes |
| `VLLM_MAX_MEDIA_REQUEST_BYTES` | 268435456 B (256 MiB) | All encoded bytes in the request, from HTTP, data URLs, files and download-cache hits |
| `VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES` | 536870912 B (512 MiB) | All decoded image and sampled-video rasters in the request, counted at four bytes per pixel |
| `VLLM_MAX_MEDIA_REQUEST_ITEMS` | 129 | All fetched raw-media items in the request, across modalities |
| `VLLM_MAX_IMAGE_PIXELS` | 16777216 | Pixels per image or video frame, before resizing |
| `VLLM_MAX_VIDEO_FRAMES` | 64 | Sampled frames per video |

- The single-response limit stops one large download; the request limits stop many smaller inputs.
- Images are charged at their original size, before resizing, so the default 512 MiB holds about 128 original images of 1 megapixel: a request with many large photos is refused before they are resized. The default decode budget fits 16 frames of 3840 × 2160 (530,841,600 B) or several 12-megapixel images. The budget is a request total: 16 images of the same size can each have at most 8,388,608 pixels (536,870,912 B / 16 / 4 B per pixel), while a single image may have up to the 16,777,216 pixels of `VLLM_MAX_IMAGE_PIXELS`; raise `VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES` if your clients send many large photos.
- The decode budget does not promise that a long source video fits the separate 256 MiB download limit.
- Image pixels are decoded only when needed: an image that hits the multimodal processor cache is not decoded and adds nothing to the decode budget. Plain requests key an image by its encoded bytes. An image sent with an explicit UUID is keyed by that UUID: on a hit it is not decoded, and the caller guarantees that the same UUID always means the same content.
- Repeated URLs and media download cache hits are still charged to the item and encoded-byte budgets. Failed attempts keep their charges for the current request; a new request starts with a fresh budget.
- Size errors are validation failures: the server returns HTTP 400 and the client should not retry unchanged.

## Per-request overrides

Requests that carry a non-empty `mm_processor_kwargs` or `media_io_kwargs` are rejected with HTTP 400 by default. Enable `--trust-request-mm-kwargs` only when all API clients are trusted. Omitted values, `null` and empty dictionaries are accepted. The server-level `--mm-processor-kwargs` and `--media-io-kwargs` remain operator settings. The same policy applies to the render, tokenize, pooling and `run-batch` frontends; the local Python `LLM` API keeps accepting caller-controlled overrides.

Operator settings are part of the startup estimate; request settings are not. The operator's limits recompute the logical budgets for preprocessing and the encoder cache at startup. Only paths that support and enable vision memory profiling also reserve GPU memory from them (the Hy4-flash weights tensor-parallel path does not profile the vision encoder). Neither guarantees that serving never runs out of GPU memory. With `--trust-request-mm-kwargs`, a request can raise image or video size above the operator's limits:

- An item larger than the encoder cache budget is rejected before scheduling, and only that request fails.
- An item within that budget is not rejected by this check, even when it is far above the size estimated at startup. The vision encoder processes the whole item at once; if the GPU runs out of memory there, the engine can stop and fail the other requests on the same server.

When you need larger images or videos, raise the limits with the server-level `--mm-processor-kwargs` instead of relying on per-request overrides.

## Image decoding

- PNG, JPEG, WebP, GIF, BMP, TIFF, JPEG 2000 and the other still-image formats that Pillow decodes itself are accepted. AVIF, BLP, EPS, ICNS, ICO and WMF images are refused with HTTP 400: their size cannot be checked before decoding, or decoding them runs an external program. Convert such images to PNG or JPEG.
- The size limits are checked against the file header, before the pixels are decoded.
- EXIF orientation is applied when encoded images are loaded.
- Transparent images (RGBA, LA, palette transparency and PNG tRNS) are composited onto white before RGB conversion. This matches the Qwen example workflow's [`qwen_vl_utils.to_rgb`](https://github.com/QwenLM/Qwen3-VL/blob/main/qwen-vl-utils/src/qwen_vl_utils/vision_process.py); the generic Transformers RGB converter does not composite alpha. `rgba_background_color` in the image `--media-io-kwargs` selects another RGB color.

## Memory use

The budgets limit admitted and retained media data; they are not a hard ceiling on process memory. Decoders and image conversion make temporary copies, and each concurrent request has its own budget. Image and video preprocessing runs in the API server process; see [System memory and storage](configuration.md#system-memory-and-storage) for a measured burst. Also bound HTTP request bodies, concurrent requests and process or container memory.

`--mm-max-new-images N` limits each request to N images that the frontend process has not seen before; it is off by default. Use it to bound the frontend memory that one request can need: new images are decoded and preprocessed in the API server process, so a request with many new images raises that process's peak memory (the measurement below gives the size for one image). Earlier images still count toward `--limit-mm-per-prompt` and are processed again if evicted from the processor cache. A request over the limit returns HTTP 400 with instructions to send the images over several turns. "Seen" is per frontend process: it is not shared between API server processes (`--api-server-count > 1`, the default with data parallelism) and is lost when the frontend restarts. A long chat that resends its earlier images can then be rejected, so enable the limit only with a single API server process and only if you accept this. The frontend keeps one hash per distinct image it accepts, so this index grows with the number of distinct images until restart. In a measurement on Flash-Next, one new 1080p JPEG added about 35 MiB of peak frontend memory.

<a id="single-item-size-limits"></a>

## Single-item size limits

Each image or video is encoded as one item. The vision encoder needs temporary memory that grows with the item's token count, on top of the item's output embeddings. When the prefill lane handles multimodal input (the default with the lane on), the lane runs every encoder pass, and the main path keeps no encoder memory. Start-up profiling sizes this memory for the largest item the configuration allows.

An item's temporary memory fits inside memory that is already reserved, up to a limit. For the lane, the limit is the lane's forward activation peak. For the main path (lane off), the limit is the main forward peak. An item at or below this limit costs no KV cache. A larger item reduces the KV cache on every rank by the difference.

Measured on V100 32 GB with 8,192-token prefill chunks, items from 1,024 to 16,384 tokens, images and video:

| Model | Path | Forward peak per rank | Largest item with no KV cost | KV cost per extra 1,000 tokens |
| --- | --- | ---: | ---: | ---: |
| Qwen4-35B-A3B, TP2 | lane | 676 MiB | about 7,700 tokens | 87.5 MiB |
| Qwen4-35B-A3B, TP2 | main (lane off) | 804 MiB | about 9,200 tokens | 87.5 MiB |
| Qwen4-35B-A3B, TP4 | lane | 951 MiB | about 13,600 tokens | 69.9 MiB |
| Qwen3.8 Flash-Next, TP4 | lane | 1,005 MiB | about 14,600 tokens | 68.9 MiB |
| Qwen3.8 Flash-Next, TP4 | main (lane off) | 1,039 MiB | about 15,100 tokens | 68.9 MiB |

Encoder temporary memory grows linearly with tokens, with no faster-growing term: about 87.5 MiB per 1,000 tokens per rank at TP2 and about 69 MiB at TP4. Images and video of the same token count take the same memory.

The TP2 and TP4 Qwen4-35B-A3B rows differ in more than the tensor-parallel size: the TP2 run used NVFP4 weights and 4 sequences, the TP4 run FP8 weights and 16 sequences. The forward peaks therefore do not show the effect of TP alone.

### Working out the limit for your setup

1. Start once with the default item limits and read the forward peak per rank from the start-up log. Default items stay below the forward peak, so the logged peak is the forward peak. With the lane on, use the activation peak in the line `Prefill lane takes ... GiB from the KV cache on this rank (... GiB held, ... GiB activation peak beside the main forward)`. With the lane off, start with `VLLM_SM70_LOG_MEMORY_PEAKS=1` and use `torch peak increase` in the `Memory budget` line.
2. Take the encoder's memory per 1,000 tokens from the table above for your TP size (about 87.5 MiB at TP2, about 69 MiB at TP4).
3. The largest item with no KV cost is about forward peak / (MiB per 1,000 tokens) × 1,000 tokens. For example, Flash-Next TP4 with the lane on: 1,005 / 68.9 × 1,000 = about 14,600 tokens.
4. A larger item takes (item tokens - that limit) / 1,000 × (MiB per 1,000 tokens) from the KV cache of every rank. For example, a 16,384-token item on Flash-Next TP4 with the lane on takes (16,384 - 14,600) / 1,000 × 68.9 = about 123 MiB per rank.

The forward peak depends on the model, the chunk size and the batch settings. Check it again if you change `--max-num-batched-tokens`, `--max-num-seqs` or the lane's chunk size.

### Token count of an item

Qwen4-35B-A3B and Flash-Next use 16 × 16 patches merged 2 × 2, and video frames in pairs:

- image tokens = (width / 32) × (height / 32)
- video tokens = (frames / 2) × (width / 32) × (height / 32) = total pixels of all frames / 2,048

| Tokens | Image | Video (frames × frame size) |
| ---: | --- | --- |
| 1,024 | 1024 × 1024 (1 MP, the default limit) | 16 × 512 × 256, or 8 × 512 × 512 |
| 2,048 | 2048 × 1024 | 16 × 512 × 512, or 8 × 1024 × 512 (the default limit: 4 MP over all frames) |
| 4,096 | 2048 × 2048 | 16 × 1024 × 512, or 8 × 1024 × 1024 |
| 8,192 | 4096 × 2048 | 16 × 1024 × 1024, or 8 × 2048 × 1024 |
| 16,384 | 4096 × 4096 | 16 × 2048 × 1024, or 8 × 2048 × 2048 |

### Raising the limits

The defaults (1,024-token images, 2,048-token video) cost no KV cache in any configuration above. Items up to 4,096 tokens (2048 × 2048 images, 16 × 1024 × 512 video) cost none in any of them either; at TP4, items up to 8,192 tokens cost none. To raise the limits, set `max_pixels` per modality, for example:

```bash
--mm-processor-kwargs '{"images_kwargs": {"max_pixels": 16777216}, "videos_kwargs": {"max_pixels": 33554432}}'
--media-io-kwargs '{"video": {"num_frames": 16}}'
```

The video `max_pixels` counts all frames together. Items above the limit in the table still work, but each extra 1,000 tokens takes the KV cost in the table from every rank, and the encoder cache grows to hold the largest item.

## Encoder output cache in host memory

Flash-Next and Qwen4-35B-A3B keep the encoder outputs of images and video in a host memory region of the ECCPUConnector unless you set `--ec-transfer-config`, or turn off both images and video (`--language-model-only`, or limits of 0). The default caches only this server's own outputs: it does not turn on `--enable-mm-embeds`, and embedding inputs still need their tensors. A single server is an `ec_both` instance without a remote peer (no NIXL): an image seen again, in a later turn or another request, is loaded from the region instead of being encoded again, and each step copies only the rows it uses to the GPU. The default has the region size and transfer role of starting with the following; the explicit setting also accepts metadata-only embedding inputs, which the default does not:

```bash
--ec-transfer-config '{"ec_connector": "ECCPUConnector", "ec_role": "ec_both", "ec_connector_extra_config": {"ec_cpu_bytes": 4294967296}}'
```

`ec_cpu_bytes` defaults to the encoder outputs of one prompt of `--max-model-len` tokens, rounded up to whole GiB, plus 1 GiB: about 4 GiB for Flash-Next at 512K (one 512K prompt takes about 2.5 GiB). This is a provisional value until the re-encoding rate and memory use are measured on hardware.

- **Larger** keeps outputs longer, so fewer images are encoded again, and takes more host memory for as long as the server runs. Outputs are evicted least recently used first.
- **Smaller** encodes images again more often. The region must hold the outputs of one request of the full context, plus the encoder cache tokens (`--encoder-cache-size`, by default the batched-token budget) whose outputs stay pinned until the GPU encoder cache evicts them, each output in whole blocks. Every encoder output token takes a prompt position, so one request has at most `--max-model-len` of them, however large its images or videos are. The default `ec_cpu_bytes` meets this with the default encoder cache; with a larger `--encoder-cache-size` it may not, so size the region from the error. An explicit smaller region is refused even if your images are small, so lower `--max-model-len` or `--encoder-cache-size` instead. The server refuses to start below that and gives the size it needs, also with `--skip-mm-profiling`; with `--max-model-len -1` it checks the final context length. It also refuses a region larger than the available host memory (`VLLM_HOST_MEMORY_PREFLIGHT=warn` or `off` turns this into a warning or skips it).
- **Shared memory:** the region is a file in `/dev/shm` (tmpfs), filled whole at startup. `/dev/shm` must hold it together with the shared memory already in use, such as the Host KV pool; the startup check does not look at `/dev/shm`. Docker gives a container 64 MiB of `/dev/shm` by default, so the server fails while filling the region: set `--shm-size` (or `--ipc=host`) to cover all of them.
- A request waits, instead of failing, while the outputs of the requests running beside it leave no room for its own. When requests wait both in the queue and beside it, the scheduler first takes the one of the two queue heads that arrived earlier, text-only requests included; this does not promise a strict global arrival order. With `--scheduling-policy priority` the heads are compared by priority first.

`mm_processor_cache_gb` (default 4) is a separate cache of preprocessed inputs and is not changed. An `--ec-transfer-config` you set is used as is; see [encoder disaggregation](encoder-disaggregation.md) for the other roles.

## libmtmd for CPU encoder-only instances

Install `revolta-encoder` and `revolta-mtmd-libs` (see [Installing libmtmd](encoder-disaggregation.md#installing-libmtmd); both are on PyPI) and use a local encoder checkpoint directory:

```bash
vllm serve ./encoder-checkpoint --mm-encoder-only --mm-encoder-backend mtmd \
  --ec-transfer-config '{"ec_connector":"ECExampleConnector","ec_role":"ec_producer","ec_connector_extra_config":{"shared_storage_path":"./ec"}}'
```

The backend supports Flash-Next and Hy4-Flash VL with the shared-directory
ExampleConnector. It uses CPU on Linux x86_64 and Metal on macOS arm64.
On Debian and Ubuntu, install `libgomp1` to provide `libgomp.so.1`.
The default backend is Torch. Only the shared-directory connector lets a
request fail cleanly when the encoder does not publish a bad output.

At startup, the encoder reads the checkpoint's tokenizer, processor
configuration and vision safetensors index and shards. It generates a minimal
vocabulary and a F16 mmproj under `VLLM_CACHE_ROOT`. Explicit
`--video-pruning-rate` values above zero are unsupported for Flash-Next.
Use checkpoint-default pixel rescaling and normalization. The same processor
still controls image resizing and video frame sampling.
For a separately deployed encoder, you can raise the server-level image limit
with `--mm-processor-kwargs`. Set the same value on the inference server;
`vllm serve-epd` passes the inference server's value to the encoder.
Request-level increases beyond that budget can fail the token count check.

libmtmd runs in the same precision class as V100 FP16 encoding: Flash-Next
rounds convolution inputs to FP16, and Hy4-Flash VL uses tanh GELU.
Bad outputs are not published, and the consumer fails the request.
After an item is rejected, requests with the same cache key keep failing until
the encoder evicts it from its cache or the encoder is restarted.

## Faster vision encoding on V100

The optional `_onecat_sm70` module replaces PyTorch's attention in the vision encoders of Qwen3.8, Qwen4, Hy4-Flash VL, Mistral 5 Nano and other models with FP16 attention heads of 64, 72, 80, 96 or 128 channels. Muse Glimmer encodes images in FP32 and does not use it. It needs no setting once installed. It is built together with the Nano extension: [Build the optional extension from source](mistral5-nano.md#build-the-optional-extension-from-source).

On one 16 GB V100 with random inputs and four attention heads of 72 channels (Qwen), one layer's attention took:

| Images in the batch | Before | After |
| --- | ---: | ---: |
| One of 1,024 patches | 0.21 ms | 0.08 ms |
| One of 4,096 patches | 1.17 ms | 0.51 ms |
| Four of 2,048 patches | 1.36 ms | 0.52 ms |

The error against an FP32 reference is about the same as before. The rest of the encoder is unchanged, so a whole image gains less.

## See also

- [Getting started](getting-started.md): the reference multimodal launch options
- [Separate vision encoder](encoder-disaggregation.md): running the encoder as its own instance, on the GPU host, its CPU or another machine
- [Multimodal launch options](configuration.md#multimodal-input)
- [Support and known limits](known-limits.md#multimodal-input)
