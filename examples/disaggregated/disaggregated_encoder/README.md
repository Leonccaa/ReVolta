# Encoder disaggregation proxy

When and how to run a separate encoder, its backends and its speed on CPUs and Macs: [Separate vision encoder](../../../docs/encoder-disaggregation.md).

The proxy supports static encoder and inference URLs, or launcher-managed
registration. Image items assigned to the same encoder are sent together;
audio and video items are sent individually. Each item goes to the encoder
as the client sent it. The encoder keys its embedding by the loaded media and
the request's processing options, or by the client's `uuid`, and reports that
key with the item's placeholder metadata (the patch grid, and for a video its
frame timestamps). The proxy forwards the item to the inference server as an
`image_embeds` or `video_embeds` reference carrying that metadata as JSON
arrays, the encoder's key as its `uuid`, and the encoder's EC transfer
parameters. When the encoder reports no metadata for an item, every item of
that modality is forwarded as the original media, as the encoder received it,
and the Python inference server derives the same key from it. See the
[Rust consumer requirements](../../../docs/encoder-disaggregation.md#how-a-request-flows)
for retries with empty metadata. With Python, `--no-rewrite`
forwards the original media of every request, for troubleshooting and
comparisons.
Other GET requests that the proxy does not handle itself, such as `/version`
and `/metrics`, are answered by an inference server.

Run `vllm serve-epd MODEL --encoder-device cpu --dtype half` for a local
CPU encoder and V100 inference server when CPU encoder support is installed.
Pass additional options as `--encoder-args='--option value'` and
`--engine-args='--option value'`. Set media processing options explicitly in
`--engine-args` only; the launcher forwards them to the encoder. Setting a
media option to a non-default value in `--encoder-args`, or passing `--model`
in either, causes a startup error.
When launching instances separately, use the same API model alias, dtype, and
media processing options on both. A missing encoding fails the request when
the consumer cannot encode locally; settings outside the compatibility
fingerprint must still match. With a CPU encoder, `--dtype auto` selects
`bfloat16` when the GPU supports it and `half` otherwise; V100 uses
`half`. Without a CPU encoder, `auto` is passed through unchanged.
Both backends bind to loopback; the proxy listens on `--host` and `--port`.
The proxy starts immediately: requests fail individually until the backends
are ready. The temporary EC directory follows `TMPDIR`.

## Raising media limits with a separate encoder

The out-of-the-box limits for Qwen3.8 Flash-Next (images resized to at most 1,048,576 pixels, 8 sampled video frames, and 128 images and 1 video per request) are sized for a single server that runs the vision encoder on the same GPU as the language model. With a separate encoder, the vision encoder's weights, compute and activations move to the encoder instance. A larger image limit then costs the inference server mainly more image tokens per image: longer prefill, more KV cache, and room for the larger image embeddings. The inference server receives metadata references instead of the media, so its context length still applies, and its media decode budgets apply when the proxy forwards the media. You can therefore raise the limits for an EPD deployment as your inference server's memory allows, for example by adding `--mm-processor-kwargs.images_kwargs.max_pixels=4194304` to the same `--engine-args` as the inference server's other options; `serve-epd` passes the value to the encoder. On a CPU encoder, encoding time grows with the image size. See [Multimodal input limits](../../../docs/multimodal.md#defaults-and-overrides) for the defaults and how to change them.

When you start the encoder and inference server separately, set the same media processing options on both. With metadata references the inference server takes each item's size from the encoder. When the proxy forwards the original media instead, with the shared-directory connector and an inference server that does not load the vision encoder, a request whose encoding has a different number of rows from the inference server's placeholders fails, and the inference server logs the row-count mismatch; differences that keep the row count unchanged are not detected.

The examples script is a thin entrypoint and requires the same version of the
package to be installed. For deployments that previously mounted only the
script, install the matching package and use `vllm epd-proxy`.

For separately managed instances, run `vllm epd-proxy`. For static routing, start the proxy with `--encode-servers-urls`,
`--decode-servers-urls`, and `--prefill-servers-urls`. Use `none` for the
prefill URLs when each inference server handles both prefill and decode.

For dynamic routing, set `ADMIN_API_KEY` and start with
`--dynamic-registration`. Register ready endpoints using `POST /instances`
and the `X-API-Key` header. The JSON body contains `role` (`encode`, `prefill`,
`decode`, or `prefill_decode`) and `url`. Remove endpoints with
`DELETE /instances?url=<url>` and inspect them with `GET /instances`.
The launcher must register instances again after a proxy restart. The proxy
probes registered endpoints and routes requests to healthy instances.

The proxy carries upstream routing capabilities; they do not change the
project's supported configuration matrix.

With `ECCPUConnector`, size the producer's CPU region to hold its largest
media item. A consumer that relies on remote encodings needs room for all
remaining items in an admitted request that are missing from its runner cache,
even with chunked prefill. Requests that cannot fit fail without repeatedly
fetching and evicting the same encodings.

Each CPU cache block holds one language-model input embedding vector. Entries
use enough blocks for the encoder output width measured at startup, including
DeepStack features.

## Known limitations

NIXL transfer with `ECCPUConnector` is experimental.

- Encoder and inference instances must use releases with the same EC
  protocol version. For shared directories both ends must also use the
  [same layout](../../../docs/encoder-disaggregation.md#how-a-request-flows).
  The fingerprint
  uses the protocol version instead of the full vLLM version that upstream's
  CPU connector uses. NIXL rejects incompatible fingerprints; the
  shared-directory connector reports an error for a missing or incompatible
  fingerprint.
- After a force-kill, manually remove the stopped instance's
  `vllm_ec_*.mmap` file from `/dev/shm` once all its processes have exited.
- Upstream NIXL/UCX can report a handle released while its READ is still
  in flight ([vLLM #71413](https://github.com/vllm-project/vllm/issues/71413),
  [NIXL #2532](https://github.com/ai-dynamo/nixl/issues/2532)); the fix
  ([NIXL #2540](https://github.com/ai-dynamo/nixl/pull/2540)) awaits a release
  after NIXL 1.5.2.
- A cancelled READ from one encoder can keep a request for the same image
  from another encoder waiting until its 60-second budget expires.
- Set the encoder's per-request image limit at least as high as the inference
  engine's, or set `ENCODER_MAX_BATCH_SIZE` to the encoder's limit in the proxy
  to split larger batches; otherwise a merged subrequest can be rejected (400).
- When both instances use `--trust-request-mm-kwargs`, a request containing one
  image and one video with per-video `second_per_grid_ts` fails as a whole.
- Per-item processing kwargs in requests with multiple videos can produce
  different cache keys on the encoder and inference engine.
- An item's `uuid` stands for its content: content that changes behind a URL
  sent with the same `uuid` reuses the earlier embedding.

The proxy incorporates vLLM changes #50390, #52491, #54176, #54242, #56090, #56657, #57095, #57887 and #62573.
