# Encoder disaggregation proxy

The proxy supports static encoder and inference URLs, or launcher-managed
registration. Image items assigned to the same encoder are sent together;
audio and video items are sent individually. Original media is forwarded to
the inference server, together with the encoder's EC transfer parameters.

For static routing, start the proxy with `--encode-servers-urls`,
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

The proxy incorporates vLLM changes #52491, #57095, #54176 and #56657.
