# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy

import pytest

from examples.disaggregated.disaggregated_encoder import disagg_epd_proxy as proxy

pytestmark = pytest.mark.cpu_test


class Response:
    status = 200

    def __init__(self, body):
        self.body = body

    async def json(self):
        return self.body

    def raise_for_status(self):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass


class Session:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def post(self, url, *, json, headers):
        self.requests.append(copy.deepcopy(json))
        response = Response(next(self.responses))

        class AwaitableResponse:
            def __await__(self):
                async def get():
                    return response

                return get().__await__()

            async def __aenter__(self):
                return response

            async def __aexit__(self, *args):
                pass

        return AwaitableResponse()


@pytest.mark.asyncio
@pytest.mark.parametrize("with_prefill", [False, True])
async def test_proxy_forwards_encoder_params(monkeypatch, with_prefill):
    params = {"image-a": {"peer_host": "encoder", "peer_port": 1234}}
    other = {"image-b": {"peer_host": "encoder", "peer_port": 1234}}
    encoder = Session([{"ec_transfer_params": params}, {"ec_transfer_params": other}])
    prefill = Session([{"kv_transfer_params": {"remote_engine_id": "prefill"}}])
    decoder = Session([{"result": "ok"}])
    monkeypatch.setattr(proxy, "encode_session", encoder)
    monkeypatch.setattr(proxy, "prefill_session", prefill)
    monkeypatch.setattr(proxy, "decode_session", decoder)
    request: dict[str, object] = {
        "model": "model",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "image-a"}},
                    {"type": "image_url", "image_url": {"url": "image-b"}},
                ],
            }
        ],
    }
    if with_prefill:
        request["ec_transfer_params"] = None

    result = await proxy.forward_non_stream(
        request,
        "request",
        ["http://encoder"],
        "http://prefill" if with_prefill else "",
        "http://decoder",
    )

    assert result == {"result": "ok"}
    assert len(encoder.requests) == 2
    assert decoder.requests[0]["ec_transfer_params"] == params | other
    if with_prefill:
        assert prefill.requests[0]["ec_transfer_params"] == params | other
        assert decoder.requests[0]["kv_transfer_params"] == {
            "remote_engine_id": "prefill"
        }
