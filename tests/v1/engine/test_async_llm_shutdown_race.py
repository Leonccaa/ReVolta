# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
from types import SimpleNamespace

import pytest

from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.exceptions import EngineDeadError
from vllm.v1.engine.output_processor import OutputProcessor, RequestOutputCollector


@pytest.mark.asyncio
@pytest.mark.parametrize("from_thread", [False, True])
async def test_shutdown_fails_in_flight_request(from_thread, monkeypatch):
    monkeypatch.setattr("vllm.v1.engine.async_llm.shutdown_prometheus", lambda: None)
    processor = OutputProcessor(None, log_stats=False)
    queue = RequestOutputCollector(RequestOutputKind.DELTA, "req")
    processor.request_states["req"] = SimpleNamespace(queue=queue)

    # Keep the handler blocked before it can read the engine's final error.
    handler = asyncio.create_task(asyncio.Event().wait())
    engine = SimpleNamespace(output_processor=processor, output_handler=handler)
    request = asyncio.create_task(queue.get())
    await asyncio.sleep(0)

    if from_thread:
        await asyncio.to_thread(AsyncLLM.shutdown, engine)
    else:
        AsyncLLM.shutdown(engine)

    with pytest.raises(EngineDeadError):
        await asyncio.wait_for(request, timeout=2)
    assert handler.cancelled()
