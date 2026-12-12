# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.v1.worker import gpu_worker


@pytest.mark.skip_global_cleanup
def test_worker_selects_stream_before_distributed_init(monkeypatch):
    calls: list[torch.device | str] = []
    worker = SimpleNamespace(
        device_config=SimpleNamespace(device_type="cuda"),
        parallel_config=SimpleNamespace(
            distributed_executor_backend="external_launcher"
        ),
        model_config=SimpleNamespace(dtype=torch.float16),
        local_rank=0,
        rank=0,
        vllm_config=None,
        distributed_init_method="",
    )
    monkeypatch.delenv("NCCL_ASYNC_ERROR_HANDLING", raising=False)
    monkeypatch.setattr(torch.accelerator, "set_device_index", calls.append)
    monkeypatch.setattr(gpu_worker, "current_platform", Mock())
    monkeypatch.setattr(
        gpu_worker, "current_stream", lambda: calls.append("stream"), raising=False
    )

    def stop_at_distributed_init(*args):
        assert calls == [torch.device("cuda:0"), "stream"]
        raise StopIteration

    monkeypatch.setattr(
        gpu_worker, "init_worker_distributed_environment", stop_at_distributed_init
    )
    with pytest.raises(StopIteration):
        gpu_worker.Worker.init_device(worker)
