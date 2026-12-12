# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import Mock

import pytest
import torch

from vllm.compilation import cuda_graph as cg


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("gc_disable", [False, True])
def test_capture_empty_cache(monkeypatch, gc_disable):
    mode = cg.CUDAGraphMode.PIECEWISE
    ctx = Mock(cudagraph_runtime_mode=mode, batch_descriptor=cg.BatchDescriptor(1))
    monkeypatch.setattr(cg, "current_platform", Mock(device_type="cuda"))
    device = getattr(torch, cg.current_platform.device_type)
    monkeypatch.setattr(cg, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(cg, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(cg, "validate_cudagraph_capturing_enabled", Mock())
    monkeypatch.setattr(cg, "set_graph_pool_id", Mock())
    monkeypatch.setattr(cg, "get_offloader", Mock())
    monkeypatch.setattr(cg, "current_stream", Mock())
    monkeypatch.setattr(device, "CUDAGraph", Mock())
    backend = Mock()
    accelerator = Mock()
    monkeypatch.setattr(device, "empty_cache", backend)
    monkeypatch.setattr(torch.accelerator, "empty_cache", accelerator)

    def enter_graph(*args, **kwargs):
        torch.accelerator.empty_cache()
        device.empty_cache()
        raise RuntimeError("stop at graph entry")

    monkeypatch.setattr(device, "graph", enter_graph)
    wrapper = cg.CUDAGraphWrapper(
        Mock(), Mock(), mode, cg.CUDAGraphOptions(gc_disable=gc_disable)
    )
    with pytest.raises(RuntimeError, match="stop at graph entry"):
        wrapper()
    assert backend.call_count == accelerator.call_count == (0 if gc_disable else 1)
    assert device.empty_cache is backend
    assert torch.accelerator.empty_cache is accelerator
