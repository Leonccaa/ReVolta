# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

from tests.utils import set_lazy_env
from vllm.config import DeviceConfig, ECTransferConfig, VllmConfig
from vllm.distributed.ec_transfer.ec_connector.cpu.protocol import (
    compute_ec_compatibility_hash,
)
from vllm.distributed.ec_transfer.ec_connector.example_connector import (
    ECExampleConnectorMetadata,
)
from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.platforms import current_platform
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
from vllm.v1.executor.uniproc_executor import UniProcExecutor
from vllm.v1.worker.cpu import encoder_worker
from vllm.version import __version__

pytestmark = pytest.mark.skipif(
    not current_platform.is_cpu(), reason="requires the CPU encoder worker"
)


class ProjectionEncoder(nn.Linear):
    def embed_multimodal(self, *, pixels: torch.Tensor) -> torch.Tensor:
        return self(pixels.to(self.weight.dtype))


@pytest.mark.parametrize(
    ("dtype", "hybrid_ple"), [(torch.float16, "0"), (torch.bfloat16, "1")]
)
def test_cpu_encoder_publishes_declared_dtype_with_ple_env(
    dist_init, tmp_path, monkeypatch, dtype, hybrid_ple
):
    set_lazy_env(monkeypatch, "VLLM_WORKER_MULTIPROC_METHOD", None)
    set_lazy_env(monkeypatch, "VLLM_DIST_IDENT", None)
    config = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        ec_transfer_config=ECTransferConfig(
            ec_connector="ECExampleConnector",
            ec_role="ec_producer",
            ec_connector_extra_config={"shared_storage_path": str(tmp_path)},
        ),
    )
    config.model_config = SimpleNamespace(
        model="test-encoder",
        dtype=dtype,
        is_multimodal_model=False,  # Test request below already has processed tensors.
        is_encoder_decoder=False,
        multimodal_config=None,
        seed=0,
        get_inputs_embeds_size=lambda: 2,
    )
    set_lazy_env(monkeypatch, "VLLM_PLE_CPU_OFFLOAD", "1")
    set_lazy_env(monkeypatch, "VLLM_SM70_QWEN38_HYBRID_PLE", hybrid_ple)
    weight = torch.tensor([[0.123456, -0.654321], [0.3, 0.8]], dtype=torch.float32)

    def load_model(*, vllm_config):
        encoder = ProjectionEncoder(
            2, 2, bias=False, dtype=vllm_config.model_config.dtype
        )
        encoder.weight.data.copy_(weight)
        return encoder.eval()

    monkeypatch.setattr(encoder_worker, "get_model", load_model)
    executor = UniProcExecutor(config)
    try:
        (model,) = executor.collective_rpc("get_model")
        assert model.weight.dtype == torch.float32
        assert config.model_config.dtype == dtype

        pixels = torch.tensor([[0.333333, 0.762345]], dtype=torch.float32)
        data = MultiModalKwargsItem(
            {"pixels": MultiModalFieldElem(pixels, MultiModalBatchedField())}
        )
        feature = MultiModalFeatureSpec(
            data, "image", "test-mm", PlaceholderRange(0, 1)
        )
        schedule = SchedulerOutput.make_empty()
        schedule.scheduled_new_reqs.append(
            NewRequestData("request", [0], [feature], None, None, (), 0, None)
        )
        schedule.scheduled_encoder_inputs["request"] = [0]
        schedule.num_scheduled_tokens["request"] = 1
        schedule.total_num_scheduled_tokens = 1
        schedule.ec_connector_metadata = ECExampleConnectorMetadata()
        executor.execute_model(schedule)

        (artifact,) = tmp_path.glob(
            f"**/{feature.identifier}/encoder_cache.safetensors"
        )
        expected_hash = compute_ec_compatibility_hash(
            __version__, config.model_config.model, str(dtype), 0
        )
        with safe_open(artifact, framework="pt", device="cpu") as cache:
            published = cache.get_tensor("ec_cache")
            assert cache.metadata()["compatibility_hash"] == expected_hash
        assert published.dtype == dtype
        torch.testing.assert_close(
            published, F.linear(pixels, weight).to(dtype), rtol=0, atol=0
        )
    finally:
        executor.shutdown()
