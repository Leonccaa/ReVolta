# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from types import SimpleNamespace

import gguf
import pytest
import torch
from safetensors.torch import load_file, save_file

from vllm.config import ECTransferConfig
from vllm.config.multimodal import MultiModalConfig
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
from vllm.distributed.ec_transfer.ec_connector.example_connector import (
    ECExampleConnector,
    ECExampleConnectorMetadata,
)
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    MultiModalSharedField,
    PlaceholderRange,
)
from vllm.v1.worker.cpu import encoder_worker
from vllm.v1.worker.cpu.mtmd import convert, encoder, native
from vllm.v1.worker.gpu import ec_connector
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache


@pytest.mark.parametrize(
    "architecture",
    ["Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration"],
)
def test_mtmd_uses_server_image_budget(monkeypatch, architecture):
    monkeypatch.setattr(encoder.sys, "platform", "linux")
    monkeypatch.setattr(encoder.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(
        encoder, "current_platform", SimpleNamespace(is_cpu=lambda: True)
    )
    image = {"image_mean": [0.5] * 3, "image_std": [0.5] * 3}
    monkeypatch.setattr(encoder, "MtmdLibrary", lambda: None)
    monkeypatch.setattr(encoder, "processor_configs", lambda *args: (image, image))
    monkeypatch.setattr(encoder, "prepare_gguf", lambda *args: (None, None))
    processor = SimpleNamespace(
        image_processor=SimpleNamespace(size={"longest_edge": 262144}),
    )
    monkeypatch.setattr(
        encoder.MULTIMODAL_REGISTRY,
        "get_processing_info",
        lambda model: SimpleNamespace(get_hf_processor=lambda: processor),
    )
    monkeypatch.setattr(
        encoder, "MtmdContext", lambda *args: SimpleNamespace(max_tokens=args[-1])
    )
    vision = SimpleNamespace(
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=1,
        deepstack_visual_indexes=[],
    )
    model = SimpleNamespace(
        model="test",
        architecture=architecture,
        get_multimodal_config=MultiModalConfig,
        hf_config=SimpleNamespace(vision_config=vision),
        dtype=torch.float32,
    )
    config = SimpleNamespace(
        model_config=model,
        ec_transfer_config=ECTransferConfig(
            ec_connector="ECExampleConnector", ec_role="ec_producer"
        ),
    )
    encoder.validate_mtmd_config(config)
    instance = encoder.MtmdEncoder(config)
    assert instance.context.max_tokens == 256
    assert instance.context.max_tokens != 64


def test_mtmd_converts_qwen4_moe_projector(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path / "cache"))
    config = {
        "model_type": "qwen4_moe",
        "vision_config": {
            "depth": 1,
            "out_hidden_size": 2048,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "hidden_size": 2,
            "intermediate_size": 4,
            "num_heads": 1,
            "num_position_embeddings": 4,
            "deepstack_visual_indexes": [],
        },
    }
    processor = {
        "image_mean": [0.5] * 3,
        "image_std": [0.5] * 3,
        "size": {"longest_edge": 1024},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "tokenizer.json").write_text('{"added_tokens": []}')
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(processor))
    (tmp_path / "video_preprocessor_config.json").write_text(json.dumps(processor))
    save_file(
        {
            "model.visual.merger.linear_fc2.bias": torch.ones(2048),
            "model.language_model.embed_tokens.weight": torch.ones(1, 2048),
        },
        tmp_path / "model.safetensors",
    )

    _, projector = convert.prepare_gguf(tmp_path, processor, processor)

    reader = gguf.GGUFReader(projector)
    assert [tensor.name for tensor in reader.tensors] == ["mm.2.bias"]
    assert reader.fields["clip.vision.projection_dim"].contents() == 2048


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("package", r"pip install"),
        ("build", "requires llama.cpp b12931"),
        ("system_library", r"libgomp.so.1.*libgomp1"),
    ],
)
def test_mtmd_library_startup_rejects(tmp_path, monkeypatch, failure, message):
    monkeypatch.setattr(native.sys, "platform", "linux")

    def import_package(_):
        if failure == "package":
            raise ModuleNotFoundError("revolta_mtmd_libs")
        return SimpleNamespace(
            LLAMA_CPP_BUILD="b12930" if failure == "build" else "b12931",
            lib_dir=lambda: tmp_path,
        )

    monkeypatch.setattr(native, "import_module", import_package)

    def load_library(_):
        if failure == "system_library":
            raise OSError("libgomp.so.1: cannot open shared object file")
        pytest.fail("An invalid installation reached CDLL")

    monkeypatch.setattr(native.ct, "CDLL", load_library)
    with pytest.raises(RuntimeError, match=message):
        native.MtmdLibrary()


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("gpu", "requires the CPU encoder"),
        ("model", "does not support model architecture"),
        ("connector", "CPU EC with NIXL"),
        ("pruning", "does not support --video-pruning-rate"),
    ],
)
def test_mtmd_config_rejects(monkeypatch, failure, message):
    monkeypatch.setattr(encoder.sys, "platform", "linux")
    monkeypatch.setattr(encoder.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(
        encoder, "current_platform", SimpleNamespace(is_cpu=lambda: failure != "gpu")
    )
    mm = MultiModalConfig(
        mm_encoder_only=True,
        mm_encoder_backend="mtmd",
        video_pruning_rate=0.5 if failure == "pruning" else None,
    )
    model = SimpleNamespace(
        architecture="Qwen3VLForConditionalGeneration"
        if failure == "model"
        else "Qwen4ExpForConditionalGeneration",
        get_multimodal_config=lambda: mm,
    )
    ec = SimpleNamespace(
        ec_connector="ECExampleConnector"
        if failure != "connector"
        else "ECCPUConnector",
        ec_role="ec_producer",
    )
    with pytest.raises(ValueError, match=message):
        encoder.validate_mtmd_config(
            SimpleNamespace(model_config=model, ec_transfer_config=ec)
        )


@pytest.mark.parametrize(
    ("bad_output", "reason"),
    [
        (0.0, "all-zero"),
        (float("nan"), "non-finite"),
        (float("inf"), "non-finite"),
        (None, "placeholders"),
    ],
)
def test_mtmd_publishes_only_good_items(
    tmp_path, monkeypatch, caplog, bad_output, reason
):
    model_config = SimpleNamespace(model="test", dtype=torch.bfloat16)
    producer = ECExampleConnector(
        SimpleNamespace(
            is_ec_consumer_only=False,
            model_config=model_config,
            ec_transfer_config=ECTransferConfig(
                ec_connector="ECExampleConnector",
                ec_role="ec_producer",
                ec_connector_extra_config={"shared_storage_path": str(tmp_path)},
            ),
        ),
        ECConnectorRole.WORKER,
    )
    good = torch.ones(1, 1, 2)
    bad = good if bad_output is None else torch.full_like(good, bad_output)
    results = iter((bad, good))
    model = encoder.MtmdEncoder.__new__(encoder.MtmdEncoder)
    torch.nn.Module.__init__(model)
    model.qwen = True
    model.patch = 1
    model.merge = 2
    model.temporal = 2
    model.output_dtype = model_config.dtype
    model.normalization = {"image": (torch.tensor(0.5), torch.tensor(0.5))}
    model.context = SimpleNamespace(
        width=2, encode=lambda rgb, video, chunks, tokens: next(results)
    )
    data = MultiModalKwargsItem(
        {
            key: MultiModalFieldElem(
                data=value, field=MultiModalSharedField(batch_size=1)
            )
            for key, value in {
                "pixel_values": torch.zeros(4, 6),
                "image_grid_thw": torch.tensor([1, 2, 2]),
            }.items()
        }
    )

    def new_request(name, tokens):
        return SimpleNamespace(
            req_id=name,
            mm_features=[
                MultiModalFeatureSpec(data, "image", name, PlaceholderRange(0, tokens))
            ],
        )

    worker = encoder_worker.CPUEncoderWorker.__new__(encoder_worker.CPUEncoderWorker)
    worker.encoder_cache = EncoderCache()
    worker.mtmd_encoder = model
    monkeypatch.setattr(ec_connector, "get_ec_transfer", lambda: producer)
    worker.ec_connector = ec_connector.ActiveECConnector(
        worker.encoder_cache.encoder_outputs
    )
    scheduled = SimpleNamespace(
        finished_req_ids=set(),
        preempted_req_ids=set(),
        free_encoder_mm_hashes=[],
        scheduled_new_reqs=[
            new_request("bad", 2 if bad_output is None else 1),
            new_request("good", 1),
        ],
        scheduled_encoder_inputs={"bad": [0], "good": [0]},
        num_scheduled_tokens={"bad": 1, "good": 1},
        ec_connector_metadata=ECExampleConnectorMetadata(),
    )
    worker.execute_model(scheduled)
    assert producer.has_cache_item("good")
    assert not producer.has_cache_item("bad")
    (artifact,) = tmp_path.glob("**/encoder_cache.safetensors")
    assert torch.equal(load_file(artifact)["ec_cache"], good[0].bfloat16())
    assert "request bad mm_hash bad: " in caplog.text and reason in caplog.text
