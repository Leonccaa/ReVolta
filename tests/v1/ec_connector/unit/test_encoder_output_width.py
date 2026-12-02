# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Startup measurement of the encoder output width EC producers size by."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from tests.v1.ec_connector.unit.utils import create_ec_vllm_config
from vllm.config import ECTransferConfig
from vllm.distributed.ec_transfer.ec_connector import encoder_output_width as eow
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalFieldElem,
    MultiModalFlatField,
    MultiModalKwargsItem,
)

pytestmark = pytest.mark.cpu_test


class _DeepStackModel:
    """Emits each modality at its own width, as Qwen3-Omni does."""

    widths = {"image": 4 * 16, "audio": 16}

    def embed_multimodal(self, **kwargs):
        (modality,) = kwargs
        return [torch.zeros(3, self.widths[modality])]


def _worker(first_pp_rank=True, supports_mm=True, model=None):
    runner = SimpleNamespace(
        supports_mm_inputs=supports_mm,
        get_model=lambda: _DeepStackModel() if model is None else model,
        device=torch.device("cpu"),
    )
    pp_group = SimpleNamespace(is_first_rank=first_pp_rank)
    config = create_ec_vllm_config(ec_role="ec_producer", encoder_output_widths={})
    return SimpleNamespace(model_runner=runner, vllm_config=config), pp_group


@pytest.fixture
def patched(monkeypatch):
    import vllm.distributed.parallel_state as ps
    import vllm.multimodal.encoder_budget as budget_mod

    def patch_inputs(group, items):
        budget = SimpleNamespace(
            mm_max_toks_per_item=dict.fromkeys(items, 8),
            processor=object(),
        )
        monkeypatch.setattr(budget_mod, "MultiModalBudget", lambda *_: budget)
        monkeypatch.setattr(ps, "get_pp_group", lambda: group)

        def dummy_inputs(model_config, mm_counts, *, processor):
            assert processor is budget.processor
            ((modality, count),) = mm_counts.items()
            assert count == 1
            return {"mm_kwargs": {modality: [items[modality]]}}

        monkeypatch.setattr(MULTIMODAL_REGISTRY, "get_dummy_mm_inputs", dummy_inputs)

    return patch_inputs


def test_worker_reports_the_encoder_output_width_per_modality(patched):
    """The width comes from the tensor the encoder emits, not from config."""
    worker, group = _worker()
    patched(
        group,
        {
            modality: MultiModalKwargsItem(
                {
                    modality: MultiModalFieldElem(
                        torch.zeros(1), MultiModalBatchedField()
                    )
                }
            )
            for modality in _DeepStackModel.widths
        },
    )
    assert eow._measure_on_worker(worker) == {"image": 64, "audio": 16}


@pytest.mark.parametrize("first_pp_rank, supports_mm", [(False, True), (True, False)])
def test_ranks_without_an_encoder_report_nothing(patched, first_pp_rank, supports_mm):
    worker, group = _worker(first_pp_rank, supports_mm)
    patched(group, {})
    assert eow._measure_on_worker(worker) == {}


def _vision_items():
    return {
        modality: MultiModalKwargsItem(
            {
                pixel_key: MultiModalFieldElem(
                    torch.zeros(frames * 4, 4),
                    MultiModalFlatField(slices=[slice(0, frames * 4)]),
                ),
                f"{modality}_grid_thw": MultiModalFieldElem(
                    torch.tensor([frames, 2, 2]), MultiModalBatchedField()
                ),
            }
        )
        for modality, pixel_key, frames in (
            ("video", "pixel_values_videos", 2),
            ("image", "pixel_values", 1),
        )
    }


def test_flash_next_measures_image_and_video_with_deepstack(patched):
    from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpForConditionalGeneration

    model = Qwen4ExpForConditionalGeneration.__new__(Qwen4ExpForConditionalGeneration)
    nn.Module.__init__(model)
    model.use_data_parallel = False
    model.is_multimodal_pruning_enabled = False

    def vision(pixels, *, grid_thw):
        # One main output and two DeepStack levels, each four channels wide.
        features = pixels.reshape(-1, 4, 4).mean(dim=1)
        return torch.cat((features, features + 1, features + 2), dim=-1)

    model.visual = Mock(side_effect=vision, dtype=torch.float32, spatial_merge_size=2)
    worker, group = _worker(model=model)
    patched(group, _vision_items())
    eow.measure_encoder_output_widths(worker.vllm_config, lambda fn: [fn(worker)])
    assert worker.vllm_config.ec_transfer_config.mm_encoder_output_widths == {
        "image": 12,
        "video": 12,
    }
    assert model.visual.call_count == 2


def test_hy4_flash_vl_measures_image_and_video_merger_outputs(
    patched, default_vllm_config
):
    from vllm.models.hy_v4_flash.nvidia.vision import (
        HYV4VisionPatchMerger,
        HYV4VisionTransformer,
    )
    from vllm.models.hy_v4_flash.nvidia.vl_model import (
        HYV4FlashVLForConditionalGeneration,
    )

    vision = HYV4VisionTransformer.__new__(HYV4VisionTransformer)
    nn.Module.__init__(vision)
    vision.config = SimpleNamespace(
        hidden_size=4,
        out_hidden_size=6,
        spatial_merge_size=2,
        temporal_patch_size=2,
        spatial_patch_size=1,
        perceive_intermediate_size=8,
        rms_norm_eps=1e-6,
        use_image_newline_token=False,
        cat_extra_token=False,
    )
    vision._encode = Mock(side_effect=lambda pixels, grid: pixels.unsqueeze(0))
    vision.perceive = HYV4VisionPatchMerger(vision.config)
    model = HYV4FlashVLForConditionalGeneration.__new__(
        HYV4FlashVLForConditionalGeneration
    )
    nn.Module.__init__(model)
    model.visual = vision
    model.encoder_only = True
    worker, group = _worker(model=model)
    patched(group, _vision_items())
    eow.measure_encoder_output_widths(worker.vllm_config, lambda fn: [fn(worker)])
    assert worker.vllm_config.ec_transfer_config.mm_encoder_output_widths == {
        "image": 6,
        "video": 6,
    }
    assert [call.args[1] for call in vision._encode.call_args_list] == [
        [[1, 2, 2]],
        [[2, 2, 2]],
    ]


def test_shared_directory_producer_skips_width_measurement():
    config = create_ec_vllm_config()
    config.ec_transfer_config = ECTransferConfig(
        ec_connector="ECExampleConnector", ec_role="ec_producer"
    )
    collective_rpc = Mock(return_value=[{"image": 64}])
    eow.measure_encoder_output_widths(config, collective_rpc)
    collective_rpc.assert_not_called()


@pytest.mark.parametrize("ec_role", ["ec_producer", "ec_both"])
def test_cpu_producer_records_the_widths_its_encoder_ranks_agree_on(ec_role):
    config = create_ec_vllm_config(ec_role=ec_role, encoder_output_widths={})
    reports = [{"image": 64}, {}, {"image": 64}]
    eow.measure_encoder_output_widths(config, lambda fn: reports)
    assert config.ec_transfer_config.mm_encoder_output_widths == {"image": 64}
    assert eow.get_encoder_output_width(config, "image") == 64


@pytest.mark.parametrize(
    "reports, match",
    [
        ([{}, {}], "could not measure"),
        ([{"image": 64}, {"image": 16}], "disagree"),
    ],
    ids=["no-encoder", "disagree"],
)
def test_producer_refuses_to_start_without_a_trustworthy_width(reports, match):
    config = create_ec_vllm_config(ec_role="ec_producer", encoder_output_widths={})
    with pytest.raises(ValueError, match=match):
        eow.measure_encoder_output_widths(config, lambda fn: reports)
