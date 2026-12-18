# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU admission, override, provenance and initialization-order coverage."""

import ast
import importlib.util
import json
import os
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from vllm import envs
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.config.kernel import Sm70QsaTuningConfig
from vllm.revolta_profiles import qwen_qsa
from vllm.revolta_profiles.qwen4_35b_a3b import Qwen4_35BA3BProfile

SHARED_EXPERT_OVERLAP = "VLLM_QWEN3NEXT_ENABLE_SHARED_MOE_OVERLAP"

# Independent contract: do not derive expected values from implementation tables.
COMMON = {
    "VLLM_SM70_QWEN38_WIDE_M": "1",
    "VLLM_SM70_PLE_PREFILL_CONV_CHUNK": "1",
    "VLLM_SM70_QWEN38_GDN_NO_PACK": "1",
    "VLLM_SM70_GREEDY_VERIFY": "1",
    "VLLM_SM70_SKIP_REJECTED_BATCH_PACKS": "1",
    "VLLM_SM70_QSA_SHARED_KEY": "1",
    "VLLM_SM70_QSA_REQUEST_SEGMENTS": "1",
    "VLLM_SM70_QSA_COMPACT_TOPK": "1",
    "VLLM_SM70_PLE_NGRAM_BATCH": "1",
    "VLLM_SM70_PLE_INPUT_PREPARE": "1",
    "VLLM_PLE_ASYNC_REQUEST_INDICES": "1",
    "VLLM_EARLY_MODEL_INPUTS": "1",
    "VLLM_SM70_QWEN38_HYBRID_PLE": "0",
    "VLLM_USE_AOT_COMPILE": "0",
    "VLLM_1CAT_DISABLE_SM70_MTP_DEFAULTS": "1",
    "VLLM_QWEN3NEXT_ENABLE_SHARED_MOE_OVERLAP": "0",
    "VLLM_SM70_CAR_VMM_SAFE": "1",
    "VLLM_WORKER_MALLOC_MMAP_THRESHOLD": "1048576",
}
AWQ = {
    "VLLM_SM70_AWQ_QWEN38_QPN_M1": "1",
    "VLLM_SM70_AWQ_QWEN38_GROUPED_QPN": "1",
    "VLLM_SM70_AWQ_QWEN38_GROUPED_QPN_MAX_TOKENS": "40",
    "VLLM_SM70_AWQ_QWEN38_GROUPED_QPN_SPLIT": "8",
    "VLLM_SM70_AWQ_QWEN38_GROUPED_QPN_PACK_ROWS": "24",
    "VLLM_SM70_AWQ_TUNE_SMALL_SHAPES": "1",
    "VLLM_V2_CUDAGRAPH_MEM_MIB": "700",
}
# Hy4 AWQ and NVFP4 acceptance serving environment, independent of the
# interconnect; the API server only.
HY4 = {
    "VLLM_SM70_QUANT_BACKEND": "turbomind",
    "VLLM_V2_CUDAGRAPH_MEM_MIB": "384",
    "OMP_NUM_THREADS": "4",
    "TOKENIZERS_PARALLELISM": "false",
}
FP16 = (
    "VLLM_SM70_QWEN38_FP16_GEMV",
    "VLLM_SM70_QWEN38_FUSED_GDN_INPUT_FP16",
    "VLLM_SM70_QWEN38_FUSED_HC_FP16",
)


def model(quantization="awq", dtype=torch.float16):
    return SimpleNamespace(
        architectures=["Qwen4ExpForConditionalGeneration"],
        quantization=quantization,
        dtype=dtype,
        hf_config=SimpleNamespace(
            quantization_config={"quant_method": "awq", "bits": 4, "group_size": 32},
        ),
        hf_text_config=SimpleNamespace(
            hidden_size=2560,
            moe_intermediate_size=640,
            num_experts=512,
            num_experts_per_tok=10,
            indexer_n_heads=4,
            indexer_kv_heads=1,
            indexer_head_dim=128,
            indexer_budget=2048,
            indexer_compress_ratio=4,
            layer_types=["linear_attention", "full_attention"],
        ),
    )


def qwen38_flash_next():
    from vllm.revolta_profiles.qwen38_flash_next import Qwen38FlashNextProfile

    return Qwen38FlashNextProfile


def register_mock_qwen_qsa(monkeypatch):
    from vllm.revolta_profiles import REVOLTA_MODEL_PROFILES

    monkeypatch.setitem(
        REVOLTA_MODEL_PROFILES, "Qwen3NextForCausalLM", qwen38_flash_next()
    )


def model_profile(config):
    from vllm.revolta_profiles import get_revolta_model_profile

    return get_revolta_model_profile(config)


def apply_profile(module, config, tp, *, is_sm70, dcp=1, **kwargs):
    """The common gate, then the model class's environment defaults written
    through the given profile module (isolated state)."""
    profile = model_profile(config)
    if not (
        is_sm70
        and profile is not None
        and profile.admits_parallel(tp, dcp)
        and profile.has_qsa_capability(config)
        and config.dtype == torch.float16
    ):
        return False
    module._apply_profile_defaults(profile.env_defaults(config, tp, **kwargs))
    return True


@pytest.fixture
def profile(monkeypatch):
    # Load the installed tree, including on the baseline, using isolated state.
    # Baseline lacks the feature and explicitly skips only these new tests.
    spec = importlib.util.find_spec("vllm.revolta_profile")
    if spec is None:
        pytest.skip("baseline has no ReVolta profile")
    assert spec is not None and spec.loader is not None
    monkeypatch.setattr(os, "environ", {})
    envs.disable_envs_cache()
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    envs.disable_envs_cache()


@pytest.mark.parametrize(
    "quantization",
    ["awq", "modelopt_fp4", "modelopt_mixed", "compressed-tensors", None],
)
@pytest.mark.parametrize("mode", ["pex_p2p", "nvlink", "no_p2p"])
def test_defaults_by_format_and_interconnect(profile, quantization, mode):
    config = model(quantization)
    assert profile.has_qsa_capability(config)
    assert apply_profile(profile, config, 4, is_sm70=True, interconnect_mode=mode)
    expected = dict(COMMON)
    if mode == "no_p2p":
        expected.pop("VLLM_SM70_CAR_VMM_SAFE")
    if quantization == "awq":
        expected.update(AWQ)
    elif quantization == "modelopt_fp4":
        expected.update(
            {
                "VLLM_SM70_MTP_Q8_PREFILL_MMQ": "1",
                "VLLM_SM70_NVFP4_QWEN38_MOE_RAW_SCALE": "1",
                "VLLM_SM70_NVFP4_QWEN38_MOE_RAW_GROUPED_DECODE": "1",
                "VLLM_SM70_NVFP4_QWEN38_MOE_QPN_DYNAMIC_DECODE": "1",
                "VLLM_SM70_NVFP4_MOE_GROUPED_DECODE": "0",
                "VLLM_SM70_NVFP4_TURBOMIND": "1",
                "VLLM_SM70_NVFP4_MOE_GROUPED_PREFILL": "1",
                "VLLM_SM70_NVFP4_TUNE_SMALL_SHAPES": "1",
                "VLLM_V2_CUDAGRAPH_MEM_MIB": "700",
            }
        )
    if mode == "no_p2p":
        # The tiers were measured with the custom all-reduce.
        expected.pop("VLLM_V2_CUDAGRAPH_MEM_MIB", None)
    assert {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTEST_CURRENT_TEST", "VLLM_REVOLTA_PROFILE_PROVENANCE")
    } == expected
    assert not set(FP16) & set(os.environ)
    assert not any(name.startswith("PYTORCH_") for name in os.environ)


def hy4_model(quantization="awq"):
    from vllm.models.hy_v4_flash.configs import HYV4FlashConfig

    config = model(quantization)
    config.architectures = ["HYV4FlashForCausalLM"]
    config.hf_text_config = HYV4FlashConfig()
    return config


def as_hy4(target):
    from vllm.models.hy_v4_flash.configs import HYV4FlashConfig

    target.model_arch_config.architectures = ["HYV4FlashForCausalLM"]
    target.hf_text_config = HYV4FlashConfig()


@pytest.fixture
def hy4_profile(profile, monkeypatch):
    # The Hy4 class writes through the installed module; give it the empty
    # provenance state of the isolated profile fixture.
    from vllm import revolta_profile

    for name in ("_PROFILE_VALUES", "_INITIAL_ENV", "_INHERITED_PROVENANCE"):
        monkeypatch.setattr(revolta_profile, name, {})
    return revolta_profile


def apply_hy4(config, *, serving=True, mode="pex_p2p"):
    from vllm.revolta_profiles import RevoltaProfileContext, get_revolta_model_profile

    ctx = RevoltaProfileContext(
        is_sm70=True,
        admitted=True,
        interconnect_mode=mode,
        serving=serving,
        tensor_parallel_size=4,
    )
    get_revolta_model_profile(config).refine_config(
        SimpleNamespace(model_config=config), ctx
    )


@pytest.mark.parametrize("serving", [True, False])
@pytest.mark.parametrize("quantization", ["awq", "modelopt_fp4"])
@pytest.mark.parametrize("mode", ["pex_p2p", "nvlink", "no_p2p"])
def test_hy4_only_gets_shared_profile_defaults(
    hy4_profile, quantization, mode, serving
):
    config = hy4_model(quantization)
    assert hy4_profile.has_qsa_capability(config)
    assert not qwen_qsa.has_qwen_qsa_capability(config)
    apply_hy4(config, serving=serving, mode=mode)
    applied = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTEST_CURRENT_TEST", "VLLM_REVOLTA_PROFILE_PROVENANCE")
    }
    expected = dict(HY4) if serving else {}
    if mode != "no_p2p":
        expected["VLLM_SM70_CAR_VMM_SAFE"] = "1"
    else:
        expected.pop("VLLM_V2_CUDAGRAPH_MEM_MIB", None)
    assert applied == expected
    audit = json.loads(
        hy4_profile.profile_audit(enabled=True, quantization=quantization)
    )
    for name, value in expected.items():
        assert audit["values"][name] == {"value": value, "source": "profile"}


@pytest.mark.parametrize("name", list(HY4))
def test_hy4_explicit_override_survives(hy4_profile, monkeypatch, name):
    monkeypatch.setenv(name, "7")
    apply_hy4(hy4_model())
    assert os.environ[name] == "7"
    values = json.loads(hy4_profile.profile_audit(enabled=True, quantization="awq"))[
        "values"
    ]
    assert values[name] == {"value": "7", "source": "environment"}
    for other, value in HY4.items():
        if other != name:
            assert values[other] == {"value": value, "source": "profile"}


@pytest.mark.parametrize(
    ("quantization", "switch", "value", "backend", "capability"),
    [
        ("awq", "VLLM_SM70_AWQ_TURBOMIND", None, "turbomind", 70),
        ("awq", "VLLM_SM70_AWQ_TURBOMIND", "0", None, 75),
        ("modelopt_fp4", "VLLM_SM70_NVFP4_TURBOMIND", None, "turbomind", 70),
        ("modelopt_fp4", "VLLM_SM70_NVFP4_TURBOMIND", "0", None, 75),
    ],
)
def test_hy4_quant_switch_selects_backend(
    hy4_profile, monkeypatch, quantization, switch, value, backend, capability
):
    from vllm.model_executor.layers.quantization.awq import AWQConfig
    from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config

    if value is not None:
        monkeypatch.setenv(switch, value)
    apply_hy4(hy4_model(quantization))
    assert os.environ.get("VLLM_SM70_QUANT_BACKEND") == backend
    config = AWQConfig if quantization == "awq" else ModelOptNvFp4Config
    # SM70 admission follows the effective TurboMind selection.
    assert config.get_min_capability() == capability


@pytest.mark.parametrize("name,value", list(COMMON.items()) + list(AWQ.items()))
def test_every_explicit_override_survives(profile, monkeypatch, name, value):
    override = "0" if value == "1" else "1"
    monkeypatch.setenv(name, override)
    assert apply_profile(profile, model(), 4, is_sm70=True)
    assert os.environ[name] == override
    assert json.loads(profile.profile_audit(enabled=True))["values"][name] == {
        "value": override,
        "source": "environment",
    }


@pytest.mark.parametrize("name,value", list(COMMON.items()) + list(AWQ.items()))
def test_every_default_has_profile_provenance(profile, name, value):
    assert apply_profile(profile, model(), 4, is_sm70=True)
    # A second config initialization must not relabel profile entries as env.
    assert apply_profile(profile, model(), 4, is_sm70=True)
    row = json.loads(profile.profile_audit(enabled=True))["values"][name]
    assert row == {"value": value, "source": "profile"}


def _qwen4_35b(quantization="compressed-tensors"):
    config = model(quantization)
    config.architectures = ["Qwen4MoeForConditionalGeneration"]
    text = config.hf_text_config
    text.hidden_size = 2048
    text.linear_num_key_heads, text.linear_num_value_heads = 16, 32
    text.linear_key_head_dim = text.linear_value_head_dim = 128
    return config


@pytest.mark.parametrize(
    ("config", "method", "expected"),
    [
        (_qwen4_35b, "mtp", "1"),
        (_qwen4_35b, "dflash", "1"),
        (_qwen4_35b, None, None),
        (model, "mtp", None),
        (model, "dflash", None),
    ],
)
def test_qwen4_35b_spec_uses_the_native_gdn_verifier(profile, config, method, expected):
    name = "VLLM_SM70_MTP_GDN_NATIVE_VERIFY"
    assert apply_profile(profile, config(), 4, is_sm70=True, speculative_method=method)
    assert os.environ.get(name) == expected


@pytest.mark.parametrize(
    ("config", "mode", "expected"),
    [
        (_qwen4_35b, "pex_p2p", True),
        (_qwen4_35b, "nvlink", True),
        (model, "pex_p2p", False),
        (model, "nvlink", True),
    ],
)
def test_mtp_defaults_to_async_scheduling(profile, monkeypatch, config, mode, expected):
    monkeypatch.delenv("VLLM_SM70_INTERCONNECT", raising=False)
    target = config()
    assert (
        model_profile(target).mtp_defaults_to_async_scheduling(target, mode) is expected
    )


@pytest.mark.parametrize(
    ("requested", "config", "mode", "expected"),
    [
        # A mesh NVML reported, with the default policy. A declared one
        # (VLLM_SM70_INTERCONNECT=nvlink, for a host whose NVML cannot report
        # the links it has) takes the same defaults.
        (None, lambda: _qwen4_35b("fp8"), "nvlink", True),
        ("nvlink", lambda: _qwen4_35b("fp8"), "nvlink", True),
        (None, lambda: _qwen4_35b("fp8"), "pex_p2p", False),
        (None, lambda: model("fp8"), "nvlink", False),
        (None, lambda: _qwen4_35b("compressed-tensors"), "nvlink", False),
    ],
)
def test_qwen4_35b_fp8_takes_the_nvlink_profile(
    profile, monkeypatch, requested, config, mode, expected
):
    if requested is None:
        monkeypatch.delenv("VLLM_SM70_INTERCONNECT", raising=False)
    else:
        monkeypatch.setenv("VLLM_SM70_INTERCONNECT", requested)
    target = config()
    assert model_profile(target).nvlink_auto_profile(target, mode) is expected
    assert apply_profile(
        profile,
        config(),
        4,
        is_sm70=True,
        interconnect_mode=mode,
        speculative_method="mtp",
    )
    assert (os.environ.get("VLLM_SM70_NVLINK_HC") == "1") is expected


@pytest.mark.parametrize(
    ("config", "mode", "expected"),
    [
        (lambda: _qwen4_35b("fp8"), "pex_p2p", True),
        (lambda: _qwen4_35b("fp8"), "nvlink", True),
        (lambda: _qwen4_35b("fp8"), "no_p2p", True),
        # The frontend did not see the placement.
        (lambda: _qwen4_35b("fp8"), None, False),
        # PCIe does not depend on the expert format.
        (_qwen4_35b, "pex_p2p", True),
        (model, "pex_p2p", True),
        (model, "no_p2p", True),
        (model, "nvlink", True),
        (model, None, False),
    ],
)
def test_hc_sp_default_by_model_and_interconnect(
    profile, monkeypatch, config, mode, expected
):
    monkeypatch.delenv("VLLM_SM70_INTERCONNECT", raising=False)
    target = config()
    assert model_profile(target).hc_sp_default(target, mode) is expected


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("mode", "device_ids", "flags", "expected"),
    [
        ("pex_p2p", (0, 1, 2, 3), [], {"value": True, "source": "profile"}),
        ("no_p2p", (0, 1, 2, 3), [], {"value": True, "source": "profile"}),
        (
            "pex_p2p",
            (0, 1, 2, 3),
            ["--no-enable-hc-sp"],
            {"value": False, "source": "explicit"},
        ),
        # Without the placement the PCIe modes are the frontend's fallbacks.
        ("pex_p2p", (), [], None),
        ("no_p2p", (), [], None),
    ],
)
def test_engineargs_qwen4_35b_hc_sp_on_pcie(
    profile,
    monkeypatch,
    tmp_path,
    sm70_serving_resolution,
    mode,
    device_ids,
    flags,
    expected,
):
    from vllm import revolta_profile
    from vllm.platforms import current_platform
    from vllm.revolta_profiles import REVOLTA_MODEL_PROFILES

    monkeypatch.setattr(revolta_profile, "frontend_interconnect_mode", lambda **_: mode)
    monkeypatch.setattr(revolta_profile, "local_tp4_device_ids", lambda _: device_ids)
    monkeypatch.setattr(
        current_platform, "has_device_capability", lambda cap: cap == 70
    )
    monkeypatch.setattr(
        current_platform,
        "is_device_capability",
        lambda cap, device_id=0: cap in (70, (7, 0)),
    )
    audit = Mock(wraps=profile.profile_audit)
    monkeypatch.setattr(revolta_profile, "profile_audit", audit)
    qwen4 = {
        "hidden_size": 2048,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
    }
    args, context = hybrid_serving_args(
        profile, monkeypatch, tmp_path, "mtp", flags, {}, target_text=qwen4
    )
    monkeypatch.setitem(
        REVOLTA_MODEL_PROFILES, "Qwen3NextForCausalLM", Qwen4_35BA3BProfile
    )
    config = args.create_engine_config(usage_context=context)
    assert config.parallel_config.enable_hc_sp is bool(expected and expected["value"])
    assert audit.call_args.kwargs["config_values"].get("enable_hc_sp") == expected


def test_qwen4_35b_native_gdn_verifier_override_survives(profile, monkeypatch):
    name = "VLLM_SM70_MTP_GDN_NATIVE_VERIFY"
    monkeypatch.setenv(name, "0")
    assert apply_profile(
        profile, _qwen4_35b(), 4, is_sm70=True, speculative_method="mtp"
    )
    assert os.environ[name] == "0"


@pytest.mark.parametrize(
    ("config", "method", "expected"),
    [
        (_qwen4_35b, "mtp", "1"),
        (_qwen4_35b, "dflash", "1"),
        (_qwen4_35b, None, None),
        (model, "mtp", None),
        (model, "dflash", None),
    ],
)
def test_qwen4_35b_spec_prefers_replicated_batch_hc(profile, config, method, expected):
    name = "VLLM_SM70_QWEN38_HC_PREFER_REPLICATED"
    assert apply_profile(profile, config(), 4, is_sm70=True, speculative_method=method)
    assert os.environ.get(name) == expected
    for name, value in Qwen4_35BA3BProfile.QWEN4_35B_SPEC_DEFAULTS.items():
        other = qwen_qsa.COMMON_DEFAULTS.get(name)
        assert os.environ.get(name) == (value if expected else other)


def test_qwen4_35b_replicated_batch_hc_override_survives(profile, monkeypatch):
    name = "VLLM_SM70_QWEN38_HC_PREFER_REPLICATED"
    monkeypatch.setenv(name, "0")
    assert apply_profile(
        profile, _qwen4_35b(), 4, is_sm70=True, speculative_method="dflash"
    )
    assert os.environ[name] == "0"


@pytest.mark.parametrize(
    ("config", "method", "expected"),
    [
        (_qwen4_35b, "mtp", True),
        (_qwen4_35b, "dflash", False),
        (_qwen4_35b, None, False),
        (model, "mtp", False),
    ],
)
def test_qwen4_35b_mtp_decode_route_defaults(profile, config, method, expected):
    assert apply_profile(profile, config(), 4, is_sm70=True, speculative_method=method)
    for name, value in Qwen4_35BA3BProfile.QWEN4_35B_MTP_DEFAULTS.items():
        other = qwen_qsa.COMMON_DEFAULTS.get(name)
        assert os.environ.get(name) == (value if expected else other)
    assert "VLLM_SM70_QWEN4_FP8_MOE_FUSED_DECODE" not in os.environ


@pytest.mark.parametrize("method", ["mtp", "dflash"])
def test_qwen4_35b_spec_fp8_uses_the_block_level_expert_decode(profile, method):
    assert apply_profile(
        profile, _qwen4_35b("fp8"), 4, is_sm70=True, speculative_method=method
    )
    for name, value in Qwen4_35BA3BProfile.QWEN4_35B_SPEC_FP8_DEFAULTS.items():
        assert os.environ[name] == value


def test_qwen4_35b_spec_nvfp4_takes_the_skinny_experts(profile):
    from vllm.config.kernel import KernelConfig

    def resolve(method):
        config = SimpleNamespace(
            kernel_config=KernelConfig(),
            model_config=_qwen4_35b("modelopt_fp4"),
            speculative_config=SimpleNamespace(method=method),
        )
        row = profile.apply_revolta_skinny_moe_profile(
            config,
            enabled=True,
            skinny_moe=Qwen4_35BA3BProfile.skinny_moe_default(config),
        )
        return row, config.kernel_config.sm70_skinny_moe

    assert resolve("mtp") == ({"value": True, "source": "profile"}, True)
    assert resolve("dflash") == ({"value": True, "source": "profile"}, True)
    assert resolve(None) == ({"value": False, "source": "profile"}, False)

    config = SimpleNamespace(
        kernel_config=KernelConfig(),
        model_config=_qwen4_35b("modelopt_fp4"),
        speculative_config=SimpleNamespace(method="mtp"),
    )
    skinny = Qwen4_35BA3BProfile.skinny_moe_default(config)
    first = profile.apply_revolta_skinny_moe_profile(
        config, enabled=True, skinny_moe=skinny
    )
    # A second resolution of the same config still reports the profile.
    assert (
        profile.apply_revolta_skinny_moe_profile(
            config, enabled=True, skinny_moe=skinny
        )
        == first
    )


def _skinny_prefill(profile, kernel, target, tp=4):
    cls = profile.get_revolta_model_profile(target)
    assert cls is not None
    config = SimpleNamespace(
        model_config=target, parallel_config=SimpleNamespace(tensor_parallel_size=tp)
    )
    kernel.sm70_skinny_pf_prefill_default = cls.skinny_prefill_default(config)
    return kernel.use_skinny_pf_prefill


@pytest.mark.parametrize(
    "target,tp,explicit,expected",
    [
        (_qwen4_35b("modelopt_fp4"), 4, None, True),
        (_qwen4_35b("modelopt_fp4"), 4, False, False),
        (_qwen4_35b("modelopt_fp4"), 2, None, False),
        (_qwen4_35b("fp8"), 4, None, False),
        (model("modelopt_fp4"), 4, None, False),
    ],
)
def test_skinny_prefill_default(profile, target, tp, explicit, expected):
    from vllm.config.kernel import KernelConfig

    kernel = KernelConfig(sm70_skinny_pf_prefill=explicit)
    assert _skinny_prefill(profile, kernel, target, tp) is expected
    assert (
        kernel.compute_hash()
        == KernelConfig(sm70_skinny_pf_prefill=expected).compute_hash()
    )


@pytest.mark.parametrize("first_nvfp4", [False, True])
def test_skinny_prefill_reused_config(profile, first_nvfp4):
    from vllm.config.kernel import KernelConfig

    kernel = KernelConfig()
    nvfp4, fp8 = _qwen4_35b("modelopt_fp4"), _qwen4_35b("fp8")
    first, second = (nvfp4, fp8) if first_nvfp4 else (fp8, nvfp4)
    assert _skinny_prefill(profile, kernel, first) is first_nvfp4
    if not first_nvfp4:
        # Explicitly request the same value that the previous profile chose.
        kernel.sm70_skinny_pf_prefill = False
    assert _skinny_prefill(profile, kernel, second) is False


def test_qwen4_35b_defaults_are_audited_for_that_model_only(profile):
    assert apply_profile(
        profile, _qwen4_35b("modelopt_fp4"), 4, is_sm70=True, speculative_method="mtp"
    )
    names = (
        "VLLM_SM70_QWEN4_HC_ALLREDUCE_COMBINE",
        "VLLM_SM70_MTP_STATIC_DRAFT_VOCAB_RANKING",
        "VLLM_SM70_QWEN4_FP8_MOE_FUSED_DECODE",
    )
    rows = json.loads(profile.profile_audit(enabled=True, model_config=_qwen4_35b()))
    for name in names[:2]:
        assert rows["values"][name]["source"] == "profile"
    assert rows["values"][names[2]]["source"] == "upstream_default"
    other = json.loads(profile.profile_audit(enabled=True, model_config=model()))
    assert not set(names) & set(other["values"])


def test_qwen4_35b_mtp_decode_route_override_survives(profile, monkeypatch):
    name = "VLLM_SM70_MTP_STATIC_DRAFT_VOCAB_RANKING"
    monkeypatch.setenv(name, "")
    assert apply_profile(
        profile, _qwen4_35b(), 4, is_sm70=True, speculative_method="mtp"
    )
    assert os.environ[name] == ""


def test_qwen4_35b_spec_kernel_defaults_keep_explicit_values():
    from vllm import revolta_profile
    from vllm.config.kernel import (
        Sm70GdnTuningConfig,
        Sm70PleTuningConfig,
    )

    def config(method, **kernel):
        return _piecewise_scope_config(
            method=method, quantization="compressed-tensors", schedule=None, **kernel
        )

    def apply(config):
        return revolta_profile.apply_kernel_defaults(
            config.kernel_config, Qwen4_35BA3BProfile.kernel_config_defaults(config)
        )

    assert not apply(config("mtp", sm70_qsa_prefill_page4=False))[
        "sm70_qsa_prefill_page4"
    ]["value"]
    assert Qwen4_35BA3BProfile.kernel_config_defaults(config(None)) == {
        "sm70_qsa_prefill_page4": True,
        "sm70_gdn_tuning": Sm70GdnTuningConfig(),
        "sm70_ple_tuning": Sm70PleTuningConfig(),
        **qwen_qsa.sm70_qsa_tuning_defaults(),
    }
    assert Qwen4_35BA3BProfile.kernel_config_defaults(config("dflash"))
    resolved = config("mtp", sm70_qsa_input_batch=False)
    values = apply(resolved)
    kernel = resolved.kernel_config
    assert kernel.sm70_qsa_device_history and kernel.sm70_hc_down_fixed_order
    assert not kernel.sm70_mtp_bounded_target_head
    assert not kernel.sm70_qsa_input_batch
    assert values["sm70_qsa_input_batch"] == {"value": False, "source": "explicit"}
    assert values["sm70_qsa_device_history"] == {"value": True, "source": "profile"}
    # A second resolution of the same config keeps both sources.
    assert apply(resolved) == values


def _piecewise_scope_config(
    *,
    topology="pex_p2p",
    method="mtp",
    drafts=3,
    schedule=((1, 1, 3), (2, 4, 2), (5, 16, 1)),
    kv="int8",
    quantization="modelopt_fp4",
    max_num_seqs=16,
    mode=None,
    compile_mode=None,
    eager=False,
    **kernel,
):
    from vllm.config.kernel import KernelConfig

    model_config = _qwen4_35b(quantization)
    model_config.enforce_eager = eager
    return SimpleNamespace(
        kernel_config=KernelConfig(**kernel),
        model_config=model_config,
        cache_config=SimpleNamespace(cache_dtype=kv),
        speculative_config=SimpleNamespace(
            method=method,
            num_speculative_tokens=drafts,
            num_speculative_tokens_per_batch_size=schedule,
        ),
        parallel_config=SimpleNamespace(sm70_tp4_topology=topology),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
        compilation_config=SimpleNamespace(cudagraph_mode=mode, mode=compile_mode),
    )


@pytest.mark.parametrize(
    ("changes", "split", "in_scope"),
    [
        # The form measured: four PCIe V100s, NVFP4, MTP3 with a schedule and
        # a planar KV cache.
        ({}, None, True),
        ({"kv": "fp8_per_token_head"}, None, True),
        ({}, "1", True),
        ({"mode": CUDAGraphMode.FULL_AND_PIECEWISE}, None, True),
        ({"max_num_seqs": 32, "sm70_mtp_graph_max_requests": 32}, None, True),
        # No sizes would be added: eager, or the split MTP graphs turned off.
        ({"eager": True}, None, False),
        ({}, "0", False),
        ({}, "00", False),
        ({"compile_mode": CompilationMode.NONE}, None, False),
        ({"compile_mode": CompilationMode.VLLM_COMPILE}, None, True),
        # More requests than the MTP graph request cap would add FULL decode
        # and draft graphs at the new sizes; a FULL mixed mode has no
        # piecewise graphs to serve.
        ({"max_num_seqs": 17}, None, False),
        ({"mode": CUDAGraphMode.FULL}, None, False),
        # Everything else keeps the fixed-order kernel.
        ({"topology": None}, None, False),
        ({"topology": "no_p2p"}, None, False),
        ({"topology": "nvlink"}, None, False),
        ({"drafts": 4}, None, False),
        ({"schedule": None}, None, False),
        ({"kv": "float16"}, None, False),
        ({"method": "dflash"}, None, False),
        ({"quantization": "fp8"}, None, False),
    ],
)
def test_qwen4_35b_piecewise_prefill_scope(monkeypatch, changes, split, in_scope):
    from vllm import revolta_profile

    name = "VLLM_SM70_MTP_SPLIT_DRAFT_CUDAGRAPHS"
    if split is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, split)
    config = _piecewise_scope_config(**changes)
    defaults = Qwen4_35BA3BProfile.kernel_config_defaults(config)
    assert defaults["sm70_hc_down_fixed_order"] is (not in_scope)
    values = revolta_profile.apply_kernel_defaults(config.kernel_config, defaults)
    # An off switch is the upstream default, so it is reported as that.
    assert values["sm70_hc_down_fixed_order"]["source"] == (
        "upstream_default" if in_scope else "profile"
    )
    expected = (64, 96, 128, 160, 192, 256) if in_scope else ()
    assert Qwen4_35BA3BProfile.mtp_prefill_graph_token_sizes(config) == expected


@pytest.mark.parametrize("explicit", [True, False])
@pytest.mark.parametrize("changes", [{}, {"drafts": 4}])
def test_qwen4_35b_explicit_fixed_order_and_the_prefill_sizes(explicit, changes):
    from vllm import revolta_profile

    config = _piecewise_scope_config(sm70_hc_down_fixed_order=explicit, **changes)
    values = revolta_profile.apply_kernel_defaults(
        config.kernel_config, Qwen4_35BA3BProfile.kernel_config_defaults(config)
    )
    assert config.kernel_config.sm70_hc_down_fixed_order is explicit
    assert values["sm70_hc_down_fixed_order"]["source"] == "explicit"
    # The sizes need the switch off and the measured form: an explicit off
    # outside it adds none.
    assert bool(Qwen4_35BA3BProfile.mtp_prefill_graph_token_sizes(config)) is (
        not explicit and not changes
    )


PROFILE_KERNEL_FIELDS = (
    "sm70_hc_ll_async",
    "sm70_sparse_target_sampling",
    "sm70_qsa_device_history",
    "sm70_qsa_input_batch",
    "sm70_hc_down_fixed_order",
    "sm70_hc_single_copy",
    "sm70_qsa_paged_h6_dcp1",
    "sm70_qsa_prefill_page4",
)


@pytest.mark.parametrize("name", PROFILE_KERNEL_FIELDS)
@pytest.mark.parametrize("how", ["constructor", "assigned", "unset"])
def test_profile_kernel_fields_keep_values_set_after_construction(name, how):
    from vllm import revolta_profile
    from vllm.config.kernel import KernelConfig

    assert revolta_profile.PROFILE_KERNEL_FIELDS == PROFILE_KERNEL_FIELDS

    kernel = KernelConfig(**({name: False} if how == "constructor" else {}))
    if how == "assigned":
        # Assigning a field after building EngineArgs is a supported way to
        # configure the engine from Python (#521).
        setattr(kernel, name, False)
    values = revolta_profile.apply_kernel_defaults(kernel, {name: True})
    explicit = how != "unset"
    assert getattr(kernel, name) is (not explicit)
    assert values[name] == {
        "value": not explicit,
        "source": "explicit" if explicit else "profile",
    }
    # A second resolution keeps both the value and its source.
    assert revolta_profile.apply_kernel_defaults(kernel, {name: True}) == values


def test_unset_profile_kernel_fields_resolve_to_false():
    from vllm import revolta_profile
    from vllm.config.kernel import KernelConfig

    kernel = KernelConfig(sm70_hc_single_copy=True)
    assert kernel.sm70_qsa_device_history is None
    revolta_profile.resolve_unset_kernel_fields(kernel)
    for name in revolta_profile.PROFILE_KERNEL_FIELDS:
        assert getattr(kernel, name) is (name == "sm70_hc_single_copy")
    # A field resolved to False is the profile's, so a later resolution may
    # still fill it, while the explicit True stays.
    values = revolta_profile.apply_kernel_defaults(
        kernel, {"sm70_qsa_device_history": True, "sm70_hc_single_copy": False}
    )
    assert kernel.sm70_qsa_device_history is True
    assert values["sm70_hc_single_copy"]["source"] == "explicit"


@pytest.mark.parametrize("filled", [False, True])
def test_profile_kernel_fields_keep_values_assigned_after_resolution(filled):
    from vllm import revolta_profile
    from vllm.config.kernel import KernelConfig

    # A resolved config reused for another engine: the first resolution filled
    # the field, then the user changed it before the second one.
    kernel = KernelConfig()
    name = "sm70_sparse_target_sampling"
    if filled:
        revolta_profile.apply_kernel_defaults(kernel, {name: "device_top64"})
    else:
        revolta_profile.resolve_unset_kernel_fields(kernel)
    assigned = not filled
    setattr(kernel, name, assigned)
    values = revolta_profile.apply_kernel_defaults(kernel, {name: "device_top64"})
    assert getattr(kernel, name) is assigned
    assert values[name] == {"value": assigned, "source": "explicit"}


@pytest.mark.parametrize("profile_in_second", [False, True])
def test_profile_kernel_fields_keep_values_over_three_resolutions(
    profile_in_second,
):
    from vllm import revolta_profile
    from vllm.config.kernel import KernelConfig

    # One config resolved three times: no profile sets the field (False is
    # filled in), the user sets True, then the user sets False again. The
    # last False is the user's even though it equals the first filled value.
    kernel = KernelConfig()
    name = "sm70_sparse_target_sampling"
    revolta_profile.resolve_unset_kernel_fields(kernel)
    kernel.sm70_sparse_target_sampling = True
    if profile_in_second:
        revolta_profile.apply_kernel_defaults(kernel, {name: "device_top64"})
    revolta_profile.resolve_unset_kernel_fields(kernel)
    assert kernel.sm70_sparse_target_sampling is True
    kernel.sm70_sparse_target_sampling = False
    values = revolta_profile.apply_kernel_defaults(kernel, {name: "device_top64"})
    revolta_profile.resolve_unset_kernel_fields(kernel)
    assert kernel.sm70_sparse_target_sampling is False
    assert values[name] == {"value": False, "source": "explicit"}


@pytest.mark.parametrize("tp", [1, 2, 3, 8])
def test_other_tp_does_not_mutate_environment(profile, tp):
    assert not apply_profile(profile, model(), tp, is_sm70=True)
    assert set(os.environ) <= {"PYTEST_CURRENT_TEST"}


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_non_fp16_does_not_mutate_environment(profile, dtype):
    assert not apply_profile(profile, model(dtype=dtype), 4, is_sm70=True)
    assert set(os.environ) <= {"PYTEST_CURRENT_TEST"}


def test_non_sm70_and_missing_model(profile):
    assert not apply_profile(profile, model(), 4, is_sm70=False)
    assert not apply_profile(profile, None, 4, is_sm70=True)
    assert set(os.environ) <= {"PYTEST_CURRENT_TEST"}


@pytest.mark.parametrize(
    "field",
    [
        "indexer_n_heads",
        "indexer_kv_heads",
        "indexer_head_dim",
        "indexer_budget",
        "indexer_compress_ratio",
        "layer_types",
    ],
)
@pytest.mark.parametrize("bad", [None, 0])
def test_incomplete_qsa_does_not_match_model_name(profile, field, bad):
    config = model()
    config.architectures = ["Qwen4ExpForConditionalGeneration"]
    setattr(config.hf_text_config, field, bad)
    assert not apply_profile(profile, config, 4, is_sm70=True)
    assert set(os.environ) <= {"PYTEST_CURRENT_TEST"}


@pytest.mark.parametrize(
    "layer_type", ["full_attention", "qwen_sparse_attention", "indexed_attention"]
)
def test_qsa_sparse_layer_spelling_and_unregistered_name(profile, layer_type):
    config = model()
    config.hf_text_config.layer_types = [layer_type]
    assert apply_profile(profile, config, 4, is_sm70=True)
    # The metadata alone does not select a profile class.
    config.architectures = ["AnotherQSAModel"]
    assert not profile.has_qsa_capability(config)


def test_sources_after_upstream_auto_defaults(profile, monkeypatch):
    # A separate import takes the environment snapshot before auto defaults.
    monkeypatch.setenv("VLLM_SM70_AWQ_QWEN38_GROUPED_QPN_SPLIT", "16")
    spec = importlib.util.find_spec("vllm.revolta_profile")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    apply_profile(module, model(), 4, is_sm70=True)
    monkeypatch.setenv(FP16[0], "1")  # downstream upstream policy
    monkeypatch.setenv("NCCL_GRAPH_REGISTER", "0")  # env_override
    audit = json.loads(module.profile_audit(enabled=True))
    assert audit["enabled"]
    assert audit["values"]["VLLM_SM70_NVLINK_HC"] == {
        "value": "0",
        "source": "upstream_default",
    }
    assert len(audit["values"]) == 54
    assert audit["values"][FP16[0]]["source"] == "upstream_default"
    assert audit["values"]["NCCL_GRAPH_REGISTER"]["source"] == "upstream_default"
    assert audit["values"]["VLLM_SM70_AWQ_QWEN38_GROUPED_QPN_SPLIT"] == {
        "value": "16",
        "source": "environment",
    }
    assert audit["values"]["VLLM_SM70_QSA_INDEXER_CUBLAS"]["value"] == "1"
    assert "\n" not in module.profile_audit(enabled=True)


def inherited_profile():
    """Fresh module state, as in a spawned child inheriting only environ."""
    spec = importlib.util.find_spec("vllm.revolta_profile")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("enabled", [True, False])
def test_audit_provenance_survives_child_and_grandchild(profile, monkeypatch, enabled):
    # An explicit value identical to the profile must remain environment.
    explicit = "VLLM_SM70_AWQ_QWEN38_GROUPED_QPN_SPLIT"
    monkeypatch.setenv(explicit, "8")
    parent = inherited_profile()
    apply_profile(parent, model(), 4 if enabled else 2, is_sm70=True)
    monkeypatch.setenv(FP16[0], "1")
    monkeypatch.setenv("NCCL_GRAPH_REGISTER", "0")
    expected = parent.profile_audit(enabled=enabled)
    for _ in range(2):
        child = inherited_profile()
        apply_profile(child, model(), 4 if enabled else 2, is_sm70=True)
        assert child.profile_audit(enabled=enabled) == expected
    rows = json.loads(expected)["values"]
    assert rows[explicit] == {"value": "8", "source": "environment"}
    assert rows[FP16[0]] == {"value": "1", "source": "upstream_default"}
    assert rows["NCCL_GRAPH_REGISTER"]["source"] == "upstream_default"
    if enabled:
        assert rows["VLLM_SM70_GREEDY_VERIFY"]["source"] == "profile"


def test_child_can_start_after_apply_before_audit(profile, monkeypatch):
    monkeypatch.setenv("VLLM_SM70_QSA_SHARED_KEY", "1")
    apply_profile(profile, model(), 4, is_sm70=True)
    child = inherited_profile()
    apply_profile(child, model(), 4, is_sm70=True)
    assert child.profile_audit(enabled=True) == profile.profile_audit(enabled=True)


@pytest.mark.parametrize("name", ["VLLM_SM70_GREEDY_VERIFY", FP16[0]])
def test_changed_inherited_value_is_environment(profile, monkeypatch, name):
    apply_profile(profile, model(), 4, is_sm70=True)
    monkeypatch.setenv(FP16[0], "1")
    profile.profile_audit(enabled=True)
    monkeypatch.setenv(name, "0")
    child = inherited_profile()
    apply_profile(child, model(), 4, is_sm70=True)
    assert json.loads(child.profile_audit(enabled=True))["values"][name] == {
        "value": "0",
        "source": "environment",
    }


@pytest.mark.parametrize(
    "value", ["broken", "[]", '{"version": 999}', '{"version": 1}']
)
def test_invalid_provenance_does_not_change_defaults(profile, monkeypatch, value):
    monkeypatch.setenv("VLLM_REVOLTA_PROFILE_PROVENANCE", value)
    child = inherited_profile()
    apply_profile(child, model(), 4, is_sm70=True)
    assert os.environ["VLLM_SM70_GREEDY_VERIFY"] == "1"
    assert (
        json.loads(child.profile_audit(enabled=True))["values"][
            "VLLM_SM70_GREEDY_VERIFY"
        ]["source"]
        == "profile"
    )


def test_provenance_never_changes_compile_factors(profile, monkeypatch):
    # Keep actual serving variables constant; only the diagnostic changes.
    from vllm.config import utils  # noqa: F401

    monkeypatch.setattr(envs, "environment_variables", {"VLLM_PORT": lambda: 8000})
    monkeypatch.setenv("VLLM_REVOLTA_PROFILE_PROVENANCE", "parent audit")
    before = envs.compile_factors()
    monkeypatch.setenv("VLLM_REVOLTA_PROFILE_PROVENANCE", "child audit")
    assert envs.compile_factors() == before
    assert "VLLM_REVOLTA_PROFILE_PROVENANCE" not in before


def test_no_p2p_keeps_explicit_custom_ar_setting(profile, monkeypatch):
    monkeypatch.setenv("VLLM_SM70_CAR_VMM_SAFE", "1")
    apply_profile(profile, model(), 4, is_sm70=True, interconnect_mode="no_p2p")
    assert os.environ["VLLM_SM70_CAR_VMM_SAFE"] == "1"


def test_qpn_explicit_profile_keeps_fail_closed(profile):
    from vllm.model_executor.layers.quantization.awq_qpn_sm70 import initialize_qpn_m1

    apply_profile(profile, model(), 4, is_sm70=True)
    with pytest.raises(RuntimeError, match="native-g32 TP4"):
        initialize_qpn_m1(SimpleNamespace(), shape_contract=False)


@pytest.mark.parametrize(
    "field,value",
    [
        ("hidden_size", 3072),
        ("moe_intermediate_size", 704),
        ("moe_intermediate_size", 512),
        ("num_experts", 256),
        ("num_experts_per_tok", 8),
        ("hidden_size", None),
    ],
)
@pytest.mark.parametrize("method", [None, "dflash"])
def test_other_awq_shapes_leave_tuned_defaults_unset(profile, field, value, method):
    from vllm.model_executor.layers.quantization.awq_qpn_sm70 import initialize_qpn_m1

    target = model()
    setattr(target.hf_text_config, field, value)
    assert apply_profile(profile, target, 4, is_sm70=True, speculative_method=method)
    assert not (set(AWQ) | {TAIL_GRAPHS}) & set(os.environ)
    assert os.environ["VLLM_SM70_QSA_SHARED_KEY"] == "1"
    assert not initialize_qpn_m1(SimpleNamespace(), shape_contract=False)


@pytest.mark.parametrize(
    "metadata",
    [None, {}, {"bits": 4, "group_size": 128}, {"bits": 8, "group_size": 32}],
)
def test_non_native_g32_or_unknown_quantization_uses_generic_awq(profile, metadata):
    target = model()
    target.hf_config.quantization_config = metadata
    assert apply_profile(profile, target, 4, is_sm70=True)
    assert not set(AWQ) & set(os.environ)


@pytest.mark.parametrize("owner", ["hf_config", "hf_text_config", "model_arch_config"])
@pytest.mark.parametrize("legacy_keys", [False, True])
def test_production_awq_metadata_locations_and_aliases(profile, owner, legacy_keys):
    target = model()
    del target.hf_config.quantization_config
    metadata = (
        {"w_bit": 4, "q_group_size": 32}
        if legacy_keys
        else {"bits": 4, "group_size": 32}
    )
    if not hasattr(target, owner):
        setattr(target, owner, SimpleNamespace())
    getattr(target, owner).quantization_config = metadata
    assert apply_profile(profile, target, 4, is_sm70=True)
    assert all(os.environ.get(name) == value for name, value in AWQ.items())


def test_unsupported_awq_shape_keeps_explicit_fail_closed_request(profile, monkeypatch):
    from vllm.model_executor.layers.quantization.awq_qpn_sm70 import initialize_qpn_m1

    target = model()
    target.hf_text_config.num_experts = 256
    monkeypatch.setenv("VLLM_SM70_AWQ_QWEN38_QPN_M1", "1")
    assert apply_profile(profile, target, 4, is_sm70=True)
    with pytest.raises(RuntimeError, match="native-g32 TP4"):
        initialize_qpn_m1(SimpleNamespace(), shape_contract=False)


@pytest.mark.parametrize(
    "is_sm70,dtype",
    [(True, torch.float16), (False, torch.float16), (True, torch.bfloat16)],
)
@pytest.mark.parametrize("override", [None, "0"])
def test_upstream_still_owns_fp16_projection_gates(
    profile, monkeypatch, is_sm70, dtype, override
):
    from vllm.revolta_profiles.qwen_qsa import _apply_sm70_qwen38_decode_defaults

    target = model(dtype=dtype)
    target.architectures = ["Qwen4ExpForConditionalGeneration"]
    target.multimodal_config = SimpleNamespace(language_model_only=False)
    cfg = SimpleNamespace(
        model_config=target,
        speculative_config=None,
        parallel_config=SimpleNamespace(enable_expert_parallel=False, enable_dbo=False),
    )
    if override is not None:
        for name in FP16:
            monkeypatch.setenv(name, override)
    apply_profile(profile, target, 4, is_sm70=is_sm70)
    assert all(os.environ.get(name) == override for name in FP16)
    _apply_sm70_qwen38_decode_defaults(cfg, is_sm70=is_sm70)
    expected = override
    if override is None and is_sm70 and dtype == torch.float16:
        expected = "1"
    assert all(os.environ.get(name) == expected for name in FP16)


@pytest.mark.parametrize("caps", [[], [(8, 0)], [(7, 0), (8, 0)], [(7, 0)] * 4])
def test_hardware_detection_without_cuda_context(profile, monkeypatch, caps):
    import vllm.platforms

    platform = SimpleNamespace(
        is_cuda=lambda: True,
        device_count=lambda: len(caps),
        is_device_capability=lambda cap, device_id: caps[device_id] == cap,
    )
    monkeypatch.setattr(vllm.platforms, "current_platform", platform)
    assert profile.all_visible_devices_sm70() == bool(
        caps and all(c == (7, 0) for c in caps)
    )
    platform.is_cuda = lambda: False
    assert not profile.all_visible_devices_sm70()


def run_engineargs_early_policy(profile, monkeypatch, apply=None, **engine_kwargs):
    """Execute EngineArgs' real sequence from the profile import to MTP defaults.

    apply, if given, replaces the Flash-Next class's env_defaults."""
    import vllm.revolta_profile as installed
    from vllm.config import CompilationConfig
    from vllm.engine.arg_utils import EngineArgs

    monkeypatch.setattr(
        installed, "_apply_profile_defaults", profile._apply_profile_defaults
    )
    if apply is not None:
        monkeypatch.setattr(qwen38_flash_next(), "env_defaults", apply)
    monkeypatch.setattr(
        installed, "frontend_interconnect_mode", profile.frontend_interconnect_mode
    )
    monkeypatch.setattr(installed, "all_visible_devices_sm70", lambda: True)
    # Execute the real early sequence, including the real MTP default method.
    import vllm.engine.arg_utils as arg_utils

    monkeypatch.setattr(arg_utils, "get_model_path", lambda path, _revision: path)
    monkeypatch.setattr(
        arg_utils,
        "current_platform",
        SimpleNamespace(
            is_cuda_alike=lambda: True,
            get_device_capability=lambda: SimpleNamespace(major=7, minor=0),
        ),
    )
    assert arg_utils.__file__ is not None
    tree = ast.parse(Path(arg_utils.__file__).read_text())
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "EngineArgs"
    )
    fn = next(
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "create_engine_config"
    )
    start = next(
        i
        for i, n in enumerate(fn.body)
        if isinstance(n, ast.ImportFrom) and n.module == "vllm.revolta_profile"
    )
    end = next(
        i
        for i, n in enumerate(fn.body)
        if isinstance(n, ast.Assign)
        and isinstance(n.value, ast.Call)
        and isinstance(n.value.func, ast.Attribute)
        and n.value.func.attr == "_maybe_apply_sm70_mtp_defaults"
    )
    args = EngineArgs(
        model="unused",
        tensor_parallel_size=4,
        max_num_seqs=8,
        compilation_config=CompilationConfig(),
        speculative_config={"method": "mtp", "num_speculative_tokens": 4},
        **engine_kwargs,
    )
    target = model()
    target.hf_text_config.mtp_num_hidden_layers = 1
    target.is_hybrid = True
    target.runner_type = "generate"
    args._check_feature_supported = Mock()
    exec(
        compile(
            ast.Module(body=fn.body[start : end + 1], type_ignores=[]),
            "early_policy",
            "exec",
        ),
        {
            "self": args,
            "model_config": target,
            "usage_context": SimpleNamespace(name="OPENAI_API_SERVER"),
        },
    )
    return args


def test_engineargs_profile_precedes_actual_mtp_defaults(profile, monkeypatch):
    args = run_engineargs_early_policy(profile, monkeypatch)
    assert args.compilation_config.fast_moe_cold_start is None
    assert args.compilation_config.cudagraph_capture_sizes is None


def test_hybrid_serving_environment_overrides(profile, monkeypatch):
    overrides = {
        "VLLM_SM70_QSA_GROUPED_LPT": "0",
        "VLLM_SM70_GDN_SKINNY_MPLAN": "0",
        "VLLM_SM70_DFLASH2_FUSED_QKV_PACK": "0",
        "VLLM_SM70_AWQ_MOE_INT4_ZERO": "0",
    }
    for name, value in overrides.items():
        monkeypatch.setenv(name, value)
    assert apply_profile(
        profile,
        model(),
        4,
        is_sm70=True,
        hybrid_serving=True,
        speculative_method="dflash",
    )
    assert all(os.environ.get(name) == value for name, value in overrides.items())


@pytest.mark.parametrize(("method", "qkv_pack"), [("dflash", "1"), ("mtp", None)])
def test_hybrid_serving_environment_defaults(profile, method, qkv_pack):
    assert apply_profile(
        profile,
        model(),
        4,
        is_sm70=True,
        hybrid_serving=True,
        speculative_method=method,
    )
    assert os.environ["VLLM_SM70_QSA_GROUPED_LPT"] == "1"
    assert os.environ["VLLM_SM70_GDN_SKINNY_MPLAN"] == "1"
    assert os.environ["VLLM_SM70_AWQ_MOE_INT4_ZERO"] == "1"
    assert os.environ.get("VLLM_SM70_DFLASH2_FUSED_QKV_PACK") == qkv_pack


def hybrid_serving_args(
    profile,
    monkeypatch,
    tmp_path,
    method,
    flags,
    spec_options,
    *,
    active=True,
    serving=True,
    indexer_budget=2048,
    dflash_selector=True,
    shorthand=False,
    target_text=None,
):
    from transformers import Qwen3Config

    from vllm import revolta_profile
    from vllm.config import speculative
    from vllm.engine import arg_utils
    from vllm.platforms import current_platform
    from vllm.platforms.cpu import CpuPlatform
    from vllm.transformers_utils.configs.qwen3_next import Qwen3NextConfig
    from vllm.usage.usage_lib import UsageContext
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    Qwen3NextConfig(
        architectures=["Qwen3NextForCausalLM"], num_key_value_heads=2
    ).save_pretrained(tmp_path / "target")
    argv = [
        "--model",
        str(tmp_path / "target"),
        "--dtype",
        "half",
        "--tensor-parallel-size",
        "4",
        "--distributed-executor-backend",
        "mp",
        *flags,
    ]
    if method is not None:
        raw = {
            "method": method,
            "num_speculative_tokens": 7 if method == "dflash" else 4,
            **spec_options,
        }
        if method == "dflash":
            dflash_config = {"block_size": 8}
            draft_arch = "DFlashDraftModel"
            if dflash_selector:
                dflash_config["selector_top_k"] = 16
                draft_arch = "DFlash2DraftModel"
            Qwen3Config(
                architectures=[draft_arch],
                num_attention_heads=4,
                num_key_value_heads=2,
                dflash_config=dflash_config,
            ).save_pretrained(tmp_path / "draft")
            raw["model"] = str(tmp_path / "draft")
        if shorthand:
            argv.extend(
                (
                    "--spec-method",
                    raw.pop("method"),
                    "--spec-model",
                    raw.pop("model"),
                    "--spec-tokens",
                    str(raw.pop("num_speculative_tokens")),
                )
            )
        if raw:
            argv.extend(("--speculative-config", json.dumps(raw)))

    monkeypatch.setattr(arg_utils, "current_platform", CpuPlatform())
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    # Platforms without a GPU have no device count; the TP4 probe needs one.
    # A real count, or one a test set, stays.
    if current_platform.device_count is None:
        monkeypatch.setattr(current_platform, "device_count", lambda: 4)
    monkeypatch.setattr(revolta_profile, "all_visible_devices_sm70", lambda: active)
    monkeypatch.setattr(
        revolta_profile, "_apply_profile_defaults", profile._apply_profile_defaults
    )
    # The Qwen3-Next mock carries Flash-Next's QSA metadata.
    register_mock_qwen_qsa(monkeypatch)
    monkeypatch.setattr(
        speculative,
        "ModelConfig",
        lambda **kwargs: arg_utils.ModelConfig(**(kwargs | {"quantization": None})),
    )
    parser = arg_utils.EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = arg_utils.EngineArgs.from_cli_args(parser.parse_args(argv))
    target = args.create_model_config()
    target.quantization = "awq"
    target.hf_text_config.update(vars(model().hf_text_config))
    target.hf_text_config.indexer_budget = indexer_budget
    target.hf_text_config.update(target_text or {})
    target.hf_config.quantization_config = model().hf_config.quantization_config
    monkeypatch.setattr(args, "create_model_config", lambda: target)

    context = UsageContext.OPENAI_API_SERVER if serving else UsageContext.LLM_CLASS
    return args, context


MTP_DSD = [(1, 3, 4), (4, 8, 3)]
DFLASH_DSD = [(1, 3, 7), (4, 4, 3), (5, 8, 4)]
DFLASH_LOOKUP = (5, 16, 65536, 1)


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("method", "flags", "spec_options", "active", "serving", "expected"),
    [
        # Expected: sequences, tokens, prefix cache, DSD, lookup, long threshold.
        ("mtp", [], {}, True, True, (8, 8192, True, MTP_DSD, None, 4896)),
        (None, [], {}, True, True, (8, 8192, True, None, None, 4896)),
        (
            "mtp",
            ["--no-enable-prefix-caching"],
            {},
            True,
            True,
            (8, 8192, False, None, None, 4896),
        ),
        (
            "mtp",
            [
                "--max-num-seqs",
                "4",
                "--max-num-batched-tokens",
                "4096",
                "--long-prefill-token-threshold",
                "0",
            ],
            {"num_speculative_tokens_per_batch_size": [[1, 4, 2]]},
            True,
            True,
            (4, 4096, True, [(1, 4, 2)], None, 0),
        ),
        (
            "mtp",
            [],
            {"num_speculative_tokens": 3},
            True,
            True,
            (8, 8192, True, None, None, 4896),
        ),
        (
            "dflash",
            [],
            {},
            True,
            True,
            (8, 8192, True, DFLASH_DSD, DFLASH_LOOKUP, 4896),
        ),
        (
            "dflash",
            [],
            {"dflash2_lookup": {"enabled": False}},
            True,
            True,
            (8, 8192, True, DFLASH_DSD, None, 4896),
        ),
        (
            "dflash",
            [],
            {
                "num_speculative_tokens_per_batch_size": None,
                "dflash2_lookup": {
                    "enabled": True,
                    "policy": "longest",
                    "nmin": 5,
                    "nmax": 10,
                    "max_requests": 2,
                },
            },
            True,
            True,
            (8, 8192, True, None, (5, 10, 65536, 2), 4896),
        ),
        (
            "dflash",
            [],
            {"num_speculative_tokens": 4},
            True,
            True,
            (8, 8192, True, None, None, 4896),
        ),
        ("mtp", [], {}, True, False, (1024, 16384, False, None, None, 0)),
        ("mtp", [], {}, False, True, (512, 8192, False, None, None, 0)),
    ],
)
def test_engineargs_revolta_hybrid_serving_defaults(
    profile,
    monkeypatch,
    tmp_path,
    method,
    flags,
    spec_options,
    active,
    serving,
    expected,
):
    from vllm.engine import arg_utils

    args, context = hybrid_serving_args(
        profile,
        monkeypatch,
        tmp_path,
        method,
        flags,
        spec_options,
        active=active,
        serving=serving,
    )
    monkeypatch.setattr(arg_utils, "VllmConfig", SimpleNamespace)
    config = args.create_engine_config(usage_context=context)
    scheduler = config.scheduler_config
    spec = config.speculative_config
    lookup = getattr(spec, "dflash2_lookup", None)
    assert (
        scheduler.max_num_seqs,
        scheduler.max_num_batched_tokens,
        config.cache_config.enable_prefix_caching,
        getattr(spec, "num_speculative_tokens_per_batch_size", None),
        (lookup.nmin, lookup.nmax, lookup.search_window, lookup.max_requests)
        if lookup is not None and lookup.enabled
        else None,
        scheduler.long_prefill_token_threshold,
    ) == expected


@pytest.mark.skip_global_cleanup
def test_engineargs_qwen4_35b_dflash_schedule(profile, monkeypatch, tmp_path):
    from vllm.engine import arg_utils

    qwen4 = {
        "hidden_size": 2048,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
    }
    args, context = hybrid_serving_args(
        profile, monkeypatch, tmp_path, "dflash", [], {}, target_text=qwen4
    )
    from vllm.revolta_profiles import REVOLTA_MODEL_PROFILES

    # The mock now carries Qwen4-35B-A3B's GDN shape.
    monkeypatch.setitem(
        REVOLTA_MODEL_PROFILES, "Qwen3NextForCausalLM", Qwen4_35BA3BProfile
    )
    monkeypatch.setattr(arg_utils, "VllmConfig", SimpleNamespace)
    config = args.create_engine_config(usage_context=context)
    spec = config.speculative_config
    assert spec.num_speculative_tokens_per_batch_size == [
        (1, 1, 7),
        (2, 16, 3),
    ]


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("source", ["cli", "yaml"])
def test_hybrid_serving_preserves_disabled_prefill(
    profile, monkeypatch, tmp_path, source
):
    from vllm.engine import arg_utils

    flags = ["--max-model-len", "16384"]
    if source == "yaml":
        config_file = tmp_path / "serve.yaml"
        config_file.write_text(
            "enable-prefix-caching: false\n"
            "enable-chunked-prefill: false\n"
            "async-scheduling: false\n"
        )
        flags.extend(("--config", str(config_file)))
    else:
        flags.extend(
            (
                "--no-enable-prefix-caching",
                "--no-enable-chunked-prefill",
                "--no-async-scheduling",
            )
        )
    args, context = hybrid_serving_args(
        profile, monkeypatch, tmp_path, "mtp", flags, {}
    )
    monkeypatch.setattr(arg_utils, "VllmConfig", SimpleNamespace)
    config = args.create_engine_config(usage_context=context)
    scheduler = config.scheduler_config
    assert scheduler.max_num_batched_tokens == 16384
    assert scheduler.enable_chunked_prefill is False
    assert scheduler.async_scheduling is False
    assert config.cache_config.enable_prefix_caching is False


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("flags", "serving", "expected"),
    [
        # Expected: sequences, tokens, prefix cache.
        ([], True, (8, 2048, True)),
        (
            # Explicit values equal to the upstream server defaults.
            ["--max-num-seqs", "512", "--max-num-batched-tokens", "8192"],
            True,
            (512, 8192, True),
        ),
        ([], False, (1024, 16384, False)),
    ],
)
def test_engineargs_hy4_serving_defaults(
    profile, monkeypatch, tmp_path, flags, serving, expected
):
    from vllm.engine import arg_utils

    args, context = hybrid_serving_args(
        profile, monkeypatch, tmp_path, None, flags, {}, serving=serving
    )
    as_hy4(args.create_model_config())
    monkeypatch.setattr(arg_utils, "VllmConfig", SimpleNamespace)
    config = args.create_engine_config(usage_context=context)
    scheduler = config.scheduler_config
    assert (
        scheduler.max_num_seqs,
        scheduler.max_num_batched_tokens,
        config.cache_config.enable_prefix_caching,
    ) == expected


@pytest.fixture
def sm70_serving_resolution(monkeypatch):
    from vllm.config import VllmConfig
    from vllm.platforms import current_platform

    # Run real config resolution with the GPU capability checks stubbed.
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setattr("vllm.config.vllm.HAS_TRITON", True)
    monkeypatch.setattr(VllmConfig, "_get_quantization_config", lambda *_: None)
    monkeypatch.setattr(current_platform, "check_and_update_config", lambda _: None)
    monkeypatch.setattr(
        "vllm.config.vllm._any_participating_device_is_capability",
        lambda _, capability: capability == (7, 0),
    )


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("active", [True, False])
def test_hybrid_serving_attention_backend(profile, monkeypatch, tmp_path, active):
    from vllm.engine import arg_utils
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    args, context = hybrid_serving_args(
        profile, monkeypatch, tmp_path, None, [], {}, active=active
    )
    monkeypatch.setattr(arg_utils, "VllmConfig", SimpleNamespace)
    config = args.create_engine_config(usage_context=context)
    expected = AttentionBackendEnum.FLASH_ATTN_V100 if active else None
    assert config.attention_config.backend is expected


@pytest.mark.skip_global_cleanup
def test_dflash2_shorthand_matches_json(
    profile, monkeypatch, tmp_path, sm70_serving_resolution
):
    from vllm.engine import arg_utils
    from vllm.platforms.interface import DeviceCapability

    resolved = []
    for shorthand in (False, True):
        args, context = hybrid_serving_args(
            profile, monkeypatch, tmp_path, "dflash", [], {}, shorthand=shorthand
        )
        platform = arg_utils.current_platform
        monkeypatch.setattr(platform, "is_cuda_alike", lambda: True)
        monkeypatch.setattr(
            platform,
            "get_device_capability",
            lambda device_id=0: DeviceCapability(7, 0),
        )
        spec = args.create_engine_config(usage_context=context).speculative_config
        assert spec.draft_sample_method == "probabilistic"
        assert spec.attention_backend.name == "FLASH_ATTN_V100"
        resolved.append(spec.to_worker_payload())
    assert resolved[0] == resolved[1]


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("method", "flags", "spec_options", "budget", "expected"),
    [
        ("mtp", [], {}, 2048, (False, False, True)),
        (
            "mtp",
            ["--kernel-config", '{"long_context_kv":{"enabled":true}}'],
            {},
            2048,
            (True, False, True),
        ),
        ("mtp", ["--async-scheduling"], {}, 2048, (False, True, False)),
        ("mtp", [], {"gdn_state_replay": False}, 2048, (False, True, False)),
        ("dflash", [], {}, 2048, (True, False, True)),
        ("dflash", [], {}, 8192, (False, False, True)),
        (
            "dflash",
            ["--kernel-config", '{"qsa_dcp_index_shard":false}'],
            {"sm70_dflash2": {"spec_state_replay": False}},
            2048,
            (False, False, False),
        ),
        (
            "dflash",
            [],
            {"sm70_dflash2": {"fused_gdn_verify": True}},
            2048,
            (True, False, False),
        ),
    ],
)
def test_hybrid_serving_index_sharding_and_replay(
    profile,
    monkeypatch,
    tmp_path,
    sm70_serving_resolution,
    method,
    flags,
    spec_options,
    budget,
    expected,
):
    args, context = hybrid_serving_args(
        profile,
        monkeypatch,
        tmp_path,
        method,
        ["--decode-context-parallel-size", "2", *flags],
        spec_options,
        indexer_budget=budget,
    )
    config = args.create_engine_config(usage_context=context)
    assert (
        config.kernel_config.qsa_dcp_index_shard,
        config.scheduler_config.async_scheduling,
        config.speculative_config.gdn_spec_state_replay,
    ) == expected
    assert config.cache_config.mamba_cache_mode == "align"


@pytest.mark.skip_global_cleanup
def test_hybrid_serving_mtp_pp2_keeps_fixed_width(
    profile, monkeypatch, tmp_path, sm70_serving_resolution
):
    from vllm.model_executor.models.registry import ModelRegistry

    # The local metadata fixture stands in for a PP-capable target and draft.
    monkeypatch.setattr(ModelRegistry, "is_pp_supported_model", lambda *_: True)
    args, context = hybrid_serving_args(
        profile, monkeypatch, tmp_path, "mtp", ["--pipeline-parallel-size", "2"], {}
    )
    spec = args.create_engine_config(usage_context=context).speculative_config
    assert spec.num_speculative_tokens == 4
    assert spec.num_speculative_tokens_per_batch_size is None


# I1 supplied these values explicitly in its speculative configuration.
I1_DFLASH2_POLICY = {
    "context_kv_graph": True,
    "context_pipeline": True,
    "verify_fastpath": True,
    "fused_gdn_metadata": True,
    "fused_smallq_metadata": True,
    "grouped_smallq_metadata": True,
    "spec_state_replay": True,
}


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("active", "serving", "selector", "overrides", "environment", "expected"),
    [
        (True, True, True, {}, {}, I1_DFLASH2_POLICY),
        (
            True,
            True,
            True,
            {"context_pipeline": False},
            {
                "VLLM_SM70_DFLASH2_CONTEXT_KV_GRAPH": "0",
                "VLLM_SM70_DFLASH2_FP32_LOGITS": "1",
            },
            I1_DFLASH2_POLICY | {"context_pipeline": False, "context_kv_graph": False},
        ),
        (
            True,
            True,
            True,
            {"context_kv_graph": False},
            {},
            I1_DFLASH2_POLICY | {"context_kv_graph": False, "context_pipeline": False},
        ),
        (
            True,
            True,
            True,
            {},
            {"VLLM_SM70_DFLASH2_CONTEXT_KV_GRAPH": "0"},
            I1_DFLASH2_POLICY | {"context_kv_graph": False, "context_pipeline": False},
        ),
        (
            True,
            True,
            True,
            {"context_kv_graph": False, "context_pipeline": True},
            {},
            I1_DFLASH2_POLICY | {"context_kv_graph": False},
        ),
        (True, True, False, {}, {}, {"spec_state_replay": True}),
        (True, False, True, {}, {}, {}),
        (False, True, True, {}, {}, {}),
    ],
)
def test_dflash2_serving_verifier_defaults(
    profile,
    monkeypatch,
    tmp_path,
    sm70_serving_resolution,
    active,
    serving,
    selector,
    overrides,
    environment,
    expected,
):
    from vllm.config.sm70_dflash2 import Sm70DFlash2Config

    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    args, context = hybrid_serving_args(
        profile,
        monkeypatch,
        tmp_path,
        "dflash",
        [],
        {"sm70_dflash2": overrides} if overrides else {},
        active=active,
        serving=serving,
        dflash_selector=selector,
    )
    spec = args.create_engine_config(usage_context=context).speculative_config
    policy = spec.sm70_dflash2

    expected = expected | {"sparse_target_rejection": active and serving and selector}
    reference = Sm70DFlash2Config(**expected)
    reference.resolve(qualified=False)
    assert policy.qualified is False
    assert policy.graph_options() == reference.graph_options()
    assert policy.spec_state_replay is reference.spec_state_replay
    worker_policy = spec.to_worker_payload()["derived"]["sm70_dflash2"]
    assert all(worker_policy[name] == value for name, value in expected.items())


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("connector", "override", "expected"),
    [
        ("NixlConnector", None, (None, None)),
        ("OffloadingConnector", None, ("expandable_segments:True",) * 2),
        (None, "expandable_segments:False", (None, "expandable_segments:False")),
    ],
)
def test_hybrid_serving_allocator_with_connector(
    profile,
    monkeypatch,
    tmp_path,
    sm70_serving_resolution,
    connector,
    override,
    expected,
):
    flags: list[str] = []
    if connector:
        config = {"kv_connector": connector, "kv_role": "kv_both"}
        flags.extend(("--kv-transfer-config", json.dumps(config)))
    if override:
        monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", override)
    args, context = hybrid_serving_args(
        profile, monkeypatch, tmp_path, "mtp", flags, {}
    )
    args.create_engine_config(usage_context=context)
    assert (
        os.environ.get("PYTORCH_ALLOC_CONF"),
        os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
    ) == expected


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("connector", "serving", "expected"),
    [
        (None, True, ("expandable_segments:True",) * 2),
        ("OffloadingConnector", True, ("expandable_segments:True",) * 2),
        (None, False, (None, None)),
    ],
)
def test_hy4_serving_allocator(
    profile,
    monkeypatch,
    tmp_path,
    sm70_serving_resolution,
    connector,
    serving,
    expected,
):
    flags: list[str] = []
    if connector:
        config = {"kv_connector": connector, "kv_role": "kv_both"}
        flags.extend(("--kv-transfer-config", json.dumps(config)))
    args, context = hybrid_serving_args(
        profile, monkeypatch, tmp_path, None, flags, {}, serving=serving
    )
    as_hy4(args.create_model_config())
    vllm_config = args.create_engine_config(usage_context=context)
    # Offline use keeps the process environment through both profile calls.
    assert {name: os.environ.get(name) for name in HY4} == (
        HY4 if serving else dict.fromkeys(HY4)
    )
    if connector:
        # The recommended Host KV connector keeps the hybrid KV cache manager.
        assert vllm_config.scheduler_config.disable_hybrid_kv_cache_manager is False
    assert (
        os.environ.get("PYTORCH_ALLOC_CONF"),
        os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
    ) == expected
    if expected[1] is not None:
        from vllm import revolta_profile

        # The allocator default is written by the installed module.
        assert os.environ["NCCL_GRAPH_REGISTER"] == "0"
        assert revolta_profile.value_source("PYTORCH_CUDA_ALLOC_CONF") == "profile"


def hy4_kv_config(
    profile, monkeypatch, tmp_path, kv_flags, *, active=True, hy4=True, quant=None
):
    args, context = hybrid_serving_args(
        profile,
        monkeypatch,
        tmp_path,
        None,
        kv_flags,
        {},
        active=active,
        serving=False,
    )
    target = args.create_model_config()
    if hy4:
        as_hy4(target)
    if quant is not None:
        target.hf_config.quantization_config = quant
    return args.create_engine_config(usage_context=context)


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("kv_flags", "expected"),
    [
        ([], "int8_ds_mla"),
        (["--kv-cache-dtype", "auto"], "int8_ds_mla"),
        (["--kv-cache-dtype", "float16"], "float16"),
        (["--kv-cache-dtype", "fp8_ds_mla"], "fp8_ds_mla"),
        (["--kv-cache-dtype", "int8_ds_mla"], "int8_ds_mla"),
    ],
)
def test_hy4_profile_auto_kv_cache_dtype(
    profile, monkeypatch, tmp_path, sm70_serving_resolution, kv_flags, expected
):
    # Offline use: the KV format follows the profile, not the API server.
    config = hy4_kv_config(profile, monkeypatch, tmp_path, kv_flags)
    assert config.cache_config.cache_dtype == expected
    assert config.cache_config.cache_dtype_from_checkpoint is False


@pytest.mark.skip_global_cleanup
def test_hy4_profile_checkpoint_kv_directive_defaults_to_int8(
    profile, monkeypatch, tmp_path, sm70_serving_resolution
):
    # SM70 ignores the checkpoint's FP8 KV directive; the Hy4 default applies.
    quant = {"quant_method": "modelopt", "kv_cache_quant_algo": "FP8"}
    config = hy4_kv_config(profile, monkeypatch, tmp_path, [], quant=quant)
    assert config.cache_config.cache_dtype == "int8_ds_mla"
    assert config.cache_config.cache_dtype_from_checkpoint is False


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(("active", "hy4"), [(False, True), (True, False)])
def test_auto_kv_cache_dtype_outside_hy4_profile(
    profile, monkeypatch, tmp_path, sm70_serving_resolution, active, hy4
):
    # The QSA policy that resolves "auto" to INT8 on an SM70 GPU is a separate
    # rule; keep it out so the result does not depend on the host.
    monkeypatch.setattr(
        "vllm.models.qwen4_exp.nvidia.ops.qsa.qsa_e4m3_capability_reason",
        lambda _dtype: "not under test",
    )
    config = hy4_kv_config(profile, monkeypatch, tmp_path, [], active=active, hy4=hy4)
    assert config.cache_config.cache_dtype == "auto"


@pytest.mark.parametrize(
    ("quantization", "method", "source", "overrides", "expected"),
    [
        ("awq", "dflash", "cli", {}, (1024, 1, 0)),
        ("modelopt_fp4", "mtp", "yaml", {}, (1024, 1, 0)),
        ("awq", "qwen4_exp_mtp", "json", {}, (1024, 1, 0)),
        ("awq", None, "json", {}, (0, 1, 250)),
        ("awq", "mtp", "json", {"enable_chunked_prefill": False}, (0, 1, 0)),
        (
            "awq",
            "dflash",
            "json",
            {
                "prefill_pressure_token_budget": 0,
                "prefill_pressure_threshold": 2,
                "mixed_prefill_step_latency_ms": 250,
            },
            (0, 2, 250),
        ),
    ],
)
def test_engineargs_prefill_pressure_profile(
    profile,
    monkeypatch,
    tmp_path,
    quantization,
    method,
    source,
    overrides,
    expected,
):
    import yaml
    from transformers import Qwen3Config

    from vllm import revolta_profile
    from vllm.config import speculative
    from vllm.engine import arg_utils
    from vllm.platforms.cpu import CpuPlatform
    from vllm.platforms.interface import DeviceCapability
    from vllm.transformers_utils.configs.qwen3_next import Qwen3NextConfig
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    model_dir = tmp_path / "target"
    Qwen3NextConfig(architectures=["Qwen3NextForCausalLM"]).save_pretrained(model_dir)
    raw = {"method": method, "num_speculative_tokens": 4}
    if method == "dflash":
        draft = tmp_path / "draft"
        Qwen3Config(
            architectures=["DFlash2DraftModel"],
            num_attention_heads=4,
            num_key_value_heads=4,
            dflash_config={"selector_top_k": 16, "block_size": 5},
        ).save_pretrained(draft)
        raw["model"] = str(draft)

    argv = [
        "--model",
        str(model_dir),
        "--dtype",
        "float16",
        "--tensor-parallel-size",
        "4",
        "--distributed-executor-backend",
        "mp",
    ]
    if source == "yaml":
        config = tmp_path / "serve.yaml"
        config.write_text(yaml.safe_dump({"spec-method": method, "spec-tokens": 4}))
        argv.extend(["--config", str(config)])
    elif source == "cli":
        argv.extend(
            [
                "--spec-method",
                method,
                "--spec-tokens",
                "4",
                "--spec-model",
                raw["model"],
            ]
        )
    elif method is not None:
        argv.extend(["--speculative-config", json.dumps(raw)])

    monkeypatch.setattr(arg_utils, "current_platform", CpuPlatform())
    monkeypatch.setattr(revolta_profile, "all_visible_devices_sm70", lambda: True)
    monkeypatch.setattr(
        revolta_profile, "_apply_profile_defaults", profile._apply_profile_defaults
    )
    # The Qwen3-Next mock carries Flash-Next's QSA metadata.
    register_mock_qwen_qsa(monkeypatch)
    # Keep real speculative argument resolution and scheduler construction.
    # The local checkpoint configs stand in for quantized weights.
    monkeypatch.setattr(
        speculative,
        "ModelConfig",
        lambda **kwargs: arg_utils.ModelConfig(**(kwargs | {"quantization": None})),
    )
    parser = arg_utils.EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = arg_utils.EngineArgs.from_cli_args(parser.parse_args(argv))
    for name, value in overrides.items():
        setattr(args, name, value)
    target = args.create_model_config()
    target.quantization = quantization
    target.hf_text_config.update(vars(model(quantization).hf_text_config))
    legacy_mtp_graphs = method == "mtp" and source == "json"
    if legacy_mtp_graphs:
        monkeypatch.setenv("VLLM_1CAT_DISABLE_SM70_MTP_DEFAULTS", "0")
        monkeypatch.setattr(arg_utils.current_platform, "is_cuda_alike", lambda: True)
        monkeypatch.setattr(
            arg_utils.current_platform,
            "get_device_capability",
            lambda: DeviceCapability(7, 0),
        )
        args.max_num_seqs = 8
    monkeypatch.setattr(args, "create_model_config", lambda: target)
    monkeypatch.setattr(arg_utils, "VllmConfig", SimpleNamespace)

    config = args.create_engine_config()
    assert getattr(config.speculative_config, "method", None) == (
        "mtp" if method == "qwen4_exp_mtp" else method
    )
    scheduler = config.scheduler_config
    assert (
        scheduler.prefill_pressure_token_budget,
        scheduler.prefill_pressure_threshold,
        scheduler.mixed_prefill_step_latency_ms,
    ) == expected
    if legacy_mtp_graphs:
        sizes = config.compilation_config.cudagraph_capture_sizes
        assert sizes is not None and max(sizes) == 40


@pytest.mark.parametrize(
    ("requested", "disabled", "expected"),
    [
        (None, False, "pex_p2p"),
        ("nccl", False, "no_p2p"),
        # EngineArgs does not see the placement; VllmConfig takes the
        # declared mesh, as it takes a detected one.
        ("nvlink", False, "pex_p2p"),
        ("auto", True, "no_p2p"),
    ],
)
def test_engineargs_profile_receives_frontend_interconnect(
    profile, monkeypatch, requested, disabled, expected
):
    if requested is not None:
        monkeypatch.setenv("VLLM_SM70_INTERCONNECT", requested)
    seen = []

    env_defaults = qwen38_flash_next().env_defaults

    def apply(*args, **kwargs):
        seen.append(kwargs["interconnect_mode"])
        return env_defaults(*args, **kwargs)

    run_engineargs_early_policy(
        profile, monkeypatch, apply, disable_custom_all_reduce=disabled
    )
    assert seen == [expected]
    assert ("VLLM_SM70_CAR_VMM_SAFE" in os.environ) == (expected != "no_p2p")


AUTO_LOGGED = "auto (resolved by workers)"
DISABLED_LOGGED = "no_p2p (custom all-reduce disabled; P2P not checked)"
INTERCONNECT_CASES = [
    (None, False, "pex_p2p", AUTO_LOGGED),
    ("auto", False, "pex_p2p", AUTO_LOGGED),
    ("pex", False, "pex_p2p", "pex_p2p"),
    (
        " NCCL ",
        False,
        "no_p2p",
        "no_p2p (VLLM_SM70_INTERCONNECT=nccl; P2P not checked)",
    ),
    # Without the local TP4 placement a declaration is left to the workers.
    ("nvlink", False, "pex_p2p", "pending (resolved by workers)"),
    ("nvlink", True, "no_p2p", DISABLED_LOGGED),
    ("auto", True, "no_p2p", DISABLED_LOGGED),
    ("bogus", False, "pex_p2p", "pending (resolved by workers)"),
]


@pytest.mark.parametrize(
    ("requested", "disabled", "expected", "logged"), INTERCONNECT_CASES
)
def test_frontend_interconnect_mode_and_audit(
    profile, monkeypatch, requested, disabled, expected, logged
):
    # With no local device IDs the frontend only has the explicit policy.
    if requested is not None:
        monkeypatch.setenv("VLLM_SM70_INTERCONNECT", requested)
    mode = profile.frontend_interconnect_mode(
        tensor_parallel_size=4, disable_custom_all_reduce=disabled
    )
    assert mode == expected
    assert apply_profile(profile, model(), 4, is_sm70=True, interconnect_mode=mode)
    assert ("VLLM_SM70_CAR_VMM_SAFE" in os.environ) == (expected != "no_p2p")
    audit = json.loads(
        profile.profile_audit(
            enabled=True, interconnect_mode=mode, disable_custom_all_reduce=disabled
        )
    )
    # Name a mode only for an explicit choice: on an NVLink machine an auto
    # policy must not read "pex_p2p" while the workers log nvlink.
    assert audit["interconnect_mode"] == logged
    assert audit["interconnect_policy"] == ("auto" if requested is None else requested)
    assert len(audit["values"]) == 54


def test_audit_marks_topology_no_p2p(profile):
    # With auto and custom all-reduce enabled, only the TP4 NVML screen gives
    # the frontend no_p2p; it does not check peer access either.
    audit = json.loads(profile.profile_audit(enabled=True, interconnect_mode="no_p2p"))
    assert audit["interconnect_mode"] == "no_p2p (topology; P2P not checked)"


def test_frontend_nccl_override_applies_to_tp4_only(profile, monkeypatch):
    # Workers honor it on TP4 only: a TP2 NVLink pair keeps the custom
    # all-reduce, and the reserve tiers measured with it.
    monkeypatch.setenv("VLLM_SM70_INTERCONNECT", "nccl")
    assert profile.frontend_interconnect_mode(tensor_parallel_size=4) == "no_p2p"
    assert profile.frontend_interconnect_mode(tensor_parallel_size=2) == "pex_p2p"


@pytest.mark.skip_global_cleanup
def test_engineargs_cross_root_withdraws_custom_ar_defaults(
    profile, monkeypatch, tmp_path, sm70_serving_resolution
):
    # Auto policy on TP4 GPUs under different PCIe roots: EngineArgs applies
    # the defaults under the PCIe fallback, VllmConfig then sees the placement
    # and takes the custom all-reduce defaults back.
    from vllm import revolta_profile
    from vllm.platforms import current_platform

    monkeypatch.setattr(revolta_profile, "local_tp4_device_ids", lambda _: (0, 1, 2, 3))
    monkeypatch.setattr(
        revolta_profile,
        "_select_sm70_interconnect",
        lambda *_: SimpleNamespace(mode="no_p2p"),
    )
    monkeypatch.setattr(current_platform, "device_count", lambda: 4)
    # Without a GPU the platform turns the custom all-reduce off, which
    # would reach no_p2p without the topology.
    monkeypatch.setattr(current_platform, "use_custom_allreduce", lambda: True)
    monkeypatch.setattr(
        current_platform, "has_device_capability", lambda cap: cap == 70
    )
    monkeypatch.setattr(
        current_platform,
        "is_device_capability",
        lambda cap, device_id=0: cap in (70, (7, 0)),
    )
    names = ("VLLM_SM70_CAR_VMM_SAFE", "VLLM_V2_CUDAGRAPH_MEM_MIB")
    before: list[dict] = []
    # The helper writes through the fixture's module; take back through it.
    withdraw = profile.withdraw_custom_ar_defaults

    def record_then_withdraw():
        before.append({name: os.environ.get(name) for name in names})
        withdraw()

    monkeypatch.setattr(
        revolta_profile, "withdraw_custom_ar_defaults", record_then_withdraw
    )
    args, context = hybrid_serving_args(profile, monkeypatch, tmp_path, "mtp", [], {})
    args.create_engine_config(usage_context=context)
    # Written before the placement was known, then taken back.
    assert before and all(before[0].values()), before
    assert not any(name in os.environ for name in names)


def test_no_p2p_keeps_an_explicit_graph_reserve(profile, monkeypatch):
    # Set after import vllm, before the config is built.
    monkeypatch.setenv("VLLM_V2_CUDAGRAPH_MEM_MIB", "860")
    profile.withdraw_custom_ar_defaults()
    assert os.environ["VLLM_V2_CUDAGRAPH_MEM_MIB"] == "860"
    assert profile.value_source("VLLM_V2_CUDAGRAPH_MEM_MIB") == "environment"


def _applied_profile(profile, monkeypatch, requested, disabled):
    with monkeypatch.context() as m:
        m.setattr(os, "environ", {})
        envs.disable_envs_cache()
        profile._PROFILE_VALUES.clear()
        profile._INITIAL_ENV.clear()
        if requested is not None:
            os.environ["VLLM_SM70_INTERCONNECT"] = requested
        mode = profile.frontend_interconnect_mode(
            tensor_parallel_size=4, disable_custom_all_reduce=disabled
        )
        assert apply_profile(profile, model(), 4, is_sm70=True, interconnect_mode=mode)
        audit = json.loads(
            profile.profile_audit(
                enabled=True,
                interconnect_mode=mode,
                disable_custom_all_reduce=disabled,
            )
        )
        environ = dict(os.environ)
    envs.disable_envs_cache()
    return mode, audit, environ


def test_audit_log_text_does_not_change_applied_values(profile, monkeypatch):
    # The logged mode is the only field that depends on whether the frontend
    # knows the interconnect: auto, pex and nvlink apply the same values and
    # sources, and so do the two ways of reaching no_p2p.
    by_mode: dict[str, list] = {}
    for requested, disabled, expected, logged in INTERCONNECT_CASES:
        mode, audit, environ = _applied_profile(
            profile, monkeypatch, requested, disabled
        )
        assert (mode, audit.pop("interconnect_mode")) == (expected, logged)
        audit.pop("interconnect_policy")
        environ.pop("VLLM_SM70_INTERCONNECT", None)
        applied = "no_p2p" if expected == "no_p2p" else "p2p"
        by_mode.setdefault(applied, []).append((audit, environ))
    for rows in by_mode.values():
        assert all(row == rows[0] for row in rows)
    assert by_mode["p2p"][0][0] != by_mode["no_p2p"][0][0]


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    "case",
    [
        "nvlink",
        "declared",
        "declared_disabled",
        "pcie",
        "explicit",
        "assigned",
        "denied",
        "deferred",
        "deferred_pool",
        "deferred_connector",
    ],
)
def test_engineargs_nvlink_profile(
    profile, monkeypatch, tmp_path, sm70_serving_resolution, case
):
    from vllm import revolta_profile
    from vllm.config import vllm as config_module
    from vllm.platforms import current_platform

    # "declared" reaches NVLink only through VLLM_SM70_INTERCONNECT=nvlink,
    # with NVML reporting no links at all (a host that hands the GPUs over in a
    # device cgroup): every default below must come out as in the detected
    # case.
    # "declared_disabled" adds --disable-custom-all-reduce, which the
    # declaration does not override.
    declared = case.startswith("declared")
    disabled = case == "declared_disabled"
    if case == "declared":
        case = "nvlink"
    topology = Mock(return_value=case != "pcie" and not declared)
    if case == "denied":
        # CUDA capability reads succeed while NVML topology is not permitted.
        topology.side_effect = RuntimeError("NVMLError_NoPermission")
    monkeypatch.setattr(current_platform, "is_fully_connected", topology, raising=False)
    monkeypatch.setattr(
        current_platform, "is_pcie_switch_connected", lambda _: True, raising=False
    )
    monkeypatch.setattr(
        current_platform,
        "get_all_gpu_pci_bus_ids",
        lambda: dict.fromkeys(range(4), ""),
        raising=False,
    )
    monkeypatch.setattr(current_platform, "device_count", lambda: 4)
    monkeypatch.setattr(
        current_platform, "is_device_capability", lambda cap, device_id=0: cap == (7, 0)
    )
    monkeypatch.setattr(current_platform, "use_custom_allreduce", lambda: True)
    if declared:
        monkeypatch.setenv("VLLM_SM70_INTERCONNECT", "nvlink")
    monkeypatch.setattr(revolta_profile, "profile_audit", profile.profile_audit)
    profile_log = Mock(wraps=config_module.logger.info_once)
    monkeypatch.setattr(config_module.logger, "info_once", profile_log)
    flags = ["--decode-context-parallel-size", "2", "--kv-cache-dtype", "float16"]
    if disabled:
        flags.append("--disable-custom-all-reduce")
    spec_options: dict[str, Any] = {
        "num_speculative_tokens": 4 if case in ("pcie", "explicit", "denied") else 5
    }
    connector = [
        "--kv-transfer-config",
        '{"kv_connector":"OffloadingConnector","kv_role":"kv_both",'
        '"kv_connector_extra_config":{"cpu_bytes_to_use":51539607552}}',
    ]
    if case in ("nvlink", "deferred_connector"):
        flags += connector
    if case == "deferred_pool":
        # The CPU pool shorthand names the same connector.
        flags += ["--kv-offloading-size", "48"]
    if case.startswith("deferred"):
        spec_options["gdn_deferred_commit_metadata"] = True
        # Admit deferred commit for the stand-in target model, keeping the
        # connector rule.
        reasons = config_module._gdn_spec_state_replay_reasons
        monkeypatch.setattr(
            config_module,
            "_gdn_spec_state_replay_reasons",
            lambda *a, **kw: [r for r in reasons(*a, **kw) if "KV connector" in r],
        )
    if case == "explicit":
        flags += [
            "--no-enable-hc-sp",
            "--no-async-scheduling",
            "--kernel-config",
            json.dumps(
                {
                    "sm70_hc_ll_async": False,
                    "sm70_qsa_paged_fp16_h6": False,
                    "sm70_qsa_paged_fp16_h12": False,
                    "sm70_sparse_target_sampling": True,
                    "compact_window": 32,
                }
            ),
        ]
        spec_options["num_speculative_tokens_per_batch_size"] = [[1, 8, 2]]
        monkeypatch.setenv("VLLM_SM70_NVLINK_HC", "0")
    args, context = hybrid_serving_args(
        profile, monkeypatch, tmp_path, "mtp", flags, spec_options
    )
    if case == "assigned":
        args.kernel_config.sm70_sparse_target_sampling = True
    if case in ("deferred_pool", "deferred_connector"):
        with pytest.raises(ValueError, match="a KV connector"):
            args.create_engine_config(usage_context=context)
        return
    config = args.create_engine_config(usage_context=context)
    if case == "nvlink" and not declared:
        # The MTP schedule and the final profile share the same topology.
        topology.assert_called_once()
    kernel = config.kernel_config
    enabled = case in ("nvlink", "assigned", "deferred")
    assert (
        config.speculative_config.num_speculative_tokens
        == spec_options["num_speculative_tokens"]
    )
    assert config.speculative_config.num_speculative_tokens_per_batch_size == (
        [(1, 8, 3)]
        if enabled
        else [(1, 8, 2)]
        if case == "explicit"
        else None
        if disabled
        else MTP_DSD
    )
    assert config.scheduler_config.async_scheduling is enabled
    assert config.speculative_config.gdn_deferred_commit_metadata is (
        case == "deferred"
    )
    # Flash-Next also takes HC sequence parallelism on PCIe.
    assert config.parallel_config.enable_hc_sp is (case != "explicit")
    assert kernel.sm70_hc_ll_async is enabled
    assert kernel.sm70_qsa_paged_fp16_h6 is enabled
    assert kernel.sm70_qsa_paged_fp16_h12 is (case != "explicit")
    # Compact MTP sampling is a profile default on every interconnect.
    assert kernel.sm70_sparse_target_sampling == (
        True if case in ("explicit", "assigned") else "device_top64"
    )
    assert envs.VLLM_SM70_NVLINK_HC is enabled
    audit = next(
        json.loads(call.args[1])
        for call in profile_log.call_args_list
        if call.args[0] == "ReVolta profile %s"
    )
    assert audit["values"]["VLLM_SM70_NVLINK_HC"]["source"] == (
        "profile"
        if enabled
        else "environment"
        if case == "explicit"
        else "upstream_default"
    )
    if case in ("nvlink", "explicit"):
        source = "profile" if enabled else "explicit"
        for name in (
            "enable_hc_sp",
            "sm70_hc_ll_async",
            "sm70_sparse_target_sampling",
        ):
            assert audit["config_values"][name]["source"] == source
        assert "sm70_qsa_paged_fp16_h12" not in audit["config_values"]
    assert kernel.compact_window == (32 if case == "explicit" else 64)
    if case in ("pcie", "denied"):
        assert audit["config_values"] == {
            "enable_hc_sp": {"value": True, "source": "profile"},
            "sm70_gdn_tuning": {
                "value": {
                    "tail_copy_tokens": [5, 20],
                    "mixed_qkv_verify_max_tokens": 16,
                    "mixed_qkv_verify_tail_copy_tokens": [20],
                    "wide_max_tokens": 64,
                },
                "source": "profile",
            },
            "sm70_ple_tuning": {
                "value": {
                    "ngram_max_tokens": 32,
                    "ngram_wide_max_tokens": 48,
                    "ngram_max_requests": 32,
                    "ngram_cpu_max_tokens": 16,
                },
                "source": "profile",
            },
            "sm70_qsa_paged_int8_h12": {"value": False, "source": "upstream_default"},
            "sm70_skinny_moe": {"value": True, "source": "upstream_default"},
            "sm70_sparse_target_sampling": {
                "value": "device_top64",
                "source": "profile",
            },
            "sm70_qsa_tuning": {
                "value": asdict(Sm70QsaTuningConfig()),
                "source": "profile",
            },
        }


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("mode", "method", "kv_dtype", "dcp", "override", "expected", "source"),
    [
        ("pex_p2p", "dflash", "auto", 2, None, True, "profile"),
        ("nvlink", "mtp", "int8_per_token_head", 2, None, True, "profile"),
        ("pex_p2p", "dflash", "int8", 2, False, False, "explicit"),
        ("nvlink", "mtp", "int8", 2, False, False, "explicit"),
        ("pex_p2p", "dflash", "float16", 2, None, False, "upstream_default"),
        ("nvlink", "mtp", "int8", 1, None, False, "upstream_default"),
    ],
)
def test_engineargs_int8_qsa_reader_profile(
    profile,
    monkeypatch,
    tmp_path,
    sm70_serving_resolution,
    mode,
    method,
    kv_dtype,
    dcp,
    override,
    expected,
    source,
):
    from vllm import revolta_profile
    from vllm.platforms import current_platform

    monkeypatch.setattr(revolta_profile, "frontend_interconnect_mode", lambda **_: mode)
    # A local TP4 group, independent of the GPUs the test host has.
    monkeypatch.setattr(revolta_profile, "local_tp4_device_ids", lambda _: (0, 1, 2, 3))
    monkeypatch.setattr(current_platform, "device_count", lambda: 4)
    monkeypatch.setattr(
        current_platform, "has_device_capability", lambda cap: cap == 70
    )
    monkeypatch.setattr(
        current_platform,
        "is_device_capability",
        lambda cap, device_id=0: cap in (70, (7, 0)),
    )
    audit = Mock(wraps=profile.profile_audit)
    monkeypatch.setattr(revolta_profile, "profile_audit", audit)
    name = "sm70_qsa_paged_int8_h12"
    flags = ["--decode-context-parallel-size", str(dcp), "--kv-cache-dtype", kv_dtype]
    if override is not None:
        flags += ["--kernel-config", json.dumps({name: override})]
    args, context = hybrid_serving_args(
        profile, monkeypatch, tmp_path, method, flags, {}
    )
    config = args.create_engine_config(usage_context=context)
    assert config.cache_config.cache_dtype == (
        "float16" if kv_dtype == "float16" else "int8"
    )
    assert config.kernel_config.sm70_qsa_paged_int8_h12 is expected
    values = audit.call_args.kwargs["config_values"]
    assert values[name] == {"value": expected, "source": source}
    # Flash-Next takes HC sequence parallelism on PCIe and NVLink alike.
    assert values["enable_hc_sp"] == {"value": True, "source": "profile"}


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("mode", "method", "kv_dtype", "dcp", "override", "expected"),
    [
        ("pex_p2p", "mtp", "int8", 1, None, True),
        ("pex_p2p", "dflash", "float16", 1, None, True),
        ("nvlink", "mtp", "float16", 1, None, True),
        ("pex_p2p", "mtp", "int8", 1, False, False),
        ("pex_p2p", "mtp", "int8", 2, None, False),
        ("nvlink", "mtp", "int8", 2, True, True),
    ],
)
def test_engineargs_h6_dcp1_reader_profile(
    profile,
    monkeypatch,
    tmp_path,
    sm70_serving_resolution,
    mode,
    method,
    kv_dtype,
    dcp,
    override,
    expected,
):
    from vllm import revolta_profile
    from vllm.platforms import current_platform

    monkeypatch.setattr(revolta_profile, "frontend_interconnect_mode", lambda **_: mode)
    monkeypatch.setattr(revolta_profile, "local_tp4_device_ids", lambda _: (0, 1, 2, 3))
    monkeypatch.setattr(current_platform, "device_count", lambda: 4)
    monkeypatch.setattr(
        current_platform, "has_device_capability", lambda cap: cap == 70
    )
    monkeypatch.setattr(
        current_platform,
        "is_device_capability",
        lambda cap, device_id=0: cap in (70, (7, 0)),
    )
    audit = Mock(wraps=profile.profile_audit)
    monkeypatch.setattr(revolta_profile, "profile_audit", audit)
    name = "sm70_qsa_paged_h6_dcp1"
    flags = ["--decode-context-parallel-size", str(dcp), "--kv-cache-dtype", kv_dtype]
    if override is not None:
        flags += ["--kernel-config", json.dumps({name: override})]
    args, context = hybrid_serving_args(
        profile, monkeypatch, tmp_path, method, flags, {}
    )
    config = args.create_engine_config(usage_context=context)
    # Flash-Next turns the H6 reader on with DCP1; an explicit value wins.
    assert config.kernel_config.sm70_qsa_paged_h6_dcp1 is expected
    if override is not None:
        assert name not in config.kernel_config._profile_values
    elif dcp == 1:
        values = audit.call_args.kwargs["config_values"]
        assert values[name] == {"value": True, "source": "profile"}


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("max_requests", "verifier", "draft"),
    [
        (None, [5, 10, 15, 20, 25, 30, 35, 40, 60, 80], 16),
        (8, [5, 10, 15, 20, 25, 30, 35, 40], 8),
        (32, [5, 10, 15, 20, 25, 30, 35, 40, 60, 80, 160], 32),
    ],
)
def test_split_mtp_graphs_follow_the_request_cap(
    profile,
    monkeypatch,
    tmp_path,
    sm70_serving_resolution,
    max_requests,
    verifier,
    draft,
):
    # VllmConfig sizes the split verifier graphs from the cap and the drafter
    # graphs follow them. The CPU fixture skips the final budget trimming.
    from vllm import revolta_profile
    from vllm.v1.worker.gpu.cudagraph_utils import (
        _split_sm70_mtp_manager_capture_sizes,
    )

    monkeypatch.setattr(
        revolta_profile, "frontend_interconnect_mode", lambda **_: "pex_p2p"
    )
    flags = ["--max-num-seqs", "32"]
    if max_requests is not None:
        kernel = {"sm70_mtp_graph_max_requests": max_requests}
        flags += ["--kernel-config", json.dumps(kernel)]
    args, context = hybrid_serving_args(
        profile, monkeypatch, tmp_path, "mtp", flags, {}
    )
    monkeypatch.setenv("VLLM_SM70_MTP_SPLIT_DRAFT_CUDAGRAPHS", "1")
    config = args.create_engine_config(usage_context=context)
    compilation = config.compilation_config
    assert compilation.cudagraph_capture_sizes == verifier
    assert compilation.max_cudagraph_capture_size == verifier[-1]
    assert _split_sm70_mtp_manager_capture_sizes(config, 1)[-1] == draft


@pytest.mark.parametrize(
    ("quantization", "enabled", "explicit", "backend", "expected"),
    [
        ("modelopt_fp4", True, None, "auto", {"value": False, "source": "profile"}),
        ("modelopt_fp4", True, True, "auto", {"value": True, "source": "explicit"}),
        (
            "modelopt_fp4",
            False,
            None,
            "auto",
            {"value": True, "source": "upstream_default"},
        ),
        ("awq", True, None, "auto", {"value": True, "source": "upstream_default"}),
        # Selecting the skinny backend by name must not be undone by the profile.
        (
            "modelopt_fp4",
            True,
            None,
            "sm70_skinny",
            {"value": True, "source": "upstream_default"},
        ),
    ],
)
def test_nvfp4_profile_keeps_turbomind_experts(
    profile, quantization, enabled, explicit, backend, expected
):
    from vllm.config.kernel import KernelConfig

    config = SimpleNamespace(
        kernel_config=KernelConfig(sm70_skinny_moe=explicit, moe_backend=backend),
        model_config=model(quantization),
        speculative_config=None,
    )
    assert profile.apply_revolta_skinny_moe_profile(config, enabled=enabled) == expected
    # Only False turns the skinny kernels off; unset keeps the upstream default.
    assert (config.kernel_config.sm70_skinny_moe is not False) is expected["value"]


def test_audit_logs_disabled_profile(profile):
    assert not apply_profile(profile, model(), 2, is_sm70=True)
    audit = json.loads(profile.profile_audit(enabled=False))
    assert not audit["enabled"]
    assert all(row["source"] == "upstream_default" for row in audit["values"].values())


GRAPH_RESERVE = "VLLM_V2_CUDAGRAPH_MEM_MIB"
TAIL_GRAPHS = "VLLM_SM70_DFLASH2_TAIL_CUDAGRAPHS"


@pytest.mark.parametrize(
    ("quantization", "method", "expected"),
    [
        ("awq", None, "700"),
        ("awq", "mtp", "700"),
        ("awq", "dflash", "1200"),
        ("modelopt_fp4", "mtp", "700"),
        ("modelopt_fp4", "dflash", "1200"),
    ],
)
def test_graph_reserve_follows_the_speculative_method(
    profile, quantization, method, expected
):
    assert apply_profile(
        profile, model(quantization), 4, is_sm70=True, speculative_method=method
    )
    assert os.environ[GRAPH_RESERVE] == expected
    row = json.loads(profile.profile_audit(enabled=True))["values"][GRAPH_RESERVE]
    assert row == {"value": expected, "source": "profile"}


@pytest.mark.parametrize(
    ("quantization", "method", "kv", "expected"),
    [
        ("awq", "dflash", None, "1200"),
        ("awq", "dflash", "auto", "1200"),
        ("awq", "dflash", "fp8_e4m3", "1200"),
        ("awq", "dflash", "fp8_per_token_head", "1000"),
        ("awq", "dflash", "int8", "1000"),
        ("awq", "mtp", "fp8_per_token_head", "600"),
        ("awq", "mtp", "int8", "600"),
        ("awq", "mtp", "fp8_e4m3", "700"),
        ("awq", None, "fp8_per_token_head", "700"),
        ("modelopt_fp4", "mtp", "fp8_per_token_head", "600"),
        ("modelopt_fp4", "mtp", "auto", "700"),
        ("modelopt_fp4", "dflash", "fp8_per_token_head", "1024"),
        ("modelopt_fp4", "dflash", "int8", "1024"),
        ("modelopt_fp4", "dflash", "fp8_e4m3", "1200"),
    ],
)
def test_graph_reserve_follows_the_kv_dtype(
    profile, quantization, method, kv, expected
):
    assert apply_profile(
        profile,
        model(quantization),
        4,
        is_sm70=True,
        speculative_method=method,
        kv_cache_dtype=kv,
    )
    assert os.environ[GRAPH_RESERVE] == expected


@pytest.mark.parametrize(
    ("method", "kv", "reserve", "tail"),
    [
        ("dflash", None, "1200", "0"),
        ("dflash", "float16", "1200", "0"),
        ("dflash", "int8", "1024", "0"),
        ("mtp", "int8", None, None),
        (None, None, None, None),
    ],
)
def test_fp8_dflash_takes_the_nvfp4_graph_defaults(profile, method, kv, reserve, tail):
    assert apply_profile(
        profile,
        model("fp8"),
        4,
        is_sm70=True,
        speculative_method=method,
        kv_cache_dtype=kv,
    )
    assert os.environ.get(GRAPH_RESERVE) == reserve
    assert os.environ.get(TAIL_GRAPHS) == tail


@pytest.mark.parametrize(
    ("kv", "schedule", "k", "tp", "mode", "expected"),
    [
        # Measured 0.48 GiB per rank (FP8 + MTP3 with a schedule, INT8 cache,
        # TP4, custom all-reduce): the NVFP4 MTP tiers, by schedule and draft
        # count as for NVFP4.
        ("int8", None, 3, 4, "pex_p2p", "600"),
        ("fp8_per_token_head", None, 3, 4, "pex_p2p", "600"),
        ("int8", [(1, 3, 4), (4, 8, 3)], 4, 4, "pex_p2p", "705"),
        ("int8", [(1, 8, 5)], 5, 4, "nvlink", "800"),
        # NCCL (no_p2p) took 0.84 GiB, above every tier; scalar KV is not
        # measured: the profiled peak, as before.
        ("int8", [(1, 3, 4), (4, 8, 3)], 4, 4, "no_p2p", None),
        ("float16", None, 3, 4, "pex_p2p", None),
        ("float16", None, 3, 2, "pex_p2p", None),
    ],
)
def test_qwen4_35b_fp8_mtp_takes_the_nvfp4_graph_tiers(
    profile, kv, schedule, k, tp, mode, expected
):
    assert apply_profile(
        profile,
        _qwen4_35b("fp8"),
        tp,
        is_sm70=True,
        speculative_method="mtp",
        kv_cache_dtype=kv,
        num_speculative_tokens_per_batch_size=schedule,
        num_speculative_tokens=k,
        interconnect_mode=mode,
    )
    assert os.environ.get(GRAPH_RESERVE) == expected


def test_resolved_kv_dtype_refines_the_reserve(profile):
    # EngineArgs and the first VllmConfig call run before the KV dtype is
    # resolved; the second VllmConfig call lowers only the profile value.
    assert apply_profile(profile, model(), 4, is_sm70=True, speculative_method="dflash")
    assert os.environ[GRAPH_RESERVE] == "1200"
    assert apply_profile(
        profile,
        model(),
        4,
        is_sm70=True,
        speculative_method="dflash",
        kv_cache_dtype="fp8_per_token_head",
    )
    assert os.environ[GRAPH_RESERVE] == "1000"
    assert os.environ[TAIL_GRAPHS] == "0"


def test_explicit_reserve_wins_over_the_kv_tier(profile, monkeypatch):
    monkeypatch.setenv(GRAPH_RESERVE, "1300")
    assert apply_profile(
        profile,
        model(),
        4,
        is_sm70=True,
        speculative_method="dflash",
        kv_cache_dtype="int8",
    )
    assert os.environ[GRAPH_RESERVE] == "1300"


@pytest.mark.parametrize("override", [None, "620"])
def test_mtp_dynamic_schedule_refines_the_planar_kv_reserve(
    profile, monkeypatch, override
):
    if override is not None:
        monkeypatch.setenv(GRAPH_RESERVE, override)
    target = model()
    assert apply_profile(
        profile,
        target,
        4,
        is_sm70=True,
        speculative_method="mtp",
        kv_cache_dtype="fp8_per_token_head",
    )
    assert os.environ[GRAPH_RESERVE] == (override or "600")
    assert apply_profile(
        profile,
        target,
        4,
        is_sm70=True,
        speculative_method="mtp",
        kv_cache_dtype="fp8_per_token_head",
        num_speculative_tokens_per_batch_size=[(1, 3, 4), (4, 8, 3)],
    )
    assert os.environ[GRAPH_RESERVE] == (override or "705")


@pytest.mark.parametrize(
    ("quantization", "num_drafts", "schedule", "expected"),
    [
        ("awq", 4, [(1, 3, 4), (4, 8, 3)], "705"),
        ("awq", 5, [(1, 3, 5), (4, 8, 4)], "800"),
        # The verify graphs reach the global draft count whatever the
        # schedule lists, so a K5 model with a K4 schedule still needs 800.
        ("awq", 5, [(1, 8, 4)], "800"),
        # A schedule wider than global K is clipped before capture.
        ("awq", 4, [(1, 8, 5)], "705"),
        ("modelopt_fp4", 4, [(1, 3, 4), (4, 8, 3)], "705"),
        ("modelopt_fp4", 5, [(1, 3, 5), (4, 8, 4)], "800"),
    ],
)
def test_mtp_dynamic_schedule_widens_the_reserve_at_five_drafts(
    profile, quantization, num_drafts, schedule, expected
):
    # NVFP4 + MTP5 planar DSD measured 0.73 GiB per rank on TP4.
    assert apply_profile(
        profile,
        model(quantization),
        4,
        is_sm70=True,
        speculative_method="mtp",
        kv_cache_dtype="fp8_per_token_head",
        num_speculative_tokens_per_batch_size=schedule,
        num_speculative_tokens=num_drafts,
    )
    assert os.environ[GRAPH_RESERVE] == expected


def test_wide_mtp_schedule_keeps_the_explicit_reserve(profile, monkeypatch):
    monkeypatch.setenv(GRAPH_RESERVE, "750")
    assert apply_profile(
        profile,
        model(),
        4,
        is_sm70=True,
        speculative_method="mtp",
        kv_cache_dtype="fp8_per_token_head",
        num_speculative_tokens_per_batch_size=[(1, 3, 5), (4, 8, 4)],
        num_speculative_tokens=5,
    )
    assert os.environ[GRAPH_RESERVE] == "750"


@pytest.mark.parametrize(
    ("quantization", "latency_ms", "expected"),
    [
        ("awq", 0, "1000"),
        ("awq", 250, "1150"),
        ("awq", 500, "1150"),
        # The target adds prefill-width graphs only to the AWQ DFlash planar
        # pool we measured (1094/1094/1074/1094 MiB); every other tier is
        # unchanged until measured.
        ("modelopt_fp4", 0, "1024"),
        ("modelopt_fp4", 250, "1024"),
    ],
)
def test_graph_reserve_follows_the_mixed_prefill_latency_target(
    profile, quantization, latency_ms, expected
):
    assert apply_profile(
        profile,
        model(quantization),
        4,
        is_sm70=True,
        speculative_method="dflash",
        kv_cache_dtype="fp8_per_token_head",
        mixed_prefill_step_latency_ms=latency_ms,
    )
    assert os.environ[GRAPH_RESERVE] == expected


def test_mixed_prefill_target_only_applies_to_planar_dflash(profile):
    # Non-planar AWQ DFlash keeps 1200 (measured pool about 1.13 GiB), and
    # MTP's planar tier ignores the target.
    assert apply_profile(
        profile,
        model(),
        4,
        is_sm70=True,
        speculative_method="dflash",
        kv_cache_dtype="fp8_e4m3",
        mixed_prefill_step_latency_ms=250,
    )
    assert os.environ[GRAPH_RESERVE] == "1200"
    os.environ.pop(GRAPH_RESERVE)
    assert apply_profile(
        profile,
        model(),
        4,
        is_sm70=True,
        speculative_method="mtp",
        kv_cache_dtype="int8",
        mixed_prefill_step_latency_ms=250,
    )
    assert os.environ[GRAPH_RESERVE] == "600"


def test_mixed_prefill_target_refines_the_awq_dflash_planar_reserve(profile):
    # EngineArgs and the first VllmConfig call run before the scheduler target
    # is passed; the second VllmConfig call raises only the profile value.
    assert apply_profile(
        profile,
        model(),
        4,
        is_sm70=True,
        speculative_method="dflash",
        kv_cache_dtype="int8",
    )
    assert os.environ[GRAPH_RESERVE] == "1000"
    assert apply_profile(
        profile,
        model(),
        4,
        is_sm70=True,
        speculative_method="dflash",
        kv_cache_dtype="int8",
        mixed_prefill_step_latency_ms=250,
    )
    assert os.environ[GRAPH_RESERVE] == "1150"
    row = json.loads(profile.profile_audit(enabled=True))["values"][GRAPH_RESERVE]
    assert row == {"value": "1150", "source": "profile"}


def test_dflash_leaves_every_other_default_alone(profile):
    assert apply_profile(profile, model(), 4, is_sm70=True, speculative_method="dflash")
    dflash = dict(os.environ)
    assert dflash[SHARED_EXPERT_OVERLAP] == "1"
    os.environ.clear()
    assert apply_profile(profile, model(), 4, is_sm70=True, speculative_method="mtp")
    assert os.environ[SHARED_EXPERT_OVERLAP] == "0"
    changed = {
        k
        for k in set(dflash) | set(os.environ)
        if k not in ("PYTEST_CURRENT_TEST", "VLLM_REVOLTA_PROFILE_PROVENANCE")
        and dflash.get(k) != os.environ.get(k)
    }
    assert changed == {GRAPH_RESERVE, TAIL_GRAPHS, SHARED_EXPERT_OVERLAP}


def test_later_call_refines_only_the_profile_value(profile, monkeypatch):
    # EngineArgs without the method, then VllmConfig with the resolved one.
    assert apply_profile(profile, model(), 4, is_sm70=True)
    assert os.environ[GRAPH_RESERVE] == "700"
    assert os.environ[SHARED_EXPERT_OVERLAP] == "0"
    assert apply_profile(profile, model(), 4, is_sm70=True, speculative_method="dflash")
    assert os.environ[GRAPH_RESERVE] == "1200"
    assert os.environ[SHARED_EXPERT_OVERLAP] == "1"
    row = json.loads(profile.profile_audit(enabled=True))["values"][GRAPH_RESERVE]
    assert row == {"value": "1200", "source": "profile"}


@pytest.mark.parametrize(
    ("allowed", "override"), [(False, None), (True, "0"), (False, "1")]
)
def test_awq_dflash_shared_expert_overlap_gate(profile, monkeypatch, allowed, override):
    if override is not None:
        monkeypatch.setenv(SHARED_EXPERT_OVERLAP, override)
    assert apply_profile(
        profile,
        model(),
        4,
        is_sm70=True,
        speculative_method="dflash",
        allow_shared_expert_overlap=allowed,
    )
    row = json.loads(profile.profile_audit(enabled=True))["values"][
        SHARED_EXPERT_OVERLAP
    ]
    assert row == {
        "value": override or "0",
        "source": "environment" if override is not None else "profile",
    }


def test_explicit_graph_reserve_wins_over_dflash(profile, monkeypatch):
    monkeypatch.setenv(GRAPH_RESERVE, "900")
    assert apply_profile(profile, model(), 4, is_sm70=True, speculative_method="dflash")
    assert os.environ[GRAPH_RESERVE] == "900"
    row = json.loads(profile.profile_audit(enabled=True))["values"][GRAPH_RESERVE]
    assert row == {"value": "900", "source": "environment"}


@pytest.mark.parametrize(
    ("quantization", "method", "expected"),
    [
        ("awq", None, None),
        ("awq", "mtp", None),
        ("awq", "dflash", "0"),
        ("modelopt_fp4", "mtp", None),
        ("modelopt_fp4", "dflash", "0"),
    ],
)
def test_tail_graphs_are_off_only_for_dflash(profile, quantization, method, expected):
    assert apply_profile(
        profile, model(quantization), 4, is_sm70=True, speculative_method=method
    )
    assert os.environ.get(TAIL_GRAPHS) == expected


def test_explicit_tail_graphs_win_over_dflash(profile, monkeypatch):
    monkeypatch.setenv(TAIL_GRAPHS, "1")
    assert apply_profile(profile, model(), 4, is_sm70=True, speculative_method="dflash")
    assert os.environ[TAIL_GRAPHS] == "1"


def test_engineargs_profile_receives_the_speculative_method(profile, monkeypatch):
    seen = []

    env_defaults = qwen38_flash_next().env_defaults

    def apply(*args, **kwargs):
        seen.append(kwargs["speculative_method"])
        return env_defaults(*args, **kwargs)

    run_engineargs_early_policy(profile, monkeypatch, apply)
    assert seen == ["mtp"]
    assert os.environ[GRAPH_RESERVE] == "700"


def test_vllmconfig_profile_receives_the_speculative_method(profile, monkeypatch):
    from vllm.revolta_profiles import RevoltaProfileContext

    calls: list[dict[str, Any]] = []
    cls = qwen38_flash_next()

    def record(*args, **kwargs):
        calls.append(kwargs)
        return {}

    monkeypatch.setattr(cls, "env_defaults", record)
    schedule = [(1, 8, 3)]
    config = SimpleNamespace(
        model_config=model(),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=4, enable_expert_parallel=False, enable_dbo=False
        ),
        speculative_config=SimpleNamespace(
            method="mtp",
            num_speculative_tokens_per_batch_size=schedule,
            num_speculative_tokens=4,
        ),
        cache_config=SimpleNamespace(cache_dtype="int8"),
        scheduler_config=SimpleNamespace(mixed_prefill_step_latency_ms=5.0),
    )
    ctx = RevoltaProfileContext(
        is_sm70=True,
        admitted=True,
        interconnect_mode="pex_p2p",
        serving=True,
        tensor_parallel_size=4,
    )
    cls.refine_config(config, ctx)
    cls.refine_resolved_config(config, ctx)
    first, refine = calls
    assert first["speculative_method"] == refine["speculative_method"] == "mtp"
    assert refine["kv_cache_dtype"] == "int8"
    assert refine["num_speculative_tokens_per_batch_size"] == schedule
    assert refine["num_speculative_tokens"] == 4
    assert refine["mixed_prefill_step_latency_ms"] == 5.0
    assert "kv_cache_dtype" not in first
    assert "mixed_prefill_step_latency_ms" not in first


def admit_mock_model(monkeypatch, architecture):
    """Admit a mock architecture as Flash-Next on a simulated SM70 TP4 host."""
    from vllm import revolta_profiles
    from vllm.revolta_profiles import RevoltaProfileContext

    monkeypatch.setitem(
        revolta_profiles.REVOLTA_MODEL_PROFILES, architecture, qwen38_flash_next()
    )
    monkeypatch.setattr(
        revolta_profiles,
        "revolta_profile_context",
        lambda *a, **k: RevoltaProfileContext(
            is_sm70=True,
            admitted=True,
            interconnect_mode="pex_p2p",
            serving=False,
            tensor_parallel_size=4,
        ),
    )


def test_speculative_draft_keeps_target_graph_reserve(profile, monkeypatch, tmp_path):
    from transformers import Qwen3Config

    from vllm import revolta_profile
    from vllm.config import CacheConfig, ModelConfig, VllmConfig, replace

    env_defaults = qwen38_flash_next().env_defaults

    def apply(_model, _tp, **kwargs):
        return env_defaults(
            model(),
            4,
            speculative_method="mtp",
            kv_cache_dtype=kwargs.get("kv_cache_dtype"),
        )

    monkeypatch.setattr(qwen38_flash_next(), "env_defaults", apply)
    monkeypatch.setattr(
        revolta_profile, "_apply_profile_defaults", profile._apply_profile_defaults
    )
    admit_mock_model(monkeypatch, "Qwen3ForCausalLM")
    apply_kernel = Mock(wraps=revolta_profile.apply_revolta_kernel_profile)
    monkeypatch.setattr(revolta_profile, "apply_revolta_kernel_profile", apply_kernel)
    Qwen3Config(architectures=["Qwen3ForCausalLM"]).save_pretrained(tmp_path)
    target = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path), dtype="float16", skip_tokenizer_init=True
        ),
        cache_config=CacheConfig(cache_dtype="int8"),
    )
    assert os.environ[GRAPH_RESERVE] == "600"

    draft = replace(
        target,
        is_speculative_draft=True,
        cache_config=replace(target.cache_config, cache_dtype="float16"),
    )
    assert draft.cache_config.cache_dtype == "float16"
    assert os.environ[GRAPH_RESERVE] == "600"
    apply_kernel.assert_called_once()


def test_qwen4_35b_admits_tp2_with_the_tp4_defaults(profile):
    config = _qwen4_35b()
    for method in (None, "mtp", "dflash"):
        tp4 = Qwen4_35BA3BProfile.env_defaults(config, 4, speculative_method=method)
        tp2 = Qwen4_35BA3BProfile.env_defaults(config, 2, speculative_method=method)
        assert tp2 == tp4
    # Only the graph reserve of NVFP4 + MTP differs, with a planar cache or
    # the FP16 cache.
    nvfp4 = _qwen4_35b("modelopt_fp4")
    for kv in ("int8", "float16"):
        tp4, tp2 = (
            Qwen4_35BA3BProfile.env_defaults(
                nvfp4,
                tp,
                speculative_method="mtp",
                kv_cache_dtype=kv,
                num_speculative_tokens_per_batch_size=[(1, 1, 3), (2, 4, 2)],
                num_speculative_tokens=3,
            )
            for tp in (4, 2)
        )
        if kv == "int8":
            assert tp4[GRAPH_RESERVE] == "705" and tp2[GRAPH_RESERVE] == "1500"
            tp2[GRAPH_RESERVE] = tp4[GRAPH_RESERVE]
        else:
            assert tp4[GRAPH_RESERVE] == "700" and tp2[GRAPH_RESERVE] == "1200"
            tp2[GRAPH_RESERVE] = tp4[GRAPH_RESERVE]
        assert tp2 == tp4
    assert Qwen4_35BA3BProfile.admits_parallel(2, 1)
    assert Qwen4_35BA3BProfile.admits_parallel(4, 1)
    assert apply_profile(profile, config, 2, is_sm70=True)
    assert os.environ


@pytest.mark.parametrize("mode", ["pex_p2p", "nvlink", "no_p2p"])
@pytest.mark.parametrize(
    ("quantization", "tp", "size", "reserve"),
    [
        ("modelopt_fp4", 2, 16, 450),
        ("modelopt_fp4", 2, 17, 1500),
        ("modelopt_fp4", 2, None, 1500),
        ("fp8", 2, 16, 600),
        ("fp8", 2, 17, 1200),
        ("fp8", 2, None, 1200),
        ("modelopt_fp4", 1, 16, 400),
        ("modelopt_fp4", 1, None, 3000),
    ],
)
def test_qwen4_35b_tp1_tp2_graph_reserve_follows_the_largest_capture(
    profile, quantization, tp, size, reserve, mode
):
    # Tiers by the largest capture size; a larger size, or one not known
    # yet, takes the next larger tier.
    defaults = Qwen4_35BA3BProfile.env_defaults(
        _qwen4_35b(quantization),
        tp,
        interconnect_mode=mode,
        speculative_method="mtp",
        kv_cache_dtype="int8",
        num_speculative_tokens_per_batch_size=[(1, 1, 3), (2, 4, 2)],
        num_speculative_tokens=3,
        max_cudagraph_capture_size=size,
    )
    assert defaults[GRAPH_RESERVE] == str(reserve)


@pytest.mark.parametrize(
    ("size", "reserve"),
    [
        (16, 450),
        (17, 850),
        (32, 850),
        (33, 1200),
        (64, 1200),
        (None, 1200),
    ],
)
def test_qwen4_35b_tp2_fp16_kv_graph_reserve_follows_the_largest_capture(size, reserve):
    # The FP16 cache takes no planar-cache defaults but still has its own
    # three tiers on TP2, by the largest capture size.
    defaults = Qwen4_35BA3BProfile.env_defaults(
        _qwen4_35b("modelopt_fp4"),
        2,
        speculative_method="mtp",
        kv_cache_dtype="float16",
        max_cudagraph_capture_size=size,
    )
    assert defaults[GRAPH_RESERVE] == str(reserve)


@pytest.mark.parametrize(
    ("quantization", "tp", "method"),
    [
        # Only NVFP4 + MTP on TP2 takes the FP16 tiers.
        ("modelopt_fp4", 1, "mtp"),
        ("modelopt_fp4", 4, "mtp"),
        ("modelopt_fp4", 2, "dflash"),
        ("fp8", 2, "mtp"),
    ],
)
def test_qwen4_35b_fp16_kv_graph_tiers_stay_on_tp2_nvfp4_mtp(quantization, tp, method):
    defaults = Qwen4_35BA3BProfile.env_defaults(
        _qwen4_35b(quantization),
        tp,
        speculative_method=method,
        kv_cache_dtype="float16",
        max_cudagraph_capture_size=32,
    )
    assert defaults.get(GRAPH_RESERVE) != "850"


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("explicit", "captures", "graphs", "nccl", "reserve", "quantization", "declared"),
    [
        (None, None, False, None, "1500", "modelopt_fp4", False),
        ("800", None, False, None, "800", "modelopt_fp4", False),
        # The 16 GB recipe: graphs of up to 16 tokens.
        (None, [4, 8, 16], False, None, "450", "modelopt_fp4", False),
        ("200", [4, 8, 16], False, None, "200", "modelopt_fp4", False),
        # Default capture sizes, resolved after the KV dtype by the SM70
        # split MTP sizer: four requests with MTP3 capture up to 16 tokens.
        (None, None, True, None, "450", "modelopt_fp4", False),
        (None, None, True, "flag", "450", "modelopt_fp4", False),
        # VLLM_SM70_INTERCONNECT=nccl alone: the frontend still resolves
        # pex_p2p on TP2 while the workers run NCCL.
        (None, None, True, "env", "450", "modelopt_fp4", False),
        ("800", None, True, "flag", "800", "modelopt_fp4", False),
        # The FP8 checkpoint takes its own tiers.
        (None, None, True, None, "600", "fp8", False),
        # A declared NVLink mesh is a TP4 profile: TP2 keeps its defaults.
        (None, None, False, None, "1500", "modelopt_fp4", True),
    ],
)
def test_qwen4_35b_tp2_graph_reserve_through_the_engine_config(
    profile,
    monkeypatch,
    tmp_path,
    explicit,
    captures,
    graphs,
    nccl,
    reserve,
    quantization,
    declared,
):
    # Both profile calls (EngineArgs, then VllmConfig with the resolved KV
    # dtype and speculative method) leave the TP2 reserve in the environment;
    # the largest capture size, configured or resolved, selects the tier,
    # and an explicit value still wins.
    from vllm.platforms import current_platform

    # A V100 pair with the custom all-reduce, or NCCL with it turned off.
    monkeypatch.setattr(current_platform, "use_custom_allreduce", lambda: True)
    monkeypatch.setattr(current_platform, "device_count", lambda: 2)
    if graphs:
        # The SM70 compile graph path, with the GPU checks stubbed.
        monkeypatch.setattr(current_platform, "check_and_update_config", lambda _: None)
        monkeypatch.setattr(
            current_platform,
            "is_device_capability",
            lambda capability, device_id=0: capability == (7, 0),
        )
    if nccl == "env":
        monkeypatch.setenv("VLLM_SM70_INTERCONNECT", "nccl")
    if explicit is not None:
        monkeypatch.setenv(GRAPH_RESERVE, explicit)
    if declared:
        monkeypatch.setenv("VLLM_SM70_INTERCONNECT", "nvlink")
    args, context = hybrid_serving_args(
        profile,
        monkeypatch,
        tmp_path,
        "mtp",
        ["--tensor-parallel-size", "2", "--kv-cache-dtype", "int8"]
        + (
            [
                "--max-num-seqs",
                "4",
                "--compilation-config",
                json.dumps({"cudagraph_capture_sizes": captures}),
            ]
            if captures
            else []
        )
        + (
            ["--max-num-seqs", "4", "--max-num-batched-tokens", "1024"]
            if graphs
            else []
        )
        + (["--disable-custom-all-reduce"] if nccl == "flag" else [])
        # The NVLink MTP schedule needs prefix caching and four or five drafts.
        + (["--enable-prefix-caching"] if declared else []),
        {"num_speculative_tokens": 4 if declared else 3},
        serving=False,
    )
    target = args.create_model_config()
    target.model_arch_config.architectures = ["Qwen4MoeForConditionalGeneration"]
    target.quantization = quantization
    target.hf_config.quantization_config = (
        {"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16}
        if quantization == "modelopt_fp4"
        else {"quant_method": "fp8", "activation_scheme": "dynamic"}
    )
    target.hf_text_config.update(dict(Qwen4_35BA3BProfile.GDN_SHAPE))
    config = args.create_engine_config(usage_context=context)
    assert config.parallel_config.tensor_parallel_size == 2
    assert config.cache_config.cache_dtype == "int8"
    assert config.speculative_config.method == "mtp"
    if graphs:
        assert config.compilation_config.cudagraph_capture_sizes == [4, 8, 12, 16]
    assert os.environ[GRAPH_RESERVE] == reserve
    if declared:
        assert config.parallel_config.enable_hc_sp is False
        assert "VLLM_SM70_NVLINK_HC" not in os.environ
        assert config.speculative_config.num_speculative_tokens_per_batch_size != (
            qwen_qsa.NVLINK_MTP_SCHEDULE
        )


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("tp", "topology", "drafts", "kernel_config", "extra", "prefill", "fixed_order"),
    [
        # NVFP4 MTP3 on four PCIe GPUs: graphs for steps with prefill rows.
        (4, "pex_p2p", 3, None, [], True, False),
        # An explicit value wins; the sizes follow it.
        (4, "pex_p2p", 3, {"sm70_hc_down_fixed_order": True}, [], False, True),
        # An explicit capture cap builds its own list.
        (4, "pex_p2p", 3, None, ["--max-cudagraph-capture-size", "32"], False, False),
        # Eager mode has no graphs: the kernel switch stays on.
        (4, "pex_p2p", 3, None, ["--enforce-eager"], False, True),
        (4, "pex_p2p", 3, None, ["--compilation-config", '{"mode": 0}'], False, True),
        # More requests than the graph request cap, or a FULL mixed mode, keep
        # the old sizes; the kernel switch then stays on by default.
        (4, "pex_p2p", 3, None, ["--max-num-seqs", "32"], False, True),
        (
            4,
            "pex_p2p",
            3,
            None,
            ["--compilation-config", '{"cudagraph_mode": "FULL"}'],
            False,
            True,
        ),
        # The frontend could not place the GPUs: the old behavior.
        (4, None, 3, None, [], False, True),
        # Other forms keep the fixed-order kernel and, when it is turned off
        # by hand, their own capture sizes.
        (4, "no_p2p", 3, None, [], False, True),
        (4, "nvlink", 3, {"sm70_hc_down_fixed_order": False}, [], False, False),
        (4, "pex_p2p", 4, None, [], False, True),
        (2, None, 3, None, [], False, True),
    ],
)
def test_qwen4_35b_mtp_prefill_graph_sizes_through_the_engine_config(
    profile,
    monkeypatch,
    tmp_path,
    tp,
    topology,
    drafts,
    kernel_config,
    extra,
    prefill,
    fixed_order,
    sm70_serving_resolution,
):
    from copy import deepcopy

    from vllm.config.parallel import ParallelConfig
    from vllm.platforms import current_platform

    monkeypatch.setattr(ParallelConfig, "sm70_tp4_topology", topology)
    monkeypatch.setattr(current_platform, "use_custom_allreduce", lambda: True)
    monkeypatch.setattr(current_platform, "device_count", lambda: tp)
    # The SM70 compile graph path, with the GPU checks stubbed.
    monkeypatch.setattr(current_platform, "check_and_update_config", lambda _: None)
    monkeypatch.setattr(
        current_platform,
        "is_device_capability",
        lambda capability, device_id=0: capability == (7, 0),
    )
    args, context = hybrid_serving_args(
        profile,
        monkeypatch,
        tmp_path,
        "mtp",
        ["--tensor-parallel-size", str(tp), "--kv-cache-dtype", "int8"]
        + ["--max-num-batched-tokens", "8192"]
        + ([] if "--max-num-seqs" in extra else ["--max-num-seqs", "16"])
        + ["--enable-prefix-caching"]
        + (["--kernel-config", json.dumps(kernel_config)] if kernel_config else [])
        + extra,
        {
            "num_speculative_tokens": drafts,
            "num_speculative_tokens_per_batch_size": [[1, 1, 3], [2, 4, 2], [5, 16, 1]],
        },
        serving=False,
    )
    target = args.create_model_config()
    target.model_arch_config.architectures = ["Qwen4MoeForConditionalGeneration"]
    target.quantization = "modelopt_fp4"
    target.hf_config.quantization_config = {
        "quant_method": "modelopt",
        "quant_algo": "NVFP4",
        "group_size": 16,
    }
    target.hf_text_config.update(dict(Qwen4_35BA3BProfile.GDN_SHAPE))
    config = args.create_engine_config(usage_context=context)
    assert config.parallel_config.tensor_parallel_size == tp
    assert config.kernel_config.sm70_hc_down_fixed_order is fixed_order
    # With an explicit cap or mode the sizer may build the list later.
    sizes = config.compilation_config.cudagraph_capture_sizes or []
    assert bool(sizes) is not any(
        flag in extra for flag in ("--max-cudagraph-capture-size", "--enforce-eager")
    )
    wanted = {64, 96, 128, 160, 192, 256}
    assert (wanted <= set(sizes)) is prefill
    if prefill:
        # The decode sizes stay and the prefill sizes join them.
        assert {4, 8, 12, 16} <= set(sizes)
        assert sizes == sorted(set(sizes))
        # The worker rounds sizes to the verifier width: all of them stay.
        rounded = deepcopy(config.compilation_config)
        rounded.adjust_cudagraph_sizes_for_spec_decode(drafts + 1, tp)
        assert wanted <= set(rounded.cudagraph_capture_sizes)


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("options", "expected", "chunks"),
    [
        ({}, True, (7504, 7504)),
        (
            {"chunk_tokens": 7504, "chunk_tokens_full": 7504, "twin_pipeline": True},
            True,
            (7504, 7504),
        ),
        ({"weights": "fp8"}, False, (8192, 8192)),
        ({"dtype": "nvfp4"}, False, (8192, 8192)),
        ({"main_reserved_sms": 2}, False, (8192, 8192)),
        ({"fixed": 2**30}, False, (8192, 8192)),
        ({"dcp": 2}, False, (8192, 8192)),
        ({"topology": "nvlink"}, False, (8192, 8192)),
        ({"async": False}, False, (8192, 8192)),
        ({"twin_pipeline": False}, False, (8192, 8192)),
        ({"twin_pipeline": True}, True, (7504, 7504)),
        ({"chunk_tokens": 5360}, True, (5360, 8192)),
        ({"chunk_tokens_full": 8192}, True, (8192, 8192)),
        ({"sm_tiers": [40]}, False, (8192, 8192)),
        ({"cuda_graphs": True}, False, (8192, 8192)),
        ({"comm_backend": "nccl"}, False, (8192, 8192)),
        ({"pcie": False}, False, (8192, 8192)),
        ({"dtype": "float16"}, False, (8192, 8192)),
        ({"drafts": 4}, False, (8192, 8192)),
    ],
)
def test_qwen4_35b_pcie_twin_defaults(
    profile, monkeypatch, tmp_path, sm70_serving_resolution, options, expected, chunks
):
    from vllm.config.parallel import ParallelConfig
    from vllm.platforms import current_platform
    from vllm.v1.lane import prefill_lane_chunk_limits

    opts = options.copy()
    confirmed = opts.pop("pcie", True)
    topology = opts.pop("topology", "pex_p2p")
    monkeypatch.setattr(ParallelConfig, "_sm70_tp4_selection", (topology, confirmed))
    monkeypatch.setattr(current_platform, "use_custom_allreduce", lambda: True)
    monkeypatch.setattr(current_platform, "device_count", lambda: 4)
    monkeypatch.setattr(
        current_platform,
        "is_device_capability",
        lambda capability, device_id=0: capability == (7, 0),
    )
    dtype = opts.pop("dtype", "int8")
    drafts = opts.pop("drafts", 3)
    weights = opts.pop("weights", "modelopt_fp4")
    fixed = opts.pop("fixed", None)
    args, context = hybrid_serving_args(
        profile,
        monkeypatch,
        tmp_path,
        "mtp",
        [
            "--kv-cache-dtype",
            dtype,
            "--max-num-seqs",
            "8",
            "--max-num-batched-tokens",
            "8192",
            "--enable-prefix-caching",
            "--decode-context-parallel-size",
            str(opts.pop("dcp", 1)),
            "--async-scheduling"
            if opts.pop("async", True)
            else "--no-async-scheduling",
        ]
        + (["--kv-cache-memory-bytes", str(fixed)] if fixed else [])
        + (["--prefill-lane-config", json.dumps(opts)] if opts else []),
        {
            "num_speculative_tokens": drafts,
            "num_speculative_tokens_per_batch_size": [[1, 1, 3], [2, 4, 2], [5, 8, 1]],
        },
    )
    target = args.create_model_config()
    target.model_arch_config.architectures = ["Qwen4MoeForConditionalGeneration"]
    target.quantization = weights
    target.hf_config.quantization_config = (
        {"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16}
        if weights == "modelopt_fp4"
        else {"quant_method": "fp8", "activation_scheme": "dynamic"}
    )
    target.hf_text_config.update(dict(Qwen4_35BA3BProfile.GDN_SHAPE))
    cfg = args.create_engine_config(usage_context=context)
    lane = cfg.prefill_lane_config
    assert lane.enabled
    assert lane.twin_pipeline is expected
    assert prefill_lane_chunk_limits(cfg) == chunks
    assert (lane.main_step_tokens, lane.min_prompt_tokens) == (1200, 2144)
    assert lane.given_limits() == {
        k: v for k, v in opts.items() if k.startswith("chunk_tokens")
    }


def test_qwen4_35b_admits_tp1_with_the_tp4_defaults():
    nvfp4 = _qwen4_35b("modelopt_fp4")
    assert Qwen4_35BA3BProfile.admits_parallel(1, 1)
    for method in (None, "mtp", "dflash"):
        tp4 = Qwen4_35BA3BProfile.env_defaults(nvfp4, 4, speculative_method=method)
        tp1 = Qwen4_35BA3BProfile.env_defaults(nvfp4, 1, speculative_method=method)
        assert tp1 == tp4 | Qwen4_35BA3BProfile.TP1_MEMORY_DEFAULTS


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("lane_flags", "lane_on"),
    [
        ([], True),
        (["--prefill-lane-config", '{"enabled": false}'], False),
        (["--prefill-lane-config", '{"enabled": true}'], True),
    ],
)
def test_qwen4_35b_tp1_through_the_engine_config(
    profile, monkeypatch, tmp_path, lane_flags, lane_on
):
    # The documented one-GPU launch: NVFP4 + MTP3, INT8 KV, graphs of up to
    # 16 tokens. The profile admits it, reserves the TP1 graph tier and
    # enables the prefill lane unless explicitly disabled.
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "device_count", lambda: 1)
    args, context = hybrid_serving_args(
        profile,
        monkeypatch,
        tmp_path,
        "mtp",
        [
            "--tensor-parallel-size",
            "1",
            "--kv-cache-dtype",
            "int8",
            "--max-num-seqs",
            "4",
            "--max-num-batched-tokens",
            "1024",
            "--compilation-config",
            json.dumps({"cudagraph_capture_sizes": [4, 8, 16]}),
            *lane_flags,
        ],
        {"num_speculative_tokens": 3},
    )
    target = args.create_model_config()
    target.model_arch_config.architectures = ["Qwen4MoeForConditionalGeneration"]
    target.quantization = "modelopt_fp4"
    target.hf_config.quantization_config = {
        "quant_method": "modelopt",
        "quant_algo": "NVFP4",
        "group_size": 16,
    }
    target.hf_text_config.update(dict(Qwen4_35BA3BProfile.GDN_SHAPE))
    config = args.create_engine_config(usage_context=context)
    assert config.parallel_config.tensor_parallel_size == 1
    assert config.cache_config.cache_dtype == "int8"
    assert os.environ[GRAPH_RESERVE] == "400"
    assert os.environ["VLLM_SM70_QWEN38_GDN_NO_PACK"] == "1"
    assert config.prefill_lane_config.enabled is lane_on


@pytest.mark.parametrize("tp", [1, 2, 3, 8])
def test_qwen4_35b_tp2_needs_dcp1(profile, tp):
    assert not Qwen4_35BA3BProfile.admits_parallel(tp, 2)
    assert not apply_profile(profile, _qwen4_35b(), tp, is_sm70=True, dcp=2)
    assert set(os.environ) <= {"PYTEST_CURRENT_TEST"}


@pytest.mark.parametrize("which", ["qfn", "hy4"])
def test_other_models_still_admit_tp4_only(profile, which):
    cls = qwen38_flash_next() if which == "qfn" else model_profile(hy4_model())
    assert cls is not None and cls is not Qwen4_35BA3BProfile
    assert cls.admits_parallel(4, 1) and not cls.admits_parallel(2, 1)


@pytest.mark.parametrize(
    "profile_name,expected,tp,reserve,mode",
    [
        (*row, mode)
        for row in [
            ("flash_next", 20, 4, 64),
            ("qwen4", 1, 4, 64),
            ("qwen4", 1, 2, 192),
        ]
        for mode in ("pex_p2p", "no_p2p", "nvlink")
    ]
    # One GPU has no interconnect to tell apart.
    + [("qwen4", 1, 1, 192, "pex_p2p")],
)
def test_lane_main_coresident_sms(profile_name, expected, tp, reserve, mode):
    from vllm.revolta_profiles import RevoltaProfileContext
    from vllm.revolta_profiles.qwen38_flash_next import Qwen38FlashNextProfile

    profile = {"flash_next": Qwen38FlashNextProfile, "qwen4": Qwen4_35BA3BProfile}
    ctx = RevoltaProfileContext(
        is_sm70=True,
        admitted=True,
        interconnect_mode=mode,
        serving=True,
        tensor_parallel_size=tp,
    )
    lane = {
        "enabled": True,
        "main_coresident_sms": expected,
        "chunk_tokens": 8192,
        "multimodal": True,
        "post_kv_reserve_mib": reserve,
        # One state block (1632 / 1072 tokens) beside 16 decodes with 7 drafts,
        # and the two blocks the main path reads in two such steps.
        "main_step_tokens": 1760 if profile_name == "flash_next" else 1200,
        "min_prompt_tokens": 3264 if profile_name == "flash_next" else 2144,
    }
    if profile_name == "flash_next":
        lane["twin_pipeline"] = True
        lane["compact_buffers"] = mode == "pex_p2p"
        lane["hc_sp_min_tokens"] = 1632
    if profile_name == "qwen4":
        lane["peer_copy_staging_mib"] = 32
        # Graphs remove kernel launches, which the lane waits on over NVLink.
        lane["cuda_graphs"] = mode == "nvlink"
    assert profile[profile_name].prefill_lane_defaults(ctx) == lane


@pytest.mark.parametrize(
    "policy,switch,fail,confirmed",
    [
        ("auto", "auto", False, True),
        ("auto", "auto", True, False),
        ("pex", "auto", False, False),
        ("auto", "1", False, False),
    ],
)
def test_lane_pcie_requires_a_successful_probe(
    monkeypatch, policy, switch, fail, confirmed
):
    from vllm import revolta_profile as profile
    from vllm.config.parallel import ParallelConfig

    parallel = object.__new__(ParallelConfig)
    parallel.tensor_parallel_size = 4
    parallel.disable_custom_all_reduce = False
    monkeypatch.setenv("VLLM_SM70_INTERCONNECT", policy)
    monkeypatch.setattr(profile.envs, "VLLM_SM70_PCIE_SWITCH_CUSTOM_AR", switch)
    monkeypatch.setattr(profile, "local_tp4_device_ids", lambda _: (0, 1, 2, 3))
    probe = Mock(return_value=SimpleNamespace(mode="pex_p2p"))
    if fail:
        probe.side_effect = RuntimeError("ambiguous device order")
    monkeypatch.setattr(profile, "_select_sm70_interconnect", probe)
    assert parallel.sm70_tp4_topology == "pex_p2p"
    assert parallel.sm70_tp4_pcie is confirmed
    assert probe.call_count == int(policy == "auto")


@pytest.mark.parametrize(
    "mode,dtype,options,expected",
    [
        ("pex_p2p", "int8", {}, (4896, 4896)),
        ("pex_p2p", "int8", {"ple": True}, (8192, None)),
        ("pex_p2p", "float16", {"cascade": True}, (8192, None)),
        ("pex_p2p", "int8", {"topology": None}, (8192, None)),
        ("pex_p2p", "float16", {"topology": None}, (8192, None)),
        ("pex_p2p", "float16", {}, (4992, 4992)),
        ("pex_p2p", "auto", {}, (4992, 4992)),
        ("pex_p2p", "int8", {"hot_mode": "shared"}, (8192, None)),
        ("pex_p2p", "float16", {"hot_override": "shared"}, (8192, None)),
        ("pex_p2p", "int8", {"replica_debug": True}, (8192, None)),
        ("pex_p2p", "int8", {"kv_cache_memory_bytes": 2**30}, (8192, None)),
        ("pex_p2p", "int8", {"main_reserved_sms": 2}, (8192, None)),
        (
            "pex_p2p",
            "int8",
            {"comm_backend": "nccl", "main_reserved_sms": 0},
            (8192, None),
        ),
        ("pex_p2p", "nvfp4", {}, (8192, None)),
        ("nvlink", "int8", {}, (8192, None)),
        ("no_p2p", "int8", {}, (8192, None)),
        ("pex_p2p", "int8", {"enabled": False}, (8192, None)),
        ("pex_p2p", "int8", {"twin_pipeline": False}, (8192, None)),
        ("pex_p2p", "int8", {"cuda_graphs": True}, (8192, None)),
        ("pex_p2p", "int8", {"chunk_tokens": 3264}, (3264, None)),
        ("pex_p2p", "int8", {"chunk_tokens_full": 8192}, (8192, 8192)),
        (
            "pex_p2p",
            "float16",
            {"chunk_tokens": 4160, "chunk_tokens_full": 4160},
            (4160, 4160),
        ),
    ],
)
def test_flash_next_twin_chunks(monkeypatch, mode, dtype, options, expected):
    import vllm.envs as envs
    from vllm.config.lane import PrefillLaneConfig
    from vllm.models.qwen4_exp.common.kv_policy import resolve_qsa_auto_cache_dtype
    from vllm.revolta_profiles import RevoltaProfileContext
    from vllm.v1.lane import prefill_lane_chunk_limits

    cls = qwen38_flash_next()
    monkeypatch.setattr(cls, "apply_env_defaults", Mock())
    ctx = RevoltaProfileContext(True, True, mode, True, 4)
    options = options.copy()
    topology = options.pop("topology", mode)
    offload = options.pop("ple", False)
    cascade = options.pop("cascade", False)
    hot = options.pop("hot_mode", "lend")
    monkeypatch.setattr(
        envs, "VLLM_SM70_HOST_KV_HOT_MODE", options.pop("hot_override", "")
    )
    monkeypatch.setattr(
        envs, "VLLM_SM70_HOST_KV_COMPARE_REPLICAS", options.pop("replica_debug", False)
    )
    fixed = options.pop("kv_cache_memory_bytes", None)
    lane = PrefillLaneConfig(**options)
    config = SimpleNamespace(
        prefill_lane_config=lane,
        cache_config=SimpleNamespace(cache_dtype=dtype, kv_cache_memory_bytes=fixed),
        kernel_config=SimpleNamespace(
            long_context_kv=SimpleNamespace(enabled=True, host_hot_mode=hot),
            qsa_auto_e4m3=False,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=4,
            enable_expert_parallel=False,
            enable_dbo=False,
            sm70_tp4_pcie=topology == "pex_p2p",
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=8192, mixed_prefill_step_latency_ms=0
        ),
        model_config=model(),
        speculative_config=None,
    )
    if dtype == "auto":
        assert not resolve_qsa_auto_cache_dtype(config)
    config.model_config.hf_text_config.ple_layer_ids = [2]
    given = lane.given_limits()
    for _ in range(2):
        lane.resolve(cls.prefill_lane_defaults(ctx))
        cls.refine_resolved_config(config, ctx)
        monkeypatch.setattr(envs, "VLLM_PLE_CPU_OFFLOAD", offload)
        config.kernel_config.ple_disk_cascade_active = cascade
        cls.apply_late_defaults(config, topology)
        assert (lane.chunk_tokens, lane.chunk_tokens_full) == expected
        assert lane.given_limits() == given
        assert (lane.main_step_tokens, lane.min_prompt_tokens) == (1760, 3264)
        assert lane.hc_sp_min_tokens == 1632
        assert prefill_lane_chunk_limits(config) == (expected[0], expected[1] or 8192)
    if not given:
        config.scheduler_config.max_num_batched_tokens = 4096
        lane.check_given_limits(lane.given_limits(), 4096)
        assert prefill_lane_chunk_limits(config) == (4096, 4096)


@pytest.mark.parametrize("mode", ["pex_p2p", "no_p2p", "nvlink"])
@pytest.mark.parametrize("given", [None, False, True])
def test_lane_cuda_graphs_on_over_nvlink_unless_given(mode, given):
    from vllm.config.lane import PrefillLaneConfig
    from vllm.revolta_profiles import RevoltaProfileContext

    ctx = RevoltaProfileContext(
        is_sm70=True,
        admitted=True,
        interconnect_mode=mode,
        serving=True,
        tensor_parallel_size=4,
    )
    lane = PrefillLaneConfig(cuda_graphs=given)
    lane.resolve(Qwen4_35BA3BProfile.prefill_lane_defaults(ctx))
    assert lane.cuda_graphs is (mode == "nvlink" if given is None else given)


@pytest.mark.parametrize("given", [None, 4096])
@pytest.mark.parametrize("profiled", [None, 1632])
def test_lane_hc_sp_min_tokens_from_the_profile_unless_given(given, profiled):
    from vllm.config.lane import PrefillLaneConfig

    lane = PrefillLaneConfig(hc_sp_min_tokens=given)
    lane.resolve({} if profiled is None else {"hc_sp_min_tokens": profiled})
    expected = given or profiled or 4096
    assert lane.hc_sp_min_tokens == expected


@pytest.mark.parametrize("given", [None, False, True])
@pytest.mark.parametrize("profiled", [None, True])
def test_lane_twin_pipeline_from_the_profile_unless_given(given, profiled):
    from vllm.config.lane import PrefillLaneConfig

    lane = PrefillLaneConfig(twin_pipeline=given)
    defaults = {} if profiled is None else {"twin_pipeline": True}
    lane.resolve(defaults)
    expected = bool(profiled) if given is None else given
    assert lane.twin_pipeline is expected


def test_sm70_sizing_groups_leave_the_hash_at_defaults():
    from vllm.config.kernel import KernelConfig, Sm70GraphSizesConfig

    base = KernelConfig().compute_hash()
    explicit = KernelConfig(sm70_graph_sizes=Sm70GraphSizesConfig()).compute_hash()
    assert explicit == base
    tuned = KernelConfig(
        sm70_graph_sizes={"decode_request_sizes": [1, 2, 4]}
    ).compute_hash()
    assert tuned != base
