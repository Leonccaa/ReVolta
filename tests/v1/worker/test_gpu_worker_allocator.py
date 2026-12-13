# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.v1.worker import gpu_worker

pytestmark = pytest.mark.skip_global_cleanup


@pytest.mark.parametrize(
    "legacy,unified,scoped,restored",
    [
        (None, None, "max_split_size_mb:20", ""),
        (
            None,
            "max_split_size_mb:512,garbage_collection_threshold:0.8",
            "max_split_size_mb:20,garbage_collection_threshold:0.8",
            "max_split_size_mb:512,garbage_collection_threshold:0.8",
        ),
        ("", "max_split_size_mb:512", "max_split_size_mb:20", ""),
        (
            "roundup_power2_divisions:[256:1,512:2,>:4], expandable_segments:True",
            "garbage_collection_threshold:0.6",
            "roundup_power2_divisions:[256:1,512:2,>:4], "
            "expandable_segments:True,max_split_size_mb:20",
            "roundup_power2_divisions:[256:1,512:2,>:4], expandable_segments:True",
        ),
        (
            "garbage_collection_threshold:0.8, max_split_size_mb : 512",
            None,
            "garbage_collection_threshold:0.8,max_split_size_mb:20",
            "garbage_collection_threshold:0.8, max_split_size_mb : 512",
        ),
    ],
)
@pytest.mark.parametrize("fail", [False, True])
def test_load_model_preserves_allocator_config(
    monkeypatch, legacy, unified, scoped, restored, fail
):
    for name, value in [
        ("PYTORCH_CUDA_ALLOC_CONF", legacy),
        ("PYTORCH_ALLOC_CONF", unified),
    ]:
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    monkeypatch.setattr(gpu_worker.current_platform, "is_cuda", lambda: True)
    settings: list[str] = []
    monkeypatch.setattr(
        gpu_worker.torch._C, "_accelerator_setAllocatorSettings", settings.append
    )
    try:
        with gpu_worker.scoped_allocator_max_split(20):
            assert settings == [scoped]
            if fail:
                raise RuntimeError("loading failed")
    except RuntimeError as error:
        assert fail and str(error) == "loading failed"
    assert settings == [scoped, restored]


@pytest.mark.parametrize(
    "conf, expected",
    [
        ("max_split_size_mb:512", ""),
        ("max_split_size_mb:512,expandable_segments:True", "expandable_segments:True"),
        (
            "roundup_power2_divisions:[256:1,512:2,>:4], max_split_size_mb : 512",
            "roundup_power2_divisions:[256:1,512:2,>:4]",
        ),
    ],
)
def test_graph_capture_restores_split_limit(monkeypatch, conf, expected):
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", conf)
    monkeypatch.setattr(gpu_worker.current_platform, "is_cuda", lambda: True)
    settings: list[str] = []
    monkeypatch.setattr(
        gpu_worker.torch._C, "_accelerator_setAllocatorSettings", settings.append
    )
    with (
        pytest.raises(RuntimeError, match="capture"),
        gpu_worker.scoped_allocator_max_split(None),
    ):
        assert settings == [expected]
        raise RuntimeError("capture")
    assert settings == [expected, conf]


def test_reload_weights_sets_current_config():
    from types import SimpleNamespace

    from vllm.config import VllmConfig, get_current_vllm_config

    config = VllmConfig()
    seen = []
    worker = gpu_worker.Worker.__new__(gpu_worker.Worker)
    worker.vllm_config = config
    worker._ple_offload_enabled = False
    worker.model_runner = SimpleNamespace(
        reload_weights=lambda: seen.append(get_current_vllm_config())
    )

    worker.reload_weights()

    assert seen == [config]
