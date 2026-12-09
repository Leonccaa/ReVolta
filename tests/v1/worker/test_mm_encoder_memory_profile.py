# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regressions for MRv2's multimodal encoder memory profile.

Only patch metadata and output shapes are simulated, not CUDA memory usage.
The budget, batching, item assignment and profile_run are the real code.
"""

import weakref
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from transformers import BatchFeature

from vllm.config import MultiModalConfig
from vllm.model_executor.models import vision as vision_module
from vllm.model_executor.models.qwen3_vl import (
    Qwen3VLDummyInputsBuilder,
    Qwen3VLProcessingInfo,
    Qwen3VLVideoProcessor,
)
from vllm.model_executor.models.vision import get_load_balance_assignment
from vllm.multimodal.encoder_budget import MultiModalBudget
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
from vllm.v1.worker.gpu import model_runner
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.mm.encoder_runner import EncoderRunner

pytestmark = pytest.mark.skip_global_cleanup

IMAGE_TOKENS = 16384
HIDDEN_SIZE = 2560
TP = 4
CACHE_BYTES = IMAGE_TOKENS * HIDDEN_SIZE * 2 * TP
# Weight TP outputs and EC consumer reservations are not padded views.
UNPADDED_CACHE_BYTES = IMAGE_TOKENS * HIDDEN_SIZE * 2


def test_qwen_maximum_dummy_image_and_video_shapes(monkeypatch):
    # The pinned checkpoint uses p16, merge 2 and a 4096**2 pixel limit.
    # Run its real resize/token arithmetic without downloading a checkpoint.
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
        Qwen2VLImageProcessor,
    )
    from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor

    vision = SimpleNamespace(patch_size=16, spatial_merge_size=2, temporal_patch_size=2)
    processor = SimpleNamespace(
        size={"shortest_edge": 65536, "longest_edge": 16777216},
        valid_kwargs=Qwen2VLImageProcessor.valid_kwargs,
    )
    video_processor = Qwen3VLVideoProcessor(
        size={"shortest_edge": 4096, "longest_edge": 25165824},
        patch_size=16,
        temporal_patch_size=2,
        merge_size=2,
    )
    # The kwarg routing reads the processor's kwarg types (no tokenizer).
    hf_processor = SimpleNamespace(
        valid_processor_kwargs=Qwen3VLProcessor.valid_processor_kwargs,
        image_processor=processor,
        video_processor=video_processor,
    )
    ctx = SimpleNamespace(
        get_merged_mm_kwargs=lambda kwargs, **_: kwargs,
        get_hf_processor=lambda *args, **kwargs: hf_processor,
        tokenizer=None,
    )
    info = Qwen3VLProcessingInfo(ctx)
    monkeypatch.setattr(
        info, "get_hf_config", lambda: SimpleNamespace(vision_config=vision)
    )
    monkeypatch.setattr(info, "get_image_processor", lambda: processor)
    monkeypatch.setattr(info, "get_video_processor", lambda: video_processor)
    size, tokens = info._get_vision_info(
        image_width=4096,
        image_height=4096,
        image_processor=processor,
        mm_kwargs={},
    )
    assert size.width == size.height == 4096
    assert info.get_image_size_with_most_features() == size
    assert info.get_max_image_tokens() == tokens == IMAGE_TOKENS
    assert (size.height // 16) * (size.width // 16) == 65536
    assert info.get_max_video_tokens(524288, {"video": 1}) == 12288
    dummy = Qwen3VLDummyInputsBuilder(info).get_dummy_mm_data(
        524288, {"image": 1, "video": 1}, {}
    )
    assert dummy["image"][0].size == (4096, 4096)
    video, _ = dummy["video"][0]
    assert video.shape == (2, 4096, 3072, 3)


class Registry:
    def __init__(self, tokens=None, limits=None):
        self.tokens = tokens if tokens is not None else {"image": IMAGE_TOKENS}
        self.limits = limits if limits is not None else dict.fromkeys(self.tokens, 4)
        self.calls = []
        self.processor = SimpleNamespace(
            info=SimpleNamespace(
                supported_mm_limits=dict.fromkeys(self.tokens),
                allowed_mm_limits=self.limits,
                get_mm_max_tokens_per_item=lambda **_: self.tokens,
            )
        )

    def processor_only_cache_from_config(self, config):
        self.calls.append("processor_cache")
        return None

    def create_processor(self, config, cache=None):
        return self.processor

    def get_dummy_mm_inputs(self, config, mm_counts, processor=None):
        assert processor is self.processor
        assert list(mm_counts.values()) == [1]
        modality = next(iter(mm_counts))
        self.calls.append(modality)
        patches = self.tokens[modality] * 4
        # One scalar per patch keeps the CPU fixture small. The production
        # processor's 1536 pixel features per patch are not materialized here.
        return {
            "mm_kwargs": MultiModalKwargsItems.from_hf_inputs(
                BatchFeature(
                    {
                        "pixels": torch.empty(patches, 1),
                        "grid": torch.tensor([[1, 256, patches // 256]]),
                    }
                ),
                {
                    "pixels": MultiModalFieldConfig.flat_from_sizes(
                        modality, torch.tensor([patches])
                    ),
                    "grid": MultiModalFieldConfig.batched(modality),
                },
            )
        }


def config(mode="data", consumer=False, **mm_kwargs):
    mm_config = MultiModalConfig(mm_encoder_tp_mode=mode, **mm_kwargs)
    return SimpleNamespace(
        is_ec_consumer_only=consumer,
        parallel_config=SimpleNamespace(tensor_parallel_size=TP),
        model_config=SimpleNamespace(
            max_model_len=524288,
            multimodal_config=mm_config,
            get_multimodal_config=lambda: mm_config,
            get_inputs_embeds_size=lambda: HIDDEN_SIZE,
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=8192,
            max_num_seqs=8,
            max_num_encoder_input_tokens=8192,
            encoder_cache_size=8192,
            disable_chunked_mm_input=False,
            enable_chunked_prefill=True,
        ),
    )


def runner_fixture(monkeypatch, cfg, registry, rank=0, **runner_kwargs):
    allocations = []
    original_empty = torch.empty

    def empty(*args, **kwargs):
        tensor = original_empty(*args, **kwargs)
        # Encoder cache reservations: (tokens, k * HIDDEN_SIZE) on a device.
        if (
            "device" in kwargs
            and tensor.dim() == 2
            and tensor.numel()
            and tensor.shape[1] % HIDDEN_SIZE == 0
        ):
            allocations.append(weakref.ref(tensor))
        return tensor

    monkeypatch.setattr(torch, "empty", empty)
    events: list[Any] = []
    assignments = []

    def embed_multimodal(pixels, grid):
        if cfg.model_config.multimodal_config.mm_encoder_tp_mode == "data":
            # Full encoder-cache reservation must coexist with activations.
            assert allocations and allocations[0]() is not None
        sizes = grid.prod(-1).tolist()
        _, _, per_rank = get_load_balance_assignment(sizes, 4)
        assignments.append(per_rank)
        events.append(("encoder", per_rank[rank], len(sizes)))
        return [torch.empty(n // 4, HIDDEN_SIZE, dtype=torch.float16) for n in sizes]

    encoder = object.__new__(EncoderRunner)
    encoder.model = SimpleNamespace(embed_multimodal=embed_multimodal)
    encoder.hidden_size = HIDDEN_SIZE
    encoder.encoder_cache = EncoderCache()
    encoder.dtype = torch.float16
    encoder.device = torch.device("cpu")
    encoder.host_staging = None

    def dummy_run(num_tokens, **kwargs):
        events.append(("decoder", num_tokens, kwargs))
        mm_config = cfg.model_config.multimodal_config
        reserves = runner.supports_mm_inputs and runner.is_first_pp_rank
        if reserves and not mm_config.skip_mm_profiling:
            # The whole encoder cache is resident through the decoder profile.
            resident = encoder.encoder_cache.encoder_outputs.values()
            padded = mm_config.mm_encoder_tp_mode == "data" and not (
                cfg.is_ec_consumer_only
            )
            assert sum(t.nbytes for t in resident) == (
                CACHE_BYTES if padded else UNPADDED_CACHE_BYTES
            )
        return torch.ones(8, 1), torch.ones(8, 1)

    runner = SimpleNamespace(
        is_encoder_only=False,
        profile_encoder_in_lane=False,
        hc_sp_min_tokens=None,
        supports_mm_inputs=True,
        is_first_pp_rank=True,
        is_last_pp_rank=True,
        model_config=cfg.model_config,
        vllm_config=cfg,
        device=torch.device("cpu"),
        model_state=SimpleNamespace(encoder_runner=encoder),
        max_num_tokens=8192,
        profile_num_tokens=8192,
        pooling_runner=None,
        _dummy_run=dummy_run,
        _dummy_sampler_run=lambda _: events.append("sampler"),
        reset_encoder_cache=encoder.encoder_cache.reset_encoder_cache,
    )
    runner.__dict__.update(runner_kwargs)
    monkeypatch.setattr(model_runner, "MULTIMODAL_REGISTRY", registry)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: events.append("sync"))
    monkeypatch.setattr(torch.accelerator, "max_memory_allocated", lambda _: 0)
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda _: 0)
    monkeypatch.setattr(torch.accelerator, "reset_peak_memory_stats", lambda _: None)
    return runner, encoder, events, allocations, assignments


@pytest.mark.parametrize("rank", [0, 1, 2, 3])
def test_data_profiles_indivisible_image_and_cache_with_full_prefill(monkeypatch, rank):
    cfg, registry = config(), Registry()
    budget = MultiModalBudget(cfg, registry)
    assert budget.encoder_compute_budget == budget.encoder_cache_size == IMAGE_TOKENS
    assert budget.mm_max_items_per_batch == {"image": 1}
    registry.calls.clear()
    runner, _, events, allocations, assignments = runner_fixture(
        monkeypatch, cfg, registry, rank=rank
    )

    model_runner.GPUModelRunner.profile_run(runner)

    assert assignments == [[65536, 0, 0, 0]]
    assert events == [
        ("encoder", 65536 if rank == 0 else 0, 1),
        ("decoder", 8192, {"skip_attn": True, "is_profile": True}),
        "sampler",
        "sync",
    ]
    assert registry.calls == ["processor_cache", "image"]
    assert len(allocations) == 1 and allocations[0]() is None


def test_weight_tp_profiles_the_tower_and_holds_its_outputs(monkeypatch):
    cfg, registry = config("weights"), Registry()
    runner, encoder, events, _, assignments = runner_fixture(monkeypatch, cfg, registry)
    model_runner.GPUModelRunner.profile_run(runner)
    # One maximum-size image fills the 16384-token cache, so dummy_run sees
    # the tower output itself as the resident cache and nothing extra.
    assert len(assignments) == 1
    assert events == [
        ("encoder", 65536, 1),
        ("decoder", 8192, {"skip_attn": True, "is_profile": True}),
        "sampler",
        "sync",
    ]
    assert registry.calls == ["processor_cache", "image"]
    assert encoder.encoder_cache.encoder_outputs == {}


@pytest.mark.parametrize("mode", ["weights", "data"])
def test_ec_consumer_reserves_cache_without_running_a_tower(monkeypatch, mode):
    cfg, registry = config(mode, consumer=True), Registry()
    runner, _, events, allocations, assignments = runner_fixture(
        monkeypatch, cfg, registry
    )
    model_runner.GPUModelRunner.profile_run(runner)
    # dummy_run checks the full-width cache is held through the decoder
    # profile; no encoder forward runs, and the cache is freed afterwards.
    assert events == [
        ("decoder", 8192, {"skip_attn": True, "is_profile": True}),
        "sampler",
        "sync",
    ]
    assert registry.calls == ["processor_cache"]
    assert assignments == []
    assert len(allocations) == 1 and allocations[0]() is None


def test_ec_consumer_reserves_deepstack_width(monkeypatch):
    cfg, registry = config("weights", consumer=True), Registry()
    _, encoder, _, _, _ = runner_fixture(monkeypatch, cfg, registry)
    encoder.model.visual_dim = HIDDEN_SIZE
    encoder.model.multiscale_dim = 3 * HIDDEN_SIZE
    encoder.profile_encoder_cache(cfg, registry)
    cache = encoder.encoder_cache.encoder_outputs["tmp_residency"]
    assert cache.shape == (IMAGE_TOKENS, 4 * HIDDEN_SIZE)


# A full 16384-token cache plus one request of four maximum-size images.
HOST_REGION_BYTES = 5 * UNPADDED_CACHE_BYTES


class _KVCacheInit(Exception):
    """initialize_kv_cache went on past the host region check."""


@pytest.mark.parametrize("skip_mm_profiling", [False, True])
@pytest.mark.parametrize("consumer", [True, False])
@pytest.mark.parametrize("cpu_bytes", [HOST_REGION_BYTES - 1, HOST_REGION_BYTES])
def test_host_ec_region_holds_one_request(
    monkeypatch, cpu_bytes, consumer, skip_mm_profiling
):
    """An ECCPUConnector consumer (consumer-only or ec_both) keeps loaded
    encoder outputs in host memory. Startup fails unless the host region
    holds the outputs a full encoder cache keeps pinned plus every item of
    one request, also with --skip-mm-profiling. The check runs once, when
    the KV cache is set up and max_model_len is final, not in profile_run.
    A consumer-only instance reserves no encoder cache, only the staging
    buffer allocated at init."""
    cfg = config("weights", consumer=consumer, skip_mm_profiling=skip_mm_profiling)
    registry = Registry()
    cfg.ec_transfer_config = SimpleNamespace(
        get_from_extra_config=lambda key, default: {"ec_cpu_bytes": cpu_bytes}[key]
    )
    runner, encoder, _, allocations, _ = runner_fixture(monkeypatch, cfg, registry)
    encoder.host_staging = torch.empty(8192 * HIDDEN_SIZE * 2, dtype=torch.uint8)
    runner._dummy_run = lambda num_tokens, **kwargs: (torch.ones(8, 1),) * 2
    model_runner.GPUModelRunner.profile_run(runner)
    if consumer:
        assert allocations == []

    def deepcopy(config):
        raise _KVCacheInit

    monkeypatch.setattr(model_runner, "deepcopy", deepcopy)
    if cpu_bytes < HOST_REGION_BYTES:
        with pytest.raises(ValueError, match=f"at least {HOST_REGION_BYTES}"):
            model_runner.GPUModelRunner.initialize_kv_cache(runner, None)
        return
    with pytest.raises(_KVCacheInit):
        model_runner.GPUModelRunner.initialize_kv_cache(runner, None)


def test_skip_mm_profiling_keeps_explicit_opt_out(monkeypatch):
    cfg, registry = config(skip_mm_profiling=True), Registry()
    runner, _, events, allocations, _ = runner_fixture(monkeypatch, cfg, registry)
    model_runner.GPUModelRunner.profile_run(runner)
    assert events[0][0] == "decoder"
    assert registry.calls == allocations == []


def test_data_profiles_every_enabled_modality_without_resetting_peaks(monkeypatch):
    cfg = config()
    registry = Registry({"image": IMAGE_TOKENS, "video": IMAGE_TOKENS // 2})
    runner, _, events, allocations, assignments = runner_fixture(
        monkeypatch, cfg, registry
    )

    def reset_peak(*args, **kwargs):
        # profile_run restarts the peak for the decoder only after recording
        # the encoder profile's peak.
        if not any(event[0] == "encoder" for event in events):
            pytest.fail("Encoder diagnostics must not reset the startup profile peak")
        events.append(("reset_peak",))

    monkeypatch.setenv("VLLM_SM70_LOG_MEMORY_PEAKS", "1")
    monkeypatch.setattr(torch.accelerator, "reset_peak_memory_stats", reset_peak)
    model_runner.GPUModelRunner.profile_run(runner)
    # MultiModalBudget discovers modalities through a set. Both towers must
    # run once; their iteration order is not part of the profiling contract.
    assert registry.calls[0] == "processor_cache"
    assert sorted(registry.calls[1:]) == ["image", "video"]
    assert ("encoder", 65536, 1) in events
    assert ("encoder", 32768, 2) in events
    assert events.count(("reset_peak",)) == 1
    assert events.index(("reset_peak",)) == 2
    assert sorted(assignments) == [[32768, 32768, 0, 0], [65536, 0, 0, 0]]
    assert allocations[0]() is None


def test_disabled_towers_do_not_allocate_an_encoder_cache(monkeypatch):
    cfg, registry = config(), Registry(limits={"image": 0})
    _, encoder, _, allocations, _ = runner_fixture(monkeypatch, cfg, registry)
    encoder.profile_encoder_cache(cfg, registry)
    assert encoder.encoder_cache.encoder_outputs == {}
    assert allocations == []
    assert registry.calls == ["processor_cache"]


def test_embedding_only_mode_skips_the_encoder_profile(monkeypatch):
    # As upstream: embedding-only mode runs no tower and reserves nothing.
    cfg = config(enable_mm_embeds=True)
    registry = Registry(limits={"image": 0})
    _, encoder, events, allocations, _ = runner_fixture(monkeypatch, cfg, registry)
    encoder.profile_encoder_cache(cfg, registry)
    assert encoder.encoder_cache.encoder_outputs == {}
    assert events == []
    assert allocations == []


def test_data_encoder_output_retains_padded_all_gather_storage(monkeypatch):
    class Vision(torch.nn.Module):
        spatial_merge_size = 2
        out_hidden_size = 8

        def forward(self, pixels, grid):
            return torch.empty(pixels.shape[0] // 4, self.out_hidden_size)

    monkeypatch.setattr(
        vision_module, "get_tensor_model_parallel_world_size", lambda: TP
    )
    monkeypatch.setattr(vision_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        vision_module,
        "tensor_model_parallel_all_gather",
        lambda tensor, dim: torch.cat([tensor] * TP, dim=dim),
    )
    (output,) = vision_module.run_dp_sharded_mrope_vision_model(
        Vision(), torch.empty(16, 1), [[1, 4, 4]], rope_type="rope_3d"
    )
    assert output.shape == (4, 8)
    assert output.untyped_storage().nbytes() == TP * output.nbytes


@pytest.mark.parametrize("supports_mm,is_first", [(False, True), (True, False)])
def test_text_or_non_first_pp_rank_keeps_original_profile(
    monkeypatch, supports_mm, is_first
):
    cfg, registry = config("weights"), Registry()
    runner, _, events, allocations, _ = runner_fixture(
        monkeypatch,
        cfg,
        registry,
        supports_mm_inputs=supports_mm,
        is_first_pp_rank=is_first,
    )
    model_runner.GPUModelRunner.profile_run(runner)
    assert events[0][0] == "decoder"
    assert registry.calls == allocations == []


MiB = 1 << 20


@pytest.mark.parametrize("encoder_in_lane", [False, True])
def test_profile_run_measures_decoder_peak_apart_from_encoder(
    monkeypatch, encoder_in_lane
):
    """The encoder profile's peak and the cache it leaves resident are kept
    out of the decoder activation peak that sizes SM70 graph pools."""
    cfg, registry = config("weights"), Registry()
    runner, encoder, _, _, _ = runner_fixture(
        monkeypatch, cfg, registry, profile_encoder_in_lane=encoder_in_lane
    )
    memory = {"allocated": 100 * MiB, "peak": 100 * MiB}

    def allocate(num_bytes):
        memory["allocated"] += num_bytes
        memory["peak"] = max(memory["peak"], memory["allocated"])

    def profile_encoder_cache(*args):
        allocate(1200 * MiB)  # ViT activations
        allocate(-500 * MiB)  # 700 MiB encoder cache stays resident

    def dummy_run(num_tokens, **kwargs):
        assert memory["allocated"] == (100 if encoder_in_lane else 800) * MiB
        allocate(300 * MiB)
        allocate(-300 * MiB)
        return torch.ones(8, 1), torch.ones(8, 1)

    encoder.profile_encoder_cache = profile_encoder_cache
    runner._dummy_run = dummy_run
    monkeypatch.setattr(
        torch.accelerator, "max_memory_allocated", lambda _: memory["peak"]
    )
    monkeypatch.setattr(
        torch.accelerator, "memory_allocated", lambda _: memory["allocated"]
    )
    monkeypatch.setattr(
        torch.accelerator,
        "reset_peak_memory_stats",
        lambda _: memory.update(peak=memory["allocated"]),
    )
    model_runner.GPUModelRunner.profile_run(runner)
    assert runner.encoder_profile_peak == (0 if encoder_in_lane else 1300 * MiB)
    assert runner.decoder_activation_peak == 300 * MiB


@pytest.mark.parametrize("lane_running", [False, True])
def test_sm70_graph_reserve_takes_decoder_peak_and_kv_the_total(
    monkeypatch, caplog_vllm, lane_running
):
    """MRV2 on SM70 without VLLM_V2_CUDAGRAPH_MEM_MIB reserves the decoder's
    activation peak for graph pools; the KV budget still charges the encoder
    profile's larger peak."""
    from contextlib import contextmanager

    from vllm.config import CUDAGraphMode
    from vllm.v1.lane import prefill
    from vllm.v1.worker import gpu_worker

    monkeypatch.delenv("VLLM_V2_CUDAGRAPH_MEM_MIB", raising=False)
    monkeypatch.setattr(gpu_worker.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        gpu_worker.current_platform, "is_device_capability", lambda _: True
    )
    monkeypatch.setattr(
        gpu_worker.envs, "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS", True
    )
    monkeypatch.setattr(
        gpu_worker.torch._C, "_accelerator_setAllocatorSettings", lambda _: None
    )
    worker = gpu_worker.Worker.__new__(gpu_worker.Worker)
    worker._warmup_profile_communicators = lambda: None
    worker.device = torch.device("cpu")
    worker.init_snapshot = SimpleNamespace(
        free_memory=10000 * MiB, torch_memory=100 * MiB, total_memory=16384 * MiB
    )
    worker.requested_memory = 8000 * MiB
    worker.cache_config = SimpleNamespace(
        kv_cache_memory_bytes=None, gpu_memory_utilization=0.8
    )
    worker.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL),
        ec_transfer_config=None,
        model_config=SimpleNamespace(hf_config=SimpleNamespace()),
        prefill_lane_config=SimpleNamespace(multimodal=True),
        scheduler_config=SimpleNamespace(disable_chunked_mm_input=False),
    )
    lane = SimpleNamespace(activation_peak=1200 * MiB) if lane_running else None
    monkeypatch.setattr(prefill.PrefillLane, "create", lambda *args: lane)
    worker.use_v2_model_runner = True
    calls = []

    def profile_run():
        in_lane = worker.model_runner.profile_encoder_in_lane
        calls.append(in_lane)
        worker.model_runner.encoder_profile_peak = 0 if in_lane else 1300 * MiB

    worker.model_runner = SimpleNamespace(
        profile_run=profile_run,
        profile_encoder_in_lane=False,
        model_memory_usage=0,
        profile_cudagraph_memory=lambda: 0,
        decoder_activation_peak=300 * MiB,
    )

    @contextmanager
    def profile(snapshot, weights_memory):
        yield SimpleNamespace(
            before_profile=SimpleNamespace(
                torch_peak=100 * MiB, torch_memory=100 * MiB
            ),
            after_profile=SimpleNamespace(free_memory=9000 * MiB),
            non_torch_increase=0,
            weights_memory=weights_memory,
        )

    monkeypatch.setattr(gpu_worker, "memory_profiling", profile)
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda _: 100 * MiB)
    # The decoder peak over the resident 700 MiB encoder cache.
    monkeypatch.setattr(
        gpu_worker.torch.accelerator,
        "memory_stats",
        lambda _: {"allocated_bytes.all.peak": (400 if lane_running else 1100) * MiB},
    )
    assert worker.determine_available_memory() == (6200 if lane_running else 6500) * MiB
    assert calls == [False, lane_running]
    assert worker.cudagraph_memory_estimate == 300 * MiB
    assert worker.peak_activation_memory == (300 if lane_running else 1200) * MiB
    # The start-up log lines that show it on a GPU run.
    text = caplog_vllm.text
    assert ("the main path keeps no encoder memory" in text) is lane_running
    assert ("Prefill lane takes" in text) is lane_running


HY4 = {"image": 16, "video": 1}
QFN = {"image": 128, "video": 1}


def _check_floor(
    width,
    hidden,
    resident,
    rows,
    limits,
    max_model_len,
    cpu_bytes,
    *,
    encoder_budget=None,
    embeds=False,
    consumer=False,
):
    encoder = object.__new__(EncoderRunner)
    encoder.dtype = torch.bfloat16
    mm_config = SimpleNamespace(enable_mm_embeds=embeds)
    cfg = SimpleNamespace(
        ec_transfer_config=SimpleNamespace(
            get_from_extra_config=lambda key, default: cpu_bytes,
            is_ec_consumer=consumer,
            local_cache_default=False,
        ),
        model_config=SimpleNamespace(
            get_inputs_embeds_size=lambda: hidden,
            get_multimodal_config=lambda: mm_config,
        ),
    )
    # The model's own maximum per item (None: the model gives none).
    budget = SimpleNamespace(
        encoder_cache_size=resident,
        mm_limits=limits,
        max_model_len=max_model_len,
        get_encoder_budget=lambda: encoder_budget or resident,
        processor=SimpleNamespace(
            info=SimpleNamespace(get_mm_max_tokens_per_item=lambda **_: rows)
        ),
    )
    encoder._check_host_region(cfg, budget, width)


@pytest.mark.parametrize(
    "hidden, resident, rows, limits, max_model_len, cpu_mib, fits",
    [
        # Hy4 at 32K context: one request is bounded by its context.
        (3072, 120128, {"image": 4914, "video": 120128}, HY4, 32768, 1024, True),
        # Hy4 and QFN 2 GiB references: 16 images and one video.
        (3072, 120128, {"image": 4914, "video": 120128}, HY4, 262144, 2048, True),
        (2560, 16384, {"image": 16384, "video": 12288}, HY4, 262144, 2048, True),
        # QFN 2 GiB at its defaults: 128 images of 1 MP and one 4 MP video.
        (2560, 8192, {"image": 1024, "video": 2048}, QFN, 524288, 2048, True),
        # QFN 512K with 16 MP images and the default count: 2 GiB is too small.
        (2560, 16384, {"image": 16384, "video": 2048}, QFN, 524288, 2048, False),
        # QFN at 24K, images only: two smaller images fill the context.
        (2560, 16384, {"image": 16384}, {"image": 16}, 24576, 160, False),
    ],
)
def test_host_region_holds_one_request_up_to_its_context(
    hidden, resident, rows, limits, max_model_len, cpu_mib, fits
):
    args = (hidden, hidden, resident, rows, limits, max_model_len, cpu_mib << 20)
    if fits:
        _check_floor(*args)
    else:
        with pytest.raises(ValueError, match="too small"):
            _check_floor(*args)


@pytest.mark.parametrize("blocks, fits", [(384, False), (767, False), (768, True)])
def test_host_region_floor_counts_the_largest_accepted_item(blocks, fits):
    # Image limit 2 and a 256-token encoder budget and cache; the profile's
    # dummy image took 64 tokens, but a 512 x 512 image of 256 is accepted.
    # The old floor, 256 + 2 x 64 = 384 blocks, left a request waiting for
    # ever once an idle hot image pinned 256 blocks.
    args = (2560, 2560, 256, None, {"image": 2}, 32768, blocks * 2560 * 2)
    if fits:
        _check_floor(*args)
    else:
        with pytest.raises(ValueError, match=r"needs 0\.\d+ GiB.*at least 3932160"):
            _check_floor(*args)


def test_host_region_floor_rounds_each_output_to_whole_blocks():
    # Rows of half a block: 2 images of 3 rows take 2 blocks each, not 3 in
    # all; a full 4-row cache may hold 4 one-row outputs of a block each.
    args = (1280, 2560, 4, {"image": 3}, {"image": 2}, 32768)
    _check_floor(*args, (4 + 4) * 2560 * 2, encoder_budget=3)
    with pytest.raises(ValueError, match="too small"):
        _check_floor(*args, (4 + 4) * 2560 * 2 - 1, encoder_budget=3)


@pytest.mark.parametrize("consumer", [False, True])
def test_host_region_floor_counts_embedding_only_inputs_of_a_consumer(consumer):
    # Video has a limit of 0 but takes embedding inputs: a consumer loads
    # them from its producer, up to the context.
    limits = {"image": 1, "video": 0}
    args = (2560, 2560, 256, {"image": 256}, limits, 4096, (256 + 256) * 5120)
    if not consumer:
        _check_floor(*args, embeds=True, consumer=consumer)
        return
    with pytest.raises(ValueError, match="4096 rows"):
        _check_floor(*args, embeds=True, consumer=consumer)
