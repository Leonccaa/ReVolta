# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from tests.v1.core.test_mm_prefix_cache_resume import step
from tests.v1.kv_offload.test_host_page_ssd import ROW, Env, payload
from vllm.config.compilation import CUDAGraphMode
from vllm.models.hy_v4_flash.configs import HYV4FlashConfig
from vllm.models.hy_v4_flash.nvidia.model_state import HYV4FlashModelState
from vllm.models.hy_v4_flash.nvidia.vl_model import HYV4FlashVLForConditionalGeneration
from vllm.models.hy_v4_flash.sm70.capture import SelectionCapture
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalFieldConfig,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.multimodal.parse import MultiModalDataParser
from vllm.multimodal.processing import ProcessorInputs
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
from vllm.v1.core.kv_cache_hit_contract import (
    GroupHitRule,
    HitNeed,
    chain_hash_from_request,
)
from vllm.v1.kv_offload.base import make_offload_key
from vllm.v1.kv_offload.host.page_table import Result
from vllm.v1.kv_offload.host.receive import ReceiveSource
from vllm.v1.outputs import DraftTokenIds
from vllm.v1.request import Request, RequestStatus
from vllm.v1.worker.gpu import buffer_utils
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBuffers, get_num_sampled_and_rejected
from vllm.v1.worker.gpu.mm.rope import RopeState
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.spec_decode.dfly2 import DFly2Speculator
from vllm.v1.worker.gpu.states import RequestState

from .test_hy4_host_prefix import (
    advance,
    complete_verify,
    make_hy4_scheduler,
    vllm_config,  # noqa: F401
)

pytestmark = pytest.mark.cpu_test

ASSETS = Path(__file__).resolve().parents[4] / "multimodal" / "assets"
PAGE = 256
# Two 256x256 images give 8 rows of 8 patches plus a newline each.
GRID = (1, 16, 16)
IMAGE_TOKENS = 72
CASES = (
    pytest.param("same", (1, 2), (800, 944), 1024, id="same"),
    pytest.param("changed", (2, 2), (800, 944), 768, id="changed"),
    pytest.param("swapped", (2, 1), (800, 944), 768, id="swapped"),
    pytest.param("moved", (1, 2), (864, 944), 768, id="moved"),
    pytest.param("no-image-key", (2, 2), (800, 944), 1024, id="no-image-key"),
)


@pytest.fixture
def vl_config():
    return HYV4FlashConfig.from_dict({"text_config": {}, "vision_config": {}})


@pytest.fixture
def image_request(vl_config):
    def build(rid, hash_block, images=(1, 2), offsets=(800, 944), length=1089):
        pixels = []
        for image in images:
            with Image.open(ASSETS / f"image{image}.png") as source:
                pixels.append(source.convert("RGB").resize((256, 256)))
        tokens = [13] * length
        hashes = ProcessorInputs(
            tokens, MultiModalDataParser().parse_mm_data({"image": pixels})
        ).get_mm_hashes("hy4")
        field = MultiModalFieldConfig.batched("image", keep_on_cpu=True)
        grid = "image_grid_thw"
        features = []
        for offset, identifier in zip(offsets, hashes["image"]):
            end = offset + IMAGE_TOKENS
            tokens[offset - 1 : end + 1] = [
                vl_config.image_start_token_id,
                *([vl_config.image_token_id] * IMAGE_TOKENS),
                vl_config.image_end_token_id,
            ]
            features.append(
                MultiModalFeatureSpec(
                    data=MultiModalKwargsItem(
                        {grid: field.build_elems(grid, torch.tensor([GRID]))[0]}
                    ),
                    modality="image",
                    identifier=identifier,
                    mm_hash=identifier,
                    mm_position=PlaceholderRange(offset=offset, length=IMAGE_TOKENS),
                )
            )
        return Request(
            request_id=rid,
            prompt_token_ids=tokens,
            sampling_params=SamplingParams(max_tokens=32, ignore_eos=True),
            pooling_params=None,
            mm_features=features,
            block_hasher=kv_cache_utils.get_request_block_hasher(hash_block, sha256),
        )

    return build


def without_image_hashes(monkeypatch):
    # Remove only the image contribution, not the placeholders or encoder inputs.
    monkeypatch.setattr(
        kv_cache_utils, "_gen_mm_extra_hash_keys", lambda *args: ([], 0)
    )


def assert_block_hashes(first, other, hash_block):
    if other.request_id != "moved":
        assert first.prompt_token_ids == other.prompt_token_ids
    match other.request_id:
        case "same" | "no-image-key":
            assert first.block_hashes == other.block_hashes
            return
        case "moved":
            a, b = first.mm_features[0], other.mm_features[0]
            # Both versions touch the block containing the new offset, but
            # the same identifier enters that block with a different offset.
            start = b.mm_position.offset // hash_block * hash_block
            assert a.identifier == b.identifier
            for req, feature in ((first, a), (other, b)):
                extras, _ = kv_cache_utils.generate_block_hash_extra_keys(
                    req, start, start + hash_block, 0
                )
                assert (
                    feature.identifier,
                    feature.mm_position.offset - start,
                ) in extras
            divergence = 799  # The opening image marker moves too.
        case _:
            divergence = 800  # From the first image's placeholder range.
    count = divergence // hash_block
    assert first.block_hashes[:count] == other.block_hashes[:count]
    # The chain must stay different even after the last image ends.
    assert all(
        a != b for a, b in zip(first.block_hashes[count:], other.block_hashes[count:])
    )


def add_encoder_budget(scheduler):
    # The scheduler fixture uses an OPT config and does not execute a ViT.
    scheduler.max_num_encoder_input_tokens = 512
    scheduler.encoder_cache_manager = EncoderCacheManager(cache_size=512)


@pytest.mark.parametrize("host", [False, True], ids=["gpu-kv", "host-kv"])
@pytest.mark.parametrize("rid,images,offsets,hit", CASES)
def test_hy4_image_prefix(
    vllm_config,  # noqa: F811
    monkeypatch,
    image_request,
    host,
    rid,
    images,
    offsets,
    hit,
):
    scheduler, hash_block = make_hy4_scheduler(
        vllm_config, monkeypatch, chunk=768, latest_only=False, host=host
    )
    add_encoder_budget(scheduler)
    kv_cache_utils.init_none_hash(sha256)
    if rid == "no-image-key":
        without_image_hashes(monkeypatch)
    first = image_request("first", hash_block)
    scheduler.add_request(first)
    for _ in range(2):
        if host:
            advance(scheduler, sample=True)
        else:
            step(scheduler)
    assert first.num_computed_tokens == first.num_prompt_tokens
    main = scheduler.kv_cache_manager.get_blocks(first.request_id).blocks[0]
    scheduler.finish_requests(first.request_id, RequestStatus.FINISHED_ABORTED)
    if host:
        # Force an external load, rather than a hit on the old local block IDs.
        scheduler.host_history_pool.evict_blocks({b.block_id for b in main})
        connector = scheduler.connector.connector_scheduler
    other = image_request(rid, hash_block, images, offsets)
    assert_block_hashes(first, other, hash_block)
    if not host:
        _, gpu_hit = scheduler.kv_cache_manager.get_computed_blocks(other)
        assert gpu_hit == hit
    else:
        scheduler.add_request(other)
        scheduled = scheduler.schedule()
        ((job_id, job),) = scheduled.kv_connector_metadata.load_jobs.items()
        assert job.req_id == rid
        txn = connector._jobs[job_id].receive_txn
        assert [e.logical_index for e in txn.entries] == list(range(hit // PAGE))
        assert all(e.source is ReceiveSource.NEW_LOAD for e in txn.entries)


@pytest.mark.parametrize("rid,images,offsets,hit", CASES)
def test_hy4_image_ssd_prefix_after_reopen(
    tmp_path, monkeypatch, image_request, rid, images, offsets, hit
):
    # Host main pages are keyed on the last (64-token) hash in each 256-token page.
    rule = GroupHitRule(0, HitNeed.PREFIX, PAGE)
    hash_block = 64

    def keys(req):
        chain = chain_hash_from_request(req.block_hashes, hash_block)
        return [make_offload_key(chain(rule, i), 0) for i in range(4)]

    root = tmp_path / "ssd"
    writer = Env(root, pages=8, write_delay_s=300)
    try:
        if rid == "no-image-key":
            without_image_hashes(monkeypatch)
        first = image_request("first", hash_block)
        for i, key in enumerate(keys(first)):
            handle = writer.table.reserve()
            start = handle.page_id * ROW
            writer.backing[start : start + ROW] = payload(i)
            writer.table.producer_result(handle, compute=Result.OK, seal=Result.OK)
            writer.table.publish(handle, key)
        report = writer.ssd.final_flush(budget_s=5, io_grace_s=5)
        assert (report.candidates, report.completed, report.failed) == (4, 4, 0)
    finally:
        writer.ssd.close(io_grace_s=5)

    reader = Env(root, pages=8, prefetch_max_per_request=4, prefetch_max_inflight=4)
    try:
        other = image_request(rid, hash_block, images, offsets)
        assert_block_hashes(first, other, hash_block)
        requested = keys(other)
        assert reader.ssd.prefetch(rid, requested) == requested[: hit // PAGE]
        assert reader.settle(lambda: not reader.ssd.waiting(rid))
        for i, key in enumerate(requested):
            handle = reader.table.lookup(key)
            if i < hit // PAGE:
                assert reader.table.is_ready(handle)
                start = handle.page_id * ROW
                assert reader.backing[start : start + ROW] == payload(i)
            else:
                assert handle is None
    finally:
        reader.ssd.close(io_grace_s=5)


def test_hy4_image_dfly2_verify(
    vllm_config,  # noqa: F811
    monkeypatch,
    image_request,
    vl_config,
):
    scheduler, hash_block = make_hy4_scheduler(
        vllm_config, monkeypatch, speculative_tokens=5
    )
    scheduler.use_v2_model_runner = True
    add_encoder_budget(scheduler)
    kv_cache_utils.init_none_hash(sha256)
    req = image_request("image", hash_block, (1,), (300,), length=766)
    scheduler.add_request(req)
    prefill = scheduler.schedule()
    (new_req,) = prefill.scheduled_new_reqs

    # Replace only CUDA mapped memory. Exercise the actual request state,
    # staged writes, MRV2 batch/position kernels and DFly2 capture/proposal.
    device = torch.device("cpu")

    def cpu_uva(size, dtype):
        tensor = torch.zeros(size, dtype=dtype)
        return SimpleNamespace(cpu=tensor, np=tensor.numpy(), uva=tensor)

    monkeypatch.setattr(buffer_utils, "UvaBuffer", cpu_uva)
    monkeypatch.setattr(
        buffer_utils,
        "async_tensor_h2d",
        partial(buffer_utils.async_tensor_h2d, pin_memory=False),
    )
    states = RequestState(2, 2048, 896, 5, 128256, device)
    states.add_request(new_req.req_id, 766, new_req.prefill_token_ids, 0, 32)
    req_idx = states.req_id_to_index[req.request_id]
    states.apply_staged_writes()

    model = object.__new__(HYV4FlashVLForConditionalGeneration)
    model.config = vl_config
    state = object.__new__(HYV4FlashModelState)
    state.model = model
    state.lookback_len = 0
    state.rope_state = RopeState(3, True, 2, 896, 2048, device)
    state.add_request(req_idx, new_req)
    state.apply_staged_writes()
    complete_verify(scheduler, prefill, req, [1])
    proposals = [2, 3, 4, 5, 6]
    scheduler.update_draft_token_ids(DraftTokenIds([req.request_id], [proposals]))
    verify = scheduler.schedule()
    assert verify.scheduled_spec_decode_tokens == {req.request_id: proposals}

    # The prefill itself is simulated; carry its completed state into verify.
    (computed,) = verify.scheduled_cached_reqs.num_computed_tokens
    states.num_computed_tokens.gpu[req_idx] = computed
    states.num_computed_tokens_np[req_idx] = computed
    states.num_computed_prefill_tokens[req_idx] = computed
    states.last_sampled_tokens[req_idx, 0] = 1
    states.draft_tokens[req_idx] = torch.tensor(proposals)
    runner = SimpleNamespace(
        device=device,
        req_states=states,
        num_speculative_steps=5,
        max_num_reqs=2,
        input_buffers=InputBuffers(2, 896, device),
        use_dcp=False,
        use_pp=False,
        prefix_anchor_lens_buffer=None,
    )
    batch = GPUModelRunner.prepare_inputs(
        runner, verify, BatchExecutionDescriptor(CUDAGraphMode.NONE, 6, None)
    )
    assert batch.input_ids.tolist() == [1, *proposals]
    assert batch.positions.tolist() == list(range(766, 772))
    assert batch.idx_mapping.tolist() == [1]  # Persistent request slot, not batch row.
    delta = 9 - IMAGE_TOKENS  # 8x9 visual grid advances only 9 RoPE positions.
    target_inputs = state.prepare_inputs(batch, states)
    assert torch.equal(target_inputs["positions"], batch.positions)
    assert torch.equal(
        target_inputs["rope_positions"], (batch.positions + delta).expand(3, -1)
    )
    sampled, rejected = get_num_sampled_and_rejected(
        torch.tensor([3], dtype=torch.int32),
        batch.seq_lens,
        batch.cu_num_logits,
        batch.idx_mapping,
        states.prefill_len.gpu,
    )
    assert rejected.tolist() == [3]

    spec = object.__new__(DFly2Speculator)
    spec.device = device
    spec.dtype = torch.float32
    spec.block_size = 6
    spec.offsets = torch.arange(6)
    spec.max_num_reqs = 2
    spec.paired = [None]
    spec.draft_model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(hidden_size=1)
    )
    spec.draft_tokens = torch.zeros(2, 5, dtype=torch.long)
    spec.use_graphs = False
    spec._init_inputs(1)
    spec.set_attn(state, None, None)
    spec.capture_buf = SelectionCapture((0,), 2, 6, 1, device)
    main = scheduler.kv_cache_manager.get_blocks(req.request_id).blocks[0]
    selected = main[0].block_id * PAGE + torch.arange(6, dtype=torch.int32)[:, None]
    spec.capture_buf.record(
        0, selected, torch.ones(6, dtype=torch.int32), batch.query_start_loc
    )
    spec._draft = lambda n: spec.inputs["drafts"][:n].zero_()
    states.last_sampled_tokens[req_idx, 0] = 7
    hidden = torch.arange(6, dtype=torch.float32)[:, None]
    spec.propose(
        batch,
        {},
        {},
        hidden,
        None,
        sampled,
        rejected,
        states.last_sampled_tokens,
        states.next_prefill_tokens,
        torch.zeros(2),
        torch.zeros(2),
    )
    assert spec.inputs["rope_positions"][0].tolist() == list(
        range(769 + delta, 775 + delta)
    )
    assert spec.inputs["slots"][0, 0].tolist() == selected[2].tolist()
    assert spec.inputs["counts"][0, 0].item() == 1
    assert spec.inputs["prev_hidden"][0].item() == 2
    assert spec.inputs["anchors"][0].item() == 7
    complete_verify(scheduler, verify, req, [2, 3, 7])
    assert req.num_computed_tokens == 769  # Same logical boundary as the drafter.
