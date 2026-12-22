# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import Counter
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm.config import (
    DeviceConfig,
    ParallelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.compilation import CUDAGraphMode
from vllm.config.kernel import LongContextKVConfig
from vllm.distributed import parallel_state
from vllm.forward_context import set_forward_context
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.models.hy_v4_flash.configs import HYV4FlashConfig
from vllm.models.hy_v4_flash.nvidia.model import HYV4FlashForCausalLM
from vllm.models.hy_v4_flash.nvidia.model_state import HYV4FlashModelState
from vllm.models.hy_v4_flash.sm70 import indexpool
from vllm.models.hy_v4_flash.sm70.attention import HYV4FlashAttention, bind_decode_rope
from vllm.models.hy_v4_flash.sm70.cache import FlashSparseBackend
from vllm.models.hy_v4_flash.sm70.kernels import index_scores, paged_attention
from vllm.models.hy_v4_flash.sm70.swa import window_indices
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backend import AttentionCGSupport, CommonAttentionMetadata
from vllm.v1.attention.kv_cache_view import bind_attention_cache
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    generate_scheduler_kv_cache_config,
    get_kv_cache_config_from_groups,
    get_kv_cache_configs,
    get_kv_cache_groups,
    get_max_concurrency_for_kv_cache_config,
    get_request_block_hasher,
    init_none_hash,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.long_context_kv import HISTORY_SEGMENT, STATE_SEGMENT
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
)
from vllm.v1.request import Request
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.utils import AttentionGroup, compressed_kernel_block_size


@pytest.fixture
def should_do_global_cleanup_after_test() -> bool:
    return False


def text_config():
    # Keep the real token limits, use smaller projection dimensions.
    return SimpleNamespace(
        layer_types=["indexed_attention", "sliding_attention"],
        hidden_size=32,
        q_lora_rank=16,
        kv_lora_rank=16,
        num_attention_heads=4,
        swa_num_attention_heads=8,
        qk_nope_head_dim=12,
        swa_qk_nope_head_dim=12,
        qk_rope_head_dim=8,
        swa_qk_rope_head_dim=8,
        v_head_dim=16,
        swa_v_head_dim=16,
        rms_norm_eps=1e-5,
        sliding_window=512,
        compressed_indexer_compress_ratio=4,
        compressed_indexer_group_topk=512,
        compressed_indexer_num_attention_heads=4,
        compressed_indexer_head_dim=16,
        sandwich_norm=True,
        dsa_skip_attn_post_norm=False,
        rope_for_layer=lambda i: {"rope_theta": (1e7, 1e4)[i]},
    )


@pytest.fixture
def vllm_config():
    return VllmConfig(device_config=DeviceConfig(device="cpu"))


def make_layer(
    config,
    model_config,
    idx,
    rows,
    monkeypatch,
    world=1,
    rank=0,
    device="cpu",
    prefix="model",
):
    tp = SimpleNamespace(world_size=world, rank_in_group=rank)
    monkeypatch.setattr(parallel_state, "_TP", tp)
    with (
        set_current_vllm_config(config),
        set_default_torch_dtype(torch.float16),
        torch.device(device),
    ):
        scratch = torch.empty(rows, 2048, dtype=torch.int32)
        return HYV4FlashAttention(
            config, model_config, idx, scratch, f"{prefix}.layers.{idx}.self_attn"
        )


def load_layer(layer, weights):
    params = dict(layer.named_parameters())
    loaded = set()
    prefix = f"{layer.prefix}."
    mapper = HYV4FlashForCausalLM.hf_to_vllm_mapper
    for name, weight in mapper.apply(
        (prefix + name, weight) for name, weight in weights.items()
    ):
        name = name.removeprefix(prefix)
        name = {
            "gate_proj.weight": "linear_gate.weight",
            "sinks": "learnable_sink_param",
        }.get(name, name)
        param = params[name]
        loader = getattr(param, "weight_loader", default_weight_loader)
        if (shard_id := getattr(weight, "shard_id", None)) is None:
            loader(param, weight)
        else:
            loader(param, weight, shard_id)
        loaded.add(name)
    assert loaded == set(params)


@pytest.fixture
def hf_layers():
    hf = pytest.importorskip("transformers.models.hy_v4_flash.modeling_hy_v4_flash")
    cfg = text_config()
    hf_cfg = hf.HYV4FlashTextConfig(
        num_hidden_layers=2,
        mlp_layer_types=["dense", "dense"],
        rope_parameters={
            layer_type: {"rope_type": "default", "mrope_section": [2, 1, 1]}
            for layer_type in cfg.layer_types
        },
        **{
            k: v
            for k, v in vars(cfg).items()
            if k not in {"rope_for_layer", "sandwich_norm", "dsa_skip_attn_post_norm"}
        },
    )
    hf_cfg._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(874)
        layers = [hf.HYV4FlashAttention(hf_cfg, i).eval() for i in range(2)]
        with torch.no_grad():
            for layer in layers:
                layer.sinks.uniform_(-2.0, 3.0)
                if layer.compressed_indexer is not None:
                    layer.compressed_indexer.intra_group_ape.normal_(std=0.3)
    return layers, hf.HYV4FlashRotaryEmbedding(hf_cfg)


class PagedLayer:
    """Feed the actual metadata builder and bind shuffled physical pages."""

    def __init__(self, model, config, length, requests=1, swa=None):
        self.layer = model
        self.config = config
        self.device = model.topk_indices_buffer.device
        bind_decode_rope((model,), config, self.device)
        self.owners = [model.attn]
        if model.indexer is not None:
            self.owners += [model.indexer.k_cache, model.indexer.tail_cache]
        if swa is not None:
            self.owners.append(swa.attn)
        self.tables = {}
        for owner in self.owners:
            spec = owner.spec
            ring = isinstance(spec, CircularBufferSpec)
            span = spec.global_block_size(model.dcp_world, 1)
            blocks = 1 if ring else (length + span - 1) // span
            page = (
                compressed_kernel_block_size(spec)
                if spec.storage_block_size != spec.block_size
                else spec.block_size
            )
            page_ratio = spec.storage_block_size // page
            table = torch.arange(
                1, requests * blocks + 1, device=self.device, dtype=torch.int32
            )
            self.tables[owner.prefix] = table.flip(0).view(requests, blocks)
            shape = owner.backend.get_kv_cache_shape(
                (requests * blocks + 1) * page_ratio,
                page,
                1,
                spec.head_size,
                spec.layout_cache_dtype(config.cache_config.cache_dtype),
            )
            # Pad the page stride without changing the contiguous layout of each row.
            storage = torch.zeros(
                (shape[0], shape[1] + 1, shape[2]), device=self.device, dtype=spec.dtype
            )
            owner.bind_kv_cache(storage[:, : shape[1]])

    @torch.inference_mode()
    def step(self, *requests):
        # Each entry is (query activations, request prefix length, RoPE offset).
        starts = torch.tensor(
            [0, *(len(x) for x, _, _ in requests)], dtype=torch.int32
        ).cumsum(0)
        lengths = torch.tensor([len(x) + p for x, p, _ in requests], dtype=torch.int32)
        positions = [
            torch.arange(p, p + len(x), device=self.device) for x, p, _ in requests
        ]
        metadata = {}
        for owner in self.owners:
            table = self.tables[owner.prefix]
            span = owner.spec.block_size
            slots = torch.empty(0, dtype=torch.int64, device=self.device)
            if owner is self.layer.attn or isinstance(owner.spec, SlidingWindowMLASpec):
                world = self.layer.dcp_world if owner.spec.dcp_sharded else 1
                rank = self.layer.dcp_rank if owner.spec.dcp_sharded else 0
                slots = torch.cat(
                    [
                        (
                            table[i, p // (span * world)].long() * span
                            + p // world % span
                        ).masked_fill(p % world != rank, -1)
                        for i, p in enumerate(positions)
                    ]
                )
            common = CommonAttentionMetadata(
                query_start_loc=starts.to(self.device),
                query_start_loc_cpu=starts,
                seq_lens=lengths.to(self.device),
                seq_lens_cpu_upper_bound=lengths,
                num_reqs=len(requests),
                num_actual_tokens=int(starts[-1]),
                max_query_len=max(len(x) for x, _, _ in requests),
                max_seq_len=int(lengths.max()),
                block_table_tensor=table,
                slot_mapping=slots,
            )
            builder = owner.backend.get_builder_cls()(
                owner.spec, [owner.prefix], self.config, self.device
            )
            metadata[owner.prefix] = builder.build(0, common)
            assert metadata[owner.prefix].query_start_loc is common.query_start_loc
        phase = torch.cat(
            [p + offset for p, (_, _, offset) in zip(positions, requests)]
        )
        with set_forward_context(metadata, self.config):
            return self.layer(phase, torch.cat([x for x, _, _ in requests]))

    def logical_indices(self, req, rows):
        layer = self.layer
        table = self.tables[layer.attn.prefix][req]
        ids = layer.topk_indices_buffer[rows, : layer.width].clone()
        page = layer.attn.kv_cache.shape[1]
        matches = (ids[..., None] // page == table).int().argmax(-1)
        return (matches * page + ids % page).masked_fill(ids < 0, -1)


def hf_attention(layer, rotary, x, offset=0, selected=None):
    n = len(x)
    positions = torch.arange(n)
    visible = positions[:, None] >= positions[None, :]
    if layer.attention_type == "sliding_attention":
        visible &= positions[:, None] - positions[None, :] < layer.config.sliding_window
    if selected is not None:
        visible &= selected
    mask = torch.zeros(n, n).masked_fill(~visible, -torch.inf)[None, None]
    phases = (positions + offset).expand(3, 1, n)
    cos_sin = rotary(x.float()[None], phases, layer_type=layer.attention_type)
    if selected is not None:
        with patch.object(layer, "compressed_indexer", None):
            return layer(x.float()[None], cos_sin, mask, position_ids=phases)
    return layer(x.float()[None], cos_sin, mask, position_ids=phases)


def verify_boundary_flips(ref, x, visible, picked, logits, positions):
    from transformers.models.hy_v4_flash.modeling_hy_v4_flash import (
        _apply_partial_rotary_pos_emb,
    )

    indexer = ref.compressed_indexer
    x = x.float()[None]
    raw = indexer.token_key_norm(indexer.token_key_projection(x))
    keys = indexer.pool_groups(raw)
    g = keys.shape[1]
    # Absolute rotary offset of 11 above, while grouping follows logical slots.
    phase = (torch.arange(x.shape[1]) + 11)[None, None]
    kg = indexer.rotary_emb(keys, phase[..., : g * 4 : 4], "indexed_attention")
    keys = _apply_partial_rotary_pos_emb(keys.unsqueeze(2), *kg, indexer.rope_dim, 2)
    hidden = x[:, positions]
    q = indexer.query_projection(ref.q_a_layernorm(ref.q_a_proj(hidden))).view(
        1, -1, indexer.num_heads, indexer.head_dim
    )
    qg = indexer.rotary_emb(q, phase[..., positions], "indexed_attention")
    q = _apply_partial_rotary_pos_emb(q, *qg, indexer.rope_dim, 2)
    w = (
        indexer.head_weight_projection(hidden)
        * (indexer.num_heads * indexer.head_dim) ** -0.5
    )
    scores = ((q[0] @ keys[0, :, 0].T).relu() * w[0, :, :, None]).sum(1)
    for row, pos in enumerate(positions.tolist()):
        count = pos // 4
        expected = visible[pos, : count * 4 : 4]
        actual = picked[pos, : count * 4 : 4]
        errors = (logits[row, :count] - scores[row, :count]).abs()
        assert torch.isfinite(errors).all()
        assert errors.norm() / scores[row, :count].norm() < 5e-3
        if not torch.equal(actual, expected):
            assert actual.sum() == expected.sum() == 511
            assert (
                scores[row, :count][expected & ~actual].max()
                - scores[row, :count][actual & ~expected].min()
                <= 2 * errors.max()
            )


def assert_parity(out, expected):
    assert torch.isfinite(out).all()
    comparison = out.float() - expected.float()
    assert comparison.norm() / expected.float().norm() < 5e-3
    torch.testing.assert_close(out.float(), expected.float(), atol=6e-3, rtol=5e-3)


@pytest.mark.parametrize(
    "idx,length,cuts",
    [
        (0, 2048, [1, 3, 4, 259, 2047]),
        (0, 2081, [3, 4, 101, 256, 2048, 2053, 2080]),
        (1, 519, [3, 511, 512, 513]),
    ],
)
@torch.inference_mode()
def test_layer_against_transformers(
    vllm_config, hf_layers, monkeypatch, idx, length, cuts
):
    layers, rotary = hf_layers
    ref = layers[idx]
    model = make_layer(vllm_config, text_config(), idx, length, monkeypatch)
    load_layer(model, ref.state_dict())
    x = torch.randn(length, 32, generator=torch.Generator().manual_seed(607)).half()
    expected, weights = hf_attention(ref, rotary, x, offset=11)
    whole = PagedLayer(model, vllm_config, length)
    select = indexpool.select_tokens
    with patch.object(indexpool, "select_tokens", wraps=select) as called:
        actual = whole.step((x, 0, 11))
    visible = weights[0, 0] > 0
    picked = whole.logical_indices(0, slice(None)).long()
    # Scatter into an extra column for -1 without treating padding as token 0.
    recovered = torch.zeros(length, length + 1, dtype=torch.bool)
    recovered.scatter_(1, picked.masked_fill(picked < 0, length), True)
    recovered = recovered[:, :length]
    if called.call_count:
        (logits, positions, _, _), _ = called.call_args
        assert torch.equal(recovered[:2048], visible[:2048])
        verify_boundary_flips(ref, x, visible, recovered, logits, positions)
        assert (actual.float() - expected[0]).norm() / expected[0].norm() < 5e-3
        expected, _ = hf_attention(ref, rotary, x, offset=11, selected=recovered)
    else:
        assert torch.equal(recovered, visible)
    assert_parity(actual, expected[0])
    if idx == 0:
        pool = model.indexer.k_cache
        first_group = whole.tables[pool.prefix][0, 0]
        closed = pool.kv_cache[first_group, 0].clone()

    paged = PagedLayer(model, vllm_config, length)
    outputs = []
    start = 0
    for end in [*cuts, length]:
        outputs.append(paged.step((x[start:end], start, 11)))
        assert torch.equal(
            paged.logical_indices(0, slice(0, end - start)), picked[start:end]
        )
        if idx == 0 and end in (3, 4):
            first_group = paged.tables[pool.prefix][0, 0]
            if end == 3:
                assert torch.count_nonzero(pool.kv_cache[first_group, 0]) == 0
            else:
                torch.testing.assert_close(pool.kv_cache[first_group, 0], closed)
        start = end
    assert_parity(torch.cat(outputs), actual)

    # The last eight rows sent as one chunk or as one-token decode steps.
    paged = PagedLayer(model, vllm_config, length)
    paged.step((x[:-8], 0, 11))
    decoded = []
    for p in range(length - 8, length):
        decoded.append(paged.step((x[p : p + 1], p, 11)))
        assert torch.equal(paged.logical_indices(0, slice(0, 1)), picked[p : p + 1])
    assert_parity(torch.cat(decoded), actual[-8:])


@torch.inference_mode()
@pytest.mark.parametrize("idx", [0, 1])
def test_tp4_weight_loading_and_output(vllm_config, hf_layers, monkeypatch, idx):
    weights = hf_layers[0][idx].state_dict()
    length = 11
    x = torch.randn(length, 32, generator=torch.Generator().manual_seed(67)).half()
    model = make_layer(vllm_config, text_config(), idx, length, monkeypatch)
    load_layer(model, weights)
    results, head_results, expected_heads = [], [], []
    handle = model.o_proj.register_forward_pre_hook(
        lambda _, args: expected_heads.append(args[0])
    )
    full = PagedLayer(model, vllm_config, length).step((x, 0, 0))
    handle.remove()
    for rank in range(4):
        shard = make_layer(
            vllm_config, text_config(), idx, length, monkeypatch, world=4, rank=rank
        )
        load_layer(shard, weights)
        shard.o_proj.reduce_results = False
        shard.post_proj_norm = None
        handle = shard.o_proj.register_forward_pre_hook(
            lambda _, args: head_results.append(args[0])
        )
        results.append(PagedLayer(shard, vllm_config, length).step((x, 0, 0)))
        handle.remove()
    torch.testing.assert_close(
        torch.cat(head_results, dim=-1), expected_heads[0], atol=0, rtol=0
    )
    reduced = torch.stack(results).float().sum(0).half()
    assert_parity(model.post_proj_norm(reduced), full)


@torch.inference_mode()
def test_mixed_requests_preserve_independent_group_tails(
    vllm_config, hf_layers, monkeypatch
):
    length = 21
    model = make_layer(vllm_config, text_config(), 0, length * 2, monkeypatch)
    load_layer(model, hf_layers[0][0].state_dict())
    rng = torch.Generator().manual_seed(45)
    a, b = torch.randn(2, length, 32, generator=rng).half().unbind()
    pool = model.indexer.k_cache

    def closed_groups(runner, req):
        return pool.kv_cache[runner.tables[pool.prefix][req, 0], : length // 4]

    solo = PagedLayer(model, vllm_config, length)
    expected_a = solo.step((a, 0, 17))
    pool_a = closed_groups(solo, 0).clone()
    solo = PagedLayer(model, vllm_config, length)
    expected_b = solo.step((b, 0, 223))
    pool_b = closed_groups(solo, 0).clone()
    paged = PagedLayer(model, vllm_config, length, requests=2)
    for a0, a1, b0, b1 in [(0, 3, 0, 5), (3, 4, 5, 12), (4, 21, 12, 21)]:
        result = paged.step((a[a0:a1], a0, 17), (b[b0:b1], b0, 223))
        assert_parity(result[: a1 - a0], expected_a[a0:a1])
        assert_parity(result[a1 - a0 :], expected_b[b0:b1])
    torch.testing.assert_close(closed_groups(paged, 0), pool_a, atol=0, rtol=0)
    torch.testing.assert_close(closed_groups(paged, 1), pool_b, atol=0, rtol=0)


def test_window_boundaries():
    rows = window_indices(torch.tensor([510, 511, 512]), 512)
    assert rows[0].tolist() == [*range(511), -1]
    assert rows[1].tolist() == list(range(512))
    assert rows[2].tolist() == list(range(1, 513))


@pytest.mark.parametrize(
    "n_swa,cache_dtype,world,index_int8",
    [
        (0, "auto", 1, False),
        (30, "auto", 1, False),
        (30, "fp8_ds_mla", 1, False),
        (30, "auto", 2, True),
        (30, "fp8_ds_mla", 4, True),
        (30, "int8_ds_mla", 4, False),
    ],
)
def test_scheduler_page_layout(
    vllm_config, monkeypatch, n_swa, cache_dtype, world, index_int8
):
    from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator

    vllm_config.model_config = SimpleNamespace(max_model_len=8192)
    vllm_config.cache_config.cache_dtype = cache_dtype
    vllm_config.kernel_config.qsa_index_int8 = index_int8
    vllm_config.cache_config.gpu_memory_utilization = 0.95
    vllm_config.parallel_config.tensor_parallel_size = 4
    vllm_config.parallel_config.decode_context_parallel_size = world
    monkeypatch.setattr(
        parallel_state, "_DCP", SimpleNamespace(world_size=world, rank_in_group=0)
    )
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = False
    vllm_config.scheduler_config.max_num_batched_tokens = 2048
    vllm_config.scheduler_config.max_num_seqs = 4
    cfg = text_config()
    cfg.kv_lora_rank = 512
    cfg.qk_rope_head_dim = cfg.swa_qk_rope_head_dim = 64
    cfg.compressed_indexer_head_dim = 128
    cfg.layer_types = ["indexed_attention"] * 12 + ["sliding_attention"] * n_swa
    cfg.rope_for_layer = lambda i: {"rope_theta": 1e7 if i < 12 else 1e4}
    for idx in range(12 + n_swa):
        make_layer(vllm_config, cfg, idx, 1, monkeypatch, device="meta")
    layers = vllm_config.compilation_config.static_forward_context
    groups = get_kv_cache_groups(
        vllm_config, {name: layer.spec for name, layer in layers.items()}
    )
    # Use the profiled per-rank KV budget at 0.95 utilization for both layouts.
    cache = get_kv_cache_config_from_groups(vllm_config, groups, int(2.9 * (1 << 30)))
    if n_swa == 30 and world == 1:
        tokens = int(8192 * get_max_concurrency_for_kv_cache_config(vllm_config, cache))
        expected = (1407, 174638) if cache_dtype == "fp8_ds_mla" else (833, 103392)
        assert (cache.num_blocks, tokens) == expected
        print(f"TP4 {cache_dtype}: {cache.num_blocks} pool blocks, {tokens} tokens")
    scheduler_cache = generate_scheduler_kv_cache_config([cache])
    vllm_config.cache_config.enable_prefix_caching = True
    scheduling, hashing = resolve_kv_cache_block_sizes(scheduler_cache, vllm_config)
    assert scheduling == 256
    assert hashing == 4
    coordinator = HybridKVCacheCoordinator(
        scheduler_cache,
        8192,
        2048,
        False,
        True,
        False,
        world,
        1,
        hashing,
    )
    assert len(set(name for group in groups for name in group.layer_names)) == len(
        layers
    )
    assert (
        sum(isinstance(layer.spec, SlidingWindowMLASpec) for layer in layers.values())
        == n_swa
    )
    ring_groups = [
        i for i, group in enumerate(groups) if not group.kv_cache_spec.prefix_cacheable
    ]
    assert len(ring_groups) == 1
    ring = coordinator.single_type_managers[ring_groups[0]]
    assert len(ring.allocate_new_blocks("request", 2053, 2053)) == 1
    assert ring.allocate_new_blocks("request", 2081, 2081) == []
    # Allocate just two real allocator strides, then check each owner can bind.
    for tensor in cache.kv_cache_tensors:
        stride = tensor.size // cache.num_blocks
        raw = torch.empty(stride * 2, dtype=torch.int8)
        for name in tensor.shared_by:
            layer = layers[name]
            spec = layer.spec
            page = (
                compressed_kernel_block_size(spec)
                if spec.storage_block_size != spec.block_size
                else spec.block_size
            )
            shape = layer.backend.get_kv_cache_shape(
                2 * spec.storage_block_size // page,
                page,
                1,
                spec.head_size,
                spec.layout_cache_dtype(cache_dtype),
            )
            layer.bind_kv_cache(
                bind_attention_cache(
                    raw,
                    shape=shape,
                    dtype=spec.dtype,
                    page_size_bytes=spec.page_size_bytes,
                    scheduler_block_size=spec.storage_block_size,
                    kernel_block_size=page,
                    block_dim=0,
                )
            )
            assert layer.kv_cache.shape == shape
            assert layer.kv_cache.stride(0) * layer.kv_cache.element_size() == stride
            if world > 1:
                replicated = isinstance(
                    spec, (CircularBufferSpec, SlidingWindowMLASpec)
                )
                assert spec.dcp_sharded == (not replicated)
                assert spec.block_size == (
                    4 if isinstance(spec, CircularBufferSpec) else 256 // world
                )
                if spec.storage_block_size != spec.block_size:
                    assert page == 64 // world
            if isinstance(spec, CircularBufferSpec):
                assert spec.dtype == torch.float32
            elif cache_dtype in ("fp8_ds_mla", "int8_ds_mla") and name.endswith(
                ".attn"
            ):
                packed = {"fp8_ds_mla": torch.uint8, "int8_ds_mla": torch.int8}
                assert spec.dtype == packed[cache_dtype]
                assert shape[-1] == 656
                assert spec.real_page_size_bytes == spec.block_size * 656
            elif index_int8 and name.endswith(".k_cache"):
                # INT8 IndexPool rows: 128 codes and one FP32 scale.
                assert spec.dtype == torch.int8
                assert shape[-1] == 132
            else:
                assert spec.dtype == torch.float16


@pytest.mark.parametrize("world", [1, 4])
def test_dfly2_ring_keeps_hash_block_size(vllm_config, monkeypatch, world):
    """The verify-block raw ring (16 rows for five drafts) must not change the
    scheduler block size or reject an explicit 8-token prefix hash."""
    vllm_config.model_config = SimpleNamespace(max_model_len=8192)
    vllm_config.cache_config.cache_dtype = "fp8_ds_mla"
    vllm_config.cache_config.enable_prefix_caching = True
    vllm_config.cache_config.hash_block_size = 8
    vllm_config.parallel_config.tensor_parallel_size = 4
    vllm_config.parallel_config.decode_context_parallel_size = world
    monkeypatch.setattr(
        parallel_state, "_DCP", SimpleNamespace(world_size=world, rank_in_group=0)
    )
    monkeypatch.setattr(
        vllm_config, "speculative_config", SimpleNamespace(num_speculative_tokens=5)
    )
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = False
    vllm_config.scheduler_config.max_num_batched_tokens = 2048
    vllm_config.scheduler_config.max_num_seqs = 4
    cfg = text_config()
    cfg.kv_lora_rank = 512
    cfg.qk_rope_head_dim = cfg.swa_qk_rope_head_dim = 64
    cfg.compressed_indexer_head_dim = 128
    cfg.layer_types = ["indexed_attention"] * 2 + ["sliding_attention"] * 2
    cfg.rope_for_layer = lambda i: {"rope_theta": 1e7 if i < 2 else 1e4}
    for idx in range(4):
        make_layer(vllm_config, cfg, idx, 1, monkeypatch, device="meta")
    # The drafts only size the ring; the grouping below needs no drafter.
    vllm_config.speculative_config = None
    layers = vllm_config.compilation_config.static_forward_context
    groups = get_kv_cache_groups(
        vllm_config, {name: layer.spec for name, layer in layers.items()}
    )
    cache = get_kv_cache_config_from_groups(vllm_config, groups, 1 << 30)
    scheduler_cache = generate_scheduler_kv_cache_config([cache])
    assert resolve_kv_cache_block_sizes(scheduler_cache, vllm_config) == (256, 8)
    rings = [layer.spec for layer in layers.values()]
    assert any(
        isinstance(spec, CircularBufferSpec) and spec.block_size == 16 for spec in rings
    )


def hy4_groups(vllm_config, monkeypatch, world, cache_dtype, drafts, *, prefix="model"):
    """KV cache groups of the full layer stack (12 DSA + 30 SWA layers)."""
    vllm_config.model_config = SimpleNamespace(
        max_model_len=131072,
        original_max_model_len=131072,
        get_num_attention_heads=lambda parallel: 16,
    )
    vllm_config.cache_config.cache_dtype = cache_dtype
    vllm_config.parallel_config.tensor_parallel_size = 4
    vllm_config.parallel_config.decode_context_parallel_size = world
    monkeypatch.setattr(
        parallel_state, "_DCP", SimpleNamespace(world_size=world, rank_in_group=0)
    )
    monkeypatch.setattr(
        vllm_config,
        "speculative_config",
        SimpleNamespace(num_speculative_tokens=drafts) if drafts else None,
    )
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = False
    vllm_config.scheduler_config.max_num_batched_tokens = 2048
    vllm_config.scheduler_config.max_num_seqs = 8
    cfg = text_config()
    cfg.kv_lora_rank = 512
    cfg.qk_rope_head_dim = cfg.swa_qk_rope_head_dim = 64
    cfg.compressed_indexer_head_dim = 128
    cfg.layer_types = ["indexed_attention"] * 12 + ["sliding_attention"] * 30
    cfg.rope_for_layer = lambda i: {"rope_theta": 1e7 if i < 12 else 1e4}
    vllm_config.model_config.hf_text_config = cfg
    for idx in range(42):
        make_layer(vllm_config, cfg, idx, 1, monkeypatch, device="meta", prefix=prefix)
    # The drafts only size the ring; the grouping below needs no drafter.
    vllm_config.speculative_config = None
    layers = vllm_config.compilation_config.static_forward_context
    specs = {name: layer.spec for name, layer in layers.items()}
    return specs, get_kv_cache_groups(vllm_config, specs)


@pytest.mark.parametrize(
    "world,cache_dtype,drafts,ring_in_state",
    [
        (4, "fp8_ds_mla", 5, True),
        (4, "int8_ds_mla", 0, False),
        (1, "fp8_ds_mla", 5, False),
    ],
)
def test_long_context_state_segment(
    vllm_config, monkeypatch, world, cache_dtype, drafts, ring_in_state
):
    """The long-context mode moves the sliding-window groups (and a ring too
    large for its index page) into the state segment, so their pages are no
    longer padded to the main K/V + index page."""
    specs, groups = hy4_groups(vllm_config, monkeypatch, world, cache_dtype, drafts)
    # The GPU-placement plan still sizes a hot pool for admission, so give it
    # room; the real budget question belongs to the host placement.
    budget = 12 << 30
    unified = get_kv_cache_config_from_groups(vllm_config, groups, budget)
    vllm_config.kernel_config.long_context_kv = LongContextKVConfig(
        enabled=True, main_kv_placement="gpu", host_pool_gib=64.0
    )
    if drafts:
        vllm_config.speculative_config = SimpleNamespace(
            method="dfly2",
            use_dflash=lambda: False,
            use_dflash_family=lambda: False,
            use_eagle=lambda: False,
            uses_draft_model=lambda: False,
            num_speculative_tokens=drafts,
        )
    (cache,) = get_kv_cache_configs(vllm_config, [specs], [budget])
    plan = cache.long_context_plan
    segments = cache.block_segments
    assert plan is not None and segments is not None and plan.main_kv_on_gpu

    def pages(group, ratio=None):
        return {
            s.page_size_bytes
            for s in group.kv_cache_spec.kv_cache_specs.values()
            if ratio is None or (s.compress_ratio > 1) == ratio
        }

    main, *swa, ring = cache.kv_cache_groups
    (main_page,) = pages(main, ratio=False)
    (index_page,) = pages(main, ratio=True)
    (ring_page,) = pages(ring)
    assert len(swa) == 3 and {len(g.layer_names) for g in swa} == {10}
    assert all(pages(g) == {main_page} for g in swa)
    # The ring shares its index page when it fits; the DCP4 DFly2 ring (16
    # raw keys) does not, so it moves to the state segment.
    assert (ring_page > index_page) == ring_in_state
    assert list(segments.group_segments) == [HISTORY_SEGMENT] + [STATE_SEGMENT] * 3 + [
        STATE_SEGMENT if ring_in_state else HISTORY_SEGMENT
    ]

    # A state block holds one unpadded page per sliding-window layer index
    # (the three groups share each tensor); a moved ring shares those tensors
    # when its page matches, else it gets its own.
    if not ring_in_state:
        state_block = 10 * main_page
    elif ring_page == main_page:
        state_block = 12 * main_page
    else:
        state_block = 10 * main_page + 12 * ring_page
    assert plan.geometry.state_bytes_per_block == state_block
    assert plan.history_bytes_per_block == 12 * (main_page + index_page)
    # The unified pool pads every sliding-window block to the history page.
    assert unified_block_bytes(unified) == plan.history_bytes_per_block
    assert state_block < plan.history_bytes_per_block

    # Every layer is in exactly one tensor, sized for its own segment.
    owners = Counter(name for t in cache.kv_cache_tensors for name in t.shared_by)
    assert set(owners) == set(specs) and set(owners.values()) == {1}
    by_layer = {
        name: (group_id, group.kv_cache_spec.kv_cache_specs[name])
        for group_id, group in enumerate(cache.kv_cache_groups)
        for name in group.layer_names
    }
    for tensor in cache.kv_cache_tensors:
        for name in tensor.shared_by:
            group_id, spec = by_layer[name]
            assert tensor.num_blocks == cache.group_num_blocks(group_id)
            assert tensor.size == spec.page_size_bytes * tensor.num_blocks


def test_long_context_sliding_capacity_dcp4_fp8(vllm_config, monkeypatch):
    specs, _ = hy4_groups(vllm_config, monkeypatch, 4, "fp8_ds_mla", 5)
    vllm_config.scheduler_config.max_num_batched_tokens = 4096
    vllm_config.scheduler_config.async_scheduling = False
    vllm_config.kernel_config.long_context_kv = LongContextKVConfig(
        enabled=True, main_kv_placement="gpu", host_pool_gib=64.0
    )
    vllm_config.speculative_config = SimpleNamespace(
        method="dfly2",
        use_dflash=lambda: False,
        use_dflash_family=lambda: False,
        use_eagle=lambda: False,
        uses_draft_model=lambda: False,
        num_speculative_tokens=5,
    )
    (cache,) = get_kv_cache_configs(vllm_config, [specs], [12 << 30])
    plan = cache.long_context_plan
    geo = plan.geometry
    assert geo.state_blocks_per_request == 3 * 73 + 1
    assert plan.state_blocks == 8 * (3 * 10 + 1) + 3 * (64 + 7) == 461
    assert plan.max_concurrency(geo.max_model_len)["GPU state segment"] >= 8


def unified_block_bytes(cache) -> int:
    return sum(t.size for t in cache.kv_cache_tensors) // cache.num_blocks


@torch.inference_mode()
def test_page_aligned_prefix_reuse(vllm_config, hf_layers, monkeypatch):
    prefix, length = 2048, 2061
    cfg = text_config()
    x = torch.randn(length, 32, generator=torch.Generator().manual_seed(92)).half()
    vllm_config.model_config = SimpleNamespace(max_model_len=4096)
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = False
    models = [make_layer(vllm_config, cfg, i, length, monkeypatch) for i in range(2)]
    for i, model in enumerate(models):
        load_layer(model, hf_layers[0][i].state_dict())
    # Compare against the same split without a cache hit, so the batch shapes match.
    expected = []
    for model in models:
        cold = PagedLayer(model, vllm_config, length)
        cold.step((x[:prefix], 0, 0))
        expected.append(cold.step((x[prefix:], prefix, 0)))
    owners = vllm_config.compilation_config.static_forward_context
    groups = get_kv_cache_groups(
        vllm_config, {name: layer.spec for name, layer in owners.items()}
    )
    cache = get_kv_cache_config_from_groups(vllm_config, groups, 2 << 20)
    manager = KVCacheManager(
        generate_scheduler_kv_cache_config([cache]),
        max_model_len=4096,
        max_in_flight_tokens=2048,
        hash_block_size=256,
        enable_caching=True,
    )
    paged = [PagedLayer(model, vllm_config, length) for model in models]
    for tensor in cache.kv_cache_tensors:
        raw = torch.zeros(tensor.size, dtype=torch.int8)
        for name in tensor.shared_by:
            owner = owners[name]
            spec = owner.spec
            page = (
                compressed_kernel_block_size(spec)
                if spec.storage_block_size != spec.block_size
                else spec.block_size
            )
            shape = (
                cache.num_blocks * spec.storage_block_size // page,
                page,
                spec.head_size,
            )
            owner.bind_kv_cache(
                bind_attention_cache(
                    raw,
                    shape=shape,
                    dtype=spec.dtype,
                    page_size_bytes=spec.page_size_bytes,
                    scheduler_block_size=spec.storage_block_size,
                    kernel_block_size=page,
                    block_dim=0,
                )
            )
    init_none_hash(sha256)
    hasher = get_request_block_hasher(256, sha256)
    first = Request(
        "first",
        list(range(prefix)),
        SamplingParams(max_tokens=1),
        None,
        block_hasher=hasher,
    )
    assert manager.allocate_slots(first, prefix) is not None
    group_by_owner = {
        name: i for i, group in enumerate(groups) for name in group.layer_names
    }

    def set_tables(request, runner):
        block_ids = manager.get_block_ids(request.request_id)
        for owner in runner.owners:
            runner.tables[owner.prefix] = torch.tensor(
                [block_ids[group_by_owner[owner.prefix]]], dtype=torch.int32
            )

    for runner in paged:
        set_tables(first, runner)
        runner.step((x[:prefix], 0, 0))
    manager.free(first)
    second = Request(
        "second",
        list(range(length)),
        SamplingParams(max_tokens=1),
        None,
        block_hasher=hasher,
    )
    blocks, hit = manager.get_computed_blocks(second)
    assert hit == prefix
    ring_gid = group_by_owner[models[0].indexer.tail_cache.prefix]
    assert not blocks.blocks[ring_gid]
    assert manager.allocate_slots(second, length - hit, hit, blocks) is not None
    for runner, target in zip(paged, expected):
        set_tables(second, runner)
        result = runner.step((x[prefix:], prefix, 0))
        torch.testing.assert_close(result, target, rtol=0, atol=0)


@pytest.mark.skipif(
    not current_platform.is_cuda() or not torch.accelerator.is_available(),
    reason="CUDA required",
)
@pytest.mark.parametrize("heads,width", [(8, 2048), (16, 512)])
def test_cuda_latent_aggregation(heads, width):
    from vllm import _custom_ops as ops
    from vllm.models.hy_v4_flash.sm70.kernels import paged_attention_torch

    torch.manual_seed(23)
    q = torch.randn(4, heads, 576, device="cuda").half()
    # Include an unscaled QK logit beyond FP16 range and non-zero sinks.
    q[0, :, :512].fill_(40)
    latent = torch.randn(width, 512, device="cuda").half()
    latent[0].fill_(40)
    rotary = torch.randn(width, 64, device="cuda").half()
    sinks = torch.linspace(-2, 5, heads, device="cuda")
    slots = torch.arange(width, device="cuda").reshape(-1, 64).flip(0).flatten()
    cache = torch.zeros(width // 64, 65, 576, device="cuda", dtype=torch.float16)[
        :, :64
    ]
    ops.concat_and_cache_mla(latent, rotary, cache, slots, "auto", sinks[:1])
    torch.testing.assert_close(
        cache[slots // 64, slots % 64], torch.cat((latent, rotary), -1), atol=0, rtol=0
    )
    indices = slots.int().expand(4, -1).contiguous()
    counts = torch.tensor([1, width, width - 3, 511], dtype=torch.int32, device="cuda")
    expected = paged_attention_torch(
        q.cpu(), cache.cpu(), indices.cpu(), counts.cpu(), sinks.cpu(), 1 / 16, 512
    )
    actual = paged_attention(q, cache, indices, counts, sinks, 1 / 16, 512)
    assert_parity(actual.cpu(), expected)


@pytest.mark.skipif(
    not current_platform.is_cuda() or not torch.accelerator.is_available(),
    reason="CUDA required",
)
def test_cuda_weighted_pool_scores():
    torch.manual_seed(41)
    query = torch.randn(7, 16, 128, device="cuda").half()
    weights = torch.randn(7, 16, device="cuda") / 32
    pool = torch.randn(9, 65, 128, device="cuda").half()[:, :64]
    table = torch.tensor([8, 2, 6, 0, 4, 3, 1, 5, 7], device="cuda", dtype=torch.int32)
    groups = torch.arange(522)
    keys = pool.cpu()[table.cpu()[groups // 64], groups % 64].float()
    expected = ((query.cpu().float() @ keys.T).relu() * weights.cpu()[..., None]).sum(1)
    expected.masked_fill_(groups >= (2054 + torch.arange(7)[:, None]) // 4, -torch.inf)
    actual = index_scores(query, weights, pool, table, 2054, 522, 4, 1)
    torch.testing.assert_close(actual.cpu(), expected, rtol=2e-3, atol=1e-4)


@pytest.mark.parametrize(
    "query_len,is_prefilling,decode",
    [
        (1, [True], False),
        (6, [True], False),
        (1, [False, True], False),
        (6, [False, True], False),
        (1, [False], True),
        (6, [False], True),
    ],
)
def test_mrv2_decode_metadata_uses_prefill_phase(
    vllm_config, query_len, is_prefilling, decode
):
    device = torch.device("cpu")
    vllm_config.speculative_config = SimpleNamespace(num_speculative_tokens=5)
    state = HYV4FlashModelState.__new__(HYV4FlashModelState)
    state.model_config = SimpleNamespace(hf_text_config=HYV4FlashConfig())
    spec = MLAAttentionSpec(
        block_size=256, num_kv_heads=1, head_size=576, dtype=torch.float16
    )
    layer_names = ["attn"]
    group = AttentionGroup(FlashSparseBackend, layer_names, spec, 0)
    group.create_metadata_builders(vllm_config, device)
    kv_cache = KVCacheConfig(3, [], [KVCacheGroupSpec(layer_names, spec)])
    num_reqs = len(is_prefilling)
    num_tokens = num_reqs * query_len
    batch = InputBatch.make_dummy(
        num_reqs, num_tokens, InputBuffers(num_reqs, num_tokens, device)
    )
    batch.is_dummy_batch = False
    batch.is_prefilling_np[:] = is_prefilling
    batch.seq_lens[~torch.from_numpy(batch.is_prefilling_np)] += 32
    batch.seq_lens_cpu_upper_bound = batch.seq_lens.clone()
    metadata = state.prepare_attn(
        batch,
        CUDAGraphMode.NONE,
        (torch.arange(1, num_reqs + 1, dtype=torch.int32)[:, None],),
        torch.arange(num_tokens, dtype=torch.int64)[None, :],
        [[group]],
        kv_cache,
    )
    assert metadata["attn"].decode is decode


@pytest.mark.parametrize("world", [1, 2, 4])
def test_decode_metadata_reuses_runner_buffers(vllm_config, world):
    from vllm.models.hy_v4_flash.sm70.cache import FlashMetadataBuilder

    vllm_config.parallel_config.decode_context_parallel_size = world
    spec = MLAAttentionSpec(
        block_size=256 // world,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.float16,
        dcp_sharded=world > 1,
    )
    builder = FlashMetadataBuilder(spec, ["attn"], vllm_config, torch.device("cpu"))
    assert builder.get_cudagraph_support(vllm_config, spec) == (
        AttentionCGSupport.UNIFORM_BATCH
    )
    starts = torch.arange(4, dtype=torch.int32)
    lengths = torch.ones(3, dtype=torch.int32)
    table = torch.zeros(3, 10, dtype=torch.int32)
    slots = torch.full((3,), -1, dtype=torch.int64)
    common = CommonAttentionMetadata(
        query_start_loc=starts,
        query_start_loc_cpu=starts,
        seq_lens=lengths,
        num_reqs=3,
        num_actual_tokens=3,
        max_query_len=1,
        max_seq_len=2304,
        block_table_tensor=table,
        slot_mapping=slots,
        is_dummy_batch=True,
    )
    # Exercise the CUDA decode branch with CPU storage and no host reads.
    with (
        patch.object(torch.Tensor, "is_cuda", True),
        patch.object(torch.Tensor, "tolist", side_effect=AssertionError),
        patch.object(torch.Tensor, "item", side_effect=AssertionError),
    ):
        captured = builder.build_for_cudagraph_capture(common)
    assert captured.decode and captured.num_actual_tokens == 3
    assert not captured.spans
    for rows, batch_lens in [(3, [2049, 512, 0]), (2, [520, 0])]:
        valid = len(batch_lens) - 1
        starts[valid + 1 :].fill_(valid)
        lengths[:rows].copy_(torch.tensor(batch_lens))
        table[:valid, 0].fill_(7)
        slots[:valid].fill_(7 * spec.block_size)
        table[valid:].zero_()
        slots[valid:].fill_(-1)
        step = common.replace(
            query_start_loc=starts[: rows + 1],
            query_start_loc_cpu=starts[: rows + 1],
            seq_lens=lengths[:rows],
            block_table_tensor=table[:rows],
            slot_mapping=slots[:rows],
            num_reqs=rows,
            num_actual_tokens=rows,
            max_seq_len=max(batch_lens),
            is_dummy_batch=False,
        )
        with (
            patch.object(torch.Tensor, "is_cuda", True),
            patch.object(torch.Tensor, "tolist", side_effect=AssertionError),
            patch.object(torch.Tensor, "item", side_effect=AssertionError),
        ):
            replay = builder.build(0, step)
        assert replay.decode and not replay.spans
        for field in ("seq_lens", "query_start_loc", "block_table", "slot_mapping"):
            assert (
                getattr(replay, field).data_ptr() == getattr(captured, field).data_ptr()
            )
        assert replay.num_actual_tokens == rows
        assert replay.seq_lens[-1] == 0
        assert replay.query_start_loc[-1] == replay.query_start_loc[-2]
        assert replay.slot_mapping[-1] == -1
        assert replay.block_table[-1].eq(0).all()
    one_token_prefill = common.replace(
        seq_lens_cpu_upper_bound=lengths,
        is_dummy_batch=False,
        is_prefilling=torch.tensor([True, False, False]),
    )
    assert not builder.build(0, one_token_prefill).decode


@pytest.mark.skipif(
    not current_platform.is_cuda() or not torch.accelerator.is_available(),
    reason="CUDA required",
)
@pytest.mark.parametrize("cache_dtype", ["auto", "fp8_ds_mla", "int8_ds_mla"])
@torch.inference_mode()
def test_cuda_decode_graph_replays_eager(
    vllm_config, monkeypatch, workspace_init, cache_dtype
):
    config = text_config()
    config.qk_rope_head_dim = config.swa_qk_rope_head_dim = 16
    vllm_config.cache_config.cache_dtype = cache_dtype
    prefixes: tuple[int, ...] = (2051, 512)
    requests: tuple[tuple[int, ...], ...] = ((0, 1), (1,))
    if cache_dtype != "auto":
        config.kv_lora_rank = 512
        config.qk_rope_head_dim = config.swa_qk_rope_head_dim = 64
        config.compressed_indexer_head_dim = 128
        config.num_attention_heads = 8
        config.swa_num_attention_heads = 16
        prefixes = (2047, 2051, 510, 511)
        requests = ((1, 2, 3, 0), (3,))
    vllm_config.model_config = SimpleNamespace(
        max_model_len=2304, hf_text_config=config
    )
    device = torch.device("cuda")
    rows = 4
    torch.manual_seed(79)
    layers = [
        PagedLayer(
            make_layer(
                vllm_config, config, idx, sum(prefixes), monkeypatch, device=device
            ),
            vllm_config,
            2304,
            requests=rows,
        )
        for idx in range(2)
    ]
    _check_cuda_decode_graph(vllm_config, config, layers, prefixes, {rows: requests})


def _check_cuda_decode_graph(vllm_config, config, layers, prefixes, replay_batches):
    from vllm.v1.worker.workspace import lock_workspace

    device = layers[0].device
    rows = max(replay_batches)
    world = vllm_config.parallel_config.decode_context_parallel_size
    for paged in layers:
        for weight in paged.layer.parameters():
            weight.normal_(std=0.15)
        paged.step(
            *(
                (torch.randn(n, config.hidden_size, device=device).half(), 0, 0)
                for n in prefixes
            )
        )

    owners = [owner for paged in layers for owner in paged.owners]
    initial = [owner.kv_cache.clone() for owner in owners]
    starts = torch.empty(rows + 1, dtype=torch.int32)
    starts_gpu = torch.empty_like(starts, device=device)
    lengths = torch.empty(rows, dtype=torch.int32, device=device)
    positions = torch.empty(rows, dtype=torch.int64, device=device)
    inputs = torch.randn(rows, config.hidden_size, device=device).half()
    tables = {
        owner.prefix: paged.tables[owner.prefix]
        for paged in layers
        for owner in paged.owners
    }
    stable_tables = {name: torch.empty_like(table) for name, table in tables.items()}
    slots = {
        owner.prefix: torch.empty(rows, dtype=torch.int64, device=device)
        for owner in owners
    }
    builders = {
        owner.prefix: owner.backend.get_builder_cls()(
            owner.spec, [owner.prefix], vllm_config, device
        )
        for owner in owners
    }

    def stage(requests, batch_size, dummy=False):
        starts.copy_(
            torch.arange(rows + 1).clamp_max(batch_size if dummy else len(requests))
        )
        starts_gpu.copy_(starts)
        lengths.fill_(1 if dummy else 0)
        positions.zero_()
        for row, req in enumerate(requests):
            lengths[row] = prefixes[req] + 1
            positions[row] = prefixes[req]
        metadata = {}
        for owner in owners:
            name = owner.prefix
            table = stable_tables[name][:batch_size]
            table.zero_()
            slots[name].fill_(-1)
            for row, req in enumerate(requests):
                table[row].copy_(tables[name][req])
                if name in main_prefixes:
                    page = owner.kv_cache.shape[1]
                    pos = prefixes[req]
                    if owner.spec.dcp_sharded:
                        if pos % world != parallel_state.get_dcp_group().rank_in_group:
                            continue
                        pos //= world
                    slots[name][row].copy_(table[row, pos // page] * page + pos % page)
            common = CommonAttentionMetadata(
                query_start_loc=starts_gpu[: batch_size + 1],
                query_start_loc_cpu=starts[: batch_size + 1],
                seq_lens=lengths[:batch_size],
                num_reqs=batch_size,
                num_actual_tokens=batch_size,
                max_query_len=1,
                max_seq_len=max(
                    (prefixes[req] + 1 for req in requests),
                    default=vllm_config.model_config.max_model_len,
                ),
                block_table_tensor=table,
                slot_mapping=slots[name][:batch_size],
                is_dummy_batch=dummy,
            )
            builder = builders[name]
            metadata[name] = (
                builder.build_for_cudagraph_capture(common)
                if dummy
                else builder.build(0, common)
            )
        return metadata

    def forward(metadata, batch_size):
        with set_forward_context(metadata, vllm_config):
            return tuple(
                paged.layer(positions[:batch_size], inputs[:batch_size])
                for paged in layers
            )

    main_prefixes = {paged.layer.attn.prefix for paged in layers}
    positions.zero_()
    forward(None, rows)
    lock_workspace()
    for batch_size, replay_requests in replay_batches.items():
        expected_steps = []
        for requests in replay_requests:
            eager = forward(stage(requests, batch_size), batch_size)
            expected_caches = [owner.kv_cache.clone() for owner in owners]
            expected_steps.append((requests, eager, expected_caches))
            for owner, before in zip(owners, initial):
                owner.kv_cache.copy_(before)

        dummy = stage((), batch_size, dummy=True)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            forward(dummy, batch_size)
        torch.cuda.current_stream().wait_stream(stream)
        capture = (
            parallel_state.graph_capture(
                device, parallel_state.GraphCaptureContext(stream)
            )
            if world > 1
            else nullcontext()
        )
        graph = torch.cuda.CUDAGraph()
        with capture, torch.cuda.graph(graph, stream=stream):
            captured = forward(dummy, batch_size)
        torch.cuda.current_stream().wait_stream(stream)
        for owner, before in zip(owners, initial):
            assert torch.equal(
                owner.kv_cache.view(torch.uint8), before.view(torch.uint8)
            )

        for requests, eager, expected_caches in expected_steps:
            metadata = stage(requests, batch_size)
            graph.replay()
            for actual, expected in zip(captured, eager):
                assert torch.isfinite(expected).all()
                assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
            for paged in layers:
                layer = paged.layer
                pad = slice(len(requests), batch_size)
                local_width = layer.width // layer.dcp_world
                assert layer.topk_indices_buffer[pad, :local_width].eq(-1).all()
                counts = metadata[layer.attn.prefix].counts
                assert counts[pad].eq(0).all()
                expected_counts = [
                    min(prefixes[req] + 1, layer.width) for req in requests
                ]
                expected_counts = [
                    (n + layer.dcp_world - 1 - layer.dcp_rank) // layer.dcp_world
                    for n in expected_counts
                ]
                assert counts[: len(requests)].tolist() == expected_counts
            for owner, before, expected in zip(owners, initial, expected_caches):
                assert torch.equal(
                    owner.kv_cache.view(torch.uint8), expected.view(torch.uint8)
                )
                pages_per_block = (
                    owner.spec.storage_block_size // owner.kv_cache.shape[1]
                )
                assert torch.equal(
                    owner.kv_cache[:pages_per_block], before[:pages_per_block]
                )
                owner.kv_cache.copy_(before)


@torch.inference_mode()
def _cuda_hy4_dcp_worker(rank, world, cache_dtype, rendezvous, check):
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    device = torch.device("cuda", rank)
    torch.accelerator.set_device_index(rank)
    parallel_config = ParallelConfig(
        tensor_parallel_size=4, decode_context_parallel_size=world
    )
    vc = VllmConfig(
        device_config=DeviceConfig(device=device), parallel_config=parallel_config
    )
    with set_current_vllm_config(vc):
        parallel_state.init_distributed_environment(
            world_size=parallel_config.world_size,
            rank=rank,
            local_rank=rank,
            distributed_init_method=rendezvous,
        )
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=parallel_config.tensor_parallel_size,
            decode_context_model_parallel_size=parallel_config.decode_context_parallel_size,
        )
    init_workspace_manager(device)
    try:
        check(rank, world, cache_dtype, device)
    finally:
        reset_workspace_manager()
        parallel_state.destroy_model_parallel()
        parallel_state.destroy_distributed_environment()


def _check_cuda_hy4_dcp(rank, world, cache_dtype, device):
    from vllm.v1.worker.workspace import lock_workspace

    config = text_config()
    config.num_attention_heads = 32
    config.kv_lora_rank = 512
    config.qk_rope_head_dim = config.swa_qk_rope_head_dim = 64
    config.compressed_indexer_num_attention_heads = 16
    config.compressed_indexer_head_dim = 128
    torch.manual_seed(45)
    batches = [
        ((2047, 0), (1, 0)),
        ((3, 2047), (1, 1)),  # Mixed prefill and decode, closing the old ring.
        ((1, 2050), (1, 2)),
        ((1, 2051), (1, 3)),  # Group close also occurs on the decode path.
    ]
    inputs = [
        tuple(
            (torch.randn(n, config.hidden_size, device=device).half(), p, 0)
            for n, p in batch
        )
        for batch in batches
    ]
    reference: list[torch.Tensor] = []
    actual: list[torch.Tensor] = []
    weights = None
    for size, results in ((1, reference), (world, actual)):
        vc = VllmConfig(device_config=DeviceConfig(device=device))
        vc.parallel_config.decode_context_parallel_size = size
        vc.model_config = SimpleNamespace(max_model_len=2304, hf_text_config=config)
        vc.cache_config.cache_dtype = cache_dtype
        vc.scheduler_config.max_num_seqs = 2
        with (
            set_current_vllm_config(vc),
            set_default_torch_dtype(torch.float16),
            device,
        ):
            indices = torch.empty(2048, 2048, dtype=torch.int32)
            sparse = HYV4FlashAttention(
                vc, config, 0, indices, "model.layers.0.self_attn"
            )
            swa = HYV4FlashAttention(vc, config, 1, indices, "model.layers.1.self_attn")
        if weights is None:
            for weight in sparse.parameters():
                weight.normal_(std=0.12)
            sparse.q_b_proj.weight.add_(rank * 0.03)
            sparse.learnable_sink_param.add_(rank * 0.25)
            weights = sparse.state_dict()
        else:
            sparse.load_state_dict(weights)
        if size > 1:
            with set_forward_context(None, vc):
                dummy = torch.cat([x for x, _, _ in inputs[0]])
                sparse(torch.arange(len(dummy), device=device), dummy)
            lock_workspace()
        paged = PagedLayer(sparse, vc, 2304, requests=2, swa=swa)
        for batch in inputs:
            results.append(paged.step(*batch))
    for out, expected in zip(actual, reference):
        torch.testing.assert_close(out, expected, rtol=2e-2, atol=2e-3)


@pytest.mark.skipif(
    not current_platform.is_cuda() or torch.accelerator.device_count() < 4,
    reason="TP4 requires four CUDA GPUs",
)
@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("cache_dtype", ["auto", "fp8_ds_mla", "int8_ds_mla"])
def test_cuda_hy4_dcp_matches_tp4_eager(world, cache_dtype, tmp_path):
    torch.multiprocessing.spawn(
        _cuda_hy4_dcp_worker,
        args=(
            world,
            cache_dtype,
            (tmp_path / "rendezvous").as_uri(),
            _check_cuda_hy4_dcp,
        ),
        nprocs=4,
    )


def _check_cuda_hy4_dcp_graph(rank, world, cache_dtype, device):
    config = text_config()
    config.num_attention_heads = 32
    config.swa_num_attention_heads = 64
    config.kv_lora_rank = 512
    config.qk_rope_head_dim = config.swa_qk_rope_head_dim = 64
    config.compressed_indexer_num_attention_heads = 16
    config.compressed_indexer_head_dim = 128
    vc = VllmConfig(device_config=DeviceConfig(device=device))
    vc.parallel_config.decode_context_parallel_size = world
    vc.model_config = SimpleNamespace(max_model_len=2304, hf_text_config=config)
    vc.cache_config.cache_dtype = cache_dtype
    vc.scheduler_config.max_num_seqs = 4
    prefixes = (2047, 2051, 510, 511)
    torch.manual_seed(79)
    with (
        set_current_vllm_config(vc),
        set_default_torch_dtype(torch.float16),
        device,
    ):
        layers = [
            PagedLayer(
                HYV4FlashAttention(
                    vc,
                    config,
                    idx,
                    torch.empty(sum(prefixes), 2048, dtype=torch.int32),
                    f"model.layers.{idx}.self_attn",
                ),
                vc,
                2304,
                requests=4,
            )
            for idx in range(2)
        ]
    _check_cuda_decode_graph(
        vc,
        config,
        layers,
        prefixes,
        {1: ((0,), (1,)), 2: ((2, 3), (1, 0)), 4: ((1, 2, 3, 0), (3,))},
    )


@pytest.mark.skipif(
    not current_platform.is_cuda() or torch.accelerator.device_count() < 4,
    reason="TP4 requires four CUDA GPUs",
)
@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("cache_dtype", ["auto", "fp8_ds_mla", "int8_ds_mla"])
def test_cuda_hy4_dcp_graph_replays_eager(world, cache_dtype, tmp_path):
    torch.multiprocessing.spawn(
        _cuda_hy4_dcp_worker,
        args=(
            world,
            cache_dtype,
            (tmp_path / "rendezvous").as_uri(),
            _check_cuda_hy4_dcp_graph,
        ),
        nprocs=4,
    )


@torch.inference_mode()
@pytest.mark.parametrize("accepted", [1, 2, 3, 4])
def test_rejected_verify_tail_keeps_reopened_group(
    vllm_config, hf_layers, monkeypatch, accepted
):
    """A verify block that closes a group and is then rejected must leave the
    reopened group's earlier members in the raw ring."""
    length = 21
    drafts = 5
    monkeypatch.setattr(
        vllm_config, "speculative_config", SimpleNamespace(num_speculative_tokens=5)
    )
    model = make_layer(vllm_config, text_config(), 0, length, monkeypatch)
    assert model.indexer.ring == 16
    load_layer(model, hf_layers[0][0].state_dict())
    rng = torch.Generator().manual_seed(46)
    x, junk = torch.randn(2, length, 32, generator=rng).half().unbind()
    pool = model.indexer.k_cache

    def closed_groups(runner):
        return pool.kv_cache[runner.tables[pool.prefix][0, 0], : length // 4]

    clean = PagedLayer(model, vllm_config, length)
    clean.step((x[:9], 0, 7))
    expected = clean.step((x[9:], 9, 7))
    expected_pool = closed_groups(clean).clone()

    paged = PagedLayer(model, vllm_config, length)
    paged.step((x[:9], 0, 7))
    # Anchor at position 9 and drafts 10..14; the block closes group 2 (8..11).
    # The first `accepted` rows are the true tokens, the rest are rejected.
    resume = 9 + accepted
    block = torch.cat((x[9:resume], junk[: drafts + 1 - accepted]))
    paged.step((block, 9, 7))
    result = paged.step((x[resume:], resume, 7))
    assert_parity(result, expected[resume - 9 :])
    torch.testing.assert_close(closed_groups(paged), expected_pool, atol=0, rtol=0)


@pytest.mark.skipif(
    not current_platform.is_cuda() or not torch.accelerator.is_available(),
    reason="CUDA required",
)
@pytest.mark.parametrize("cache_dtype", ["auto", "fp8_ds_mla", "int8_ds_mla"])
@pytest.mark.parametrize("idx", [0, 1])
# 2051: the block's first row closes group 2048..2051 after the last draft
# (2056) is already in the raw ring.
@pytest.mark.parametrize("prefixes", [(2046, 509), (2051, 509)])
@torch.inference_mode()
def test_cuda_verify_block_matches_single_token_decodes(
    vllm_config, monkeypatch, workspace_init, idx, cache_dtype, prefixes
):
    """A uniform verify block runs as decode rows: row j of a request matches a
    single-token decode at that position and the eager prefill path. Projection
    GEMMs see different row counts, so results agree to rounding."""
    from vllm.v1.worker.workspace import lock_workspace

    k = 6
    monkeypatch.setattr(
        vllm_config, "speculative_config", SimpleNamespace(num_speculative_tokens=k - 1)
    )
    config = text_config()
    config.qk_rope_head_dim = config.swa_qk_rope_head_dim = 16
    vllm_config.cache_config.cache_dtype = cache_dtype
    if cache_dtype != "auto":
        config.kv_lora_rank = 512
        config.qk_rope_head_dim = config.swa_qk_rope_head_dim = 64
        config.compressed_indexer_head_dim = 128
        config.num_attention_heads = 8
        config.swa_num_attention_heads = 16
    vllm_config.model_config = SimpleNamespace(
        max_model_len=2304, hf_text_config=config
    )
    device = torch.device("cuda")
    torch.manual_seed(81)
    model = make_layer(vllm_config, config, idx, 2 * 2304, monkeypatch, device=device)
    for weight in model.parameters():
        weight.normal_(std=0.15)
    x = [torch.randn(p + k, config.hidden_size, device=device).half() for p in prefixes]

    def run(split, decode=True):
        spec = vllm_config.speculative_config
        if not decode:
            # Builders made without a verify length take the eager path.
            vllm_config.speculative_config = None
        paged = PagedLayer(model, vllm_config, 2304, requests=2)
        paged.step(*((x[r][:p], 0, 0) for r, p in enumerate(prefixes)))
        if split:
            out = [
                paged.step(
                    *(
                        (x[r][p + j : p + j + 1], p + j, 0)
                        for r, p in enumerate(prefixes)
                    )
                )
                for j in range(k)
            ]
            out = torch.stack(out, 1).flatten(0, 1)
        else:
            out = paged.step(*((x[r][p : p + k], p, 0) for r, p in enumerate(prefixes)))
        caches = [owner.kv_cache.clone() for owner in paged.owners]
        vllm_config.speculative_config = spec
        return out, caches

    # Reserve decode scratch the way a profile run does.
    with set_forward_context(None, vllm_config):
        model(
            torch.zeros(k * 2, dtype=torch.int64, device=device),
            torch.zeros(k * 2, config.hidden_size, device=device).half(),
        )
    lock_workspace()
    block, block_caches = run(split=False)
    single, single_caches = run(split=True)
    eager, eager_caches = run(split=False, decode=False)
    for expected, caches in ((single, single_caches), (eager, eager_caches)):
        assert_parity(block, expected)
        for actual, cache in zip(block_caches, caches):
            if actual.dtype in (torch.uint8, torch.int8):
                # Packed FP8 rows: compare the bytes that may differ by rounding.
                assert (actual.int() - cache.int()).abs().le(1).float().mean() > 0.999
            else:
                torch.testing.assert_close(actual, cache, atol=2e-3, rtol=2e-3)


def _check_cuda_hy4_dcp_verify(rank, world, cache_dtype, device):
    from vllm.v1.worker.workspace import (
        init_workspace_manager,
        lock_workspace,
        reset_workspace_manager,
    )

    k = 6
    config = text_config()
    config.num_attention_heads = 32
    config.swa_num_attention_heads = 64
    config.kv_lora_rank = 512
    config.qk_rope_head_dim = config.swa_qk_rope_head_dim = 64
    config.compressed_indexer_num_attention_heads = 16
    config.compressed_indexer_head_dim = 128
    vc = VllmConfig(device_config=DeviceConfig(device=device))
    vc.parallel_config.decode_context_parallel_size = world
    vc.model_config = SimpleNamespace(max_model_len=2304, hf_text_config=config)
    vc.cache_config.cache_dtype = cache_dtype
    vc.scheduler_config.max_num_seqs = 4
    vc.speculative_config = SimpleNamespace(num_speculative_tokens=k - 1)
    prefixes = (2046, 509)
    for idx in range(2):
        torch.manual_seed(83 + idx)
        with (
            set_current_vllm_config(vc),
            set_default_torch_dtype(torch.float16),
            device,
        ):
            indices = torch.empty(2 * 2304, 2048, dtype=torch.int32)
            layer = HYV4FlashAttention(
                vc, config, idx, indices, f"model.layers.{idx}.self_attn"
            )
            # A sharded layer decodes with the unsharded window-layer slots.
            swa = (
                HYV4FlashAttention(vc, config, 1, indices, "model.layers.1.self_attn")
                if layer.dcp_group is not None
                else None
            )
            for weight in layer.parameters():
                weight.normal_(std=0.15)
            x = [
                torch.randn(p + k, config.hidden_size, device=device).half()
                for p in prefixes
            ]
        with torch.inference_mode():
            with set_forward_context(None, vc):
                layer(
                    torch.zeros(2 * k, dtype=torch.int64, device=device),
                    torch.zeros(2 * k, config.hidden_size, device=device).half(),
                )

            def run(split, layer=layer, swa=swa, x=x):
                with set_current_vllm_config(vc), device:
                    paged = PagedLayer(layer, vc, 2304, requests=2, swa=swa)
                paged.step(*((x[r][:p], 0, 0) for r, p in enumerate(prefixes)))
                # The prefill sizes the DCP all-to-all scratch; decode must fit.
                lock_workspace()
                if not split:
                    return paged.step(
                        *((x[r][p : p + k], p, 0) for r, p in enumerate(prefixes))
                    )
                out = [
                    paged.step(
                        *(
                            (x[r][p + j : p + j + 1], p + j, 0)
                            for r, p in enumerate(prefixes)
                        )
                    )
                    for j in range(k)
                ]
                return torch.stack(out, 1).flatten(0, 1)

            assert_parity(run(split=False), run(split=True))
        # Each layer reserves and locks its own decode scratch.
        reset_workspace_manager()
        init_workspace_manager(device)


@pytest.mark.skipif(
    not current_platform.is_cuda() or torch.accelerator.device_count() < 4,
    reason="TP4 requires four CUDA GPUs",
)
@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("cache_dtype", ["auto", "fp8_ds_mla", "int8_ds_mla"])
def test_cuda_hy4_dcp_verify_block_matches_single_token_decodes(
    world, cache_dtype, tmp_path
):
    torch.multiprocessing.spawn(
        _cuda_hy4_dcp_worker,
        args=(
            world,
            cache_dtype,
            (tmp_path / "rendezvous").as_uri(),
            _check_cuda_hy4_dcp_verify,
        ),
        nprocs=4,
    )
