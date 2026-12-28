# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline tests for the native Mistral 5 Nano model."""

from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from vllm.config.speculative import SpeculativeConfig
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.model_executor.models.mistral5_attention import (
    GDP,
    GDPMetadataBuilder,
    SparseMQA,
    delta_product,
    pack_int8,
    state_shapes,
    unpack_int8,
)
from vllm.model_executor.models.mistral5_moe import PackedLinear
from vllm.model_executor.models.mistral5_nano import Connection
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.mistral import adapt_config_dict
from vllm.transformers_utils.model_arch_config_convertor import (
    MODEL_ARCH_CONFIG_CONVERTORS,
)


def test_nano_params():
    params = dict(
        dim=3072,
        n_heads=16,
        head_dim=256,
        n_kv_heads=1,
        n_layers=72,
        hybrid_layer_pattern="M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
        nope="nope",
        moe=dict(
            num_shared_experts=1, experts_fake_quant="mxfp4", router_bias_space="score"
        ),
        gdp=dict(
            n_qk_heads=24,
            n_v_heads=24,
            qk_head_dim=128,
            v_head_dim=64,
            conv_kernel_size=4,
            num_householder=3,
        ),
        dsa=dict(head_dim=128),
        converted=dict(PackMxfp4RoutedExperts=True),
        vision_encoder=dict(image_size=1540, image_token_id=10),
        mtp=dict(n_layers=1, depth=3, dsa=dict(head_dim=128, topk=2048)),
        quantization=dict(qformat_weight="fp8_e4m3"),
    )
    cfg = adapt_config_dict(params, {})
    assert cfg.architectures == ["Mistral5NanoForConditionalGeneration"]

    assert cfg.image_token_index == 10
    draft = SpeculativeConfig.hf_config_override(deepcopy(cfg))
    assert draft.architectures == ["Mistral5NanoMTP"]
    assert draft.num_hidden_layers == 1 and draft.n_predict == 3
    assert draft.dsa["topk"] == 2048
    cfg = cfg.text_config
    assert cfg.num_hidden_layers == 40
    assert cfg.layer_types.count("full_attention") == 8
    assert not getattr(cfg, "quantization_config", None)
    assert state_shapes(cfg, 4)[1] == (6, 64, 128)
    convert = MODEL_ARCH_CONFIG_CONVERTORS[cfg.model_type](cfg, cfg)
    assert 2 * convert.get_head_size() == 256 + 256 + 128


def test_mxfp4_nibbles_and_scales():
    m = PackedLinear(2, 4, 64, 0)
    m.weight.data[0].fill_(0x93)
    m.weight.data[1].fill_(0x7E)
    m.weight_scale.data.fill_(127)
    m.weight_scale.data[:, :, 1] = 126
    x = torch.zeros(2, 64)
    x[0, 0], x[0, 33], x[1, 1] = 1, 2, 1
    y = m(x, torch.tensor([[0, 1], [1, 0]]))
    torch.testing.assert_close(
        y, torch.tensor([1.0, 2.0, 6.0, -0.5])[:, None].expand_as(y)
    )


def test_wide_residual():
    m = Connection(
        NS(
            residual={
                "wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}
            }
        )
    )
    for p in m.parameters():
        p.data.zero_()
    x = torch.arange(12.0).reshape(2, 3, 2)
    y = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    torch.testing.assert_close(m.write(x, y), x * 0.95 + y[:, None, :])


def test_decay_once_per_token():
    q = torch.ones(2, 1, 1)
    k = torch.ones(2, 1, 3, 1)
    v = torch.tensor([1.0, 2.0, 3.0, 2.0, 3.0, 4.0]).view(2, 1, 3, 1)
    g = torch.full((2, 1), 0.5).log()
    beta = torch.full((2, 1, 3), 0.5)
    out, last = delta_product(q, k, v, g, beta, torch.ones(1, 1, 1))
    # First token starts at 0.5 then updates to 0.75, 1.375, 2.1875.
    expected = torch.tensor([2.1875, 3.13671875])
    torch.testing.assert_close(out.flatten(), expected)
    torch.testing.assert_close(last.flatten(), expected[-1:])


@torch.inference_mode()
@pytest.mark.parametrize(
    ("kind", "int8"), [(GDP, False), (SparseMQA, False), (SparseMQA, True)]
)
def test_chunked_batch_and_slot_reuse(kind, int8):
    torch.manual_seed(7)
    config = NS(
        hidden_size=16,
        rms_norm_eps=1e-5,
        num_attention_heads=2,
        head_dim=8,
        gdp=dict(
            n_qk_heads=2,
            qk_head_dim=8,
            v_head_dim=4,
            conv_kernel_size=4,
            num_householder=3,
        ),
        dsa=dict(head_dim=4, n_heads=2, norm_eps=1e-6, topk=3),
    )
    layer = kind(config, 1, "test")
    if kind is GDP:
        for p in layer.decay.values():
            p.zero_()
        layer.kv_cache = tuple(
            torch.full((2, *shape), torch.nan) for shape in layer.get_state_shape()
        )
    else:
        dtype = "int8" if int8 else "auto"
        spec = layer.get_kv_cache_spec(
            NS(cache_config=NS(block_size=2, cache_dtype=dtype))
        )
        layer.kv_cache = torch.zeros((8, 2, 2 * spec.head_size), dtype=spec.dtype)
        assert layer.kv_cache[0].nbytes == spec.page_size_bytes
    table = torch.tensor([[3, 1, 4, 0], [7, 5, 2, 6]])
    x = torch.randn(2, 7, 16)

    def run(parts):
        batch = torch.cat([x[i, a:b] for i, a, b in parts])
        pos = torch.cat([torch.arange(a, b) for _, a, b in parts])
        offsets = torch.tensor([0] + [b - a for _, a, b in parts]).cumsum(0)
        requests = torch.tensor([i for i, _, _ in parts])
        slots = torch.cat([table[i].repeat_interleave(2)[a:b] for i, a, b in parts])
        m = NS(
            is_dummy_batch=False,
            slot_mapping=slots * 2 + pos % 2,
            num_actual_tokens=len(pos),
            query_start_loc_cpu=offsets,
            seq_lens=torch.tensor([b for _, _, b in parts]),
            block_table_tensor=table[requests],
        )
        if kind is GDP:
            m.block_table_tensor = requests[:, None]
            m = GDPMetadataBuilder.__new__(GDPMetadataBuilder).build(0, m)
        with override_forward_context(ForwardContext({}, {"test": m}, {})):
            return layer(batch, pos)

    ref = run([(0, 0, 7), (1, 0, 7)])
    assert ref.isfinite().all()
    first = run([(1, 0, 1), (0, 0, 4)])
    if kind is SparseMQA:
        with patch.object(
            layer.indexer, "select", wraps=layer.indexer.select
        ) as select:
            last = run([(0, 4, 7), (1, 1, 7)])
        # Top-3 covers every visible key at positions 0, 1 and 2, even
        # when the same chunk extends past the sparse boundary.
        assert [len(call.args[0]) for call in select.call_args_list] == [3, 4]
    else:
        last = run([(0, 4, 7), (1, 1, 7)])
    torch.testing.assert_close(
        torch.cat([first[1:], last[:3], first[:1], last[3:]]), ref
    )


@pytest.fixture
def tiny_config():
    return NS(
        vocab_size=256,
        hidden_size=32,
        rms_norm_eps=1e-5,
        head_dim=8,
        num_attention_heads=4,
        intermediate_size=64,
        hybrid_layer_pattern="*E",
        squared_relu_tanh_clamp_scale=16,
        moe=dict(
            num_experts=2,
            expert_hidden_dim=128,
            expert_latent_dim=32,
            num_experts_per_tok=1,
            routed_scale=3.16,
        ),
        dsa=dict(head_dim=4, n_heads=2, norm_eps=1e-6, topk=3),
        residual={
            "wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}
        },
    )


@torch.inference_mode()
def test_expert_loading_tp4(monkeypatch, tiny_config):
    import vllm.model_executor.models.mistral5_nano as nano
    from vllm.model_executor.layers import vocab_parallel_embedding as vocab

    monkeypatch.setattr(nano, "get_tensor_model_parallel_rank", lambda: 2)
    monkeypatch.setattr(vocab, "get_tensor_model_parallel_rank", lambda: 2)
    monkeypatch.setattr(vocab, "get_tensor_model_parallel_world_size", lambda: 4)
    runtime = NS(
        model_config=NS(
            hf_text_config=tiny_config, dtype=torch.float16, enforce_eager=True
        ),
        parallel_config=NS(
            tensor_parallel_size=4,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
        cache_config=NS(cache_dtype="auto", mamba_cache_mode="none"),
        speculative_config=None,
        compilation_config=NS(static_forward_context={}),
    )
    model = nano.Mistral5NanoForCausalLM(vllm_config=runtime)
    weights = {}
    for i in range(2):
        for proj, shape in [("w1", (128, 32)), ("w2", (32, 128))]:
            for name, group in [("weight", 2), ("weight_scale", 32)]:
                weights[f"layers.0.experts.{i}.{proj}.{name}"] = torch.randint(
                    256, (shape[0], shape[1] // group), dtype=torch.uint8
                )
    loaded = model.load_weights(weights.items())
    for name in loaded:
        _, _, _, proj, leaf = name.split(".")
        actual = model.get_parameter(name)
        expected = torch.stack(
            [weights[f"layers.0.experts.{i}.{proj}.{leaf}"] for i in range(2)]
        )
        assert torch.equal(actual, expected.chunk(4, dim=1 if proj == "w1" else 2)[2])
    del weights["layers.0.experts.1.w2.weight"]
    with pytest.raises(ValueError, match="Incomplete expert"):
        model.load_weights(weights.items())


@pytest.mark.skipif(not current_platform.is_cuda(), reason="requires CUDA")
@torch.inference_mode()
def test_packed_cuda_and_gdp_against_cpu():
    torch.manual_seed(123)
    for n, k, topk in ((1024, 768, 10), (768, 1024, 1)):
        m = PackedLinear(4, n, k, 0)
        m.weight.random_(0, 256)
        m.weight_scale.random_(116, 124)
        ids = torch.randint(4, (2, topk))
        x = torch.randn(2, k, dtype=torch.float16)
        expected = m(x, ids)
        actual = m.to("cuda")(x.to("cuda"), ids.to("cuda"))
        torch.testing.assert_close(actual.cpu(), expected, atol=0.002, rtol=0.002)
    for n in (1, 35):
        args = (
            torch.randn(n, 6, 128).half(),
            torch.randn(n, 6, 3, 128).half(),
            torch.randn(n, 6, 3, 64).half(),
            -torch.rand(n, 6),
            torch.rand(n, 6, 3),
            torch.randn(6, 64, 128),
        )
        ref = delta_product(*args)
        output = delta_product(*(a.to("cuda") for a in args))
        for value, expected in zip(output, ref):
            torch.testing.assert_close(value.cpu(), expected, atol=0.01, rtol=0.01)


def test_int8_row():
    torch.manual_seed(42)
    parts = [
        torch.randn(4, w).half() * scale
        for w, scale in zip((256, 256, 128), (0.0001, 50, 1))
    ]
    for part in parts:
        part[0].zero_()
    rows = pack_int8(parts)
    assert rows.dtype == torch.int8 and rows.shape == (4, 648)
    for x, y in zip(parts, unpack_int8(rows, (256, 256, 128))):
        bound = x.float().abs().amax(-1) / 254 + 0.001 * x.float().abs().amax(-1) + 6e-8
        assert ((x.float() - y.float()).abs().amax(-1) <= bound).all()
        assert not y[0].any()


@torch.inference_mode()
@pytest.mark.parametrize("accepted", [1, 2, 3, 4])
def test_mixed_verification_rollback(accepted):
    torch.manual_seed(43)
    config = NS(
        hidden_size=16,
        rms_norm_eps=1e-5,
        gdp=dict(
            n_qk_heads=2,
            qk_head_dim=8,
            v_head_dim=4,
            conv_kernel_size=4,
            num_householder=3,
        ),
    )
    layer = GDP(config, 1, "test")
    for p in layer.decay.values():
        p.zero_()
    layer.kv_cache = tuple(
        torch.full((7, *shape), torch.nan) for shape in layer.get_state_shape()
    )
    x = torch.randn(8, 16)
    y = torch.randn(4, 16)

    builder = GDPMetadataBuilder.__new__(GDPMetadataBuilder)

    def run(tokens, positions, offsets, slots, counts=None, drafts=None):
        meta = builder.build(
            0,
            NS(
                query_start_loc_cpu=torch.tensor(offsets),
                block_table_tensor=torch.tensor(slots),
            ),
            num_accepted_tokens=torch.tensor(counts) if counts else None,
            num_decode_draft_tokens_cpu=torch.tensor(drafts) if drafts else None,
        )
        with override_forward_context(ForwardContext({}, {"test": meta}, {})):
            return layer(tokens, positions)

    def single(inp, slot):
        return run(inp, torch.arange(len(inp)), [0, len(inp)], [[slot]])

    ref = single(torch.cat([x[:accepted], x[4:]]), 5)
    other = single(y, 6)
    slots = [3, 1, 0, 2]

    def mixed(inp, pos, i):
        return run(
            torch.cat([y[i : i + 2], inp]),
            torch.cat([torch.arange(i, i + 2), torch.arange(pos, pos + 4)]),
            [0, 2, 6],
            [[4, 0, 0, 0], slots],
            [1, 1 if pos == 0 else accepted],
            [-1, 3],
        )

    a = mixed(x[:4], 0, 0)
    b = mixed(x[4:], accepted, 2)
    torch.testing.assert_close(torch.cat([a[2 : 2 + accepted], b[2:]]), ref)
    torch.testing.assert_close(torch.cat([a[:2], b[:2]]), other)
    for state in layer.kv_cache:
        torch.testing.assert_close(state[2], state[5])

    # A partial commit followed by ordinary decoding must restore both
    # snapshots and write the next state back to the first column.
    mixed(x[:4], 0, 0)
    for i in range(4):
        out = run(
            x[4 + i : 5 + i],
            torch.tensor([accepted + i]),
            [0, 1],
            [slots],
            [accepted if i == 0 else 1],
            [-1],
        )
        torch.testing.assert_close(out[0], ref[accepted + i])
    for state in layer.kv_cache:
        torch.testing.assert_close(state[slots[0]], state[5])


@torch.inference_mode()
def test_mtp_with_image_embeddings_and_int8(tiny_config, monkeypatch):
    import vllm.model_executor.models.mistral5_nano as nano

    torch.manual_seed(21)
    monkeypatch.setattr(nano, "get_tensor_model_parallel_rank", lambda: 0)
    context: dict[str, SparseMQA] = {}
    runtime = NS(
        model_config=NS(get_total_num_hidden_layers=lambda: 40),
        parallel_config=NS(tensor_parallel_size=1),
        speculative_config=NS(draft_model_config=NS(hf_text_config=tiny_config)),
        compilation_config=NS(static_forward_context=context),
    )
    draft = nano.Mistral5NanoMTP(vllm_config=runtime)
    assert list(context) == ["model.layers.40.attention"]
    attention = context["model.layers.40.attention"]
    attention.kv_cache = torch.zeros((2, 4, 28), dtype=torch.int8)
    layer = draft.model.layers[0]
    layer.router_biases.zero_()
    for proj in (layer.experts.w1, layer.experts.w2):
        proj.weight.random_(0, 256)
        proj.weight_scale.fill_(120)
    weight = torch.randn(32, 64)
    loaded = draft.load_weights(
        [("norm.weight", torch.randn(32)), ("mtp_linear.weight", weight)]
    )
    assert loaded == {"model.linear.weight"}
    torch.testing.assert_close(draft.model.linear.weight, weight)
    draft.model.embed_tokens = torch.nn.Embedding(256, 32)
    ids = torch.tensor([10, 12, 10, 13])
    patches = torch.randn(2, 32)
    inputs = draft.embed_input_ids(ids, [patches], is_multimodal=ids == 10)
    torch.testing.assert_close(inputs[ids == 10], patches)
    torch.testing.assert_close(
        inputs[ids != 10], draft.model.embed_tokens(ids[ids != 10])
    )
    h = torch.randn(4, 32)
    # Two requests. The lane only commits the first chunk, and the last
    # chunk computes one predictor output per sequence.
    meta = NS(
        is_dummy_batch=False,
        num_actual_tokens=4,
        slot_mapping=torch.tensor([0, 1, 4, 5]),
        query_start_loc_cpu=torch.tensor([0, 2, 4]),
        seq_lens=torch.tensor([2, 2]),
        block_table_tensor=torch.tensor([[0], [1]]),
    )
    with override_forward_context(
        ForwardContext(context, {attention.prefix: meta}, {})
    ):
        pos = torch.tensor([0, 1, 0, 1])
        expected = draft(ids, pos, h)
        committed = attention.kv_cache.clone()
        attention.kv_cache.zero_()
        draft.forward_kv_only(ids, pos, h)
        torch.testing.assert_close(attention.kv_cache, committed)
        attention.kv_cache.zero_()
        last = torch.tensor([1, 3])
        logits, feedback = draft.forward_last_rows(ids, pos, h, last)
        torch.testing.assert_close(logits, expected[last])
        torch.testing.assert_close(feedback, expected[last])
        torch.testing.assert_close(attention.kv_cache, committed)
        attention.kv_cache.zero_()
    for step in range(3):
        pos = torch.arange(4) if step == 0 else torch.tensor([3 + step])
        meta = NS(
            is_dummy_batch=False,
            num_actual_tokens=len(pos),
            slot_mapping=pos,
            query_start_loc_cpu=torch.tensor([0, len(pos)]),
            seq_lens=torch.tensor([4 + step]),
            block_table_tensor=torch.tensor([[0, 1]]),
        )
        with override_forward_context(
            ForwardContext(context, {attention.prefix: meta}, {})
        ):
            h = draft(ids, pos, h, inputs_embeds=inputs)
        assert h.shape == (len(pos), 32) and h.isfinite().all()
        h = h[-1:]
        inputs = None
        ids = torch.tensor([23])

    # SM70 greedy MTP selects a shard-local top token before TP reduction.
    from vllm.model_executor.layers import logits_processor

    monkeypatch.setattr(
        logits_processor, "get_tensor_model_parallel_world_size", lambda: 1
    )
    head = torch.nn.Linear(32, 256, bias=False)
    draft.lm_head = NS(
        maybe_get_sm70_lm_head_top1=lambda x, bias: None,
        shard_indices=NS(num_org_vocab_padding=0, org_vocab_start_index=0),
        quant_method=NS(apply=lambda layer, x, bias: head(x)),
    )
    torch.testing.assert_close(draft.get_top_tokens(h), head(h).argmax(-1))
    assert attention.kv_cache[1, :2].any() and not attention.kv_cache[1, 2:].any()


def _host_plan(drafts, *, prefix=False):
    from vllm.config.kernel import LongContextKVConfig
    from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

    lc = LongContextKVConfig(enabled=True, host_pool_tokens=4096)
    mode = "align" if prefix else "none"
    config = NS(
        kernel_config=NS(long_context_kv=lc),
        model_config=NS(
            architectures=["Mistral5NanoForConditionalGeneration"], max_model_len=2048
        ),
        scheduler_config=NS(max_num_seqs=2, async_scheduling=True),
        parallel_config=NS(tensor_parallel_size=4, data_parallel_size=1),
        cache_config=NS(mamba_cache_mode=mode, enable_prefix_caching=prefix),
        kv_transfer_config=None,
        use_v2_model_runner=True,
    )
    full = FullAttentionSpec(
        block_size=256, num_kv_heads=1, head_size=324, dtype=torch.int8
    )
    state = MambaSpec(
        block_size=256 if prefix else 2048,
        mamba_cache_mode=mode,
        shapes=((3, 4224), (6, 64, 128)),
        dtypes=(torch.float16, torch.float32),
        num_speculative_blocks=drafts,
    )
    specs = {"mqa": full, "gdp": state}
    if drafts:
        specs["draft"] = full
    return config, specs


@pytest.mark.parametrize("drafts", [0, 1, 3])
def test_nano_active_host_kv(drafts):
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import get_kv_cache_configs
    from vllm.v1.request import Request

    config, specs = _host_plan(drafts)
    lc = config.kernel_config.long_context_kv
    cfg = get_kv_cache_configs(config, [specs] * 4, [1 << 26] * 4)[0]
    assert cfg.group_num_blocks(0) == 17
    assert cfg.group_num_blocks(1) == 1 + 2 * (1 + drafts)
    assert cfg.kv_cache_groups[0].kv_cache_spec.page_size_bytes == 256 * 136
    manager = KVCacheManager(
        cfg, 2048, hash_block_size=256, enable_caching=False, use_eagle=bool(drafts)
    )
    requests = [
        Request(str(i), [1] * 1800, SamplingParams(max_tokens=8), None)
        for i in range(3)
    ]
    for req in requests[:2]:
        blocks = manager.allocate_slots(req, 1800, num_lookahead_tokens=drafts)
        assert blocks is not None
        assert [len(g) for g in blocks.blocks] == [8, 1 + drafts]
    assert manager.allocate_slots(requests[2], 1800) is None
    manager.free(requests[0])
    assert manager.allocate_slots(requests[2], 1800) is not None
    with pytest.raises(ValueError, match="GPU bytes"):
        get_kv_cache_configs(config, [specs] * 4, [1 << 26] * 3 + [1])
    lc.host_pool_tokens = 2047
    with pytest.raises(ValueError, match="whole pages"):
        get_kv_cache_configs(config, [specs] * 4, [1 << 26] * 4)


def _host_prefix_manager(drafts, *, hot=False):
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import (
        get_kv_cache_configs,
        get_request_block_hasher,
        init_none_hash,
    )

    config, specs = _host_plan(drafts, prefix=True)
    if hot:
        config.kernel_config.long_context_kv.hot_pool_gib = "auto"
    cfg = get_kv_cache_configs(config, [specs] * 4, [1 << 26] * 4)[0]
    assert cfg.group_num_blocks(1) == 1 + 2 * (2 + drafts)
    manager = KVCacheManager(
        cfg,
        2048,
        hash_block_size=256,
        use_eagle=bool(drafts),
        prefix_cache_retention_interval=0,
    )
    init_none_hash(sha256)
    hasher = get_request_block_hasher(256, sha256, include_next_token=bool(drafts))
    return manager, hasher


@pytest.mark.parametrize("drafts", [0, 1, 3])
@pytest.mark.parametrize("hot", [False, True])
def test_nano_host_prefix_branch(drafts, hot):
    from vllm.sampling_params import SamplingParams
    from vllm.v1.request import Request

    manager, hasher = _host_prefix_manager(drafts, hot=hot)

    def request(tail):
        return Request(
            str(tail),
            [1] * 1025 + [tail],
            SamplingParams(max_tokens=1),
            None,
            block_hasher=hasher,
        )

    cold = request(2)
    for length in (256, 256, 256, 256, 2):
        manager.new_step_starts()
        assert manager.allocate_slots(cold, length) is not None
        cold.num_computed_tokens += length
    assert manager.take_new_block_ids()
    manager.free(cold)
    manager.new_step_starts()
    # The common prefix includes the successor of the last complete page.
    pages = 3 if drafts else 4
    branches = [request(3), request(4)]
    for branch in branches:
        hit, tokens = manager.get_computed_blocks(branch)
        assert tokens == pages * 256
        assert manager.allocate_slots(branch, 1, tokens, hit) is not None
    left, right = [manager.get_blocks(r.request_id).get_block_ids() for r in branches]
    new_ids = set(manager.take_new_block_ids())
    assert new_ids == set(left[0][pages:] + right[0][pages:])
    assert new_ids.isdisjoint(left[0][:pages])
    for a, b in zip(left, right):
        assert a[:pages] == b[:pages] and a[pages - 1] != 0
        assert set(a[pages:]).isdisjoint(b[pages:])
    for branch in branches:
        manager.free(branch)
    assert manager.reset_prefix_cache()
    assert manager.get_computed_blocks(request(5))[1] == 0


@pytest.mark.parametrize("drafts", [1, 3])
@pytest.mark.parametrize("image_start", [None, 254, 256])
def test_nano_prefix_draft_page_identity(drafts, image_start):
    from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
    from vllm.sampling_params import SamplingParams
    from vllm.v1.request import Request

    manager, hasher = _host_prefix_manager(drafts)

    def request(name, value):
        tokens = [1] * 513
        images = []
        if image_start is None:
            tokens[256] = value
        else:
            images.append(
                MultiModalFeatureSpec(
                    data=None,
                    modality="image",
                    identifier=str(value),
                    mm_position=PlaceholderRange(offset=image_start, length=8),
                )
            )
        return Request(
            name,
            tokens,
            SamplingParams(max_tokens=1),
            None,
            block_hasher=hasher,
            mm_features=images,
        )

    # The first two queries both miss. The third must reuse B's physical
    # page, including its final shifted MTP row, even though A was first.
    pages = []
    for r in (request("A", 2), request("B", 3)):
        assert manager.get_computed_blocks(r)[1] == 0
        for length in (256, 256, 1):
            manager.new_step_starts()
            assert manager.allocate_slots(r, length) is not None
            r.num_computed_tokens += length
        pages.append(manager.get_blocks(r.request_id).get_block_ids()[0][0])
        manager.free(r)
    assert pages[0] != pages[1]
    for value, expected in zip((2, 3), pages):
        hit, tokens = manager.get_computed_blocks(request("repeat", value))
        assert tokens == 256
        assert hit.get_block_ids()[0] == [expected]


def test_nano_async_prefix_minimum():
    from vllm.v1.core.kv_cache_utils import get_kv_cache_configs

    config, specs = _host_plan(3, prefix=True)
    config.scheduler_config.max_num_seqs = 1
    cfg = get_kv_cache_configs(config, [specs] * 4, [1 << 26] * 4)[0]
    # Running, three snapshots, previous checkpoint, in-flight source, null.
    assert cfg.group_num_blocks(1) == 7
    config.kernel_config.long_context_kv.state_blocks = 5
    with pytest.raises(ValueError, match="6 GDP slots"):
        get_kv_cache_configs(config, [specs] * 4, [1 << 26] * 4)


def test_nano_mtp_runner(monkeypatch):
    from vllm import envs
    from vllm.config import VllmConfig

    config = NS(
        is_cpu_encoder_only=False,
        model_config=NS(architectures=["Mistral5NanoForConditionalGeneration"]),
        speculative_config=NS(method="mtp"),
    )
    for flag in (None, True):
        monkeypatch.setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", flag)
        assert VllmConfig.use_v2_model_runner.fget(config)
    monkeypatch.setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", False)
    with pytest.raises(ValueError, match="Nano MTP requires Model Runner V2"):
        VllmConfig.use_v2_model_runner.fget(config)
    config.speculative_config = None
    assert not VllmConfig.use_v2_model_runner.fget(config)


@torch.no_grad()
def test_nano_vision_final_projection_range(default_vllm_config, monkeypatch):
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.models.mistral5_nano import (
        Mistral5NanoForConditionalGeneration,
    )
    from vllm.model_executor.models.pixtral import (
        FeedForward,
        PixtralForConditionalGeneration,
    )

    # Finite half inputs and weights produce a projection above 65504.
    with patch(
        "vllm.distributed.parallel_state._TP", NS(rank_in_group=0, world_size=1)
    ):
        mlp = FeedForward(2, 2, disable_tp=True).half()
    mlp.gate_up_proj.cpu_linear = mlp.down_proj.cpu_linear = torch.nn.functional.linear
    mlp.gate_up_proj.weight.copy_(torch.tensor([[8, 0], [0, 8], [64, 0], [0, 64]]))
    mlp.down_proj.weight.copy_(torch.tensor([[256, 0], [0, -128]]))

    class Tower(torch.nn.Module):
        dtype = torch.float16
        transformer = NS(layers=[NS(feed_forward=mlp)])

        def forward(self, images):
            return [x + mlp(x) for x in images]

    def init(self, **kwargs):
        torch.nn.Module.__init__(self)
        self.config = NS(text_config=NS(rms_norm_eps=1e-5))
        self.vision_encoder = Tower()
        self.pre_mm_projector_norm = RMSNorm(2).half()
        self.patch_merger = None
        self.vision_language_adapter = torch.nn.Identity()

    monkeypatch.setattr(PixtralForConditionalGeneration, "__init__", init)
    model = Mistral5NanoForConditionalGeneration(vllm_config=default_vllm_config)
    x = torch.ones((1, 2), dtype=torch.float16)
    (out,) = model._process_image_input({"images": [x]})
    ref = torch.tensor([[256, -128]]) * torch.nn.functional.silu(x.float() * 8) * 64
    expected = torch.nn.functional.rms_norm(ref + x, (2,), eps=1e-5)
    torch.testing.assert_close(out, expected.half(), atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("drafts", [0, 1, 3])
def test_nano_hot_budget(drafts):
    from vllm.v1.core.kv_cache_utils import get_kv_cache_configs
    from vllm.v1.core.mistral5_kv import nano_hot_shape
    from vllm.v1.kv_offload.host.device.budget import history_metadata_bytes

    config, specs = _host_plan(drafts, prefix=True)
    config.kernel_config.long_context_kv.hot_pool_gib = "auto"
    cfg = get_kv_cache_configs(config, [specs], [1 << 30])[0]
    group = cfg.kv_cache_groups[0]
    assert group.layer_names == (["mqa", "draft"] if drafts else ["mqa"])
    assert not cfg.host_kv_layers and cfg.needs_kv_cache_zeroing
    layers = len(group.layer_names)
    shape = nano_hot_shape(17, 256, layers, 2)
    assert shape.hot_slots == 16384 and shape.rows_per_pass == 8
    gpu = sum(t.size for t in cfg.kv_cache_tensors)
    gpu += sum(shape.fixed_device_memory_bytes().values())
    gpu += 17 * sum(history_metadata_bytes(256, layers, 1).values())
    assert get_kv_cache_configs(config, [specs], [gpu])[0].num_blocks == 17
    with pytest.raises(ValueError, match="GPU bytes"):
        get_kv_cache_configs(config, [specs], [gpu - 1])
