# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nano SM70 device tests. Also run the paging kernels with TRITON_INTERPRET=1."""

import os
from importlib.util import find_spec
from types import SimpleNamespace as NS

import pytest
import torch

from vllm.forward_context import ForwardContext, override_forward_context
from vllm.model_executor.models import mistral5_sm70 as sm
from vllm.model_executor.models.mistral5_attention import GDP, SparseMQA, pack_int8
from vllm.model_executor.models.mistral5_moe import Experts
from vllm.v1.core.mistral5_kv import nano_hot_shape

interp = os.getenv("TRITON_INTERPRET") == "1"
device = "cpu" if interp else "cuda"
volta = torch.cuda.is_available() and torch.cuda.get_device_capability() == (7, 0)
requires_native = pytest.mark.skipif(
    not volta or find_spec("vllm._mistral5_sm70") is None,
    reason="requires V100 and the optional Nano SM70 extension",
)
pytestmark = pytest.mark.skipif(
    not (interp or volta), reason="requires SM70 or interpreter"
)


def meta(starts, table, n):
    return NS(
        num_reqs=len(table),
        num_actual_tokens=n,
        is_dummy_batch=False,
        query_start_loc=torch.tensor(starts, device=device, dtype=torch.int32),
        block_table_tensor=torch.tensor(table, device=device, dtype=torch.int32),
        max_query_len=4,
    )


def test_gdp_prefix_columns_follow_graph_replay():
    from vllm.model_executor.models.mistral5_attention import GDPMetadataBuilder
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.kv_cache_interface import MambaSpec

    builder = GDPMetadataBuilder.__new__(GDPMetadataBuilder)
    builder.fast = builder.align = True
    builder.kv_cache_spec = MambaSpec(
        block_size=352,
        shapes=(),
        dtypes=(),
        mamba_cache_mode="align",
        num_speculative_blocks=3,
    )
    builder.buffers = sm.GDPBuffers(2, 8, 4, device)
    builder.decode_cudagraph_max_bs = 2
    builder.spec_state_indices_tensor = torch.empty(
        (2, 4), device=device, dtype=torch.int32
    )
    m = meta([0, 4, 8], [[7, 6, 5, 4, 3, 2], [7, 8, 9, 10, 11, 12]], 8)
    common = CommonAttentionMetadata(
        **vars(m),
        query_start_loc_cpu=m.query_start_loc.cpu(),
        seq_lens=torch.tensor([352, 353], dtype=torch.int32, device=device),
        max_seq_len=8192,
        slot_mapping=torch.arange(8, device=device),
    )
    captured = builder.build_for_cudagraph_capture(common)
    assert captured.table.tolist() == [[7, 6, 5, 4], [8, 9, 10, 11]]
    common.seq_lens.add_(352)
    step = builder.build(0, common)
    assert captured.table.data_ptr() == step.table.data_ptr()
    assert captured.table.tolist() == [[6, 5, 4, 3], [9, 10, 11, 12]]
    assert common.block_table_tensor[:, 0].tolist() == [7, 7]


@pytest.mark.parametrize("channel_first", [True, False])
def test_padded_state_pages(channel_first):
    m = meta([0, 4, 5, 5], [[3, 1, 2, 4], [8, 6, 5, 7], [0] * 4], 5)
    buffers = sm.GDPBuffers(3, 8, 4, device)
    accepted = torch.tensor([3, 2, 1], dtype=torch.int32, device=device)
    step = buffers.build(m, accepted, torch.tensor([3, -1, -1]))
    assert step.dest.tolist() == [0, 1, 2, 3, 4]
    pos = torch.tensor([10, 11, 12, 13, 0], device=device)
    c, s = 64, 128
    conv = torch.arange(9 * 256, device=device).half().reshape(9, 256)[:, : 3 * c]
    conv = conv.reshape(9, c, 3) if channel_first else conv.reshape(9, 3, c)
    state = torch.randn(9, s + 64, device=device)[:, :s]
    hist = conv.new_zeros(12, c, 3)
    temp = state.new_zeros(12, s)

    def move(save):
        sm._move_state[(2, 3, 4 if save else 1)](
            conv,
            state,
            hist,
            temp,
            step.starts,
            step.table,
            step.accepted,
            step.drafts,
            pos,
            4,
            conv.stride(0),
            state.stride(0),
            4,
            c,
            s,
            channel_first,
            save,
            512,
        )

    original = state.clone()
    move(False)
    assert torch.equal(hist[0], conv[2] if channel_first else conv[2].T)
    assert torch.equal(temp[0], original[2])
    assert not hist[4].any() and not temp[4].any()
    hist.normal_()
    temp.normal_()
    move(True)
    for i, slot in enumerate([3, 1, 2, 4, 8]):
        assert torch.equal(state[slot], temp[i])
        assert torch.equal(conv[slot], hist[i] if channel_first else hist[i].T)
    assert torch.equal(state[[0, 5, 6, 7]], original[[0, 5, 6, 7]])
    step2 = buffers.build(m, accepted, torch.tensor([-1, -1, -1]))
    assert step.dest.data_ptr() == step2.dest.data_ptr()
    assert step.dest.tolist() == [-1, -1, -1, 0, 4]
    m.is_dummy_batch = True
    buffers.build(m, None, None)
    original = state.clone()
    move(True)
    assert torch.equal(state, original)


@torch.inference_mode()
@pytest.mark.parametrize(
    "length,host,limit",
    [
        (17, False, 2304),
        (2081, False, 2304),
        (17, True, 17),
        (17, True, 2304),
        (2049, True, 2304),  # One verify step spans dense and sparse rows.
        (2081, True, 2304),
    ],
)
def test_paged_decode(length, host, limit):
    torch.manual_seed(91)
    cfg = NS(
        hidden_size=64,
        num_attention_heads=4,
        head_dim=256,
        dsa=dict(head_dim=128, n_heads=4, norm_eps=1e-6, topk=2048),
    )
    layer = SparseMQA(cfg, 1, "attn").half().to(device)
    layer.kv_cache = pack_int8(
        torch.randn(20 * 256, 640, device=device).half().split((256, 256, 128), -1)
    ).view(20, 256, 648)
    m = meta([0, 2, 3, 3], [list(range(9, 0, -1)), list(range(10, 19)), [0] * 9], 4)
    # The sequence limit determines whether Selected is allocated.
    # Only rows with more than 2048 live tokens read it.
    m.max_seq_len = limit
    m.seq_lens = torch.tensor([length, 6, 0], device=device)
    m.query_start_loc_cpu = m.query_start_loc.cpu()
    pos = torch.tensor([length - 2, length - 1, 5, 0], device=device)
    slots = m.block_table_tensor[[0, 0, 1, 2], pos // 256] * 256 + pos % 256
    slots[-1] = -1
    m.slot_mapping = slots
    x = torch.randn(4, 64, device=device).half()
    ctx = ForwardContext({}, {"attn": m}, {})
    before = layer.kv_cache.clone()
    with override_forward_context(ctx):
        ref = layer(x, pos)
        reference_cache = layer.kv_cache.clone()
        layer.kv_cache.copy_(before)
        if host:
            layer.kv_cache = before[..., 512:].contiguous()
            if interp:
                layer.host_history = before[..., :512].contiguous()
            else:
                layer.bind_host_kv()
                layer.host_history.copy_(before[..., :512])
            torch.testing.assert_close(layer(x, pos), ref)
            layer.kv_cache.copy_(before[..., 512:])
            layer.host_history.copy_(before[..., :512])
        layer.packed = sm.combine(layer.wq, layer.wk, layer.wv, layer.indexer.wk)
        out = layer(x, pos)
    torch.testing.assert_close(out, ref, rtol=0.02, atol=0.003)

    def combined():
        if host:
            return torch.cat((layer.host_history, layer.kv_cache), dim=-1)
        return layer.kv_cache

    if interp:
        assert torch.equal(combined(), reference_cache)
    # The first MTP pass reuses the verifier's slots. Rejected positions
    # may refer to a previous, longer prompt in the same input buffer.
    if length == 17:
        pos[1] = 350
        layer.kv_cache[8].zero_()
        with override_forward_context(ctx):
            again = layer(x, pos)
        torch.testing.assert_close(again, out)
    assert not out[-1].any()
    assert torch.equal(combined()[0], before[0])
    if host:
        from vllm.v1.worker.utils import clear_layer_kv_caches

        clear_layer_kv_caches([layer])
        assert layer.host_history is None


@requires_native
@torch.inference_mode()
def test_native_mxfp4():
    torch.manual_seed(83)
    cfg = NS(
        moe=dict(
            num_experts=512,
            num_experts_per_tok=10,
            expert_hidden_dim=1024,
            expert_latent_dim=768,
            routed_scale=3.16,
        ),
        squared_relu_tanh_clamp_scale=7.0,
    )
    layer = Experts(cfg, 1).cuda()
    for p in (layer.w1, layer.w2):
        p.weight.random_(0, 256)
        p.weight_scale.random_(116, 121)
    bias = torch.rand(512, device="cuda") / 10
    inputs = [
        (
            torch.randn(m, 768, device="cuda").half(),
            torch.randn(m, 512, device="cuda").half(),
        )
        for m in (1, 4, 16, 65)
    ]
    refs = [layer(x, logits, bias) for x, logits in inputs]
    for p in (layer.w1, layer.w2):
        p.global_scale = sm.native().pack(p.weight, p.weight_scale)
    for ref, (x, logits) in zip(refs, inputs):
        out = layer(x, logits, bias)
        torch.testing.assert_close(out, ref, atol=0.002, rtol=0.012)


@requires_native
@torch.inference_mode()
def test_native_gdp():
    from copy import deepcopy

    torch.manual_seed(79)
    cfg = NS(
        hidden_size=3072,
        rms_norm_eps=1e-5,
        gdp=dict(
            n_qk_heads=6,
            qk_head_dim=128,
            v_head_dim=64,
            num_householder=3,
            conv_kernel_size=4,
        ),
    )
    ref = GDP(cfg, 1, "attn").half()
    ref.decay.float()
    for p in ref.decay.values():
        p.zero_()
    layer = deepcopy(ref).cuda()
    layer.packed = sm.combine(
        layer.wq, layer.wk, layer.wv, layer.wo_gate, layer.w_decay, layer.w_beta
    )
    layer.filters = sm.combine(layer.q_conv1d, layer.k_conv1d, layer.v_conv1d)
    ref.kv_cache = tuple(
        torch.zeros((5, *shape), dtype=dtype)
        for shape, dtype in zip(ref.get_state_shape(), ref.get_state_dtype())
    )
    layer.kv_cache = tuple(t.cuda() for t in ref.kv_cache)
    buffers = sm.GDPBuffers(1, 128, 4, "cuda")
    table = [1, 2, 3, 4]
    for n, start, accepted in [(64, 0, 1), (4, 64, 1), (1, 66, 2)]:
        x = torch.randn(n, 3072).half()
        pos = torch.arange(start, start + n)
        spans = [(0, n, table[accepted - 1], 1)]
        if n == 4:
            spans = [(i, i + 1, max(1, i), i + 1) for i in range(4)]
        with override_forward_context(ForwardContext({}, {"attn": spans}, {})):
            expected = ref(x, pos)
        m = meta([0, n], [table], n)
        m.max_query_len = n
        step = buffers.build(
            m,
            torch.tensor([accepted], device="cuda"),
            torch.tensor([3 if n == 4 else -1]),
        )
        with override_forward_context(ForwardContext({}, {"attn": step}, {})):
            out = layer(x.cuda(), pos.cuda())
        torch.testing.assert_close(out.cpu(), expected, rtol=0.03, atol=0.015)
        for got, want in zip(layer.kv_cache, ref.kv_cache):
            torch.testing.assert_close(got.cpu(), want, atol=0.01, rtol=0.03)


@requires_native
@torch.inference_mode()
@pytest.mark.parametrize(
    "length,n,host",
    [
        (2100, 200, True),  # the chunk crosses from dense to sparse rows
        (40001, 900, False),  # partial last page, two score chunks
    ],
)
def test_native_prefill(length, n, host):
    torch.manual_seed(97)
    cfg = NS(
        hidden_size=64,
        num_attention_heads=4,
        head_dim=256,
        dsa=dict(head_dim=128, n_heads=4, norm_eps=1e-6, topk=2048),
    )
    layer = SparseMQA(cfg, 1, "attn").half().cuda()
    # A new 400-token request and one decoding a single row share the batch.
    block, lengths, rows = 352, [400, 4200, length], [400, 1, n]
    pages = [-(-size // block) for size in lengths]
    total = sum(pages) + 1
    layer.kv_cache = pack_int8(
        torch.randn(total * block, 640, device="cuda").half().split((256, 256, 128), -1)
    ).view(total, block, 648)
    if host:
        packed = layer.kv_cache
        layer.kv_cache = packed[..., 512:].contiguous()
        layer.bind_host_kv()
        layer.host_history.copy_(packed[..., :512])
    ids = iter(range(total - 1, 0, -1))
    table = [[next(ids) for _ in range(p)] + [0] * (max(pages) - p) for p in pages]
    starts = [0, 400, 401, 401 + n]
    m = meta(starts, table, starts[-1])
    m.max_query_len = max(rows)
    m.seq_lens = torch.tensor(lengths, device="cuda")
    m.query_start_loc_cpu = m.query_start_loc.cpu()
    pos = torch.cat([torch.arange(a - b, a) for a, b in zip(lengths, rows)]).cuda()
    seq = torch.arange(3).repeat_interleave(torch.tensor(rows)).cuda()
    m.slot_mapping = m.block_table_tensor[seq, pos // block] * block + pos % block
    x = torch.randn(starts[-1], 64, device="cuda").half()
    with override_forward_context(ForwardContext({}, {"attn": m}, {})):
        ref = layer(x, pos)
        layer.packed = sm.combine(layer.wq, layer.wk, layer.wv, layer.indexer.wk)
        out = layer(x, pos)
    # Index scores are rounded to FP16, which swaps a few tokens with nearly
    # equal scores at the top-k boundary.
    torch.testing.assert_close(out, ref, rtol=0.02, atol=0.01)


def test_tied_index_scores():
    from vllm.model_executor.models.mistral5_attention import Indexer

    scores = torch.zeros(1, 2081, device=device)
    scores[0, -1] = 1
    padded = torch.nn.functional.pad(scores, (0, 8192 - 2081), value=-torch.inf)
    short = Indexer.select_indices(scores, 2048)
    full = Indexer.select_indices(padded, 2048)
    assert torch.equal(short, full)
    assert short.tolist()[0] == [2080, *range(2047)]


@pytest.mark.parametrize("limit", [32, 2112])
@torch.inference_mode()
def test_nano_hot_decode(limit):
    from vllm.model_executor.models.mistral5_paged import bind_hot_pool, paged_decode
    from vllm.v1.worker.utils import clear_layer_kv_caches

    torch.manual_seed(95)
    cfg = NS(
        hidden_size=64,
        num_attention_heads=4,
        head_dim=256,
        dsa=dict(head_dim=128, n_heads=4, norm_eps=1e-6, topk=2048),
    )
    layer = SparseMQA(cfg, 1, "attn").half().to(device)
    layer.packed = sm.combine(layer.wq, layer.wk, layer.wv, layer.indexer.wk)
    length = min(limit, 2049)
    m = meta([0, 2, 3, 3], [[6, 5, 4, 3, 2, 1], [7, 0, 0, 0, 0, 0], [0] * 6], 4)
    m.max_seq_len = limit
    m.seq_lens = torch.tensor([length, 6, 0], device=device)
    pos = torch.tensor([length - 2, length - 1, 5], device=device)
    slots = m.block_table_tensor[[0, 0, 1], pos // 352] * 352 + pos % 352
    m.slot_mapping = torch.cat((slots, slots.new_full((1,), -1)))
    x = torch.randn(4, 64, device=device).half()
    cold = pack_int8(
        torch.randn(8 * 352, 640, device=device).half().split((256, 256, 128), -1)
    ).view(8, 352, 648)
    cold[0].zero_()
    layer.kv_cache = cold[..., 512:].contiguous()
    layer.host_history = cold[..., :512].contiguous()
    ref = paged_decode(layer, x, m)
    history = layer.host_history
    index = layer.kv_cache.clone()
    layer.kv_cache.copy_(cold[..., 512:])
    store = bind_hot_pool({"attn": layer}, nano_hot_shape(8, 352, 1, 2))
    try:
        store.begin_blocks(list(range(1, 8)))
        layer.host_history.copy_(cold[..., :512])
        store.ready.fill_(1)
        for i in range(2):
            out = paged_decode(layer, x, m)
            torch.testing.assert_close(out, ref, atol=0, rtol=0)
            assert torch.equal(layer.host_history, history)
            assert torch.equal(layer.kv_cache, index)
            if i:
                assert store.miss_count.item() == 0
        # Change a resident short-row token via the prefill writer.
        m.num_actual_tokens = 3
        layer._write_kv(-x[:3], m)
        hot = layer.host_hot
        slot = slots[2].long()
        assert torch.equal(
            hot.hot_rows[hot.group_to_slot[slot], 0], layer.host_history[7, 5]
        )
        store.begin_blocks([7])
        assert hot.group_to_slot[slot] == -1
    finally:
        clear_layer_kv_caches([layer])
        store.close()
    assert layer.host_hot is None


def test_nano_hot_rejects_strided_index_pages():
    from vllm.model_executor.models.mistral5_paged import bind_hot_pool

    packed = torch.zeros((2, 352, 648), dtype=torch.int8, device=device)
    view = packed[..., 512:]
    layers = {"first": NS(kv_cache=view.contiguous()), "second": NS(kv_cache=view)}
    with pytest.raises(ValueError, match="contiguous"):
        bind_hot_pool(layers, nano_hot_shape(2, 352, 2, 1))
    assert not hasattr(layers["first"], "host_hot")


@torch.inference_mode()
def test_nano_worker_lane_to_mtp(monkeypatch):
    from vllm.distributed import parallel_state as ps
    from vllm.model_executor.models.mistral5_paged import paged_decode
    from vllm.v1.lane.scope import RunnerScope, lane_scope
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.utils import clear_layer_kv_caches

    monkeypatch.setattr(ps, "_TP", NS(unique_name="main"))
    monkeypatch.setattr(ps, "_TP_LANE", NS(unique_name="lane"))
    cfg = NS(
        hidden_size=64,
        num_attention_heads=4,
        head_dim=256,
        dsa=dict(head_dim=128, n_heads=4, norm_eps=1e-6, topk=2048),
    )
    layers = {}
    for name in ("target", "draft"):
        layer = SparseMQA(cfg, 1, name).half().to(device)
        layer.packed = sm.combine(layer.wq, layer.wk, layer.wv, layer.indexer.wk)
        layer.kv_cache = torch.zeros((4, 16, 136), device=device, dtype=torch.int8)
        layers[name] = layer
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.scheduler_config = NS(max_num_seqs=1)
    runner.compilation_config = NS(static_forward_context=layers)
    runner.vllm_config = NS(kernel_config=NS(long_context_kv=NS(hot_pool_gib="auto")))
    group = NS(layer_names=list(layers), kv_cache_spec=NS(block_size=16))
    runner.kv_cache_config = NS(kv_cache_groups=[group], num_blocks=4)
    runner._bind_nano_history()
    store = runner.nano_hot
    assert store is not None
    try:
        runner._zero_block_ids([1, 2])
        m = meta([0, 4], [[2, 1]], 4)
        m.max_seq_len = 32
        m.seq_lens = torch.tensor([18], device=device, dtype=torch.int32)
        m.slot_mapping = torch.tensor([46, 47, 16, 17], device=device)
        x = torch.randn(4, 64, device=device).half()
        prefix = meta([0, 14], [[2, 1]], 14)
        prefix.slot_mapping = torch.arange(32, 46, device=device)
        with lane_scope(RunnerScope("prefill"), workspace_manager=None):
            for layer in layers.values():
                layer._write_kv(x.repeat(4, 1)[:14], prefix)
            ref = [paged_decode(layer, x, m) for layer in layers.values()]
        assert (store.group_to_slot == -1).all()
        assert store.ready[32:48].all() and store.ready[16:18].all()
        for layer, expected in zip(layers.values(), ref):
            actual = paged_decode(layer, x, m)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert store.miss_count.item() == 18
        # Reuse the prefix page. Reallocate only the rejected suffix page.
        runner._zero_block_ids([1])
        assert (store.group_to_slot[:, 32:48] >= 0).all()
        assert (store.group_to_slot[:, 16:32] == -1).all()
        for layer in layers.values():
            paged_decode(layer, -x, m)
            assert store.miss_count.item() == 2
    finally:
        clear_layer_kv_caches(layers.values())
        store.close()


@torch.inference_mode()
def test_nano_hot_wake_up():
    from vllm.v1.kv_offload.host.device.history import HostHistoryStore
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.block_tables = NS(init_block_table_layout_tensors=lambda: None)
    shape = nano_hot_shape(4, 352, 1, 1)
    store = runner.nano_hot = HostHistoryStore(shape, ["a"], device=device)
    try:
        # CuMem discards the KV allocation, but graphs retain its addresses.
        page_of = store.page_of
        page_of.zero_()
        store.wanted_count.fill_(13)
        store.group_to_slot.zero_()
        runner.post_kv_cache_wake_up()
        runner._zero_block_ids([1])
        slots = torch.tensor([352], device=device)
        row = torch.full((1, 512), 42, dtype=torch.int8, device=device)
        layer = store.layer("a")
        layer.write_rows(row, slots)
        assert store.page_of is page_of
        assert torch.equal(layer.host_device[1, 0, 0], row[0])
        assert store.wanted_count.item() == 0
        ids = layer.gather_slots(slots.view(1, 1))
        assert torch.equal(layer.hot_rows[ids.long().item(), 0], row[0])
    finally:
        store.close()


@pytest.mark.parametrize("verify", [2, 4])
@torch.inference_mode()
def test_nano_hot_mixed_prefix(monkeypatch, verify):
    from vllm.model_executor.models.mistral5_paged import bind_hot_pool

    torch.manual_seed(97)
    cfg = NS(
        hidden_size=64,
        num_attention_heads=4,
        head_dim=256,
        dsa=dict(head_dim=128, n_heads=4, norm_eps=1e-6, topk=2048),
    )
    layer = SparseMQA(cfg, 1, "attn").half().to(device)
    # The one-row request reads page 3, first populated by the prefill
    # in this same batch. V2 sorts by query length, not dependency order.
    starts = [0, 1, 1 + verify, 1 + verify + 22]
    m = meta(starts, [[3, 1], [2, 0], [3, 4]], starts[-1])
    m.max_seq_len, m.max_query_len = 22, 22
    m.query_start_loc_cpu = m.query_start_loc.cpu()
    m.seq_lens = torch.tensor([17, 12, 22], device=device, dtype=torch.int32)
    pos = torch.tensor([16, *range(12 - verify, 12), *range(22)], device=device)
    req = torch.tensor([0] + [1] * verify + [2] * 22, device=device)
    m.slot_mapping = m.block_table_tensor[req, pos // 16] * 16 + pos % 16
    x = torch.randn(starts[-1], 64, device=device).half()
    cold = pack_int8(
        torch.randn(80, 640, device=device).half().split((256, 256, 128), -1)
    ).view(5, 16, 648)
    layer.kv_cache = cold.clone()
    calls = []

    def prefill(layer, x, q, history, positions, dense):
        from vllm.model_executor.models.mistral5_attention import unpack_int8

        calls.append(len(q))
        k, v, _ = unpack_int8(history, (256, 256, 128))
        mask = torch.arange(len(k), device=device)[None, :] > positions[:, None]
        return layer._attend(q, k.float(), v.float(), mask).half()

    monkeypatch.setattr(sm, "prefill_attention", prefill)
    with override_forward_context(ForwardContext({}, {"attn": m}, {})):
        ref = layer(x, pos)
        expected = layer.kv_cache
        layer.packed = sm.combine(layer.wq, layer.wk, layer.wv, layer.indexer.wk)
        layer.kv_cache = cold[..., 512:].contiguous()
        store = bind_hot_pool({"attn": layer}, nano_hot_shape(5, 16, 1, 3))
        try:
            store.begin_blocks([1, 2, 3, 4])
            layer.host_history.copy_(cold[..., :512])
            # Only the verifier has history from an earlier step.
            store.ready[32 : 32 + 12 - verify] = 1
            out = layer(x, pos)
            assert calls == [22]
            assert store.ready[48:64].all()
            torch.testing.assert_close(out, ref, rtol=0.02, atol=0.003)
            if interp:
                assert torch.equal(layer.kv_cache, expected[..., 512:])
                assert torch.equal(layer.host_history, expected[..., :512])
        finally:
            store.close()
