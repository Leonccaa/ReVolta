# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

import pytest
import torch

from tests.kernels.test_hy4_flash_paged import PagedLayer, make_layer, text_config
from vllm.config import DeviceConfig, VllmConfig
from vllm.model_executor.layers.linear import LinearBase
from vllm.models.hy_v4_flash.sm70 import attention
from vllm.models.hy_v4_flash.sm70.cache import FlashMetadata, QuerySpan
from vllm.models.hy_v4_flash.sm70.capture import SelectionCapture
from vllm.models.hy_v4_flash.sm70.kernels import (
    pack_ds_mla_torch,
    paged_attention,
    paged_attention_torch,
)
from vllm.models.hy_v4_flash.sm70.window_prefill import (
    prefill_requests,
    window_prefill,
)
from vllm.platforms import current_platform


@pytest.fixture
def should_do_global_cleanup_after_test() -> bool:
    return False


@pytest.mark.parametrize(
    "layer_idx,query_rows,route",
    [
        (1, 5, "flash"),
        (0, 5, "sparse"),
        (1, 1, "splitk"),
        (0, 1, "splitk"),
        (1, 4, "splitk"),
        (0, 4, "splitk"),
    ],
)
@torch.inference_mode()
def test_attention_dispatch(monkeypatch, layer_idx, query_rows, route):
    from vllm.models.hy_v4_flash.sm70 import dsa_prefill

    cfg = VllmConfig(device_config=DeviceConfig(device="cpu"))
    cfg.speculative_config = SimpleNamespace(num_speculative_tokens=3)
    model = text_config()
    model.kv_lora_rank = 512
    model.qk_nope_head_dim = model.swa_qk_nope_head_dim = 192
    model.qk_rope_head_dim = model.swa_qk_rope_head_dim = 64
    model.swa_v_head_dim = 256
    layer = make_layer(cfg, model, layer_idx, query_rows, monkeypatch)
    for module in layer.modules():
        if isinstance(module, LinearBase):
            module.cpu_linear = torch.nn.functional.linear
    for weight in layer.parameters():
        weight.zero_()
    prefix = 9
    cache = PagedLayer(layer, cfg, prefix + query_rows)
    main = SimpleNamespace(
        spans=(QuerySpan(0, query_rows, prefix, prefix + query_rows),),
        block_table=cache.tables[layer.attn.prefix],
        slot_mapping=torch.arange(query_rows),
        num_actual_tokens=query_rows,
        seq_lens=torch.full((query_rows,), prefix + query_rows),
        decode=route == "splitk",
        counts=torch.full((query_rows,), prefix + query_rows, dtype=torch.int32),
    )
    metadata = {layer.attn.prefix: main}
    if layer.indexer is not None:
        metadata.update(
            {layer.indexer.k_cache.prefix: main, layer.indexer.tail_cache.prefix: main}
        )
        monkeypatch.setattr(layer.indexer, "decode_groups", Mock())
    monkeypatch.setattr(
        attention,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata=metadata),
    )
    monkeypatch.setattr(current_platform, "is_device_capability", lambda *_: True)
    monkeypatch.setattr(attention, "decode_slots", Mock())
    monkeypatch.setattr(
        attention,
        "current_workspace_manager",
        Mock(return_value=SimpleNamespace(get_simultaneous=lambda *_: (None, None))),
    )
    monkeypatch.setattr(layer, "_eager_slots", Mock(return_value=main.counts))
    monkeypatch.setattr(layer, "_write_device_cache", Mock())
    paths = {
        "flash": Mock(
            return_value=torch.zeros(
                query_rows, layer.num_local_heads, layer.v_head_dim, dtype=torch.float16
            )
        ),
        "sparse": Mock(
            return_value=torch.zeros(
                query_rows, layer.num_local_heads, 512, dtype=torch.float16
            )
        ),
        "splitk": Mock(
            return_value=torch.zeros(
                query_rows, layer.num_local_heads, 512, dtype=torch.float16
            )
        ),
    }
    monkeypatch.setattr(attention, "window_prefill", paths["flash"])
    monkeypatch.setattr(dsa_prefill, "sparse_prefill", paths["sparse"])
    monkeypatch.setattr(attention, "paged_attention_splitk", paths["splitk"])
    rotate = Mock()
    monkeypatch.setattr(attention.ops, "rotary_embedding", rotate)
    with patch.object(
        torch.Tensor, "is_cuda", new_callable=PropertyMock, return_value=True
    ):
        layer(
            torch.arange(prefix, prefix + query_rows),
            torch.zeros(query_rows, model.hidden_size, dtype=torch.float16),
        )
    assert {name: path.call_count for name, path in paths.items()} == {
        name: int(name == route) for name in paths
    }
    assert rotate.call_count == int(route == "splitk")
    layer._write_device_cache.assert_called_once()


@torch.inference_mode()
def test_mixed_request_dispatch_and_row_order(monkeypatch):
    cfg = VllmConfig(device_config=DeviceConfig(device="cpu"))
    cfg.speculative_config = SimpleNamespace(num_speculative_tokens=3)
    layer = make_layer(cfg, text_config(), 1, 16, monkeypatch)
    layer.kv_b_proj.weight.zero_()
    weight = layer.kv_b_proj.weight.view(layer.num_local_heads, -1, layer.kv_lora_rank)
    weight[:, layer.qk_nope_head_dim :, 0] = 1

    # Decode, prefill, verify, short prefill (ambiguous), prefill continuation.
    spans = (
        QuerySpan(0, 1, 9, 10),
        QuerySpan(1, 6, 0, 5),
        QuerySpan(6, 10, 9, 13),
        QuerySpan(10, 11, 0, 1),
        QuerySpan(11, 16, 18, 23),
    )
    prefill = prefill_requests(spans, layer.verify_rows)
    assert prefill == {1, 4}
    assert prefill_requests(spans, 1) == {1, 2, 4}
    main = FlashMetadata(
        spans=spans,
        block_table=torch.arange(1, 6, dtype=torch.int32)[:, None],
        slot_mapping=torch.cat(
            [torch.arange(p, n) + r * 256 for r, (_, _, p, n) in enumerate(spans, 1)]
        ),
        num_actual_tokens=16,
        query_start_loc=torch.tensor([0, 1, 6, 10, 11, 16]),
        seq_lens=torch.tensor([s.length for s in spans]),
        decode=False,
        decode_query_len=layer.verify_rows,
        counts=None,
        index_workspace=None,
    )
    layer.attn.bind_kv_cache(torch.empty(6, 256, 24, dtype=torch.float16))
    capture = SelectionCapture((layer.layer_idx,), len(spans), 4, layer.width, "cpu")
    layer.selection_capture = capture
    kv_c = torch.empty(16, layer.kv_lora_rank, dtype=torch.float16)
    k_pe = torch.empty(16, layer.qk_rope_head_dim, dtype=torch.float16)
    stamps = torch.arange(16).half()[:, None, None].expand(-1, layer.num_local_heads, 1)
    q_nope = stamps.expand(-1, -1, layer.qk_nope_head_dim)
    q_pe = stamps.expand(-1, -1, layer.qk_rope_head_dim)

    with (
        patch.object(layer, "_write_device_cache") as write,
        patch.object(
            attention,
            "window_prefill",
            side_effect=lambda layer, qn, *_: qn[..., :1].expand(
                -1, -1, layer.v_head_dim
            ),
        ) as flash,
        patch.object(
            attention,
            "paged_attention",
            side_effect=lambda q, *args: q[..., -1:].expand(-1, -1, layer.kv_lora_rank),
        ) as legacy,
    ):
        out = layer._window_prefill_output(q_nope, q_pe, kv_c, k_pe, main, prefill)
    write.assert_called_once()
    torch.testing.assert_close(write.call_args.args[2], main.slot_mapping)
    assert [call.args[-1] for call in flash.call_args_list] == [spans[1], spans[4]]
    legacy.assert_called_once()
    assert legacy.call_args.args[0][:, 0, -1].tolist() == [0, 6, 7, 8, 9, 10]
    torch.testing.assert_close(out, stamps.expand_as(out), atol=0, rtol=0)
    for req, (begin, end, _, length) in enumerate(spans):
        kept = min(4, end - begin)
        assert capture.counts[0, req].tolist() == [0] * (4 - kept) + list(
            range(length - kept + 1, length + 1)
        )
        assert capture.slots[0, req, -1, :length].tolist() == list(
            range((req + 1) * 256, (req + 1) * 256 + length)
        )


def make_window_layer(monkeypatch, cache_dtype, rows):
    cfg = VllmConfig(device_config=DeviceConfig(device="cpu"))
    cfg.speculative_config = SimpleNamespace(num_speculative_tokens=3)
    cfg.cache_config.cache_dtype = cache_dtype
    model_cfg = text_config()
    model_cfg.kv_lora_rank = 512
    model_cfg.swa_num_attention_heads = 16
    model_cfg.swa_qk_nope_head_dim = 192
    model_cfg.swa_qk_rope_head_dim = 64
    model_cfg.swa_v_head_dim = 256
    layer = make_layer(cfg, model_cfg, 1, rows, monkeypatch, device="cuda")
    rng = torch.Generator(device="cuda").manual_seed(857)
    for weight in layer.parameters():
        if weight.ndim == 2:
            weight.normal_(std=weight.shape[-1] ** -0.5, generator=rng)
        else:
            weight.fill_(1)
    layer.learnable_sink_param.copy_(torch.linspace(-2, 5, 16, device="cuda"))
    return layer, cfg, model_cfg.hidden_size, rng


def assert_head_parity(out, ref):
    actual, expected = out.float(), ref.float()
    rel_rms = (actual - expected).norm() / expected.norm()
    assert rel_rms < 5e-3, f"relative RMS {rel_rms.item():.3g}"
    torch.testing.assert_close(actual, expected, atol=6e-3, rtol=5e-3)


@torch.inference_mode()
def test_window_prefill_tp4_dcp4_local_heads(monkeypatch):
    cfg = VllmConfig(device_config=DeviceConfig(device="cpu"))
    cfg.parallel_config.decode_context_parallel_size = 4
    cfg.speculative_config = SimpleNamespace(num_speculative_tokens=5)
    cfg.cache_config.cache_dtype = "int8_ds_mla"
    model = text_config()
    model.swa_num_attention_heads = 64
    model.swa_qk_nope_head_dim = 192
    model.swa_qk_rope_head_dim = 64
    model.swa_v_head_dim = 256
    model.kv_lora_rank = 512
    volta = (
        current_platform.is_cuda()
        and torch.cuda.is_available()
        and current_platform.is_device_capability(70)
    )
    device = "cuda" if volta else "cpu"
    layer = make_layer(cfg, model, 1, 8, monkeypatch, world=4, rank=2, device=device)
    assert layer.dcp_group is None and not layer.attn.spec.dcp_sharded
    assert layer.num_local_heads == 16 and layer.verify_rows == 6

    rng = torch.Generator().manual_seed(857)

    def rand(*shape):
        return torch.randn(*shape, generator=rng).to(device=device, dtype=torch.float16)

    head_slice = slice(32, 48)
    q_weights = rand(64, 256, model.q_lora_rank) * model.q_lora_rank**-0.5
    kv_weights = rand(64, 448, 512) * 512**-0.5
    sinks = torch.linspace(-2, 8, 64, device=device)
    for param, weights in (
        (layer.q_b_proj.weight, q_weights.flatten(0, 1)),
        (layer.kv_b_proj.weight, kv_weights.flatten(0, 1)),
        (layer.learnable_sink_param, sinks),
    ):
        param.weight_loader(param, weights)
    if not volta:
        for proj in (layer.q_b_proj, layer.kv_b_proj):
            proj.cpu_linear = torch.nn.functional.linear
    assert torch.equal(layer.q_b_proj.weight, q_weights[head_slice].flatten(0, 1))
    assert torch.equal(layer.learnable_sink_param, sinks[head_slice])
    assert torch.equal(
        layer.kv_b_proj.weight.view(16, 448, 512), kv_weights[head_slice]
    )
    q_c = rand(8, model.q_lora_rank)
    q = layer.q_b_proj(q_c)[0].view(8, 16, 256)
    q_nope, q_pe = q.split((192, 64), dim=-1)

    prefix, length = 520, 528
    paged = PagedLayer(layer, cfg, length)
    table = paged.tables[layer.attn.prefix][0]
    cache = layer.attn.kv_cache
    page = cache.shape[1]
    pos = torch.arange(length, device=device)
    cache[table[pos // page].long(), pos % page] = pack_ds_mla_torch(
        rand(length, 512), rand(length, 64), cache.dtype
    )
    main = SimpleNamespace(
        num_actual_tokens=8,
        spans=(QuerySpan(0, 8, prefix, length),),
        block_table=table[None],
    )
    slots = layer.topk_indices_buffer[:, : layer.width]
    counts = layer._eager_physical_slots(main, slots, page)
    latent_attention = paged_attention if volta else paged_attention_torch
    ref = layer._project_latent(
        latent_attention(
            layer._latent_query(q_nope, q_pe),
            cache,
            slots,
            counts,
            layer.learnable_sink_param,
            layer.scaling,
            layer.kv_lora_rank,
        )
    )

    def flash_cpu(q, k, v, out, dropout, scale, causal, left, right, *args):
        assert causal and (left, right) == (511, 0)
        scores = (q.float() @ k.float().transpose(-2, -1)) * scale
        delta = torch.arange(k.size(-2) - q.size(-2), k.size(-2))[:, None]
        delta = delta - torch.arange(k.size(-2))
        scores.masked_fill_((delta < 0) | (delta > left), -torch.inf)
        return (scores.softmax(-1) @ v.float()).half(), scores.logsumexp(-1), None, None

    if not volta:
        monkeypatch.setitem(
            sys.modules,
            "flash_attn_v100.flash_attn_interface",
            SimpleNamespace(_flash_attn_forward=flash_cpu),
        )
    out = window_prefill(layer, q_nope, q_pe, table, main.spans[0])
    assert_head_parity(out, ref)

    # Rank 0's sink slice must not pass the rank 2 comparison.
    layer.learnable_sink_param.copy_(sinks[:16])
    wrong = window_prefill(layer, q_nope, q_pe, table, main.spans[0])
    with pytest.raises(AssertionError):
        assert_head_parity(wrong, ref)


@pytest.mark.skipif(
    not current_platform.is_cuda()
    or not torch.cuda.is_available()
    or not current_platform.is_device_capability(70),
    reason="Flash-V100 requires a Volta GPU",
)
@pytest.mark.parametrize("cache_dtype", ["fp8_ds_mla", "int8_ds_mla", "float16"])
@pytest.mark.parametrize(
    "requests",
    [
        ((0, 37),),
        ((0, 512),),
        ((0, 513),),
        ((129, 25),),
        ((640, 25),),
        ((0, 37), (0, 25)),
        ((33, 1), (129, 25), (640, 4), (639, 25)),
    ],
    ids=["short", "512", "513", "short-prefix", "long-prefix", "multi", "mixed"],
)
@torch.inference_mode()
def test_flash_window_prefill_matches_latent(monkeypatch, cache_dtype, requests):
    length = max(prefix + rows for prefix, rows in requests)
    layer, cfg, hidden, rng = make_window_layer(
        monkeypatch, cache_dtype, length * len(requests)
    )
    # Observe the per-head V vectors, before o_proj and with a constant 1/2 gate.
    layer.linear_gate.weight.zero_()
    x = [
        torch.randn(
            prefix + rows, hidden, device="cuda", dtype=torch.float16, generator=rng
        )
        for prefix, rows in requests
    ]

    def run():
        paged = PagedLayer(layer, cfg, length, requests=len(requests))
        if any(p for p, _ in requests):
            paged.step(
                *((a[:p], 0, i * 17) for i, (a, (p, _)) in enumerate(zip(x, requests)))
            )
        heads = []
        handle = layer.o_proj.register_forward_pre_hook(
            lambda _, args: heads.append(args[0] * 2)
        )
        paged.step(
            *((a[p:], p, i * 17) for i, (a, (p, _)) in enumerate(zip(x, requests)))
        )
        handle.remove()
        return heads[0].view(-1, layer.num_local_heads, layer.v_head_dim)

    with patch.object(attention, "prefill_requests", return_value=set()):
        ref = run()
    with patch.object(
        attention, "window_prefill", wraps=attention.window_prefill
    ) as flash:
        actual = run()
    selected = [call.args[-1] for call in flash.call_args_list]
    query_rows = [rows for _, rows in requests if rows > layer.verify_rows]
    assert [s.end - s.begin for s in selected[-len(query_rows) :]] == query_rows
    start = 0
    for _, rows in requests:
        assert_head_parity(actual[start : start + rows], ref[start : start + rows])
        start += rows
    delta = actual.float() - ref.float()
    print(
        f"{cache_dtype} {requests}: rel RMS={delta.norm() / ref.float().norm():.3g}, "
        f"max abs={delta.abs().max():.3g}"
    )

    if requests == ((0, 513),) and cache_dtype == "float16":
        from flash_attn_v100 import flash_attn_interface

        native = flash_attn_interface._flash_attn_forward

        def wrong_window(*args):
            assert args[7:9] == (511, 0)
            return native(*args[:7], 512, *args[8:])

        # Position 512 can now see position 0, just outside the correct window.
        assert_head_parity(actual[-1], ref[-1])
        with patch.object(flash_attn_interface, "_flash_attn_forward", wrong_window):
            wrong = run()
        with pytest.raises(AssertionError):
            assert_head_parity(wrong[-1], ref[-1])
