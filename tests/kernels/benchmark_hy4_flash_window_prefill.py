# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compare Hy4 attention on one V100: 2048 new rows, cold and at 30K."""

from statistics import median

import torch
from pytest import MonkeyPatch

from tests.kernels.test_hy4_flash_paged import PagedLayer
from tests.kernels.test_hy4_flash_window_prefill import (
    assert_head_parity,
    make_window_layer,
)
from vllm.models.hy_v4_flash.sm70.cache import FlashMetadata, QuerySpan
from vllm.models.hy_v4_flash.sm70.kernels import paged_attention
from vllm.models.hy_v4_flash.sm70.window_prefill import (
    expand_window_kv,
    flash_window_attention,
)


def time_ms(fn):
    for _ in range(3):
        fn()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = []
    for _ in range(5):
        start.record()
        for _ in range(20):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / 20)
    return median(samples)


@torch.inference_mode()
def measure(cache_dtype, prefix):
    rows = 2048
    length = prefix + rows
    with MonkeyPatch.context() as mp:
        layer, cfg, _, rng = make_window_layer(mp, cache_dtype, rows)
        paged = PagedLayer(layer, cfg, length)
        table = paged.tables[layer.attn.prefix]
        cache = layer.attn.kv_cache
        page = cache.shape[1]
        pos = torch.arange(length, device="cuda")
        slots = table[0, pos // page].long() * page + pos % page
        span = QuerySpan(0, rows, prefix, length)
        main = FlashMetadata(
            spans=(span,),
            block_table=table,
            slot_mapping=slots[prefix:],
            num_actual_tokens=rows,
            query_start_loc=torch.tensor([0, rows], device="cuda", dtype=torch.int32),
            seq_lens=torch.tensor([length], device="cuda", dtype=torch.int32),
            decode=False,
            counts=None,
            index_workspace=None,
        )

        def normal(*shape):
            return torch.randn(
                *shape, device="cuda", dtype=torch.float16, generator=rng
            )

        if prefix:
            layer._write_device_cache(
                normal(prefix, layer.kv_lora_rank),
                normal(prefix, layer.qk_rope_head_dim),
                slots[:prefix],
            )
        qn = normal(rows, layer.num_local_heads, layer.qk_nope_head_dim)
        qp = normal(rows, layer.num_local_heads, layer.qk_rope_head_dim)
        kv = normal(rows, layer.kv_lora_rank)
        kp = normal(rows, layer.qk_rope_head_dim)
        indices = layer.topk_indices_buffer[:rows, : layer.width]
        prefill = {0}

        def old():
            q = layer._latent_query(qn, qp)
            counts = layer._eager_physical_slots(main, indices, page)
            layer._write_device_cache(kv, kp, main.slot_mapping)
            return layer._project_latent(
                paged_attention(
                    q,
                    cache,
                    indices,
                    counts,
                    layer.learnable_sink_param,
                    layer.scaling,
                    layer.kv_lora_rank,
                )
            )

        def new():
            return layer._window_prefill_output(qn, qp, kv, kp, main, prefill)

        def expand():
            return expand_window_kv(layer, table[0], span)

        ref, actual = old(), new()
        assert_head_parity(actual, ref)
        rel_rms = (actual.float() - ref.float()).norm() / ref.float().norm()
        del actual, ref
        old_ms, new_ms, expand_ms = (time_ms(fn) for fn in (old, new, expand))
        key, value = expand()
        # Includes Q layout and sink; excludes the separately timed KV expansion.
        flash_ms = time_ms(lambda: flash_window_attention(layer, qn, qp, key, value))
        print(
            f"{cache_dtype:11s} {prefix:6d} {old_ms:9.3f} {new_ms:9.3f} "
            f"{expand_ms:9.3f} {flash_ms:9.3f} {rel_rms.item():.3g}",
            flush=True,
        )


if __name__ == "__main__":
    print("KV          prefix    old_ms    new_ms expand_ms  flash_ms rel_RMS")
    for cache_dtype in ("fp8_ds_mla", "int8_ds_mla", "float16"):
        for prefix in (0, 30 * 1024):
            measure(cache_dtype, prefix)
