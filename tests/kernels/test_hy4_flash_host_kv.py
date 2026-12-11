# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hy4 Flash attention with the main cache in host pages (CPU).

Two arms run the same layer, weights, block tables and prefill chunks:

* GPU placement: the main cache is a bound paged tensor.
* Host placement: rows are encoded into staging, written to host pages, and
  every prefill pass gathers its selected rows into a hot pool first.

Hot rows are byte copies and the selection columns keep their order, so the
outputs must be identical, and the host page bytes must equal the paged rows.
"""

import os

import pytest
import torch

from tests.kernels.test_hy4_flash_paged import PagedLayer, make_layer, text_config
from vllm.config import DeviceConfig, VllmConfig
from vllm.models.qwen4_exp.nvidia.host_kv import history

CUTS = (5, 37, 300, 599)
LENGTH = 600
PASS_ROWS = 7


@pytest.fixture
def should_do_global_cleanup_after_test() -> bool:
    return False


@pytest.fixture(autouse=True)
def _torch_linear(monkeypatch):
    # The CPU interpreter runner selects the CPU platform, whose GEMM needs
    # weights repacked at load time; these layers keep plain FP16 weights.
    from vllm.model_executor.layers import linear, utils

    monkeypatch.setattr(
        linear, "dispatch_unquantized_gemm", lambda: utils.default_unquantized_gemm
    )


def hy4_layer(cache_dtype: str, monkeypatch):
    vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    vllm_config.cache_config.cache_dtype = cache_dtype
    config = text_config()
    if cache_dtype != "auto":
        # The packed rows need the real 512 latent and 64 RoPE channels.
        config.kv_lora_rank = 512
        config.qk_rope_head_dim = config.swa_qk_rope_head_dim = 64
        config.compressed_indexer_head_dim = 128
    model = make_layer(vllm_config, config, 0, LENGTH, monkeypatch)
    torch.manual_seed(31)
    for weight in model.parameters():
        weight.normal_(std=0.15)
    x = torch.randn(LENGTH, config.hidden_size).half()
    return vllm_config, model, x


def run_chunks(paged: PagedLayer, x: torch.Tensor, before_last=None):
    outputs, start = [], 0
    for end in (*CUTS, LENGTH):
        if end == LENGTH and before_last is not None:
            before_last()
        outputs.append(paged.step((x[start:end], start, 0)))
        start = end
    return outputs


def gpu_arm(cache_dtype, monkeypatch):
    vllm_config, model, x = hy4_layer(cache_dtype, monkeypatch)
    paged = PagedLayer(model, vllm_config, LENGTH)
    outputs = run_chunks(paged, x)
    return vllm_config, model, x, outputs, model.attn.kv_cache.clone()


def host_arm(vllm_config, model, x, host, before_last=None):
    paged = PagedLayer(model, vllm_config, LENGTH)
    # Host placement binds no main cache tensor.
    model.attn.kv_cache = torch.empty(0)
    model.attn.host_history = host
    try:
        return run_chunks(paged, x, before_last)
    finally:
        del model.attn.host_history


@pytest.mark.skipif(
    not hasattr(history, "for_each_slot_pass")
    or os.environ.get("TRITON_INTERPRET") != "1",
    reason="needs the row-mode host history store and the CPU interpreter",
)
@pytest.mark.parametrize("cache_dtype", ["fp8_ds_mla", "int8_ds_mla", "auto"])
@torch.inference_mode()
def test_host_store_matches_gpu_placement(cache_dtype, monkeypatch):
    vllm_config, model, x, expected, cache = gpu_arm(cache_dtype, monkeypatch)
    blocks, kbs, row_elems = cache.shape
    row_bytes = row_elems * cache.element_size()
    shape = history.HostHistoryShape(
        num_blocks=blocks,
        kernel_blocks_per_block=1,
        kernel_block_tokens=kbs,
        num_layers=1,
        kv_heads=1,
        head_dim=row_bytes,
        dtype=torch.uint8,
        hot_slots=PASS_ROWS * model.width,
        max_requests=1,
        selection_width=model.width,
        max_write_rows=LENGTH,
        row_groups=model.width,
        read_rows=PASS_ROWS,
        prefill_gather="passes",
        group_tokens=4,
        planes=1,
    )

    def new_store():
        store = history.HostHistoryStore(shape, [model.attn.prefix], device="cpu")
        store.bind_pages([(hid, blocks - hid) for hid in range(1, blocks)])
        store.begin_blocks(list(range(1, blocks)))
        return store

    store = new_store()
    actual = host_arm(vllm_config, model, x, store.layer(model.attn.prefix))
    for got, want in zip(actual, expected):
        assert torch.equal(got, want)
    for block in range(1, blocks):
        assert torch.equal(
            store.host_page(block)[0].reshape(kbs, row_bytes),
            cache[block].contiguous().view(torch.uint8),
        )

    # Reverse check: one host byte of token 0, which every row reads, changes
    # the next chunk once the hot pool no longer holds it.
    store = new_store()
    first = int(PagedLayer(model, vllm_config, LENGTH).tables[model.attn.prefix][0, 0])

    def corrupt():
        store.host_page(first)[0].view(-1)[1] ^= 0x10
        # Evict every resident group so the next chunk re-reads host pages.
        store.group_to_slot.fill_(-1)
        store.slot_owner.fill_(-1)

    actual = host_arm(
        vllm_config, model, x, store.layer(model.attn.prefix), before_last=corrupt
    )
    assert not torch.equal(actual[-1], expected[-1])
