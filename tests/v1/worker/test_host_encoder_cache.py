# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for host-resident encoder cache entries in the MRv2 gather.

An ECCPUConnector consumer leaves loaded encoder outputs in the host region
and copies each step's rows into a staging buffer. The gather must produce the
same bytes as gathering from whole entries loaded onto the device. The batched
copy is replaced by a host memmove; the entries come from the real
`ECCPUWorker.start_load_caches`.
"""

import ctypes
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.distributed.ec_transfer.ec_connector.cpu.common import (
    ECCPUConnectorMetadata,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.worker import ECCPUWorker
from vllm.multimodal.inputs import PlaceholderRange
from vllm.v1.worker.gpu.mm import encoder_runner
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.mm.encoder_runner import EncoderRunner

DTYPE = torch.float16
BLOCK_SIZE = 32  # bytes; one 16-wide fp16 row per block
MAX_TOKENS = 8


def _host_copy(src, dst, sizes, **kwargs):
    for s, d, n in zip(src.tolist(), dst.tolist(), sizes.tolist()):
        ctypes.memmove(d, s, n)


def _feature(mm_hash, offset, length, is_embed=None):
    if is_embed is not None:
        is_embed = torch.tensor(is_embed)
    return SimpleNamespace(
        identifier=mm_hash, mm_position=PlaceholderRange(offset, length, is_embed)
    )


def _runner(encoder_cache, width, host):
    return EncoderRunner(
        model=SimpleNamespace(),
        max_num_tokens=MAX_TOKENS,
        hidden_size=width,
        encoder_cache=encoder_cache,
        dtype=DTYPE,
        device=torch.device("cpu"),
        host_encoder_cache=host,
    )


@pytest.fixture
def host_copy(monkeypatch):
    monkeypatch.setattr(encoder_runner, "swap_blocks_batch", _host_copy)


# Request 1 holds image "a" after two text tokens. Request 2 shares "a" and
# adds "b", whose placeholder embeds only some of its positions.
REQUESTS = {
    "r1": (10, [_feature("a", 2, 6)]),
    "r2": (14, [_feature("a", 0, 6), _feature("b", 7, 5, [1, 0, 1, 1, 0])]),
}
ITEMS = {"a": ([9, 3, 4, 0, 7, 8], 6), "b": ([12, 13, 2], 3)}  # block ids, rows


@pytest.mark.parametrize("width", [16, 11])
def test_gather_matches_whole_item_load(host_copy, width):
    """Chunked prefill of two requests sharing an image, plus the drafter's
    lookahead gather, yields the bytes of whole-item device entries; a byte
    changed in the host region shows up in the gathered rows."""
    region = torch.randint(-128, 128, (16, BLOCK_SIZE), dtype=torch.int8)
    worker = object.__new__(ECCPUWorker)
    worker._region = SimpleNamespace(blocks=region, block_size_bytes=BLOCK_SIZE)
    worker._dtype = DTYPE

    host_cache, whole_cache = EncoderCache(), EncoderCache()
    loads = {}
    for mm_hash, (block_ids, rows) in ITEMS.items():
        loads[mm_hash] = (0, block_ids, (rows, width))
        flat = region[block_ids].reshape(-1).view(DTYPE)
        whole_cache.encoder_outputs[mm_hash] = (
            flat[: rows * width].view(rows, width).clone()
        )
    worker.start_load_caches(
        host_cache.encoder_outputs, ECCPUConnectorMetadata(loads=loads)
    )
    for cache in (host_cache, whole_cache):
        for req_id, (_, features) in REQUESTS.items():
            cache.add_request(req_id, features)
    host, whole = _runner(host_cache, width, True), _runner(whole_cache, width, False)

    req_ids = list(REQUESTS)
    prefill = np.array([REQUESTS[r][0] for r in req_ids])
    computed = np.zeros(2, dtype=np.int64)
    steps = 0
    while (computed < prefill).any():
        scheduled = np.minimum(prefill - computed, MAX_TOKENS // 2)
        query_start = np.concatenate(([0], np.cumsum(scheduled)))
        args = (req_ids, int(scheduled.sum()), scheduled, query_start, prefill)
        for lookahead in (0, 1):  # the target, then the drafter
            got, got_mask = host.gather_mm_embeddings(
                *args, computed + lookahead, num_lookahead_tokens=lookahead
            )
            want, want_mask = whole.gather_mm_embeddings(
                *args, computed + lookahead, num_lookahead_tokens=lookahead
            )
            assert torch.equal(got_mask, want_mask)
            assert len(got) == len(want)
            for g, w in zip(got, want):
                assert g.shape == w.shape
                assert torch.equal(g.view(torch.int16), w.view(torch.int16))
        computed += scheduled
        steps += 1
    assert steps == 4

    # Change one byte of a's last row; gathering it must differ.
    block_ids, rows = ITEMS["a"]
    offset = (rows - 1) * width * DTYPE.itemsize
    region[block_ids[offset // BLOCK_SIZE], offset % BLOCK_SIZE] += 1
    computed = np.array([7, 5])
    scheduled = np.array([1, 1])
    last_row = (req_ids, 2, scheduled, np.array([0, 1, 2]), prefill, computed)
    got, _ = host.gather_mm_embeddings(*last_row)
    want, _ = whole.gather_mm_embeddings(*last_row)
    assert not torch.equal(got[0].view(torch.int16), want[0].view(torch.int16))


def test_staging_holds_one_step_of_rows():
    """The device side of a host-resident cache is one step's rows wide,
    including DeepStack's multiscale features."""
    model = SimpleNamespace(visual_dim=16, multiscale_dim=48)
    runner = EncoderRunner(
        model=model,
        max_num_tokens=MAX_TOKENS,
        hidden_size=16,
        encoder_cache=EncoderCache(),
        dtype=DTYPE,
        device=torch.device("cpu"),
        host_encoder_cache=True,
    )
    assert runner.host_staging is not None
    assert runner.host_staging.nbytes == MAX_TOKENS * 64 * DTYPE.itemsize
    assert _runner(EncoderCache(), 16, False).host_staging is None
