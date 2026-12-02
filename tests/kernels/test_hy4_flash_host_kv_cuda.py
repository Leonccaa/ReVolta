# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hy4 Flash host-placed main KV on one CUDA device.

Every case compares host placement (real ``HostHistoryStore``, ``planes=1``)
with GPU placement of the same layer, weights, prefix and inputs, bit for bit:

* decode / verify rows, host path recorded in a CUDA graph and replayed over
  changing selections with the hot pool evicting;
* a 600-token prefill chunk split into many hot-pool passes;
* the DFly2 draft context read (``read_rows``), eager and replayed in a graph
  after a history block is rebound to another host page.

``group_tokens`` of 1 and 4 stand in for DCP4 and DCP1 on one device. Each
reverse check changes one host byte and must change the output.
"""

import contextlib
import os
from types import SimpleNamespace

import pytest
import torch

from tests.kernels.test_hy4_flash_paged import PagedLayer, make_layer, text_config
from vllm.config import DeviceConfig, VllmConfig
from vllm.forward_context import set_forward_context
from vllm.models.hy_v4_flash.nvidia.dfly2 import DraftContext, gather_context
from vllm.models.hy_v4_flash.sm70.kernels import pack_ds_mla_torch, paged_attention
from vllm.models.qwen4_exp.nvidia.host_kv import history
from vllm.v1.attention.backend import CommonAttentionMetadata

CUDA = pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") == "1" or not torch.cuda.is_available(),
    reason="Requires CUDA without the Triton interpreter",
)
FORMATS = ["fp8_ds_mla", "int8_ds_mla", "auto"]
LENGTH = 3200  # token capacity of each request
FLIP = 0x40  # flips an exponent / high bit of the first value in a row


@pytest.fixture
def should_do_global_cleanup_after_test() -> bool:
    return False


@pytest.fixture
def vllm_config():
    return VllmConfig(device_config=DeviceConfig(device="cpu"))


def flip_byte(store, slot: int, cache_dtype: str) -> None:
    """XOR one byte of the host row of physical ``slot``."""
    kbs = store.shape.kernel_block_tokens
    # fp16 rows keep the high byte of the first value at byte 1.
    store.host_page(slot // kbs)[0, 0, slot % kbs][
        1 if cache_dtype == "auto" else 0
    ] ^= FLIP


class Rig:
    """One Hy4 sparse layer with a bound GPU cache and prefilled requests."""

    def __init__(self, vllm_config, monkeypatch, cache_dtype, prefixes, verify=1):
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
            max_model_len=LENGTH, hf_text_config=config
        )
        vllm_config.scheduler_config.max_num_seqs = 2
        if verify > 1:
            config.compressed_indexer_num_attention_heads = 16
            config.compressed_indexer_head_dim = 128
            monkeypatch.setattr(
                vllm_config,
                "speculative_config",
                SimpleNamespace(num_speculative_tokens=verify - 1),
            )
        self.vllm_config, self.config, self.cache_dtype = (
            vllm_config,
            config,
            cache_dtype,
        )
        self.prefixes, self.device = prefixes, torch.device("cuda")
        torch.manual_seed(79)
        self.model = make_layer(
            vllm_config,
            config,
            0,
            sum(prefixes),
            monkeypatch,
            device=self.device,
        )
        for weight in self.model.parameters():
            weight.normal_(std=0.15)
        self.paged = PagedLayer(self.model, vllm_config, LENGTH, requests=len(prefixes))
        self.paged.step(*((self.randn(n), 0, 0) for n in prefixes))
        self.owners = self.paged.owners  # owners[0] is the main attention
        self.initial = [owner.kv_cache.clone() for owner in self.owners]
        self.gpu_cache = self.model.attn.kv_cache
        self.prefix = self.model.attn.prefix
        self.width = self.model.width

    def randn(self, n: int) -> torch.Tensor:
        return torch.randn(n, self.config.hidden_size, device=self.device).half()

    def restore(self, main: bool = True) -> None:
        for owner, before in list(zip(self.owners, self.initial))[0 if main else 1 :]:
            owner.kv_cache.copy_(before)

    def slot(self, req: int, pos: int) -> int:
        page = self.gpu_cache.shape[1]
        table = self.paged.tables[self.prefix][req]
        return int(table[pos // page]) * page + pos % page

    def position(self, slot: int, req: int) -> int:
        page = self.gpu_cache.shape[1]
        blocks = self.paged.tables[self.prefix][req].tolist()
        return blocks.index(slot // page) * page + slot % page


@contextlib.contextmanager
def host_store(rig, g, hot_slots, read_rows, decode_rows=1):
    """A real store holding the initial main cache bytes, no hot residents."""
    blocks, kbs, elems = rig.gpu_cache.shape
    row_bytes = elems * rig.gpu_cache.element_size()
    shape = history.HostHistoryShape(
        num_blocks=blocks,
        kernel_blocks_per_block=1,
        kernel_block_tokens=kbs,
        num_layers=1,
        kv_heads=1,
        head_dim=row_bytes,
        dtype=torch.uint8,
        hot_slots=hot_slots,
        max_requests=1,
        selection_width=rig.width,
        max_write_rows=640,
        row_groups=rig.width // g,
        tail_groups=0,
        read_rows=read_rows,
        prefill_gather="passes",
        decode_rows=decode_rows,
        group_tokens=g,
        planes=1,
    )
    store = history.HostHistoryStore(shape, [rig.prefix], device="cuda")
    try:
        # Block IDs and host pages differ, as bind_pages gives them.
        store.bind_pages([(hid, blocks - hid) for hid in range(1, blocks)])
        store.begin_blocks(list(range(1, blocks)))
        data = rig.initial[0].contiguous().view(torch.uint8).cpu()
        for hid in range(1, blocks):
            store.host_page(hid)[0, 0].copy_(data[hid])
        store.mark_ready(list(range(1, blocks)))
        torch.accelerator.synchronize()
        yield store, store.layer(rig.prefix)
    finally:
        torch.accelerator.synchronize()
        store.close()


@contextlib.contextmanager
def host_placement(model, layer):
    gpu_cache = model.attn.kv_cache
    model.attn.kv_cache = torch.empty(0)  # host placement binds no main cache
    model.attn.host_history = layer
    try:
        yield
    finally:
        del model.attn.host_history
        model.attn.kv_cache = gpu_cache


class DecodeStage:
    """Fixed buffers and metadata for one request of ``rows`` query tokens."""

    def __init__(self, rig, rows):
        self.rig, self.rows = rig, rows
        device = rig.device
        self.starts = torch.tensor([0, rows], dtype=torch.int32)
        self.starts_gpu = self.starts.to(device)
        self.lengths = torch.empty(1, dtype=torch.int32, device=device)
        self.positions = torch.zeros(rows, dtype=torch.int64, device=device)
        self.inputs = torch.zeros(
            rows, rig.config.hidden_size, dtype=torch.half, device=device
        )
        self.tables = {
            o.prefix: torch.empty_like(rig.paged.tables[o.prefix][:1])
            for o in rig.owners
        }
        self.slots = {
            o.prefix: torch.empty(rows, dtype=torch.int64, device=device)
            for o in rig.owners
        }
        self.builders = {
            o.prefix: o.backend.get_builder_cls()(
                o.spec, [o.prefix], rig.vllm_config, device
            )
            for o in rig.owners
        }

    def stage(self, req, dummy=False):
        rig, rows = self.rig, self.rows
        prefix = rig.prefixes[req]
        self.lengths.fill_(1 if dummy else prefix + rows)
        self.positions.zero_()
        if not dummy:
            self.positions.add_(torch.arange(prefix, prefix + rows, device=rig.device))
        metadata = {}
        for owner in rig.owners:
            name = owner.prefix
            table, slots = self.tables[name], self.slots[name]
            table.zero_()
            slots.fill_(-1)
            if not dummy:
                table[0].copy_(rig.paged.tables[name][req])
                if owner is rig.owners[0]:
                    for j in range(rows):
                        slots[j] = rig.slot(req, prefix + j)
            common = CommonAttentionMetadata(
                query_start_loc=self.starts_gpu,
                query_start_loc_cpu=self.starts,
                seq_lens=self.lengths,
                num_reqs=1,
                num_actual_tokens=rows,
                max_query_len=rows,
                max_seq_len=LENGTH if dummy else prefix + rows,
                block_table_tensor=table,
                slot_mapping=slots,
                is_dummy_batch=dummy,
            )
            builder = self.builders[name]
            metadata[name] = (
                builder.build_for_cudagraph_capture(common)
                if dummy
                else builder.build(0, common)
            )
        return metadata

    def forward(self, metadata):
        with set_forward_context(metadata, self.rig.vllm_config):
            return self.rig.model(self.positions, self.inputs)


@CUDA
@pytest.mark.parametrize("g", [1, 4])
@pytest.mark.parametrize("rows", [1, 6])
@pytest.mark.parametrize("cache_dtype", FORMATS)
@torch.inference_mode()
def test_host_decode_graph_matches_gpu_eager(
    vllm_config, monkeypatch, workspace_init, cache_dtype, rows, g
):
    """Decode (1 row) and verify (6 rows) replayed from a graph over the hot pool
    equal GPU-placement eager, while the pool evicts between steps."""
    from vllm.v1.worker.workspace import lock_workspace

    rig = Rig(vllm_config, monkeypatch, cache_dtype, (2600, 3000), verify=rows)
    model, stage = rig.model, DecodeStage(rig, rows)
    steps = [(req, rig.randn(rows)) for req in (0, 1, 0, 1, 0)]

    # Reserve decode scratch as a profile run does.
    stage.inputs.normal_()
    stage.forward(None)
    lock_workspace()

    # GPU placement, eager. The selection is recorded for sizing the hot pool
    # and for choosing a row to corrupt.
    expected, unions, picked = [], [], []
    for req, x in steps:
        stage.inputs.copy_(x)
        out = stage.forward(stage.stage(req)).clone()
        assert torch.isfinite(out).all()
        selection = model.topk_indices_buffer[:rows, : rig.width]
        live = selection[selection >= 0].long()
        unions.append(int(torch.unique(live // g).numel()))
        picked.append(int(selection[0, 0]))
        assert rig.position(picked[-1], req) < rig.prefixes[req]
        expected.append(out)
        rig.restore()

    # Hot pool: one step's groups fit, two steps' groups do not.
    hot_slots = max(max(unions) + 8, rig.width // g)
    with (
        host_store(rig, g, hot_slots, read_rows=rows, decode_rows=rows) as (
            store,
            layer,
        ),
        host_placement(model, layer),
    ):
        dummy = stage.stage(0, dummy=True)
        side = torch.cuda.Stream(device=rig.device)
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            stage.forward(dummy)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            captured = stage.forward(dummy)
        torch.cuda.current_stream().wait_stream(side)

        def replay(req, x):
            rig.restore(main=False)
            stage.inputs.copy_(x)
            stage.stage(req)
            graph.replay()
            return captured

        previous = None
        for index, ((req, x), want) in enumerate(zip(steps, expected)):
            got = replay(req, x)
            assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))
            if index:
                # The earlier step's groups did not all survive this step.
                assert (previous & (layer.group_to_slot < 0)).any()
            previous = layer.group_to_slot >= 0

        # Reverse check: one host byte of a row this step reads, with an empty
        # hot pool so the copy is taken from the host page.
        req, x = steps[-1]

        def cold_replay():
            store.reset_hot_state()
            store.mark_ready(list(range(1, store.shape.num_blocks)))
            return replay(req, x).clone()

        flip_byte(store, picked[-1], cache_dtype)
        assert not torch.equal(
            cold_replay().view(torch.uint8), expected[-1].view(torch.uint8)
        )
        flip_byte(store, picked[-1], cache_dtype)
        assert torch.equal(
            cold_replay().view(torch.uint8), expected[-1].view(torch.uint8)
        )


@CUDA
@pytest.mark.parametrize("g", [1, 4])
@pytest.mark.parametrize("cache_dtype", FORMATS)
@torch.inference_mode()
def test_host_prefill_passes_match_gpu(vllm_config, monkeypatch, cache_dtype, g):
    """A 600-token chunk after a 2400-token prefix runs as one pass per row on a
    pool that holds a single row's groups; output and written rows match."""
    prefix, chunk = 2400, 600
    rig = Rig(vllm_config, monkeypatch, cache_dtype, (prefix,))
    model = rig.model

    # Keep the same per-row reduction on both placements for this bitwise
    # transfer test. The different Volta query blocks and hot pass boundaries
    # are compared against this paged reader in test_hy4_flash_dsa_prefill.py.
    def paged(q, cache, ids, counts, sinks, lse, spans, offset):
        return paged_attention(
            q, cache, ids, counts, sinks, model.scaling, model.kv_lora_rank, lse=lse
        )

    monkeypatch.setattr(model, "_prefill_aggregate", paged)
    x = rig.randn(chunk)
    want = rig.paged.step((x, prefix, 0)).clone()
    gpu_cache = rig.gpu_cache.clone()
    last_row = model.topk_indices_buffer[chunk - 1, : rig.width].tolist()
    rig.restore()
    # A history row the last chunk row reads (the chunk's own rows are rewritten).
    victim = next(s for s in last_row if s >= 0 and rig.position(s, 0) < prefix)

    def run(corrupt):
        with host_store(rig, g, rig.width // g + 64, read_rows=8) as (store, layer):
            gathers = []
            gather = layer.gather_slots

            def counted(slots):
                gathers.append(1)
                return gather(slots)

            layer.gather_slots = counted
            if corrupt:
                flip_byte(store, victim, cache_dtype)
            with host_placement(model, layer):
                out = rig.paged.step((x, prefix, 0)).clone()
            torch.accelerator.synchronize()
            assert len(gathers) >= chunk  # at least one pass per row
            if not corrupt:
                for hid in range(1, store.shape.num_blocks):
                    assert torch.equal(
                        store.host_page(hid)[0, 0],
                        gpu_cache[hid].contiguous().view(torch.uint8).cpu(),
                    )
        rig.restore(main=False)
        return out

    assert torch.isfinite(want).all()
    assert torch.equal(run(False).view(torch.uint8), want.view(torch.uint8))
    assert not torch.equal(run(True).view(torch.uint8), want.view(torch.uint8))


class DraftRig:
    """A FP16 / FP8 / INT8 main cache and the same bytes in a host store."""

    BLOCKS, KBS = 10, 64  # block 0 is null, block 9 is a spare host page

    def __init__(self, cache_dtype, g):
        blocks, kbs = self.BLOCKS, self.KBS
        torch.manual_seed(5)
        if cache_dtype == "auto":
            cache = torch.randn(blocks, kbs, 576).half()
        else:
            dtype = torch.uint8 if cache_dtype == "fp8_ds_mla" else torch.int8
            kv_c = torch.randn(blocks * kbs, 512).half()
            k_pe = torch.randn(blocks * kbs, 64).half()
            cache = pack_ds_mla_torch(kv_c, k_pe, dtype).view(blocks, kbs, 656)
        cache[0] = 0
        self.cache_dtype, self.g = cache_dtype, g
        self.cache = cache.cuda()
        self.proxy = torch.empty(0, dtype=cache.dtype, device="cuda")
        row_bytes = cache.shape[-1] * cache.element_size()
        shape = history.HostHistoryShape(
            num_blocks=blocks,
            kernel_blocks_per_block=1,
            kernel_block_tokens=kbs,
            num_layers=1,
            kv_heads=1,
            head_dim=row_bytes,
            dtype=torch.uint8,
            hot_slots=64,
            max_requests=1,
            selection_width=64,
            max_write_rows=1,
            row_groups=64 // g,
            tail_groups=0,
            read_rows=1,
            prefill_gather="passes",
            group_tokens=g,
            planes=1,
        )
        self.store = history.HostHistoryStore(shape, ["main"], device="cuda")
        self.layer = self.store.layer("main")
        # Data blocks 1..8 swap pages with each other; block 9 keeps page 9.
        self.store.bind_pages([(hid, blocks - 1 - hid) for hid in range(1, blocks - 1)])
        self.write(self.cache)
        # Three requests of 48, 20 and 1 live slots in blocks 1..8.
        self.slots = torch.randint(
            kbs, (blocks - 1) * kbs, (3, 48), dtype=torch.int32, device="cuda"
        )
        self.counts = torch.tensor([48, 20, 1], dtype=torch.int32, device="cuda")

    def write(self, cache, blocks=None):
        data = cache.contiguous().view(torch.uint8).cpu()
        for hid in blocks or range(1, self.BLOCKS - 1):
            self.store.host_page(hid)[0, 0].copy_(data[hid])
        torch.accelerator.synchronize()

    def read(self, host: bool, cache=None):
        ctx = (
            DraftContext(self.proxy, self.slots, self.counts, host=self.layer)
            if host
            else DraftContext(
                self.cache if cache is None else cache, self.slots, self.counts
            )
        )
        return gather_context(ctx, 512)

    def close(self):
        torch.accelerator.synchronize()
        self.store.close()


@CUDA
@pytest.mark.parametrize("g", [1, 4])
@pytest.mark.parametrize("cache_dtype", FORMATS)
@torch.inference_mode()
def test_dfly2_host_read_matches_gpu_cache(cache_dtype, g):
    rig = DraftRig(cache_dtype, g)
    try:
        want_kv, want_live = rig.read(host=False)
        kv, live = rig.read(host=True)
        assert torch.isfinite(want_kv).all() and want_kv.count_nonzero()
        assert torch.equal(live, want_live) and torch.equal(kv, want_kv)

        # Reverse check: one byte of a live row's host copy.
        flip_byte(rig.store, int(rig.slots[0, 0]), cache_dtype)
        assert not torch.equal(rig.read(host=True)[0], want_kv)
    finally:
        rig.close()


@CUDA
@pytest.mark.parametrize("g", [1, 4])
@pytest.mark.parametrize("cache_dtype", FORMATS)
@torch.inference_mode()
def test_dfly2_host_read_graph_follows_rebinding(cache_dtype, g):
    rig = DraftRig(cache_dtype, g)
    try:
        rig.read(host=True)  # compile before capture
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            kv, _ = rig.read(host=True)
        graph.replay()
        before = kv.clone()
        assert torch.equal(before, rig.read(host=False)[0])

        # Rebind a history block this selection reads to the spare host page and
        # write different content there.
        block, spare = int(rig.slots[0, 0]) // rig.KBS, rig.BLOCKS - 1
        rebound = rig.cache.clone()
        rebound[block] = rig.cache[block].flip(0)
        rig.store.bind_pages([(block, spare)])
        rig.write(rebound, [block])
        graph.replay()
        torch.accelerator.synchronize()
        assert not torch.equal(kv, before)
        assert torch.equal(kv, rig.read(host=False, cache=rebound)[0])
    finally:
        rig.close()
