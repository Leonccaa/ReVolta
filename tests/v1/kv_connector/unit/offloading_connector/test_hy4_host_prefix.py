# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time
from dataclasses import replace

import pytest
import torch

from tests.kernels.test_hy4_flash_host_kv import PASS_ROWS, hy4_layer
from tests.kernels.test_hy4_flash_paged import (  # noqa: F401
    PagedLayer,
    hy4_groups,
    vllm_config,
)
from tests.v1.core.long_context_kv_utils import host_step_receipts
from tests.v1.core.test_long_context_hy4_host import (
    GiB,
    host_settings,
    hy4_cache,
    set_max_len,
)
from tests.v1.core.utils import create_requests, create_scheduler
from tests.v1.kv_connector.unit.offloading_connector.test_unified_lifecycle import (
    advance,
)
from vllm.config import KVTransferConfig
from vllm.config.kernel import LongContextKVConfig
from vllm.model_executor.layers import linear, utils
from vllm.models.qwen4_exp.nvidia.host_kv.history import (
    HostHistoryShape,
    HostHistoryStore,
)
from vllm.v1.attention.kv_cache_view import pack_page_payload, scatter_page_payload
from vllm.v1.core.kv_cache_utils import (
    generate_scheduler_kv_cache_config,
    get_kv_cache_configs,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import SlidingWindowMLASpec
from vllm.v1.kv_offload.host.receive import ReceiveSource
from vllm.v1.kv_offload.host.region import host_region_layout
from vllm.v1.kv_offload.unified.units import UnitId
from vllm.v1.outputs import DraftTokenIds, KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import RequestStatus
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.worker.gpu.attn_utils import _reshape_kv_cache
from vllm.v1.worker.utils import AttentionGroup

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize("world", [1, 4])
@pytest.mark.parametrize("index_int8,row_bytes", [(True, 132), (False, 256)])
def test_index_seal_and_new_load(
    vllm_config,  # noqa: F811
    monkeypatch,
    world,
    index_int8,
    row_bytes,
):
    dtype = "fp8_ds_mla"
    vllm_config.kernel_config.qsa_index_int8 = index_int8
    specs, groups, config = hy4_cache(
        vllm_config,
        monkeypatch,
        world=world,
        dtype=dtype,
        drafts=5,
        budget=3 * GiB,
        settings=host_settings(),
    )
    layout = host_region_layout(config, "test")
    names = [n for n in groups[0].layer_names if n not in config.host_kv_layers]
    payload_size = (64 // world) * row_bytes
    assert layout.index_bytes == (payload_size,) * len(names)
    assert len(names) == 12

    # Use the worker's real layer backend, spec and padded tensor description,
    # but allocate only the null page and the two IDs needed for the copy.
    num_blocks = 3
    tensors = {
        n: replace(t, size=t.page_stride_bytes * num_blocks, num_blocks=num_blocks)
        for t in config.kv_cache_tensors
        for n in t.shared_by
        if n in names
    }
    raw = {
        n: torch.full((t.size,), 0xA5, dtype=torch.uint8) for n, t in tensors.items()
    }
    views = _reshape_kv_cache(
        [
            AttentionGroup(
                vllm_config.compilation_config.static_forward_context[
                    n
                ].get_attn_backend(),
                [n],
                specs[n],
                0,
            )
            for n in names
        ],
        raw,
        dtype,
        [64],
        {},
        tensor_descriptions=tensors,
    )

    frame = torch.empty(layout.worker_bytes, dtype=torch.uint8)
    payloads = frame[layout.main_bytes : layout.main_bytes + sum(layout.index_bytes)]
    payloads = payloads.split(layout.index_bytes)
    rng = torch.Generator().manual_seed(0)
    for name, host_payload in zip(names, payloads):
        stride = tensors[name].page_stride_bytes
        assert stride > payload_size
        source = raw[name][stride : stride + payload_size]
        source.copy_(
            torch.randint(256, (payload_size,), generator=rng, dtype=torch.uint8)
        )
        subdivisions = views[name].shape[0] // num_blocks
        host_payload.copy_(pack_page_payload(views[name], 1, subdivisions))
        assert torch.equal(host_payload, source)

        scatter_page_payload(host_payload, views[name], 2, subdivisions)
        destination = raw[name][2 * stride : 2 * stride + payload_size]
        assert torch.equal(source, destination)
        assert torch.all(raw[name][2 * stride + payload_size :] == 0xA5)

    # Run the same raw-byte comparison after corrupting one sealed byte.
    name = names[0]
    view = views[name]
    stride = tensors[name].page_stride_bytes
    payloads[0][0] ^= 1
    scatter_page_payload(payloads[0], view, 2, view.shape[0] // num_blocks)
    assert not torch.equal(
        raw[name][stride : stride + payload_size],
        raw[name][2 * stride : 2 * stride + payload_size],
    )
    with pytest.raises(ValueError, match="does not match the logical page"):
        scatter_page_payload(payloads[0][:-1], view, 2, view.shape[0] // num_blocks)


def make_hy4_scheduler(
    config,
    monkeypatch,
    *,
    chunk=896,
    async_scheduling=False,
    speculative_tokens=None,
    latest_only=True,
    host=True,
):
    specs, _ = hy4_groups(
        config,
        monkeypatch,
        4,
        "int8_ds_mla",
        speculative_tokens or 0,
        prefix="language_model.model",
    )
    hf_text_config = config.model_config.hf_text_config
    base = create_scheduler(
        max_num_seqs=1,
        max_num_batched_tokens=chunk,
        max_model_len=2048,
        block_size=64,
        async_scheduling=async_scheduling,
        num_speculative_tokens=speculative_tokens,
    ).vllm_config
    config.model_config = base.model_config
    config.model_config.hf_text_config = hf_text_config
    set_max_len(config, 2048)
    config.scheduler_config = base.scheduler_config
    config.speculative_config = base.speculative_config
    if speculative_tokens:
        # The CPU test supplies proposals; the scheduler uses the DFly2 policy.
        config.speculative_config.method = "dfly2"
    config.cache_config.block_size = 256
    config.cache_config.enable_prefix_caching = True
    if host:
        config.kernel_config.long_context_kv = LongContextKVConfig(
            enabled=True,
            host_pool_tokens=64 * 256,
            latest_only=latest_only,
            prefill_gather="passes",
            staged_writethrough=False,
        )
        config.kv_transfer_config = KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "cpu.draft_offload": "window",
                "offload_prompt_only": False,
            },
        )
    (worker,) = get_kv_cache_configs(config, [specs], [GiB])
    cache = generate_scheduler_kv_cache_config([worker])
    config.cache_config.num_gpu_blocks = cache.num_blocks
    block, hash_block = resolve_kv_cache_block_sizes(cache, config)
    if host:
        assert cache.long_context_plan.geometry.block_tokens == 256
    cls = AsyncScheduler if async_scheduling else Scheduler
    scheduler = cls(
        vllm_config=config,
        kv_cache_config=cache,
        structured_output_manager=StructuredOutputManager(config),
        block_size=block,
        hash_block_size=hash_block,
    )
    windows = {
        i: group
        for i, group in enumerate(cache.kv_cache_groups)
        if isinstance(group.kv_cache_spec, SlidingWindowMLASpec)
    }
    assert sum(len(group.layer_names) for group in windows.values()) == 30
    if host:
        connector = scheduler.connector.connector_scheduler
        configured = {
            g.group_idx: g.draft_window_tokens
            for g in connector.config.kv_group_configs
        }
        assert configured == {i: 512 for i in windows}
    return scheduler, hash_block


def unit_at(manager, req, hash_block, end):
    return manager.units.units[
        UnitId(req.block_hashes[end // hash_block - 1], manager.units.reset_epoch)
    ]


def assert_window_stores(step, connector, low, high):
    jobs = step.kv_connector_metadata.store_jobs
    (job,) = jobs.values()
    src, _ = job.transfer_spec
    groups = connector.config.kv_group_configs
    for group in groups:
        i = group.group_idx
        assert src.block_indices[i] == low
        assert src.group_sizes[i] == high - low


# The tests that publish window-only checkpoints require the stateless UnitIndex.
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_prefill_stores_latest_window_in_its_chunk(
    vllm_config,  # noqa: F811
    monkeypatch,
    async_scheduling,
):
    scheduler, hash_block = make_hy4_scheduler(
        vllm_config,
        monkeypatch,
        async_scheduling=async_scheduling,
    )
    (req,) = create_requests(1, 1300, block_size=hash_block)
    rid = req.request_id
    scheduler.add_request(req)
    connector = scheduler.connector.connector_scheduler
    first = scheduler.schedule() if async_scheduling else advance(scheduler)
    assert first.num_scheduled_tokens[rid] == 896
    assert_window_stores(first, connector, 4, 12)  # [256, 768), not [0, 896)
    assert req.num_in_flight_tokens == (896 if async_scheduling else 0)
    second = scheduler.schedule()
    assert second.num_scheduled_tokens[rid] == 404
    assert_window_stores(second, connector, 12, 20)


@pytest.mark.parametrize("chunked", [False, True])
def test_prefill_stores_resend_and_junction(
    vllm_config,  # noqa: F811
    monkeypatch,
    chunked,
):
    scheduler, hash_block = make_hy4_scheduler(
        vllm_config, monkeypatch, chunk=1536, latest_only=False
    )
    connector = scheduler.connector.connector_scheduler
    manager = connector.unified
    # Publish the shared G0 pages without the sliding-window pages so the
    # coordinator can discover a junction.
    held = manager.ledger.reserve_frames(manager.table.available() - 8, "unit_prefetch")
    assert held is not None
    (first,) = create_requests(1, 800, block_size=hash_block)
    scheduler.add_request(first)
    assert not advance(scheduler).kv_connector_metadata.store_jobs
    cache = scheduler.kv_cache_manager
    blocks = cache.get_blocks(first.request_id).blocks
    scheduler.finish_requests(first.request_id, RequestStatus.FINISHED_ABORTED)
    for group in connector.config.kv_group_configs:
        i = group.group_idx
        cache.coordinator.group_block_pool(i).evict_blocks(
            {b.block_id for b in blocks[i] if not b.is_null}
        )
    if chunked:
        # Evict the GPU main pages too so the first chunk starts at zero.
        scheduler.host_history_pool.evict_blocks({b.block_id for b in blocks[0]})
    manager.ledger.release_temporary(held)

    (req,) = create_requests(1, 1536, block_size=hash_block, req_ids=["branch"])
    scheduler.add_request(req)
    boundaries = [768, 1280, 1536]
    if chunked:
        scheduler.max_num_scheduled_tokens = 512
        step = advance(scheduler)
        assert step.num_scheduled_tokens[req.request_id] == 512
        assert step.scheduled_new_reqs[0].num_computed_tokens == 0
        assert req.shared_prefix_boundary == 768
        junction = UnitId(
            req.block_hashes[768 // hash_block - 1], manager.units.reset_epoch
        )
        unit = manager.units.units.get(junction)
        assert unit is None or not unit.complete

        scheduler.max_num_scheduled_tokens = 1024
        step = advance(scheduler)
        assert step.num_scheduled_tokens[req.request_id] == 1024
        boundaries.append(512)
    else:
        step = advance(scheduler)
        assert req.shared_prefix_boundary == 768
        assert_window_stores(step, connector, 4, 24)
    for boundary in boundaries:
        unit = unit_at(manager, req, hash_block, boundary)
        assert unit.complete
        assert len(unit.keys) == len(connector.config.kv_group_configs) * 8
    assert {
        unit.uid.boundary for unit in manager.units.units.values() if not unit.parent
    } == {req.block_hashes[b // hash_block - 1] for b in boundaries}


@pytest.mark.parametrize("seal_main", [False, True])
def test_preempt_resume_local_hit_without_published_unit(
    vllm_config,  # noqa: F811
    monkeypatch,
    seal_main,
):
    scheduler, hash_block = make_hy4_scheduler(vllm_config, monkeypatch, chunk=768)
    (req,) = create_requests(1, 800, block_size=hash_block)
    rid = req.request_id
    connector = scheduler.connector.connector_scheduler
    manager = connector.unified
    held = manager.ledger.reserve_frames(manager.table.available() - 8, "unit_prefetch")
    assert held is not None
    scheduler.add_request(req)
    first = advance(scheduler, complete_stores=False, complete_main=seal_main)
    assert first.num_scheduled_tokens[rid] == 768
    assert first.host_kv.seals
    assert not first.kv_connector_metadata.store_jobs
    assert not manager.units.units
    # Finish the prompt without producing a newer main page or checkpoint.
    second = advance(scheduler, complete_stores=False, sample=True)
    assert second.num_scheduled_tokens[rid] == 32
    assert not second.host_kv.seals
    scheduler.running.remove(req)
    scheduler._preempt_request(req, time.monotonic())
    resume = scheduler.schedule()
    manager.ledger.release_temporary(held)
    cached = resume.scheduled_cached_reqs
    idx = cached.req_ids.index(rid)
    assert rid in cached.resumed_req_ids
    assert cached.num_computed_tokens[idx] == (768 if seal_main else 0)
    assert not resume.kv_connector_metadata.load_jobs


@pytest.mark.parametrize("missing_page", [True, False])
def test_external_window_hit_falls_back_to_published_main_grid(
    vllm_config,  # noqa: F811
    monkeypatch,
    missing_page,
):
    scheduler, hash_block = make_hy4_scheduler(
        vllm_config, monkeypatch, chunk=768, latest_only=False
    )
    (initial,) = create_requests(
        1, 1050 if missing_page else 1300, block_size=hash_block
    )
    (revisit,) = create_requests(1, 1050, block_size=hash_block, req_ids=["revisit"])
    scheduler.add_request(initial)
    connector = scheduler.connector.connector_scheduler
    manager = connector.unified
    advance(scheduler)
    advance(scheduler)
    older = unit_at(manager, initial, hash_block, 768)
    assert older.complete
    if missing_page:
        latest = unit_at(manager, initial, hash_block, 1024)
        assert latest.complete
        hi = latest.keys[7]  # end of the first SWA group's window
        assert hi not in older.keys
        h = manager.table.lookup(hi)
        assert h is not None and manager.table.discard_cached(h)
        assert latest.uid not in manager.units.units
    else:
        # Components from 768 and 1280 cover 1024, but 1024 was never published.
        assert unit_at(manager, initial, hash_block, 1280).complete
    main_blocks = scheduler.kv_cache_manager.get_blocks(initial.request_id).blocks[0]
    scheduler.finish_requests(initial.request_id, RequestStatus.FINISHED_ABORTED)
    scheduler.host_history_pool.evict_blocks({b.block_id for b in main_blocks})
    scheduler.add_request(revisit)
    status = connector._req_status[revisit.request_id]
    status.update_offload_keys()
    with monkeypatch.context() as mutation:
        if missing_page:
            # Without the grid, the remaining pages offer an unusable 960 hit.
            mutation.setattr(connector, "_mamba_align_size", None)
            hit = connector._lookup(status, hit_cap=1024)
            assert hit == 960
            with pytest.raises(ValueError, match="complete G0 block boundaries"):
                connector.host_kv_hits.build_receive(revisit, (), 0, hit, 0)
        else:
            mutation.setattr(connector, "_stateless_window_span", None)
            assert connector._lookup(status, hit_cap=1024) == 1024
    step = scheduler.schedule()
    ((job_id, job),) = step.kv_connector_metadata.load_jobs.items()
    assert job.req_id == revisit.request_id
    txn = connector._jobs[job_id].receive_txn
    assert txn is not None
    assert [e.logical_index for e in txn.entries] == [0, 1, 2]
    assert all(e.source is ReceiveSource.NEW_LOAD for e in txn.entries)


def complete_verify(scheduler, step, req, sampled):
    rid = req.request_id
    scheduler.update_from_output(
        step,
        ModelRunnerOutput(
            req_ids=[rid],
            req_id_to_index={rid: 0},
            sampled_token_ids=[sampled],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
            kv_connector_output=KVConnectorOutput(
                kv_connector_worker_meta=host_step_receipts(scheduler, step),
            ),
        ),
    )


@pytest.mark.parametrize("finished", [False, True])
def test_verify_stores_only_after_committed_crossing(
    vllm_config,  # noqa: F811
    monkeypatch,
    finished,
):
    scheduler, hash_block = make_hy4_scheduler(
        vllm_config,
        monkeypatch,
        speculative_tokens=5,
    )
    (req,) = create_requests(
        1,
        766,
        block_size=hash_block,
        ignore_eos=True,
        stop_token_ids=[7] if finished else None,
    )
    rid = req.request_id
    scheduler.add_request(req)
    complete_verify(scheduler, scheduler.schedule(), req, [1])
    scheduler.update_draft_token_ids(DraftTokenIds([rid], [[2, 3, 4, 5, 6]]))
    assert (req.num_computed_tokens, req.num_tokens) == (766, 767)
    verify = scheduler.schedule()
    assert verify.num_scheduled_tokens[rid] == 6
    assert not verify.host_kv.seals and not verify.kv_connector_metadata.store_jobs
    complete_verify(scheduler, verify, req, [2, 3, 7])
    assert (req.num_computed_tokens, req.num_tokens) == (769, 770)
    assert req.is_finished() == finished
    step = scheduler.schedule()
    if finished:
        assert rid not in step.num_scheduled_tokens
        assert not step.kv_connector_metadata.store_jobs
    else:
        connector = scheduler.connector.connector_scheduler
        assert step.num_scheduled_tokens[rid] == 1
        assert_window_stores(step, connector, 8, 12)  # [256, 512) already stored
        main = scheduler.kv_cache_manager.get_blocks(rid).blocks[0]
        (ticket,) = step.host_kv.seals
        assert ticket.hid == main[2].block_id
        assert ticket.hid != main[769 // 256].block_id  # first rejected draft row


@torch.inference_mode()
def test_rejected_row_does_not_survive_in_final_host_page(monkeypatch):
    monkeypatch.setattr(
        linear, "dispatch_unquantized_gemm", lambda: utils.default_unquantized_gemm
    )
    config, layer, rows = hy4_layer("auto", monkeypatch)
    boundary = layer.attn.spec.block_size
    length = boundary + 8

    def start():
        paged = PagedLayer(layer, config, length)
        cache = layer.attn.kv_cache
        blocks, span, row_elems = cache.shape
        row_bytes = row_elems * cache.element_size()
        store = HostHistoryStore(
            HostHistoryShape(
                num_blocks=blocks,
                kernel_blocks_per_block=1,
                kernel_block_tokens=span,
                num_layers=1,
                kv_heads=1,
                head_dim=row_bytes,
                dtype=torch.uint8,
                hot_slots=PASS_ROWS * layer.width,
                max_requests=1,
                selection_width=layer.width,
                max_write_rows=length,
                row_groups=layer.width,
                read_rows=PASS_ROWS,
                prefill_gather="passes",
                group_tokens=4,
                planes=1,
            ),
            [layer.attn.prefix],
            device="cpu",
        )
        store.bind_pages([(hid, blocks - hid) for hid in range(1, blocks)])
        store.begin_blocks(list(range(1, blocks)))
        layer.attn.kv_cache = torch.empty(0)
        layer.attn.host_history = store.layer(layer.attn.prefix)
        hid = int(paged.tables[layer.attn.prefix][0, (boundary - 1) // span])
        return paged, store.host_page(hid).view(span, row_bytes)

    cold, source = start()
    cold.step((rows[: boundary - 2], 0, 0))
    cold.step((rows[boundary - 2 : boundary - 1], boundary - 2, 0))
    cold.step((rows[boundary - 1 : boundary], boundary - 1, 0))

    speculative, final_host = start()
    speculative.step((rows[: boundary - 2], 0, 0))
    # An anchor followed by five wrong proposals, first rejected row at B-1.
    verify = torch.cat(
        (rows[boundary - 2 : boundary - 1], rows[boundary + 1 : boundary + 6])
    )
    speculative.step((verify, boundary - 2, 0))
    rejected = final_host[-1].clone()
    speculative.step((rows[boundary - 1 : boundary], boundary - 1, 0))
    assert torch.equal(source, final_host)
    # Reintroduce the actual rejected row; the same byte comparison must fail.
    final_host[-1].copy_(rejected)
    assert not torch.equal(source, final_host)
