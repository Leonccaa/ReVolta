# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Long-context (Active Host KV) configuration, capacity plan and startup check."""

from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pydantic
import pytest
import torch

from vllm.config.kernel import KernelConfig, LongContextKVConfig
from vllm.models.qwen4_exp.nvidia.host_kv.history import (
    HostHistoryShape,
    HostHistoryStore,
)
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    generate_scheduler_kv_cache_config,
    get_kv_cache_configs,
    get_kv_cache_groups,
    get_long_context_geometry,
    long_context_host_kv_layers,
)
from vllm.v1.core.long_context_kv import (
    GPU_HISTORY,
    HOST,
    STATE,
    GiB,
    _union_gather_bill,
    plan_long_context_capacity,
    union_gather_bytes,
    validate_long_context_plan,
)
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVQuantMode, MLAAttentionSpec
from vllm.v1.kv_offload.cpu.gpu_worker import compute_sub_block_ptrs
from vllm.v1.kv_offload.host.page_table import PageKind
from vllm.v1.kv_offload.host.region import HostRegionOwner, host_region_layout
from vllm.v1.kv_offload.unified.ledger import HostReservationLedger

from .long_context_kv_utils import (
    INDEX_BLOCK_BYTES,
    MAIN_KV_BLOCK_BYTES,
    MI,
    POOL_BLOCK_BYTES,
    SPAN,
    mtp_config,
    mtp_specs,
    production_config,
    production_specs,
)
from .test_long_context_admission import make_requests

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

# Deployed KV memory per GPU (11-06 startup log: 6.05 GiB).
GPU_BUDGET = int(6.05 * GiB)
DCP1_GPU_BUDGET = 6_747_988_177
WORKERS = 4
HOST_BLOCK_BYTES = WORKERS * MAIN_KV_BLOCK_BYTES  # 12,288 B/token over 4 GPUs
STATE_BLOCK_BYTES = MAIN_KV_BLOCK_BYTES  # six 851,968-byte owner pages
LOCAL = SPAN // 2  # rank-local main K/V tokens of a history block under DCP2
# Host placement: the host store's GPU metadata per history block, i.e. the
# hot-group map of 12 layers + the wanted map (int32 per 4 local tokens), the
# readiness bytes and the generation.
HOST_META_BYTES = 12 * LOCAL + LOCAL + LOCAL + 8
HOT_GROUP_BYTES = 12 * 4 * 2 * 256  # four local tokens of K and V, 12 layers


def geometry(*, max_model_len=MI, speculative_blocks=7, num_spec=7):
    config = production_config(
        max_model_len=max_model_len, num_speculative_tokens=num_spec
    )
    groups = get_kv_cache_groups(
        config, production_specs(speculative_blocks=speculative_blocks)
    )
    return replace(
        get_long_context_geometry(config, groups), hot_staged_writethrough=True
    )


@pytest.fixture
def nvfp4_host_case():
    config = production_config(
        max_model_len=SPAN,
        max_num_seqs=1,
        long_context=LongContextKVConfig(enabled=True, host_pool_tokens=4 * SPAN),
    )
    config.speculative_config = None
    config.main_step_max_tokens = lambda: 32
    config.model_config.original_max_model_len = SPAN
    config.model_config.get_num_attention_heads = lambda _: 4
    config.parallel_config.decode_context_parallel_size = 1
    config.cache_config.cache_dtype = "nvfp4"
    config.instance_id = uuid4().hex
    specs = {}
    for name, spec in production_specs(drafter=False, speculative_blocks=0).items():
        if name.startswith(("model.layers.3.", "model.layers.7.")):
            specs[name] = (
                replace(spec, block_size=SPAN, kv_quant_mode=KVQuantMode.NVFP4)
                if type(spec) is FullAttentionSpec
                else spec
            )
        elif name == "model.layers.0.linear_attn":
            specs[name] = replace(spec, shapes=((1, 1024),))
    return config, specs


@pytest.mark.parametrize(("q_heads", "shared_hot"), [(4, True), (8, False)])
def test_nvfp4_host_capacity_and_binding(
    nvfp4_host_case, q_heads, shared_hot, monkeypatch, tmp_path
):
    from vllm.config import KVTransferConfig, set_current_vllm_config
    from vllm.models.qwen4_exp.common.qsa_cache import QSAStateBackend
    from vllm.models.qwen4_exp.nvidia.host_kv.engine import build_host_history_store
    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAFlashAttentionBackend
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend
    from vllm.v1.attention.backends.utils import get_kv_cache_layout
    from vllm.v1.kv_cache_interface import MambaSpec, UniformTypeKVCacheSpecs
    from vllm.v1.worker.gpu.attn_utils import (
        _allocate_kv_cache,
        _packed_attention_members,
        _reshape_kv_cache,
    )
    from vllm.v1.worker.utils import AttentionGroup, prepare_kernel_block_sizes

    config, specs = nvfp4_host_case
    config.model_config.get_num_attention_heads = lambda _: q_heads
    config.parallel_config.tensor_parallel_size = 16 // q_heads
    monkeypatch.setenv("VLLM_SM70_HOST_KV_STATIC_HOT_POOL", str(int(not shared_hot)))
    (cfg,) = get_kv_cache_configs(config, [specs], [16 << 20])
    plan = cfg.long_context_plan
    geo = plan.geometry
    slot_bytes = 4 * 2 * 144
    assert (geo.hot_query_heads, geo.hot_head_dim, geo.hot_layers) == (q_heads, 256, 2)
    assert geo.hot_slot_bytes == 2 * slot_bytes
    assert geo.hot_page_layout is None
    assert cfg.host_kv_page_size_bytes == 2 * SPAN * 2 * 144
    assert _union_gather_bill(geo, 1, 32)["window_output"] == 32 * q_heads * 256 * 2
    assert plan.fits(SPAN)
    assert bool(plan.hot_slots_per_block) == shared_hot
    manager = KVCacheManager(
        generate_scheduler_kv_cache_config([cfg]),
        max_model_len=SPAN,
        hash_block_size=16,
    )
    (request,) = make_requests(1, 16, 1)
    assert manager.allocate_slots(request, 16) is not None

    layout = host_region_layout(cfg, config.instance_id)
    assert layout.main_bytes == cfg.host_kv_page_size_bytes
    assert layout.num_pages * layout.row_bytes == plan.host_pool_bytes
    backing = tmp_path / f"vllm_offload_host_v2_{config.instance_id}.mmap"
    with backing.open("wb") as file:
        file.truncate(plan.host_pool_bytes)
    monkeypatch.setattr(
        "vllm.v1.kv_offload.cpu.shared_offload_region._SHM_DIR", tmp_path
    )
    monkeypatch.setattr(
        "vllm.distributed.get_world_group", lambda: SimpleNamespace(rank_in_group=0)
    )
    names = cfg.host_kv_layers
    layers = {
        name: SimpleNamespace(indexer=SimpleNamespace(output_width=geo.selection_width))
        for name in names
    }
    # MRv2 reshapes the mixed GPU cache before binding the Host history.
    # The connector selects HND even though the skipped main K/V is NVFP4.
    config.model_config.is_hybrid = True
    config.cache_config.mamba_ssm_cache_dtype = "float32"
    config.cache_config.mamba_cache_dtype = "auto"
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="OffloadingConnector", kv_role="kv_both"
    )
    monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
    groups = []
    for group_id, group in enumerate(cfg.kv_cache_groups):
        members = []
        for name in group.layer_names:
            spec = group.kv_cache_spec
            if isinstance(spec, UniformTypeKVCacheSpecs):
                spec = spec.kv_cache_specs[name]
            if type(spec) is FullAttentionSpec:
                backend = Qwen4ExpQSAFlashAttentionBackend
            elif isinstance(spec, MambaSpec):
                backend = GDNAttentionBackend
            else:
                backend = QSAStateBackend
            members.append(AttentionGroup(backend, [name], spec, group_id))
        groups.append(members)
    get_kv_cache_layout.cache_clear()
    try:
        with set_current_vllm_config(config):
            assert get_kv_cache_layout() == "HND"
            kernel_block_sizes = prepare_kernel_block_sizes(cfg, groups)
            index_caches = _reshape_kv_cache(
                [member for group in groups for member in group],
                _allocate_kv_cache(cfg, {}, torch.device("cpu")),
                config.cache_config.cache_dtype,
                kernel_block_sizes,
                {},
                _packed_attention_members(cfg),
                names,
                {
                    name: tensor
                    for tensor in cfg.kv_cache_tensors
                    for name in tensor.shared_by
                },
            )
    finally:
        get_kv_cache_layout.cache_clear()
    assert all(name not in index_caches for name in names)
    store = build_host_history_store(
        cfg,
        config,
        layers,
        kernel_block_sizes,
        torch.device("cpu"),
        index_caches,
    )
    assert store is not None
    try:
        shape = store.shape
        assert (shape.head_dim, shape.dtype, shape.layout_cache_dtype) == (
            144,
            torch.uint8,
            "nvfp4",
        )
        assert not shape.planar_scales
        assert shape.page_bytes == layout.main_bytes
        assert store.host.shape[-5:] == (2, 2, shape.kernel_block_tokens, 1, 144)
        assert store.staging.shape == (32, 2, 1, 1, 144)
        assert store.fixed_device_memory_bytes()["write_stage"] == 32 * 2 * 144
        assert (
            sum(store.fixed_device_memory_bytes().values()) <= plan.gpu_hot_pool_bytes
        )
        for i, name in enumerate(names):
            assert layers[name].host_history is store.layer(name)
            assert store.hot[i].shape == (shape.hot_slots, 2, 4, 1, 144)
            if shared_hot:
                index = index_caches[f"{name}.compressed"]
                assert index.untyped_storage().nbytes() == shape.hot_slots * slot_bytes
                assert store.hot[i].data_ptr() == index.data_ptr()
    finally:
        store.close()


@pytest.mark.parametrize(
    "dedup,dcp,replicas,mtp",
    [
        (False, 1, 2, True),
        (True, 1, 2, False),
        (True, 1, 2, True),
        (True, 2, 2, True),
        (True, 1, 1, True),
    ],
)
def test_host_replica_addresses(dedup, dcp, replicas, mtp):
    settings = LongContextKVConfig(
        enabled=True,
        host_kv_dedup_replicas=dedup,
        host_pool_tokens=17 * SPAN,
    )
    config = (mtp_config if mtp else production_config)(
        long_context=settings, max_model_len=SPAN, max_num_seqs=1
    )
    config.model_config.original_max_model_len = config.model_config.max_model_len
    config.parallel_config.decode_context_parallel_size = dcp
    config.model_config.get_total_num_kv_heads = lambda: WORKERS // replicas
    specs = (
        mtp_specs(shard_draft=True)
        if mtp
        else production_specs(drafter=False, speculative_blocks=0)
    )
    specs = {
        name: replace(spec, block_size=SPAN // dcp)
        if type(spec) is FullAttentionSpec
        else spec
        for name, spec in specs.items()
    }
    (cfg,) = get_kv_cache_configs(config, [specs], [GPU_BUDGET])
    plan = cfg.long_context_plan
    layout = host_region_layout(cfg, uuid4().hex)
    effective = 2 if dedup and dcp == 1 and replicas == 2 else 1
    assert layout.replicas == effective
    assert plan.host_history_blocks == 17
    if effective == 1:
        assert layout.num_pages == 17
        assert plan.host_pool_bytes == 17 * WORKERS * layout.worker_bytes
        config.kernel_config.long_context_kv = replace(
            settings, host_kv_dedup_replicas=False
        )
        (baseline,) = get_kv_cache_configs(config, [specs], [GPU_BUDGET])
        assert plan == baseline.long_context_plan
        assert plan.describe() == baseline.long_context_plan.describe()
    else:
        assert layout.num_pages == 18 + 2 * plan.host_component_pages
    # Keep the planned strides and payloads with a small mmap.
    layout = replace(layout, num_pages=8)
    group = cfg.kv_cache_groups[cfg.host_kv_group_id]
    names = cfg.host_kv_layers
    index_names = [name for name in group.layer_names if name not in names]
    sizes = [specs[name].page_size_bytes for name in index_names]
    private_main = mtp and effective == 2
    extra = (
        sum(
            specs[name].page_size_bytes
            for name in (*names, *index_names)
            if name.startswith("mtp.")
        )
        if private_main
        else 0
    )
    width = (
        (
            max(
                cfg.host_kv_page_size_bytes + sum(sizes) + extra, layout.component_bytes
            )
            + 15
        )
        // 16
        * 16
    )
    stride = WORKERS * width // effective
    assert stride == layout.row_bytes == plan.geometry.host_bytes_per_block // effective
    assert layout.worker_bytes == width
    assert plan.geometry.host_mtp_bytes_per_block == extra
    shape = HostHistoryShape(
        num_blocks=4,
        kernel_blocks_per_block=SPAN // dcp // 16,
        kernel_block_tokens=16,
        num_layers=len(names),
        kv_heads=1,
        head_dim=256,
        dtype=torch.uint8,
        hot_slots=16,
        max_requests=1,
        selection_width=4,
        max_write_rows=1,
        row_groups=1,
        tail_groups=0,
        dcp_world_size=dcp,
    )
    layer_bytes = 16 * 2 * 256
    physical_layers = len(names) + int(private_main)
    intervals: dict[tuple, set[tuple[int, int]]] = {}

    def check(view, base, expected, key):
        start = view.data_ptr() - base
        assert start == expected
        intervals.setdefault(key, set()).add((start, start + view.nbytes))

    owner = HostRegionOwner(layout)
    try:
        for rank in range(WORKERS):
            store = HostHistoryStore(
                shape, names, device="cpu", region_layout=layout, rank=rank
            )
            try:
                region = store.region
                base = region._base.data_ptr()
                component = region.create_view_at(0, layout.component_bytes)
                # MAIN pages at 2,3, STATE at 4 and DRAFT at 6. Use the
                # component transport's actual pointer computation.
                for page_id in (2, 3):
                    offset = page_id * stride + (rank // effective) * width
                    for i, name in enumerate(names):
                        private = private_main and name.startswith("mtp.")
                        slot = len(names) if private and rank % 2 else i
                        for subpage in range(shape.kernel_blocks_per_block):
                            check(
                                store.layer(name).host_view[page_id, subpage],
                                base,
                                offset
                                + (subpage * physical_layers + slot) * layer_bytes,
                                (page_id, name, subpage, private),
                            )
                    offset += (
                        shape.kernel_blocks_per_block * physical_layers * layer_bytes
                    )
                    for name, size, index in zip(
                        index_names, sizes, store.index_payloads
                    ):
                        private = private_main and name.startswith("mtp.")
                        check(
                            index[page_id],
                            base,
                            offset + (rank % 2) * size * int(private),
                            (page_id, name, -1, private),
                        )
                        offset += size * (2 if private else 1)
                ptrs = np.empty(2, dtype=np.int64)
                compute_sub_block_ptrs(np.array([4, 6]), 1, ptrs, component)
                for page_id, ptr in zip((4, 6), ptrs.tolist()):
                    offset = page_id * stride + rank * width
                    assert ptr - base == offset
                    check(
                        component[page_id],
                        base,
                        offset,
                        (page_id, "component", -1, True),
                    )
            finally:
                del component
                store.close()
        for (_, _, _, private), ranges in intervals.items():
            assert len(ranges) == (WORKERS if private else WORKERS // effective)
        occupied = sorted(
            interval for ranges in intervals.values() for interval in ranges
        )
        assert all(a[1] <= b[0] for a, b in zip(occupied, occupied[1:]))
    finally:
        owner.cleanup()


@pytest.mark.parametrize(
    "main,draft,shard_draft",
    [
        ("host", "host", True),
        ("host", "host", False),
        ("host", "gpu", True),
        ("gpu", "host", True),
    ],
)
def test_host_kv_layers_are_known_before_the_kv_cache(main, draft, shard_draft):
    # Profiling picks each layer's readers from where its main K/V lives,
    # before the KV cache config exists: the same layers it then holds.
    settings = LongContextKVConfig(
        enabled=True,
        main_kv_placement=main,
        draft_main_placement=draft,
        host_pool_tokens=17 * SPAN,
    )
    config = mtp_config(long_context=settings, max_model_len=SPAN, max_num_seqs=1)
    config.model_config.original_max_model_len = config.model_config.max_model_len
    names = long_context_host_kv_layers(config, mtp_specs(shard_draft=shard_draft))
    (cfg,) = get_kv_cache_configs(
        config, [mtp_specs(shard_draft=shard_draft)], [GPU_BUDGET]
    )
    assert names == set(cfg.host_kv_layers)
    draft_on_host = main == draft == "host" and shard_draft
    assert ("mtp.layers.48.self_attn" in names) is draft_on_host
    assert bool(names) is (main == "host")


def test_host_replica_switch_inert_on_gpu():
    settings = LongContextKVConfig(
        enabled=True, main_kv_placement="gpu", host_store_gib=64, hot_pool_gib=0.5
    )
    config = production_config(long_context=settings)
    config.parallel_config.decode_context_parallel_size = 1
    config.model_config.get_total_num_kv_heads = lambda: 2
    specs = {
        name: replace(spec, block_size=SPAN)
        if type(spec) is FullAttentionSpec
        else spec
        for name, spec in production_specs().items()
    }
    groups = get_kv_cache_groups(config, specs)
    baseline = plan_long_context_capacity(
        settings, get_long_context_geometry(config, groups), GPU_BUDGET, 16
    )
    settings = replace(settings, host_kv_dedup_replicas=True)
    config.kernel_config.long_context_kv = settings
    enabled = plan_long_context_capacity(
        settings, get_long_context_geometry(config, groups), GPU_BUDGET, 16
    )
    assert enabled == baseline
    assert enabled.geometry.host_kv_replicas == 1


@pytest.fixture(
    params=[(1616, 48, 107, 128, 3_994_752), (1072, 40, 64, 272, 2_823_648)],
    ids=["qfn", "qwen4"],
)
def host_replica_budget_case(request):
    span, target_layers, pool_gib, state_blocks, tokens = request.param
    config = mtp_config(max_model_len=524_288)
    config.model_config.original_max_model_len = config.model_config.max_model_len
    config.model_config.get_total_num_kv_heads = lambda: 2
    config.parallel_config.decode_context_parallel_size = 1
    config.scheduler_config.max_num_seqs = 16
    config.speculative_config.num_speculative_tokens = 5
    config.kv_transfer_config = SimpleNamespace(kv_connector="OffloadingConnector")
    config.kernel_config.long_context_kv = LongContextKVConfig(
        enabled=True, host_store_gib=pool_gib, state_blocks=state_blocks
    )
    specs = {}
    for name, spec in mtp_specs().items():
        if (
            name.startswith("model.layers.")
            and int(name.split(".")[2]) >= target_layers
        ):
            continue
        if type(spec) is FullAttentionSpec:
            spec = replace(
                spec,
                block_size=span,
                dtype=torch.int8,
                kv_quant_mode=KVQuantMode.INT8_PLANAR,
                dcp_sharded=True,
            )
        elif type(spec) is MLAAttentionSpec:
            spec = replace(spec, block_size=span, dtype=torch.int8, head_size=132)
        elif not name.endswith(".compressor_state"):
            spec = replace(spec, block_size=span)
        specs[name.replace("mtp.layers.48.", f"mtp.layers.{target_layers}.")] = spec
    return config, specs, pool_gib, tokens


def test_host_replica_legacy_token_budget(host_replica_budget_case):
    config, specs, _, tokens = host_replica_budget_case
    settings = config.kernel_config.long_context_kv
    settings = replace(settings, host_store_gib=None, host_pool_tokens=tokens)
    config.kv_transfer_config.kv_connector_extra_config = {"cpu_bytes_to_use": 8 * GiB}
    totals = []
    for dedup in (False, True):
        config.kernel_config.long_context_kv = replace(
            settings, host_kv_dedup_replicas=dedup
        )
        (cfg,) = get_kv_cache_configs(config, [specs], [DCP1_GPU_BUDGET])
        plan = cfg.long_context_plan
        layout = host_region_layout(cfg, "")
        assert layout.replicas == (2 if dedup else 1)
        totals.append(layout.row_bytes * layout.num_pages)
        assert totals[-1] == plan.host_pool_bytes
    assert totals[1] <= totals[0]


def test_host_replica_shared_history_uses_gpu_budget(host_replica_budget_case):
    config, specs, pool_gib, _ = host_replica_budget_case
    (baseline,) = get_kv_cache_configs(config, [specs], [DCP1_GPU_BUDGET])
    config.kernel_config.long_context_kv = replace(
        config.kernel_config.long_context_kv, host_kv_dedup_replicas=True
    )
    (cfg,) = get_kv_cache_configs(config, [specs], [DCP1_GPU_BUDGET])
    plan = cfg.long_context_plan
    row_bytes = plan.geometry.host_bytes_per_block
    assert plan.host_pool_bytes == (pool_gib * GiB // row_bytes) * row_bytes
    assert plan.hot_slots_per_block > 0
    assert plan.gpu_history_blocks == baseline.long_context_plan.gpu_history_blocks
    assert plan.gpu_history_blocks > plan.host_page_blocks
    assert plan.hot_pool_groups == plan.gpu_history_blocks * plan.hot_slots_per_block


def test_host_replica_admission_blocks_when_main_pages_run_out():
    settings = LongContextKVConfig(
        enabled=True, host_kv_dedup_replicas=True, host_pool_tokens=4 * SPAN
    )
    config = production_config(
        long_context=settings, max_model_len=SPAN, max_num_seqs=4
    )
    config.model_config.original_max_model_len = SPAN
    config.model_config.get_total_num_kv_heads = lambda: 2
    config.parallel_config.decode_context_parallel_size = 1
    specs = {
        name: replace(spec, block_size=SPAN)
        if type(spec) is FullAttentionSpec
        else spec
        for name, spec in production_specs(drafter=False, speculative_blocks=0).items()
    }
    (cfg,) = get_kv_cache_configs(config, [specs], [GPU_BUDGET])
    manager = KVCacheManager(
        generate_scheduler_kv_cache_config([cfg]),
        max_model_len=SPAN,
        hash_block_size=16,
        enable_caching=False,
    )
    ledger = manager.admission_ledger
    pool = manager.block_pool
    table = pool.host_pages
    frames = HostReservationLedger(table, pool._reclaim_cached_page)
    rows = ledger.plan.host_component_pages
    assert table.half_rows and rows > 0
    assert frames.reserve_frames(rows, "build", kinds=[PageKind.STATE] * rows)
    assert table.num_free() == ledger.plan.host_page_blocks == 3

    *admitted, waiting = make_requests(4, 1, 1)
    for request in admitted:
        assert manager.allocate_slots(request, 1) is not None

    assert pool.get_num_free_blocks() > 0
    assert table.num_free() == 0
    assert manager.allocate_slots(waiting, 1) is None
    assert ledger.blocked[HOST] == 1
    assert len(pool.bindings) == 3
    assert len({handle.page_id for handle in pool.bindings.values()}) == 3


@pytest.mark.parametrize(
    "pool_gib,span,layers,state_pages,legacy_pages,shared_pages,private_pages",
    [(64, 1072, 11, 272, 2634, 4723, 4285), (107, 1616, 13, 128, 2472, 4687, 4333)],
)
def test_host_replica_capacity(
    pool_gib, span, layers, state_pages, legacy_pages, shared_pages, private_pages
):
    # INT8 planar K/V uses 520 B per rank-local token and layer. The INT8
    # index stores 132 B per compressed group of four. One layer is MTP.
    geo = replace(
        geometry(),
        block_tokens=span,
        dcp_world_size=1,
        hot_kv_heads=1,
        hot_layers=layers,
        main_kv_bytes_per_block=layers * span * 520,
        logical_index_bytes_per_block=layers * (span // 4) * 132,
        state_bytes_per_block=(layers - 1) * span * 520,
        host_component_bytes_per_block=(layers - 1) * span * 520,
    )
    settings = LongContextKVConfig(
        enabled=True, host_store_gib=pool_gib, state_blocks=state_pages
    )
    before = plan_long_context_capacity(settings, geo, GPU_BUDGET, 16)
    shared_geo = replace(geo, host_kv_replicas=2)
    shared = plan_long_context_capacity(settings, shared_geo, GPU_BUDGET, 16)
    mtp_bytes = span * 553
    private_geo = replace(shared_geo, host_mtp_bytes_per_block=mtp_bytes)
    after = plan_long_context_capacity(settings, private_geo, GPU_BUDGET, 16)
    assert before.host_history_blocks == legacy_pages
    assert shared.host_page_blocks == shared_pages
    assert after.host_page_blocks == private_pages
    assert after.host_component_pages == state_pages
    assert shared.host_pool_bytes == before.host_pool_bytes <= pool_gib * GiB
    assert after.host_pool_bytes <= pool_gib * GiB
    assert f"MAIN {private_pages:,} pages" in after.describe()
    assert f"{span:,} tokens/page, {private_pages * span:,} tokens" in after.describe()
    assert f"MTP private {WORKERS * mtp_bytes:,} bytes/MAIN page" in after.describe()
    assert f"STATE/DRAFT budget {state_pages:,} full rows" in after.describe()


def test_production_geometry_reproduces_the_m0_ledger():
    geo = geometry()
    assert geo.unified_bytes_per_block == POOL_BLOCK_BYTES
    assert geo.block_tokens == SPAN
    assert geo.main_kv_bytes_per_block == MAIN_KV_BLOCK_BYTES
    assert geo.main_kv_bytes_per_block // SPAN == 3072  # B/token/GPU
    assert geo.index_bytes_per_block == INDEX_BLOCK_BYTES  # 768 B/token/GPU
    assert geo.state_bytes_per_block == STATE_BLOCK_BYTES
    assert geo.num_workers == WORKERS
    assert geo.host_bytes_per_block // SPAN == 12_288
    # 6 GDN groups x (2 + 7 speculative) + PLE 2 + DFlash2 window 15.
    assert geo.state_blocks_per_request == 6 * 9 + 2 + 15
    assert geometry(speculative_blocks=0).state_blocks_per_request == 6 * 2 + 2 + 15
    assert geo.ring_blocks_per_request == 1
    assert geo.history_blocks(524_288) == 316
    assert geo.history_blocks(MI) == 631
    # Main KV + index stay together; ring is GPU only; states are GPU state.
    assert geo.group_domains[0] == (GPU_HISTORY, HOST)
    assert geo.group_domains[1] == (GPU_HISTORY,)
    assert set(geo.group_domains[2:]) == {(STATE,)}
    # 512 top-k groups + tail group per row, 8 verify rows, 9 pinned groups.
    assert (geo.hot_row_groups, geo.decode_rows_per_request) == (513, 8)
    assert geo.hot_reserve_groups(MI) == 8 * 513 + 9
    assert geo.hot_reserve_groups(100) == 13  # never more than its history
    assert geometry(num_spec=0).hot_reserve_groups(MI) == 513 + 9
    assert (geo.dcp_world_size, geo.local_block_tokens) == (2, LOCAL)
    assert geo.hot_layers == 12
    assert geo.host_metadata_bytes_per_block == HOST_META_BYTES == 11_656
    assert geo.hot_slot_bytes == HOT_GROUP_BYTES


def test_production_sliding_state_capacity():
    config = production_config()
    config.num_lookahead_tokens = 8
    groups = get_kv_cache_groups(config, production_specs())
    geo = get_long_context_geometry(config, groups)
    assert geo.state_blocks_per_request == 56 + 15
    settings = LongContextKVConfig(enabled=True, host_pool_gib=96.13, hot_pool_gib=1.0)
    plan = plan_long_context_capacity(settings, geo, GPU_BUDGET, 8)
    assert plan.state_blocks == 8 * (56 + 5) + 10 + 7 == 505
    assert plan.max_concurrency(MI)["GPU state segment"] >= 8
    assert not replace(plan, state_blocks=70).fits(MI)
    assert replace(plan, state_blocks=71).fits(MI)
    assert (
        plan_long_context_capacity(
            replace(settings, state_blocks=71), geo, GPU_BUDGET, 8
        ).state_blocks
        == 71
    )


def test_async_sliding_state_admits_eighth_long_request():
    config = production_config()
    config.scheduler_config.async_scheduling = True
    config.max_concurrent_batches = 2
    config.max_in_flight_tokens = 2 * config.scheduler_config.max_num_batched_tokens
    assert config.speculative_config.num_speculative_tokens == 7
    assert config.num_lookahead_tokens == 8
    groups = get_kv_cache_groups(config, production_specs())
    geo = get_long_context_geometry(config, groups)
    settings = LongContextKVConfig(enabled=True, host_pool_gib=96.13, hot_pool_gib=1.0)
    plan = plan_long_context_capacity(settings, geo, GPU_BUDGET, 8)
    # Seven requests hold the decode upper bound; the eighth needs its peak.
    free = plan.state_blocks - 7 * (56 + 5)
    assert free >= geo.state_blocks_per_request, (free, geo.state_blocks_per_request)
    assert (plan.state_blocks, free, geo.state_blocks_per_request) == (515, 88, 81)


def test_hot_slots_use_worker_local_dcp_geometry():
    geo = geometry()
    # Twelve layers of [slot, K/V, four LOCAL tokens, head=1, dim=256] uint8.
    assert geo.hot_slot_bytes == 12 * 2 * 4 * 256 == 24_576
    rank0_tokens = [
        (4 * group + offset) // 2 for group in range(0, 1024, 2) for offset in (0, 2)
    ]
    assert len({token // 4 for token in rank0_tokens}) == 512
    parts = geo.hot_memory_bytes(4113, 1)
    assert parts["payload"] == 4113 * 24_576
    assert parts["metadata"] > 0
    assert parts["workspace"] > 0
    budget = geo.hot_bytes_for_groups(4113, 1)
    assert geo.hot_groups_for_bytes(budget, 1) == 4113
    assert geo.hot_groups_for_bytes(budget - 1, 1) == 4112


def test_hot_memory_uses_the_engine_store_workspace():
    from vllm.models.qwen4_exp.nvidia.host_kv.history import HostHistoryShape

    geo = geometry(max_model_len=128)
    shape = HostHistoryShape(
        num_blocks=2,
        kernel_blocks_per_block=1,
        kernel_block_tokens=832,
        num_layers=12,
        kv_heads=1,
        head_dim=256,
        dtype=torch.uint8,
        hot_slots=4113,
        max_requests=1,
        selection_width=2051,
        max_write_rows=8192,
        staged_writethrough=geo.hot_staged_writethrough,
    )
    parts = shape.fixed_device_memory_bytes()
    actual = geo.hot_memory_bytes(4113)
    assert actual["workspace"] == sum(
        parts[name]
        for name in (
            "indices",
            "staging",
            "staging_slots",
            "write_stage",
            "write_targets",
        )
    )
    assert sum(actual.values()) == sum(parts.values())


def expected(n, max_len, *, replay, shard, hot_gib, host_gib):
    """Hand-written capacity arithmetic for the table cases (main K/V in
    the host store: a history block costs index pages + store metadata, and
    the history IDs never outnumber the host pages, one of which backs the
    null block). The default union prefill gather keeps its transient
    workspace out of the history budget, less the grouped plan the main path
    made when profiling."""
    # The DFlash window uses 832-token blocks after layout resolution.
    state_blocks = n * (6 * (2 if replay else 9) + 2 + 5) + 10 + n - 1
    index_bytes = INDEX_BLOCK_BYTES // (2 if shard else 1) + HOST_META_BYTES
    geo = geometry(max_model_len=max_len, speculative_blocks=0 if replay else 7)
    hot_groups = geo.hot_groups_for_bytes(int(hot_gib * GiB), n)
    hot_bytes = geo.hot_bytes_for_groups(hot_groups, n)
    staging = union_gather_bytes(geo, n, grouped_plan=False)
    left = GPU_BUDGET - (state_blocks + 1) * STATE_BLOCK_BYTES - hot_bytes - staging
    host_blocks = int(host_gib * GiB) // HOST_BLOCK_BYTES
    gpu_history = min(max(left // index_bytes - 1, 0), host_blocks - 1)
    history = -(-max_len // SPAN)
    return dict(
        state_blocks=state_blocks,
        gpu_history_blocks=gpu_history,
        host_history_blocks=host_blocks,
        hot_pool_groups=hot_groups,
        concurrency=min(
            gpu_history // (history + 1),
            host_blocks // history,
            hot_groups // min(-(-max_len // 2 // 4), 8 * 513 + 9),
            state_blocks // (6 * (2 if replay else 9) + 2 + 5),
            n,
        ),
    )


CASES = [
    # (requests, tokens, host GiB covering exactly those requests)
    (8, MI, 96.13),
    (8, 800_000, 73.28),
    (4, MI, 48.07),
    (8, 524_288, 48.15),
]


@pytest.mark.parametrize("n,max_len,host_gib", CASES)
@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("shard", [False, True])
@pytest.mark.parametrize("hot_gib", [0.5, 1.0])
def test_capacity_combinations(n, max_len, host_gib, replay, shard, hot_gib):
    geo = geometry(max_model_len=max_len, speculative_blocks=0 if replay else 7)
    if shard:  # index sharding halves the per-GPU index pages
        geo = replace(geo, index_bytes_per_block=geo.index_bytes_per_block // 2)
    settings = LongContextKVConfig(
        enabled=True, host_pool_gib=host_gib, hot_pool_gib=hot_gib
    )
    plan = plan_long_context_capacity(settings, geo, GPU_BUDGET, n)
    want = expected(
        n, max_len, replay=replay, shard=shard, hot_gib=hot_gib, host_gib=host_gib
    )
    assert plan.state_blocks == want["state_blocks"]
    assert plan.gpu_history_blocks == want["gpu_history_blocks"]
    assert plan.host_history_blocks == want["host_history_blocks"]
    assert plan.host_history_blocks >= n * geo.history_blocks(max_len)
    assert plan.hot_pool_groups == want["hot_pool_groups"]
    assert min(plan.max_concurrency(max_len).values()) == want["concurrency"]
    assert bool(plan.startup_problems()) is (want["concurrency"] == 0)
    assert plan.hot_pool_bytes == sum(
        geo.hot_memory_bytes(plan.hot_pool_groups, n).values()
    )
    if plan.hot_pool_groups:
        assert plan.hot_pool_bytes <= int(hot_gib * GiB)
        assert geo.hot_bytes_for_groups(plan.hot_pool_groups + 1, n) > int(
            hot_gib * GiB
        )


def test_union_bills_the_main_grouped_plan_once():
    # The main path makes its grouped page4 plan when profiling, before the
    # KV budget: the union bill keeps the other transients only.
    geo = geometry(max_model_len=MI, speculative_blocks=7)
    settings = LongContextKVConfig(enabled=True, host_pool_gib=96.13, hot_pool_gib=1)
    plan = plan_long_context_capacity(settings, geo, GPU_BUDGET, 8)
    full = union_gather_bytes(geo, 8)
    plan_bytes = _union_gather_bill(geo, 8, None)["grouped_plan_workspace"]
    assert plan_bytes > 0
    assert plan.staging_bytes == full - plan_bytes
    assert union_gather_bytes(geo, 8, grouped_plan=False) == full - plan_bytes
    # A budget fixed by kv_cache_memory_bytes did not take it: billed here.
    fixed = plan_long_context_capacity(
        settings, geo, GPU_BUDGET, 8, reader_reserved=False
    )
    assert fixed.staging_bytes == full


def test_capacity_table_headlines():
    """Domain arithmetic only; physical engine concurrency is unverified."""
    # Block-ID metadata is charged to history, not duplicated per request
    # inside the fixed hot-pool budget.
    geo = replace(
        geometry(speculative_blocks=0), index_bytes_per_block=INDEX_BLOCK_BYTES // 2
    )
    plan = plan_long_context_capacity(
        LongContextKVConfig(enabled=True, host_pool_gib=96.13, hot_pool_gib=0.5),
        geo,
        GPU_BUDGET,
        8,
    )
    assert plan.hot_pool_groups > 0
    assert 0 < plan.max_concurrency(MI)["GPU hot-page pool"] < 8
    # One GiB now covers ten requests' decode unions; the scheduler's eight
    # sequence limit still applies. This is an arithmetic upper bound.
    larger = plan_long_context_capacity(
        LongContextKVConfig(enabled=True, host_pool_gib=96.13, hot_pool_gib=1.0),
        geo,
        GPU_BUDGET,
        8,
    )
    assert larger.max_concurrency(MI)["GPU hot-page pool"] == 10

    # Replicated index, replay off: only 3 x 1Mi fit on the GPU side.
    plan = plan_long_context_capacity(
        LongContextKVConfig(enabled=True, host_pool_gib=96.13, hot_pool_gib=0.5),
        geometry(),
        GPU_BUDGET,
        8,
    )
    assert plan.max_concurrency(MI)["GPU history segment"] == 3


def test_explicit_hot_pool_ratio_keeps_manual_sizing():
    geo = geometry()
    plan = plan_long_context_capacity(
        LongContextKVConfig(
            enabled=True, host_pool_tokens=8 * 631 * SPAN, hot_pool_ratio=0.10
        ),
        geo,
        GPU_BUDGET,
        8,
    )
    assert plan.host_history_blocks == 8 * 631
    assert plan.hot_pool_groups == int(8 * 631 * SPAN * 0.10 / 2) // 4
    half = plan_long_context_capacity(
        LongContextKVConfig(
            enabled=True, host_pool_tokens=8 * 631 * SPAN, hot_pool_ratio=0.05
        ),
        geo,
        GPU_BUDGET,
        8,
    )
    assert half.hot_pool_groups == int(8 * 631 * SPAN * 0.05 / 2) // 4
    # 10 % of 8 x 1Mi on every GPU is 2.4 GiB: too much next to the index.
    assert plan.hot_pool_bytes > 2.3 * GiB
    assert plan.hot_pool_source == half.hot_pool_source == "manual"


@pytest.mark.parametrize("host_gib", [24.0, 96.13, 112.0])
@pytest.mark.parametrize("explicit", [False, True])
def test_auto_uses_demand_sized_history_then_all_remaining_memory(host_gib, explicit):
    geo = replace(
        geometry(speculative_blocks=0), index_bytes_per_block=INDEX_BLOCK_BYTES // 2
    )
    settings = LongContextKVConfig(
        enabled=True,
        host_pool_gib=host_gib,
        hot_pool_gib="auto" if explicit else None,
        prefill_staging_gib=0.125,
    )
    plan = plan_long_context_capacity(settings, geo, GPU_BUDGET, 8)
    validate_long_context_plan(plan)
    assert plan.hot_pool_source == "auto"
    assert plan.gpu_history_blocks == min(8 * (631 + 1), plan.host_history_blocks - 1)
    assert plan.hot_pool_groups >= 8 * (8 * 513 + 9)
    used = (
        plan.gpu_state_bytes
        + plan.gpu_history_bytes
        + plan.gpu_hot_pool_bytes
        + plan.staging_bytes
    )
    next_slot = (
        geo.hot_bytes_for_groups(plan.hot_pool_groups + 1, 8) - plan.hot_pool_bytes
    )
    assert 0 <= plan.gpu_remaining_bytes == GPU_BUDGET - used < next_slot
    text = plan.describe()
    for key, value in (
        ("state", plan.gpu_state_bytes),
        ("history", plan.gpu_history_bytes),
        ("hot", plan.gpu_hot_pool_bytes),
        ("staging", plan.staging_bytes),
        ("history_rounding_unused", plan.gpu_remaining_bytes),
        ("hot_pool_source", "auto"),
    ):
        assert f"{key}={value}" in text


@pytest.mark.parametrize("placement", ["host", "gpu"])
def test_auto_verify_minimum_and_budget_suggestion_round_trip(placement):
    geo = geometry(max_model_len=32, speculative_blocks=0)
    seqs = 8
    settings = LongContextKVConfig(
        enabled=True,
        host_pool_tokens=100 * SPAN,
        main_kv_placement=placement,
        prefill_staging_gib=0.125,
    )
    plan = plan_long_context_capacity(settings, geo, GPU_BUDGET, seqs)
    geo = plan.geometry
    groups = seqs * (
        (8 * 513 + 9) if placement == "gpu" else geo.hot_reserve_groups(32)
    )
    minimum = (
        plan.gpu_state_bytes
        + (plan.history_demand_blocks + 1) * plan.history_bytes_per_block
        + plan.staging_bytes
        + geo.hot_bytes_for_groups(groups, seqs)
    )
    enough = plan_long_context_capacity(settings, geo, minimum, seqs)
    validate_long_context_plan(enough)
    assert enough.hot_pool_groups == groups
    for budget in (minimum - 1, plan.gpu_state_bytes - 1, 0):
        small = plan_long_context_capacity(settings, geo, budget, seqs)
        with pytest.raises(
            ValueError, match=f"verify working sets need {groups}"
        ) as info:
            validate_long_context_plan(small)
        assert f"GPU KV budget >= {minimum} bytes" in str(info.value)
        assert "hot_pool_gib >= " in str(info.value)
        assert "largest max_model_len" not in str(info.value)


def test_gpu_auto_keeps_physical_history_and_only_budgets_hot_admission():
    geo = geometry(max_model_len=32, speculative_blocks=0)
    kwargs = dict(enabled=True, host_pool_gib=96.13, main_kv_placement="gpu")
    auto = plan_long_context_capacity(LongContextKVConfig(**kwargs), geo, GPU_BUDGET, 8)
    manual = plan_long_context_capacity(
        LongContextKVConfig(**kwargs, hot_pool_gib=1.0), geo, GPU_BUDGET, 8
    )
    validate_long_context_plan(auto)
    assert auto.gpu_hot_pool_bytes == 0
    assert auto.gpu_history_blocks == manual.gpu_history_blocks
    assert auto.segment_num_blocks() == manual.segment_num_blocks()
    assert auto.hot_pool_groups > 0
    assert "hot pool budgets admission only" in auto.describe()
    with pytest.raises(ValueError, match="needs exactly one of"):
        plan_long_context_capacity(
            LongContextKVConfig(enabled=True, main_kv_placement="gpu"),
            geo,
            GPU_BUDGET,
            8,
        )


def test_auto_still_requires_a_manually_sized_host_pool():
    with pytest.raises(
        ValueError, match="exactly one of (?:host_store_gib, )?host_pool_gib"
    ):
        LongContextKVConfig(enabled=True, hot_pool_gib="auto").validate_settings()
    with pytest.raises(ValueError, match="at most one of"):
        LongContextKVConfig(
            enabled=True, host_pool_gib=96, hot_pool_gib="auto", hot_pool_ratio=0.1
        ).validate_settings()


@pytest.mark.parametrize(
    "settings,state_blocks,domain,fix",
    [
        (
            dict(host_pool_gib=10.0, hot_pool_gib=0.5),
            None,
            "host history pool",
            # 631 history + 1 ring IDs, plus the null block's page.
            dict(host_pool_gib=None, host_pool_tokens=633 * SPAN),
        ),
        (
            dict(host_pool_gib=96.13, hot_pool_gib=0.01, prefill_staging_gib=6.0),
            None,
            "GPU history segment",
            dict(prefill_staging_gib=0),
        ),
        (
            dict(host_pool_gib=96.13, hot_pool_gib=0.5, state_blocks=10),
            None,
            "GPU state segment",
            dict(state_blocks=71),
        ),
        (
            dict(host_pool_gib=96.13, hot_pool_gib=5.0),
            None,
            "GPU history segment",
            dict(hot_pool_gib=0.5),
        ),
    ],
)
def test_startup_refuses_a_pool_that_cannot_hold_one_request(
    settings, state_blocks, domain, fix
):
    del state_blocks
    geo = geometry()
    plan = plan_long_context_capacity(
        LongContextKVConfig(enabled=True, **settings), geo, GPU_BUDGET, 1
    )
    with pytest.raises(ValueError, match=domain) as info:
        validate_long_context_plan(plan)
    assert "max_model_len=1,048,576" in str(info.value)
    # The suggested setting is enough on its own.
    fixed = plan_long_context_capacity(
        LongContextKVConfig(enabled=True, **{**settings, **fix}), geo, GPU_BUDGET, 1
    )
    validate_long_context_plan(fixed)


def test_startup_suggestion_values_round_trip():
    geo = geometry()
    plan = plan_long_context_capacity(
        LongContextKVConfig(enabled=True, host_pool_gib=1.0, hot_pool_gib=0.01),
        geo,
        GPU_BUDGET,
        1,
    )
    problems = plan.startup_problems()
    host = next(p for p in problems if "host history pool" in p)
    # A manual value is a lower bound: static host allocation can allocate more to fit
    # the
    # minimum active verify set. The host error remains actionable.
    assert plan.hot_pool_groups > plan.hot_pool_min_groups
    host_gib = float(host.split("host_pool_gib >= ")[1].split(" ")[0])
    hot_gib = 0.01
    assert host_gib == 12.06
    fixed = plan_long_context_capacity(
        LongContextKVConfig(enabled=True, host_pool_gib=host_gib, hot_pool_gib=hot_gib),
        geo,
        GPU_BUDGET,
        1,
    )
    assert fixed.startup_problems() == []
    # A 7 GiB pool (367 pages: null + ring + 365 history IDs) fits a shorter
    # context, which the error also reports.
    short = plan_long_context_capacity(
        LongContextKVConfig(enabled=True, host_pool_gib=7.0, hot_pool_gib=0.3),
        geo,
        GPU_BUDGET,
        1,
    )
    assert short.host_history_blocks == 367
    assert short.max_fitting_len() == 365 * SPAN
    assert "largest max_model_len is 607,360" in short.startup_problems()[-1]
    # A hot pool below one request's verify working set caps the context at
    # the history it can pin whole: 3,495 local groups x eight global tokens.
    tiny_hot = replace(short, hot_pool_groups=3495, host_history_blocks=631)
    assert tiny_hot.max_fitting_len() == 3495 * 8


def test_settings_validation():
    LongContextKVConfig().validate_settings()  # disabled: nothing required
    LongContextKVConfig(hot_pool_gib=1, hot_pool_ratio=0.1).validate_settings()
    with pytest.raises(
        ValueError, match="exactly one of (?:host_store_gib, )?host_pool_gib"
    ):
        LongContextKVConfig(enabled=True).validate_settings()
    with pytest.raises(
        ValueError, match="exactly one of (?:host_store_gib, )?host_pool_gib"
    ):
        LongContextKVConfig(
            enabled=True, host_pool_gib=1, host_pool_tokens=SPAN
        ).validate_settings()
    with pytest.raises(ValueError, match="at most one of"):
        LongContextKVConfig(
            enabled=True, host_pool_gib=1, hot_pool_gib=1, hot_pool_ratio=0.1
        ).validate_settings()
    for bad in (
        dict(host_pool_gib=0),
        dict(host_pool_tokens=-1),
        dict(hot_pool_gib=0),
        dict(hot_pool_gib=-1),
        dict(hot_pool_gib="automatic"),
        dict(hot_pool_gib=float("inf")),
        dict(hot_pool_gib=float("nan")),
        dict(hot_pool_ratio=1.5),
        dict(prefill_staging_gib=-1),
        dict(state_blocks=0),
    ):
        with pytest.raises(pydantic.ValidationError):
            LongContextKVConfig(**bad)
    config = KernelConfig(
        long_context_kv={"enabled": True, "host_pool_gib": 96, "hot_pool_gib": 0.5}
    )
    assert config.long_context_kv.enabled
    assert config.long_context_kv.prewarm_hot_pool


def test_disabled_mode_does_not_change_the_compile_hash():
    base = KernelConfig().compute_hash()
    inert = KernelConfig(
        long_context_kv=LongContextKVConfig(host_pool_gib=5, hot_pool_ratio=0.2)
    ).compute_hash()
    assert inert == base
    assert (
        KernelConfig(
            long_context_kv=LongContextKVConfig(hot_pool_gib="auto", host_pool_gib=5)
        ).compute_hash()
        == base
    )
    enabled = KernelConfig(
        long_context_kv=LongContextKVConfig(enabled=True, host_pool_gib=5)
    ).compute_hash()
    assert enabled != base


def kv_cache_configs(
    settings, *, max_model_len=MI, memory=GPU_BUDGET, speculative_blocks=7
):
    config = production_config(max_model_len=max_model_len, long_context=settings)
    config.model_config.original_max_model_len = max_model_len
    specs = production_specs(speculative_blocks=speculative_blocks)
    return get_kv_cache_configs(config, [specs] * WORKERS, [memory] * WORKERS)


def test_static_auto_uses_common_minimum_budget_for_every_worker(
    monkeypatch,
):
    # Static and shared hot pools both need the same cross-rank pass plan.
    monkeypatch.setattr("vllm.v1.core.long_context_kv.SHARED_HOT_REGION", False)
    settings = LongContextKVConfig(enabled=True, host_pool_gib=112)
    config = production_config(max_model_len=32, long_context=settings)
    config.model_config.original_max_model_len = 32
    specs = production_specs(speculative_blocks=0)
    budgets = [5 * GiB, 3 * GiB, 4 * GiB, 3 * GiB + 100_000]
    workers = get_kv_cache_configs(config, [specs] * 4, budgets)
    for worker, budget in zip(workers, budgets):
        plan = worker.long_context_plan
        assert plan.gpu_budget_bytes == min(budgets)
        assert plan.gpu_budget_bytes <= budget
        assert (
            0
            <= plan.gpu_remaining_bytes
            < (
                plan.geometry.hot_bytes_for_groups(plan.hot_pool_groups + 1, 8)
                - plan.hot_pool_bytes
            )
        )
        assert worker.block_segments == workers[0].block_segments
    scheduler = generate_scheduler_kv_cache_config(workers)
    assert scheduler.long_context_plan == workers[1].long_context_plan
    assert len({w.long_context_plan for w in workers}) == 1
    config.cache_config.num_gpu_blocks_override = 700
    overridden = get_kv_cache_configs(config, [specs] * 4, budgets)
    assert all(
        w.long_context_plan.gpu_budget_bytes == 700 * POOL_BLOCK_BYTES
        for w in overridden
    )
    assert len({w.long_context_plan for w in overridden}) == 1


def test_startup_splits_the_pool_into_state_and_history_segments():
    # With the main K/V still on the GPU a history block costs index + main
    # K/V (6.39 MB/GPU), so 8 x 1Mi needs GDN state replay (s = 0) in 6.05 GiB.
    off = kv_cache_configs(LongContextKVConfig(), speculative_blocks=0)
    on = kv_cache_configs(
        LongContextKVConfig(
            enabled=True, host_pool_gib=13.0, hot_pool_gib=1.0, main_kv_placement="gpu"
        ),
        speculative_blocks=0,
    )
    for disabled, enabled in zip(off, on):
        assert disabled.long_context_plan is None
        assert disabled.block_segments is None
        assert disabled.num_blocks == GPU_BUDGET // POOL_BLOCK_BYTES
        plan = enabled.long_context_plan
        assert plan is not None and plan.main_kv_on_gpu
        assert enabled.block_segments.num_blocks == plan.segment_num_blocks()
        assert enabled.num_blocks == plan.gpu_history_blocks + 1
        assert disabled.kv_cache_groups == enabled.kv_cache_groups
        assert sum(t.size for t in enabled.kv_cache_tensors) == (
            plan.gpu_state_bytes + plan.gpu_history_bytes
        )
    plan = on[0].long_context_plan
    assert plan.state_blocks == 8 * (14 + 5) + 10 + 7
    assert plan.gpu_budget_bytes == GPU_BUDGET
    assert plan.host_history_blocks == 13 * GiB // (WORKERS * MAIN_KV_BLOCK_BYTES)
    assert plan.geometry.max_model_len == MI
    assert plan.history_bytes_per_block == POOL_BLOCK_BYTES
    assert plan.gpu_history_blocks == (
        (GPU_BUDGET - (plan.state_blocks + 1) * STATE_BLOCK_BYTES) // POOL_BLOCK_BYTES
        - 1
    )
    # Without replay the 1Mi request does not fit next to 8 requests' states.
    with pytest.raises(ValueError, match="largest max_model_len is 1,013,376"):
        kv_cache_configs(
            LongContextKVConfig(
                enabled=True,
                host_pool_gib=13.0,
                hot_pool_gib=1.0,
                main_kv_placement="gpu",
            )
        )


def test_startup_rejects_too_small_pools():
    with pytest.raises(ValueError, match="host history pool"):
        kv_cache_configs(
            LongContextKVConfig(enabled=True, host_pool_gib=1.0, hot_pool_gib=0.1)
        )


def test_unsupported_layouts_are_rejected_at_startup():
    settings = LongContextKVConfig(enabled=True, host_pool_gib=13.0)
    config = production_config(long_context=settings)
    plain = {
        "layer": FullAttentionSpec(
            block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
        )
    }
    with pytest.raises(ValueError, match="compressed-sparse"):
        get_long_context_geometry(config, get_kv_cache_groups(config, plain))
    groups = get_kv_cache_groups(config, production_specs())
    # A drafter that is neither DFlash nor MTP keeps its own full-history cache.
    other = production_config(long_context=settings, dflash=False)
    with pytest.raises(ValueError, match="DFlash or MTP drafting"):
        get_long_context_geometry(other, groups)
    pp = production_config(long_context=settings)
    pp.parallel_config.pipeline_parallel_size = 2
    with pytest.raises(ValueError, match="pipeline parallelism"):
        get_long_context_geometry(pp, groups)
    no_spec = production_config(long_context=settings)
    no_spec.speculative_config = None
    no_drafter = get_kv_cache_groups(no_spec, production_specs(drafter=False))
    geo = get_long_context_geometry(no_spec, no_drafter)
    assert geo.decode_rows_per_request == 1
    assert geo.state_blocks_per_request == 6 * 9 + 2


@pytest.mark.parametrize("connector", ["SimpleCPUOffloadConnector", "MultiConnector"])
@pytest.mark.parametrize("placement", ["host", "gpu"])
def test_split_pool_rejects_connectors_with_ambiguous_failure_ids(connector, placement):
    config = production_config(
        long_context=LongContextKVConfig(
            enabled=True, host_pool_gib=200, hot_pool_gib=1, main_kv_placement=placement
        )
    )
    groups = get_kv_cache_groups(config, production_specs())
    config.kv_transfer_config = SimpleNamespace(kv_connector=connector)
    with pytest.raises(ValueError, match="requires OffloadingConnector"):
        get_long_context_geometry(config, groups)
    config.kv_transfer_config.kv_connector = "OffloadingConnector"
    assert get_long_context_geometry(config, groups).group_domains[0] == (
        GPU_HISTORY,
        HOST,
    )


def test_hot_layout_refuses_unsupported_dcp():
    config = production_config()
    groups = get_kv_cache_groups(config, production_specs())
    config.parallel_config.decode_context_parallel_size = 4
    with pytest.raises(ValueError, match="DCP1 or DCP2"):
        get_long_context_geometry(config, groups)


def test_split_pool_rejects_custom_connector_with_builtin_name():
    config = production_config()
    groups = get_kv_cache_groups(config, production_specs())
    config.kv_transfer_config = SimpleNamespace(
        kv_connector="OffloadingConnector", kv_connector_module_path="custom.connector"
    )
    with pytest.raises(ValueError, match="built-in implementation"):
        get_long_context_geometry(config, groups)


def test_fixed_kv_size_bills_the_main_grouped_plan(host_replica_budget_case):
    # A profiled budget (kv_cache_memory_bytes unset or 0) took the main
    # path's grouped plan, which profiling creates; a fixed size did not.
    config, specs, _, _ = host_replica_budget_case
    staging = {}
    for fixed in (None, 0, DCP1_GPU_BUDGET):
        config.cache_config.kv_cache_memory_bytes = fixed
        (cfg,) = get_kv_cache_configs(config, [specs], [DCP1_GPU_BUDGET])
        staging[fixed] = cfg.long_context_plan.staging_bytes
    assert staging[0] == staging[None]
    assert staging[DCP1_GPU_BUDGET] > staging[None]
    # The prefill lane's check under the fixed size takes that bill back.
    from vllm.v1.core.kv_cache_utils import long_context_fixed_kv_grouped_plan_bytes

    billed = long_context_fixed_kv_grouped_plan_bytes(config, specs)
    assert billed == staging[DCP1_GPU_BUDGET] - staging[None]
