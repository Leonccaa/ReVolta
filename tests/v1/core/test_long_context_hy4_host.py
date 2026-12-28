# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hy4 host main K/V: geometry, admission, startup refusals and the GPU-placement
plan, from the real Hy4 cache groups."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.kernels.test_hy4_flash_paged import hy4_groups, vllm_config  # noqa: F401
from vllm.config.kernel import LongContextKVConfig
from vllm.v1.core.kv_cache_utils import (
    get_kv_cache_configs,
    get_long_context_geometry,
)
from vllm.v1.kv_cache_interface import CircularBufferSpec
from vllm.v1.kv_offload.host.device.budget import history_metadata_bytes
from vllm.v1.kv_offload.host.region import host_region_layout
from vllm.v1.kv_offload.tiering.fs.identity import canonical_digest

pytestmark = pytest.mark.cpu_test

GiB = 1 << 30
ROW_BYTES = {"fp8_ds_mla": 656, "int8_ds_mla": 656, "auto": 1152}


def host_settings(**kwargs) -> LongContextKVConfig:
    return LongContextKVConfig(
        enabled=True,
        host_pool_gib=64.0,
        prefill_gather="passes",
        staged_writethrough=False,
        **kwargs,
    )


def configure(config, *, settings, drafts=0):
    config.kernel_config.long_context_kv = settings
    config.cache_config.enable_prefix_caching = False
    config.kv_transfer_config = SimpleNamespace(kv_connector="OffloadingConnector")
    if drafts:
        config.speculative_config = SimpleNamespace(
            method="dfly2",
            use_dflash=lambda: False,
            use_dflash_family=lambda: False,
            use_eagle=lambda: False,
            uses_draft_model=lambda: False,
            num_speculative_tokens=drafts,
        )


@pytest.mark.parametrize("world", [1, 2, 4])
@pytest.mark.parametrize("cache_dtype", ["fp8_ds_mla", "int8_ds_mla", "auto"])
def test_hy4_host_geometry(vllm_config, monkeypatch, world, cache_dtype):  # noqa: F811
    specs, groups = hy4_groups(vllm_config, monkeypatch, world, cache_dtype, 0)
    configure(vllm_config, settings=host_settings())
    geo = get_long_context_geometry(vllm_config, groups)
    g = 4 // world
    assert geo.hot_group_tokens == g
    assert geo.hot_row_groups == 512
    assert geo.hot_layout.kind == "mla"
    assert geo.hot_layout.planes == 1
    assert geo.hot_tail_groups == 32 // g + 1
    assert geo.selection_width == 2048 // world
    assert geo.hot_layers == 12
    assert geo.hot_slot_bytes == 12 * ROW_BYTES[cache_dtype] * g
    assert geo.dcp_world_size == world
    # A row selects at most 512 slots, the tail adds its own groups.
    assert geo.hot_reserve_groups(131072) == min(
        131072 // world // g,
        geo.decode_rows_per_request * 512 + geo.hot_tail_groups,
    )
    local = geo.local_block_tokens
    assert geo.host_metadata_bytes_per_block == sum(
        history_metadata_bytes(local, 12, g).values()
    )
    # group_to_slot and wanted scale with 4/G: four times a QSA group at G=1.
    assert history_metadata_bytes(local, 12, g)["wanted"] == 4 * local // g


def test_hy4_gpu_placement_geometry_is_unchanged_by_the_host_fields(
    vllm_config,  # noqa: F811
    monkeypatch,
):
    specs, groups = hy4_groups(vllm_config, monkeypatch, 4, "fp8_ds_mla", 0)
    configure(
        vllm_config,
        settings=LongContextKVConfig(
            enabled=True, main_kv_placement="gpu", host_pool_gib=64.0
        ),
    )
    geo = get_long_context_geometry(vllm_config, groups)
    assert (geo.hot_group_tokens, geo.hot_row_groups) == (1, 512)


def hy4_cache(vllm_config, monkeypatch, *, world, dtype, drafts, budget, settings):  # noqa: F811
    specs, groups = hy4_groups(vllm_config, monkeypatch, world, dtype, drafts)
    configure(vllm_config, settings=settings, drafts=drafts)
    (cache,) = get_kv_cache_configs(vllm_config, [specs], [budget])
    return specs, groups, cache


def set_max_len(config, tokens):
    config.model_config.max_model_len = tokens
    config.model_config.original_max_model_len = tokens


@pytest.mark.parametrize("index_int8", [True, False])
def test_c8_512k_fits_in_1p2_gib(vllm_config, monkeypatch, index_int8):  # noqa: F811
    """Hold the main MLA format fixed while comparing both index formats."""
    vllm_config.kernel_config.qsa_index_int8 = index_int8
    specs, _ = hy4_groups(vllm_config, monkeypatch, 4, "int8_ds_mla", 5)
    set_max_len(vllm_config, 524288)
    configure(vllm_config, settings=host_settings(), drafts=5)
    old_specs = {
        name: replace(spec, head_size=129, page_size_padded=None)
        if isinstance(spec, CircularBufferSpec)
        else replace(spec)
        for name, spec in specs.items()
    }
    budget = int(1.2 * GiB)
    (old_cache,) = get_kv_cache_configs(vllm_config, [old_specs], [budget])
    (cache,) = get_kv_cache_configs(vllm_config, [specs], [budget])
    plan, old = cache.long_context_plan, old_cache.long_context_plan
    rings = [spec for spec in specs.values() if isinstance(spec, CircularBufferSpec)]
    assert len(rings) == 12
    assert all(spec.real_page_size_bytes == 16 * 131 * 4 for spec in rings)
    # The extra columns fit in the existing physical page padding.
    assert plan.gpu_state_bytes == old.gpu_state_bytes
    assert plan.history_bytes_per_block == old.history_bytes_per_block
    assert plan.host_history_blocks == old.host_history_blocks
    assert host_region_layout(cache, "test") == host_region_layout(old_cache, "test")
    # SSD layout identity covers the group specs even when page strides agree.
    assert canonical_digest(cache.kv_cache_groups) != canonical_digest(
        old_cache.kv_cache_groups
    )
    assert not plan.main_kv_on_gpu and plan.max_num_seqs == 8
    assert plan.fits(524288)
    bounds = plan.max_concurrency(524288)
    assert bounds == old.max_concurrency(524288)
    # Decode state is sized for eight requests; the per-request peak bound is
    # the single-request prefill case.
    assert plan.state_blocks >= 8 * plan.geometry.state_decode_blocks_per_request
    if index_int8:
        assert min(v for k, v in bounds.items() if "state" not in k) >= 8
    assert bounds["max_num_seqs"] == 8


def test_shared_shadow_bill_covers_worker_allocation(vllm_config, monkeypatch):  # noqa: F811
    import torch

    from vllm.v1.kv_offload.host.device.shadow import HotShadowTable

    specs, _ = hy4_groups(vllm_config, monkeypatch, 4, "int8_ds_mla", 5)
    set_max_len(vllm_config, 524288)
    configure(vllm_config, settings=host_settings(), drafts=5)
    (cache,) = get_kv_cache_configs(vllm_config, [specs], [int(1.2 * GiB)])
    plan = cache.long_context_plan
    geo = plan.geometry
    assert plan.value_shadow and plan.hot_slots_per_block and geo.hot_group_tokens == 1
    groups_per_block = geo.local_block_tokens // geo.hot_group_tokens
    num_blocks = plan.gpu_history_blocks + 1  # includes the null block
    shadow = HotShadowTable(
        num_blocks * groups_per_block, groups_per_block, torch.device("cpu")
    )
    billed = num_blocks * (
        plan.history_bytes_per_block
        - replace(plan, value_shadow=False).history_bytes_per_block
    )
    assert billed >= shadow.device_bytes()["shadow"]


def test_host_kv_config_holds_only_index_and_state_tensors(
    vllm_config,  # noqa: F811
    monkeypatch,
):
    specs, groups, cache = hy4_cache(
        vllm_config,
        monkeypatch,
        world=4,
        dtype="fp8_ds_mla",
        drafts=5,
        budget=3 * GiB,
        settings=host_settings(),
    )
    main = [
        name
        for name, spec in groups[0].kv_cache_spec.kv_cache_specs.items()
        if spec.compress_ratio == 1
    ]
    assert len(main) == 12 and set(cache.host_kv_layers) == set(main)
    placed = {n for t in cache.kv_cache_tensors for n in t.shared_by}
    assert not placed & set(main)
    assert placed == set(specs) - set(main)


@pytest.mark.parametrize(
    "change,match",
    [
        (dict(prefill_gather="union", staged_writethrough=False), "prefill_gather"),
        (
            dict(prefill_gather="passes", staged_writethrough=True),
            "staged_writethrough",
        ),
    ],
)
def test_host_refuses_unsupported_settings(
    vllm_config,  # noqa: F811
    monkeypatch,
    change,
    match,
):
    specs, groups = hy4_groups(vllm_config, monkeypatch, 4, "fp8_ds_mla", 0)
    configure(
        vllm_config,
        settings=LongContextKVConfig(enabled=True, host_pool_gib=64.0, **change),
    )
    with pytest.raises(ValueError, match=match):
        get_long_context_geometry(vllm_config, groups)


def test_host_still_requires_a_pool(vllm_config, monkeypatch):  # noqa: F811
    with pytest.raises(ValueError, match="needs exactly one of"):
        hy4_cache(
            vllm_config,
            monkeypatch,
            world=4,
            dtype="fp8_ds_mla",
            drafts=0,
            budget=3 * GiB,
            settings=LongContextKVConfig(
                enabled=True, prefill_gather="passes", staged_writethrough=False
            ),
        )


def test_host_allows_prefix_caching(vllm_config, monkeypatch):  # noqa: F811
    _, groups = hy4_groups(vllm_config, monkeypatch, 4, "fp8_ds_mla", 0)
    configure(vllm_config, settings=host_settings())
    vllm_config.cache_config.enable_prefix_caching = True
    assert get_long_context_geometry(vllm_config, groups).block_tokens == 256


@pytest.mark.parametrize("drafts", [0, 5])
@pytest.mark.parametrize("world", [1, 4])
def test_gpu_placement_starts_when_blocks_fit(
    vllm_config,  # noqa: F811
    monkeypatch,
    world,
    drafts,
):
    """Hy4 with main K/V on the GPU needs no hot or host pool sizing: about
    2.9 GiB, 128K and eight requests start without hot_pool_gib, whatever the
    (unused) host pool setting says."""
    settings = LongContextKVConfig(enabled=True, main_kv_placement="gpu")
    _, _, cache = hy4_cache(
        vllm_config,
        monkeypatch,
        world=world,
        dtype="fp8_ds_mla",
        drafts=drafts,
        budget=int(2.9 * GiB),
        settings=settings,
    )
    plan = cache.long_context_plan
    assert plan.main_kv_on_gpu and plan.hot_pool_unused
    assert plan.hot_pool_groups == 0 and plan.gpu_hot_pool_bytes == 0
    assert plan.gpu_history_blocks >= plan.geometry.history_blocks(131072)
    assert plan.host_history_blocks == plan.gpu_history_blocks

    from vllm.v1.core.long_context_kv import LongContextAdmissionLedger

    ledger = LongContextAdmissionLedger(plan, num_blocks=1, physical_segments=True)
    request = SimpleNamespace(request_id="r", num_prompt_tokens=100, max_tokens=20)
    assert ledger.admit(request, [0] * len(plan.geometry.group_domains))
    ledger.commit(request)
    assert ledger.hot_used == 0
    ledger.release(request.request_id)


def test_gpu_placement_reports_a_real_shortfall(vllm_config, monkeypatch):  # noqa: F811
    """When the physical blocks do not fit, the error names the GPU history
    segment, not a hot pool the plan never allocates."""
    settings = LongContextKVConfig(enabled=True, main_kv_placement="gpu")
    with pytest.raises(ValueError) as err:
        hy4_cache(
            vllm_config,
            monkeypatch,
            world=4,
            dtype="fp8_ds_mla",
            drafts=0,
            budget=GiB // 4,
            settings=settings,
        )
    assert "GPU history segment" in str(err.value)


def test_hy4_worker_binds_planned_single_token_slots(
    vllm_config,  # noqa: F811
    monkeypatch,
    tmp_path,
):
    import os

    import torch

    from vllm.v1.kv_offload.host.device.engine import build_host_history_store
    from vllm.v1.worker.utils import clear_layer_kv_caches

    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("CPU history store needs the Triton interpreter")
    monkeypatch.setenv("VLLM_SM70_HOST_KV_STATIC_HOT_POOL", "1")
    specs, groups = hy4_groups(vllm_config, monkeypatch, 4, "int8_ds_mla", 0)
    set_max_len(vllm_config, 8192)
    settings = replace(host_settings(hot_pool_gib=0.2), host_pool_gib=0.5)
    configure(vllm_config, settings=settings)
    (cache,) = get_kv_cache_configs(vllm_config, [specs], [3 * GiB])
    layout = host_region_layout(cache, vllm_config.instance_id)
    with (tmp_path / f"vllm_offload_host_v2_{layout.instance_id}.mmap").open("wb") as f:
        f.truncate(layout.num_pages * layout.row_bytes)
    monkeypatch.setattr(
        "vllm.v1.kv_offload.cpu.shared_offload_region._SHM_DIR", tmp_path
    )
    monkeypatch.setattr(
        "vllm.distributed.get_world_group", lambda: SimpleNamespace(rank_in_group=0)
    )
    layers = vllm_config.compilation_config.static_forward_context
    sizes = [group.kv_cache_spec.block_size for group in groups]
    store = build_host_history_store(
        cache, vllm_config, layers, sizes, torch.device("cpu")
    )
    assert store is not None
    mapping = store.region.mmap_obj
    try:
        s = store.shape
        assert (s.dcp_world_size, s.group_tokens, s.planes) == (4, 1, 1)
        assert (s.selection_width, s.head_dim) == (512, ROW_BYTES["int8_ds_mla"])
        assert s.page_bytes == layout.main_bytes
        for name in cache.host_kv_layers:
            assert layers[name].host_history is store.layer(name)
    finally:
        clear_layer_kv_caches(layers.values())
        store.close()
    assert mapping.closed


def test_host_kv_batch_uses_the_hot_group_size(vllm_config, monkeypatch):  # noqa: F811
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.kv_offload.host.device.planning import max_local_tokens

    specs, groups = hy4_groups(vllm_config, monkeypatch, 4, "fp8_ds_mla", 0)
    configure(vllm_config, settings=host_settings())
    geo = get_long_context_geometry(vllm_config, groups)
    request = SimpleNamespace(num_computed_tokens=1000)
    fake = SimpleNamespace(
        requests={"r": request},
        kv_cache_manager=SimpleNamespace(
            admission_ledger=SimpleNamespace(plan=SimpleNamespace(geometry=geo))
        ),
    )
    local = max_local_tokens(1001, geo.dcp_world_size, geo.dcp_interleave)
    ((rows, g_q, kind),) = Scheduler._host_kv_batch(fake, {"r": 1}).values()
    # One-token hot groups: one group per local token, not one per four.
    assert (rows, g_q, kind) == (1, local, 0) and local > 4


# DFly2 draft reads from the host history -------------------------------------

ROW = 656
KBS = 8


def _host_store():
    import torch

    from vllm.v1.kv_offload.host.device.history import (
        HostHistoryShape,
        HostHistoryStore,
        hot_alias_view,
    )

    shape = HostHistoryShape(
        num_blocks=4,
        kernel_blocks_per_block=2,
        kernel_block_tokens=KBS,
        num_layers=1,
        kv_heads=1,
        head_dim=ROW,
        dtype=torch.uint8,
        hot_slots=8,
        max_requests=1,
        selection_width=4,
        max_write_rows=3 * 2 * KBS,
        row_groups=4,
        tail_groups=0,
        read_rows=2,
        prefill_gather="passes",
        slots_per_block=2,
        group_tokens=1,
        planes=1,
    )
    page = torch.empty((4, 2 * ROW), dtype=torch.uint8)
    store = HostHistoryStore(
        shape, ["a"], device="cpu", hot_views=[hot_alias_view(page, shape)]
    )
    store.bind_pages([(1, 3), (2, 1), (3, 2)])
    store.apply_roles([], [1])
    store.set_step_plan(4, None)
    store.begin_blocks([1, 2, 3])
    return store


@pytest.mark.parametrize("dtype", ["fp8", "int8"])
def test_dfly2_gather_context_host_matches_gpu_cache(dtype):
    """Rows written to the host history read back, decoded, exactly as the
    same rows in a GPU-resident cache; reverse check: one flipped byte differs."""
    import torch

    from vllm.models.hy_v4_flash.nvidia.dfly2 import DraftContext, gather_context
    from vllm.models.hy_v4_flash.sm70.kernels import pack_ds_mla_torch
    from vllm.v1.kv_offload.host.device.history import HostHistoryLayer

    if not hasattr(HostHistoryLayer, "read_rows"):
        pytest.skip("needs the single-plane host history rows (store lane)")
    torch_dtype = torch.uint8 if dtype == "fp8" else torch.int8
    gen = torch.Generator().manual_seed(3)
    n = 3 * 2 * KBS
    latent = 512
    rows = pack_ds_mla_torch(
        torch.randn(n, latent, generator=gen).half(),
        torch.randn(n, 64, generator=gen).half(),
        torch_dtype,
    ).reshape(n, ROW)
    store = _host_store()
    layer = store.layer("a")
    slots = torch.arange(2 * KBS, 2 * KBS + n, dtype=torch.int64)
    stage = layer.staging_rows(n)
    stage[:, 0].copy_(rows)
    layer.write_rows(stage[:, 0], slots)
    # The same rows in a paged GPU-style cache, by physical slot.
    cache = torch.zeros(8, KBS, ROW, dtype=torch_dtype)
    cache.view(-1, ROW)[2 * KBS : 2 * KBS + n] = rows.view(torch_dtype)
    pick = torch.tensor(
        [[2 * KBS, 2 * KBS + 5, 3 * KBS + 1, 0], [2 * KBS + 2, 0, 0, 0]]
    )
    counts = torch.tensor([3, 1], dtype=torch.int32)
    pick32 = pick.to(torch.int32)
    ref, ref_live = gather_context(DraftContext(cache, pick32, counts), latent)
    got, live = gather_context(
        DraftContext(torch.empty(0, dtype=torch_dtype), pick32, counts, None, layer),
        latent,
    )
    assert torch.equal(ref_live, live) and torch.equal(ref, got)
    assert got.abs().sum() > 0
    # Reverse check: one flipped byte in a live row must be seen.
    store.host_page(1)[0, 0, 0, 0] ^= 1
    bad, _ = gather_context(
        DraftContext(torch.empty(0, dtype=torch_dtype), pick32, counts, None, layer),
        latent,
    )
    assert not torch.equal(ref, bad)


def _mla_store(blocks=201, slots_per_block=4):
    import torch

    from vllm.v1.kv_offload.host.device.history import (
        HostHistoryShape,
        HostHistoryStore,
        hot_alias_view,
    )

    shape = HostHistoryShape(
        num_blocks=blocks,
        kernel_blocks_per_block=1,
        kernel_block_tokens=64,
        num_layers=1,
        kv_heads=1,
        head_dim=656,
        dtype=torch.uint8,
        hot_slots=blocks * slots_per_block,
        max_requests=8,
        selection_width=512,
        max_write_rows=2304,
        row_groups=512,
        tail_groups=33,
        dcp_world_size=4,
        read_rows=256,
        max_context_tokens=2304,
        decode_rows=6,
        prefill_gather="passes",
        slots_per_block=slots_per_block,
        group_tokens=1,
        planes=1,
    )
    page = torch.empty((blocks, slots_per_block * ROW), dtype=torch.uint8)
    return HostHistoryStore(
        shape, ["l0"], device="cpu", hot_views=[hot_alias_view(page, shape)]
    )


def _plan_and_read(store, rows, prefilling, read=True):
    """Runner plan for one step, then the attention-side pass list."""
    import numpy as np
    import torch

    from vllm.v1.kv_offload.host.device.history import (
        for_each_slot_pass,
    )
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    req_ids = [f"r{i}" for i in range(len(rows))]
    # Review example: 258 + 1 groups, 772 usable slots (conservative floor: 776).
    groups = [258, 1] if len(rows) == 2 else [258] * len(rows)
    requests = {r: (n, g, 0) for r, n, g in zip(req_ids, rows, groups)}
    output = SimpleNamespace(host_kv=SimpleNamespace(requests=requests, hot_slots=772))
    batch = SimpleNamespace(
        req_ids=req_ids,
        num_tokens=sum(rows),
        is_prefilling_np=np.array(prefilling),
    )
    GPUModelRunner._set_host_kv_plan(
        SimpleNamespace(host_history=store),
        output,
        batch,  # type: ignore[arg-type]
    )
    if not read:
        return None
    layer = SimpleNamespace(store=store, gather_slots=lambda s: s)
    seen: list[tuple[int, int]] = []
    slots = torch.zeros(sum(rows), 1, dtype=torch.int64)
    for_each_slot_pass(
        layer,  # type: ignore[arg-type]
        slots,
        lambda a, b, _hot: seen.append((a, b)),
        single_pass=False,
    )
    return seen


def test_hy4_short_mixed_step_plans_from_actual_rows_and_slots():
    """A 6-row verify next to a 2-row prefill fits one pass in 772 slots; the
    conservative fallback (776) used to reject it."""
    assert _plan_and_read(_mla_store(), [6, 2], [False, True]) == [(0, 8)]


def test_hy4_truncated_verify_plans_from_actual_rows():
    """A verify cut to 4 rows near max_model_len is not a Hy4 decode step;
    it must plan from actual rows rather than fall back (776 > 772)."""
    assert _plan_and_read(_mla_store(), [4], [False]) == [(0, 4)]


def test_hy4_uniform_verify_keeps_the_single_pass_plan():
    store = _mla_store()
    _plan_and_read(store, [6, 6], [False, False], read=False)
    assert store.step_passes is None
