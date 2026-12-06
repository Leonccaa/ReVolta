# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import logging
import os

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    _log_replica_write_differences,
)
from vllm.models.qwen4_exp.nvidia.host_kv.history import (
    HostHistoryRunnerView,
    HostHistoryShape,
    HostHistoryStore,
)
from vllm.models.qwen4_exp.nvidia.host_kv.replica_debug import ReplicaWriteDebug
from vllm.v1.attention.kv_codecs import INT8

pytestmark = pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1",
    reason="Host KV debug hashes run on the CPU interpreter here",
)


@pytest.mark.parametrize("private", [False, True], ids=["shared", "mtp"])
def test_replica_hashes_compare_staged_and_uva_encoded_sources(caplog, private):
    shape = HostHistoryShape(
        num_blocks=4,
        kernel_blocks_per_block=2,
        kernel_block_tokens=8,
        num_layers=1,
        kv_heads=1,
        head_dim=16,
        dtype=torch.int8,
        hot_slots=64,
        max_requests=2,
        selection_width=4,
        max_write_rows=3,
        row_groups=2,
        layout_cache_dtype=INT8.name,
        staged_writethrough=True,
    )
    name = "mtp.qsa" if private else "model.qsa"
    names = [name]
    stores = [HostHistoryStore(shape, names, device="cpu") for _ in range(2)]
    try:
        for store in stores:
            assert store.replica_debug is None
            store.replica_debug = ReplicaWriteDebug(shape, names, store.device, 3)
            store.bind_pages([(1, 3)])
        slots = [17, 25, 26]
        source = torch.arange(48, dtype=torch.float32).view(3, 1, 16) / 32
        key, ks = INT8.encode(source)
        value, vs = INT8.encode(source.flip(-1))
        slots_tensor = torch.tensor(slots)

        for step in (1, 2):
            reports = []
            for rank, store in enumerate(stores):
                debug = store.replica_debug
                assert debug is not None
                debug.begin_step()
                if rank == 0:
                    store.prepare_write(slots)
                value_scale = vs.clone()
                if step == 2 and rank == 1:
                    # Change one encoded scale bit without changing K or V.
                    value_scale.view(torch.int32)[0, 0] ^= 1
                store.layers[0].write_encoded(
                    key,
                    value,
                    slots_tensor,
                    key_scale=ks,
                    value_scale=value_scale,
                )
                # Recursive MTP writes use UVA and have at most one row per
                # request, even when the decode replay is padded.
                store.write_plan = None
                draft_batches = ([17, 27, -1], [18, 28, -1]) if private else ()
                for draft_slots in draft_batches:
                    store.layers[0].write_encoded(
                        key,
                        value,
                        torch.tensor(draft_slots),
                        key_scale=ks,
                        value_scale=vs,
                        decode=True,
                    )
                hashes = debug.finish_step()
                rows = (1, 2, 9, 10, 11, 12) if private else (1, 9, 10)
                assert hashes.keys() == {(name, 3, row) for row in rows}
                if private:
                    assert len(hashes[name, 3, 1]) == 2
                    assert hashes[name, 3, 1][-1] == hashes[name, 3, 2][0]
                metadata = OffloadingWorkerMetadata()
                metadata.replica_write_hashes = {(step, rank): hashes}
                reports.append(metadata)
            merged = reports[0].aggregate(reports[1])
            assert isinstance(merged, OffloadingWorkerMetadata)
            assert merged.replica_write_hashes is not None
            with caplog.at_level(logging.INFO):
                _log_replica_write_differences(merged.replica_write_hashes)
            if step == 1:
                assert not any("Host KV" in r.message for r in caplog.records)
        logs = [r for r in caplog.records if "step=2 ranks=0/1" in r.message]
        [record] = logs
        assert record.levelno == (logging.INFO if private else logging.WARNING)
        assert record.message.endswith(f"step=2 ranks=0/1 page=3 layer={name} rows=1")
    finally:
        for store in stores:
            store.close()


def test_lane_view_writes_share_the_store_hashes():
    shape = HostHistoryShape(
        num_blocks=4,
        kernel_blocks_per_block=2,
        kernel_block_tokens=8,
        num_layers=1,
        kv_heads=1,
        head_dim=16,
        dtype=torch.int8,
        hot_slots=64,
        max_requests=2,
        selection_width=4,
        max_write_rows=3,
        row_groups=2,
        layout_cache_dtype=INT8.name,
        staged_writethrough=True,
    )
    names = ["model.qsa"]
    store = HostHistoryStore(shape, names, device="cpu")
    try:
        debug = store.replica_debug = ReplicaWriteDebug(shape, names, store.device, 3)
        view = HostHistoryRunnerView(store)
        assert view.replica_debug is debug
        store.bind_pages([(1, 3)])
        source = torch.arange(48, dtype=torch.float32).view(3, 1, 16) / 32
        key, ks = INT8.encode(source)
        value, vs = INT8.encode(source.flip(-1))

        def write(runner, slots):
            runner.layers[0].write_encoded(
                key, value, torch.tensor(slots), key_scale=ks, value_scale=vs
            )

        debug.begin_step()
        write(view, [27, 28, 29])
        assert debug.finish_step().keys() == {
            ("model.qsa", 3, row) for row in (11, 12, 13)
        }
        # A lane chunk beside a full main step: rows past the per-step
        # capacity are dropped, not written past the records.
        debug.begin_step()
        write(store, [17, 25, 26])
        write(view, [27, 28, 29])
        assert int(debug.counts[0]) == 6
        assert debug.finish_step().keys() == {
            ("model.qsa", 3, row) for row in (1, 9, 10)
        }
    finally:
        store.close()
