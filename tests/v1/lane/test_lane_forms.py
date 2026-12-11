# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill lane beside the GDN native verifier, GDN deferred commit, DFlash
drafts, the SM70 dequant workspaces and CPU KV offload."""

from types import SimpleNamespace

import pytest
import torch

from vllm.distributed import parallel_state as ps
from vllm.v1.lane import scope as ls
from vllm.v1.lane.runtime import LaneRuntime
from vllm.v1.worker.workspace import WorkspaceManager


@pytest.fixture
def should_do_global_cleanup_after_test() -> bool:
    return False  # CPU-only tests


@pytest.fixture(autouse=True)
def tp_groups():
    class FakeGroup:
        unique_name = "tp:0"

    prev = ps._TP, ps._TP_LANE
    ps._TP, ps._TP_LANE = FakeGroup(), FakeGroup()
    yield
    ps._TP, ps._TP_LANE = prev


@pytest.fixture
def lane():
    rt = LaneRuntime(
        ls.RunnerScope(name="test_lane"),
        workspace_manager=WorkspaceManager(torch.device("cpu")),
    )
    yield rt
    rt.shutdown()


# -- GDN native verify: the fused-norm side channel ---------------------------


class _NormLayer:
    _sm70_direct_verify_norm = False
    _sm70_fused_norm_z: torch.Tensor | None = None
    _sm70_norm_fused_done = False

    def __init__(self):
        self.normed: list[torch.Tensor] = []

    def _gated_norm(self, rows, z, num_tokens, layer_name):
        self.normed.append(z)
        return rows


def test_fused_norm_z_is_per_runner(monkeypatch, lane):
    gdn = pytest.importorskip(
        "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"
    )
    layer = _NormLayer()
    main_z, lane_z = torch.full((2, 4), 1.0), torch.full((2, 4), 2.0)
    seen = []

    def run(z):
        x = torch.zeros(2, 4)
        gdn.qwen_gdn_attention_core_fused_norm(x, x, x, z, x.clone(), x, x, "gdn")

    def core(self, **kwargs):
        z = ls.scoped_get(self, "_sm70_fused_norm_z")
        seen.append((ls.in_lane(), z))
        if not ls.in_lane():
            # The lane prefills a chunk while the main path verifies.
            lane.call(run, lane_z)
            assert ls.scoped_get(self, "_sm70_fused_norm_z") is z
            # The native verifier applied the norm in its epilogue.
            ls.scoped_set(self, "_sm70_norm_fused_done", True)

    monkeypatch.setattr(gdn, "_qwen_gdn_run_recurrent_core", core)
    monkeypatch.setattr(
        gdn,
        "get_forward_context",
        lambda: SimpleNamespace(no_compile_layers={"gdn": layer}, attn_metadata=None),
    )
    run(main_z)
    assert [(in_lane, z is (lane_z if in_lane else main_z)) for in_lane, z in seen] == [
        (False, True),
        (True, True),
    ]
    # Only the lane's prefill takes the norm here, with its own gate input.
    assert len(layer.normed) == 1 and torch.equal(layer.normed[0], lane_z)
    assert layer._sm70_fused_norm_z is None and not layer._sm70_norm_fused_done


# -- GDN deferred commit: the replay-state binding ----------------------------


def _replay(value: float):
    return SimpleNamespace(
        spec_ckpt_slot=[torch.full((4,), value)],
        plain_replay=torch.full((4,), value),
        plain_map=torch.full((4,), value),
    )


def test_deferred_replay_binding_is_per_runner(lane):
    gdn = pytest.importorskip(
        "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"
    )
    layer = object.__new__(gdn.QwenGatedDeltaNetAttention)
    torch.nn.Module.__init__(layer)
    commits = []
    layer.commit_deferred_replay = lambda state, indices, replay, rmap: commits.append(
        (ls.in_lane(), float(replay[0]))
    )
    main_replay, lane_replay = _replay(1.0), _replay(2.0)
    layer.bind_deferred_replay(main_replay, 0)

    def lane_step():
        # The lane's model state binds its own replay state, then prefills.
        layer.bind_deferred_replay(lane_replay, 0)
        layer._flush_plain_deferred_replay(torch.zeros(1), torch.zeros(2))

    lane.call(lane_step)
    assert layer._native_spec_replay is main_replay
    assert layer._native_checkpoint_slots is main_replay.spec_ckpt_slot[0]
    layer._flush_plain_deferred_replay(torch.zeros(1), torch.zeros(2))
    assert commits == [(True, 2.0), (False, 1.0)]


# -- DFlash -------------------------------------------------------------------


def _dflash_speculator():
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

    spec = object.__new__(DFlashSpeculator)
    spec.num_query_per_req = 8
    spec.max_model_len = 4096
    spec.hidden_states = torch.zeros(16, 4)
    spec.context_positions = torch.zeros(16, dtype=torch.long)
    spec.draft_tokens = torch.zeros(2, 7, dtype=torch.long)
    return spec


@pytest.mark.parametrize("num_speculative_tokens", [0, None])
def test_dflash_profile_context_only_proposal(num_speculative_tokens):
    """The lane's profile warm-up projects context K/V but drafts nothing; the
    main runner's profile run still drafts."""
    spec = _dflash_speculator()
    calls = []
    spec.model = SimpleNamespace(
        precompute_and_store_context_kv=lambda h, p: calls.append("context")
    )
    spec._generate_draft = lambda *args, **kwargs: calls.append("query")
    batch = SimpleNamespace(
        num_reqs=1, num_tokens=4, seq_lens_cpu_upper_bound=torch.tensor([4])
    )
    one = torch.ones(1, dtype=torch.int32)
    spec.propose(
        batch,
        None,
        None,
        torch.ones(4, 4),
        None,
        one,
        one,
        one,
        one,
        one,
        one,
        dummy_run=True,
        skip_attn_for_dummy_run=True,
        num_speculative_tokens=num_speculative_tokens,
    )
    expected = ["context"] if num_speculative_tokens == 0 else ["context", "query"]
    assert calls == expected


def test_lane_adopts_the_shared_dflash_draft(monkeypatch):
    from vllm.v1.lane import prefill
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

    def no_load(self, target_model):
        raise AssertionError("the lane must not load a second draft model")

    monkeypatch.setattr(DFlashSpeculator, "load_model", no_load)
    monkeypatch.setattr(prefill, "init_model_state", lambda *args: SimpleNamespace())
    main_spec = _dflash_speculator()
    main_spec.model = object()
    main_spec.draft_attn_layer_names = {"draft.layers.0.self_attn.attn"}
    runner = object.__new__(prefill.PrefillLaneRunner)
    runner.main = SimpleNamespace(
        model=object(),
        speculator=main_spec,
        _ple_offload_connector=None,
        _hc_sp_enabled=False,
    )
    runner.speculator = _dflash_speculator()
    runner.vllm_config = runner.encoder_cache = None
    runner.device = torch.device("cpu")
    runner.load_model()
    assert runner.speculator.model is main_spec.model
    assert runner.speculator.draft_attn_layer_names is main_spec.draft_attn_layer_names


# -- SM70 dequant workspaces ----------------------------------------------------

_LAYER = "model.layers.0.mlp.down_proj"


@pytest.mark.parametrize(
    "op, native, num_outputs",
    [
        ("_sm70_fp8_qpn8_dispatch", "fp8_qpn8_dispatch_sm70_out", 1),
        ("_sm70_fp8_prefill_dispatch", "fp8_gemm_sm70_prefill_dispatch_out", 1),
        ("_sm70_nvfp4_qpn4_dispatch", "nvfp4_qpn4_dispatch_sm70_out", 1),
        ("_sm70_fp8_qpn8_dispatch_ba_split", "fp8_qpn8_dispatch_ba_split_sm70_out", 6),
    ],
)
def test_lane_dequantizes_into_its_own_workspace(
    monkeypatch, lane, op, native, num_outputs
):
    from vllm.model_executor.kernels.linear.scaled_mm import sm70_fp8 as fp8
    from vllm.model_executor.layers.quantization.utils import (
        sm70_layer_workspaces as ws,
    )

    fp8.clear_sm70_fp8_workspaces()
    workspace = torch.zeros(32)
    fp8._bind_sm70_fp8_prefill_workspace(SimpleNamespace(prefix=_LAYER), workspace)
    pointers = []
    monkeypatch.setattr(
        fp8.sm70_ops,
        native,
        lambda *args: pointers.append((ls.in_lane(), args[num_outputs])),
    )
    impl = getattr(ws, op)
    # The outputs, the layer name, then the kernel's other arguments.
    num_args = impl.__code__.co_argcount
    args = [torch.empty(1)] * num_outputs + [_LAYER]
    args += [None] * (num_args - len(args))
    try:
        impl(*args)
        lane.call(impl, *args)
        lane.call(impl, *args)
    finally:
        fp8.clear_sm70_fp8_workspaces()
    (main, main_ptr), (in_lane, lane_ptr), (_, again) = pointers
    assert not main and in_lane
    assert main_ptr == workspace.data_ptr()
    # The lane's copy, made once (before the scope is frozen) and reused.
    assert lane_ptr != main_ptr and again == lane_ptr
    assert lane.scope.reserved_bytes() == workspace.numel() * workspace.element_size()


def test_lane_channel_fp8_uses_its_own_workspace(monkeypatch, lane):
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
        compressed_tensors_w8a16_fp8 as ct,
    )

    workspace = torch.zeros(32)
    monkeypatch.setattr(
        ct, "_get_sm70_fp8_prefill_exact_dense_workspace", lambda codes: workspace
    )
    pointers = []
    monkeypatch.setattr(
        ct.sm70_ops,
        "fp8_qpn8_dispatch_sm70_out",
        lambda *args: pointers.append((ls.in_lane(), args[1])),
    )
    args = [torch.empty(1)] * 4 + [16, 2, False, False]
    ct._sm70_ct_fp8_qpn8_dispatch(*args)
    lane.call(ct._sm70_ct_fp8_qpn8_dispatch, *args)
    lane.call(ct._sm70_ct_fp8_qpn8_dispatch, *args)
    (main, main_ptr), (in_lane, lane_ptr), (_, again) = pointers
    assert not main and in_lane
    assert main_ptr == workspace.data_ptr()
    assert lane_ptr != main_ptr and again == lane_ptr
    assert lane.scope.reserved_bytes() == workspace.numel() * workspace.element_size()


# -- Skinny NVFP4 MoE QPN prefill workspace ------------------------------------


@pytest.mark.parametrize("w13_rows, pf_prefill", [(512, False), (256, True)])
def test_lane_reserves_its_own_skinny_prefill_workspace(
    monkeypatch, lane, w13_rows, pf_prefill
):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts import skinny_sm70_moe as sk
    from vllm.models.qwen4_exp.nvidia import model as qwen4

    monkeypatch.setattr(sk.current_platform, "is_device_capability", lambda c: True)
    monkeypatch.setattr(sk, "_SKINNY_PREFILL_WS", {})
    experts = object.__new__(sk.Nvfp4SkinnySm70Experts)
    experts.quant_config = SimpleNamespace(gemm1_clamp_limit=None)
    experts._sm70_skinny_pf_prefill = pf_prefill
    w13 = torch.empty(256, w13_rows, 1, dtype=torch.uint8)
    layer = object.__new__(qwen4.FusedMoE)
    torch.nn.Module.__init__(layer)
    layer.quant_method = SimpleNamespace(
        moe_kernel=SimpleNamespace(fused_experts=experts)
    )
    layer.moe_config = SimpleNamespace(hidden_dim=2048, experts_per_token=8)
    layer.w13_weight = w13
    layer.activation = MoEActivation.SILU
    model = torch.nn.Sequential(layer)
    reserve = ls.lane_reserve(object.__new__(qwen4.Qwen4ExpForCausalLM))
    inter = w13_rows // 2
    chunk = 6144  # the lane's full-GPU chunk limit

    # Before memory profiling: the lane's reserve callback makes its copy.
    lane.call(reserve, model, chunk)
    assert lane.scope.reserved_bytes() > chunk * 8 * inter * 2
    lane.scope.freeze()

    def workspace(tokens):
        ws = sk._get_skinny_prefill_ws(w13.device, tokens * 8, 256, inter)
        return {key: buf.data_ptr() for key, buf in ws.items()}

    main = workspace(4096)
    in_lane = lane.call(workspace, chunk)
    # A frozen lane does not allocate: its chunks fit what it reserved.
    assert lane.call(workspace, chunk) == in_lane
    assert set(main) == set(in_lane)
    assert all(main[key] != in_lane[key] for key in main)
    # The main runner's workspace is still the per-device one.
    assert workspace(4096) == main


def test_skinny_prefill_reserve_skips_unused_layers(monkeypatch, lane):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts import skinny_sm70_moe as sk

    monkeypatch.setattr(sk.current_platform, "is_device_capability", lambda c: True)
    experts = object.__new__(sk.Nvfp4SkinnySm70Experts)
    experts.quant_config = SimpleNamespace(gemm1_clamp_limit=None)
    # TP4 runs the M64 kernel unless the QPN prefill is enabled.
    experts._sm70_skinny_pf_prefill = False
    w13 = torch.empty(256, 256, 1, dtype=torch.uint8)
    lane.call(
        experts.reserve_lane_prefill_workspace,
        2048,
        w13,
        8,
        MoEActivation.SILU,
        6144,
    )
    assert lane.scope.reserved_bytes() == 0


# -- GPU KV with CPU KV offload (OffloadingConnector) ---------------------------


def test_offload_stores_lane_blocks_after_promotion():
    from tests.v1.kv_connector.unit.offloading_connector.utils import (
        RequestRunner,
        generate_store_output,
    )
    from vllm.config import PrefillLaneConfig
    from vllm.v1.core.sched.lane import PrefillLaneScheduler
    from vllm.v1.lane.jobs import LaneReport
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import RequestStatus

    runner = RequestRunner(block_size=16, num_gpu_blocks=200, async_scheduling=False)
    s = runner.scheduler
    config = PrefillLaneConfig(enabled=True, min_prompt_tokens=300)
    config.resolve({})
    s.vllm_config.prefill_lane_config = config
    s.lane = PrefillLaneScheduler(
        s.vllm_config, mamba_align=False, mamba_state_block_size=16, use_eagle=False
    )
    # GPU KV with the OffloadingConnector runs the lane.
    assert s.lane.unsupported_reason is None
    stored = []

    def prepare_store(keys, req_context):
        stored.append(list(keys))
        return generate_store_output(keys)

    runner.manager.prepare_store.side_effect = prepare_store

    def step(report=None):
        out = s.schedule()
        ids = list(out.num_scheduled_tokens)
        s.update_from_output(
            out,
            ModelRunnerOutput(
                req_ids=ids,
                req_id_to_index={rid: i for i, rid in enumerate(ids)},
                sampled_token_ids=[[7] for _ in ids],
                lane_report=report,
            ),
        )
        return out

    prompt = 1000
    runner.new_request([5] * prompt)
    (request,) = s.requests.values()
    out = step()
    (job,) = out.lane_jobs
    assert request.status == RequestStatus.WAITING_FOR_LANE
    # Nothing is stored while the lane computes the blocks.
    assert not out.kv_connector_metadata.store_jobs and not stored
    step(LaneReport(finished={job.job_id}))
    out = step()
    # Back on the main path from the job's end: the step stores every full
    # block, the lane's included, from the request's own GPU blocks.
    assert out.scheduled_new_reqs[0].req_id == request.request_id
    assert out.num_scheduled_tokens[request.request_id] == prompt - job.end
    full_blocks = prompt // 16
    req_status = runner.connector_scheduler._req_status[request.request_id]
    assert stored == [req_status.group_states[0].offload_keys[:full_blocks]]
    (store,) = out.kv_connector_metadata.store_jobs.values()
    gpu_blocks = runner._gpu_spec(store.transfer_spec).block_ids.tolist()
    assert gpu_blocks == list(job.new_req.block_ids[0][:full_blocks])
