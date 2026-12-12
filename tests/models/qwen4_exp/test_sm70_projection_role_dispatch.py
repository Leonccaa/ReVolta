# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch

from vllm.compilation.sm70_decode_graph import sm70_decode_graph_compilation
from vllm.models.qwen4_exp.nvidia import sm70_fp16_gemv as gemv


@pytest.mark.parametrize(
    "role,policy",
    [("layers.0.linear_attn.out_proj", 1), ("layers.3.self_attn.o_proj", 0), ("", 0)],
)
def test_same_shape_roles_reach_kernel(monkeypatch, role, policy):
    launches = []

    class Kernel:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: launches.append((grid, kwargs))

    monkeypatch.setattr(gemv, "_runtime_ok", lambda *args: True)
    monkeypatch.setattr(gemv, "_qwen38_fp16_row_gemv_kernel", Kernel())
    x = torch.empty(1, 1536, dtype=torch.float16, device="meta")
    w = torch.empty(2560, 1536, dtype=torch.float16, device="meta")
    out = gemv._qwen38_sm70_fp16_gemv(x, w, role)
    assert out.shape == (1, 2560)
    assert launches == [
        ((2560,), {"K": 1536, "BLOCK_K": 512, "LOAD_POLICY": policy, "num_warps": 4})
    ]


def test_linear_method_forwards_role(monkeypatch):
    seen = []

    def record_role(x, weight, role, packed_router, dense_batch):
        assert packed_router is None and dense_batch is False
        seen.append(role)
        return x

    monkeypatch.setattr(gemv, "use_sm70_decode_graph_semantics", lambda: True)
    monkeypatch.setattr(
        torch.ops.vllm,
        "qwen38_sm70_fp16_gemv",
        record_role,
    )
    x = torch.empty(1, 1536, device="meta")
    layer = SimpleNamespace(weight=x, prefix="layers.0.linear_attn.out_proj")
    gemv.Qwen38SM70FP16LinearMethod().apply(layer, x)
    assert seen == [layer.prefix]


@pytest.mark.parametrize("role", ["other.proj", "layers.0.linear_attn.out_proj"])
def test_unsupported_input_keeps_linear_fallback(role):
    x = torch.arange(6, dtype=torch.float32).view(2, 3)
    w = torch.arange(12, dtype=torch.float32).view(4, 3)
    assert torch.equal(gemv._qwen38_sm70_fp16_gemv(x, w, role), x @ w.T)


def test_role_is_preserved_through_fake_export():
    class Projection(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.empty(2560, 1536, dtype=torch.float16, device="meta")
            )

        def forward(self, x):
            return torch.ops.vllm.qwen38_sm70_fp16_gemv(
                x, self.weight, "layers.0.linear_attn.out_proj"
            )

    program = torch.export.export(
        Projection(), (torch.empty(1, 1536, dtype=torch.float16, device="meta"),)
    )
    calls = [
        node
        for node in program.graph.nodes
        if node.target == torch.ops.vllm.qwen38_sm70_fp16_gemv.default
    ]
    assert len(calls) == 1
    assert calls[0].args[2] == "layers.0.linear_attn.out_proj"


@pytest.mark.parametrize("shape", [(64, 1537), (768, 5120), (1024, 2560)])
def test_other_tp_shards_and_widths_have_a_row_kernel_plan(shape):
    assert gemv._plan_for("model.layers.0.mlp.gate", shape) is not None
    assert gemv._plan_for("unrelated.layer", shape) is None


def test_qwen4_unfused_gdn_input_uses_both_row_gemvs(monkeypatch):
    launches = []

    class Kernel:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: launches.append((grid, kwargs))

    monkeypatch.setattr(gemv, "_runtime_ok", lambda *args: True)
    monkeypatch.setattr(gemv, "_qwen38_fp16_row_gemv_kernel", Kernel())
    x = torch.empty(1, 2048, dtype=torch.float16, device="meta")
    for role, n in (("in_proj_qkvz", 3072), ("in_proj_ba", 16)):
        w = x.new_empty((n, 2048))
        out = gemv._qwen38_sm70_fp16_gemv(x, w, f"layers.0.linear_attn.{role}")
        assert out.shape == (1, n)
    plan = {"K": 2048, "BLOCK_K": 512, "LOAD_POLICY": 0, "num_warps": 4}
    assert launches == [((3072,), plan), ((16,), plan)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_generic_row_plan_masks_tails_and_replays_changing_inputs():
    if torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("requires SM70")
    torch.manual_seed(511)
    x = torch.randn(1, 1537, dtype=torch.float16, device="cuda")
    weight = torch.randn(65, 1537, dtype=torch.float16, device="cuda")
    role = "model.layers.0.mlp.gate"
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            gemv._qwen38_sm70_fp16_gemv(x, weight, role)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = gemv._qwen38_sm70_fp16_gemv(x, weight, role)
    for _ in range(8):
        x.normal_()
        graph.replay()
        reference = (x.float() @ weight.float().T).half()
        torch.testing.assert_close(output, reference, atol=2e-3, rtol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_role_policy_preserves_values_in_changing_input_graph():
    if torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("requires SM70")
    torch.manual_seed(510)
    x = torch.randn(1, 1536, device="cuda", dtype=torch.float16)
    weight = torch.randn(2560, 1536, device="cuda", dtype=torch.float16)

    def project():
        return tuple(
            torch.ops.vllm.qwen38_sm70_fp16_gemv(x, weight, role)
            for role in (
                "",
                "layers.0.linear_attn.out_proj",
                "layers.3.self_attn.o_proj",
            )
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            project()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outputs = project()
    for _ in range(16):
        x.normal_()
        graph.replay()
        eager = project()
        for actual in (*outputs, *eager):
            assert torch.equal(actual, eager[0])


def test_qwen4_router_uses_dense_batch_rows():
    role = "model.layers.0.mlp.gate"
    assert gemv._dense_batch_rows(role, (256, 2048)) == tuple(range(2, 65))
    assert gemv._dense_batch_rows(role, (512, 2560)) == tuple(
        m for m in range(2, 65) if m not in (5, 10)
    )
    assert gemv._plan_for(role, (256, 2048)) == gemv._GemvPlan(512, 4, 0)
    shared = "model.layers.0.mlp.shared_expert.gate_up_proj"
    assert gemv._dense_batch_rows(shared, (256, 2048)) == ()


def test_qwen4_gdn_output_uses_dense_batch_rows():
    role = "model.layers.0.linear_attn.out_proj"
    assert gemv._dense_batch_rows(role, (2048, 1024)) == tuple(range(2, 65))
    assert gemv._dense_batch_rows(role, (2560, 1536)) == tuple(range(2, 65))
    assert gemv._dense_batch_rows("model.layers.3.self_attn.o_proj", (2560, 1536)) == (
        tuple(range(2, 65))
    )
    # QSA o_proj has the same TP4 shape but keeps its own admission.
    assert gemv._dense_batch_rows("model.layers.3.self_attn.o_proj", (2048, 1024)) == ()


@pytest.mark.parametrize(
    "shape,admitted",
    [((320, 2560), True), ((256, 2048), True), ((256, 2560), False)],
)
def test_shared_up_batch_admits_flash_next_and_qwen4(monkeypatch, shape, admitted):
    import vllm.envs as envs
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.models.qwen4_exp.nvidia import sm70_fp16_hc

    class Dense(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.empty(shape, device="meta"))
            self.prefix = "model.layers.0.mlp.shared_expert.gate_up_proj"
            self.quant_method = UnquantizedLinearMethod()

    monkeypatch.setattr(gemv, "LinearBase", Dense)
    monkeypatch.setattr(gemv.current_platform, "is_device_capability", lambda _: True)
    monkeypatch.setattr(gemv, "_exact_runtime_contract", lambda *args: True)
    monkeypatch.setattr(gemv, "_batch_runtime_contract", lambda *args: True)
    monkeypatch.setattr(sm70_fp16_hc, "_mtp_batch_runtime_contract", lambda *args: True)
    monkeypatch.setenv("VLLM_SM70_QWEN38_FP16_GEMV", "1")
    monkeypatch.setenv("VLLM_SM70_QWEN4_EXP_ONLINE_QPN8", "0")
    monkeypatch.setenv("VLLM_SM70_MTP_SHARED_BATCH", "1")
    envs.disable_envs_cache()
    config = SimpleNamespace(speculative_config=SimpleNamespace(method="mtp"))
    layer = Dense()
    gemv.enable_qwen38_sm70_fp16_gemv(layer, torch.float16, config)
    envs.disable_envs_cache()
    assert isinstance(layer.quant_method, gemv.Qwen38SM70FP16LinearMethod) == admitted
    assert getattr(layer, "_sm70_mtp_prepare_shared_batch", False) == admitted


QPN8_ROWS = [1, 40, 41, 64]


def _record_qpn8_ops(monkeypatch):
    calls = []
    monkeypatch.setattr(
        torch.ops,
        "_C",
        SimpleNamespace(
            qwen4_qpn8_split_k_out=lambda *args: calls.append("split"),
            fp8_qpn8_gemm_sm70_out=lambda *args: calls.append("out"),
            fp8_qpn8_dispatch_ba_split_sm70_out=lambda *args: calls.append("ba"),
        ),
        raising=False,
    )
    return calls


def _meta(*shape):
    return torch.empty(*shape, dtype=torch.float16, device="meta")


def _registry(role=None, split_k=False):
    entry = {0: (_meta(1), _meta(1), split_k)}  # meta data_ptr() is 0
    return {name: entry if name == role else {} for name in ("gdn", "qsa", "out")}


@pytest.mark.parametrize("rows", QPN8_ROWS)
@pytest.mark.parametrize("enabled", [False, True])
def test_qwen4_qpn8_out_proj_rows(monkeypatch, rows, enabled):
    calls = _record_qpn8_ops(monkeypatch)
    monkeypatch.setattr(gemv, "_QWEN4_QPN8", _registry("out" if enabled else None))
    with sm70_decode_graph_compilation():
        out = gemv._qwen38_sm70_fp16_gemv(
            _meta(rows, 1024), _meta(2048, 1024), "layers.0.linear_attn.out_proj"
        )
    assert out.shape == (rows, 2048)
    assert calls == (["out"] if enabled and rows <= 40 else [])


@pytest.mark.parametrize("rows", QPN8_ROWS)
@pytest.mark.parametrize("enabled", [False, True])
def test_qwen4_qpn8_qsa_input_rows(monkeypatch, rows, enabled):
    calls = _record_qpn8_ops(monkeypatch)
    monkeypatch.setattr(gemv, "_QWEN4_QPN8", _registry("qsa" if enabled else None))
    with sm70_decode_graph_compilation():
        qkv, index = gemv._qwen38_sm70_fp16_qsa_input(
            _meta(rows, 2048), _meta(2560, 2048), _meta(640, 2048), _meta(1), _meta(1)
        )
    assert qkv.shape == (rows, 2560) and index.shape == (rows, 640)
    assert calls == (["ba"] if enabled and rows <= 40 else [])


@pytest.mark.parametrize(
    "rows,enabled,tp",
    [(rows, enabled, 4) for rows in QPN8_ROWS for enabled in (False, True)]
    + [(5, True, 2), (41, True, 2)],
)
def test_qwen4_qpn8_gdn_input_rows(monkeypatch, rows, enabled, tp):
    calls = _record_qpn8_ops(monkeypatch)
    monkeypatch.setattr(gemv, "_QWEN4_QPN8", _registry("gdn" if enabled else None))
    monkeypatch.setattr(gemv, "_can_use_packed_gdn_input", lambda *args: True)
    monkeypatch.setattr(
        gemv,
        "ops",
        SimpleNamespace(
            qwen4_gdn_input_splitk4_sm70_out=lambda *args: calls.append("fp16")
        ),
    )
    with sm70_decode_graph_compilation():
        outs = gemv._qwen38_sm70_fp16_gdn_input(
            _meta(rows, 2048),
            _meta(12288 // tp, 2048),
            _meta(64 // tp, 2048),
            _meta(1),
            _meta(1),
        )
    assert [out.shape for out in outs] == [
        (rows, n // tp) for n in (8192, 4096, 32, 32)
    ]
    assert calls == (["ba"] if enabled and rows <= 40 else ["fp16"])


@pytest.mark.parametrize("rows", [32, *range(33, 41), 41, 64])
def test_qwen4_qpn8_split_k_rows(monkeypatch, rows):
    calls = _record_qpn8_ops(monkeypatch)
    registry = _registry()
    for role in ("gdn", "qsa"):
        registry[role] = _registry(role, split_k=True)[role]
    monkeypatch.setattr(gemv, "_QWEN4_QPN8", registry)
    monkeypatch.setattr(gemv, "_can_use_packed_gdn_input", lambda *args: True)
    monkeypatch.setattr(
        gemv,
        "ops",
        SimpleNamespace(
            qwen4_gdn_input_splitk4_sm70_out=lambda *args: calls.append("fp16")
        ),
    )
    with sm70_decode_graph_compilation():
        x = _meta(rows, 2048)
        gemv._qwen38_sm70_fp16_qsa_input(
            x, _meta(2560, 2048), _meta(640, 2048), _meta(1), _meta(1)
        )
        gemv._qwen38_sm70_fp16_gdn_input(
            x, _meta(3072, 2048), _meta(16, 2048), _meta(1), _meta(1)
        )
    if rows > 40:
        assert calls == ["fp16"]
    else:
        assert calls == ["split" if rows > 32 else "ba"] * 2


def test_qwen4_qpn8_split_k_hash():
    from vllm.config.kernel import KernelConfig

    base = KernelConfig(sm70_qwen4_qpn8_projections=True)
    assert not base.sm70_qwen4_qpn8_split_k
    enabled = KernelConfig(
        sm70_qwen4_qpn8_projections=True, sm70_qwen4_qpn8_split_k=True
    )
    assert base.compute_hash() != enabled.compute_hash()


def test_qwen4_qpn8_keeps_fp16_outside_the_decode_graph(monkeypatch):
    # Prefill and eager steps keep the FP16 projections, also when the dual
    # compile lane is turned off.
    monkeypatch.setenv("VLLM_SM70_QWEN38_DUAL_COMPILE", "0")
    calls = _record_qpn8_ops(monkeypatch)
    entry = {0: (_meta(1), _meta(1), True)}
    monkeypatch.setattr(gemv, "_QWEN4_QPN8", {"gdn": entry, "qsa": entry, "out": entry})
    monkeypatch.setattr(gemv, "_can_use_packed_gdn_input", lambda *args: True)
    monkeypatch.setattr(
        gemv,
        "ops",
        SimpleNamespace(
            qwen4_gdn_input_splitk4_sm70_out=lambda *args: calls.append("fp16")
        ),
    )
    gemv._qwen38_sm70_fp16_gemv(
        _meta(8, 1024), _meta(2048, 1024), "layers.0.linear_attn.out_proj"
    )
    gemv._qwen38_sm70_fp16_qsa_input(
        _meta(8, 2048), _meta(2560, 2048), _meta(640, 2048), _meta(1), _meta(1)
    )
    gemv._qwen38_sm70_fp16_gdn_input(
        _meta(8, 2048), _meta(3072, 2048), _meta(16, 2048), _meta(1), _meta(1)
    )
    assert calls == ["fp16"]


def test_qwen4_qpn8_prepare_is_off_by_default(monkeypatch):
    monkeypatch.setattr(gemv, "_QWEN4_QPN8", _registry())
    config = SimpleNamespace(
        kernel_config=SimpleNamespace(sm70_qwen4_qpn8_projections=False)
    )
    assert gemv.prepare_qwen4_sm70_qpn8_inputs(torch.nn.Module(), config) == 0
    assert _registry() == gemv._QWEN4_QPN8


def test_row_group_int8_quantization_round_trip(monkeypatch):
    from vllm.model_executor.layers.quantization import sm70_online_qpn8

    monkeypatch.setattr(
        sm70_online_qpn8,
        "sm70_ops",
        SimpleNamespace(fp8_qpn8_prepare_sm70=lambda q, s: (q, s)),
    )
    torch.manual_seed(0)
    weight = (torch.randn(64, 1024) * 0.02).half()
    q, scales = sm70_online_qpn8.prepare_row_group_int8_qpn8_weight(weight)
    assert q.dtype == torch.int8 and scales.shape == (64, 8)
    assert q.abs().max() <= 127
    step = scales.repeat_interleave(128, dim=1)
    restored = q.float() * step
    error = (restored - weight.float()).abs()
    assert torch.all(error <= step / 2 + 1e-6)
    sqnr = 10 * torch.log10(weight.float().pow(2).sum() / error.pow(2).sum())
    assert sqnr > 40


@pytest.mark.parametrize(
    "tp,nvlink,enabled,expected",
    [
        (4, True, True, True),
        (4, False, True, False),
        (2, True, True, False),
        (4, True, False, False),
    ],
)
def test_qwen4_qpn8_split_k_prepare(monkeypatch, tp, nvlink, enabled, expected):
    from vllm.model_executor.layers.quantization import sm70_online_qpn8

    monkeypatch.setattr(gemv.current_platform, "is_device_capability", lambda _: True)
    monkeypatch.setattr(gemv.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(gemv, "_QWEN4_QPN8", _registry())
    monkeypatch.setattr(
        sm70_online_qpn8,
        "prepare_row_group_int8_qpn8_weight",
        lambda _: (_meta(1), _meta(1)),
    )
    ca = SimpleNamespace(
        disabled=False, interconnect_mode="nvlink" if nvlink else "pex_p2p"
    )
    tp_group = SimpleNamespace(device_communicator=SimpleNamespace(ca_comm=ca))
    monkeypatch.setattr("vllm.distributed.get_tp_group", lambda: tp_group)
    layer = torch.nn.Module()
    layer.sm70_qwen38_fp16_fused_input = True
    layer.in_proj_qkvz = torch.nn.Module()
    layer.in_proj_qkvz.weight = SimpleNamespace(
        shape=(12288 // tp, 2048), is_cuda=True, dtype=torch.float16, data_ptr=lambda: 1
    )
    layer.in_proj_ba = SimpleNamespace(weight=_meta(64 // tp, 2048))
    config = SimpleNamespace(
        kernel_config=SimpleNamespace(
            sm70_qwen4_qpn8_projections=True,
            sm70_qwen4_qpn8_split_k=enabled,
            sm70_nvlink_hc_active=False,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp),
    )
    assert gemv.prepare_qwen4_sm70_qpn8_inputs(layer, config) == 1
    assert gemv._QWEN4_QPN8["gdn"][1][2] is expected
