# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native small-batch dense projection arithmetic; no runtime admission."""

import pytest
import torch
import torch.nn.functional as F

from vllm import _custom_ops as _ops  # noqa: F401


@pytest.fixture(autouse=True)
def full_precision_sm70():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("SM70 required")
    backend = torch.backends.cuda.matmul
    names = (
        "allow_fp16_reduced_precision_reduction",
        "allow_bf16_reduced_precision_reduction",
        "allow_fp16_accumulation",
    )
    previous = [getattr(backend, name) for name in names]
    for name in names:
        setattr(backend, name, False)
    yield
    for name, value in zip(names, previous):
        setattr(backend, name, value)


@pytest.mark.parametrize("n,k", ((512, 2560), (2560, 1536)))
@pytest.mark.parametrize("m", (2, 3, 4, 7, 8, 9, 12, 15, 16))
def test_dense_batch_graph_bits_and_canaries(m, n, k):
    torch.manual_seed(20927)
    weight = torch.randn(n, k, dtype=torch.float16, device="cuda") * 0.02
    x = torch.randn(m, k, dtype=torch.float16, device="cuda")
    storage = torch.full((m * n + 16,), 17, dtype=torch.float16, device="cuda")
    actual = storage[8:-8].view(m, n)
    op = torch.ops._C.qwen38_dense_batch_sm70_out
    op(actual, x, weight)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op(actual, x, weight)
    for scale in (0, 0.001, 0.03, 0.1, 1, 3):
        x.normal_(0, scale)
        actual.fill_(float("nan"))
        graph.replay()
        expected = F.linear(x, weight)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        assert torch.all(storage[:8] == 17) and torch.all(storage[-8:] == 17)


@pytest.mark.parametrize("n,k", ((256, 2048), (2048, 1024)))
@pytest.mark.parametrize("m", (2, 4, 8, 12, 16, 17, 24, 32, 40, 41, 48, 64))
def test_qwen4_dense_batch_matches_linear(m, n, k):
    # Qwen4-35B-A3B router [256, 2048] and GDN output projection [2048, 1024].
    # cuBLAS's split-K order is not the kernel's four K partitions, so compare
    # within FP16 tolerance.
    torch.manual_seed(20929)
    weight = torch.randn(n, k, dtype=torch.float16, device="cuda") * 0.02
    x = torch.randn(m, k, dtype=torch.float16, device="cuda")
    actual = torch.empty(m, n, dtype=torch.float16, device="cuda")
    torch.ops._C.qwen38_dense_batch_sm70_out(actual, x, weight)
    torch.testing.assert_close(actual, F.linear(x, weight), rtol=2e-3, atol=2e-3)


def _graph_rows_match_chunks(op, outputs, inputs, chunk):
    # One launch over all rows; every row must equal the same row computed
    # by the M <= chunk instance, and the graph replay must track new inputs.
    rows = inputs[0].shape[0]
    graph = torch.cuda.CUDAGraph()
    op(*outputs, *inputs)
    torch.accelerator.synchronize()
    with torch.cuda.graph(graph):
        op(*outputs, *inputs)
    for scale in (0.1, 1):
        inputs[0].normal_(0, scale)
        for out in outputs:
            out.fill_(float("nan"))
        graph.replay()
        for start in range(0, rows, chunk):
            # The output projection starts at M2; overlap a trailing row.
            stop, start = min(start + chunk, rows), min(start, rows - 2)
            parts = [torch.empty_like(out[start:stop]) for out in outputs]
            op(*parts, inputs[0][start:stop], *inputs[1:])
            for out, part in zip(outputs, parts):
                assert torch.equal(
                    out[start:stop].view(torch.int16), part.view(torch.int16)
                )


@pytest.mark.parametrize("m", (2, 8, 16, 17, 24, 32, 33, 40, 41, 48, 49, 64))
def test_qwen4_output_projection_rows_match_linear(m):
    torch.manual_seed(20931)
    x = torch.randn(m, 1024, dtype=torch.float16, device="cuda")
    weight = torch.randn(2048, 1024, dtype=torch.float16, device="cuda") * 0.02
    storage = torch.full((m * 2048 + 16,), 17, dtype=torch.float16, device="cuda")
    actual = storage[8:-8].view(m, 2048)
    op = torch.ops._C.qwen4_dense_batch_out_sm70_out
    op(actual, x, weight)
    torch.testing.assert_close(actual, F.linear(x, weight), rtol=2e-3, atol=2e-3)
    if m > 8:
        _graph_rows_match_chunks(op, (actual,), (x, weight), 8)
    assert torch.all(storage[:8] == 17) and torch.all(storage[-8:] == 17)


@pytest.mark.parametrize("m", (1, 8, 9, 16, 17, 24, 32, 40, 48, 64))
def test_qwen4_router_shared_up_rows_match_reference(m):
    from vllm.models.qwen4_exp.nvidia.sm70_fp16_gemv import _pack_shared_up_weight

    torch.manual_seed(20932)
    x = torch.randn(m, 2048, dtype=torch.float16, device="cuda")
    router_w = torch.randn(256, 2048, dtype=torch.float16, device="cuda") * 0.02
    up_w = torch.randn(256, 2048, dtype=torch.float16, device="cuda") * 0.02
    packed = _pack_shared_up_weight(up_w).contiguous()
    router = torch.empty(m, 256, dtype=torch.float16, device="cuda")
    shared = torch.empty(m, 128, dtype=torch.float16, device="cuda")
    op = torch.ops._C.qwen38_router_shared_up_batch_fp32_sm70_out
    op(router, shared, x, router_w, packed)
    gate, up = F.linear(x, up_w).chunk(2, dim=-1)
    torch.testing.assert_close(router, F.linear(x, router_w), rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(shared, F.silu(gate) * up, rtol=2e-3, atol=2e-3)
    if m > 8:
        _graph_rows_match_chunks(op, (router, shared), (x, router_w, packed), 8)


_FLASH_NEXT_WIDE_ROWS = (16, 17, 24, 32, 33, 40, 41, 48, 64)


@pytest.mark.parametrize("n,k", ((512, 2560), (2560, 1536)))
@pytest.mark.parametrize("m", _FLASH_NEXT_WIDE_ROWS)
def test_flash_next_dense_batch_wide_rows_match_linear(m, n, k):
    # Flash-Next router [512, 2560] and output projection [2560, 1536]: one
    # launch over 17..64 rows; each row equals the M <= 8 instances.
    torch.manual_seed(20933)
    x = torch.randn(m, k, dtype=torch.float16, device="cuda")
    weight = torch.randn(n, k, dtype=torch.float16, device="cuda") * 0.02
    storage = torch.full((m * n + 16,), 17, dtype=torch.float16, device="cuda")
    actual = storage[8:-8].view(m, n)
    op = torch.ops._C.qwen38_dense_batch_sm70_out
    op(actual, x, weight)
    torch.testing.assert_close(actual, F.linear(x, weight), rtol=2e-3, atol=2e-3)
    _graph_rows_match_chunks(op, (actual,), (x, weight), 8)
    assert torch.all(storage[:8] == 17) and torch.all(storage[-8:] == 17)


@pytest.mark.parametrize("m", (1, 8, 9, 16, 17, 24, 32, 40, 41, 48, 64))
def test_flash_next_router_shared_up_rows_match_reference(m):
    from vllm.models.qwen4_exp.nvidia.sm70_fp16_gemv import _pack_shared_up_weight

    torch.manual_seed(20934)
    x = torch.randn(m, 2560, dtype=torch.float16, device="cuda")
    router_w = torch.randn(512, 2560, dtype=torch.float16, device="cuda") * 0.02
    up_w = torch.randn(320, 2560, dtype=torch.float16, device="cuda") * 0.02
    packed = _pack_shared_up_weight(up_w).contiguous()
    router = torch.empty(m, 512, dtype=torch.float16, device="cuda")
    shared = torch.empty(m, 160, dtype=torch.float16, device="cuda")
    op = torch.ops._C.qwen38_router_shared_up_batch_fp32_sm70_out
    op(router, shared, x, router_w, packed)
    gate, up = F.linear(x, up_w).chunk(2, dim=-1)
    torch.testing.assert_close(router, F.linear(x, router_w), rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(shared, F.silu(gate) * up, rtol=2e-3, atol=2e-3)
    if m > 8:
        _graph_rows_match_chunks(op, (router, shared), (x, router_w, packed), 8)


@pytest.mark.parametrize("m", (4, 17, 24, 32, 48, 64))
def test_qwen4_qsa_shared_memory_output_matches_linear(m, monkeypatch):
    from vllm.models.qwen4_exp.nvidia import sm70_fp16_gemv as gemv

    monkeypatch.setenv("VLLM_SM70_QWEN38_BATCH_FASTPATH", "1")
    torch.manual_seed(20930)
    x = torch.randn(m, 1024, dtype=torch.float16, device="cuda")
    weight = torch.randn(2048, 1024, dtype=torch.float16, device="cuda") * 0.02
    actual = gemv._qwen38_sm70_fp16_gemv(
        x, weight, gemv._QSA_OUT_SUFFIX, dense_batch=True
    )
    torch.testing.assert_close(actual, F.linear(x, weight), rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize(
    "m,n,k",
    (
        (1, 512, 2560),
        (65, 512, 2560),
        (2, 640, 2560),
        (65, 2560, 1536),
        (65, 256, 2048),
    ),
)
def test_dense_batch_unsupported_geometry(m, n, k):
    x = torch.empty(m, k, dtype=torch.float16, device="cuda")
    w = torch.empty(n, k, dtype=torch.float16, device="cuda")
    out = torch.empty(m, n, dtype=torch.float16, device="cuda")
    with pytest.raises(RuntimeError):
        torch.ops._C.qwen38_dense_batch_sm70_out(out, x, w)


def test_dense_batch_unaligned_input_rejected():
    x = torch.empty(2 * 2560 + 1, dtype=torch.float16, device="cuda")[1:].view(2, 2560)
    w = torch.empty(512, 2560, dtype=torch.float16, device="cuda")
    out = torch.empty(2, 512, dtype=torch.float16, device="cuda")
    with pytest.raises(RuntimeError, match="aligned contiguous FP16"):
        torch.ops._C.qwen38_dense_batch_sm70_out(out, x, w)


@pytest.mark.parametrize("m", (1, 2, 4, 5, 8, 10, 12, 16, 17, 32, 64))
@pytest.mark.parametrize(
    "role,n,k,skipped",
    (
        # M5/M10 of the router keep the packed kernel (or cuBLAS).
        ("mlp.gate", 512, 2560, (5, 10)),
        ("linear_attn.out_proj", 2560, 1536, ()),
        ("self_attn.o_proj", 2560, 1536, ()),
    ),
)
def test_dense_runtime_route_and_fallback_bits(m, role, n, k, skipped, monkeypatch):
    import vllm.envs as envs
    from vllm.models.qwen4_exp.nvidia import sm70_fp16_gemv as gemv

    envs.disable_envs_cache()
    monkeypatch.setenv("VLLM_SM70_QWEN38_BATCH_FASTPATH", "1")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    torch.manual_seed(20928)
    x = torch.randn(m, k, device="cuda", dtype=torch.float16)
    w = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.02
    role = "model.layers.0." + role
    reference = gemv._qwen38_sm70_fp16_gemv(x, w, role, dense_batch=False)
    original = torch.ops._C.qwen38_dense_batch_sm70_out
    calls = []

    def tracked(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(torch.ops._C, "qwen38_dense_batch_sm70_out", tracked)
    actual = torch.ops.vllm.qwen38_sm70_fp16_gemv(x, w, role, dense_batch=True)
    assert len(calls) == int(m >= 2 and m not in skipped)
    if m <= 16:
        assert torch.equal(actual.view(torch.int16), reference.view(torch.int16))
    else:
        # Wider cuBLAS products may change their split-K order.
        torch.testing.assert_close(actual, reference, rtol=2e-3, atol=2e-3)
    envs.disable_envs_cache()
