# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native router semantics and changed-input graph replay."""

import pytest
import torch

native = pytest.importorskip("vllm._sm70_router_C")

from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (  # noqa: E402
    _sm70_qwen38_router_topk_kernel,
    vllm_topk_softmax,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
    reason="SM70 required",
)


def buffers(m):
    return [
        torch.empty((m, 10), device="cuda", dtype=t)
        for t in (torch.float32, torch.int32, torch.int32)
    ]


def test_e256_k8_four_row_plan_matches_padded_plan():
    def routed(logits):
        rows = logits.size(0)
        slots = rows * 8
        weights = logits.new_empty((rows, 8), dtype=torch.float32)
        perm = logits.new_empty((slots,), dtype=torch.int32)
        gids = torch.empty_like(perm)
        offsets = perm.new_empty((slots + 1,))
        torch.ops.vllm_sm70_router.select_and_plan_e256_k8(
            weights, perm, gids, offsets, logits
        )

        torch.testing.assert_close(
            perm.sort().values,
            torch.arange(slots, device=perm.device, dtype=perm.dtype),
        )
        sorted_ids = gids.repeat_interleave(offsets.diff(), output_size=slots)
        ids = torch.empty_like(perm).scatter_(0, perm.long(), sorted_ids)
        return weights, ids.view(rows, 8)

    gen = torch.Generator(device="cuda").manual_seed(89)
    logits = torch.randn(4, 256, device="cuda", dtype=torch.float16, generator=gen)
    weights, ids = routed(logits)
    ref_weights, ref_ids = routed(torch.cat((logits, logits[:1])))
    assert torch.equal(ids, ref_ids[:4])
    assert torch.equal(weights, ref_weights[:4])

    # Equal maxima from both halves must still rank by ascending expert id.
    logits[:, 120:132] = 8.0
    weights, ids = routed(logits)
    ref_weights, ref_ids = routed(torch.cat((logits, logits[:1])))
    assert torch.equal(ids, ref_ids[:4])
    assert torch.equal(weights, ref_weights[:4])


def control(logits, output):
    m = logits.size(0)
    if m > 16:
        vllm_topk_softmax(*output, logits, renormalize=True)
        return
    _sm70_qwen38_router_topk_kernel[(m,)](
        logits,
        *output,
        E=512,
        K=10,
        M=m,
        BLOCK_E=512,
        PACKED_HALF_KEY=m <= 16,
        SELECT_TOP16=m in (5, 10),
        num_warps=8,
    )


def oracle(logits, output):
    """Stable logit order and FP64 softmax, independent of the router kernel."""
    m = logits.size(0)
    invalid = (
        logits.isnan().any(1) | logits.isposinf().any(1) | logits.isneginf().all(1)
    )
    fallback = -torch.arange(512, device=logits.device, dtype=torch.float64)
    safe = torch.where(invalid[:, None], fallback, logits.double())
    ids = torch.argsort(safe, dim=1, descending=True, stable=True)[:, :10]
    weights = safe.gather(1, ids).softmax(1)
    weights[invalid] = 0
    source = torch.arange(10, device=logits.device)[None, :] * m
    source = source + torch.arange(m, device=logits.device)[:, None]
    for target, value in zip(output, (weights, ids, source)):
        target.copy_(value)


@pytest.mark.parametrize("m", [1, 5, 20])
@pytest.mark.parametrize("quantize", [False, True])
def test_native_router_changed_graph_inputs(m, quantize):
    if quantize and not hasattr(torch.ops._C, "gguf_quantize_q8_1_sm70_out"):
        pytest.skip("Q8_1 reference op is not on this branch")
    logits = torch.zeros(m, 512, device="cuda", dtype=torch.float16)
    x = torch.zeros(m, 2560, device="cuda", dtype=torch.float16)
    out, ref, dispatched = buffers(m), buffers(m), buffers(m)
    q8 = torch.empty(m, 80, 36, device="cuda", dtype=torch.uint8)
    ref_q8 = torch.empty_like(q8)

    def candidate():
        if quantize:
            torch.ops.vllm_sm70_router.select_quantize(*out, q8, logits, x)
        else:
            torch.ops.vllm_sm70_router.top10(*out, logits)

    candidate()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        candidate()
    for case in range(15):
        logits.normal_(0, (0.001, 0.1, 1.0, 30.0)[case % 4])
        x.normal_()
        if case == 0:
            logits.zero_()
            logits[:, ::2] = -0.0
            x.zero_()
        elif case == 1:
            logits.copy_((torch.arange(512, device="cuda") % 7).half())
        elif case == 2:
            logits[:, 0] = float("nan")
        elif case == 3:
            logits.fill_(-float("inf"))
        elif case == 4:
            logits[:, -1] = float("inf")
        elif case == 5:
            logits[:, ::2] = -float("inf")
        elif case == 6:
            logits.normal_(0, 5e-8)
            x.normal_(0, 5e-8)
        elif case == 7:
            logits.fill_(65504)
        elif case == 8:
            logits.fill_(-65504)
        oracle(logits, ref)
        # Generic M20 CUDA ranks rounded full-softmax scores. Subnormal
        # logits can collapse into ties there; retain exact raw-logit
        # ordering in the mathematical oracle instead of reproducing this.
        if not (m == 20 and case == 6):
            control(logits, dispatched)
            assert torch.equal(dispatched[1], ref[1]), (m, case)
            assert torch.equal(dispatched[2], ref[2]), (m, case)
            torch.testing.assert_close(dispatched[0], ref[0], atol=3e-7, rtol=0)
        if quantize:
            torch.ops._C.gguf_quantize_q8_1_sm70_out(ref_q8, x)
        for tensor in out:
            tensor.fill_(-777)
        graph.replay()
        assert torch.equal(out[1], ref[1]), (m, quantize, case)
        assert torch.equal(out[2], ref[2]), (m, quantize, case)
        torch.testing.assert_close(out[0], ref[0], atol=3e-7, rtol=0)
        if quantize:
            assert torch.equal(q8, ref_q8)


@pytest.mark.parametrize("failure", ["dtype", "shape", "rows", "stride", "output"])
def test_native_router_rejects_unsupported_storage(failure):
    logits = torch.zeros(5, 512, device="cuda", dtype=torch.float16)
    out = buffers(5)
    if failure == "dtype":
        logits = logits.float()
    elif failure == "shape":
        logits = logits[:, :256].contiguous()
    elif failure == "rows":
        logits = torch.zeros(21, 512, device="cuda", dtype=torch.float16)
    elif failure == "stride":
        logits = torch.zeros(5, 1024, device="cuda", dtype=torch.float16)[:, ::2]
    else:
        out[1] = out[1].long()
    with pytest.raises(RuntimeError):
        torch.ops.vllm_sm70_router.top10(*out, logits)


@pytest.mark.parametrize("m", [17, 18, 19, 20, 21, 24, 40, 48, 64])
def test_fused_topk_native_route_for_verifier_rows(m, monkeypatch):
    """VLLM_SM70_QWEN38_NATIVE_ROUTER_TOPK routes M17..64 natively."""
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
        fused_topk,
    )

    torch.manual_seed(m)
    logits = torch.randn(m, 512, device="cuda", dtype=torch.float16)
    hidden = torch.empty(m, 2560, device="cuda", dtype=torch.float16)
    monkeypatch.setenv("VLLM_SM70_QWEN38_NATIVE_ROUTER_TOPK", "0")
    generic = fused_topk(hidden, logits, 10, True)
    monkeypatch.setenv("VLLM_SM70_QWEN38_NATIVE_ROUTER_TOPK", "1")
    native = fused_topk(hidden, logits, 10, True)
    ref = buffers(m)
    oracle(logits, ref)
    assert torch.equal(native[1], ref[1])
    assert torch.equal(native[2], ref[2])
    torch.testing.assert_close(native[0], ref[0], atol=3e-7, rtol=0)
    # The generic op ranks rounded softmax scores; with random FP16 logits the
    # selected sets agree, and weights agree to FP32 rounding.
    assert torch.equal(native[1].sort(1).values, generic[1].sort(1).values)
    torch.testing.assert_close(
        native[0].gather(1, native[1].argsort(1)),
        generic[0].gather(1, generic[1].argsort(1)),
        atol=1e-6,
        rtol=0,
    )


def e256_k8_reference(logits):
    """Stable descending order (ties by ascending expert id) and FP32 softmax."""
    ids = torch.argsort(logits.float(), dim=1, descending=True, stable=True)[:, :8]
    return logits.float().gather(1, ids).softmax(1), ids.int()


def skinny_plan_ids(perm, gids, offsets):
    """Expert id of every original slot; the order inside a group is free."""
    slots = perm.numel()
    torch.testing.assert_close(
        perm.sort().values,
        torch.arange(slots, device=perm.device, dtype=perm.dtype),
    )
    sorted_ids = gids.repeat_interleave(offsets.diff(), output_size=slots)
    return torch.empty_like(perm).scatter_(0, perm.long(), sorted_ids)


@pytest.mark.parametrize("m", [9, 16, 17, 24, 32, 40, 41, 48, 64])
def test_e256_k8_batch_plan_matches_torch_and_graph(m):
    slots = m * 8
    gen = torch.Generator(device="cuda").manual_seed(m)
    logits = torch.empty(m, 256, device="cuda", dtype=torch.float16)
    weights = logits.new_empty((m, 8), dtype=torch.float32)
    perm = logits.new_empty((slots,), dtype=torch.int32)
    gids = torch.empty_like(perm)
    offsets = perm.new_empty((slots + 1,))

    def run():
        torch.ops.vllm_sm70_router.select_and_plan_e256_k8(
            weights, perm, gids, offsets, logits
        )

    logits.normal_(generator=gen)
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for case in range(3):
        logits.normal_(generator=gen)
        if case == 1:
            # Every row picks expert 77; other routes stay random.
            logits[:, 77] = 20.0
        elif case == 2:
            # Equal maxima rank by ascending expert id.
            logits[:, 120:132] = 8.0
        for tensor in (weights, perm, gids, offsets):
            tensor.fill_(-777)
        graph.replay()
        ref_weights, ref_ids = e256_k8_reference(logits)
        groups = int((offsets.diff() > 0).sum())
        assert int(offsets[0]) == 0 and int(offsets[groups]) == slots
        assert torch.equal(
            offsets[groups:], offsets.new_full((slots + 1 - groups,), slots)
        )
        assert torch.equal(gids[groups:], gids.new_zeros(slots - groups))
        assert bool((gids[1:groups] > gids[: groups - 1]).all())
        ids = skinny_plan_ids(perm, gids, offsets).view(m, 8)
        assert torch.equal(ids, ref_ids), (m, case)
        torch.testing.assert_close(weights, ref_weights)

        # The first eight rows match the M8 instance on the same input.
        head = logits[:8].clone()
        w8 = head.new_empty((8, 8), dtype=torch.float32)
        p8 = head.new_empty((64,), dtype=torch.int32)
        g8 = torch.empty_like(p8)
        o8 = p8.new_empty((65,))
        torch.ops.vllm_sm70_router.select_and_plan_e256_k8(w8, p8, g8, o8, head)
        assert torch.equal(weights[:8], w8), (m, case)
        assert torch.equal(ids[:8], skinny_plan_ids(p8, g8, o8).view(8, 8))


@pytest.mark.parametrize("m", [9, 16, 17, 24, 32, 40, 41, 48, 64])
def test_e256_k8_dense_plan_matches_torch_and_graph(m):
    slots = m * 8
    gen = torch.Generator(device="cuda").manual_seed(100 + m)
    logits = torch.empty(m, 256, device="cuda", dtype=torch.float16)
    weights = logits.new_empty((m, 8), dtype=torch.float32)
    offsets = logits.new_empty((257,), dtype=torch.int32)
    input_rows = offsets.new_empty((slots,))
    inverse = offsets.new_empty((slots,))

    def run():
        torch.ops.vllm_sm70_router.select_and_plan_e256_k8_dense(
            weights, offsets, input_rows, inverse, logits
        )

    logits.normal_(generator=gen)
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for case in range(3):
        logits.normal_(generator=gen)
        if case == 1:
            logits[:, 77] = 20.0
        elif case == 2:
            logits[:, 120:132] = 8.0
        for tensor in (weights, offsets, input_rows, inverse):
            tensor.fill_(-777)
        graph.replay()
        ref_weights, ref_ids = e256_k8_reference(logits)
        torch.testing.assert_close(weights, ref_weights)
        assert int(offsets[0]) == 0 and int(offsets[256]) == slots
        assert torch.equal(
            offsets.diff(), ref_ids.flatten().bincount(minlength=256).int()
        ), (m, case)
        assert torch.equal(
            inverse.sort().values, torch.arange(slots, device="cuda", dtype=torch.int32)
        )
        assert torch.equal(
            torch.searchsorted(offsets[1:], inverse, right=True).int(),
            ref_ids.flatten(),
        ), (m, case)
        assert torch.equal(
            input_rows[inverse.long()],
            torch.arange(m, device="cuda", dtype=torch.int32).repeat_interleave(8),
        )
