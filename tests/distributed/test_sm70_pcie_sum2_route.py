# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise SM70 PCIe TP4 push dispatch through the communicator."""

from unittest.mock import Mock

import pytest
import torch

from vllm.config.kernel import (
    KernelConfig,
    Sm70Tp4PushPolicy,
    sm70_pcie_custom_ar_limits,
)
from vllm.distributed.device_communicators import cuda_communicator as cuda_comm
from vllm.distributed.device_communicators import custom_all_reduce as car
from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator

FLAGS = (
    "VLLM_SM70_TP4_PUSH_ALLREDUCE_QWEN38_BATCH",
    "VLLM_SM70_QWEN38_BATCH_FASTPATH",
    "VLLM_SM70_TP4_PUSH_ALLREDUCE_MTP5",
    "VLLM_SM70_TP4_PUSH_ALLREDUCE_SUM2_M1",
)


def _custom(monkeypatch, *, switch=True, capturing=True, hidden=2560, kernel=None):
    comm = object.__new__(car.CustomAllreduce)
    comm.disabled = False
    comm._ptr = 0
    comm.world_size = 4
    comm.fully_connected = True
    comm.tp8_hierarchical = False
    comm._IS_CAPTURING = capturing
    comm.sm70_pcie_switch = switch
    comm.sm70_pcie_switch_max_bytes, comm.sm70_pcie_switch_graph_only = (
        sm70_pcie_custom_ar_limits()
    )
    if switch:
        comm.sm70_tp4_push_policy = Sm70Tp4PushPolicy.resolve(kernel, "pex_p2p", hidden)
    comm.sm70_tp4_push_buffer_ptrs = [1, 2, 3, 4]
    comm.dispatch_max_size = 8 * 1024 * 1024
    comm.all_reduce_sum2 = Mock(side_effect=lambda a, b: a)
    comm.custom_all_reduce = Mock(side_effect=lambda inp: inp)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(
        cuda_comm, "should_nccl_symm_mem_allreduce", lambda *args: False
    )
    return comm


def _cuda(custom):
    comm = object.__new__(CudaCommunicator)
    comm.use_custom_allreduce = True
    comm.ca_comm = custom
    comm.pynccl_comm = Mock(disabled=False)
    comm.pynccl_comm.all_reduce.side_effect = lambda inp: inp
    comm.qr_comm = comm.fi_ar_comm = comm.symm_mem_comm = None
    comm.device_group = None
    comm.all_reduce = Mock(wraps=comm.all_reduce)
    return comm


@pytest.mark.parametrize(
    "hidden,rows", [(2048, 9), (2048, 15), (2048, 24), (2048, 32), (2560, 12)]
)
def test_pex_admits_qwen4_and_equal_byte_qfn_payload(monkeypatch, hidden, rows):
    custom = _custom(monkeypatch, hidden=hidden)
    del custom.custom_all_reduce, custom.all_reduce_sum2
    inp = torch.empty(rows, hidden, dtype=torch.float16)
    ordinary = Mock()
    sum2 = Mock()
    monkeypatch.setattr(car.ops, "all_reduce", ordinary)
    monkeypatch.setattr(car.ops, "all_reduce_sum2", sum2)
    comm = _cuda(custom)
    comm.all_reduce(inp)
    comm.all_reduce_sum2(inp, inp)
    assert ordinary.call_args.args[-1] == 1
    assert sum2.call_args.args[-1] == 1
    comm.pynccl_comm.all_reduce.assert_not_called()


@pytest.mark.parametrize(
    "hidden,rows,flag",
    [
        (2048, 1, FLAGS[3]),
        (2560, 1, FLAGS[3]),
        (2560, 5, FLAGS[2]),
        (2048, 9, FLAGS[0]),
        (2560, 4, FLAGS[0]),
        (2560, 2, FLAGS[1]),
    ],
)
def test_model_row_switches(monkeypatch, hidden, rows, flag):
    inp = torch.empty(rows, hidden, dtype=torch.float16)
    for value in ("0", "1"):
        monkeypatch.setenv(flag, value)
        custom = _custom(monkeypatch, hidden=hidden)
        assert custom.can_sm70_tp4_push_sum2(inp) is (value == "1")


def test_fastpath_still_requires_raw_opt_in(monkeypatch):
    monkeypatch.delenv(FLAGS[1], raising=False)
    custom = _custom(monkeypatch)
    inp = torch.empty(2, 2560, dtype=torch.float16)
    assert custom.should_custom_ar(inp)
    assert not custom.can_sm70_tp4_push_sum2(inp)


def test_small_message_switch_and_batch_grid_override(monkeypatch):
    monkeypatch.setenv("VLLM_SM70_TP4_PUSH_ALLREDUCE_SMALL_MESSAGES", "0")
    monkeypatch.setenv("VLLM_SM70_TP4_PUSH_ALLREDUCE_QWEN38_BATCH_BLOCKS", "32")
    custom = _custom(monkeypatch)
    qfn_m3 = torch.empty(3, 2560, dtype=torch.float16)
    qfn_m4 = torch.empty(4, 2560, dtype=torch.float16)
    assert custom.should_custom_ar(qfn_m3)
    assert custom._sm70_tp4_push_min_blocks(qfn_m3) == 0
    assert custom._sm70_tp4_push_min_blocks(qfn_m4) == 32
    assert custom._sm70_tp4_push_min_blocks(qfn_m4, sum2=True) == 32
    assert custom.can_sm70_tp4_push_sum2(qfn_m3)


@pytest.mark.parametrize("tokens", range(1, 65))
@pytest.mark.parametrize("capturing", [False, True])
def test_sum2_uses_complete_ordinary_route_or_sum2_push(monkeypatch, tokens, capturing):
    custom = _custom(monkeypatch, capturing=capturing)
    comm = _cuda(custom)
    inp = torch.full((tokens, 2560), 0.1, dtype=torch.float16)
    other = torch.full_like(inp, 0.2)
    result = comm.all_reduce_sum2(inp, other)
    if capturing and tokens != 2 and tokens <= 48:
        assert result is inp
        custom.all_reduce_sum2.assert_called_once_with(inp, other)
        custom.custom_all_reduce.assert_not_called()
        comm.pynccl_comm.all_reduce.assert_not_called()
        comm.all_reduce.assert_not_called()
    else:
        custom.all_reduce_sum2.assert_not_called()
        comm.all_reduce.assert_called_once()
        if capturing and tokens <= 48:
            custom.custom_all_reduce.assert_called_once()
            comm.pynccl_comm.all_reduce.assert_not_called()
        else:
            custom.custom_all_reduce.assert_not_called()
            comm.pynccl_comm.all_reduce.assert_called_once()
        assert torch.equal(result.view(torch.int16), (inp + other).view(torch.int16))


@pytest.mark.parametrize("tokens", [1, 2, 4, 5, 8, 16])
def test_direct_custom_sum2_rejects_nonpush(monkeypatch, tokens):
    custom = _custom(monkeypatch)
    custom.sm70_tp4_push_buffer_ptrs = None
    inp = torch.empty(tokens, 2560, dtype=torch.float16)
    assert custom.custom_all_reduce_sum2(inp, inp) is None
    custom.all_reduce_sum2.assert_not_called()


@pytest.mark.parametrize(
    "attribute,value",
    [
        ("disabled", True),
        ("sm70_pcie_switch", False),
        ("world_size", 2),
        ("fully_connected", False),
        ("sm70_tp4_push_buffer_ptrs", None),
        ("_IS_CAPTURING", False),
    ],
)
def test_push_predicate_requires_native_preconditions(monkeypatch, attribute, value):
    custom = _custom(monkeypatch)
    setattr(custom, attribute, value)
    assert not custom.can_sm70_tp4_push_sum2(torch.empty(4, 2560, dtype=torch.float16))


def test_push_predicate_requires_active_capture(monkeypatch):
    custom = _custom(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert not custom.can_sm70_tp4_push_sum2(torch.empty(4, 2560, dtype=torch.float16))


def test_failed_push_registration_retries_ordinary_all_reduce(monkeypatch):
    custom = _custom(monkeypatch)
    custom.custom_all_reduce_sum2 = Mock(return_value=None)
    comm = _cuda(custom)
    inp = torch.ones(4, 2560, dtype=torch.float16)
    assert torch.equal(comm.all_reduce_sum2(inp, inp), inp + inp)
    custom.custom_all_reduce.assert_called_once()
    comm.pynccl_comm.all_reduce.assert_not_called()
    comm.all_reduce.assert_called_once()


@pytest.mark.parametrize("tokens", [1, 2, 3, 4, 5, 6, 7, 8, 10, 15, 16, 17, 32, 64])
def test_ordinary_all_reduce_keeps_its_policy(monkeypatch, tokens):
    custom = _custom(monkeypatch)
    custom.custom_all_reduce = Mock(side_effect=lambda inp: inp)
    custom.can_sm70_tp4_push_sum2 = Mock(side_effect=AssertionError("ordinary AR"))
    comm = _cuda(custom)
    monkeypatch.setattr(
        cuda_comm, "should_nccl_symm_mem_allreduce", lambda *args: False
    )
    inp = torch.ones(tokens, 2560, dtype=torch.float16)
    assert CudaCommunicator.all_reduce(comm, inp) is inp
    if tokens <= 48:
        custom.custom_all_reduce.assert_called_once_with(inp)
        comm.pynccl_comm.all_reduce.assert_not_called()
    else:
        custom.custom_all_reduce.assert_not_called()
        comm.pynccl_comm.all_reduce.assert_called_once_with(inp)


@pytest.mark.parametrize("tokens", [20, 21, 24, 25, 30, 32, 35, 40, 41, 48])
def test_pex_default_dispatches_ordinary_and_sum2_to_push(monkeypatch, tokens):
    monkeypatch.delenv("VLLM_SM70_PCIE_SWITCH_CAR_MAX_BYTES", raising=False)
    custom = _custom(monkeypatch)
    custom._vmm_safe = False
    del custom.custom_all_reduce
    inp = torch.ones(tokens, 2560, dtype=torch.float16)
    custom.all_reduce = Mock(return_value=inp)
    comm = _cuda(custom)
    assert comm.all_reduce(inp) is inp
    custom.all_reduce.assert_called_once_with(inp, registered=True)
    assert custom.can_sm70_tp4_push_sum2(inp)
    assert comm.all_reduce_sum2(inp, inp) is inp
    custom.all_reduce_sum2.assert_called_once_with(inp, inp)
    comm.pynccl_comm.all_reduce.assert_not_called()


@pytest.mark.parametrize(
    "tokens,capturing,push_registered",
    [(49, True, True), (40, False, True), (40, True, False), (65, True, True)],
)
def test_pex_outside_default_admission_uses_nccl(
    monkeypatch, tokens, capturing, push_registered
):
    monkeypatch.delenv("VLLM_SM70_PCIE_SWITCH_CAR_MAX_BYTES", raising=False)
    custom = _custom(monkeypatch, capturing=capturing)
    if not push_registered:
        custom.sm70_tp4_push_buffer_ptrs = None
    comm = _cuda(custom)
    inp = torch.ones(tokens, 2560, dtype=torch.float16)
    assert comm.all_reduce(inp) is inp
    assert torch.equal(comm.all_reduce_sum2(inp, inp), inp + inp)
    custom.custom_all_reduce.assert_not_called()
    custom.all_reduce_sum2.assert_not_called()
    assert comm.pynccl_comm.all_reduce.call_count == 2


@pytest.mark.parametrize("switch", [False, True])
def test_other_dtypes_keep_legacy_custom_sum2(monkeypatch, switch):
    custom = _custom(monkeypatch, switch=switch)
    comm = _cuda(custom)
    inp = torch.ones(3, 2560, dtype=torch.float32)
    assert comm.all_reduce_sum2(inp, inp) is inp
    custom.all_reduce_sum2.assert_called_once_with(inp, inp)
    comm.all_reduce.assert_not_called()
    comm.pynccl_comm.all_reduce.assert_not_called()


def test_non_switch_custom_sum2_keeps_generic_pull(monkeypatch):
    custom = _custom(monkeypatch, switch=False)
    comm = _cuda(custom)
    inp = torch.ones(3, 2560, dtype=torch.float16)
    assert comm.all_reduce_sum2(inp, inp) is inp
    custom.all_reduce_sum2.assert_called_once_with(inp, inp)
    comm.pynccl_comm.all_reduce.assert_not_called()


@pytest.mark.parametrize("disabled,returns_none", [(True, False), (False, True)])
def test_sum2_pynccl_fallback_retains_torch_fallback(
    monkeypatch, disabled, returns_none
):
    custom = _custom(monkeypatch, capturing=False)
    comm = _cuda(custom)
    comm.pynccl_comm.disabled = disabled
    if returns_none:
        comm.pynccl_comm.all_reduce.side_effect = lambda inp: None
    fallback = Mock()
    monkeypatch.setattr(torch.distributed, "all_reduce", fallback)
    inp = torch.ones(3, 2560, dtype=torch.float16)
    result = comm.all_reduce_sum2(inp, inp)
    fallback.assert_called_once()
    assert torch.equal(result, inp + inp)
    comm.all_reduce.assert_called_once()


def test_pex_profile_cap_at_qfn_3d_layout(monkeypatch):
    custom = _custom(monkeypatch)
    comm = _cuda(custom)
    inp = torch.empty(48, 16, 160, dtype=torch.float16)
    assert inp.nbytes == 240 * 1024
    assert custom.should_custom_ar(inp)
    assert custom.can_sm70_tp4_push_sum2(inp)
    larger = torch.ones(inp.numel() + 8, dtype=inp.dtype)
    assert comm.all_reduce(larger) is larger
    assert torch.equal(comm.all_reduce_sum2(larger, larger), larger + larger)
    assert comm.pynccl_comm.all_reduce.call_count == 2


def test_explicit_caps_are_independent_and_legacy_override_wins(monkeypatch):
    kernel = KernelConfig(
        sm70_tp4_push_max_bytes=64 * 1024,
        sm70_tp4_push_sum2_max_bytes=128 * 1024,
    )
    inp = torch.empty(24, 2048, dtype=torch.float16)
    custom = _custom(monkeypatch, kernel=kernel, hidden=2048)
    assert not custom.should_custom_ar(inp)
    assert custom.can_sm70_tp4_push_sum2(inp)
    monkeypatch.setenv("VLLM_SM70_PCIE_SWITCH_CAR_MAX_BYTES", str(96 * 1024))
    custom = _custom(monkeypatch, kernel=kernel, hidden=2048)
    assert custom.should_custom_ar(inp)
    assert custom.can_sm70_tp4_push_sum2(inp)
    larger = torch.empty(inp.numel() + 8, dtype=inp.dtype)
    assert not custom.should_custom_ar(larger)
    assert not custom.can_sm70_tp4_push_sum2(larger)


def test_pex_explicit_zero_keeps_generic_ar_past_full_slot(monkeypatch):
    monkeypatch.setenv("VLLM_SM70_PCIE_SWITCH_CAR_MAX_BYTES", "0")
    custom = _custom(monkeypatch)
    full = torch.empty(64, 2560, dtype=torch.float16)
    assert full.nbytes == 320 * 1024
    assert custom._sm70_tp4_push_min_blocks(full)
    assert custom.can_sm70_tp4_push_sum2(full)
    larger = torch.empty(full.numel() + 8, dtype=full.dtype)
    assert custom.should_custom_ar(larger)
    assert not custom._sm70_tp4_push_min_blocks(larger)
    assert not custom.can_sm70_tp4_push_sum2(larger)


def test_pex_push_checks_length_and_both_addresses(monkeypatch):
    custom = _custom(monkeypatch)
    length = torch.empty(7, dtype=torch.float16)
    aligned = torch.ones(16, dtype=torch.float16)
    unaligned = torch.ones(17, dtype=torch.float16)[1:]
    assert not custom.should_custom_ar(length)
    for inp in (length, unaligned):
        assert not custom._sm70_tp4_push_min_blocks(inp)
        assert not custom.can_sm70_tp4_push_sum2(inp)
    assert custom.can_sm70_tp4_push_sum2(aligned)
    assert custom.custom_all_reduce_sum2(aligned, unaligned) is None
