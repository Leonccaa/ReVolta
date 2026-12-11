# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP4 NVLink prefill reduction from 1CatAI/1Cat-vLLM #1705."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm import _custom_ops as ops
from vllm.distributed import get_tp_group
from vllm.distributed.parallel_state import model_parallel_is_initialized
from vllm.logger import init_logger
from vllm.models.common.ops.sequence_parallel import sp_all_gather, sp_reduce_scatter
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import direct_register_custom_op

from .ops.hc import hc_combine, hc_combine_norm
from .sm70_fp16_hc import restore_qwen4_hc_weight

logger = init_logger(__name__)

_HIDDEN_SIZE = 2048
_TP_SIZE = 4
_MIN_ROWS = 320
_SYNC_BYTES = 256


class HcPrefillPeerRuntime:
    """Own the TP group's reusable RS and AG banks and launch epochs."""

    def __init__(
        self, group: ProcessGroup, device: torch.device, rank: int, max_rows: int
    ) -> None:
        from vllm.distributed.device_communicators.custom_all_reduce import (
            CustomAllreduce,
        )

        self.device = device
        self.rank = rank
        self.padded_max_rows = round_up(min(16384, max(1024, max_rows)), _TP_SIZE)
        self.rs_bank_bytes = self.padded_max_rows * _HIDDEN_SIZE * 2
        self.ag_bank_bytes = self.rs_bank_bytes
        self._rs_ep_host = 0
        self._ag_ep_host = 0
        self._ag_pending: tuple[int, int] | None = None
        self._rs_prestaged: tuple[int, int, bool, int, bool] | None = None

        ag_offset = 2 * self.rs_bank_bytes
        sync_offset = ag_offset + 2 * self.ag_bank_bytes
        with torch.accelerator.device_index(device.index):
            self.rs_ptrs = CustomAllreduce.create_shared_buffer(
                sync_offset + _SYNC_BYTES, group=group
            )
            self.rs_sync = [ptr + sync_offset for ptr in self.rs_ptrs]
            self.ag_ptrs = [ptr + ag_offset for ptr in self.rs_ptrs]
            self.ag_sync = [ptr + sync_offset + 128 for ptr in self.rs_ptrs]
            self.rs_ep = torch.zeros(2, dtype=torch.int32, device=device)
            self.ag_ep = torch.zeros_like(self.rs_ep)
            self._ag_pull_stream = torch.cuda.Stream(device=device, priority=-1)
            self._ag_mix_event = torch.cuda.Event()
            self._ag_pull_done_event = torch.cuda.Event()
            torch.accelerator.synchronize()
        dist.barrier(group=group)
        logger.info(
            "HC prefill TP4 peer reduction enabled: max padded rows=%d",
            self.padded_max_rows,
        )

    def _next_rs_slot_ptr(self) -> int:
        return self.rs_ptrs[self.rank] + (self._rs_ep_host & 1) * self.rs_bank_bytes

    def can_prestage_rows(self, padded_rows: int) -> bool:
        return (
            _MIN_ROWS <= padded_rows <= self.padded_max_rows
            and not torch.cuda.is_current_stream_capturing()
        )

    def get_next_rs_view(self, padded_rows: int) -> torch.Tensor | None:
        if not self.can_prestage_rows(padded_rows):
            return None
        return torch.ops.vllm_sm70_fn_prefill.wrap_ipc_half_2d(
            self._next_rs_slot_ptr(),
            padded_rows,
            _HIDDEN_SIZE,
            self.device.index or 0,
        )

    def mark_rs_prestaged(
        self,
        first_ptr: int,
        second_ptr: int,
        scaled8: bool,
        slot_ptr: int,
        already_signaled: bool = False,
    ) -> None:
        self._rs_prestaged = (
            first_ptr,
            second_ptr,
            scaled8,
            slot_ptr,
            already_signaled,
        )

    def consume_rs_prestaged(
        self, first: torch.Tensor, second: torch.Tensor | None
    ) -> tuple[bool, bool, bool]:
        prestaged, self._rs_prestaged = self._rs_prestaged, None
        if prestaged is None:
            return False, False, False
        first_ptr, second_ptr, scaled8, slot_ptr, signaled = prestaged
        matches = (
            first.data_ptr() == first_ptr
            and (0 if second is None else second.data_ptr()) == second_ptr
            and slot_ptr == self._next_rs_slot_ptr()
        )
        return matches, scaled8, signaled

    def can_use(
        self,
        hidden: torch.Tensor,
        first: torch.Tensor,
        second: torch.Tensor | None,
        injection: torch.Tensor,
        weight: torch.Tensor,
    ) -> bool:
        padded_rows = _TP_SIZE * hidden.shape[0]
        return (
            _MIN_ROWS <= padded_rows <= self.padded_max_rows
            and padded_rows - _TP_SIZE < first.shape[0] <= padded_rows
            and first.shape[1] == _HIDDEN_SIZE
            and hidden.shape[1] == _TP_SIZE * _HIDDEN_SIZE
            and injection.shape == (hidden.shape[0], _TP_SIZE)
            and weight.numel() in (_HIDDEN_SIZE, _TP_SIZE * _HIDDEN_SIZE)
            and all(
                t.dtype == torch.float16 and t.device == self.device
                for t in (hidden, first, injection, weight)
            )
            and all(t.is_contiguous() for t in (hidden, first, weight))
            and (
                second is None
                or (
                    second.shape == first.shape
                    and second.dtype == first.dtype
                    and second.device == first.device
                    and second.is_contiguous()
                )
            )
            and not torch.cuda.is_current_stream_capturing()
        )

    def combine_norm(
        self,
        hidden: torch.Tensor,
        first: torch.Tensor,
        second: torch.Tensor | None,
        injection: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        normalize: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prestaged, scaled8, signaled = self.consume_rs_prestaged(first, second)
        updated = torch.empty_like(hidden)
        normalized = torch.empty_like(hidden) if normalize else hidden.new_empty((0,))
        torch.ops.vllm_sm70_fn_prefill.hc_p2p_reduce_combine_norm(
            updated,
            normalized,
            hidden,
            first,
            None if prestaged else second,
            injection.contiguous(),
            weight,
            eps,
            normalize,
            *self.rs_ptrs,
            *self.rs_sync,
            self.rs_ep,
            self.rs_bank_bytes,
            self.rank,
            prestaged,
            scaled8,
            signaled,
        )
        self._rs_ep_host += 1
        return updated, normalized

    def up_gate_mix_h2048_allgather(
        self, x: torch.Tensor, lora: torch.Tensor, up_weight: torch.Tensor
    ) -> torch.Tensor:
        self.wait_ag_peers_ready()
        native = torch.ops.vllm_sm70_fn_prefill
        local_rows = x.shape[0]
        out_rows = _TP_SIZE * local_rows
        args = (*self.ag_ptrs, *self.ag_sync, self.ag_ep, self.ag_bank_bytes, self.rank)
        if out_rows > self.padded_max_rows:
            output = x.new_empty((out_rows, _HIDDEN_SIZE))
            native.hc_p2p_up_gate_mix_h2048_allgather(output, x, lora, up_weight, *args)
        else:
            slot = self._ag_ep_host & 1
            ptr = self.ag_ptrs[self.rank] + slot * self.ag_bank_bytes
            if local_rows >= 512:
                main_stream = torch.cuda.current_stream(self.device)
                native.hc_p2p_up_gate_mix_h2048_local_only(x, lora, up_weight, *args)
                self._ag_mix_event.record(main_stream)
                with torch.cuda.stream(self._ag_pull_stream):
                    self._ag_pull_stream.wait_event(self._ag_mix_event)
                    native.hc_p2p_gather_peers_async_h2048(
                        out_rows,
                        local_rows,
                        *self.ag_ptrs,
                        self.ag_sync[self.rank],
                        self.ag_ep,
                        self.ag_bank_bytes,
                        self.rank,
                        18,
                    )
                    self._ag_pull_done_event.record(self._ag_pull_stream)
                self._ag_pending = (ptr, local_rows)
            else:
                native.hc_p2p_up_gate_mix_h2048_peers_pull(
                    x, lora, up_weight, out_rows, *args
                )
            output = native.wrap_ipc_half_2d(
                ptr, out_rows, _HIDDEN_SIZE, self.device.index or 0
            )
        self._ag_ep_host += 1
        return output

    def wait_ag_peers_ready(self) -> None:
        if self._ag_pending is not None:
            torch.cuda.current_stream(self.device).wait_event(self._ag_pull_done_event)
            self._ag_pending = None

    def ag_local_rows(self, x: torch.Tensor) -> tuple[int, int] | None:
        if self._ag_pending is None or x.ndim != 2 or not x.is_contiguous():
            return None
        ptr, local_rows = self._ag_pending
        if x.device != self.device or x.data_ptr() != ptr:
            return None
        rows = x.shape[0]
        return min(rows, self.rank * local_rows), min(
            rows, (self.rank + 1) * local_rows
        )

    def unmap_peers(self) -> None:
        with torch.accelerator.device_index(self.device.index):
            torch.accelerator.synchronize()
            for rank, pointer in enumerate(self.rs_ptrs):
                if rank != self.rank:
                    ops.sm70_ring_close_mem_handle(pointer)

    def free_own(self) -> None:
        from vllm.distributed.device_communicators.custom_all_reduce import (
            CustomAllreduce,
        )

        with torch.accelerator.device_index(self.device.index):
            CustomAllreduce.free_shared_buffer(self.rs_ptrs, rank=self.rank)


_ACTIVE_PEER: ContextVar[HcPrefillPeerRuntime | None] = ContextVar(
    "qwen4exp_hc_prefill_peer", default=None
)


@contextmanager
def hc_prefill_peer_context(owner: HcPrefillPeerRuntime):
    token = _ACTIVE_PEER.set(owner)
    try:
        yield
    finally:
        _ACTIVE_PEER.reset(token)


def get_active_hc_prefill_peer() -> HcPrefillPeerRuntime | None:
    return _ACTIVE_PEER.get()


@torch.compiler.assume_constant_result
def hc_prefill_peer_active() -> bool:
    return get_active_hc_prefill_peer() is not None


def get_tp_hc_prefill_peer() -> HcPrefillPeerRuntime | None:
    if not model_parallel_is_initialized():
        return None
    return getattr(get_tp_group().device_communicator, "sm70_hc_prefill_peer", None)


def _combine_norm(
    hidden: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor | None,
    injection: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    normalize: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    owner = get_tp_hc_prefill_peer()
    if owner is not None and owner.can_use(hidden, first, second, injection, weight):
        return owner.combine_norm(
            hidden, first, second, injection, weight, eps, normalize
        )
    partial = first if second is None else first + second
    reduced = sp_reduce_scatter(partial, dynamic_pad=True)
    if normalize:
        return hc_combine_norm(hidden, reduced, injection, weight, eps, _TP_SIZE)
    return hc_combine(hidden, reduced, injection, _TP_SIZE), hidden.new_empty((0,))


def _combine_norm_fake(
    hidden: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor | None,
    injection: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    normalize: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(hidden), (
        torch.empty_like(hidden) if normalize else hidden.new_empty((0,))
    )


direct_register_custom_op(
    op_name="qwen4exp_sm70_hc_prefill_combine_norm",
    op_func=_combine_norm,
    fake_impl=_combine_norm_fake,
)


def _project_down(
    x: torch.Tensor, down_weight: torch.Tensor, fixed_order: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    if fixed_order:
        return torch.ops.vllm.sm70_hc_prefill_down(x, down_weight)
    rows = x.shape[0]
    down_weight = restore_qwen4_hc_weight(down_weight, 272)
    projected = torch.nn.functional.linear(x, down_weight)
    lora = x.new_empty((rows, 256))
    injection = x.new_empty((rows, _TP_SIZE))
    torch.ops.vllm_sm70_fn_prefill.hc_split_silu_h256(lora, injection, projected)
    return lora, injection


def _project_local(
    x: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    fixed_order: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """This rank's rows of the HC projection (the block before the all-gather)
    and its injection."""
    x = x.contiguous()
    lora, injection = _project_down(x, down_weight, fixed_order)
    up_weight = restore_qwen4_hc_weight(up_weight, _TP_SIZE * _HIDDEN_SIZE)
    block = x.new_empty((x.shape[0], _HIDDEN_SIZE))
    torch.ops.vllm_sm70_fn_prefill.hc_up_gate_mix_h2048(block, x, lora, up_weight)
    return block, injection


def _project_local_fake(
    x: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    fixed_order: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return x.new_empty((x.shape[0], _HIDDEN_SIZE)), x.new_empty((x.shape[0], _TP_SIZE))


# The prefill lane runs this and gathers with a plain sp_all_gather, which
# its graphs split at.
direct_register_custom_op(
    op_name="qwen4exp_sm70_hc_prefill_project_local",
    op_func=_project_local,
    fake_impl=_project_local_fake,
)


def _project_allgather(
    x: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    fixed_order: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    owner = get_active_hc_prefill_peer()
    rows = x.shape[0]
    if (
        owner is not None
        and 0 < rows <= owner.padded_max_rows
        and not torch.cuda.is_current_stream_capturing()
    ):
        x = x.contiguous()
        lora, injection = _project_down(x, down_weight, fixed_order)
        up_weight = restore_qwen4_hc_weight(up_weight, _TP_SIZE * _HIDDEN_SIZE)
        return owner.up_gate_mix_h2048_allgather(x, lora, up_weight), injection
    block, injection = _project_local(x, down_weight, up_weight, fixed_order)
    return sp_all_gather(block), injection


def _project_allgather_fake(
    x: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    fixed_order: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return x.new_empty((x.shape[0] * _TP_SIZE, _HIDDEN_SIZE)), x.new_empty(
        (x.shape[0], _TP_SIZE)
    )


direct_register_custom_op(
    op_name="qwen4exp_sm70_hc_prefill_project_allgather",
    op_func=_project_allgather,
    fake_impl=_project_allgather_fake,
)
