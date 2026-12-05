# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Card-local Qwen4 MoE decode based on 1Cat-vLLM #1701."""

from typing import TYPE_CHECKING

import torch

from vllm import envs
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.skinny_sm70_moe import (
    Nvfp4SkinnySm70Experts,
    skinny_w1_splitk,
    use_qwen4_skinny_decode,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
    FusedTopKRouter,
    _sm70_native_router_available,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner import (
    MoERunner,
    _resolve_layer_name,
    get_layer_from_name,
)
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.fp8_sm70_moe import Fp8SM70MoEMethod
from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4FusedMoE
from vllm.model_executor.models.qwen3_next import Qwen3NextSparseMoeBlock
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.worker.workspace import current_workspace_manager

from .mtp_q8_experts import MTPQ80MoEMethod
from .sm70_fp16_gemv import (
    _pack_shared_up_weight,
    _qwen4_sm70_router_shared_up,
    _qwen38_sm70_shared_down_gated,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.model_executor.models.qwen3_next import Qwen3NextMLP

    from .model import Qwen4ExpSparseMoeBlock

logger = init_logger(__name__)
MAX_ROWS = 64


def is_candidate(block: "Qwen4ExpSparseMoeBlock", config: "VllmConfig") -> bool:
    moe = block.experts.moe_config
    shared = block.shared_expert
    method = block.experts.quant_method
    return (
        config.kernel_config.sm70_skinny_moe is True
        and config.model_config.quantization in ("modelopt_fp4", "modelopt_mixed")
        and config.model_config.dtype == torch.float16
        and config.lora_config is None
        and isinstance(method, ModelOptNvFp4FusedMoE)
        and method.experts_cls is Nvfp4SkinnySm70Experts
        and (block.tp_size, moe.dp_size, moe.ep_size, moe.pcp_size) == (4, 1, 1, 1)
        and use_qwen4_skinny_decode(
            1,
            moe.hidden_dim,
            moe.intermediate_size_per_partition,
            block.n_routed_experts,
            moe.experts_per_token,
        )
        and shared is not None
        and isinstance(shared.gate_up_proj.quant_method, UnquantizedLinearMethod)
        and isinstance(shared.down_proj.quant_method, UnquantizedLinearMethod)
        and shared.gate_up_proj.weight.shape == (256, 2048)
        and shared.down_proj.weight.shape == (2048, 128)
        and current_platform.is_cuda()
        and current_platform.is_device_capability(70)
    )


def _loaded_experts(
    block: "Qwen4ExpSparseMoeBlock",
) -> Nvfp4SkinnySm70Experts | None:
    layer = block.experts
    kernel = layer.quant_method.moe_kernel
    experts = kernel.fused_experts if kernel is not None else None
    runner = layer.runner
    if (
        type(experts) is Nvfp4SkinnySm70Experts
        and isinstance(runner, MoERunner)
        and runner.can_defer_tp_reduce()
        and type(runner.router) is FusedTopKRouter
        and runner.router.top_k == 8
        and runner.router.renormalize
        and runner.router.scoring_func == "softmax"
        and runner.routed_scaling_factor == 1.0
        and layer.activation == MoEActivation.SILU
        and experts.quant_config.gemm1_clamp_limit is None
        and layer.w13_weight.shape == (256, 256, 1024)
        and layer.w2_weight.shape == (256, 2048, 64)
    ):
        return experts
    return None


def _standard_decode_enabled() -> bool:
    return (
        not envs.VLLM_BATCH_INVARIANT
        and not envs.VLLM_SM70_DUMP_QWEN_LAYER_DIR
        and not envs.VLLM_SM70_DUMP_QWEN_MLP_INTERNALS
        and not torch.backends.cuda.matmul.allow_fp16_accumulation
    )


def _enabled() -> bool:
    return (
        _standard_decode_enabled()
        and hasattr(torch.ops._C, "skinny_moe_qpn_w13_silu_sm70")
        and hasattr(torch.ops._C, "skinny_moe_qpn_w2_reduce_shared_sm70")
        and hasattr(torch.ops._C, "qwen38_dense_batch_sm70_out")
        and hasattr(torch.ops._C, "qwen38_shared_up_batch_fp32_sm70_out")
        and _sm70_native_router_available()
        and hasattr(torch.ops.vllm_sm70_router, "select_and_plan_e256_k8")
    )


def _fp8_enabled() -> bool:
    native = torch.ops._C
    return (
        envs.VLLM_SM70_QWEN4_FP8_MOE_FUSED_DECODE
        and _standard_decode_enabled()
        and hasattr(native, "fp8_moe_indexed_gated_w13_sm70_out")
        and hasattr(native, "fp8_moe_w2_batch_reduce_shared_sm70_out")
        and hasattr(native, "qwen38_dense_batch_sm70_out")
        and hasattr(native, "qwen38_shared_up_batch_fp32_sm70_out")
        and _sm70_native_router_available()
        and hasattr(torch.ops.vllm_sm70_router, "select_and_plan_e256_k8_dense")
    )


def is_fp8_candidate(block: "Qwen4ExpSparseMoeBlock", config: "VllmConfig") -> bool:
    layer = block.experts
    moe = layer.moe_config
    shared = block.shared_expert
    return (
        isinstance(layer.quant_method, Fp8SM70MoEMethod)
        # Set by the FP8 loader for the interleaved E256/H2048/I128/K8 W13.
        and layer.sm70_fp8_fused_decode
        and (block.tp_size, moe.dp_size, moe.ep_size, moe.pcp_size) == (4, 1, 1, 1)
        and not config.is_speculative_draft
        and config.model_config.dtype == torch.float16
        and config.lora_config is None
        and shared is not None
        and isinstance(shared.gate_up_proj.quant_method, UnquantizedLinearMethod)
        and isinstance(shared.down_proj.quant_method, UnquantizedLinearMethod)
        and shared.gate_up_proj.weight.shape == (256, 2048)
        and shared.down_proj.weight.shape == (2048, 128)
        and current_platform.is_cuda()
        and current_platform.is_device_capability(70)
        and _fp8_enabled()
    )


def register_q8_draft(block: "Qwen4ExpSparseMoeBlock", config: "VllmConfig") -> None:
    layer = block.experts
    moe = layer.moe_config
    shared = block.shared_expert
    runner = layer.runner
    if not (
        (
            config.kernel_config.sm70_skinny_moe is True
            or envs.VLLM_SM70_QWEN4_FP8_MOE_FUSED_DECODE
        )
        and config.model_config.dtype == torch.float16
        and config.lora_config is None
        and isinstance(layer.quant_method, MTPQ80MoEMethod)
        and (block.tp_size, moe.dp_size, moe.ep_size, moe.pcp_size) == (4, 1, 1, 1)
        and (moe.hidden_dim, moe.intermediate_size_per_partition) == (2048, 128)
        and block.n_routed_experts == 256
        and isinstance(runner, MoERunner)
        and runner.can_defer_tp_reduce()
        and type(runner.router) is FusedTopKRouter
        and runner.router.top_k == 8
        and runner.router.renormalize
        and runner.router.scoring_func == "softmax"
        and runner.routed_scaling_factor == 1.0
        and shared is not None
        and isinstance(shared.gate_up_proj.quant_method, UnquantizedLinearMethod)
        and isinstance(shared.down_proj.quant_method, UnquantizedLinearMethod)
        and shared.gate_up_proj.weight.shape == (256, 2048)
        and shared.down_proj.weight.shape == (2048, 128)
        and current_platform.is_device_capability(70)
        and _standard_decode_enabled()
        and hasattr(torch.ops._C, "qwen38_router_shared_up_batch_fp32_sm70_out")
        and hasattr(torch.ops._C, "qwen38_shared_down_gated_sm70_out")
    ):
        return
    name = block.gate.prefix.removesuffix(".gate")
    block._sm70_moe_decode_name = name
    block.register_buffer("_sm70_moe_shared_up", None, persistent=False)
    block.register_buffer("_sm70_q8_draft_shared_up", None, persistent=False)
    block.register_buffer("_sm70_q8_draft_shared_down", None, persistent=False)
    config.compilation_config.static_forward_context[name] = block


def prepare_q8_draft_shared(block: "Qwen4ExpSparseMoeBlock") -> None:
    if hasattr(block, "_sm70_q8_draft_shared_up"):
        shared = block.shared_expert
        assert shared is not None
        # The regular post-load QPN8 pass replaces both FP16 parameters.
        # Keep its projections available for wider draft and prompt batches.
        block._sm70_q8_draft_shared_up = _pack_shared_up_weight(
            shared.gate_up_proj.weight
        ).contiguous()
        block._sm70_q8_draft_shared_down = shared.down_proj.weight.detach()


def _fp8_runner(block: "Qwen4ExpSparseMoeBlock") -> MoERunner | None:
    layer = block.experts
    runner = layer.runner
    if (
        isinstance(layer.quant_method, Fp8SM70MoEMethod)
        and layer.sm70_fp8_fused_decode
        and isinstance(runner, MoERunner)
        and runner.can_defer_tp_reduce()
        and type(runner.router) is FusedTopKRouter
        and runner.router.top_k == 8
        and runner.router.renormalize
        and runner.router.scoring_func == "softmax"
        and runner.routed_scaling_factor == 1.0
        and layer.activation == MoEActivation.SILU
        and layer.swiglu_limit is None
    ):
        return runner
    return None


_ROUTED_F32_SCRATCH: dict[torch.device, torch.Tensor] = {}


def _workspace(rows: int) -> list[torch.Tensor]:
    slots = rows * 8
    workspace = current_workspace_manager().get_simultaneous(
        ((rows, 256), torch.float16),
        ((rows, 128), torch.float16),
        ((rows, 8), torch.float32),
        ((slots,), torch.int32),
        ((slots,), torch.int32),
        ((slots + 1,), torch.int32),
        ((slots, 128), torch.float16),
    )
    device = workspace[0].device
    if device not in _ROUTED_F32_SCRATCH:
        _ROUTED_F32_SCRATCH[device] = torch.zeros(
            (MAX_ROWS, 2048), dtype=torch.float32, device=device
        )
    return [*workspace, _ROUTED_F32_SCRATCH[device][:rows]]


def _fp8_workspace(rows: int) -> list[torch.Tensor]:
    slots = rows * 8
    return current_workspace_manager().get_simultaneous(
        ((rows, 256), torch.float16),
        ((rows, 128), torch.float16),
        ((rows, 8), torch.float32),
        ((slots,), torch.int32),
        ((slots,), torch.int32),
        ((257,), torch.int32),
        ((slots, 128), torch.float16),
    )


def _packed_shared_up(
    block: "Qwen4ExpSparseMoeBlock", shared: "Qwen3NextMLP"
) -> torch.Tensor:
    up_proj = shared.gate_up_proj
    packed = getattr(up_proj, "_sm70_mtp_shared_packed", None)
    if packed is not None:
        return packed
    if block._sm70_moe_shared_up is None:
        block._sm70_moe_shared_up = _pack_shared_up_weight(up_proj.weight).contiguous()
    return block._sm70_moe_shared_up


def refresh_shared_up(block: "Qwen4ExpSparseMoeBlock") -> None:
    if block._sm70_moe_shared_up is not None:
        shared = block.shared_expert
        assert shared is not None
        block._sm70_moe_shared_up.copy_(
            _pack_shared_up_weight(shared.gate_up_proj.weight)
        )


def reserve_capture_workspace(block: "Qwen4ExpSparseMoeBlock") -> None:
    if _fp8_enabled() and _fp8_runner(block) is not None:
        shared = block.shared_expert
        assert shared is not None
        _packed_shared_up(block, shared)
        _fp8_workspace(MAX_ROWS)
        _tune_fp8_indexed_w13(block)
        return
    if not _enabled():
        return
    experts = _loaded_experts(block)
    if experts is not None:
        shared = block.shared_expert
        assert shared is not None
        _packed_shared_up(block, shared)
        experts._get_scale_caches()
        _workspace(MAX_ROWS)


_fp8_w13_tuned_devices: set[torch.device] = set()


def _tune_fp8_indexed_w13(block: "Qwen4ExpSparseMoeBlock") -> None:
    """Give every TP rank one measured indexed-W13 launch per decode width.

    TurboMind measures a MoE GEMM shape the first time it runs outside a
    capture; a row count first met inside a capture reuses a neighbouring
    cached launch instead. Which widths the eager warmups reached therefore
    decided the launch a graph baked in: with 8 requests drafting one token
    each, W13 took 80 or 46 us per layer depending on the draft schedule.
    Measuring each width on every rank is not enough either, because ranks
    measure independently, can pick different launches, and every step waits
    for the slowest one. Rank 0 therefore runs W13 once per row count, with
    each token routed to eight distinct experts, and the other ranks import
    its dispatch cache before capture. All layers share the shape, so the
    first layer on a device is enough.
    """
    layer = block.experts
    device = block.gate.weight.device
    if device in _fp8_w13_tuned_devices:
        return
    _fp8_w13_tuned_devices.add(device)

    def measure() -> None:
        x = torch.zeros((MAX_ROWS, 2048), dtype=torch.float16, device=device)
        for rows in range(1, MAX_ROWS + 1):
            slots = rows * 8
            experts = torch.arange(slots, device=device) % 256
            order = torch.argsort(experts, stable=True)
            offsets = torch.zeros(257, dtype=torch.int32, device=device)
            offsets[1:] = torch.cumsum(torch.bincount(experts, minlength=256), 0)
            torch.ops._C.fp8_moe_indexed_gated_w13_sm70_out(
                torch.empty((slots, 128), dtype=torch.float16, device=device),
                x[:rows],
                (order // 8).to(torch.int32),
                offsets,
                layer.w13_strided_ptrs_w,
                layer.w13_strided_ptrs_s,
                layer.sm70_fp8_moe_batched_w13_per_expert_dispatch,
            )
        torch.accelerator.synchronize(device)

    from vllm.distributed.parallel_state import get_tp_group
    from vllm.model_executor.warmup.awq_sm70_warmup import (
        _export_lut_bytes,
        _import_lut_bytes,
    )

    tp_group = get_tp_group()
    if tp_group.world_size <= 1:
        measure()
        return
    payload = None
    if tp_group.rank_in_group == 0:
        measure()
        payload, _ = _export_lut_bytes(device)
    payload = tp_group.broadcast_object(payload, src=0)
    if tp_group.rank_in_group != 0:
        # Without a cache to import a rank keeps its own measurement.
        if payload is None:
            measure()
        else:
            _import_lut_bytes(device, payload)
    tp_group.barrier()


def _project(
    x: torch.Tensor,
    router_w: torch.Tensor,
    shared_up_w: torch.Tensor,
    packed: torch.Tensor,
    logits: torch.Tensor,
    shared_act: torch.Tensor,
    weights: torch.Tensor,
    inter: torch.Tensor,
) -> None:
    torch.ops._C.qwen38_router_shared_up_batch_fp32_sm70_out(
        logits, shared_act, x, router_w, packed
    )


def _local_output(
    x: torch.Tensor, block: "Qwen4ExpSparseMoeBlock", experts: Nvfp4SkinnySm70Experts
) -> torch.Tensor:
    rows = x.shape[0]
    shared = block.shared_expert
    assert shared is not None
    layer = block.experts
    scales = experts._get_scale_caches()
    logits, shared_act, weights, perm, gids, goff, inter, routed_f32 = _workspace(rows)
    _project(
        x,
        block.gate.weight,
        shared.gate_up_proj.weight,
        _packed_shared_up(block, shared),
        logits,
        shared_act,
        weights,
        inter,
    )
    torch.ops.vllm_sm70_router.select_and_plan_e256_k8(
        weights, perm, gids, goff, logits
    )
    torch.ops._C.skinny_moe_qpn_w13_silu_sm70(
        x,
        layer.w13_weight,
        scales.w1_scales_u8,
        scales.g1_t,
        perm,
        gids,
        goff,
        8,
        inter,
        rows,
        skinny_w1_splitk(rows, 2048),
        experts._scale_mode,
    )
    out = torch.empty_like(x)
    if rows <= 40:
        torch.ops._C.skinny_moe_qpn_w2_reduce_shared_sm70(
            out,
            inter,
            layer.w2_weight,
            scales.w2_scales_u8,
            scales.g2_t,
            weights,
            perm,
            gids,
            goff,
            x,
            shared_act,
            shared.down_proj.weight,
            block.shared_expert_gate.weight,
            experts._scale_mode,
        )
    else:
        torch.ops._C.skinny_moe_qpn_w2_reduce_f32_sm70(
            inter,
            layer.w2_weight,
            scales.w2_scales_u8,
            scales.g2_t,
            perm,
            gids,
            goff,
            weights,
            8,
            routed_f32,
            rows,
            experts._scale_mode,
        )
        torch.ops._C.qwen38_shared_down_gated_add_f32_sm70_out(
            out,
            x,
            shared_act,
            shared.down_proj.weight,
            block.shared_expert_gate.weight,
            routed_f32,
        )
    return out


def _fp8_local_output(x: torch.Tensor, block: "Qwen4ExpSparseMoeBlock") -> torch.Tensor:
    layer = block.experts
    shared = block.shared_expert
    assert shared is not None
    logits, shared_act, weights, input_rows, inverse, offsets, inter = _fp8_workspace(
        x.shape[0]
    )
    _project(
        x,
        block.gate.weight,
        shared.gate_up_proj.weight,
        _packed_shared_up(block, shared),
        logits,
        shared_act,
        weights,
        inter,
    )
    torch.ops.vllm_sm70_router.select_and_plan_e256_k8_dense(
        weights, offsets, input_rows, inverse, logits
    )
    torch.ops._C.fp8_moe_indexed_gated_w13_sm70_out(
        inter,
        x,
        input_rows,
        offsets,
        layer.w13_strided_ptrs_w,
        layer.w13_strided_ptrs_s,
        layer.sm70_fp8_moe_batched_w13_per_expert_dispatch,
    )
    out = torch.empty_like(x)
    torch.ops._C.fp8_moe_w2_batch_reduce_shared_sm70_out(
        out,
        inter,
        layer.w2_tm_weight,
        layer.w2_tm_scales,
        offsets,
        inverse,
        weights,
        x,
        shared_act,
        shared.down_proj.weight,
        block.shared_expert_gate.weight,
    )
    return out


def _decode_batch(x: torch.Tensor) -> bool:
    ctx = get_forward_context()
    return (
        x.ndim == 2
        and 1 <= x.shape[0] <= MAX_ROWS
        and x.shape[1] == 2048
        and x.dtype == torch.float16
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and (
            ctx.is_uniform_decode
            or ctx.additional_kwargs.get("qsa_has_prefill") is False
        )
    )


def _q8_draft_output(
    x: torch.Tensor,
    block: "Qwen4ExpSparseMoeBlock",
    packed_up: torch.Tensor,
    reduce_results: bool,
) -> torch.Tensor:
    layer = block.experts
    runner = layer.runner
    assert isinstance(runner, MoERunner)
    get_layer_from_name(_resolve_layer_name(runner._encode_layer_name()))
    logits, shared_act = _qwen4_sm70_router_shared_up(x, block.gate.weight, packed_up)
    weights, ids = runner.router.select_experts(x, logits)
    routed = layer.quant_method.apply(layer, x, weights, ids, None, None)
    shared = _qwen38_sm70_shared_down_gated(
        x, shared_act, block._sm70_q8_draft_shared_down, block.shared_expert_gate.weight
    )
    logger.info_once("SM70 Qwen4 Q8_0 MTP draft MoE fusion enabled.")
    if not reduce_results:
        return shared + routed
    out = runner._maybe_sm70_moe_sum2_allreduce(shared, routed, x.shape[-1])
    if out is not None:
        return out
    return runner._maybe_reduce_final_output(shared + routed, x.shape[-1])


def _forward(x: torch.Tensor, name: str, reduce_results: bool = True) -> torch.Tensor:
    ctx = get_forward_context()
    block: Qwen4ExpSparseMoeBlock = ctx.no_compile_layers[name]
    if hasattr(block, "_sm70_q8_draft_shared_up"):
        packed_up = block._sm70_q8_draft_shared_up
        if (
            packed_up is not None
            and x.shape[0] <= 16
            and ctx.additional_kwargs.get("sm70_qsa_draft_decode")
            and x.is_contiguous()
        ):
            return _q8_draft_output(x, block, packed_up, reduce_results)
        return Qwen3NextSparseMoeBlock.forward(block, x, reduce_results=reduce_results)
    decode = _decode_batch(x)
    if decode and _enabled():
        experts = _loaded_experts(block)
        if experts is not None:
            runner = block.experts.runner
            assert isinstance(runner, MoERunner)
            # Consume the same cold-start layer slot as ordinary moe_forward_shared.
            get_layer_from_name(_resolve_layer_name(runner._encode_layer_name()))
            out = _local_output(x, block, experts)
            logger.info_once("SM70 Qwen4 NVFP4 Skinny block-level MoE decode enabled.")
            return (
                runner._maybe_reduce_final_output(out, 2048) if reduce_results else out
            )
    if (
        decode
        and _fp8_enabled()
        and ctx.cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
    ):
        fp8_runner = _fp8_runner(block)
        if fp8_runner is not None:
            get_layer_from_name(_resolve_layer_name(fp8_runner._encode_layer_name()))
            out = _fp8_local_output(x, block)
            logger.info_once("SM70 Qwen4 FP8 TurboMind block-level MoE decode enabled.")
            if not reduce_results:
                return out
            return fp8_runner._maybe_reduce_final_output(out, 2048)
    return Qwen3NextSparseMoeBlock.forward(block, x, reduce_results=reduce_results)


def _fake(x: torch.Tensor, name: str, reduce_results: bool = True) -> torch.Tensor:
    return torch.empty_like(x)


direct_register_custom_op("qwen4_sm70_moe_decode", _forward, fake_impl=_fake)
