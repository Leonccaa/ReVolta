# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Qwen4Exp model."""

import copy
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import islice
from typing import Any

import torch
from torch import nn
from transformers.models.qwen3_vl import Qwen3VLProcessor

from vllm import envs
from vllm.compilation.decorators import support_torch_compile
from vllm.compilation.sm70_decode_graph import (
    is_sm70_decode_graph_compiling,
    use_sm70_decode_graph_semantics,
)
from vllm.config import (
    CompilationConfig,
    CUDAGraphMode,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.multimodal import BaseDummyOptions
from vllm.config.speculative_kv import dflash_draft_cache_dtype
from vllm.distributed import get_pp_group, get_tp_group
from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
from vllm.distributed.device_communicators.sm70_hc_ll import get_tp_hc_ll
from vllm.inputs import MultiModalDataDict
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import (
    FusedMoE,
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.fused_moe.experts.skinny_sm70_moe import (
    Nvfp4SkinnySm70Experts,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateCopyFuncsByType,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.ple_offload_layer import is_offload_process
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.config import qwen4_exp_dflash_feature_contract
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    HasInnerState,
    IsHybrid,
    MixtureOfExperts,
    MultiModalEmbeddings,
    SupportsEagle3,
    SupportsLoRA,
    SupportsMRoPE,
    SupportsPP,
    _require_is_multimodal,
)
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5ForConditionalGeneration,
)
from vllm.model_executor.models.qwen3_next import (
    Qwen3NextAttention,
    Qwen3NextMLP,
    Qwen3NextSparseMoeBlock,
)
from vllm.model_executor.models.qwen3_vl import (
    Qwen3_VisionTransformer,
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    StageMissingLayer,
    WeightsMapper,
    _merge_multimodal_embeddings,
    extract_layer_index,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_fuse_shared_experts,
    maybe_prefix,
)
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_reduce_scatter,
    sp_shard,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.multimodal.parse import ImageSize
from vllm.multimodal.pixel_limits import apply_default_max_pixels
from vllm.sequence import IntermediateTensors
from vllm.tokenizers.registry import cached_tokenizer_from_config
from vllm.transformers_utils.configs.qwen4_exp import (
    Qwen4ExpTextConfig,
)
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE, direct_register_custom_op
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec, get_kv_quant_mode
from vllm.v1.lane import prefill_lane_chunk_tokens
from vllm.v1.lane.scope import register_lane_support, scoped_buffer

from ..config import Qwen4ExpConfig
from . import sm70_moe_decode
from .hyperconnection import (
    GatedResidual,
    HCTensorParallelPartial,
    HyperConnectionConfig,
)
from .sm70_fp16_gemv import enable_qwen38_sm70_fp16_gemv
from .sm70_fp16_hc import enable_qwen38_sm70_fp16_fused_hc
from .sm70_hc_prefill_peer import get_tp_hc_prefill_peer, hc_prefill_peer_context

try:
    from .low_latency_gemm import enable_qwen4_exp_low_latency_gemm
except ModuleNotFoundError as exc:
    # The Blackwell-only CuTe DSL helper is absent from the 1Cat SM70 tree.
    if exc.name != "vllm.model_executor.kernels.linear.cute_dsl":
        raise

    def enable_qwen4_exp_low_latency_gemm(
        module: nn.Module, dtype: torch.dtype
    ) -> None:
        del module, dtype


from ..common.ple import is_ple_checkpoint_shard
from .ple_layer import Qwen4ExpPLELayer
from .qsa import Qwen4ExpQSAAttention

logger = init_logger(__name__)


def without_modelopt_fp4(
    quant_config: QuantizationConfig | None,
) -> QuantizationConfig | None:
    """Return ``None`` for weights excluded from Qwen4Exp ModelOpt-FP4."""

    if quant_config is not None and quant_config.get_name() == "modelopt_fp4":
        return None
    return quant_config


def _remap_qsa_cache_scale_name(
    name: str,
    qsa_layer_ids: frozenset[int],
) -> str:
    """Map serialized main-cache scales onto the merged QSA owner.

    Regular attention keeps cache scales below its ``attn`` child. QSA owns
    that cache directly, so only QSA layers need the final path component
    moved to the owner's invalid-until-loaded ``k_scale``/``v_scale`` slots.
    """

    scale_suffixes = {
        "k_proj.k_scale": "k_scale",
        "k_proj.output_scale": "k_scale",
        "attn.k_scale": "k_scale",
        "attn._k_scale": "k_scale",
        "k_scale": "k_scale",
        "_k_scale": "k_scale",
        "v_proj.v_scale": "v_scale",
        "v_proj.output_scale": "v_scale",
        "attn.v_scale": "v_scale",
        "attn._v_scale": "v_scale",
        "v_scale": "v_scale",
        "_v_scale": "v_scale",
    }
    for layer_id in qsa_layer_ids:
        marker = f"layers.{layer_id}.self_attn."
        marker_start = name.find(marker)
        if marker_start < 0 or (marker_start > 0 and name[marker_start - 1] != "."):
            continue
        suffix = name[marker_start + len(marker) :]
        mapped_suffix = scale_suffixes.get(suffix)
        if mapped_suffix is not None:
            return f"{name[: marker_start + len(marker)]}{mapped_suffix}"
    return name


_QWEN4_EXP_IGNORED_MISSING_SUFFIXES = [
    ".bias",
    "_bias",
    ".k_scale",
    "_k_scale",
    ".v_scale",
    "_v_scale",
    "_weight_scale",
    "_input_scale",
]


def _validate_qsa_e4m3_scale_load(
    required_scales: set[str], loaded: set[str], cache_dtype: str
) -> set[str]:
    if cache_dtype not in ("fp8", "fp8_e4m3"):
        return set()
    missing_scales = sorted(required_scales - loaded)
    if not missing_scales:
        return set()
    if envs.VLLM_QWEN4EXP_QSA_E4M3_STRICT_SCALES:
        raise ValueError(
            "QSA E4M3 scale overlay is incomplete; refusing to start. "
            f"Loaded {len(required_scales) - len(missing_scales)}/"
            f"{len(required_scales)} local K/V scales. Missing: "
            + ", ".join(missing_scales)
        )
    # An uncalibrated checkpoint has no k_scale/v_scale at all; the loader
    # already ignores them by design. Serve it on the module's 1.0 defaults
    # rather than refusing, and say plainly what that costs. Set
    # VLLM_QWEN4EXP_QSA_E4M3_STRICT_SCALES=1 to keep the old hard failure.
    logger.warning_once(
        "QSA E4M3 scale overlay is incomplete: %d/%d local K/V scales loaded. "
        "Falling back to unit scales for the missing layers, which can "
        "saturate FP8 E4M3 values that a calibrated overlay would rescale. "
        "Missing: %s",
        len(required_scales) - len(missing_scales),
        len(required_scales),
        ", ".join(missing_scales[:8]) + (" ..." if len(missing_scales) > 8 else ""),
    )
    return set(missing_scales)


def _finalize_qsa_e4m3_scale_load(
    model: nn.Module,
    loaded: set[str],
    cache_dtype: str,
    *,
    require_calibrated_speculative_draft: bool = False,
    require_calibrated_target: bool = False,
) -> None:
    if cache_dtype not in ("fp8", "fp8_e4m3"):
        return
    # The dedicated PLE process builds the complete model structure on meta but
    # intentionally streams only the PLE subtree from the checkpoint. It never
    # executes QSA forward; the GPU workers own and validate the main KV cache.
    if is_offload_process():
        return
    qsa_modules = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, Qwen4ExpQSAAttention)
    }
    required_scales = {
        f"{name}.{kind}_scale" for name in qsa_modules for kind in ("k", "v")
    }
    missing_scales = required_scales - loaded
    if require_calibrated_target and missing_scales:
        raise ValueError(
            "Automatically selected QSA E4M3 requires complete calibrated "
            "K/V scales; refusing to start. Missing: "
            + ", ".join(sorted(missing_scales))
        )
    if require_calibrated_speculative_draft and missing_scales:
        raise ValueError(
            "QSA E4M3 speculative draft scale overlay is incomplete; refusing "
            "to use unit scales after qualification showed invalid proposals. "
            "Provide calibrated draft K/V scales or keep the draft cache in "
            "FP16. Loaded "
            f"{len(required_scales) - len(missing_scales)}/"
            f"{len(required_scales)} draft K/V scales. Missing: "
            + ", ".join(sorted(missing_scales))
        )
    missing_scales = _validate_qsa_e4m3_scale_load(required_scales, loaded, cache_dtype)
    if not missing_scales:
        logger.info_once(
            "QSA E4M3 calibrated scale gate passed: loaded %d/%d K/V scales.",
            len(required_scales),
            len(required_scales),
        )
    for name, module in qsa_modules.items():
        uncovered = any(f"{name}.{kind}_scale" in missing_scales for kind in ("k", "v"))
        if uncovered:
            module.adopt_default_kv_scales()
        else:
            module.validate_loaded_kv_scales()


# The checkpoint keeps down and injection projections separate; runtime packs
# them into adjacent logical shards of one MergedColumnParallelLinear.
_HC_WEIGHTS_MAPPER = WeightsMapper(
    orig_to_new_stacked={
        "hyper_connection.input_mix_weight_down.weight": (
            "hyper_connection.input_mix_weight_down_block_inject.weight",
            0,
        ),
        "hyper_connection.block_inject_weight.weight": (
            "hyper_connection.input_mix_weight_down_block_inject.weight",
            1,
        ),
    }
)

# An encoder-only instance that prunes video loads the text embedding table
# for the timestamp and vision marker tokens.
MARKER_EMBED_WEIGHTS_MAPPER = WeightsMapper(
    orig_to_new_prefix={
        "language_model.model.embed_tokens.": "marker_embed_tokens.",
    }
)

_QWEN3_5_WEIGHTS_MAPPER = WeightsMapper(
    orig_to_new_stacked={
        ".q_proj": (".qkv_proj", "q"),
        ".k_proj": (".qkv_proj", "k"),
        ".v_proj": (".qkv_proj", "v"),
        ".mlp.gate_proj": (".mlp.gate_up_proj", 0),
        ".mlp.up_proj": (".mlp.gate_up_proj", 1),
        ".shared_expert.gate_proj": (".shared_expert.gate_up_proj", 0),
        ".shared_expert.up_proj": (".shared_expert.gate_up_proj", 1),
        ".in_proj_qkv": (".in_proj_qkvz", (0, 1, 2)),
        ".in_proj_z": (".in_proj_qkvz", 3),
        ".in_proj_b": (".in_proj_ba", 0),
        ".in_proj_a": (".in_proj_ba", 1),
    }
)


def kv_bytes_per_token(model_config, num_kv_heads: int, cache_dtype: str) -> int:
    """K and V bytes per token, sized as ``Platform._align_hybrid_block_size``
    sizes an attention page."""
    dtype = (
        model_config.dtype
        if cache_dtype == "auto"
        else STR_DTYPE_TO_TORCH_DTYPE[cache_dtype]
    )
    return FullAttentionSpec(
        block_size=1,
        num_kv_heads=num_kv_heads,
        head_size=model_config.get_head_size(),
        dtype=dtype,
        # The first INT8 format keeps the E4M3 token grid.
        kv_quant_mode=get_kv_quant_mode(
            "auto" if cache_dtype == "int8" else cache_dtype
        ),
    ).page_size_bytes


def compact_aux_hidden_state(
    value: torch.Tensor, dtype: torch.dtype | None
) -> torch.Tensor:
    """Apply a drafter's projection dtype to a captured state as
    ``EagleModelMixin._maybe_add_hidden_state`` does: only to shrink storage."""
    if dtype is not None and torch.finfo(dtype).bits < 8 * value.element_size():
        return value.to(dtype)
    return value


def _gather_aux_hidden_state(state: torch.Tensor, num_tokens: int) -> torch.Tensor:
    if state.element_size() == 1:
        # NCCL on SM70 can gather bytes without interpreting FP8 payloads.
        return sp_all_gather(state.view(torch.uint8))[:num_tokens].view(state.dtype)
    return sp_all_gather(state)[:num_tokens]


def hc_stream_mean(hidden_states: torch.Tensor, hc_count: int) -> torch.Tensor:
    """Reduce a multi-stream ``[T, hc_count * H]`` state to ``[T, H]``.

    DFlash-family drafters trained on Qwen3.8-Flash-Next take the plain mean of
    the hyper-connection streams of a completed layer (the incoai DFlash2
    capture contract), not the learned contraction of the next HC module.
    The reduction accumulates in FP32 and returns the input dtype.
    """
    return (
        hidden_states.unflatten(-1, (hc_count, -1))
        .mean(dim=-2, dtype=torch.float32)
        .to(hidden_states.dtype)
    )


class Qwen4ExpSparseMoeBlock(Qwen3NextSparseMoeBlock):
    """Qwen3Next MoE with Qwen4Exp HC validation."""

    _sm70_moe_shared_up: torch.Tensor | None

    def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
        parallel_config = vllm_config.parallel_config
        if parallel_config.use_sequence_parallel_moe:
            raise NotImplementedError(
                "Qwen4Exp HC does not support sequence-parallel MoE"
            )
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        config = vllm_config.model_config.hf_text_config
        self.n_shared_experts = int(config.shared_expert_intermediate_size > 0)
        # Qwen3Next loads expert tensors manually in this private tree, so its
        # FusedMoE does not receive the mapping required by AutoWeightsLoader.
        # Qwen4Exp uses recursive loading and must attach that mapping here.
        self.experts.expert_mapping = fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.n_routed_experts,
            num_redundant_experts=self.n_redundant_experts,
            include_fused=True,
        )
        self._sm70_moe_decode_name: str | None = None
        if sm70_moe_decode.is_candidate(
            self, vllm_config
        ) or sm70_moe_decode.is_fp8_candidate(self, vllm_config):
            self._sm70_moe_decode_name = prefix
            self.register_buffer("_sm70_moe_shared_up", None, persistent=False)
            vllm_config.compilation_config.static_forward_context[prefix] = self

    def forward(
        self, hidden_states: torch.Tensor, *, reduce_results: bool = True
    ) -> torch.Tensor:
        if self._sm70_moe_decode_name is not None and (
            reduce_results or envs.VLLM_SM70_QWEN4_HC_ALLREDUCE_COMBINE
        ):
            # Unreduced output goes to the HC module that fuses the TP sum.
            return torch.ops.vllm.qwen4_sm70_moe_decode(
                hidden_states, self._sm70_moe_decode_name, reduce_results
            )
        return super().forward(hidden_states, reduce_results=reduce_results)

    def reserve_capture_workspace(self) -> None:
        if self._sm70_moe_decode_name is not None:
            sm70_moe_decode.reserve_capture_workspace(self)

    def refresh_derived_weights(self) -> None:
        if self._sm70_moe_decode_name is not None:
            sm70_moe_decode.refresh_shared_up(self)


class Qwen4ExpDecoderLayer(nn.Module):
    _sm70_hc_ll = False
    _sm70_hc_ll_attn_partial = False
    _sm70_hc_ar = False

    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_type: str,
        prefix: str = "",
        topk_indices_buffer: torch.Tensor | None = None,
        dcp_local_indices_buffer: torch.Tensor | None = None,
        dcp_partial_output_buffer: torch.Tensor | None = None,
        dcp_partial_lse_buffer: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config

        self.config = config
        self.layer_type = layer_type
        self.layer_idx = extract_layer_index(prefix)
        if vllm_config.parallel_config.use_sequence_parallel_moe:
            raise NotImplementedError(
                "Qwen4Exp HC does not support sequence-parallel MoE"
            )
        self.ple: Qwen4ExpPLELayer | None = None
        ple_layer_ids = config.ple_layer_ids
        if (self.layer_idx + 1) in ple_layer_ids:
            ple_layer_ids_sorted = sorted(set(ple_layer_ids))
            ple_dense_layer_id_map = {
                abs_id: idx for idx, abs_id in enumerate(ple_layer_ids_sorted)
            }
            ple_dense_layer_id = ple_dense_layer_id_map[self.layer_idx + 1]
            self.ple = Qwen4ExpPLELayer(
                config,
                vllm_config=vllm_config,
                layer_idx=self.layer_idx,
                ple_dense_layer_id=ple_dense_layer_id,
                prefix=f"{prefix}.ple",
            )

        if layer_type == "linear_attention":
            self.linear_attn = QwenGatedDeltaNetAttention(
                config,
                vllm_config=vllm_config,
                prefix=f"{prefix}.linear_attn",
                gqa_interleaved_layout=False,
            )
        elif layer_type == "full_attention":
            use_qsa = getattr(config, "indexer_n_heads", None) is not None
            if not use_qsa:
                self.self_attn = Qwen3NextAttention(
                    config,
                    model_config=model_config,
                    cache_config=cache_config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.self_attn",
                )
            else:
                self.self_attn = Qwen4ExpQSAAttention(
                    vllm_config=vllm_config,
                    config=config,
                    layer_id=self.layer_idx,
                    quant_config=quant_config,
                    prefix=f"{prefix}.self_attn",
                    topk_indices_buffer=topk_indices_buffer,
                    dcp_local_indices_buffer=dcp_local_indices_buffer,
                    dcp_partial_output_buffer=dcp_partial_output_buffer,
                    dcp_partial_lse_buffer=dcp_partial_lse_buffer,
                )
        else:
            raise ValueError(f"Invalid layer_type {layer_type}")

        mlp_only_layers = getattr(config, "mlp_only_layers", [])
        num_experts = getattr(config, "num_experts", 0) or 0
        absolute_layer_id = self.layer_idx + 1
        is_moe_layer = self.layer_idx not in mlp_only_layers and (
            num_experts > 0 and absolute_layer_id % config.decoder_sparse_step == 0
        )
        if is_moe_layer:
            self.mlp = Qwen4ExpSparseMoeBlock(
                vllm_config=vllm_config, prefix=f"{prefix}.mlp"
            )
        else:
            self.mlp = Qwen3NextMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
            )

        hc_config = HyperConnectionConfig(
            hc_count=config.hc_count,
            hidden_size=config.hidden_size,
            params_dtype=model_config.dtype,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        self.attn_hyper_connection = GatedResidual(
            hc_config,
            prefix=maybe_prefix(prefix, "attn_hyper_connection"),
        )
        self.mlp_hyper_connection = GatedResidual(
            hc_config,
            prefix=maybe_prefix(prefix, "mlp_hyper_connection"),
        )
        self.hc_count = config.hc_count
        self._sm70_hc_ll = (
            config.hc_count == 4
            and config.hidden_size == 2560
            and config.hc_lowrank == 320
            and model_config.dtype == torch.float16
            and get_tp_hc_ll() is not None
        )
        # Reuse the row-parallel projection's local-output contract. QSA's
        # earlier DCP collectives and GDN's opaque forward are unchanged.
        self._sm70_hc_ll_attn_partial = False
        if self._sm70_hc_ll:
            if layer_type == "linear_attention":
                projection = self.linear_attn.out_proj
            else:
                projection = self.self_attn.o_proj
            if projection.reduce_results:
                projection.reduce_results = False
                self._sm70_hc_ll_attn_partial = True
        # Qwen4-35B-A3B on the TP4 push all-reduce: block outputs reach the
        # next HC module unreduced, and it fuses the reduction with its
        # combine and RMSNorm.
        self._sm70_hc_ar = (
            envs.VLLM_SM70_QWEN4_HC_ALLREDUCE_COMBINE
            and not self._sm70_hc_ll
            and config.hc_count == 4
            and config.hidden_size == 2048
            and model_config.dtype == torch.float16
            and get_tp_group().world_size == 4
        )
        # Set by Qwen4ExpModel when a drafter conditions on the state entering
        # this layer, i.e. the completed output of the previous layer.
        self.aux_hidden_state_tap = False
        # The drafter reads that state as this layer's attention block input
        # (the "hc_block_input" contract) instead of the stream mean.
        self.aux_hidden_state_block_input = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor | HCTensorParallelPartial | None,
        prev_injection: torch.Tensor | None,
        positions: torch.Tensor,
        *,
        input_ids: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
        aux_hidden_states: list[torch.Tensor] | None = None,
        hc_sp: bool = False,
        ple_offload_io: tuple | None = None,
        dual_moe_partials: bool = False,
        row_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | HCTensorParallelPartial, torch.Tensor]:
        attn_hc = self.attn_hyper_connection
        hc_kwargs = {"hc_sp": True} if hc_sp else {}
        peer_prefill = hc_sp and get_tp_hc_prefill_peer() is not None
        tap = aux_hidden_states is not None and self.aux_hidden_state_tap
        hc_ar = self._sm70_hc_ar and not hc_sp and use_sm70_decode_graph_semantics()
        attn_partial = hc_ar and row_indices is None
        if self.ple is not None:
            # PLE adds directly to the multi-stream state, so pending HC state
            # must be materialized before the addition.
            if prev_block_output is not None and prev_injection is not None:
                hidden_states = attn_hc.combine(
                    hidden_states, prev_block_output, prev_injection, **hc_kwargs
                )
                prev_block_output = prev_injection = None
            if tap and not self.aux_hidden_state_block_input:
                # The previous layer's output, before this layer's PLE term.
                assert aux_hidden_states is not None
                aux_hidden_states.append(hc_stream_mean(hidden_states, self.hc_count))
                tap = False

            if input_ids is None or query_start_loc is None or ngram_context is None:
                raise RuntimeError("PLE inputs were not prepared")
            hidden_states = hidden_states + self.ple(
                hidden_states,
                input_ids,
                query_start_loc,
                ngram_context,
                ple_offload_io=ple_offload_io,
                **hc_kwargs,
            )

        # Fuse a pending combine with this HC module's mix when possible.
        if prev_block_output is not None and prev_injection is not None:
            hidden_states, block_input, injection = attn_hc.combine_and_mix(
                hidden_states, prev_block_output, prev_injection, **hc_kwargs
            )
        else:
            hidden_states, block_input, injection = attn_hc.mix(
                hidden_states, **hc_kwargs
            )
        if tap:
            # combine_and_mix returns the materialized multi-stream state of the
            # previous layer; reading it adds no work to the target path.
            assert aux_hidden_states is not None
            if self.aux_hidden_state_block_input:
                local = (
                    sp_shard(block_input)
                    if hc_sp and attn_hc._sm70_hc_prefill_gathers
                    else block_input
                )
                local_copy = (
                    torch.ops.vllm.sm70_clone_after_hc_ag(local)
                    if peer_prefill and attn_hc._sm70_hc_prefill_gathers
                    else local.clone()
                )
                aux_hidden_states.append(local_copy)
            else:
                aux_hidden_states.append(hc_stream_mean(hidden_states, self.hc_count))

        if hc_sp:
            if not attn_hc._sm70_hc_prefill_gathers:
                block_input = sp_all_gather(block_input)
            block_input = block_input[: positions.shape[-1]]

        if row_indices is not None:
            # Single-layer MTP uses all rows for cache writes, then only
            # the sampled rows need the attention residual and MLP.
            attn_out = self.self_attn(
                hidden_states=block_input,
                positions=positions,
                output=None,
                row_indices=row_indices,
            )
            hidden_states = hidden_states.index_select(0, row_indices)
            assert injection is not None
            injection = injection.index_select(0, row_indices)
        elif self.layer_type == "linear_attention":
            use_direct_attention_output = peer_prefill or (
                envs.VLLM_SM70_TP4_LONG_PREFILL_FUSED_NORM
                and torch.compiler.is_compiling()
            )
            attn_buffer = (
                None if use_direct_attention_output else torch.empty_like(block_input)
            )
            projected_attn_out = self.linear_attn(
                hidden_states=block_input,
                output=attn_buffer,
                **({"defer_tp_reduce": True} if hc_sp or attn_partial else {}),
            )
            if use_direct_attention_output:
                if projected_attn_out is None:
                    raise RuntimeError(
                        "SM70 TP4 fused prefill requires a direct GDN output"
                    )
                attn_out = projected_attn_out
            else:
                assert attn_buffer is not None
                attn_out = attn_buffer
        elif self.layer_type == "full_attention":
            if (
                peer_prefill
                and attn_hc._sm70_hc_prefill_gathers
                and not isinstance(self.self_attn, Qwen4ExpQSAAttention)
            ):
                block_input = torch.ops.vllm.sm70_clone_after_hc_ag(block_input)
            attn_out = self.self_attn(
                hidden_states=block_input,
                positions=positions,
                output=None,
                **({"reduce_results": False} if hc_sp or attn_partial else {}),
            )
        else:
            raise ValueError("Invalid layer_type")

        mlp_hc = self.mlp_hyper_connection
        pending_attn: torch.Tensor | HCTensorParallelPartial = attn_out
        if hc_sp:
            pending_attn = (
                HCTensorParallelPartial(attn_out)
                if peer_prefill
                else sp_reduce_scatter(attn_out, dynamic_pad=True)
            )
        elif self._sm70_hc_ll_attn_partial or attn_partial:
            pending_attn = HCTensorParallelPartial(attn_out)
        hidden_states, block_input, injection = mlp_hc.combine_and_mix(
            hidden_states, pending_attn, injection, **hc_kwargs
        )
        if hc_sp:
            if not mlp_hc._sm70_hc_prefill_gathers:
                block_input = sp_all_gather(block_input)
            block_input = block_input[: positions.shape[-1]]
        if (
            peer_prefill
            and isinstance(self.mlp, Qwen4ExpSparseMoeBlock)
            and getattr(self.mlp.shared_expert, "_sm70_hc_prefill_shared_weight", None)
            is not None
        ):
            runner = self.mlp.experts.runner
            assert isinstance(runner, MoERunner)
            expert_input, router_logits = self.mlp._prepare_expert_inputs(block_input)
            shared, routed = runner.forward_tp_partials(expert_input, router_logits)
            # A prestaged routed tensor already includes shared. The HC consumer
            # sees both dependencies and skips adding shared again.
            mlp_out = HCTensorParallelPartial(routed, shared)
        else:
            if (
                peer_prefill
                and mlp_hc._sm70_hc_prefill_gathers
                and not isinstance(self.mlp, Qwen4ExpSparseMoeBlock)
            ):
                block_input = torch.ops.vllm.sm70_clone_after_hc_ag(block_input)
            mlp_out = self._forward_mlp(
                block_input,
                defer_tp_reduce=hc_sp or self._sm70_hc_ll or hc_ar,
                dual_moe_partials=dual_moe_partials and not hc_sp,
            )
        if hc_sp:
            if isinstance(mlp_out, HCTensorParallelPartial):
                if not peer_prefill:
                    mlp_out = sp_reduce_scatter(mlp_out.value, dynamic_pad=True)
            else:
                mlp_out = sp_shard(mlp_out, dynamic_pad=True)
        return hidden_states, mlp_out, injection

    def _forward_mlp(
        self,
        block_input: torch.Tensor,
        *,
        defer_tp_reduce: bool,
        dual_moe_partials: bool = False,
    ) -> torch.Tensor | HCTensorParallelPartial:
        mlp = self.mlp
        if defer_tp_reduce and isinstance(mlp, Qwen4ExpSparseMoeBlock):
            runner = mlp.experts.runner
            if isinstance(runner, MoERunner) and runner.can_defer_tp_reduce():
                if dual_moe_partials and runner.shared_experts is not None:
                    # Hand routed and shared outputs to HC separately; its
                    # native reduction sums both partials.
                    hidden_states, router_logits = mlp._prepare_expert_inputs(
                        block_input
                    )
                    return HCTensorParallelPartial(
                        *runner.forward_tp_partials(hidden_states, router_logits)
                    )
                return HCTensorParallelPartial(mlp(block_input, reduce_results=False))
        return mlp(block_input)


def _prepare_sm70_hcx(config: VllmConfig, layers: Iterable[nn.Module]) -> None:
    """Pack HCX seams and the top-1 exchange after checkpoint weights load."""
    ll = get_tp_hc_ll()
    compilation = config.compilation_config
    mode = compilation.cudagraph_mode
    if ll is None or not (
        mode.separate_routine() and mode.decode_mode() == CUDAGraphMode.FULL
    ):
        logger.info_once(
            "SM70 HCX/Top1X requires admitted NVLink HC LL and a separate "
            "FULL decode graph."
        )
        return

    from .sm70_hcx import Sm70HcxRuntime, pack_down, pack_up

    static = compilation.static_forward_context
    decoder = [layer for layer in layers if isinstance(layer, Qwen4ExpDecoderLayer)]
    by_index = {layer.layer_idx: layer for layer in decoder}
    seams = []
    for layer in decoder if config.kernel_config.sm70_hcx else ():
        # Attention partial entering this layer's MLP HC. Qwen4-35B-A3B hands
        # it over on the TP4 push all-reduce route (_sm70_hc_ar).
        if layer._sm70_hc_ll_attn_partial or layer._sm70_hc_ar:
            seams.append(
                (f"qwen4exp.hcx.attn.{layer.layer_idx}", layer.mlp_hyper_connection)
            )
        # Previous layer's MoE partial entering this layer's attention HC. A PLE
        # consumer materializes the pending combine before its attention HC.
        producer = by_index.get(layer.layer_idx - 1)
        if (
            producer is not None
            and (producer._sm70_hc_ll or producer._sm70_hc_ar)
            and layer.ple is None
            and isinstance(producer.mlp, Qwen4ExpSparseMoeBlock)
            and producer.mlp.experts.runner.can_defer_tp_reduce()
        ):
            seams.append(
                (f"qwen4exp.hcx.moe.{producer.layer_idx}", layer.attn_hyper_connection)
            )
    for name, module in seams:
        down = module.input_mix_weight_down_block_inject.weight.detach()
        up = module.input_mix_weight_up.weight.detach()
        module.register_buffer("_hcx_down", pack_down(down, ll.rank), persistent=False)
        module.register_buffer("_hcx_up", pack_up(up, ll.rank), persistent=False)
        module._sm70_hcx_name = name
        static[name] = module
    if not seams and not config.kernel_config.sm70_top1x:
        return
    ll.hcx = Sm70HcxRuntime(get_tp_group().cpu_group, ll.device, ll.rank)
    ll.hcx.top1_enabled = config.kernel_config.sm70_top1x
    config.kernel_config.sm70_hcx_active = bool(seams)
    if seams:
        logger.info_once(
            "SM70 HCX prepared %d HC seams (uniform FULL, M=1..8).", len(seams)
        )
    if ll.hcx.top1_enabled:
        logger.info_once("SM70 Top1X prepared.")


class Qwen4ExpMixtureOfExperts(MixtureOfExperts):
    """Expose Qwen4Exp routed experts through vLLM's EPLB protocol."""

    def set_moe_parameters(self, layers: Iterable[nn.Module]) -> None:
        self.moe_layers = []
        self.moe_mlp_layers = []
        example_moe = None
        for layer in layers:
            if isinstance(layer, Qwen4ExpDecoderLayer) and isinstance(
                layer.mlp, Qwen4ExpSparseMoeBlock
            ):
                example_moe = layer.mlp
                self.moe_mlp_layers.append(layer.mlp)
                self.moe_layers.append(layer.mlp.experts)

        self.num_moe_layers = len(self.moe_layers)
        if example_moe is None:
            self.num_expert_groups = 0
            self.num_shared_experts = 0
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_routed_experts = 0
            self.num_redundant_experts = 0
            return

        self.num_expert_groups = 1
        self.num_shared_experts = example_moe.n_shared_experts
        self.num_logical_experts = example_moe.n_logical_experts
        self.num_physical_experts = example_moe.n_physical_experts
        self.num_local_physical_experts = example_moe.n_local_physical_experts
        self.num_routed_experts = example_moe.n_routed_experts
        self.num_redundant_experts = example_moe.n_redundant_experts

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for moe in self.moe_mlp_layers:
            moe.n_physical_experts = num_physical_experts
            moe.n_local_physical_experts = num_local_physical_experts
            moe.n_redundant_experts = self.num_redundant_experts
            moe.experts.update_expert_map()


_QWEN4EXP_DYNAMIC_ARG_DIMS: dict[str, int | list[int] | dict[int, str]] = {
    "input_ids": 0,
    "positions": -1,
    "intermediate_tensors": 0,
    "inputs_embeds": 0,
    "query_start_loc": 0,
    "ngram_context": 0,
    "deepstack_input_embeds": 0,
}


@support_torch_compile(dynamic_arg_dims=_QWEN4EXP_DYNAMIC_ARG_DIMS)
class Qwen4ExpModel(nn.Module, EagleModelMixin):
    hf_to_vllm_mapper = _QWEN3_5_WEIGHTS_MAPPER | _HC_WEIGHTS_MAPPER
    _sm70_hc_moe_dual_partial = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        self.config = config
        self._kv_cache_dtype = vllm_config.cache_config.cache_dtype
        self.num_redundant_experts = (
            vllm_config.parallel_config.eplb_config.num_redundant_experts
        )
        self.vocab_size = config.vocab_size
        self._qsa_layer_ids = frozenset(
            layer_idx
            for layer_idx, layer_type in enumerate(config.layer_types)
            if layer_type == "full_attention"
            and getattr(config, "indexer_n_heads", None) is not None
        )
        topk_indices_buffer: torch.Tensor | None = None
        dcp_local_indices_buffer: torch.Tensor | None = None
        dcp_partial_output_buffer: torch.Tensor | None = None
        dcp_partial_lse_buffer: torch.Tensor | None = None
        if self._qsa_layer_ids:
            topk_indices_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                int(config.indexer_budget) + int(config.indexer_compress_ratio) - 1,
                dtype=torch.int32,
            )
            # QSA layers execute serially and consume their selected indices
            # before the next layer overwrites them, so one model-level
            # workspace is sufficient for every QSA layer.
            self.topk_indices_buffer = topk_indices_buffer
            if vllm_config.parallel_config.decode_context_parallel_size == 2:
                max_tokens, width = topk_indices_buffer.shape
                dcp_local_indices_buffer = torch.empty(
                    max_tokens, width, dtype=torch.int32
                )
                gathered_heads = (
                    int(config.num_attention_heads)
                    // vllm_config.parallel_config.tensor_parallel_size
                    * 2
                )
                dcp_partial_output_buffer = torch.empty(
                    max_tokens,
                    gathered_heads,
                    int(config.head_dim),
                    dtype=torch.float32,
                )
                dcp_partial_lse_buffer = torch.empty(
                    max_tokens, gathered_heads, dtype=torch.float32
                )
                self.dcp_local_indices_buffer = dcp_local_indices_buffer
                self.dcp_partial_output_buffer = dcp_partial_output_buffer
                self.dcp_partial_lse_buffer = dcp_partial_lse_buffer
        self.embed_tokens = VocabParallelEmbedding(self.vocab_size, config.hidden_size)

        def get_layer(prefix: str) -> Qwen4ExpDecoderLayer:
            layer_idx = extract_layer_index(prefix)
            return Qwen4ExpDecoderLayer(
                vllm_config,
                layer_type=config.layer_types[layer_idx],
                prefix=prefix,
                topk_indices_buffer=topk_indices_buffer,
                dcp_local_indices_buffer=dcp_local_indices_buffer,
                dcp_partial_output_buffer=dcp_partial_output_buffer,
                dcp_partial_lse_buffer=dcp_partial_lse_buffer,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers, get_layer, prefix=f"{prefix}.layers"
        )
        self._sm70_hc_moe_dual_partial = (
            vllm_config.kernel_config.sm70_hc_moe_dual_partial
        )
        intermediate_size = config.hidden_size * config.hc_count
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], intermediate_size
        )

        self.hyper_connection_mixer: GatedResidual | None
        if get_pp_group().is_last_rank:
            hc_config = HyperConnectionConfig(
                hc_count=config.hc_count,
                hidden_size=config.hidden_size,
                params_dtype=vllm_config.model_config.dtype,
                hc_lowrank=config.hc_lowrank,
                rms_norm_eps=config.rms_norm_eps,
                hc_per_branch_norm=True,
            )
            self.hyper_connection_mixer = GatedResidual(
                hc_config,
                use_combine=False,
                prefix=maybe_prefix(prefix, "hyper_connection_mixer"),
            )
        else:
            self.hyper_connection_mixer = None

        spec_config = vllm_config.speculative_config
        # MTP HC multi-stream outputs: when speculative method=="mtp" and the
        # model uses HC with hc_count>1, retain the pre-final-mixer multi-stream
        # hidden state [T, hc_count*H] so the MTP drafter can feed a real
        # multi-stream backbone hidden on its first step (scheme A). Derived
        # purely from config (NOT node identity) so P/D nodes stay consistent.
        needs_mtp_hidden = (
            spec_config is not None
            and getattr(spec_config, "method", None) == "mtp"
            and get_pp_group().is_last_rank
        )
        if needs_mtp_hidden:
            self._mtp_hidden_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                config.hc_count * config.hidden_size,
                dtype=vllm_config.model_config.dtype,
            )
        else:
            self._mtp_hidden_buffer = None
        # With a prefill lane the store goes through an opaque op (fixed at
        # trace time): the compiled graph would otherwise bake in the main
        # runner's buffer, which the lane must not write.
        self._mtp_hidden_store_op = prefill_lane_chunk_tokens(vllm_config) > 0
        self._aux_hidden_state_final = False
        self._aux_hidden_state_block_input = (
            qwen4_exp_dflash_feature_contract(vllm_config.speculative_config)
            == "hc_block_input"
        )

    def _set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        """Select layer boundaries whose HC-mean state is returned as aux.

        Boundary ``b`` is the completed output of layer ``b - 1`` (the vLLM
        EAGLE-3 / DFlash convention after the ``+1`` applied to a drafter's
        ``target_layer_ids``). The state is read where the pending combine of
        layer ``b - 1`` is materialized, inside layer ``b``; boundary
        ``num_hidden_layers`` is read at the final mixer.
        """
        layers = tuple(int(layer) for layer in layers)
        num_layers = int(self.config.num_hidden_layers)
        if list(layers) != sorted(set(layers)):
            raise ValueError(
                "Qwen4Exp aux hidden-state layers must be strictly increasing, "
                f"got {layers}"
            )
        for boundary in layers:
            if not 1 <= boundary <= num_layers:
                raise ValueError(
                    f"Qwen4Exp aux hidden-state boundary {boundary} is outside "
                    f"[1, {num_layers}]"
                )
            owner = min(boundary, num_layers - 1)
            if not self.start_layer <= owner < self.end_layer:
                raise ValueError(
                    f"Qwen4Exp aux hidden-state boundary {boundary} is not on "
                    "this pipeline stage"
                )
            if boundary == num_layers and not get_pp_group().is_last_rank:
                raise ValueError(
                    "the final Qwen4Exp aux boundary requires the last PP rank"
                )
            if boundary == num_layers and self._aux_hidden_state_block_input:
                raise ValueError(
                    "the final Qwen4Exp aux boundary has no attention block; "
                    "hc_block_input cannot read it"
                )
        self.aux_hidden_state_layers = layers
        for layer_idx in range(self.start_layer, self.end_layer):
            self.layers[layer_idx].aux_hidden_state_tap = layer_idx in layers
            self.layers[
                layer_idx
            ].aux_hidden_state_block_input = self._aux_hidden_state_block_input
        self._aux_hidden_state_final = num_layers in layers

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        deepstack_input_embeds: IntermediateTensors | None = None,
        ple_offload_io: tuple | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        # Keep the compiled signature unchanged: AOT compilation binds
        # keyword-only parameters without their defaults.
        return self._forward_layout(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            query_start_loc,
            ngram_context,
            deepstack_input_embeds,
            ple_offload_io,
            hc_sp=False,
        )

    def _forward_layout(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        deepstack_input_embeds: IntermediateTensors | None = None,
        ple_offload_io: tuple | None = None,
        *,
        hc_sp: bool,
    ) -> torch.Tensor | IntermediateTensors:
        num_tokens = positions.shape[-1]
        hc_kwargs = {"hc_sp": True} if hc_sp else {}
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                if input_ids is None:
                    raise ValueError("input_ids or inputs_embeds is required")
                hidden_states = self.embed_input_ids(input_ids)
            if hc_sp:
                hidden_states = sp_shard(hidden_states, dynamic_pad=True)
            hidden_states = hidden_states.repeat(1, self.config.hc_count)
        else:
            if intermediate_tensors is None:
                raise ValueError("pipeline stage requires intermediate tensors")
            hidden_states = intermediate_tensors["hidden_states"]

        block_output = None
        injection = None
        last_layer = None
        aux_hidden_states: list[torch.Tensor] | None = None
        aux_kwargs: dict[str, list[torch.Tensor]] = {}
        if self.aux_hidden_state_layers:
            # Only a DFlash-family target passes the list; the MTP and
            # no-speculation call is unchanged.
            aux_hidden_states = []
            aux_kwargs["aux_hidden_states"] = aux_hidden_states
        moe_kwargs = (
            {"dual_moe_partials": True}
            if self._sm70_hc_moe_dual_partial
            and not hc_sp
            and use_sm70_decode_graph_semantics()
            else {}
        )
        for layer_idx, layer in islice(
            enumerate(self.layers), self.start_layer, self.end_layer
        ):
            last_layer = layer
            hidden_states, block_output, injection = layer(
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                ple_offload_io=ple_offload_io,
                **aux_kwargs,
                **hc_kwargs,
                **moe_kwargs,
            )
            if deepstack_input_embeds is not None and layer_idx < len(
                deepstack_input_embeds
            ):
                deepstack_embed = deepstack_input_embeds[
                    f"deepstack_input_embeds_{layer_idx}"
                ]
                if hc_sp:
                    deepstack_embed = sp_shard(deepstack_embed, dynamic_pad=True)
                deepstack_embed = (
                    deepstack_embed.unsqueeze(-2)
                    .expand(
                        *deepstack_embed.shape[:-1],
                        self.config.hc_count,
                        self.config.hidden_size,
                    )
                    .flatten(-2)
                )
                # Deepstack is an external addition to the materialized
                # multi-stream state and therefore terminates delayed combine.
                hidden_states = layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection, **hc_kwargs
                )
                block_output = None
                injection = None
                hidden_states = hidden_states + deepstack_embed

        if not get_pp_group().is_last_rank:
            # PP transports one tensor, not the delayed HC tuple. Materialize
            # with the HC module that produced the pending injection.
            if last_layer is not None and block_output is not None:
                hidden_states = last_layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
            return IntermediateTensors({"hidden_states": hidden_states})

        # The final mixer consumes the last pending combine and returns both
        # the sampled single stream and the materialized multi-stream state.
        final_mixer = self.hyper_connection_mixer
        assert final_mixer is not None
        multi_hidden, sample_hidden_states, _ = final_mixer.combine_and_mix(
            hidden_states, block_output, injection, **hc_kwargs
        )
        if aux_hidden_states is not None and self._aux_hidden_state_final:
            aux_hidden_states.append(hc_stream_mean(multi_hidden, self.config.hc_count))
        if self._mtp_hidden_buffer is not None:
            # Capture the pre-final-mixer multi-stream hidden state
            # [T, hc_count*H] for the MTP drafter (zero extra compute:
            # this tensor is needed by the final mixer regardless).
            if hc_sp:
                packed = sp_all_gather(
                    torch.cat((sample_hidden_states, multi_hidden), dim=-1)
                )[:num_tokens]
                sample_hidden_states, multi_hidden = packed.split(
                    (sample_hidden_states.shape[-1], multi_hidden.shape[-1]), dim=-1
                )
                sample_hidden_states = sample_hidden_states.contiguous()
            if self._mtp_hidden_store_op:
                torch.ops.vllm.qwen4exp_store_mtp_hidden(
                    self._mtp_hidden_buffer, multi_hidden
                )
            else:
                self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)
        elif hc_sp:
            sample_hidden_states = sp_all_gather(sample_hidden_states)[:num_tokens]
        if aux_hidden_states is not None:
            if len(aux_hidden_states) != len(self.aux_hidden_state_layers):
                raise RuntimeError(
                    f"Qwen4Exp captured {len(aux_hidden_states)} aux hidden states "
                    f"for boundaries {self.aux_hidden_state_layers}"
                )
            if self.aux_hidden_state_dtype is not None:
                aux_hidden_states = [
                    compact_aux_hidden_state(state, self.aux_hidden_state_dtype)
                    for state in aux_hidden_states
                ]
            if hc_sp:
                aux_hidden_states = [
                    _gather_aux_hidden_state(state, num_tokens)
                    for state in aux_hidden_states
                ]
            return sample_hidden_states, aux_hidden_states
        return sample_hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        weights = (
            (
                _remap_qsa_cache_scale_name(name, self._qsa_layer_ids),
                weight,
            )
            for name, weight in weights
        )
        weights = maybe_fuse_shared_experts(
            weights,
            n_routed_experts=getattr(self.config, "num_experts", 0) or 0,
            n_shared_experts=1,
            ckpt_prefix="mlp.shared_expert",
        )
        # Non-persistent PLE state rebuilt in __init__; skip any ckpt
        # column for them.
        skip_substrs = [
            "hashstats_",
            "token_lookup",
            "hyper_connection_mixer.block_inject_weight",
        ]
        if not get_pp_group().is_last_rank:
            # The final hyper-connection mixer only exists on the last
            # pipeline rank (see __init__); other ranks must skip its
            # checkpoint tensors instead of failing the load.
            skip_substrs.append("hyper_connection_mixer.")
        loader = AutoWeightsLoader(
            self,
            skip_substrs=skip_substrs,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(
            weights,
            mapper=self.hf_to_vllm_mapper,
        )
        kernel_config = self.vllm_config.kernel_config
        if kernel_config.sm70_hcx or kernel_config.sm70_top1x:
            _prepare_sm70_hcx(self.vllm_config, self.layers)
        return loaded


@support_torch_compile(dynamic_arg_dims=_QWEN4EXP_DYNAMIC_ARG_DIMS)
class _Qwen4ExpDecodeGraphModel(nn.Module):
    """Second compiled view of a Qwen4Exp backbone with shared parameters."""

    def __init__(
        self,
        *,
        target_model: Qwen4ExpModel,
        vllm_config: VllmConfig,
    ) -> None:
        super().__init__()
        # This is a non-owning view. Registering the target as a child would
        # duplicate every checkpoint key and runtime-state traversal.
        object.__setattr__(self, "_target_model", target_model)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        deepstack_input_embeds: IntermediateTensors | None = None,
        ple_offload_io: tuple | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self._target_model.forward(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            query_start_loc,
            ngram_context,
            deepstack_input_embeds,
            ple_offload_io,
        )


class _Qwen4ExpHcSpView(nn.Module):
    """Shared-weight prefill view with sequence-parallel HC and PLE."""

    def __init__(
        self,
        *,
        target_model: Qwen4ExpModel,
        vllm_config: VllmConfig,
    ) -> None:
        super().__init__()
        # This is a non-owning view. Registering the target as a child would
        # duplicate every checkpoint key and runtime-state traversal.
        object.__setattr__(self, "_target_model", target_model)

    def _view_forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        deepstack_input_embeds: IntermediateTensors | None = None,
        ple_offload_io: tuple | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self._target_model._forward_layout(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            query_start_loc,
            ngram_context,
            deepstack_input_embeds,
            ple_offload_io,
            hc_sp=True,
        )


# Each compiled view defines its own forward: the compile wrapper runs a view
# by swapping in its compiled code as its class's forward.__code__, and the
# main path and the prefill lane run their views at the same time. A shared
# forward would let one thread run the other's graph (and the AOT cache key,
# made from the forward's qualified name, would be shared too).


@support_torch_compile(
    dynamic_arg_dims=_QWEN4EXP_DYNAMIC_ARG_DIMS, compile_prefix="qwen4exp_hc_sp"
)
class _Qwen4ExpHcSpModel(_Qwen4ExpHcSpView):
    """The main path's compiled sequence-parallel view. Traced with the main
    TP group, so it may bake in the HC prefill peer path."""

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        deepstack_input_embeds: IntermediateTensors | None = None,
        ple_offload_io: tuple | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self._view_forward(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            query_start_loc,
            ngram_context,
            deepstack_input_embeds,
            ple_offload_io,
        )


@support_torch_compile(
    dynamic_arg_dims=_QWEN4EXP_DYNAMIC_ARG_DIMS,
    compile_prefix="qwen4exp_hc_sp_lane",
)
class _Qwen4ExpHcSpLaneModel(_Qwen4ExpHcSpView):
    """The prefill lane's own compiled sequence-parallel view. The lane's
    warm-up traces it on the lane thread, under the lane's TP group, which
    has no HC prefill peer: its reduce-scatters and all-gathers are the
    generic ones the lane routes to its own communicator. Its own cache
    namespace keeps it from loading the main path's graph."""

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        deepstack_input_embeds: IntermediateTensors | None = None,
        ple_offload_io: tuple | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self._view_forward(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            query_start_loc,
            ngram_context,
            deepstack_input_embeds,
            ple_offload_io,
        )


def _make_qwen38_decode_compile_config(vllm_config: VllmConfig) -> VllmConfig:
    """Build a small-shape compiler config without copying model state."""
    decode_config = copy.copy(vllm_config)
    decode_config.scheduler_config = copy.copy(vllm_config.scheduler_config)
    decode_config.compilation_config = copy.copy(vllm_config.compilation_config)

    compilation_config = decode_config.compilation_config
    compilation_config.compilation_time = 0.0
    capture_sizes = compilation_config.cudagraph_capture_sizes or [1]
    max_decode_tokens = max(capture_sizes)
    decode_config.scheduler_config.max_num_batched_tokens = max_decode_tokens
    compilation_config.compile_ranges_endpoints = [max_decode_tokens]
    compilation_config.compile_sizes = []
    compilation_config.cache_dir = ""
    compilation_config.local_cache_dir = ""
    compilation_config.traced_files = set()
    return decode_config


class Qwen4ExpForCausalLM(
    nn.Module,
    HasInnerState,
    SupportsLoRA,
    SupportsMRoPE,
    SupportsPP,
    SupportsEagle3,
    Qwen4ExpMixtureOfExperts,
    IsHybrid,
):
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
        "input_mix_weight_down_block_inject": [
            "input_mix_weight_down",
            "block_inject_weight",
            "_input_mix_padding",
        ],
    }
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={"model.language_model.": "model."}
    )
    requires_raw_input_tokens = True
    _hc_sp_model: _Qwen4ExpHcSpModel
    # Built by prepare_hc_sp_lane_model for the prefill lane.
    _hc_sp_lane_model: _Qwen4ExpHcSpLaneModel

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self._qsa_scale_gate_at_this_level = prefix == ""
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.quant_config = vllm_config.quant_config
        self.config = config
        self.scheduler_config = vllm_config.scheduler_config
        if vllm_config.cache_config.mamba_cache_mode == "all":
            raise NotImplementedError(
                "Qwen4Exp currently does not support 'all' prefix caching, "
                "please use '--mamba-cache-mode=align' instead"
            )
        self.model = Qwen4ExpModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (  # type: ignore[method-assign]
            self.model.make_empty_intermediate_tensors
        )
        self.set_moe_parameters(self.model.layers)
        enable_qwen4_exp_low_latency_gemm(self, self.model_config.dtype)
        enable_qwen38_sm70_fp16_gemv(
            self, self.model_config.dtype, self.vllm_config, target_qsa=True
        )
        enable_qwen38_sm70_fp16_fused_hc(
            self, self.model_config.dtype, self.vllm_config
        )
        object.__setattr__(self, "_sm70_decode_graph_model", None)
        object.__setattr__(self, "_sm70_target_head", None)

    def prepare_sm70_bounded_target_head(self) -> None:
        # The first hook after process_weights_after_loading on the target.
        from .sm70_fp16_gemv import prepare_qwen4_sm70_qpn8_inputs

        prepare_qwen4_sm70_qpn8_inputs(self, self.vllm_config)
        if not self.vllm_config.kernel_config.sm70_mtp_bounded_target_head:
            return
        from .sm70_bounded_target_head import prepare_mtp_bounded_target_head

        object.__setattr__(
            self,
            "_sm70_target_head",
            prepare_mtp_bounded_target_head(self.lm_head, self.vllm_config),
        )

    def prepare_hc_sp_model(self) -> None:
        if (
            self.config.hidden_size == 2048
            and self.config.hc_count == 4
            and self.model_config.dtype == torch.float16
        ):
            communicator = get_tp_group().device_communicator
            if isinstance(communicator, CudaCommunicator):
                communicator.prepare_sm70_hc_prefill_peer(
                    self.scheduler_config.max_num_batched_tokens
                )
                if (
                    communicator.sm70_hc_prefill_peer is not None
                    and self.vllm_config.lora_config is None
                ):
                    for module in self.model.modules():
                        if isinstance(module, GatedResidual):
                            module.prepare_sm70_hc_prefill_projection()
                    if self.vllm_config.kernel_config.sm70_skinny_pf_prefill:
                        self._prepare_hc_sp_shared_experts()
        config = self._hc_sp_compile_config()
        with set_current_vllm_config(config):
            backbone = _Qwen4ExpHcSpModel(target_model=self.model, vllm_config=config)
        object.__setattr__(self, "_hc_sp_model", backbone)

    def prepare_hc_sp_lane_model(
        self, graph_sizes: Sequence[int] = ()
    ) -> CompilationConfig:
        """Build the prefill lane's sequence-parallel view after
        prepare_hc_sp_model; the lane's warm-up compiles it. Returns the
        view's compile configuration, which its graph wrappers hold.

        ``graph_sizes``: the forward sizes the lane captures as piecewise
        CUDA graphs. The view is then split at attention and at the lane
        group's out-variant collectives (the functional ones are not
        splitting points: a collective missing its out variant gets captured,
        which the lane's peer-copy collectives refuse)."""
        config = self._hc_sp_compile_config()
        if graph_sizes:
            compilation = config.compilation_config
            compilation.cudagraph_mode = CUDAGraphMode.PIECEWISE
            # A new list: the copy shares the main configuration's.
            compilation.splitting_ops = [
                *CompilationConfig._attention_ops,
                "vllm::all_reduce_out",
                "vllm::reduce_scatter_out",
                "vllm::all_gather_out",
            ]
            compilation.cudagraph_capture_sizes = sorted(graph_sizes)
            compilation.max_cudagraph_capture_size = max(graph_sizes)
        with set_current_vllm_config(config):
            backbone = _Qwen4ExpHcSpLaneModel(
                target_model=self.model, vllm_config=config
            )
        object.__setattr__(self, "_hc_sp_lane_model", backbone)
        return config.compilation_config

    def release_hc_sp_lane_model(self) -> None:
        """Drop the lane's view once the lane has stopped: its compile hook
        would keep it alive. Its compile time stays counted, with the main
        path's view."""
        view = self.__dict__.get("_hc_sp_lane_model")
        if view is None:
            return
        self._hc_sp_model.vllm_config.compilation_config.compilation_time += (
            view.vllm_config.compilation_config.compilation_time
        )
        view.cleanup()
        del self.__dict__["_hc_sp_lane_model"]

    def _hc_sp_compile_config(self) -> VllmConfig:
        config = copy.copy(self.vllm_config)
        config.compilation_config = copy.copy(config.compilation_config)
        compilation = config.compilation_config
        compilation.compilation_time = 0.0
        compilation.cudagraph_mode = CUDAGraphMode.NONE
        compilation.cudagraph_capture_sizes = []
        compilation.max_cudagraph_capture_size = 0
        compilation.compile_ranges_endpoints = [
            self.scheduler_config.max_num_batched_tokens
        ]
        compilation.compile_sizes = []
        compilation.cache_dir = ""
        compilation.local_cache_dir = ""
        compilation.traced_files = set()
        return config

    def _prepare_hc_sp_shared_experts(self) -> None:
        from vllm.model_executor.layers.fused_moe.experts.skinny_sm70_moe import (
            Nvfp4SkinnySm70Experts,
        )
        from vllm.model_executor.layers.quantization.modelopt import (
            ModelOptNvFp4FusedMoE,
        )

        for layer in self.model.layers:
            mlp = getattr(layer, "mlp", None)
            if not isinstance(mlp, Qwen4ExpSparseMoeBlock) or mlp.shared_expert is None:
                continue
            runner = mlp.experts.runner
            quant_method = mlp.experts.quant_method
            if (
                isinstance(runner, MoERunner)
                and runner.can_defer_tp_reduce()
                and runner.routed_scaling_factor == 1.0
                and runner.routed_output_transform is None
                and isinstance(quant_method, ModelOptNvFp4FusedMoE)
                and quant_method.moe_kernel is not None
                and not quant_method.mk_can_overlap_shared_experts
                and type(quant_method.moe_kernel.fused_experts)
                is Nvfp4SkinnySm70Experts
            ):
                mlp.shared_expert.prepare_sm70_hc_prefill_shared_weight()

    def prepare_sm70_decode_graph_model(self) -> bool:
        """Create the shared-weight decode compiler just before graph capture."""
        if not envs.VLLM_SM70_QWEN38_DUAL_COMPILE:
            return False
        if self._sm70_decode_graph_model is None:
            decode_config = _make_qwen38_decode_compile_config(self.vllm_config)
            with set_current_vllm_config(decode_config):
                decode_model = _Qwen4ExpDecodeGraphModel(
                    target_model=self.model,
                    vllm_config=decode_config,
                )
            object.__setattr__(self, "_sm70_decode_graph_model", decode_model)
            logger.info_once(
                "Prepared shared-weight SM70 Qwen3.8 decode compiler for token "
                "range [1, %d]; large prefill keeps its independent graph.",
                decode_config.scheduler_config.max_num_batched_tokens,
            )
        return True

    def get_specialized_compilation_time(self) -> float:
        total = 0.0
        for name in ("_hc_sp_model", "_hc_sp_lane_model", "_sm70_decode_graph_model"):
            model = getattr(self, name, None)
            if model is not None:
                total += model.vllm_config.compilation_config.compilation_time
        return total

    @staticmethod
    def get_model_state_cls():
        from .model_state import Qwen4ExpModelState

        return Qwen4ExpModelState

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        *,
        hc_sp: bool = False,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        # Forward kwargs unchanged so the runner's _maybe_add_ngram_kwargs
        # path (query_start_loc / ngram_context) reaches Qwen4ExpModel.
        backbone: Qwen4ExpModel | _Qwen4ExpHcSpView = self.model
        if hc_sp:
            from vllm.v1.lane.scope import in_lane

            backbone = self._hc_sp_model
            if in_lane():
                backbone = self._hc_sp_lane_model
            owner = get_tp_hc_prefill_peer()
            if owner is not None:
                with hc_prefill_peer_context(owner):
                    return backbone(
                        input_ids,
                        positions,
                        intermediate_tensors,
                        inputs_embeds,
                        **kwargs,
                    )
        elif envs.VLLM_SM70_QWEN38_DUAL_COMPILE and is_sm70_decode_graph_compiling():
            decode_backbone = self._sm70_decode_graph_model
            if decode_backbone is None:
                raise RuntimeError(
                    "SM70 Qwen3.8 decode graph compiler was not prepared"
                )
            backbone = decode_backbone
        return backbone(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            **kwargs,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    @classmethod
    def get_ple_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.short_conv_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
        )

    @classmethod
    def get_ple_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int]]:
        hf_config = vllm_config.model_config.hf_text_config
        conv_kernel_size = hf_config.ple_conv_kernel_size
        short_conv_dilation = hf_config.ngram_size
        conv_state_len = (conv_kernel_size - 1) * short_conv_dilation
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        hc_count = hf_config.hc_count
        hc_hidden_size = hf_config.hidden_size * hc_count
        return MambaStateShapeCalculator.short_conv_state_shape(
            tp_world_size=1,
            intermediate_size=hc_hidden_size,
            conv_kernel=conv_state_len + 1,
            num_spec=num_spec,
        )

    @classmethod
    def get_gdn_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, torch.dtype]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_gdn_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_text_config
        tp_size = parallel_config.tensor_parallel_size
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            tp_size,
            hf_config.linear_num_key_heads,
            hf_config.linear_num_value_heads,
            hf_config.linear_key_head_dim,
            hf_config.linear_value_head_dim,
            hf_config.linear_conv_kernel_dim,
            num_spec,
        )

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, torch.dtype]:
        return cls.get_gdn_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
        return cls.get_gdn_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    @classmethod
    def get_mamba_state_copy_funcs(
        cls,
        mamba_types: set[MambaAttentionBackendEnum],
    ) -> MambaStateCopyFuncsByType:
        copy_funcs_by_type = {
            MambaAttentionBackendEnum.GDN_ATTN: cls.get_mamba_state_copy_func(),
            MambaAttentionBackendEnum.SHORT_CONV: (
                MambaStateCopyFuncCalculator.short_conv_state_copy_func()
            ),
        }
        missing_types = mamba_types - copy_funcs_by_type.keys()
        assert not missing_types, f"missing state copy funcs for {missing_types}"
        return {
            mamba_type: copy_funcs_by_type[mamba_type] for mamba_type in mamba_types
        }

    @classmethod
    def get_kv_block_size_multiple(cls, vllm_config: VllmConfig) -> int:
        """Each DCP rank holds ``block_size // dcp`` slots of the sharded main
        K/V, so the block size must keep that share kernel-block aligned."""
        return vllm_config.parallel_config.decode_context_parallel_size

    @classmethod
    def get_kv_block_size_alignment(cls, vllm_config: VllmConfig) -> int | None:
        """Block multiple a DFlash drafter cache needs, else ``None``.

        The drafter's sliding-window cache shares main-KV owner slots: its block
        is a 16-token-aligned divisor of the target block whose page fits one
        slot (``_fit_csa_linear_auxiliary_specs``). A drafter token takes
        ``ratio`` main-KV tokens of bytes, so the target block must split into
        ``ratio`` such divisors; otherwise only tiny drafter blocks fit (DCP1
        picks 1616 = 16 * 101 for a four-token draft).
        """
        from vllm.v1.core.kv_cache_utils import CSA_LINEAR_DRAFTER_BLOCK_ALIGNMENT

        spec = vllm_config.speculative_config
        if spec is None or not spec.use_dflash():
            return None
        draft = spec.draft_model_config
        target = vllm_config.model_config
        draft_bytes = kv_bytes_per_token(
            draft,
            draft.get_num_kv_heads(spec.draft_parallel_config),
            dflash_draft_cache_dtype(vllm_config),
        )
        main_bytes = kv_bytes_per_token(
            target,
            target.get_num_kv_heads(vllm_config.parallel_config),
            vllm_config.cache_config.cache_dtype,
        )
        return CSA_LINEAR_DRAFTER_BLOCK_ALIGNMENT * cdiv(draft_bytes, main_bytes)

    @classmethod
    def get_mamba_specs_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[MambaSpec, ...]:
        """Return all MambaSpecs for this model (GDN layers + PLE layer).

        The PLE layer uses a separate short_conv MambaSpec whose page_size_bytes
        may exceed the GDN spec; callers should take the maximum.
        """
        return (
            MambaSpec(
                shapes=cls.get_gdn_mamba_state_shape_from_config(vllm_config),
                dtypes=cls.get_gdn_mamba_state_dtype_from_config(vllm_config),
                block_size=-1,
            ),
            MambaSpec(
                shapes=cls.get_ple_mamba_state_shape_from_config(vllm_config),
                dtypes=cls.get_ple_mamba_state_dtype_from_config(vllm_config),
                block_size=-1,
                tp_replicated=True,
            ),
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        head = self._sm70_target_head
        return self.logits_processor.get_top_tokens(
            self.lm_head if head is None else head, hidden_states
        )

    def get_topk_tokens_and_logits(
        self, hidden_states: torch.Tensor, top_k: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.logits_processor.get_topk_tokens_and_logits(
            self.lm_head, hidden_states, top_k
        )

    def get_topk_tokens_and_logits_with_fallback(
        self, hidden_states: torch.Tensor, top_k: int
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[], torch.Tensor | None] | None]:
        return self.logits_processor.get_topk_tokens_and_logits_with_fallback(
            self.lm_head, hidden_states, top_k
        )

    def get_mtp_target_topk_with_fallback(
        self, hidden_states: torch.Tensor, top_k: int
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[], torch.Tensor | None] | None]:
        return self.get_topk_tokens_and_logits_with_fallback(hidden_states, top_k)

    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        buf = self.model._mtp_hidden_buffer
        if buf is None:
            return None
        return scoped_buffer(buf, "mtp_hidden", buf)

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        positions = torch.arange(len(input_tokens), dtype=torch.long)
        return positions.unsqueeze(0).expand(3, -1), 0

    def map_checkpoint_weight(self, name: str) -> bool:
        # Under direct I/O the PLE table (47 GiB for Flash-Next) would be read
        # whole into anonymous memory, though each rank uses only its rows and
        # the disk tier serves the rest from the mapped checkpoint.
        return is_ple_checkpoint_shard(name)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(
            self,
            skip_substrs=["mtp."],
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
        if self._qsa_scale_gate_at_this_level:
            _finalize_qsa_e4m3_scale_load(
                self,
                loaded,
                self.model._kv_cache_dtype,
                require_calibrated_target=(
                    self.vllm_config.kernel_config.qsa_auto_e4m3_active
                ),
            )
        return loaded


# Out-of-the-box image budget: 1024 x 1024 in area, against the checkpoint's
# 16,777,216 pixels. An explicit max_pixels or size.longest_edge replaces it.
DEFAULT_IMAGE_MAX_PIXELS = 1024 * 1024
# Out-of-the-box video budget, all frames together: the profiles' 8 frames of
# about 0.5 MP each (about 2,048 tokens), against the checkpoint's 25,165,824
# pixels (12,288 tokens). It sizes the startup encoder profile, so it does not
# apply when the operator turns video resizing off.
DEFAULT_VIDEO_MAX_PIXELS = 4 * 1024 * 1024


class Qwen4ExpProcessingInfo(Qwen3VLProcessingInfo):
    def get_hf_config(self) -> Qwen4ExpConfig:
        return self.ctx.get_hf_config(Qwen4ExpConfig)

    def video_frame_cap(self) -> tuple[int, int] | None:
        """The sampled frame count and the tokens each frame may take.

        The video processor shares the pixel budget among the frames it gets,
        so a video with fewer frames than ``num_frames`` would get larger
        frames, and an odd count is padded by one frame after resizing: such a
        video could exceed the startup estimate. Capping each frame at the
        budget's share for ``num_frames`` keeps every video within it. An
        operator ``max_video_tokens`` (top level: the processor reads it only
        when built) or ``cap_pixels_per_frame`` wins. None when no frame count
        is configured, resizing or the cap is off, or ``max_video_tokens`` is
        in ``videos_kwargs``, where it keeps the processor's own value.
        """
        mm_config = self.ctx.model_config.get_multimodal_config()
        frames = (mm_config.media_io_kwargs.get("video") or {}).get("num_frames")
        operator: Mapping[str, Any] = mm_config.mm_processor_kwargs or {}
        videos: Mapping[str, Any] = operator.get("videos_kwargs") or {}

        def configured(key: str) -> Any:
            return videos.get(key, operator.get(key))

        if (
            not frames
            or frames < 1
            or configured("do_resize") is False
            or configured("cap_pixels_per_frame") is False
            or "max_video_tokens" in videos
        ):
            return None
        tokens = operator.get("max_video_tokens")
        if tokens is None:
            budget = DEFAULT_VIDEO_MAX_PIXELS
            for scope in (operator, videos):
                size = scope.get("size") or {}
                budget = scope.get("max_pixels", size.get("longest_edge", budget))
            vision_config = self.get_hf_config().vision_config
            factor = vision_config.patch_size * vision_config.spatial_merge_size
            tokens = max(1, budget // frames // factor**2)
        return frames, tokens

    def get_hf_processor(self, **kwargs: object) -> Qwen3VLProcessor:
        # The per-frame token limit is read when the processor is built.
        if (cap := self.video_frame_cap()) is not None:
            kwargs.setdefault("cap_pixels_per_frame", True)
            kwargs.setdefault("max_video_tokens", cap[1])
        return super().get_hf_processor(**kwargs)

    def _merge_and_resolve_mm_processor_kwargs(
        self,
        mm_kwargs: Mapping[str, object],
    ) -> dict[str, Any]:
        merged = super()._merge_and_resolve_mm_processor_kwargs(mm_kwargs)
        operator = super()._merge_and_resolve_mm_processor_kwargs({})
        processor = self.get_hf_processor()
        apply_default_max_pixels(
            merged,
            operator,
            "images_kwargs",
            processor.image_processor.size,
            DEFAULT_IMAGE_MAX_PIXELS,
            "Qwen4Exp image",
        )
        if (operator.get("videos_kwargs") or {}).get(
            "do_resize", processor.video_processor.do_resize
        ):
            apply_default_max_pixels(
                merged,
                operator,
                "videos_kwargs",
                processor.video_processor.size,
                DEFAULT_VIDEO_MAX_PIXELS,
                "Qwen4Exp video",
            )
        return merged

    def get_image_size_with_most_features(
        self, max_pixels: int | None = None
    ) -> ImageSize:
        if max_pixels is None:
            images = self._merge_and_resolve_mm_processor_kwargs({})["images_kwargs"]
            if not images.get(
                "do_resize", self.get_hf_processor().image_processor.do_resize
            ):
                # Without resizing, the image processor neither scales nor
                # checks the image, so only the media loader's limits bound
                # it. 0 disables a loader limit; with both disabled, use the
                # checkpoint's own max_pixels, not the configured one.
                max_pixels = (
                    envs.VLLM_MAX_IMAGE_PIXELS
                    or envs.VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES // 4
                    or self.get_hf_processor(max_pixels=None).image_processor.size[
                        "longest_edge"
                    ]
                )
        return super().get_image_size_with_most_features(max_pixels)

    def get_max_image_tokens(self) -> int:
        vision_config = self.get_hf_config().vision_config
        factor = vision_config.patch_size * vision_config.spatial_merge_size
        size = self.get_image_size_with_most_features()
        return size.width * size.height // factor**2


class Qwen4ExpDummyInputsBuilder(Qwen3VLDummyInputsBuilder):
    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: Mapping[str, BaseDummyOptions],
    ) -> MultiModalDataDict:
        data = super().get_dummy_mm_data(seq_len, mm_counts, mm_options)
        info = self.info
        assert isinstance(info, Qwen4ExpProcessingInfo)
        if not mm_counts.get("video") or (cap := info.video_frame_cap()) is None:
            return data
        # With frames capped, a video takes the most tokens at the configured
        # frame count, not at two large frames.
        frames, tokens = cap
        vision_config = info.get_hf_config().vision_config
        factor = vision_config.patch_size * vision_config.spatial_merge_size
        size = info.get_image_size_with_most_features(max_pixels=tokens * factor**2)
        video = self._get_dummy_videos(
            width=size.width,
            height=size.height,
            num_frames=frames,
            num_videos=mm_counts["video"],
        )
        return {**data, "video": video}


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=Qwen4ExpProcessingInfo,
    dummy_inputs=Qwen4ExpDummyInputsBuilder,
)
class Qwen4ExpForConditionalGeneration(
    Qwen3_5ForConditionalGeneration,
    HasInnerState,
    Qwen4ExpMixtureOfExperts,
):
    """Qwen3-VL vision tower backed by the Qwen4Exp language model."""

    requires_raw_input_tokens = True

    packed_modules_mapping = Qwen3_5ForConditionalGeneration.packed_modules_mapping | {
        "input_mix_weight_down_block_inject": [
            "input_mix_weight_down",
            "block_inject_weight",
            "_input_mix_padding",
        ]
    }

    @staticmethod
    def get_model_state_cls():
        from .model_state import Qwen4ExpModelState

        return Qwen4ExpModelState

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        nn.Module.__init__(self)
        config: Qwen4ExpConfig = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config
        if multimodal_config is None:
            raise ValueError(
                "Qwen4ExpForConditionalGeneration requires multimodal_config"
            )

        self.config = config
        self.model_config = vllm_config.model_config
        self.multimodal_config = multimodal_config
        self.language_model_only = multimodal_config.language_model_only
        self.encoder_only = vllm_config.is_encoder_only
        self.skip_vision_tower = (
            self.language_model_only or vllm_config.is_ec_consumer_only
        )
        if self.language_model_only:
            self.use_data_parallel = False
            self.is_multimodal_pruning_enabled = False
            self.video_pruning_method = None
            self.video_pruning_rate = 0.0
            self._tokenizer = None
        else:
            self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
            self._tokenizer = cached_tokenizer_from_config(vllm_config.model_config)
            self.video_pruning_rate = multimodal_config.video_pruning_rate
            self.is_multimodal_pruning_enabled = (
                multimodal_config.is_multimodal_pruning_enabled()
            )

        if self.skip_vision_tower:
            self.visual = StageMissingLayer("vision_tower")
            self._tower_model_names = []
        else:
            with self._mark_tower_model(vllm_config, {"image", "video"}):
                self.visual = Qwen3_VisionTransformer(
                    config.vision_config,
                    norm_eps=config.text_config.rms_norm_eps,
                    quant_config=quant_config,
                    prefix=maybe_prefix(prefix, "visual"),
                )

        self.use_deepstack = (
            not self.language_model_only
            and bool(getattr(config.vision_config, "deepstack_visual_indexes", []))
            and (
                vllm_config.is_ec_consumer_only
                or not isinstance(self.visual, StageMissingLayer)
            )
        )
        self.deepstack_num_level = (
            len(config.vision_config.deepstack_visual_indexes)
            if self.use_deepstack
            else 0
        )
        self.visual_dim = config.vision_config.out_hidden_size
        self.multiscale_dim = self.visual_dim * self.deepstack_num_level

        if self.encoder_only:
            self.language_model = StageMissingLayer("language_model")
            self._language_model_names = ["language_model"]
            if self.is_multimodal_pruning_enabled:
                # Pruned video output includes timestamp and vision markers.
                self.marker_embed_tokens = VocabParallelEmbedding(
                    config.text_config.vocab_size, config.text_config.hidden_size
                )
                self.hf_to_vllm_mapper = (
                    self.hf_to_vllm_mapper | MARKER_EMBED_WEIGHTS_MAPPER
                )
            return

        if self.use_deepstack:
            self.deepstack_input_embeds = [
                torch.zeros(
                    vllm_config.scheduler_config.max_num_batched_tokens,
                    config.text_config.hidden_size,
                )
                for _ in range(self.deepstack_num_level)
            ]
            self.deepstack_input_embeds_num_tokens = 0

        with self._mark_language_model(vllm_config):
            self.language_model = Qwen4ExpForCausalLM(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )

        self.make_empty_intermediate_tensors = (  # type: ignore[method-assign]
            self.language_model.make_empty_intermediate_tensors
        )
        if not get_pp_group().is_first_rank and self.use_deepstack:
            assert self.language_model.model.start_layer >= len(
                config.vision_config.deepstack_visual_indexes
            ), (
                "start_layer should be greater than or equal to "
                "len(deepstack_visual_indexes)"
            )
        self.set_moe_parameters(self.language_model.model.layers)

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self._embed_text_input_ids(
            input_ids,
            self.language_model.embed_input_ids,
            is_multimodal=is_multimodal,
        )
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds
        if self.language_model_only:
            raise ValueError(
                "Qwen4Exp language_model_only does not accept multimodal embeddings"
            )

        is_multimodal = _require_is_multimodal(is_multimodal)
        if self.use_deepstack:
            deepstack_input_embeds, multimodal_embeddings = (
                self._compute_deepstack_embeds(
                    inputs_embeds=inputs_embeds,
                    multimodal_embeddings=multimodal_embeddings,
                    is_multimodal=is_multimodal,
                )
            )
        else:
            deepstack_input_embeds = None

        inputs_embeds = _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )
        if deepstack_input_embeds is not None:
            self._set_deepstack_input_embeds(deepstack_input_embeds)
        return inputs_embeds

    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        return self.language_model.get_mtp_target_hidden_states()

    def prepare_sm70_bounded_target_head(self) -> None:
        self.language_model.prepare_sm70_bounded_target_head()

    def get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.language_model.get_top_tokens(hidden_states)

    def get_mtp_target_topk_with_fallback(
        self, hidden_states: torch.Tensor, top_k: int
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[], torch.Tensor | None] | None]:
        return self.language_model.get_mtp_target_topk_with_fallback(
            hidden_states, top_k
        )

    def prepare_hc_sp_model(self) -> None:
        self.language_model.prepare_hc_sp_model()

    def prepare_hc_sp_lane_model(
        self, graph_sizes: Sequence[int] = ()
    ) -> CompilationConfig:
        return self.language_model.prepare_hc_sp_lane_model(graph_sizes)

    def release_hc_sp_lane_model(self) -> None:
        self.language_model.release_hc_sp_lane_model()

    def prepare_sm70_decode_graph_model(self) -> bool:
        """Forward decode compiler setup to the wrapped language model."""
        return self.language_model.prepare_sm70_decode_graph_model()

    def get_specialized_compilation_time(self) -> float:
        if self.encoder_only:
            return 0.0
        return self.language_model.get_specialized_compilation_time()

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        if intermediate_tensors is not None:
            inputs_embeds = None
        if inputs_embeds is not None and get_pp_group().is_first_rank:
            deepstack_input_embeds = self._get_deepstack_input_embeds(
                inputs_embeds.size(0)
            )
        else:
            deepstack_input_embeds = None

        hidden_states = self.language_model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            query_start_loc=kwargs.get("query_start_loc"),
            ngram_context=kwargs.get("ngram_context"),
            deepstack_input_embeds=deepstack_input_embeds,
            ple_offload_io=kwargs.get("ple_offload_io"),
            hc_sp=kwargs.get("hc_sp") is True,
        )
        if inputs_embeds is not None and get_pp_group().is_first_rank:
            self._clear_deepstack_input_embeds(inputs_embeds.size(0))
        return hidden_states

    def map_checkpoint_weight(self, name: str) -> bool:
        # Under direct I/O the PLE table (47 GiB for Flash-Next) would be read
        # whole into anonymous memory, though each rank uses only its rows and
        # the disk tier serves the rest from the mapped checkpoint.
        return is_ple_checkpoint_shard(name)

    def _is_encoder_weight(self, name: str) -> bool:
        mapped_name = self.hf_to_vllm_mapper._map_name(name)
        return mapped_name is not None and mapped_name.startswith(
            ("visual.", "marker_embed_tokens.")
        )

    @property
    def skip_checkpoint_weight(self) -> Callable[[str], bool] | None:
        if self.encoder_only:
            return lambda name: not self._is_encoder_weight(name)
        if self.skip_vision_tower and not self.language_model_only:
            return self._is_encoder_weight
        return None

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if self.encoder_only:
            weights = (pair for pair in weights if self._is_encoder_weight(pair[0]))
        loader = AutoWeightsLoader(
            self,
            skip_prefixes=["visual."] if self.skip_vision_tower else None,
            skip_substrs=["mtp."],
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
        if self.encoder_only:
            return loaded
        _finalize_qsa_e4m3_scale_load(
            self,
            loaded,
            self.language_model.model._kv_cache_dtype,
            require_calibrated_target=(
                self.language_model.vllm_config.kernel_config.qsa_auto_e4m3_active
            ),
        )
        return loaded

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, torch.dtype]:
        return Qwen4ExpForCausalLM.get_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(  # type: ignore[override]
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
        return Qwen4ExpForCausalLM.get_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return Qwen4ExpForCausalLM.get_mamba_state_copy_func()

    @classmethod
    def get_mamba_state_copy_funcs(
        cls,
        mamba_types: set[MambaAttentionBackendEnum],
    ) -> MambaStateCopyFuncsByType:
        return Qwen4ExpForCausalLM.get_mamba_state_copy_funcs(mamba_types)

    @classmethod
    def get_mamba_specs_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[MambaSpec, ...]:
        return Qwen4ExpForCausalLM.get_mamba_specs_from_config(vllm_config)

    @classmethod
    def get_kv_block_size_multiple(cls, vllm_config: VllmConfig) -> int:
        return Qwen4ExpForCausalLM.get_kv_block_size_multiple(vllm_config)

    @classmethod
    def get_kv_block_size_alignment(cls, vllm_config: VllmConfig) -> int | None:
        return Qwen4ExpForCausalLM.get_kv_block_size_alignment(vllm_config)


def _reserve_lane_buffers(model: nn.Module, max_tokens: int) -> None:
    """The lane's scratch its profile warm-up does not reach, created before
    memory profiling for chunks of up to ``max_tokens``: QSA attention
    scratch and workspaces (per stream: the lane calls this on each stream
    it prefills on), the GDN native prefill workspace and the skinny NVFP4
    MoE prefill workspace. A draft model with a KV-only prefill (all the
    lane runs of it) only needs its top-k buffers; the lane holds the MTP
    wrapper, which exposes it as ``supports_last_row_prefill`` (what the
    lane's admission check reads)."""
    kv_only = bool(getattr(model, "supports_last_row_prefill", False))
    for module in model.modules():
        if isinstance(module, Qwen4ExpQSAAttention):
            module.reserve_lane_buffers(max_tokens, kv_only=kv_only)
        elif isinstance(module, QwenGatedDeltaNetAttention) and not kv_only:
            module.reserve_lane_native_prefill_workspace(max_tokens)
        elif isinstance(module, FusedMoE) and not kv_only:
            kernel = module.quant_method.moe_kernel
            experts = kernel.fused_experts if kernel is not None else None
            if isinstance(experts, Nvfp4SkinnySm70Experts):
                experts.reserve_lane_prefill_workspace(
                    module.moe_config.hidden_dim,
                    module.w13_weight,
                    module.moe_config.experts_per_token,
                    module.activation,
                    max_tokens,
                )


# Shared state moved behind vllm.v1.lane.scope, so a prefill lane may run this
# model beside the main runner. QFN checkpoints load the multimodal wrapper;
# multimodal requests never go to the lane (scheduler), and a variant with
# deepstack layers is refused because they keep per-step buffers.
_QWEN4EXP_LANE_SCOPED = (
    "Qwen4ExpQSAAttention.topk_indices_buffer",
    "Qwen4ExpQSAAttention DCP2 workspaces",
    "nvfp4_sm70_moe raw-scale workspace and scale pointer tables",
    "Qwen4ExpModel._mtp_hidden_buffer (qwen4exp_store_mtp_hidden)",
    "Qwen4ExpNGramEmbedding.padded_buffer",
    "QSAIndexer.skip_topk",
    "flash_attn_v100 cu_seqlens cache key",
    "SharedExperts output slots",
    "QwenGatedDeltaNetAttention fused-norm z (_sm70_fused_norm_z)",
    "QwenGatedDeltaNetAttention deferred replay binding (_native_spec_replay)",
    "sm70_fp8 exact-dense and QPN8 FP8 dequant workspaces",
    "skinny NVFP4 MoE QPN prefill workspace (_SKINNY_PREFILL_WS)",
)
register_lane_support(
    Qwen4ExpForCausalLM, _QWEN4EXP_LANE_SCOPED, reserve=_reserve_lane_buffers
)
register_lane_support(
    Qwen4ExpForConditionalGeneration,
    _QWEN4EXP_LANE_SCOPED,
    reserve=_reserve_lane_buffers,
    unsupported=lambda model: (
        "deepstack visual layers keep per-step buffers"
        if getattr(model, "use_deepstack", False)
        else None
    ),
)


__all__ = [
    "Qwen4ExpDecoderLayer",
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpMixtureOfExperts",
    "Qwen4ExpModel",
    "Qwen4ExpSparseMoeBlock",
]


def qwen4exp_store_mtp_hidden(buf: torch.Tensor, hidden: torch.Tensor) -> None:
    """Copy the pre-mixer multi-stream hidden state for the MTP drafter.

    The main runner writes ``buf``; a prefill lane writes its own copy
    (vllm.v1.lane.scope), which get_mtp_target_hidden_states() returns there.
    """
    scoped_buffer(buf, "mtp_hidden", buf)[: hidden.shape[0]].copy_(hidden)


def qwen4exp_store_mtp_hidden_fake(buf: torch.Tensor, hidden: torch.Tensor) -> None:
    return None


direct_register_custom_op(
    op_name="qwen4exp_store_mtp_hidden",
    op_func=qwen4exp_store_mtp_hidden,
    mutates_args=["buf"],
    fake_impl=qwen4exp_store_mtp_hidden_fake,
)
