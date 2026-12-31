# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp weight-free QSA indexer."""

from __future__ import annotations

from typing import cast

import torch
from torch import nn

import vllm.envs as envs
from vllm._sm70_flashnext_prefill_ops import (
    hc_prefill_input_linear,
    maybe_fold_qsa_prefill_input,
)
from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding.mrope import triton_mrope
from vllm.transformers_utils.configs.qwen4_exp import (
    Qwen4ExpTextConfig,
)
from vllm.v1.kv_cache_interface import is_mtp_draft_prefix
from vllm.v1.lane.scope import scoped_get, scoped_set

from ..common.qsa_cache import (
    QSACompressedKeyCache,
    QSAForwardMetadata,
    QSAKeyStateCache,
    canonical_qsa_rope_positions,
    qsa_index_dcp_sharded,
)
from ..common.qsa_index_codec import QSA_INDEX_KEY_DIM
from .ops.qsa_pre_indexer import QSAMainPrepare, qsa_pre_indexer


def apply_qsa_rope(
    rotary_emb: nn.Module,
    positions: torch.Tensor,
    tensor: torch.Tensor,
) -> torch.Tensor:
    """Apply the main attention's exact 1D/MRoPE composition to QSA heads."""

    num_tokens, _, head_dim = tensor.shape
    rotary_dim = rotary_emb.rotary_dim
    cache = rotary_emb._match_cos_sin_cache_dtype(tensor)  # noqa: SLF001
    cos_sin = cache[positions]
    cos, sin = cos_sin.chunk(2, dim=-1)
    if positions.ndim == 2:
        shape = tensor.shape
        tensor, _ = triton_mrope(
            tensor.reshape(num_tokens, -1),
            tensor.new_empty((num_tokens, head_dim)),
            cos,
            sin,
            rotary_emb.mrope_section,
            head_dim,
            rotary_dim,
            rotary_emb.mrope_interleaved,
        )
        return tensor.reshape(shape)

    rotated = rotary_emb.apply_rotary_emb.forward_cuda(
        tensor[..., :rotary_dim],
        cos,
        sin,
    )
    return torch.cat((rotated, tensor[..., rotary_dim:]), dim=-1)


def _supports_fused_pre_indexer(
    rotary_emb: nn.Module,
    head_dim: int,
    num_kv_heads: int,
    compress_ratio: int,
) -> bool:
    rotary_dim = int(rotary_emb.rotary_dim)
    mrope_section = getattr(rotary_emb, "mrope_section", None)
    return (
        bool(getattr(rotary_emb, "is_neox_style", False))
        and (
            not mrope_section
            or (
                len(mrope_section) == 3
                and sum(mrope_section) == rotary_dim // 2
                and bool(getattr(rotary_emb, "mrope_interleaved", False))
            )
        )
        and head_dim == 128
        and rotary_dim == 64
        and num_kv_heads == 1
        and compress_ratio > 1
        and compress_ratio & (compress_ratio - 1) == 0
    )


class QSAIndexer(nn.Module):
    """Replicated Q/K projection plus paged, weight-free QSA selection.

    ``prefix`` must be the checkpoint's indexer prefix, normally
    ``model.layers.N.self_attn.indexer``.  Consequently the trainable names are
    ``index_qk_proj``, ``q_layernorm`` and ``k_layernorm`` under that prefix.
    """

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        rotary_emb: nn.Module,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if vllm_config.cache_config is None:
            raise ValueError("QSA requires a paged KV cache")
        if vllm_config.model_config.dtype not in (torch.float16, torch.bfloat16):
            raise NotImplementedError("Qwen4Exp QSA requires FP16 or BF16")

        self.layer_id = int(layer_id)
        self.index_n_heads = int(config.indexer_n_heads)
        self.index_kv_heads = int(config.indexer_kv_heads)
        self.index_head_dim = int(config.indexer_head_dim)
        self.token_topk = int(config.indexer_budget)
        self.compress_ratio = int(config.indexer_compress_ratio)
        self.rotary_emb = rotary_emb
        self.use_fused_pre_indexer = _supports_fused_pre_indexer(
            rotary_emb,
            self.index_head_dim,
            self.index_kv_heads,
            self.compress_ratio,
        )
        self.prefix = prefix
        # MTP step 0 selects the target-aligned rows; later steps reuse them
        # while continuing to update the QSA side cache.
        self._skip_topk = False
        self.shared_key_scoring = (
            vllm_config.kernel_config.sm70_qsa_shared_key
            or envs.VLLM_SM70_QSA_SHARED_KEY
        )
        self.fused_topk = vllm_config.kernel_config.sm70_qsa_fused_topk
        # ModelOpt mixed checkpoints can contain FP8 as well as NVFP4.
        quant = getattr(quant_config, "fallback", quant_config)
        quant_name = quant.get_name() if quant is not None else None
        nvfp4 = quant_name == "modelopt_fp4" or (
            quant_name == "modelopt_mixed"
            and any(
                ".mlp.experts" in name and info.get("quant_algo", "").upper() == "NVFP4"
                for name, info in getattr(quant, "quantized_layers", {}).items()
            )
        )
        parallel = vllm_config.parallel_config
        self.prefill_tp_group = None
        if (
            nvfp4
            and parallel.pipeline_parallel_size == 1
            and (parallel.tensor_parallel_size, parallel.decode_context_parallel_size)
            in ((4, 1), (4, 2), (2, 1))
            and parallel.prefill_context_parallel_size == 1
        ):
            from vllm.distributed.parallel_state import get_tp_group

            self.prefill_tp_group = get_tp_group()

        self.index_qk_proj = ReplicatedLinear(
            int(config.hidden_size),
            (self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.index_qk_proj" if prefix else "index_qk_proj",
        )
        self.q_layernorm = GemmaRMSNorm(
            self.index_head_dim,
            eps=float(getattr(config, "rms_norm_eps", 1e-6)),
        )
        self.k_layernorm = GemmaRMSNorm(
            self.index_head_dim,
            eps=float(getattr(config, "rms_norm_eps", 1e-6)),
        )

        cache_config = vllm_config.cache_config
        cache_prefix = f"{prefix}." if prefix else ""
        self.raw_key_cache = QSAKeyStateCache(
            head_size=self.index_head_dim,
            dtype=vllm_config.model_config.dtype,
            cache_rope_positions=vllm_config.model_config.uses_mrope,
            prefix=f"{cache_prefix}raw_key_cache",
            cache_config=cache_config,
            compress_ratio=self.compress_ratio,
            vllm_config=vllm_config,
        )
        index_dtype = vllm_config.model_config.dtype
        if (
            vllm_config.kernel_config.qsa_index_int8
            and index_dtype == torch.float16
            and self.index_head_dim == QSA_INDEX_KEY_DIM
        ):
            index_dtype = torch.int8
        self.compressed_key_cache = QSACompressedKeyCache(
            head_size=self.index_head_dim,
            dtype=index_dtype,
            compress_ratio=self.compress_ratio,
            prefix=f"{cache_prefix}compressed_key_cache",
            cache_config=cache_config,
            vllm_config=vllm_config,
        )
        if qsa_index_dcp_sharded(
            vllm_config, self.compressed_key_cache.prefix, self.compress_ratio
        ):
            from .ops.qsa import validate_qsa_index_dcp_shard_runtime

            validate_qsa_index_dcp_shard_runtime(self.token_topk // self.compress_ratio)

    @property
    def skip_topk(self) -> bool:
        """Reuse step-0 selections in later draft steps (per running forward)."""
        return bool(scoped_get(self, "_skip_topk", False))

    @skip_topk.setter
    def skip_topk(self, skip: bool) -> None:
        scoped_set(self, "_skip_topk", skip)

    @property
    def output_width(self) -> int:
        return self.token_topk + self.compress_ratio - 1

    def _metadata(
        self,
    ) -> tuple[QSAForwardMetadata, QSAForwardMetadata] | None:
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            return None
        raw = cast(QSAForwardMetadata, metadata[self.raw_key_cache.prefix])
        compressed = cast(
            QSAForwardMetadata, metadata[self.compressed_key_cache.prefix]
        )
        if raw.num_actual_tokens != compressed.num_actual_tokens:
            raise RuntimeError("QSA side-cache metadata token counts disagree")
        if not raw.logical_positions.is_cuda and (
            not torch.equal(raw.logical_positions, compressed.logical_positions)
        ):
            raise RuntimeError("QSA side-cache metadata positions disagree")
        return raw, compressed

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        out: torch.Tensor | None = None,
        select: bool = True,
        *,
        row_indices: torch.Tensor | None = None,
        main_prepare: QSAMainPrepare | None = None,
    ) -> torch.Tensor:
        """Write key caches and optionally select request-relative token indices."""

        metadata = self._metadata()
        if metadata is None:
            # Preserve step-0 indices when later MTP steps reuse the buffer.
            if self.skip_topk and out is not None:
                return out
            result = torch.full(
                (hidden_states.shape[0], self.output_width),
                -1,
                dtype=torch.int32,
                device=hidden_states.device,
            )
            if out is not None:
                out.copy_(result)
                return out
            return result

        from .ops.qsa import (
            qsa_compress_groups_with_ratio,
            qsa_select_paged_tokens,
            qsa_store_cache_rows,
        )

        raw_metadata, compressed_metadata = metadata
        num_tokens = raw_metadata.num_actual_tokens
        positions = positions[..., :num_tokens]

        folded = None
        if (
            2048 < num_tokens == hidden_states.shape[0] <= 16384
            and num_tokens % 8 == 0
            and self.use_fused_pre_indexer
            and self.prefill_tp_group is not None
            and self.prefill_tp_group.world_size == 4
            and (self.token_topk, self.compress_ratio) == (2048, 4)
            and select
            and not self.skip_topk
            and row_indices is None
            and compressed_metadata.index_dcp_world_size == 1
            and compressed_metadata.block_table.shape[0] == 1
        ):
            folded = maybe_fold_qsa_prefill_input(
                hidden_states, positions, self.index_qk_proj
            )
        q_positions = None
        if folded is not None:
            projected_q, raw_keys, q_positions = folded
        else:
            hidden_states = hidden_states[:num_tokens]
            if (
                hasattr(self.index_qk_proj, "_sm70_qsa_input_packed")
                and hidden_states.shape[-1] == self.index_qk_proj.output_size
            ):
                projected_qk = hidden_states
            else:
                projected_qk = hc_prefill_input_linear(
                    hidden_states, self.index_qk_proj
                )
            projected_q, raw_keys = projected_qk.split(
                (
                    self.index_n_heads * self.index_head_dim,
                    self.index_kv_heads * self.index_head_dim,
                ),
                dim=-1,
            )
        raw_key_state_cache = self.raw_key_cache
        compressed_key_cache = self.compressed_key_cache.kv_cache

        if self.use_fused_pre_indexer:
            q = projected_q.new_empty(
                projected_q.shape[0],
                self.index_n_heads,
                self.index_head_dim,
            )
            qsa_pre_indexer(
                projected_q,
                raw_keys,
                positions,
                self.rotary_emb.cos_sin_cache,
                self.q_layernorm.weight,
                self.k_layernorm.weight,
                self.q_layernorm.variance_epsilon,
                q,
                raw_key_state_cache.kv_cache,
                raw_metadata.slot_mapping,
                raw_metadata.block_table,
                raw_metadata.query_start_loc,
                raw_metadata.logical_positions,
                compressed_key_cache,
                compressed_metadata.slot_mapping,
                compressed_metadata.k_work_metadata,
                compress_ratio=self.compress_ratio,
                mrope_section=getattr(self.rotary_emb, "mrope_section", None),
                rope_pos_offset=(
                    raw_key_state_cache.rope_position_offset
                    if raw_key_state_cache.rope_position_cache is not None
                    else None
                ),
                q_positions=q_positions,
                main=main_prepare,
            )
        else:
            # The torch reference also works where FlashInfer's CuTe RMSNorm
            # is unsupported (including SM70). Keep the Gemma (1 + weight)
            # multiplier and normalization in FP32 until the final cast.
            q = projected_q.reshape(-1, self.index_n_heads, self.index_head_dim)
            q = cast(
                torch.Tensor,
                self.q_layernorm.forward_native(q.reshape(-1, self.index_head_dim)),
            ).reshape_as(q)
            q = apply_qsa_rope(self.rotary_emb, positions, q)

            raw_key_cache = raw_key_state_cache.key_cache
            rope_position_cache = raw_key_state_cache.rope_position_cache
            if rope_position_cache is None:
                position_rows = raw_metadata.logical_positions.view(-1, 1, 1).expand(
                    -1, 1, 3
                )
            else:
                position_rows = canonical_qsa_rope_positions(positions).to(
                    device=raw_key_cache.device
                )
            pooled, first_positions = qsa_compress_groups_with_ratio(
                raw_keys.reshape(-1, 1, self.index_head_dim),
                position_rows,
                raw_key_cache,
                raw_metadata.block_table,
                raw_metadata.token_to_req,
                raw_metadata.query_start_loc,
                raw_metadata.logical_positions,
                compressed_metadata.slot_mapping,
                self.compress_ratio,
                rope_position_cache,
            )
            compressed_keys = cast(
                torch.Tensor,
                self.k_layernorm.forward_native(
                    pooled.reshape(-1, self.index_head_dim)
                ),
            ).reshape(-1, 1, self.index_head_dim)
            if getattr(self.rotary_emb, "mrope_section", None):
                first_positions = first_positions.transpose(0, 1)
            else:
                first_positions = first_positions[:, 0]
            compressed_keys = apply_qsa_rope(
                self.rotary_emb,
                first_positions,
                compressed_keys,
            )
            qsa_store_cache_rows(
                compressed_key_cache,
                compressed_metadata.slot_mapping,
                compressed_keys,
            )
            qsa_store_cache_rows(
                raw_key_cache,
                raw_metadata.slot_mapping,
                raw_keys,
            )
            if rope_position_cache is not None:
                qsa_store_cache_rows(
                    rope_position_cache,
                    raw_metadata.slot_mapping,
                    position_rows,
                )

        if self.skip_topk or not select:
            if out is None:
                raise RuntimeError("QSA top-k reuse requires an output buffer")
            return out

        # Score compressed keys, select blocks, then expand them to token indices.
        forward_context = get_forward_context()
        uniform_decode = forward_context.is_uniform_decode
        token_to_req = compressed_metadata.token_to_req
        logical_positions = compressed_metadata.logical_positions
        query_start_loc_cpu = compressed_metadata.query_start_loc_cpu
        prefill_ranges = compressed_metadata.prefill_ranges
        if row_indices is not None:
            q = q.index_select(0, row_indices)
            token_to_req = token_to_req.index_select(0, row_indices)
            logical_positions = logical_positions.index_select(0, row_indices)
            # The original request segments refer to the cache-write rows.
            query_start_loc_cpu = None
            prefill_ranges = ()
        if prefill_ranges and is_mtp_draft_prefix(self.prefix):
            # Draft step 0 has its own forward context. Its sharded index
            # metadata already carries the real prefill rows from MRv2.
            forward_context.additional_kwargs["qsa_has_prefill"] = True
        return qsa_select_paged_tokens(
            q,
            compressed_key_cache,
            compressed_metadata.block_table,
            token_to_req,
            logical_positions,
            compressed_metadata.seq_lens,
            self.token_topk,
            self.compress_ratio,
            out,
            query_start_loc_cpu=query_start_loc_cpu,
            shared_key_scoring=self.shared_key_scoring,
            max_seq_len=compressed_metadata.max_seq_len,
            seq_lens_cpu_upper_bound=compressed_metadata.seq_lens_cpu_upper_bound,
            index_dcp_world_size=compressed_metadata.index_dcp_world_size,
            index_dcp_rank=compressed_metadata.index_dcp_rank,
            prefill_ranges=prefill_ranges,
            batch_query_starts=(
                compressed_metadata.query_start_loc if uniform_decode else None
            ),
            fused_topk=self.fused_topk and uniform_decode,
            fuse_topk_expand=main_prepare is not None,
            tp_group=self.prefill_tp_group,
            q_already_folded8=folded is not None,
        )


__all__ = ["QSAIndexer", "apply_qsa_rope"]
