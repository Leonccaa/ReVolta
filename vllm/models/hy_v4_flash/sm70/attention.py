# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Hy4 Flash text MLA with a shared paged reader for both layer types."""

from collections.abc import Iterable
from math import lcm
from typing import TYPE_CHECKING, cast

import torch
from torch import nn

from vllm import _custom_ops as ops
from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.model_loader.weight_utils import sharded_weight_loader
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform
from vllm.v1.attention.ops.dcp_alltoall import dcp_a2a_lse_reduce
from vllm.v1.kv_cache_interface import (
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    get_kv_quant_mode,
)
from vllm.v1.worker.workspace import current_workspace_manager

from .cache import (
    POOL_PAGE,
    FlashCache,
    FlashMetadata,
    FlashSWABackend,
    QuerySpan,
    decode_query_len,
)
from .capture import SelectionCapture
from .dcp import apply_attn_sink
from .decode import decode_slots
from .indexpool import FlashCompressedIndexer
from .kernels import (
    cache_ds_mla,
    is_ds_mla_cache,
    pack_ds_mla_torch,
    paged_attention,
    paged_attention_torch,
)
from .rotary import DecodeRotaryRows, apply_rotary, rotary_phases
from .skinny import install_skinny_projections
from .splitk import decode_workspace_specs, paged_attention_splitk
from .swa import window_indices
from .window_prefill import prefill_requests, window_prefill

if TYPE_CHECKING:
    from vllm.models.qwen4_exp.nvidia.host_kv.history import HostHistoryLayer


def bind_decode_rope(
    layers: Iterable["HYV4FlashAttention"], config: VllmConfig, device: torch.device
) -> None:
    """Allocate shared decode rows and assign their writers in layer order."""
    rows = config.scheduler_config.max_num_seqs * decode_query_len(config)
    row_ids = torch.arange(rows, device=device)
    token_rope: dict[bool, DecodeRotaryRows] = {}
    group_rope = None
    for layer in layers:
        window = layer.is_window_layer
        layer.prepare_decode_rope = window not in token_rope
        if layer.prepare_decode_rope:
            token_rope[window] = DecodeRotaryRows(row_ids, layer.qk_rope_head_dim)
        layer.decode_rope = token_rope[window]
        if (indexer := layer.indexer) is not None:
            if group_rope is None:
                group_rope = DecodeRotaryRows(row_ids, indexer.rope_dim)
            indexer.decode_token_rope = layer.decode_rope
            indexer.decode_group_rope = group_rope
            indexer.prepare_decode_rope = layer.prepare_decode_rope


class HYV4FlashAttention(nn.Module):
    decode_rope: DecodeRotaryRows
    prepare_decode_rope: bool

    def __init__(self, vllm_config, config, layer_idx, topk_indices_buffer, prefix):
        super().__init__()
        # TP axes follow vLLM PR #68296. The KV-A and
        # IndexPool projections are replicated, so every rank sees the same KV.
        self.is_window_layer = config.layer_types[layer_idx] == "sliding_attention"
        self.layer_idx = self.layer_id = layer_idx
        self.prefix = prefix
        attn_prefix = "swa_" if self.is_window_layer else ""
        self.num_heads = getattr(config, f"{attn_prefix}num_attention_heads")
        self.num_local_heads = self.num_heads // get_tensor_model_parallel_world_size()
        self.qk_nope_head_dim = getattr(config, f"{attn_prefix}qk_nope_head_dim")
        self.qk_rope_head_dim = getattr(config, f"{attn_prefix}qk_rope_head_dim")
        self.v_head_dim = getattr(config, f"{attn_prefix}v_head_dim")
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.scaling = self.qk_head_dim**-0.5
        self.window = config.sliding_window
        hidden_size, q_rank = config.hidden_size, config.q_lora_rank
        eps = config.rms_norm_eps
        quant = vllm_config.quant_config
        self.qkv_a_split_sizes = [
            q_rank,
            self.kv_lora_rank + self.qk_rope_head_dim,
        ]
        if not self.is_window_layer:
            self.qkv_a_split_sizes += [
                config.compressed_indexer_head_dim,
                config.compressed_indexer_num_attention_heads,
            ]
        self.fused_qkv_a_proj = MergedColumnParallelLinear(
            hidden_size,
            self.qkv_a_split_sizes,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.fused_qkv_a_proj",
            disable_tp=True,
        )
        self.q_a_layernorm = RMSNorm(q_rank, eps)
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps)
        self.q_b_proj = ColumnParallelLinear(
            q_rank,
            self.num_heads * self.qk_head_dim,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.q_b_proj",
        )
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.kv_b_proj",
        )
        self.linear_gate = ColumnParallelLinear(
            hidden_size,
            self.num_heads * self.v_head_dim,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.linear_gate",
        )
        self.o_proj = RowParallelLinear(
            self.num_heads * self.v_head_dim,
            hidden_size,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.o_proj",
        )
        self.learnable_sink_param = nn.Parameter(
            torch.empty(self.num_local_heads, dtype=torch.float32),
            requires_grad=False,
        )
        set_weight_attrs(
            self.learnable_sink_param, {"weight_loader": sharded_weight_loader(0)}
        )
        self.post_proj_norm = (
            RMSNorm(hidden_size, eps)
            if config.sandwich_norm
            and (self.is_window_layer or not config.dsa_skip_attn_post_norm)
            else None
        )
        theta = config.rope_for_layer(layer_idx)["rope_theta"]
        self.register_buffer(
            "inv_freq",
            1.0
            / (
                theta
                ** (
                    torch.arange(0, self.qk_rope_head_dim, 2, dtype=torch.float32)
                    / self.qk_rope_head_dim
                )
            ),
            persistent=False,
        )

        world = vllm_config.parallel_config.decode_context_parallel_size
        global_page = POOL_PAGE * config.compressed_indexer_compress_ratio
        block_size = (
            global_page // world
            if world > 1
            else lcm(vllm_config.cache_config.block_size, global_page)
        )
        sharded = world > 1 and not self.is_window_layer
        if sharded:
            layers, _, attention = prefix.rsplit(".", 2)
            window_idx = config.layer_types.index("sliding_attention")
            self._swa_prefix = f"{layers}.{window_idx}.{attention}.attn"
        main_cache_dtype = vllm_config.cache_config.cache_dtype
        if main_cache_dtype not in ("fp8_ds_mla", "int8_ds_mla"):
            main_cache_dtype = "auto"
        cache_args = dict(
            block_size=block_size,
            num_kv_heads=1,
            head_size=self.kv_lora_rank + self.qk_rope_head_dim,
            dtype={"fp8_ds_mla": torch.uint8, "int8_ds_mla": torch.int8}.get(
                main_cache_dtype, torch.float16
            ),
            cache_dtype_str=main_cache_dtype,
            kv_quant_mode=get_kv_quant_mode(main_cache_dtype),
            dcp_sharded=sharded,
        )
        if self.is_window_layer:
            self.attn = FlashCache(
                vllm_config,
                f"{prefix}.attn",
                SlidingWindowMLASpec(
                    **cache_args,
                    sliding_window=self.window,
                ),
                FlashSWABackend,
            )
            self.indexer = None
            self.width = self.window
        else:
            self.attn = FlashCache(
                vllm_config, f"{prefix}.attn", MLAAttentionSpec(**cache_args)
            )
            self.indexer = FlashCompressedIndexer(
                vllm_config,
                config,
                f"{prefix}.indexer",
                block_size,
            )
            self.width = self.indexer.width
            install_skinny_projections(self.attn.prefix, self.indexer.query_projection)
        install_skinny_projections(
            self.attn.prefix,
            self.fused_qkv_a_proj,
            self.q_b_proj,
            self.linear_gate,
            self.o_proj,
        )
        self.topk_indices_buffer = topk_indices_buffer
        # Set by a DFly2 drafter to keep this layer's selection for some rows.
        self.selection_capture: SelectionCapture | None = None
        self.dcp_group = self.indexer.dcp_group if self.indexer is not None else None
        self.dcp_world = world if sharded else 1
        self.dcp_rank = self.dcp_group.rank_in_group if self.dcp_group else 0
        self.verify_rows = decode_query_len(vllm_config)
        self._decode_workspace_specs = decode_workspace_specs(
            vllm_config.scheduler_config.max_num_seqs * self.verify_rows,
            self.num_local_heads * self.dcp_world,
            self.width // self.dcp_world,
            self.kv_lora_rank,
        )
        self.register_buffer(
            "_k_scale", torch.ones((), dtype=torch.float32), persistent=False
        )

    def _aggregate(
        self,
        q: torch.Tensor,
        kv_c: torch.Tensor,
        k_pe: torch.Tensor,
        indexer_inputs: list[torch.Tensor],
        q_c: torch.Tensor,
        rope_positions: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        metadata: dict[str, FlashMetadata],
    ) -> torch.Tensor:
        main = metadata[self.attn.prefix]
        tokens = main.num_actual_tokens
        # Long-context host KV: the main cache lives in host pages and only
        # selected rows are gathered into a hot pool before attention.
        host: HostHistoryLayer | None = getattr(self.attn, "host_history", None)
        cache = self.attn.kv_cache
        page = cache.shape[1] if host is None else host.store.shape.kernel_block_tokens
        indices = self.topk_indices_buffer[:tokens, : self.width]
        slots = main.slot_mapping[:tokens]
        local_width = self.width // self.dcp_world
        if q.is_cuda and main.decode:
            active_slots = (
                slots
                if self.dcp_group is None
                else metadata[self._swa_prefix].slot_mapping[:tokens]
            )
            counts = main.counts
            assert counts is not None
            groups = None
            ratio = 1
            if self.indexer is not None:
                ratio = self.indexer.ratio
                token_keys, head_weights = indexer_inputs
                groups = self.indexer.decode_groups(
                    token_keys[:tokens],
                    head_weights[:tokens],
                    q_c[:tokens],
                    rope_positions[..., :tokens],
                    self.inv_freq,
                    metadata[self.indexer.k_cache.prefix],
                    metadata[self.indexer.tail_cache.prefix],
                    active_slots,
                )
            counts = counts[:tokens]
            decode_slots(
                main.seq_lens,
                active_slots,
                main.block_table,
                groups,
                indices[:, :local_width],
                counts,
                page,
                ratio,
                self.dcp_world,
                self.dcp_rank,
            )
        else:
            assert cos is not None and sin is not None
            counts = self._eager_slots(
                indexer_inputs, q_c, rope_positions, cos, sin, metadata, indices, page
            )
        if self.dcp_group is not None:
            indices = indices[:, :local_width]
            q = self.dcp_group.all_gather(q[:tokens].contiguous(), dim=1)
            lse = q.new_empty(q.shape[:2], dtype=torch.float32)
            sinks = None
        else:
            lse = None
            sinks = self.learnable_sink_param
        if self.selection_capture is not None:
            self.selection_capture.record(
                self.layer_idx, indices, counts, main.query_start_loc
            )
        if host is not None:
            return self._host_aggregate(
                host, q, kv_c, k_pe, slots, indices, counts, sinks, lse, main
            )
        if q.is_cuda:
            self._write_device_cache(kv_c[:tokens], k_pe[:tokens], slots)
            if main.decode:
                state, acc = current_workspace_manager().get_simultaneous(
                    *self._decode_workspace_specs
                )
                latent = paged_attention_splitk(
                    q[:tokens],
                    cache,
                    indices,
                    counts,
                    sinks,
                    self.scaling,
                    state,
                    acc,
                    lse=lse,
                )
            else:
                latent = self._prefill_aggregate(
                    q[:tokens], cache, indices, counts, sinks, lse, main.spans, 0
                )
            return self._merge_dcp(latent, lse) if lse is not None else latent
        if is_ds_mla_cache(cache):
            kv = pack_ds_mla_torch(kv_c[:tokens], k_pe[:tokens], cache.dtype)
        else:
            kv = torch.cat((kv_c[:tokens], k_pe[:tokens]), dim=-1)
        cache[slots // page, slots % page] = kv
        return paged_attention_torch(
            q[:tokens],
            cache,
            indices,
            counts,
            self.learnable_sink_param,
            self.scaling,
            self.kv_lora_rank,
        )

    def _prefill_aggregate(
        self,
        q: torch.Tensor,
        cache: torch.Tensor,
        indices: torch.Tensor,
        counts: torch.Tensor,
        sinks: torch.Tensor | None,
        lse: torch.Tensor | None,
        spans: tuple[QuerySpan, ...],
        offset: int,
    ) -> torch.Tensor:
        if (
            self.indexer is not None
            and self.kv_lora_rank == 512
            and q.shape[2] == 576
            and q.shape[1] <= 32
            and current_platform.is_device_capability(70, q.device.index)
        ):
            from .dsa_prefill import sparse_prefill

            end = offset + q.shape[0]
            intervals = [
                (max(begin, offset) - offset, min(stop, end) - offset)
                for begin, stop, _, _ in spans
                if begin < end and offset < stop
            ]
            return sparse_prefill(
                q, cache, indices, counts, sinks, self.scaling, intervals, lse
            )
        return paged_attention(
            q, cache, indices, counts, sinks, self.scaling, self.kv_lora_rank, lse=lse
        )

    def _write_device_cache(
        self, kv_c: torch.Tensor, k_pe: torch.Tensor, slots: torch.Tensor
    ) -> None:
        cache = self.attn.kv_cache
        if is_ds_mla_cache(cache):
            cache_ds_mla(kv_c, k_pe, cache, slots)
        else:
            ops.concat_and_cache_mla(kv_c, k_pe, cache, slots, "auto", self._k_scale)

    def _host_aggregate(
        self,
        host: "HostHistoryLayer",
        q: torch.Tensor,
        kv_c: torch.Tensor,
        k_pe: torch.Tensor,
        slots: torch.Tensor,
        indices: torch.Tensor,
        counts: torch.Tensor,
        sinks: torch.Tensor | None,
        lse: torch.Tensor | None,
        main: FlashMetadata,
    ) -> torch.Tensor:
        from vllm.models.qwen4_exp.nvidia.host_kv.history import for_each_slot_pass

        tokens = slots.shape[0]
        dtype = self.attn.spec.dtype
        # Encode this step's rows into staging, then write host pages (and
        # resident hot slots) before this layer gathers anything.
        staging = host.staging_rows(tokens)
        rows = staging.view(dtype)
        if not q.is_cuda:
            if is_ds_mla_cache(rows):
                kv = pack_ds_mla_torch(kv_c[:tokens], k_pe[:tokens], dtype)
            else:
                kv = torch.cat((kv_c[:tokens], k_pe[:tokens]), dim=-1)
            rows[:, 0] = kv
        else:
            staged = torch.arange(tokens, device=slots.device)
            if is_ds_mla_cache(rows):
                cache_ds_mla(kv_c[:tokens], k_pe[:tokens], rows, staged)
            else:
                ops.concat_and_cache_mla(
                    kv_c[:tokens], k_pe[:tokens], rows, staged, "auto", self._k_scale
                )
        host.write_rows(staging[:, 0], slots)
        hot = host.hot_rows.view(dtype)
        if q.is_cuda and main.decode:
            # One fixed-shape pass, so decode and verify stay graph-capturable.
            state, acc = current_workspace_manager().get_simultaneous(
                *self._decode_workspace_specs
            )
            latent = paged_attention_splitk(
                q[:tokens],
                hot,
                host.gather_slots(indices),
                counts,
                sinks,
                self.scaling,
                state,
                acc,
                lse=lse,
            )
            return self._merge_dcp(latent, lse) if lse is not None else latent

        latent = q.new_empty(
            (tokens, q.shape[1], self.kv_lora_rank),
            dtype=q.dtype if lse is None else torch.float32,
        )

        def attend(start: int, end: int, hot_ids: torch.Tensor) -> None:
            if q.is_cuda:
                latent[start:end] = self._prefill_aggregate(
                    q[start:end],
                    hot,
                    hot_ids,
                    counts[start:end],
                    sinks,
                    None if lse is None else lse[start:end],
                    main.spans,
                    start,
                )
            else:
                latent[start:end] = paged_attention_torch(
                    q[start:end],
                    hot,
                    hot_ids,
                    counts[start:end],
                    self.learnable_sink_param,
                    self.scaling,
                    self.kv_lora_rank,
                )

        for_each_slot_pass(host, indices, attend, single_pass=False)
        return self._merge_dcp(latent, lse) if lse is not None else latent

    def _merge_dcp(self, latent: torch.Tensor, lse: torch.Tensor) -> torch.Tensor:
        assert self.dcp_group is not None
        out, global_lse = cast(
            tuple[torch.Tensor, torch.Tensor],
            dcp_a2a_lse_reduce(
                latent, lse, self.dcp_group, return_lse=True, is_lse_base_on_e=True
            ),
        )
        return apply_attn_sink(out.half(), global_lse, self.learnable_sink_param)

    def _profile_dcp(self, q: torch.Tensor) -> None:
        assert self.dcp_group is not None and self.indexer is not None
        # The profile has no cache. Exercise the real exchanges with empty
        # partials and keep gathered Q live until A2A scratch has been used.
        gathered = self.dcp_group.all_gather(q.contiguous(), dim=1)
        rows, heads, _ = gathered.shape
        self._merge_dcp(
            q.new_zeros((rows, heads, self.kv_lora_rank), dtype=torch.float32),
            q.new_full((rows, heads), -torch.inf, dtype=torch.float32),
        )
        del gathered

    def _eager_slots(
        self,
        indexer_inputs: list[torch.Tensor],
        q_c: torch.Tensor,
        rope_positions: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        metadata: dict[str, FlashMetadata],
        indices: torch.Tensor,
        page: int,
    ) -> torch.Tensor:
        main = metadata[self.attn.prefix]
        tokens = main.num_actual_tokens
        if self.indexer is not None:
            token_keys, head_weights = indexer_inputs
            self.indexer(
                token_keys[:tokens],
                head_weights[:tokens],
                q_c[:tokens],
                rope_positions[..., :tokens],
                self.inv_freq,
                cos[:tokens],
                sin[:tokens],
                metadata[self.indexer.k_cache.prefix],
                metadata[self.indexer.tail_cache.prefix],
                indices,
            )
        return self._eager_physical_slots(main, indices, page)

    def _eager_physical_slots(
        self,
        main: FlashMetadata,
        indices: torch.Tensor,
        page: int,
        skip_requests: set[int] | None = None,
    ) -> torch.Tensor:
        # Both selectors return compact, increasing logical slots with -1 padding.
        # Translate in place using the main cache table (not the IndexPool table).
        counts = torch.empty(
            main.num_actual_tokens, dtype=torch.int32, device=indices.device
        )
        for req, (begin, end, prefix, length) in enumerate(main.spans):
            if skip_requests is not None and req in skip_requests:
                continue
            rows = indices[begin:end]
            if self.is_window_layer:
                rows.copy_(
                    window_indices(
                        torch.arange(prefix, length, device=indices.device), self.window
                    )
                )
            if self.dcp_group is not None:
                # All complete groups and the open group start on rank zero.
                logical = rows[:, self.dcp_rank :: self.dcp_world] // self.dcp_world
                rows = rows[:, : self.width // self.dcp_world]
            else:
                logical = rows
            live = logical >= 0
            counts[begin:end] = live.sum(dim=-1, dtype=torch.int32)
            blocks = main.block_table[req][logical.clamp_min(0) // page]
            rows.copy_((blocks * page + logical % page).masked_fill(~live, -1))

        return counts

    def _window_prefill_output(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_c: torch.Tensor,
        k_pe: torch.Tensor,
        main: FlashMetadata,
        prefill: set[int],
    ) -> torch.Tensor:
        tokens = main.num_actual_tokens
        self._write_device_cache(
            kv_c[:tokens], k_pe[:tokens], main.slot_mapping[:tokens]
        )
        out = q_nope.new_empty((tokens, self.num_local_heads, self.v_head_dim))
        legacy = []
        for req, span in enumerate(main.spans):
            begin, end, _, _ = span
            if req in prefill:
                out[begin:end] = window_prefill(
                    self,
                    q_nope[begin:end],
                    q_pe[begin:end],
                    main.block_table[req],
                    span,
                )
            else:
                legacy.append(torch.arange(begin, end, device=out.device))

        # DFly2 still consumes the selected physical slots from the target layer.
        capture = self.selection_capture
        if legacy or capture is not None:
            cache = self.attn.kv_cache
            indices = self.topk_indices_buffer[:tokens, : self.width]
            counts = self._eager_physical_slots(
                main, indices, cache.shape[1], prefill if capture is None else None
            )
            if capture is not None:
                capture.record(self.layer_idx, indices, counts, main.query_start_loc)
            if legacy:
                # These requests used eager paged attention in a mixed batch
                # before the split; keep that path and scatter the projected V.
                rows = torch.cat(legacy)
                out.index_copy_(
                    0,
                    rows,
                    self._project_latent(
                        paged_attention(
                            self._latent_query(q_nope[rows], q_pe[rows]),
                            cache,
                            indices[rows],
                            counts[rows],
                            self.learnable_sink_param,
                            self.scaling,
                            self.kv_lora_rank,
                        )
                    ),
                )
        return out

    def _latent_query(self, q_nope: torch.Tensor, q_pe: torch.Tensor) -> torch.Tensor:
        kv_b = self.kv_b_proj.weight.view(self.num_local_heads, -1, self.kv_lora_rank)
        w_uk = kv_b[:, : self.qk_nope_head_dim]
        latent_q = torch.bmm(q_nope.transpose(0, 1), w_uk).transpose(0, 1)
        return torch.cat((latent_q, q_pe), dim=-1)

    def _project_latent(self, latent: torch.Tensor) -> torch.Tensor:
        kv_b = self.kv_b_proj.weight.view(self.num_local_heads, -1, self.kv_lora_rank)
        w_uv = kv_b[:, self.qk_nope_head_dim :]
        return torch.bmm(latent.transpose(0, 1), w_uv.transpose(1, 2)).transpose(0, 1)

    def forward(
        self, rope_positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        q_c, kv, *indexer_inputs = self.fused_qkv_a_proj(hidden_states)[0].split(
            self.qkv_a_split_sizes, dim=-1
        )
        q_c = self.q_a_layernorm(q_c)
        q = self.q_b_proj(q_c)[0].view(-1, self.num_local_heads, self.qk_head_dim)
        kv_c, k_pe = kv.split((self.kv_lora_rank, self.qk_rope_head_dim), -1)
        kv_c = self.kv_a_layernorm(kv_c.contiguous())
        q_nope, q_pe = q.split((self.qk_nope_head_dim, self.qk_rope_head_dim), -1)

        metadata = cast(
            dict[str, FlashMetadata] | None, get_forward_context().attn_metadata
        )
        main = None if metadata is None else metadata[self.attn.prefix]
        tokens = 0 if main is None else main.num_actual_tokens
        if q.is_cuda and main is not None and main.decode:
            if self.prepare_decode_rope:
                self.decode_rope.prepare(rope_positions[..., :tokens], self.inv_freq)
            self.decode_rope.apply_(q_pe[:tokens], k_pe[:tokens])
            cos = sin = None
        else:
            cos, sin = rotary_phases(rope_positions, self.inv_freq)
            q_pe = apply_rotary(q_pe, cos[:, None], sin[:, None])
            k_pe = apply_rotary(k_pe, cos, sin)

        if (
            q.is_cuda
            and self.is_window_layer
            and self.qk_head_dim == self.v_head_dim == 256
            and main is not None
            and not main.decode
            and getattr(self.attn, "host_history", None) is None
            and (prefill := prefill_requests(main.spans, self.verify_rows))
            and current_platform.is_device_capability(70, q.device.index)
        ):
            out = self._window_prefill_output(q_nope, q_pe, kv_c, k_pe, main, prefill)
            if tokens < q.shape[0]:
                out = torch.nn.functional.pad(out, (0, 0, 0, 0, 0, q.shape[0] - tokens))
        else:
            q = self._latent_query(q_nope, q_pe)
            if tokens:
                assert metadata is not None
                latent = self._aggregate(
                    q,
                    kv_c,
                    k_pe,
                    indexer_inputs,
                    q_c,
                    rope_positions,
                    cos,
                    sin,
                    metadata,
                )
                if tokens < q.shape[0]:
                    latent = torch.nn.functional.pad(
                        latent, (0, 0, 0, 0, 0, q.shape[0] - tokens)
                    )
            else:
                # Profile runs have no bound cache or scheduled slots.
                if metadata is None and q.is_cuda:
                    # Reserve decode scratch before sizing the KV cache.
                    current_workspace_manager().get_simultaneous(
                        *self._decode_workspace_specs
                    )
                    if self.dcp_group is not None:
                        self._profile_dcp(q)
                    if self.indexer is not None:
                        self.indexer.profile(q)
                latent = torch.zeros_like(q[..., : self.kv_lora_rank])
            out = self._project_latent(latent)
        out = out.reshape(-1, self.num_local_heads * self.v_head_dim)
        out = out * torch.sigmoid(self.linear_gate(hidden_states)[0])
        out = self.o_proj(out)[0]
        return self.post_proj_norm(out) if self.post_proj_norm is not None else out
