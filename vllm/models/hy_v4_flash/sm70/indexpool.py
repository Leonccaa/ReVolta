# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from torch import nn

from vllm import envs
from vllm.config import VllmConfig
from vllm.distributed import get_dcp_group
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.models.qwen4_exp.common.qsa_index_codec import (
    QSA_INDEX_INT8_ROW_BYTES,
    QSA_INDEX_KEY_DIM,
)
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv, next_power_of_2
from vllm.v1.kv_cache_interface import CircularBufferSpec, MLAAttentionSpec
from vllm.v1.worker.workspace import current_workspace_manager

from . import index_recall
from .cache import FlashCache, FlashMetadata, QuerySpan, decode_query_len
from .dcp import select_history
from .decode import gather_decode_group, store_decode_group, store_ring_keys
from .kernels import (
    decode_index_keys,
    encode_index_keys,
    index_prefill_gemm_elements,
    index_prefill_key_rows,
    index_prefill_scores,
    index_scores,
)
from .rotary import apply_rotary, rotary_phases


def pool_page_ids(
    groups: torch.Tensor,
    table: torch.Tensor,
    page: int,
    pages_per_block: int,
) -> torch.Tensor:
    logical_page = groups // page
    return (
        table[logical_page // pages_per_block] * pages_per_block
        + logical_page % pages_per_block
    )


def select_tokens(
    logits: torch.Tensor,
    positions: torch.Tensor,
    ratio: int,
    history: int,
) -> torch.Tensor:
    """Select complete groups, then append the current group's visible prefix."""
    selected = logits.topk(history, dim=-1, sorted=False).indices.sort(dim=-1).values
    return expand_groups(selected, positions, ratio)


def expand_groups(
    selected: torch.Tensor, positions: torch.Tensor, ratio: int
) -> torch.Tensor:
    current = positions // ratio
    offsets = torch.arange(ratio, device=positions.device)
    recalled = (selected[..., None] * ratio + offsets).flatten(1)
    tail = current[:, None] * ratio + offsets
    return torch.cat(
        (recalled, tail.masked_fill(tail > positions[:, None], -1)), dim=1
    ).int()


class FlashCompressedIndexer(nn.Module):
    """Coarse-only Hy4 IndexPool with FP16 pages and an open-group raw ring."""

    def __init__(self, vllm_config: VllmConfig, config, prefix: str, block_size: int):
        super().__init__()
        self.dcp_world = vllm_config.parallel_config.decode_context_parallel_size
        self.dcp_group = get_dcp_group() if self.dcp_world > 1 else None
        self.dcp_rank = self.dcp_group.rank_in_group if self.dcp_group else 0
        self.ratio = config.compressed_indexer_compress_ratio
        self.history = config.compressed_indexer_group_topk - 1
        self.width = (self.history + 1) * self.ratio
        # The raw ring is addressed by absolute position. A verify block writes
        # all of its `drafts + 1` keys before any row closes a group, so the
        # ring must hold the block plus up to `ratio - 1` older members of the
        # first group it closes (which also covers a group reopened after a
        # rejection), rounded up to whole groups. A power of two keeps the
        # ring's block size dividing the scheduler and hash block sizes.
        spec = vllm_config.speculative_config
        drafts = (spec.num_speculative_tokens or 0) if spec is not None else 0
        self.ring = next_power_of_2(self.ratio * cdiv(self.ratio + drafts, self.ratio))
        self.num_heads = config.compressed_indexer_num_attention_heads
        self.dim = config.compressed_indexer_head_dim
        self.volta_score = (
            self.num_heads == 16
            and self.dim == 128
            and current_platform.is_device_capability(70)
        )
        self.rope_dim = config.qk_rope_head_dim
        self.eps = config.rms_norm_eps
        model_config = vllm_config.model_config
        if self.dcp_group is not None:
            assert model_config is not None
            self.max_decode_rows = vllm_config.scheduler_config.max_num_seqs * (
                decode_query_len(vllm_config)
            )
        self.max_model_len = (
            model_config.max_model_len if model_config is not None else 0
        )
        self.max_local_groups = cdiv(self.max_model_len, self.ratio * self.dcp_world)
        self.logits_budget = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024 // 4
        for name, in_dim, out_dim in (
            ("query_projection", config.q_lora_rank, self.num_heads * self.dim),
            ("head_weight_projection", config.hidden_size, self.num_heads),
            ("token_key_projection", config.hidden_size, self.dim),
        ):
            setattr(
                self,
                name,
                ReplicatedLinear(
                    in_dim,
                    out_dim,
                    bias=False,
                    quant_config=vllm_config.quant_config,
                    prefix=f"{prefix}.{name}",
                ),
            )
        self.token_key_norm = RMSNorm(self.dim, self.eps)
        self.key_value_projection = nn.Linear(
            self.dim, self.dim, bias=False, dtype=torch.float32
        )
        self.key_gate_projection = nn.Linear(
            self.dim, self.dim, bias=False, dtype=torch.float32
        )
        self.key_norm = nn.RMSNorm(self.dim, eps=self.eps, dtype=torch.float32)
        self.recall = None
        if index_recall.RECALL_DIR:
            layer = int(prefix.split("layers.")[1].split(".")[0])
            self.recall = index_recall.RecallStats(layer, self.history, self.dcp_rank)
        self.intra_group_ape = nn.Parameter(
            torch.empty(self.ratio, self.dim, dtype=torch.float32)
        )
        # Share the 128-code + FP32 index row with QSA. The main MLA cache
        # format and raw key ring are independent of this option.
        self.int8 = (
            vllm_config.kernel_config.qsa_index_int8 and self.dim == QSA_INDEX_KEY_DIM
        )
        self.k_cache = FlashCache(
            vllm_config,
            f"{prefix}.k_cache",
            MLAAttentionSpec(
                block_size=block_size,
                num_kv_heads=1,
                head_size=QSA_INDEX_INT8_ROW_BYTES if self.int8 else self.dim,
                dtype=torch.int8 if self.int8 else torch.float16,
                compress_ratio=self.ratio,
                dcp_sharded=self.dcp_world > 1,
            ),
        )
        self.tail_cache = FlashCache(
            vllm_config,
            f"{prefix}.tail_cache",
            CircularBufferSpec(
                block_size=self.ring,
                num_kv_heads=1,
                head_size=self.dim + 1,
                dtype=torch.float32,
                dcp_sharded=False,
            ),
        )

    def _rotate(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        return torch.cat(
            (
                x[..., : -self.rope_dim],
                apply_rotary(x[..., -self.rope_dim :], cos, sin),
            ),
            -1,
        )

    def decode_groups(
        self,
        hidden: torch.Tensor,
        q_c: torch.Tensor,
        positions: torch.Tensor,
        inv_freq: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        metadata: FlashMetadata,
        tail_metadata: FlashMetadata,
        slots: torch.Tensor,
    ) -> torch.Tensor | None:
        """Update the decode caches and return the sorted history group IDs."""
        workspace = metadata.index_workspace
        assert workspace is not None
        keys = self.token_key_norm(self.token_key_projection(hidden)[0])
        rows = keys.shape[0]
        pool, tail = self.k_cache.kv_cache, self.tail_cache.kv_cache
        page = pool.shape[1]
        pages_per_block = self.k_cache.spec.storage_block_size // page
        table, ring_table = metadata.block_table, tail_metadata.block_table
        raw = workspace.raw[:rows]
        group_positions = workspace.positions[:rows]
        # Rows of one verify block share a ring: write every key first so a
        # row that closes a group sees members from earlier rows of its block.
        store_ring_keys[(rows,)](
            keys,
            positions,
            metadata.seq_lens,
            slots,
            ring_table,
            tail,
            ring_table.stride(0),
            tail.stride(0),
            tail.stride(1),
            self.dim,
            self.ring,
        )
        gather_decode_group[(rows,)](
            keys,
            metadata.seq_lens,
            slots,
            ring_table,
            tail,
            raw,
            group_positions,
            ring_table.stride(0),
            tail.stride(0),
            tail.stride(1),
            self.ratio,
            self.dim,
            self.ring,
        )
        values = self.key_value_projection(raw)
        gates = self.key_gate_projection(raw) + self.intra_group_ape
        pooled = self.key_norm((values * gates.softmax(dim=1)).sum(dim=1)).to(
            keys.dtype
        )
        group_cos, group_sin = rotary_phases(group_positions, inv_freq)
        store_decode_group[(rows,)](
            index_recall.maybe_fakequant(self._rotate(pooled, group_cos, group_sin)),
            metadata.seq_lens,
            slots,
            table,
            pool,
            table.stride(0),
            pool.stride(0),
            pool.stride(1),
            self.ratio,
            self.dim,
            page,
            pages_per_block,
            self.dcp_world,
            self.dcp_rank,
            self.int8,
        )
        groups = workspace.logits.shape[1]
        logits = workspace.logits[:rows]
        if self.dcp_group is not None:
            if self.max_model_len <= self.width:
                return None
            # The graph's score width is fixed. Device lengths limit cache
            # reads and candidate selection on both live and padding rows.
            groups = self.max_local_groups
            (logits,) = current_workspace_manager().get_simultaneous(
                ((rows, groups), torch.float32)
            )
        elif groups == 0:
            return None
        query = self.query_projection(q_c)[0].view(rows, self.num_heads, self.dim)
        query = self._rotate(query, cos[:, None], sin[:, None])
        weights = self.head_weight_projection(hidden)[0].float()
        weights *= self.num_heads**-0.5 * self.dim**-0.5
        if self.volta_score:
            from .index_scores_tc import index_scores_tc

            index_scores_tc(
                query,
                weights,
                pool,
                table,
                logits,
                metadata.seq_lens,
                slots,
                self.ratio,
                pages_per_block,
                self.history + 1,
                self.dcp_world,
                self.dcp_rank,
                metadata.decode_query_len,
            )
        else:
            index_scores(
                query,
                weights,
                pool,
                table,
                0,
                groups,
                self.ratio,
                pages_per_block,
                logits=logits,
                lengths=metadata.seq_lens,
                slots=slots,
                group_topk=self.history + 1,
                world=self.dcp_world,
                rank=self.dcp_rank,
            )
        if self.dcp_group is not None:
            lengths = metadata.seq_lens[:rows]
            upper = ((lengths - 1) // self.ratio).masked_fill(
                (slots < 0) | (lengths <= self.width), 0
            )
            selected = select_history(logits, self.local_lengths(upper), self.dcp_group)
        else:
            topk_groups = workspace.topk_groups[:rows]
            torch.topk(
                logits,
                self.history,
                sorted=False,
                out=(workspace.topk_values[:rows], topk_groups),
            )
            selected = workspace.sorted_groups[:rows]
            torch.sort(topk_groups, out=(selected, workspace.sort_order[:rows]))
        if self.recall is not None:
            self._record_decode(query, weights, metadata, slots, selected)
        return selected

    def _local_keys(self, table: torch.Tensor, count: int) -> torch.Tensor:
        pool = self.k_cache.kv_cache
        page = pool.shape[1]
        pages_per_block = self.k_cache.spec.storage_block_size // page
        g = torch.arange(count, device=pool.device)
        rows = pool[pool_page_ids(g, table, page, pages_per_block), g % page]
        return decode_index_keys(rows).half()

    def _record_decode(self, query, weights, metadata, slots, selected) -> None:
        """Evaluation only (eager): compare 8-bit key selections on a sample."""
        assert self.recall is not None
        if torch.cuda.is_current_stream_capturing():
            return
        self.recall.calls += 1
        if self.recall.calls % index_recall.DECODE_STRIDE:
            return
        rows = query.shape[0]
        lengths = metadata.seq_lens[:rows].tolist()
        live = (slots[:rows] >= 0).tolist()
        for row in range(rows):
            if not live[row] or lengths[row] <= self.width:
                continue
            upper = (lengths[row] - 1) // self.ratio
            count = (upper + self.dcp_world - 1 - self.dcp_rank) // self.dcp_world
            index_recall.record_row(
                self.recall,
                "decode",
                query[row],
                weights[row],
                lengths[row] - 1,
                self._local_keys(metadata.block_table[row], count),
                self.dcp_world,
                self.dcp_rank,
                self.dcp_group,
                engine=selected[row],
            )
        self.recall.flush()

    def profile(self, q: torch.Tensor) -> None:
        if self.max_model_len <= self.width:
            return
        rows = q.shape[0]
        groups = self.max_local_groups
        if self.dcp_group is not None:
            current_workspace_manager().get_simultaneous(
                ((self.max_decode_rows, groups), torch.float32)
            )
        # Count logits, gathered FP16 keys and the FP32 GEMM output together.
        logits = max(groups, min(rows * groups, self.logits_budget))
        key_rows = index_prefill_key_rows(groups)
        keys = key_rows * self.dim // 2
        gemm = index_prefill_gemm_elements(rows * self.num_heads, key_rows)
        elements = logits + keys + gemm
        score_scratch = q.new_empty((elements,), dtype=torch.float32)
        if self.dcp_group is not None:
            select_history(
                score_scratch[:rows, None],
                q.new_zeros(rows, dtype=torch.int32),
                self.dcp_group,
            )

    def local_lengths(self, groups: torch.Tensor) -> torch.Tensor:
        return ((groups + self.dcp_world - 1 - self.dcp_rank) // self.dcp_world).int()

    def prepare_groups(
        self,
        keys: torch.Tensor,
        positions: torch.Tensor,
        inv_freq: torch.Tensor,
        span: QuerySpan,
        table: torch.Tensor,
        ring_id: torch.Tensor,
    ) -> None:
        """Gather any previous open group before writing the next raw tail."""
        pool, tail = self.k_cache.kv_cache, self.tail_cache.kv_cache
        page = pool.shape[1]
        pages_per_block = self.k_cache.spec.storage_block_size // page
        first, end = span.prefix // self.ratio, span.length // self.ratio
        prev = span.prefix % self.ratio
        if first < end:
            stop = end * self.ratio - span.prefix
            raw = keys[:stop].float()
            group_pos = positions[:stop]
            if prev:
                ring_start = first * self.ratio % self.ring
                saved = tail[ring_id, ring_start : ring_start + prev][0]
                raw = torch.cat((saved[:, : self.dim], raw), dim=0)
                group_pos = torch.cat(
                    (saved[:, self.dim].to(positions.dtype), group_pos)
                )
            raw = raw.reshape(-1, self.ratio, self.dim)
            group_pos = group_pos[:: self.ratio]
            groups = torch.arange(first, end, device=keys.device)
            if self.dcp_group is not None:
                owner = slice(
                    (self.dcp_rank - first) % self.dcp_world, None, self.dcp_world
                )
                raw, group_pos = raw[owner], group_pos[owner]
                groups = groups[owner] // self.dcp_world
            values = self.key_value_projection(raw)
            gates = self.key_gate_projection(raw) + self.intra_group_ape
            pooled = self.key_norm((values * gates.softmax(dim=1)).sum(dim=1)).to(
                keys.dtype
            )
            cos, sin = rotary_phases(group_pos, inv_freq)
            pages = pool_page_ids(groups, table, page, pages_per_block)
            pool[pages, groups % page] = encode_index_keys(
                index_recall.maybe_fakequant(self._rotate(pooled, cos, sin)),
                pool.dtype,
            )
        # Keep the last `ring` raw keys, including members of groups closed in
        # this span: a rejected verify tail can reopen one of them.
        tail_start = max(span.prefix, span.length - self.ring)
        if tail_start < span.length:
            start = tail_start - span.prefix
            ring_slots = (
                torch.arange(tail_start, span.length, device=keys.device) % self.ring
            )
            tail[ring_id, ring_slots] = torch.cat(
                (keys[start:].float(), positions[start:, None].float()), dim=-1
            )

    def forward(
        self,
        hidden: torch.Tensor,
        q_c: torch.Tensor,
        positions: torch.Tensor,
        inv_freq: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        metadata: FlashMetadata,
        tail_metadata: FlashMetadata,
        output: torch.Tensor,
    ) -> None:
        keys = self.token_key_norm(self.token_key_projection(hidden)[0])
        pool = self.k_cache.kv_cache
        page = pool.shape[1]
        pages_per_block = self.k_cache.spec.storage_block_size // page
        columns = torch.arange(self.width, device=positions.device)
        for req, span in enumerate(metadata.spans):
            begin, end, prefix, length = span
            table = metadata.block_table[req]
            self.prepare_groups(
                keys[begin:end],
                positions[begin:end],
                inv_freq,
                span,
                table,
                tail_metadata.block_table[req, :1],
            )
            full_end = min(end, begin + max(0, self.width - prefix))
            output[begin:full_end] = columns.masked_fill(
                columns
                > torch.arange(prefix, prefix + full_end - begin, device=keys.device)[
                    :, None
                ],
                -1,
            )
            if full_end == end:
                continue
            query = self.query_projection(q_c[full_end:end])[0].view(
                -1, self.num_heads, self.dim
            )
            query = self._rotate(
                query, cos[full_end:end, None], sin[full_end:end, None]
            )
            weights = self.head_weight_projection(hidden[full_end:end])[0].float()
            weights *= self.num_heads**-0.5 * self.dim**-0.5
            first = prefix + full_end - begin
            groups = cdiv(length, self.ratio * self.dcp_world)
            chunk = max(1, self.logits_budget // groups)
            for start in range(0, end - full_end, chunk):
                stop = start + chunk
                q, w = query[start:stop], weights[start:stop]
                logical = torch.arange(
                    first + start, first + start + q.shape[0], device=q.device
                )
                if q.is_cuda:
                    logits = index_prefill_scores(
                        q,
                        w,
                        pool,
                        table,
                        first + start,
                        groups,
                        self.ratio,
                        pages_per_block,
                        world=self.dcp_world,
                        rank=self.dcp_rank,
                    )
                else:
                    g = torch.arange(groups, device=q.device)
                    k = decode_index_keys(
                        pool[pool_page_ids(g, table, page, pages_per_block), g % page]
                    )
                    logits = ((q.float() @ k.T).relu() * w[..., None]).sum(1)
                    logits.masked_fill_(g >= logical[:, None] // self.ratio, -torch.inf)
                if self.dcp_group is not None:
                    local_lengths = self.local_lengths(logical // self.ratio)
                    selected = select_history(logits, local_lengths, self.dcp_group)
                    tokens = expand_groups(selected, logical, self.ratio)
                else:
                    tokens = select_tokens(logits, logical, self.ratio, self.history)
                del logits
                output[full_end + start : full_end + start + q.shape[0]] = tokens
                if self.recall is not None:
                    self._record_prefill(q, w, logical, table)

    def _record_prefill(self, q, w, logical, table) -> None:
        """Evaluation only: sample a few rows of one prefill chunk."""
        assert self.recall is not None
        n = q.shape[0]
        picks = sorted(
            {
                n - 1 - i * n // index_recall.PREFILL_ROWS
                for i in range(min(n, index_recall.PREFILL_ROWS))
            }
        )
        for i in picks:
            position = int(logical[i])
            upper = position // self.ratio
            if position < self.width:
                continue
            count = (upper + self.dcp_world - 1 - self.dcp_rank) // self.dcp_world
            index_recall.record_row(
                self.recall,
                "prefill",
                q[i],
                w[i],
                position,
                self._local_keys(table, count),
                self.dcp_world,
                self.dcp_rank,
                self.dcp_group,
            )
        self.recall.flush()
