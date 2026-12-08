# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFly2 speculator for Hy4 Flash on Model Runner V2.

The drafter has no KV cache or attention layers of its own. After the target
verifies a block, each request's anchor is its last sampled token and the row
before it is the last accepted target row. For that row the drafter uses the
target's final hidden state and the selection the paired sparse layers kept
(see ``SelectionCapture``), and it reads those layers' KV caches directly.
"""

import json
import os
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
from torch import nn

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import graph_capture
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.models.hy_v4_flash.nvidia.dfly2 import DraftContext, HY4DFlyDraftModel
from vllm.models.hy_v4_flash.sm70.capture import SelectionCapture
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

logger = init_logger(__name__)


def anchor_rows(
    ends: torch.Tensor, num_rejected: torch.Tensor, block_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each request's last accepted row, and its index among the last
    ``block_size`` rows the selection capture keeps."""
    rejected = num_rejected.long()
    rows = ends.long() - 1 - rejected
    return rows, (block_size - 1 - rejected).clamp(0, block_size - 1)


class DFly2Speculator(DraftModelSpeculator):
    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        path = self.speculative_config.model
        assert path is not None
        self.draft_path = path
        with open(os.path.join(path, "config.json")) as f:
            self.draft_hf_config = json.load(f)
        self.block_size = int(self.draft_hf_config["block_size"])
        self.mask_token_id = int(self.draft_hf_config["mask_token_id"])
        self.offsets = torch.arange(self.block_size, device=device)
        self.use_graphs = self.device.type == "cuda"

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        self.use_graphs = self.use_graphs and cudagraph_mode != CUDAGraphMode.NONE

    def capture(self) -> None:
        pass

    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        with set_default_torch_dtype(self.dtype), self.device:
            model = HY4DFlyDraftModel(self.draft_hf_config, prefix="dfly2.")
        with safe_open(os.path.join(self.draft_path, "model.safetensors"), "pt") as f:
            loaded = model.load_weights(
                (k, f.get_tensor(k).to(self.device))
                for k in f.keys()  # noqa: SIM118
            )
        missing = {n for n, _ in model.named_parameters()} - loaded
        if missing:
            raise ValueError(f"DFly2 drafter weights missing: {sorted(missing)}")
        for _, module in model.named_modules():
            method = getattr(module, "quant_method", None)
            if isinstance(method, QuantizeMethodBase):
                method.process_weights_after_loading(module)

        self.first_moe = model.layers[0].mlp.experts.layer_name
        self.target = (
            target_model.get_language_model()
            if hasattr(target_model, "get_language_model")
            else target_model
        )
        layers = self.target.model.layers
        self.paired = [layers[i].self_attn for i in model.cfg.target_kv_layers]
        width = max(attn.width // attn.dcp_world for attn in self.paired)
        self.capture_buf = SelectionCapture(
            model.cfg.target_kv_layers,
            self.max_num_reqs,
            self.block_size,
            width,
            self.device,
        )
        for attn in self.paired:
            attn.selection_capture = self.capture_buf
        self._init_inputs(width)
        logger.info(
            "Loaded DFly2 drafter (%d layers) paired with target layers %s.",
            model.cfg.num_layers,
            list(model.cfg.target_kv_layers),
        )
        return model

    def set_attn(self, model_state, kv_cache_config, block_tables, *args, **kw) -> None:
        self.rope_state = model_state.rope_state

    def _init_inputs(self, width: int) -> None:
        """Persistent draft inputs, so one CUDA graph per batch size can replay."""
        layers, n, s = len(self.paired), self.max_num_reqs, self.block_size
        dev = self.device
        hidden = self.draft_model_config.hf_text_config.hidden_size
        self.inputs = {
            "anchors": torch.zeros(n, dtype=torch.long, device=dev),
            "rope_positions": torch.zeros(n, s, dtype=torch.long, device=dev),
            "prev_hidden": torch.zeros(n, hidden, dtype=self.dtype, device=dev),
            "slots": torch.zeros(layers, n, width, dtype=torch.int32, device=dev),
            "counts": torch.zeros(layers, n, dtype=torch.int32, device=dev),
            "drafts": torch.zeros(n, s - 1, dtype=torch.long, device=dev),
        }
        graph_sizes = self.vllm_config.kernel_config.sm70_graph_sizes
        buckets = graph_sizes.dfly2_draft_request_sizes if graph_sizes else None
        if buckets is None:
            buckets = (1, 2, 4, 8, 16, 32, n)
        self.graph_sizes = sorted({min(b, n) for b in buckets})
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.graph_pool = None

    def _draft(self, reqs: int) -> None:
        buf = self.inputs
        anchors = buf["anchors"][:reqs]
        block_ids = anchors[:, None].repeat(1, self.block_size)
        block_ids[:, 1:] = self.mask_token_id
        contexts = []
        for i, attn in enumerate(self.paired):
            # Host-placed main K/V has no GPU cache; an empty tensor of the
            # row dtype stands in for unpacking. ``host_history`` is bound by
            # the host KV engine on host-placed layers only.
            host = getattr(attn.attn, "host_history", None)
            cache = (
                attn.attn.kv_cache
                if host is None
                else torch.empty(0, dtype=attn.attn.spec.dtype, device=self.device)
            )
            contexts.append(
                DraftContext(
                    cache,
                    buf["slots"][i, :reqs],
                    buf["counts"][i, :reqs],
                    attn.dcp_group,
                    host,
                )
            )
        with set_forward_context(None, self.vllm_config):
            # With ordered MoE dispatch, start at the drafter's first MoE layer
            # (the target's layers come first in the registry).
            ctx = get_forward_context()
            if ctx.all_moe_layers:
                ctx.moe_layer_index = ctx.all_moe_layers.index(self.first_moe)
            embed = self.target.embed_input_ids
            buf["drafts"][:reqs] = self.model.draft(
                embed(block_ids),
                buf["prev_hidden"][:reqs],
                anchors,
                buf["rope_positions"][:reqs],
                contexts,
                embed,
                self._lm_head_argmax,
            )

    def _capture(self, reqs: int) -> torch.cuda.CUDAGraph:
        """Capture the whole draft step for ``reqs`` requests on first use."""
        graph = torch.cuda.CUDAGraph()
        # graph_capture switches TP/DCP collectives to their capturable mode.
        with graph_capture(self.device) as ctx:
            for _ in range(2):
                self._draft(reqs)
            with torch.cuda.graph(graph, pool=self.graph_pool, stream=ctx.stream):
                self._draft(reqs)
        self.graph_pool = graph.pool()
        self.graphs[reqs] = graph
        logger.info("Captured the DFly2 draft step for %d requests.", reqs)
        return graph

    def _lm_head_argmax(self, hidden: torch.Tensor) -> torch.Tensor:
        logits = self.target.compute_logits(hidden)
        return logits.argmax(dim=-1)

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        num_tokens_across_dp: torch.Tensor | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        output_copy_event: torch.cuda.Event | None = None,
        sampled_token_ids_cpu: np.ndarray | None = None,
        num_sampled_tokens_cpu: np.ndarray | None = None,
        all_token_ids_cpu: np.ndarray | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        drafts = self.draft_tokens[:num_reqs]
        if dummy_run or is_profile or num_reqs == 0:
            drafts.zero_()
            return drafts

        # The last accepted row of each request and the slot of the capture
        # that holds its selection (the capture keeps the last block_size rows).
        rows, slot = anchor_rows(
            input_batch.query_start_loc[1 : num_reqs + 1],
            num_rejected[:num_reqs],
            self.block_size,
        )
        reqs = torch.arange(num_reqs, device=self.device)
        graph_reqs = next((n for n in self.graph_sizes if n >= num_reqs), None)
        draft_reqs = num_reqs if graph_reqs is None else graph_reqs
        buf = self.inputs
        # Padded rows read no context; their drafts are discarded.
        buf["counts"][:, num_reqs:draft_reqs] = 0
        req_indices = input_batch.idx_mapping[:num_reqs]
        buf["anchors"][:num_reqs] = last_sampled[req_indices, 0]
        rope_anchor = input_batch.positions[rows].long() + 1
        if self.rope_state is not None:
            # All three generated axes use the same offset. Context slots
            # still come from the target's logical selection capture.
            rope_anchor += self.rope_state.prefill_delta.gpu[req_indices]
        buf["rope_positions"][:num_reqs] = rope_anchor[:, None] + self.offsets[None]
        buf["prev_hidden"][:num_reqs] = last_hidden_states[rows]
        buf["slots"][:, :num_reqs] = self.capture_buf.slots[:, reqs, slot]
        buf["counts"][:, :num_reqs] = self.capture_buf.counts[:, reqs, slot]

        graph = None
        if graph_reqs is not None:
            graph = self.graphs.get(graph_reqs)
            if graph is None and self.use_graphs:
                graph = self._capture(graph_reqs)
        if graph is not None:
            graph.replay()
        else:
            self._draft(draft_reqs)
        drafts.copy_(buf["drafts"][:num_reqs])
        return drafts
