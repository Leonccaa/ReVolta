# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native inference for mistralai/NemoChonk-Nano-95B-A7B-Preview.

Architecture reference: mistral/Mistral5-NemoChonk-Preview@16916ca8,
vllm/models/mistral/mistral_large5/nvidia/{model,wide_residual,moe,mtp}.py.
"""

from collections import defaultdict
from collections.abc import Iterable

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.mamba_utils import get_temporal_copy_spec
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.v1.lane.scope import register_lane_support

from . import mistral5_sm70 as sm70
from .interfaces import HasInnerState, IsHybrid, SupportsMultiModal
from .mistral5_attention import GDP, SparseMQA, state_shapes
from .mistral5_moe import Experts, FeedForward, linear, rms
from .pixtral import (
    PixtralDummyInputsBuilder,
    PixtralForConditionalGeneration,
    PixtralMultiModalProcessor,
    PixtralProcessingInfo,
    VisionLanguageAdapter,
)
from .utils import (
    _merge_multimodal_embeddings,
    make_empty_intermediate_tensors_factory,
    maybe_prefix,
)


class Reader(nn.Module):
    def __init__(self, streams):
        super().__init__()
        self.read_logit = nn.Parameter(torch.empty(streams, dtype=torch.float32))

    def forward(self, streams, norm):
        read = (streams * self.read_logit.sigmoid()[None, :, None]).sum(1)
        return rms(read, norm.weight, norm.eps).to(norm.weight.dtype)


class Connection(Reader):
    def __init__(self, config):
        wide = config.residual["wide_residual"]
        super().__init__(wide["num_residuals"])
        self.forget = wide["retention"]["max_forget"]
        self.write_logit = nn.Parameter(torch.empty_like(self.read_logit))
        self.retention_logit = nn.Parameter(torch.empty_like(self.read_logit))

    def write(self, streams, update):
        retain = 1 - self.forget * (-self.retention_logit).sigmoid()
        write = 2 * self.write_logit.sigmoid()
        return torch.addcmul(
            streams * retain[None, :, None],
            update[:, None, :].float(),
            write[None, :, None],
        )


class Block(nn.Module):
    def __init__(self, config, tp, prefix, mixer, ffn, *, wide=True):
        super().__init__()
        d = config.hidden_size
        self.eps = config.rms_norm_eps
        self.attention_norm = nn.RMSNorm(d, eps=self.eps)
        self.wide = wide
        if wide:
            self.attention_connection = Connection(config)
        self.attention = (GDP if mixer == "M" else SparseMQA)(
            config, tp, prefix + ".attention"
        )
        self.ffn_type = ffn
        if ffn:
            self.ffn_norm = nn.RMSNorm(d, eps=self.eps)
            if wide:
                self.ffn_connection = Connection(config)
        if ffn == "-":
            self.ffn = FeedForward(config, config.intermediate_size, tp)
        elif ffn == "E":
            moe = config.moe
            dim = moe["expert_latent_dim"]
            if wide:
                self.shortcut_moe_reader = Reader(
                    config.residual["wide_residual"]["num_residuals"]
                )
            self.shortcut_moe_pre_norm = nn.RMSNorm(d, eps=self.eps)
            self.gate = linear(d, moe["num_experts"])
            self.router_biases = nn.Parameter(
                torch.empty(moe["num_experts"], dtype=torch.float32)
            )
            self.routed_expert_down_proj = linear(d, dim)
            self.experts = Experts(config, tp)
            self.routed_expert_norm = nn.RMSNorm(dim, eps=self.eps)
            self.routed_expert_up_proj = linear(dim, d)
            self.shared_experts = FeedForward(config, moe["expert_hidden_dim"], tp)

    def forward(self, streams, positions, row_indices=None):
        # The shortcut reads the pre-attention streams. Only the shared
        # expert consumes the post-attention FFN input.
        if self.wide:
            if self.ffn_type == "E":
                shortcut = self.shortcut_moe_reader(streams, self.shortcut_moe_pre_norm)
            x = self.attention_connection(streams, self.attention_norm)
            streams = self.attention_connection.write(
                streams, self.attention(x, positions)
            )
            if not self.ffn_type:
                return streams
            x = self.ffn_connection(streams, self.ffn_norm)
        else:
            # The MTP block uses an ordinary single residual stream.
            shortcut = self.shortcut_moe_pre_norm(streams)
            streams = streams + self.attention(self.attention_norm(streams), positions)
            if row_indices is not None:
                # Only the last row of each prompt needs the predictor's FFN.
                streams = streams[row_indices]
                shortcut = shortcut[row_indices]
            x = self.ffn_norm(streams)
        if self.ffn_type == "E":
            if hasattr(self, "shortcut_weights"):
                latent, logits = sm70.project(shortcut, self.shortcut_weights).split(
                    [self.routed_expert_down_proj.out_features, self.gate.out_features],
                    -1,
                )
            else:
                latent = self.routed_expert_down_proj(shortcut)
                logits = self.gate(shortcut)
            routed = self.experts(latent, logits, self.router_biases)
            routed = rms(routed, self.routed_expert_norm.weight, self.eps)
            output = self.routed_expert_up_proj(routed) + self.shared_experts(x)
        else:
            output = self.ffn(x)
        return (
            self.ffn_connection.write(streams, output)
            if self.wide
            else streams + output
        )


class HybridState(HasInnerState, IsHybrid):
    @staticmethod
    def skip_checkpoint_weight(name: str) -> bool:
        return name.startswith("mtp_") or name.endswith(".qscale_weight")

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config):
        return state_shapes(
            vllm_config.model_config.hf_text_config,
            vllm_config.parallel_config.tensor_parallel_size,
        )

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config):
        return vllm_config.model_config.dtype, torch.float32

    @classmethod
    def get_mamba_state_copy_func(cls):
        # Both tensors store a complete snapshot in each speculative slot.
        return get_temporal_copy_spec, get_temporal_copy_spec


class Mistral5NanoForCausalLM(nn.Module, HybridState):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        model = vllm_config.model_config
        parallel = vllm_config.parallel_config
        config = model.hf_text_config
        self.tp = parallel.tensor_parallel_size
        self.sm70 = sm70.enabled(vllm_config)
        if self.sm70:
            from vllm.config import CompilationMode, CUDAGraphMode
            from vllm.platforms import current_platform

            cc = vllm_config.compilation_config
            if not (
                self.tp == 4
                and current_platform.is_device_capability(70)
                and vllm_config.use_v2_model_runner
                and vllm_config.cache_config.cache_dtype
                in ("int8", "int8_per_token_head")
                and cc.mode == CompilationMode.NONE
                and cc.cudagraph_mode
                in (CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY)
            ):
                raise ValueError(
                    "Nano SM70 requires V2, TP4 V100, INT8 KV, "
                    "compilation mode NONE and NONE or FULL_DECODE_ONLY graphs"
                )
        if (
            (not model.enforce_eager and not self.sm70)
            or parallel.pipeline_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or vllm_config.cache_config.cache_dtype
            not in ("auto", "float16", "int8", "int8_per_token_head")
            or model.dtype != torch.float16
        ):
            raise ValueError(
                "Nano requires eager or SM70, FP16 model, FP16 or INT8 KV, "
                "no pipeline or context parallelism"
            )
        mode = vllm_config.cache_config.mamba_cache_mode
        if mode != "none" and not (mode == "align" and vllm_config.use_v2_model_runner):
            raise ValueError("Nano prefix caching requires V2 and aligned GDP states")
        spec = vllm_config.speculative_config
        if spec and (
            spec.method != "mtp"
            or spec.gdn_spec_state_replay
            or spec.num_speculative_tokens > config.mtp["depth"]
        ):
            raise ValueError(
                "Mistral 5 Nano requires native MTP depth 1-3 with GDP state slots"
            )
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], config.hidden_size
        )
        self.tok_embeddings = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "tok_embeddings"),
        )
        self.layers = nn.ModuleList()
        self.slot_to_block = []
        pattern = config.hybrid_layer_pattern
        for i, symbol in enumerate(pattern):
            if symbol in "M*":
                name = maybe_prefix(prefix, f"layers.{len(self.layers)}")
                ffn = pattern[i + 1 : i + 2]
                block = Block(
                    config, self.tp, name, symbol, ffn if ffn in ("E", "-") else ""
                )
                self.layers.append(block)
                vllm_config.compilation_config.static_forward_context[
                    block.attention.prefix
                ] = block.attention
            self.slot_to_block.append(len(self.layers) - 1)
        self.streams = config.residual["wide_residual"]["num_residuals"]
        self.wide_residual_readout = Reader(self.streams)
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.output = ParallelLMHead(
            config.vocab_size, config.hidden_size, prefix=maybe_prefix(prefix, "output")
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)

    @property
    def model(self):
        # Pixtral and the MTP loader access the backbone via .model.
        return self

    @property
    def embed_tokens(self):
        return self.tok_embeddings

    @property
    def lm_head(self):
        return self.output

    def embed_input_ids(self, input_ids):
        return self.tok_embeddings(input_ids)

    def forward(
        self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None
    ):
        x = self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        streams = x.float()[:, None, :].expand(-1, self.streams, -1)
        for block in self.layers:
            streams = block(streams, positions)
        return self.wide_residual_readout(streams, self.norm)

    def compute_logits(self, hidden_states):
        return self.logits_processor(self.output, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return load_nano_weights(self, weights, self.slot_to_block)


def load_nano_weights(model, weights, slot_to_block):
    params = dict(model.named_parameters())
    loaded = set()
    experts = defaultdict(set)
    rank = get_tensor_model_parallel_rank()
    for name, weight in weights:
        if name.startswith(
            ("mtp_", "vision_", "patch_merger.", "pre_mm_projector_norm.")
        ) or name.endswith(".qscale_weight"):
            continue
        expert = None
        if name.startswith("layers."):
            _, slot, rest = name.split(".", 2)
            block = slot_to_block[int(slot)]
            rest = (
                rest.replace("ffn.ffn.", "ffn.")
                .replace("_connection.reader.", "_connection.")
                .replace("_connection.writer.discount.", "_connection.")
                .replace("_connection.writer.", "_connection.")
            )
            if rest.startswith("experts."):
                _, index, projection, leaf = rest.split(".")
                expert = int(index)
                rest = f"experts.{projection}.{leaf}"
            name = f"layers.{block}.{rest}"
        param = params[name]
        if expert is not None:
            axis = model.layers[block].experts.get_submodule(projection).axis
            target = param[expert]
            experts[name].add(expert)
        else:
            axis = getattr(param, "tp_axis", None)
            target = param
        if axis is not None:
            weight = weight.chunk(model.tp, dim=axis)[rank]
        loader = getattr(param, "weight_loader", default_weight_loader)
        loader(target, weight)
        loaded.add(name)
    for name, seen in experts.items():
        if len(seen) != params[name].shape[0]:
            raise ValueError(f"Incomplete expert weights for {name}")
    if getattr(model, "sm70", False):
        sm70.prepare(model)
    return loaded


@MULTIMODAL_REGISTRY.register_processor(
    PixtralMultiModalProcessor,
    info=PixtralProcessingInfo,
    dummy_inputs=PixtralDummyInputsBuilder,
)
class Mistral5NanoForConditionalGeneration(
    PixtralForConditionalGeneration, HybridState
):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if (
            isinstance(self.vision_language_adapter, VisionLanguageAdapter)
            and self.config.vision_config.projector_gelu_tanh_approximate
        ):
            self.vision_language_adapter.gelu.approximate = "tanh"
        if isinstance(self.pre_mm_projector_norm, RMSNorm):
            self.pre_mm_projector_norm.variance_epsilon = (
                self.config.text_config.rms_norm_eps
            )
            if self.vision_encoder.dtype == torch.float16:
                # Nano's last vision MLP can exceed 65504 even on one TP
                # shard. Keep its projection, reduction and residual in FP32
                # through the norm before the patch merger.
                mlp = self.vision_encoder.transformer.layers[-1].feed_forward
                mlp.down_proj.float()
                mlp.fp32_down_proj = True
                self.pre_mm_projector_norm.float()


# Weights are immutable. Each runner owns its GDP metadata builder and its
# scratch. The shared pages are addressed by the scheduler's block tables.
for _target in (Mistral5NanoForCausalLM, Mistral5NanoForConditionalGeneration):
    register_lane_support(_target, scoped=())


class MTPBackbone(nn.Module):
    def __init__(self, config, tp, prefix, context):
        super().__init__()
        self.tp = tp
        d = config.hidden_size
        self.norm_e = nn.RMSNorm(d, eps=config.rms_norm_eps)
        self.norm_h = nn.RMSNorm(d, eps=config.rms_norm_eps)
        self.linear = linear(2 * d, d)
        self.norm = nn.RMSNorm(d, eps=config.rms_norm_eps)
        layer = Block(config, tp, prefix, "*", "E", wide=False)
        self.layers = nn.ModuleList([layer])
        context[layer.attention.prefix] = layer.attention

    def project_inputs(self, inputs_embeds, hidden_states):
        return self.linear(
            torch.cat((self.norm_e(inputs_embeds), self.norm_h(hidden_states)), -1)
        )

    def forward(self, inputs_embeds, hidden_states, positions, row_indices=None):
        x = self.project_inputs(inputs_embeds, hidden_states)
        return self.norm(self.layers[0](x, positions, row_indices=row_indices))


@MULTIMODAL_REGISTRY.register_processor(
    PixtralMultiModalProcessor,
    info=PixtralProcessingInfo,
    dummy_inputs=PixtralDummyInputsBuilder,
)
class Mistral5NanoMTP(nn.Module, SupportsMultiModal):
    """One shared predictor, iterated by the sequential MTP proposer."""

    has_own_embed_tokens = False
    has_own_lm_head = False
    supports_last_row_prefill = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.config = vllm_config.speculative_config.draft_model_config.hf_text_config
        offset = vllm_config.model_config.get_total_num_hidden_layers()
        self.model = MTPBackbone(
            self.config,
            vllm_config.parallel_config.tensor_parallel_size,
            maybe_prefix(prefix, f"model.layers.{offset}"),
            vllm_config.compilation_config.static_forward_context,
        )
        self.model.sm70 = sm70.enabled(vllm_config)
        self.logits_processor = LogitsProcessor(self.config.vocab_size)

    def embed_input_ids(
        self, input_ids, multimodal_embeddings=None, *, is_multimodal=None
    ):
        embeds = self.model.embed_tokens(input_ids)
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return embeds
        return _merge_multimodal_embeddings(
            inputs_embeds=embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    def forward(self, input_ids, positions, hidden_states, inputs_embeds=None):
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        return self.model(inputs_embeds, hidden_states, positions)

    def forward_kv_only(self, input_ids, positions, hidden_states):
        x = self.model.project_inputs(self.embed_input_ids(input_ids), hidden_states)
        layer = self.model.layers[0]
        layer.attention.forward_kv_only(layer.attention_norm(x))

    def forward_last_rows(self, input_ids, positions, hidden_states, row_indices):
        h = self.model(
            self.embed_input_ids(input_ids),
            hidden_states,
            positions,
            row_indices=row_indices,
        )
        return h, h

    def compute_logits(self, hidden_states):
        return self.logits_processor(self.lm_head, hidden_states)

    def get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.logits_processor.get_top_tokens(self.lm_head, hidden_states)

    @staticmethod
    def skip_checkpoint_weight(name: str) -> bool:
        # Avoid reading the full target checkpoint again for one MTP layer.
        return not name.startswith("mtp_") or name.endswith(".qscale_weight")

    def load_weights(self, weights):
        draft_weights = (
            (name.removeprefix("mtp_"), w)
            for name, w in weights
            if name.startswith("mtp_")
        )
        loaded = load_nano_weights(self.model, draft_weights, [0])
        return {"model." + name for name in loaded}
