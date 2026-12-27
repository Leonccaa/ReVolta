# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
import math
from dataclasses import fields
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Literal, get_args, get_type_hints

from pydantic import (
    Field,
    ModelWrapValidatorHandler,
    SerializerFunctionWrapHandler,
    SkipValidation,
    TypeAdapter,
    ValidationInfo,
    field_validator,
    model_serializer,
    model_validator,
)
from typing_extensions import Self

from vllm.config import LoadConfig
from vllm.config.cache import CacheDType
from vllm.config.dflash2_lookup import (
    SYSTEM_FIELDS,
    DFlash2LookupConfig,
    LookupSource,
    ResolvedDFlash2Lookup,
    capture_lookup_source,
    lookup_env_factors,
    raw_speculative_input,
    resolve_lookup,
    validate_lookup_conflicts,
    validate_lookup_input,
)
from vllm.config.kernel import MoEBackend
from vllm.config.model import ModelConfig
from vllm.config.parallel import ParallelConfig
from vllm.config.sm70_dflash2 import Sm70DFlash2Config
from vllm.config.utils import config, is_init_field
from vllm.logger import init_logger
from vllm.transformers_utils.config import get_config, get_hf_text_config
from vllm.transformers_utils.gguf_utils import maybe_patch_hf_config_from_gguf
from vllm.transformers_utils.utils import maybe_model_redirect
from vllm.utils.hashing import safe_hash
from vllm.utils.import_utils import LazyLoader, has_arctic_inference
from vllm.v1.attention.backends.registry import AttentionBackendEnum

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    import vllm.model_executor.layers.quantization as me_quant
else:
    PretrainedConfig = Any

    me_quant = LazyLoader(
        "model_executor", globals(), "vllm.model_executor.layers.quantization"
    )

logger = init_logger(__name__)

MTPModelTypes = Literal[
    "deepseek_mtp",
    "mimo_mtp",
    "mimo_v2_mtp",
    "mistral5_nano_mtp",
    "glm4_moe_mtp",
    "glm4_moe_lite_mtp",
    "glm_ocr_mtp",
    "ernie_mtp",
    "nemotron_h_mtp",
    "exaone_moe_mtp",
    "exaone4_5_mtp",
    "qwen3_next_mtp",
    "qwen4_exp_mtp",
    "qwen3_5_mtp",
    "longcat_flash_mtp",
    "mtp",
    "pangu_ultra_moe_mtp",
    "step3p5_mtp",
    "hy_v3_mtp",
    "gemma4_mtp",
]
NgramGPUTypes = Literal["ngram_gpu"]
DFlashModelTypes = Literal["dflash"]
DFlashDDTreeModelTypes = Literal["dflash_ddtree"]
DSparkModelTypes = Literal["dspark"]
DDTreeBuildMode = Literal["best_first", "root_leaf", "spine_leaf"]
EagleModelTypes = Literal[
    "eagle",
    "eagle3",
    "extract_hidden_states",
    MTPModelTypes,
    DFlashModelTypes,
    DFlashDDTreeModelTypes,
    DSparkModelTypes,
]
SpeculativeMethod = Literal[
    "dfly2",
    "ngram",
    "medusa",
    "mlp_speculator",
    "draft_model",
    "suffix",
    "custom_class",
    EagleModelTypes,
    NgramGPUTypes,
]
RejectionSampleMethod = Literal["standard", "synthetic"]
DraftSampleMethod = Literal["greedy", "probabilistic"]


def _dfly2_block_size(model: str) -> int:
    """Block size (anchor + drafts) declared by a local DFly2 drafter."""
    import json
    import os

    path = os.path.join(model, "config.json")
    with open(path) as f:
        return int(json.load(f)["block_size"])


def _get_dflash2_checkpoint_draft_tokens(hf_config: Any) -> int | None:
    """Return the checkpoint-native DFlash2 draft width when declared."""
    dflash_config = getattr(hf_config, "dflash_config", None) or {}
    selector_top_k = int(dflash_config.get("selector_top_k", 0) or 0)
    block_size = int(dflash_config.get("block_size", 0) or 0)
    if selector_top_k <= 0 or block_size <= 1:
        return None
    return block_size - 1


def get_dflash_model_draft_tokens(speculative_config: Any) -> int:
    """Return the block width produced by the DFlash checkpoint itself.

    Lookup-augmented DFlash2 may hand a wider proposal to the target, but its
    model/convolutions must retain the block size used during training.
    """
    verify_tokens = int(getattr(speculative_config, "num_speculative_tokens", 0) or 0)
    if getattr(speculative_config, "method", None) != "dflash" or not getattr(
        speculative_config, "ngram_assist", False
    ):
        return verify_tokens

    draft_model_config = getattr(speculative_config, "draft_model_config", None)
    hf_config = getattr(draft_model_config, "hf_config", None)
    trained_tokens = _get_dflash2_checkpoint_draft_tokens(hf_config)
    if trained_tokens is not None and trained_tokens < verify_tokens:
        return trained_tokens
    return verify_tokens


def check_dflash_concurrency_drafts(
    policy: dict[int, int] | None,
    *,
    dflash: bool,
    ngram_assist: bool,
    num_speculative_tokens: int,
) -> None:
    """Reject a ``dflash_concurrency_drafts`` policy that cannot apply."""
    if not policy:
        return
    if not dflash or ngram_assist:
        raise ValueError(
            "dflash_concurrency_drafts needs method='dflash' without ngram_assist."
        )
    for min_reqs, drafts in policy.items():
        if isinstance(min_reqs, bool) or isinstance(drafts, bool):
            raise ValueError(
                "dflash_concurrency_drafts takes integer request counts and drafts; "
                f"got {min_reqs!r}: {drafts!r}."
            )
        if int(min_reqs) < 2 or not 0 < int(drafts) <= num_speculative_tokens:
            raise ValueError(
                "dflash_concurrency_drafts maps a running-request count >= 2 to "
                f"1..num_speculative_tokens drafts; got {min_reqs}: {drafts}."
            )


def uses_adaptive_dflash_lookup(speculative_config: Any) -> bool:
    """Whether DFlash2 can switch between model and augmented widths."""
    verify_tokens = int(getattr(speculative_config, "num_speculative_tokens", 0) or 0)
    return (
        getattr(speculative_config, "method", None) == "dflash"
        and bool(getattr(speculative_config, "ngram_assist", False))
        and 0 < get_dflash_model_draft_tokens(speculative_config) < verify_tokens
    )


def match_target_rope_scaling(target, draft) -> bool:
    """Rotate MTP draft positions exactly like a window-extended target.

    The stock MTP checkpoint ships its target's native RoPE. When the target
    serves a longer window with scaled RoPE (YaRN), the draft attends over the
    same positions and must use the same scaling and position range. Returns
    whether the draft config was changed.
    """
    if target is None or draft is None:
        return False
    target_text, draft_text = target.hf_text_config, draft.hf_text_config
    target_rope = dict(getattr(target_text, "rope_parameters", None) or {})
    draft_rope = dict(getattr(draft_text, "rope_parameters", None) or {})
    if target_rope.get("rope_type", "default") == "default":
        return False
    if draft_rope.get("rope_type", "default") != "default":
        return False
    if target_rope.get("rope_theta") != draft_rope.get("rope_theta"):
        return False
    draft_text.rope_parameters = target_rope
    draft_text.max_position_embeddings = target_text.max_position_embeddings
    logger.info(
        "MTP draft RoPE follows the target's %s scaling over %d positions.",
        target_rope.get("rope_type"),
        target_text.max_position_embeddings,
    )
    return True


@config
class SpeculativeConfig:
    """Configuration for speculative decoding."""

    enforce_eager: bool | None = None
    """Override the default enforce_eager from model_config"""
    # General speculative decoding control
    num_speculative_tokens: int = Field(default=None, gt=0)  # type: ignore[assignment]
    """The number of speculative tokens, if provided. It will default to the
    number in the draft model config if present; selector-based DFlash2 uses
    checkpoint ``block_size - 1``. Otherwise, it is required."""
    num_speculative_tokens_per_batch_size: list[tuple[int, int, int]] | None = None
    """Batch-size schedule used to dynamically choose speculative-token count.

    Each entry is ``(range_start, range_end, num_speculative_tokens)`` with an
    inclusive batch-size range.
    """
    model: str | None = None
    """The name of the draft model, eagle head, or additional weights, if
    provided."""
    method: SpeculativeMethod | None = None
    """The name of the speculative method to use. If users provide and set the
    `model` param, the speculative method type will be detected automatically
    if possible, if `model` param is not provided, the method name must be
    provided.

    If using `ngram` method, the related configuration `prompt_lookup_max` and
    `prompt_lookup_min` should be considered."""
    draft_tensor_parallel_size: int | None = Field(default=None, ge=1)
    """The degree of the tensor parallelism for the draft model. Can only be 1
    or the same as the target model's tensor parallel size."""
    tensor_parallel_size: int | None = None
    """Users should pass "draft_tensor_parallel_size". This parameter's purpose is to
    warn users when they mistakenly provide the wrong argument."""

    # Draft model configuration
    draft_qpn8_head: bool = True
    """By default, use a channel-QPN8 vocabulary projection for eligible
    greedy Flash-Next MTP drafts on SM70. The original shared head remains
    unchanged for verification and full logits. Set to False to use the
    original draft projection; unsupported heads already fall back to it.
    """

    mtp_expert_quantization: Literal["fp8", "q8_0", "fp16"] | None = None
    """Select the routed-expert format for Qwen4Exp MTP on SM70. The default
    packs floating-point or block-FP8 draft experts into Q8_0 and otherwise
    follows the checkpoint. Use fp8 for FP8 experts or fp16 for the FP16
    reference. Target weights are unchanged.
    """
    quantization: me_quant.QuantizationMethods | str | None = None
    """Quantization method that was used to quantize the draft model weights.
    If `None`, we assume the model weights are not quantized. Note that it only
    takes effect when using the draft model-based speculative method."""
    moe_backend: MoEBackend | None = None
    """MoE backend to use for the draft model. When `None`, the draft model
    inherits the target model's `--moe-backend` setting. Useful when the
    drafter and generator require different MoE kernels (e.g. quantized
    generator with unquantized drafter)."""
    attention_backend: AttentionBackendEnum | None = None
    """Attention backend to use for the draft model. When `None`, the backend is
    automatically selected. Useful when the drafter requires a different attention
    backend (e.g. DFlash needs a non-causal-capable backend like FLASH_ATTN)."""
    kv_cache_dtype: CacheDType | None = None
    """KV cache dtype for the draft model. When ``None``, the draft inherits
    the target cache dtype, except for SM70 DFlash with a quantized target,
    which is resolved to ``auto`` during draft model loading. Qwen4Exp QSA
    MTP accepts ``int8_per_token_head`` and ``int8`` for the same planar
    INT8 cache with round-to-nearest-even and FP32 scales per token and head.
    """
    max_model_len: int | None = Field(default=None, ge=1)
    """The maximum model length of the draft model. Used when testing the
    ability to skip speculation for some sequences."""
    revision: str | None = None
    """The specific model version to use for the draft model. It can be a
    branch name, a tag name, or a commit id. If unspecified, will use the
    default version."""
    code_revision: str | None = None
    """The specific revision to use for the draft model code on Hugging Face
    Hub. It can be a branch name, a tag name, or a commit id. If unspecified,
    will use the default version."""
    index_share_for_mtp_iteration: bool | None = None
    """Override whether MTP iterations reuse the first step's sparse indices.
    If ``None``, use the value from the draft model's Hugging Face config."""

    # Advanced control
    disable_padded_drafter_batch: bool = False
    """Disable input padding for speculative decoding. If set to True,
    speculative input batches can contain sequences of different lengths,
    which may only be supported by certain attention backends. This currently
    only affects the EAGLE method of speculation."""
    use_local_argmax_reduction: bool | None = None
    """Use vocab-parallel local argmax instead of all-gathering full logits
    for draft token generation. Reduces communication from O(vocab_size) to
    O(2 * tp_size) per token. Only applies to greedy draft selection in
    non-tree speculation. ``None`` automatically enables the SM70
    FP16 Qwen4Exp MTP route with greedy drafts at any TP size above 1. Explicit booleans
    override automatic selection; other routes retain full-logits selection."""

    # Ngram proposer configuration
    prompt_lookup_max: int | None = Field(default=None, ge=1)
    """Maximum size of ngram token window when using Ngram proposer, required
    when method is set to ngram."""
    prompt_lookup_min: int | None = Field(default=None, ge=1)
    """Minimum size of ngram token window when using Ngram proposer, if
    provided. Defaults to 1."""
    ngram_assist: bool = False
    """Combine prompt-ngram lookup with DFlash2. At the checkpoint-native
    width, full hits may skip the DFlash2 query and selector. If
    ``num_speculative_tokens`` is wider than the checkpoint block, DFlash2
    keeps its trained width and lookup may fill the extra target-verification
    positions. Only valid with ``method='dflash'`` and a DFlash2 selector
    capability."""

    dflash_concurrency_drafts: dict[int, int] | None = None
    """Deprecated DFlash alias for ``num_speculative_tokens_per_batch_size``.
    Each ``{min_scheduled_requests: draft_tokens}`` entry applies from its
    threshold up to the next one. Below the first threshold, use
    ``num_speculative_tokens``."""

    # Alternative drafting strategies
    parallel_drafting: bool = False
    """Enable parallel drafting, where all speculative tokens are generated
    in parallel rather than sequentially. This can improve performance but
    requires the speculative model be trained to support parallel drafting.
    Only compatible with EAGLE and draft model methods."""

    # DFlash DDTree experimental configuration.
    ddtree_budget: int | None = Field(default=None, ge=1)
    """Maximum number of non-root DDTree verifier nodes. Defaults to
    num_speculative_tokens for method='dflash_ddtree'."""
    ddtree_top_k: int | None = Field(default=None, ge=1)
    """Per-depth DFlash candidate count used to build DDTree branches. Defaults
    to the DDTree node budget, matching the reference implementation."""
    ddtree_chain_seed: bool = False
    """Seed the DDTree with the top-1 chain before best-first branch expansion.
    Defaults to ``False`` to match the reference DDTree best-first expansion.
    Set to ``True`` to force a top-1 spine before branch expansion."""
    ddtree_tree_mode: DDTreeBuildMode = "best_first"
    """DDTree topology. ``best_first`` preserves cumulative-score expansion.
    ``root_leaf``/``spine_leaf`` preserve the top-1 chain and attach alternative
    candidates only as leaves under the top-1 spine."""
    ddtree_disable_tree_verify: bool = False
    """Use the flat DFlash path instead of DDTree tree verification."""

    # required configuration params passed from engine
    target_model_config: SkipValidation[ModelConfig] = None  # type: ignore
    """The configuration of the target model."""
    target_parallel_config: SkipValidation[ParallelConfig] = None  # type: ignore
    """The parallel configuration for the target model."""

    # params generated in the post-init stage
    draft_model_config: SkipValidation[ModelConfig] = None  # type: ignore
    """The configuration of the draft model initialized internal."""
    draft_parallel_config: SkipValidation[ParallelConfig] = None  # type: ignore
    """The parallel configuration for the draft model initialized internal."""

    # Suffix decoding configuration
    suffix_decoding_max_tree_depth: int = 24
    """The maximum depth of the suffix decoding global and prompt trees. The
    tree depth limits the sum of the prefix match and speculation lengths."""

    suffix_decoding_max_cached_requests: int = 10000
    """The maximum number of requests to cache in the global suffix tree. If
    exceeded, will trigger eviction in FIFO order. If set to 0, the global
    suffix tree is disabled and past responses are not cached (prompt trees
    are still used)."""

    suffix_decoding_max_spec_factor: float = 1.0
    """The maximum spec factor for suffix decoding. The spec factor controls
    speculation lengths based on the prefix match length: max_spec_tokens =
    max_spec_factor * prefix_match_length."""

    suffix_decoding_min_token_prob: float = 0.1
    """The minimum token probability for suffix decoding. Will only speculate
    tokens with estimated probability (based on frequency counts) greater than
    or equal to this value."""

    draft_load_config: LoadConfig | None = None
    """Load config for the draft model. If not specified, will use the load
    config from the target model."""

    rejection_sample_method: RejectionSampleMethod = "standard"
    """The rejection sampling method to use. 'standard' uses probabilistic
    rejection sampling (with or without cached draft logits, controlled by
    draft_sample_method). 'synthetic' accepts draft tokens with a decaying
    probability calibrated to synthetic_acceptance_rate."""

    synthetic_acceptance_rates: list[float] | None = None
    """Per-position *unconditional* acceptance rates for synthetic rejection
    sampling. Position i's entry is the marginal probability that the first
    i+1 draft tokens are all accepted; the list must have length
    num_speculative_tokens, each entry in [0, 1], and be monotonically
    non-increasing. Only valid when rejection_sample_method is 'synthetic'.
    Mutually exclusive with synthetic_acceptance_length."""

    synthetic_acceptance_length: float | None = None
    """Target mean acceptance length for synthetic rejection sampling, in
    [1, num_speculative_tokens + 1]. Resolved internally to
    synthetic_acceptance_rates. Only valid when rejection_sample_method is 'synthetic'.
    Mutually exclusive with synthetic_acceptance_rates."""

    @staticmethod
    def _acceptance_length_to_rates(length: float, n: int) -> list[float]:
        """Mean acceptance length to unconditional per-position rates, using
        the minimum-variance schedule."""
        num_drafts = length - 1  # expected number of accepted draft tokens
        num_full = int(num_drafts)
        return (
            [1.0] * num_full + [num_drafts - num_full] + [0.0] * (n - num_full - 1)
        )[:n]

    @staticmethod
    def _resolve_synthetic_acceptance_rates(
        n: int,
        rates: list[float] | None,
        length: float | None,
    ) -> list[float]:
        """Return per-position unconditional acceptance rates from exactly one
        of `rates` or `length` (validates range, length, and monotonicity)."""
        if (rates is None) == (length is None):
            raise ValueError(
                "rejection_sample_method='synthetic' requires exactly one of "
                "synthetic_acceptance_rates or synthetic_acceptance_length."
            )
        if rates is not None:
            if len(rates) != n:
                raise ValueError(
                    f"synthetic_acceptance_rates must have length {n}, got {rates}."
                )
            if not all(0.0 <= r <= 1.0 for r in rates):
                raise ValueError(
                    f"synthetic_acceptance_rates entries must be in [0, 1], "
                    f"got {rates}."
                )
            if any(rates[i] > rates[i - 1] for i in range(1, n)):
                raise ValueError(
                    f"synthetic_acceptance_rates must be non-increasing, got {rates}."
                )
            return list(rates)
        assert length is not None
        if not 1.0 <= length <= float(n + 1):
            raise ValueError(
                f"synthetic_acceptance_length must be in [1, {n + 1}], got {length}."
            )
        return SpeculativeConfig._acceptance_length_to_rates(length, n)

    draft_sample_method: DraftSampleMethod = "greedy"
    """How the draft model samples tokens. 'greedy' always picks the argmax
    token, and the draft probabilities are treated as one-hot during rejection
    sampling. 'probabilistic' samples stochastically from the draft
    distribution and uses the full draft logits for the probability ratio test
    during rejection sampling. This comes at the cost of additional GPU memory
    usage."""

    dspark_confidence_threshold: float = Field(default=0.0, ge=0.0, le=1.0)
    """Conditional-acceptance threshold for DSpark prefix scheduling. A value
    of zero keeps every proposed position. Positive values retain only the
    leading positions whose calibrated confidence is at least the threshold."""

    dspark_confidence_temperatures: list[float] | None = None
    """Optional positive per-position temperatures applied to DSpark confidence
    logits before prefix scheduling. The list must match num_speculative_tokens."""

    dspark_max_verification_tokens: int | None = Field(default=None, ge=0)
    """Optional cap on DSpark draft tokens submitted to target verification.
    DSpark still generates the checkpoint's complete block; only a prefix is
    scheduled, so values below the checkpoint block size remain lossless."""

    sm70_dflash2: Sm70DFlash2Config = Field(default_factory=Sm70DFlash2Config)
    """Per-engine SM70 DFlash2 verifier policy; automatic when not specified."""

    dflash2_lookup: DFlash2LookupConfig | None = None
    """Native seven-token GPU lookup configuration; runtime integration is pending."""

    gdn_state_replay: bool | None = None
    """Replay accepted target GDN inputs for MTP on SM70 with Model Runner V2,
    synchronous scheduling and align caching. None enables MTP replay on the
    supported route; False disables it.
    DFlash continues to use sm70_dflash2.spec_state_replay.
    """

    gdn_deferred_commit_metadata: bool | None = None
    """Next-round native GDN commit. None enables it automatically for supported
    SM70 AWQ linear DFlash with asynchronous scheduling and GPU-only KV
    (no long-context KV or KV connector), unless state replay is explicitly
    disabled or fused GDN verification explicitly enabled. True explicitly
    enables it and raises for unsupported configurations. False disables it."""

    gdn_state_replay_graph: bool | None = None
    """Capture accepted-state replay for FULL verify shapes; mixed steps are eager.

    None uses sm70_dflash2.spec_state_replay_graph for DFlash and True for
    other methods. An explicit value overrides the legacy graph switch.
    Only effective when GDN state replay resolves on.
    """

    exact_end_draft_threshold: int | None = Field(default=None, ge=1)
    """Finish within this many remaining output tokens without verification,
    capped by the draft width. Also limit verification to the output budget.
    Applies to DSD with GDN state replay and prefix caching. None keeps the
    existing scheduling policy."""

    gdn_spec_state_replay: bool = Field(default=False, init=False)
    """Resolved by VllmConfig: GDN layers replay accepted tokens rather than
    keeping one state block per speculative position (gdn_state_replay for MTP,
    or sm70_dflash2.spec_state_replay for DFlash)."""

    @model_validator(mode="wrap")
    @classmethod
    def _capture_lookup_before_normalization(
        cls, data: Any, handler: ModelWrapValidatorHandler[Self], info: ValidationInfo
    ) -> Self:
        if isinstance(data, cls):
            return handler(data)
        raw = raw_speculative_input(cls, data)
        context = info.context or {}
        trusted = context.get("dflash2_lookup_resolved")
        source = (
            trusted.source
            if trusted is not None
            else context.get("dflash2_lookup_source") or capture_lookup_source(raw)
        )
        lookup = validate_lookup_input(raw.get("dflash2_lookup"))
        if trusted is None:
            validate_lookup_conflicts(lookup, source)
            factors = context.get("dflash2_lookup_env_factors")
            if factors is None:
                factors = lookup_env_factors()
            if source.environment:
                logger.warning_once(
                    "Legacy VLLM_DFLASH2_LOOKUP_* inputs are deprecated for new "
                    "configurations. Values are fixed at config resolution."
                )
        else:
            factors = trusted.env_factors
        result = handler(data)
        resolved = resolve_lookup(result, source, factors)
        if trusted is not None and resolved != trusted:
            raise ValueError("Inconsistent resolved DFlash2 lookup worker record")
        result.__dict__["_lookup_resolved"] = resolved
        result.__dict__["_lookup_input"] = copy.deepcopy(
            {name: value for name, value in raw.items() if name not in SYSTEM_FIELDS}
        )
        return result

    @property
    def resolved_dflash2_lookup(self) -> ResolvedDFlash2Lookup:
        return self.__dict__["_lookup_resolved"]

    def lookup_env(self, name: str) -> Any:
        """Read a legacy lookup option fixed by the configuration owner."""
        value = dict(self.resolved_dflash2_lookup.env_factors)[name]
        if not isinstance(value, (int, bool)):
            raise ValueError(f"Invalid legacy lookup environment value for {name}")
        return value

    def __replace__(self, **changes: Any) -> Self:
        """Copy normalized fields using the owner's source and environment snapshot.

        Copies without changes retain validated resolved state.
        Explicit changes update provenance and may change the resolved mode.
        Existing derived policy is retained through the normal constructor.
        """
        if not changes:
            return copy.copy(self)
        saved = self.resolved_dflash2_lookup
        changed_source = capture_lookup_source(
            changes,
            environment=saved.source.environment,
            system_fields=tuple(
                name for name in saved.source.system_fields if name not in changes
            ),
        )
        source_updates: dict[str, Any] = {
            "system_fields": changed_source.system_fields,
        }
        if "dflash2_lookup" in changes:
            source_updates.update(
                root=changed_source.root,
                keys=changed_source.keys,
                expand_keys=changed_source.expand_keys,
            )
        if "ngram_assist" in changes:
            source_updates["ngram_assist"] = changed_source.ngram_assist
        prompts = set(saved.source.prompt_fields)
        for name in ("prompt_lookup_min", "prompt_lookup_max"):
            if name in changes:
                prompts.discard(name)
                if changes[name] is not None:
                    prompts.add(name)
        source_updates["prompt_fields"] = tuple(
            name
            for name in ("prompt_lookup_min", "prompt_lookup_max")
            if name in prompts
        )
        source = LookupSource.model_validate(saved.source.model_dump() | source_updates)
        values = {
            item.name: getattr(self, item.name)
            for item in fields(self)
            if is_init_field(type(self), item.name)
        }
        # Non-ngram methods normalize unused prompt bounds to zero. Restore
        # their constructor sentinel before validating the copied fields.
        if self.method not in ("ngram", "ngram_gpu") and not self.ngram_assist:
            for name in ("prompt_lookup_min", "prompt_lookup_max"):
                if values[name] == 0:
                    values[name] = None
        values.update(changes)
        result = TypeAdapter(type(self)).validate_python(
            values,
            context={
                "dflash2_lookup_source": source,
                "dflash2_lookup_env_factors": saved.env_factors,
            },
        )
        result.gdn_spec_state_replay = self.gdn_spec_state_replay
        return result

    @classmethod
    def from_engine_args(cls, values: dict[str, Any], source: LookupSource) -> Self:
        return TypeAdapter(cls).validate_python(
            values, context={"dflash2_lookup_source": source}
        )

    @model_serializer(mode="wrap")
    def _serialize_compatible(self, handler: SerializerFunctionWrapHandler) -> Any:
        # Keep existing diagnostic serialization compatible when lookup is off.
        # Resolved transport is deliberately separate from user constructor input.
        result = handler(self)
        if self.dflash2_lookup is None or not self.dflash2_lookup.enabled:
            result.pop("dflash2_lookup", None)
        if self.gdn_state_replay is None:
            result.pop("gdn_state_replay", None)
        if self.gdn_state_replay_graph is None:
            result.pop("gdn_state_replay_graph", None)
        if self.exact_end_draft_threshold is None:
            result.pop("exact_end_draft_threshold", None)
        return result

    def to_worker_payload(self) -> dict[str, Any]:
        """JSON-safe input and resolved state; model/parallel configs travel separately.

        Keep the original input to avoid reconstructing prompt defaults as user
        intent. Target configs are supplied by the enclosing worker configuration.
        """
        raw = dict(self.__dict__["_lookup_input"])
        if isinstance(raw.get("sm70_dflash2"), Sm70DFlash2Config):
            user_fields = {
                field.name
                for field in fields(Sm70DFlash2Config)
                if is_init_field(Sm70DFlash2Config, field.name)
            }
            raw["sm70_dflash2"] = TypeAdapter(Sm70DFlash2Config).dump_python(
                raw["sm70_dflash2"], include=user_fields
            )
        derived = {
            "gdn_spec_state_replay": self.gdn_spec_state_replay,
            "sm70_dflash2": TypeAdapter(Sm70DFlash2Config).dump_python(
                self.sm70_dflash2, mode="json"
            ),
        }
        # The engine resolves the MTP expert default after input validation.
        if (
            self.mtp_expert_quantization is not None
            and raw.get("mtp_expert_quantization") is None
        ):
            derived["mtp_expert_quantization"] = self.mtp_expert_quantization
        return {
            "schema_version": 1,
            "input": TypeAdapter(dict[str, Any]).dump_python(raw, mode="json"),
            "lookup": self.resolved_dflash2_lookup.model_dump(mode="json"),
            "derived": derived,
        }

    @classmethod
    def from_worker_payload(
        cls,
        payload: dict[str, Any],
        *,
        target_model_config: ModelConfig | None = None,
        target_parallel_config: ParallelConfig | None = None,
    ) -> Self:
        """Internal trusted JSON rebuild, or one-time upgrade of legacy raw input.

        This is an internal transport entry point. CLI dictionaries always use
        the ordinary constructor and cannot inject a resolved record.
        """
        if "schema_version" not in payload:
            values = dict(payload)
            derived = None
            if "draft_model_config" in values:
                # Previous diagnostic payloads contain normalized prompt zeros
                # and init=False policy fields. Upgrade once at the config owner.
                policy = values.get("sm70_dflash2", Sm70DFlash2Config())
                if isinstance(policy, Sm70DFlash2Config):
                    policy = TypeAdapter(Sm70DFlash2Config).dump_python(policy)
                derived = {
                    "gdn_spec_state_replay": values.pop("gdn_spec_state_replay", False),
                    "sm70_dflash2": policy,
                }
                values["sm70_dflash2"] = {
                    name: value
                    for name, value in policy.items()
                    if is_init_field(Sm70DFlash2Config, name)
                }
                if values.get("method") not in (
                    "ngram",
                    "ngram_gpu",
                ) and not values.get("ngram_assist"):
                    for name in ("prompt_lookup_min", "prompt_lookup_max"):
                        if values.get(name) == 0:
                            values[name] = None
            target_model = target_model_config or values.get("target_model_config")
            target_parallel = target_parallel_config or values.get(
                "target_parallel_config"
            )
            for name in SYSTEM_FIELDS:
                values.pop(name, None)
            values.update(
                target_model_config=target_model, target_parallel_config=target_parallel
            )
            result = TypeAdapter(cls).validate_python(values)
            if derived is not None:
                result._restore_worker_derived(derived)
            return result
        if (
            payload.keys() != {"schema_version", "input", "lookup", "derived"}
            or type(payload["schema_version"]) is not int
            or payload["schema_version"] != 1
        ):
            raise ValueError("Unsupported speculative worker payload schema")
        resolved = ResolvedDFlash2Lookup.model_validate(payload["lookup"])
        values = dict(payload["input"])
        if SYSTEM_FIELDS.intersection(values):
            raise ValueError("Worker input must not override model/parallel configs")
        values.update(
            target_model_config=target_model_config,
            target_parallel_config=target_parallel_config,
        )
        result = TypeAdapter(cls).validate_python(
            values, context={"dflash2_lookup_resolved": resolved}
        )
        result._restore_worker_derived(payload["derived"])
        return result

    def _restore_worker_derived(self, derived: dict[str, Any]) -> None:
        required = {"gdn_spec_state_replay", "sm70_dflash2"}
        if not required <= derived.keys() <= required | {"mtp_expert_quantization"}:
            raise ValueError("Invalid speculative worker derived fields")
        self.gdn_spec_state_replay = TypeAdapter(bool).validate_python(
            derived["gdn_spec_state_replay"], strict=True
        )
        if "mtp_expert_quantization" in derived:
            expert_format = get_type_hints(SpeculativeConfig)["mtp_expert_quantization"]
            self.mtp_expert_quantization = TypeAdapter(expert_format).validate_python(
                derived["mtp_expert_quantization"], strict=True
            )
        # These policy fields use init=False and cannot go through a user input
        # constructor. Rebuild the validated policy, then restore its decisions.
        policy = dict(derived["sm70_dflash2"])
        internal = {
            field.name: policy.pop(field.name)
            for field in fields(Sm70DFlash2Config)
            if not is_init_field(Sm70DFlash2Config, field.name)
        }
        self.sm70_dflash2 = TypeAdapter(Sm70DFlash2Config).validate_python(policy)
        annotations = get_type_hints(Sm70DFlash2Config)
        for field in fields(Sm70DFlash2Config):
            if field.name in internal:
                value = TypeAdapter(annotations[field.name]).validate_python(
                    internal[field.name]
                )
                setattr(self.sm70_dflash2, field.name, value)

    def __setstate__(self, state: dict[str, Any]) -> None:
        # Multiprocess workers use pickle/cloudpickle for the enclosing config.
        # Restore normalized objects without rerunning post-init or reading envs.
        if "_lookup_resolved" not in state:
            # Old pickle payloads must be upgraded once by the config owner.
            raise ValueError(
                "Legacy speculative pickle requires coordinator upgrade "
                "through from_worker_payload"
            )
        resolved = ResolvedDFlash2Lookup.model_validate(state["_lookup_resolved"])
        restored = object.__new__(type(self))
        restored.__dict__.update(state)
        restored.dflash2_lookup = validate_lookup_input(state.get("dflash2_lookup"))
        validate_lookup_conflicts(restored.dflash2_lookup, resolved.source)
        if resolve_lookup(restored, resolved.source, resolved.env_factors) != resolved:
            raise ValueError("Inconsistent resolved DFlash2 lookup pickle")
        self.__dict__.update(restored.__dict__)
        self.__dict__["_lookup_resolved"] = resolved

    def require_lookup_runtime(self) -> None:
        resolved = self.__dict__.get("_lookup_resolved")
        if (
            resolved is not None
            and resolved.mode == "gpu_head"
            and resolved.policy != "longest"
        ):
            raise ValueError(
                "dflash2_lookup provides only the longest policy in this release"
            )

    def compute_hash(self) -> str:
        """
        WARNING: Whenever a new field is added to this config,
        ensure that it is included in the factors list if
        it affects the computation graph.

        Provide a hash that uniquely identifies all the configs
        that affect the structure of the computation
        graph from input ids/embeddings to the final hidden states,
        excluding anything before input ids/embeddings and after
        the final hidden states.
        """
        factors: list[Any] = [
            ("use_local_argmax_reduction", self.use_local_argmax_reduction)
        ]
        resolved_lookup = self.__dict__.get("_lookup_resolved")
        if resolved_lookup is not None and resolved_lookup.mode == "gpu_head":
            factors.append(("dflash2_lookup", resolved_lookup.graph_options()))
        # DFlash's DSD schedule is left out: it only picks how many drafts
        # are verified and which uniform decode sizes get CUDA graphs; compile
        # ranges come from compilation_config, and graphs are not persisted.
        if self.sm70_dflash2.resolved and (
            self.use_dflash_family() or self.sm70_dflash2.explicit_fields
        ):
            factors.append(("sm70_dflash2", self.sm70_dflash2.graph_options()))
        # Listed only when on, so speculative methods without it keep their keys.
        if self.gdn_spec_state_replay:
            factors.append(("gdn_spec_state_replay", True))
            if self.gdn_state_replay_graph is not None:
                factors.append(("gdn_state_replay_graph", self.gdn_state_replay_graph))
        if self.gdn_deferred_commit_metadata:
            factors.append(("gdn_deferred_commit_metadata", True))
        # Eagle3 and extract_hidden_states affect the computation graph because
        # they return intermediate hidden states in addition to the final hidden state.
        uses_aux_hidden_states = (
            self.method
            in (
                "eagle3",
                "extract_hidden_states",
            )
            or self.use_dflash_family()
            or self.use_dspark()
        )
        factors.append(uses_aux_hidden_states)

        # Draft expert formats change the expert kernels and weight layout.
        # Include None too: old MTP artifacts may have been compiled with FP8
        # under the same key as FP16, before this field was hashed.
        if self.method == "mtp":
            factors.append(("mtp_expert_quantization", self.mtp_expert_quantization))

        if uses_aux_hidden_states and self.draft_model_config is not None:
            factors.append(self.draft_model_config.compute_hash())

            # The specific layers used also affect the computation graph.
            layer_ids = getattr(
                self.draft_model_config.hf_config,
                "eagle_aux_hidden_state_layer_ids",
                None,
            )
            if layer_ids is None and self.use_dspark():
                layer_ids = getattr(
                    self.draft_model_config.hf_config,
                    "dspark_target_layer_ids",
                    None,
                )
            if layer_ids is not None:
                # Convert to tuple to make it hashable
                factors.append(tuple(layer_ids))

        if self.use_dflash_ddtree() and not self.ddtree_disable_tree_verify:
            factors.append(
                (
                    "dflash_ddtree",
                    self.ddtree_budget,
                    self.ddtree_top_k,
                    self.ddtree_chain_seed,
                    self.ddtree_tree_mode,
                )
            )

        if self.method == "mtp" and self.draft_model_config is not None:
            factors.append(
                getattr(
                    self.draft_model_config.hf_config,
                    "index_share_for_mtp_iteration",
                    False,
                )
            )

        hash_str = safe_hash(str(factors).encode(), usedforsecurity=False).hexdigest()
        return hash_str

    @staticmethod
    def hf_config_override(hf_config: PretrainedConfig) -> PretrainedConfig:
        initial_architecture = hf_config.architectures[0]
        if hf_config.model_type == "mistral5_nano":
            text = get_hf_text_config(hf_config)
            mtp = text.mtp
            text.update(
                {
                    "model_type": "mistral5_nano_mtp",
                    "architectures": ["Mistral5NanoMTP"],
                    "num_hidden_layers": mtp["n_layers"],
                    "layer_types": ["full_attention"] * mtp["n_layers"],
                    "n_predict": mtp["depth"],
                    "dsa": mtp["dsa"],
                }
            )
            return text
        if hf_config.model_type in (
            "deepseek_v3",
            "deepseek_v32",
            "glm_moe_dsa",
        ):
            hf_config.model_type = "deepseek_mtp"
        if hf_config.model_type == "deepseek_mtp":
            n_predict = getattr(hf_config, "num_nextn_predict_layers", None)
            hf_config.update(
                {"n_predict": n_predict, "architectures": ["DeepSeekMTPModel"]}
            )
        if hf_config.model_type == "deepseek_v4":
            hf_config.model_type = "deepseek_mtp"
            n_predict = getattr(hf_config, "num_nextn_predict_layers", None)
            hf_config.update(
                {"n_predict": n_predict, "architectures": ["DeepSeekV4MTPModel"]}
            )
        if hf_config.model_type in ("pangu_ultra_moe"):
            hf_config.model_type = "pangu_ultra_moe_mtp"
        if hf_config.model_type == "pangu_ultra_moe_mtp":
            n_predict = getattr(hf_config, "num_nextn_predict_layers", None)
            hf_config.update(
                {"n_predict": n_predict, "architectures": ["OpenPanguMTPModel"]}
            )

        if hf_config.architectures[0] == "MiMoForCausalLM":
            hf_config.model_type = "mimo_mtp"
            n_predict = getattr(hf_config, "num_nextn_predict_layers", None)
            hf_config.update(
                {
                    "num_hidden_layers": 0,
                    "n_predict": n_predict,
                    "architectures": ["MiMoMTPModel"],
                }
            )

        if (arch := hf_config.architectures[0]) in (
            "MiMoV2ForCausalLM",
            "MiMoV2OmniForCausalLM",
        ):
            from vllm.model_executor.models.mimo_v2_mtp import (
                _MIMO_V2_PRO_NUM_MTP_LAYERS,
            )

            mtp_arch_maps = {
                "MiMoV2ForCausalLM": "MiMoV2MTPModel",
                "MiMoV2OmniForCausalLM": "MiMoV2OmniMTPModel",
            }

            hf_config.model_type = "mimo_v2_mtp"
            # vLLM currently supports only the first MiMo-V2 MTP layer.
            n_predict = _MIMO_V2_PRO_NUM_MTP_LAYERS
            hf_config.update(
                {
                    "num_hidden_layers": 0,
                    "n_predict": n_predict,
                    "num_nextn_predict_layers": n_predict,
                    "architectures": [mtp_arch_maps[arch]],
                }
            )

        if hf_config.architectures[0] == "MiMoV2FlashForCausalLM":
            from vllm.model_executor.models.mimo_v2_mtp import (
                _MIMO_V2_FLASH_NUM_MTP_LAYERS,
            )

            hf_config.model_type = "mimo_v2_mtp"
            # vLLM currently supports only the first MiMo-V2 MTP layer.
            n_predict = _MIMO_V2_FLASH_NUM_MTP_LAYERS
            hf_config.update(
                {
                    "num_hidden_layers": 0,
                    "n_predict": n_predict,
                    "num_nextn_predict_layers": n_predict,
                    "architectures": ["MiMoV2MTPModel"],
                }
            )

        if hf_config.architectures[0] == "Glm4MoeForCausalLM":
            hf_config.model_type = "glm4_moe_mtp"
            n_predict = getattr(hf_config, "num_nextn_predict_layers", None)
            hf_config.update(
                {
                    "n_predict": n_predict,
                    "architectures": ["Glm4MoeMTPModel"],
                }
            )

        if hf_config.architectures[0] == "Glm4MoeLiteForCausalLM":
            hf_config.model_type = "glm4_moe_lite_mtp"
            n_predict = getattr(hf_config, "num_nextn_predict_layers", None)
            hf_config.update(
                {
                    "num_hidden_layers": 0,
                    "n_predict": n_predict,
                    "architectures": ["Glm4MoeLiteMTPModel"],
                }
            )

        if hf_config.architectures[0] == "GlmOcrForConditionalGeneration":
            hf_config.model_type = "glm_ocr_mtp"
            n_predict = getattr(hf_config, "num_nextn_predict_layers", None)
            hf_config.update(
                {
                    "num_hidden_layers": 0,
                    "n_predict": n_predict,
                    "architectures": ["GlmOcrMTPModel"],
                }
            )

        if hf_config.model_type == "ernie4_5_moe":
            hf_config.model_type = "ernie_mtp"
        if hf_config.model_type == "ernie_mtp":
            n_predict = getattr(hf_config, "num_nextn_predict_layers", None)
            hf_config.update(
                {"n_predict": n_predict, "architectures": ["ErnieMTPModel"]}
            )

        if hf_config.architectures[0] == "NemotronH_Super_Omni_Reasoning_V3":
            # Promote VLM's text_config so MTP detection below fires correctly
            hf_config = hf_config.text_config

        if (
            hf_config.model_type in {"nemotron_h", "nemotron_h_puzzle"}
            and hasattr(hf_config, "num_nextn_predict_layers")
            and hf_config.num_nextn_predict_layers > 0
        ):
            # Check if this is an MTP variant
            hf_config.model_type = "nemotron_h_mtp"
        if hf_config.model_type == "nemotron_h_mtp":
            n_predict = getattr(hf_config, "num_nextn_predict_layers", 1)
            hf_config.update(
                {"n_predict": n_predict, "architectures": ["NemotronHMTPModel"]}
            )

        if hf_config.model_type == "qwen3_next":
            hf_config.model_type = "qwen3_next_mtp"
        if hf_config.model_type == "qwen3_next_mtp":
            n_predict = getattr(hf_config, "num_nextn_predict_layers", None)
            hf_config.update(
                {"n_predict": n_predict, "architectures": ["Qwen3NextMTP"]}
            )

        if hf_config.model_type in {"qwen4_exp", "qwen4_exp_text"}:
            hf_config.model_type = "qwen4_exp_mtp"
        if hf_config.model_type == "qwen4_exp_mtp":
            text_config = get_hf_text_config(hf_config)
            n_predict = getattr(
                text_config,
                "mtp_num_hidden_layers",
                getattr(text_config, "num_nextn_predict_layers", None),
            )
            hf_config.update(
                {
                    "hc_mult": int(text_config.hc_count),
                    "n_predict": n_predict,
                    "architectures": ["Qwen4ExpMTP"],
                    "index_share_for_mtp_iteration": getattr(
                        text_config, "index_share_for_mtp_iteration", True
                    ),
                }
            )

        if hf_config.model_type == "exaone_moe":
            hf_config.model_type = "exaone_moe_mtp"
        if hf_config.model_type == "exaone_moe_mtp":
            n_predict = getattr(hf_config, "num_nextn_predict_layers", None)
            hf_config.update(
                {"n_predict": n_predict, "architectures": ["ExaoneMoeMTP"]}
            )
        if "exaone4_5" in hf_config.model_type:
            hf_config.model_type = "exaone4_5_mtp"
        if hf_config.model_type == "exaone4_5_mtp":
            n_predict = getattr(hf_config, "num_nextn_predict_layers", None)
            hf_config.update(
                {"n_predict": n_predict, "architectures": ["Exaone4_5_MTP"]}
            )
        if hf_config.model_type in ("qwen3_5", "qwen3_5_moe"):
            is_moe = hf_config.model_type == "qwen3_5_moe"
            hf_config.model_type = "qwen3_5_mtp"
            n_predict = getattr(hf_config, "mtp_num_hidden_layers", None)
            hf_config.update(
                {
                    "n_predict": n_predict,
                    "architectures": ["Qwen3_5MoeMTP" if is_moe else "Qwen3_5MTP"],
                }
            )
        if hf_config.model_type == "intern_s2_preview":
            text_config = getattr(hf_config, "text_config", None)
            is_moe = getattr(text_config, "model_type", None) == "qwen3_5_moe_text"
            hf_config.model_type = "qwen3_5_mtp"
            n_predict = getattr(text_config, "mtp_num_hidden_layers", None)
            hf_config.update(
                {
                    "n_predict": n_predict,
                    "architectures": ["Qwen3_5MoeMTP" if is_moe else "Qwen3_5MTP"],
                }
            )
        if hf_config.model_type == "longcat_flash":
            hf_config.model_type = "longcat_flash_mtp"
            n_predict = getattr(hf_config, "num_nextn_predict_layers", 1)
            hf_config.update(
                {"n_predict": n_predict, "architectures": ["LongCatFlashMTPModel"]}
            )

        if hf_config.model_type in ("step3p5", "step3p7") or hf_config.architectures[
            0
        ] in ("Step3p5ForCausalLM", "Step3p7ForConditionalGeneration"):
            quantization_config = getattr(hf_config, "quantization_config", None)
            hf_config = getattr(hf_config, "text_config", hf_config)
            if (
                quantization_config is not None
                and getattr(hf_config, "quantization_config", None) is None
            ):
                hf_config.update({"quantization_config": quantization_config})
            hf_config.model_type = "step3p5_mtp"
            n_predict = getattr(hf_config, "num_nextn_predict_layers", 1)
            hf_config.update({"n_predict": n_predict, "architectures": ["Step3p5MTP"]})

        if initial_architecture == "MistralLarge3ForCausalLM":
            hf_config.update({"architectures": ["EagleMistralLarge3ForCausalLM"]})

        if hf_config.model_type == "hy_v3":
            hf_config.model_type = "hy_v3_mtp"
            n_predict = getattr(hf_config, "num_nextn_predict_layers", None)
            hf_config.update(
                {"n_predict": n_predict, "architectures": ["HYV3MTPModel"]}
            )

        if hf_config.model_type == "gemma4_assistant":
            hf_config.model_type = "gemma4_mtp"
            text_config = getattr(hf_config, "text_config", hf_config)
            # The assistant runs all decoder layers in a single forward
            # call to produce one draft token, so n_predict=1.
            # num_kv_shared_layers must be 0: cross-model KV sharing is
            # set up by the proposer after model construction.
            if hasattr(text_config, "num_kv_shared_layers"):
                text_config.num_kv_shared_layers = 0
            hf_config.update({"n_predict": 1, "architectures": ["Gemma4MTPModel"]})

        return hf_config

    def __post_init__(self):
        if self.use_dflash_ddtree():
            raise ValueError("DDTree (method='dflash_ddtree') is no longer supported.")

        # Note: "method" is a new parameter that helps to extend the
        # configuration of non-model-based proposers, and the "model" parameter
        # will be used to set the draft model, eagle head, or additional weight
        # when needed. If users do not specify "method", the speculative method
        # will be detected automatically if possible. If the speculative method
        # can not be detected, it will be considered as the "draft_model" by
        # default.

        # infer method from user args
        # Check if the model field contains a custom module path (e.g., 'pkg.Mod')
        if (
            self.model is not None
            and "." in self.model
            and not self.model.startswith(("http://", "https://", "file://"))
            and "/" not in self.model  # not a HuggingFace repo (org/model)
        ):
            # Treat as a custom class path
            self.method = "custom_class"
        elif self.method is None:
            if self.model in ("ngram", "[ngram]"):
                self.method = "ngram"
            else:
                self.method = "draft_model"

        if self.method in get_args(MTPModelTypes) and self.method != "mtp":
            logger.warning(
                "method `%s` is deprecated and replaced with mtp.", self.method
            )
            self.method = "mtp"

        if self.model is None and self.num_speculative_tokens is not None:
            if self.method == "mtp":
                if self.target_model_config is None:
                    raise ValueError("target_model_config must be present for mtp")
                if self.target_model_config.hf_text_config.model_type == "deepseek_v32":
                    # FIXME(luccafong): cudagraph with v32 MTP is not supported,
                    # remove this when the issue is fixed.
                    self.enforce_eager = True
                # use the draft model from the same model:
                self.model = self.target_model_config.model
                # Align the quantization of draft model for cases such as
                # --quantization fp8 with a bf16 checkpoint.
                if not self.quantization:
                    self.quantization = self.target_model_config.quantization
            elif self.method == "dspark":
                if self.target_model_config is None:
                    raise ValueError("target_model_config must be present for dspark")
                self.model = self.target_model_config.model
                if not self.quantization:
                    self.quantization = self.target_model_config.quantization
            elif self.method in ("ngram", "[ngram]"):
                self.model = "ngram"
            elif self.method == "ngram_gpu":
                self.model = "ngram_gpu"
            elif self.method == "suffix":
                self.model = "suffix"
            elif self.method == "extract_hidden_states":
                self.model = "extract_hidden_states"
            elif self.method == "custom_class":
                # method was set explicitly, but model should already contain the
                # custom module path. If not, this is a configuration error.
                if self.model is None:
                    raise ValueError(
                        "method='custom_class' requires 'model' to contain the "
                        "custom proposer module path (e.g., 'my_module.MyProposer')."
                    )
            else:
                raise ValueError(
                    "num_speculative_tokens was provided but without speculative model."
                )

        if self.method in ("ngram", "[ngram]"):
            self.method = "ngram"

        if self.ngram_assist:
            if self.prompt_lookup_min is None and self.prompt_lookup_max is None:
                self.prompt_lookup_min = 5
                self.prompt_lookup_max = 5
            elif self.prompt_lookup_min is None:
                self.prompt_lookup_min = self.prompt_lookup_max
            elif self.prompt_lookup_max is None:
                self.prompt_lookup_max = self.prompt_lookup_min
            assert self.prompt_lookup_min is not None
            assert self.prompt_lookup_max is not None
            if self.prompt_lookup_min > self.prompt_lookup_max:
                raise ValueError(
                    f"prompt_lookup_min={self.prompt_lookup_min} must "
                    f"be <= prompt_lookup_max={self.prompt_lookup_max}"
                )

        if self.method in ("ngram", "ngram_gpu"):
            # Set default values if not provided
            if self.prompt_lookup_min is None and self.prompt_lookup_max is None:
                # TODO(woosuk): Tune these values. They are arbitrarily chosen.
                self.prompt_lookup_min = 5
                self.prompt_lookup_max = 5
            elif self.prompt_lookup_min is None:
                if self.prompt_lookup_max is None:
                    raise ValueError(
                        "Either prompt_lookup_max or prompt_lookup_min must be "
                        "provided when using the ngram method."
                    )
                self.prompt_lookup_min = self.prompt_lookup_max
            elif self.prompt_lookup_max is None:
                if self.prompt_lookup_min is None:
                    raise ValueError(
                        "Either prompt_lookup_max or prompt_lookup_min must be "
                        "provided when using the ngram method."
                    )
                self.prompt_lookup_max = self.prompt_lookup_min

            # Validate values
            if self.prompt_lookup_min > self.prompt_lookup_max:
                raise ValueError(
                    f"prompt_lookup_min={self.prompt_lookup_min} must "
                    f"be <= prompt_lookup_max={self.prompt_lookup_max}"
                )

            # TODO: current we still need extract vocab_size from target model
            # config, in future, we may try refactor it out, and set
            # draft related config as None here.
            self.draft_model_config = self.target_model_config
            self.draft_parallel_config = self.target_parallel_config
        elif self.method == "suffix":
            self._validate_suffix_decoding()
        elif self.method == "custom_class":
            # Custom class proposer does not need a draft model.
            # It will dynamically load the user-provided class at runtime.
            logger.warning_once(
                "Using a custom class-based proposer backend. This is an "
                "experimental feature and the proposer interface is subject to "
                "breaking changes in future vLLM releases."
            )
            self.prompt_lookup_max = 0
            self.prompt_lookup_min = 0
            self.draft_model_config = self.target_model_config
            self.draft_parallel_config = self.target_parallel_config
        elif self.method == "dfly2":
            # The DFly2 drafter shares the target's embedding, LM head and KV
            # cache; DFly2Speculator loads its own weights from `model`.
            if self.model is None:
                raise ValueError("method='dfly2' requires the drafter path in 'model'")
            if self.draft_sample_method != "greedy":
                # The drafter only emits argmax tokens and no draft
                # distribution, so rejection sampling needs one-hot drafts.
                raise ValueError("method='dfly2' supports draft_sample_method='greedy'")
            if (
                self.target_model_config is not None
                and self.target_model_config.hf_text_config.model_type != "hy_v4_flash"
            ):
                raise ValueError("method='dfly2' requires a Hy4 Flash target")
            block_size = _dfly2_block_size(self.model)
            if self.num_speculative_tokens is None:
                self.num_speculative_tokens = block_size - 1
            elif self.num_speculative_tokens != block_size - 1:
                raise ValueError(
                    f"method='dfly2' drafts {block_size - 1} tokens per step "
                    f"(block_size {block_size}); got {self.num_speculative_tokens}"
                )
            self.prompt_lookup_max = 0
            self.prompt_lookup_min = 0
            self.draft_model_config = self.target_model_config
            self.draft_parallel_config = self.target_parallel_config
        elif self.method == "extract_hidden_states":
            from vllm.transformers_utils.configs.extract_hidden_states import (
                ExtractHiddenStatesConfig,
            )

            # ExtractHiddenStatesModel is instantiated manually in load_model()
            # We just need to store the target model config for KV cache shape info
            self.model = "extract_hidden_states"
            self.prompt_lookup_max = 0
            self.prompt_lookup_min = 0

            if hasattr(self.draft_model_config, "hf_config"):
                hf_config = self.draft_model_config.hf_config.to_dict()
            elif (
                isinstance(self.draft_model_config, dict)
                and "hf_config" in self.draft_model_config
            ):
                hf_config = self.draft_model_config["hf_config"]
            else:
                hf_config = {}

            self.draft_model_config = copy.copy(self.target_model_config)
            self.draft_model_config.hf_config = ExtractHiddenStatesConfig(
                self.draft_model_config.hf_config, **hf_config
            )
            self.update_arch_()
            self.draft_parallel_config = self.target_parallel_config

        else:
            if not self.ngram_assist:
                self.prompt_lookup_max = 0
                self.prompt_lookup_min = 0

            if self.model is not None:
                draft_max_model_len = self.max_model_len
                if self.use_dflash_family() or (
                    self.method == "draft_model" and "dflash" in self.model.lower()
                ):
                    # Mirror ModelConfig's HF config loading and overrides before
                    # deciding whether the DFlash guard must validate the extension.
                    model = maybe_model_redirect(self.model)
                    hf_config = get_config(
                        model,
                        self.target_model_config.trust_remote_code,
                        self.revision,
                        self.code_revision,
                        self.target_model_config.config_format,
                        hf_overrides_fn=SpeculativeConfig.hf_config_override,
                    )
                    hf_config = maybe_patch_hf_config_from_gguf(model, hf_config)
                    text = get_hf_text_config(hf_config)
                    native = getattr(text, "max_position_embeddings", None)
                    rope = getattr(text, "rope_parameters", None)
                    if (
                        native is not None
                        and self.target_model_config.max_model_len > native
                        and not (
                            isinstance(rope, dict) and rope.get("rope_type") == "yarn"
                        )
                    ):
                        draft_max_model_len = None

                self.draft_model_config = ModelConfig(
                    model=self.model,
                    runner="draft",
                    tokenizer=self.target_model_config.tokenizer,
                    tokenizer_mode=self.target_model_config.tokenizer_mode,
                    trust_remote_code=self.target_model_config.trust_remote_code,
                    allowed_local_media_path=self.target_model_config.allowed_local_media_path,
                    allowed_media_domains=self.target_model_config.allowed_media_domains,
                    dtype=self.target_model_config.dtype,
                    seed=self.target_model_config.seed,
                    revision=self.revision,
                    code_revision=self.code_revision,
                    tokenizer_revision=self.target_model_config.tokenizer_revision,
                    max_model_len=draft_max_model_len,  # type: ignore[arg-type]
                    spec_target_max_model_len=self.target_model_config.max_model_len,
                    quantization=self.quantization,
                    enforce_eager=self.target_model_config.enforce_eager,
                    max_logprobs=self.target_model_config.max_logprobs,
                    hf_overrides=SpeculativeConfig.hf_config_override,
                    config_format=self.target_model_config.config_format,
                )

                if self.draft_model_config.hf_config.model_type == "mistral5_nano_mtp":
                    # The predictor reuses the target encoder. In particular,
                    # language-only targets have no image embeddings to gather.
                    self.draft_model_config.multimodal_config = (
                        self.target_model_config.multimodal_config
                    )

                # Automatically detect the method
                if (
                    self.method in ("eagle", "eagle3")
                    or self.use_dflash_family()
                    or self.use_dspark()
                ):
                    pass
                # examples:
                # yuhuili/EAGLE-LLaMA3-Instruct-8B
                # yuhuili/EAGLE3-LLaMA3.1-Instruct-8B
                # AngelSlim/Qwen3-8B_eagle3
                elif "eagle-" in self.draft_model_config.model.lower():
                    self.method = "eagle"
                elif "eagle3" in self.draft_model_config.model.lower():
                    self.method = "eagle3"
                elif "dflash" in self.draft_model_config.model.lower():
                    self.method = "dflash"
                elif self.draft_model_config.hf_config.model_type == "medusa":
                    self.method = "medusa"
                elif self.draft_model_config.hf_config.model_type == "mlp_speculator":
                    self.method = "mlp_speculator"
                elif self.draft_model_config.hf_config.model_type in get_args(
                    MTPModelTypes
                ):
                    self.method = "mtp"
                    self._inherit_target_rope_for_extended_native_mtp()
                    if (
                        self.num_speculative_tokens > 1
                        and self.draft_model_config.hf_config.model_type
                        != "step3p5_mtp"
                    ):
                        logger.warning(
                            "Enabling num_speculative_tokens > 1 will run "
                            "multiple times of forward on same MTP layer"
                            ",which may result in lower acceptance rate"
                        )
                elif self.method == "draft_model":
                    pass
                else:
                    raise NotImplementedError(
                        f"Unsupported speculative method: '{self.method}'"
                    )

                if self.use_dflash_family():
                    self._inherit_target_rope_for_extended_dflash()

                # Replace hf_config for EAGLE draft_model
                if self.method in ("eagle", "eagle3") or self.use_dflash_family():
                    from vllm.transformers_utils.configs.eagle import EAGLEConfig
                    from vllm.transformers_utils.configs.speculators import (
                        SpeculatorsConfig,
                    )

                    if isinstance(
                        self.draft_model_config.hf_config,
                        (EAGLEConfig, SpeculatorsConfig),
                    ):
                        pass
                    else:
                        eagle_method = (
                            "dflash" if self.use_dflash_family() else self.method
                        )
                        eagle_config = EAGLEConfig(
                            self.draft_model_config.hf_config,
                            method=eagle_method,
                            model_type="eagle",
                        )
                        self.draft_model_config.hf_config = eagle_config
                        self.update_arch_()

                if self.use_dspark():
                    draft_hf_config = self.draft_model_config.hf_config
                    draft_hf_config.model_type = "deepseek_v4"
                    draft_hf_config.architectures = ["DSparkDraftModel"]
                    self.update_arch_()

                if self.use_dflash_family() or self.use_dspark():
                    self.parallel_drafting = True

                if self.num_speculative_tokens is not None and hasattr(
                    self.draft_model_config.hf_config, "num_lookahead_tokens"
                ):
                    self.draft_model_config.hf_config.num_lookahead_tokens = (
                        self.num_speculative_tokens
                    )

                n_predict = getattr(
                    self.draft_model_config.hf_config, "n_predict", None
                )
                if n_predict is not None:
                    if self.num_speculative_tokens is None:
                        # Default to max value defined in draft model config.
                        self.num_speculative_tokens = n_predict
                    elif (
                        self.num_speculative_tokens > n_predict
                        and self.num_speculative_tokens % n_predict != 0
                    ):
                        # Ensure divisibility for MTP module reuse.
                        raise ValueError(
                            f"num_speculative_tokens:{self.num_speculative_tokens}"
                            f" must be divisible by {n_predict=}"
                        )

                if self.num_speculative_tokens is None and self.use_dflash():
                    native_draft_tokens = _get_dflash2_checkpoint_draft_tokens(
                        self.draft_model_config.hf_config
                    )
                    if native_draft_tokens is not None:
                        self.num_speculative_tokens = native_draft_tokens
                        logger.info_once(
                            "Defaulting DFlash2 num_speculative_tokens to %d "
                            "from checkpoint block_size.",
                            native_draft_tokens,
                        )

                if self.num_speculative_tokens is None:
                    raise ValueError(
                        "A speculative model was provided, but "
                        "`num_speculative_tokens` was not provided"
                    )

                if self.use_dspark():
                    dspark_block_size = getattr(
                        self.draft_model_config.hf_config,
                        "dspark_block_size",
                        None,
                    )
                    if (
                        dspark_block_size is not None
                        and self.num_speculative_tokens < dspark_block_size
                    ):
                        raise ValueError(
                            "DSpark requires num_speculative_tokens >= "
                            f"dspark_block_size ({dspark_block_size}); got "
                            f"{self.num_speculative_tokens}. Smaller values "
                            "produce incorrect output."
                        )
                    if (
                        self.dspark_max_verification_tokens is not None
                        and self.dspark_max_verification_tokens
                        > self.num_speculative_tokens
                    ):
                        raise ValueError(
                            "dspark_max_verification_tokens must be <= "
                            f"num_speculative_tokens ({self.num_speculative_tokens}); "
                            f"got {self.dspark_max_verification_tokens}."
                        )
                    temperatures = self.dspark_confidence_temperatures
                    if temperatures is not None:
                        if len(temperatures) != self.num_speculative_tokens:
                            raise ValueError(
                                "dspark_confidence_temperatures must have length "
                                f"{self.num_speculative_tokens}; got {temperatures}."
                            )
                        if not all(
                            math.isfinite(value) and value > 0.0
                            for value in temperatures
                        ):
                            raise ValueError(
                                "dspark_confidence_temperatures entries must be "
                                f"finite and positive; got {temperatures}."
                            )
                    self._verify_dspark_final_stage_ownership()

                if self.use_dflash_ddtree() and self.ddtree_budget is None:
                    self.ddtree_budget = self.num_speculative_tokens

                self.draft_tensor_parallel_size = (
                    SpeculativeConfig._verify_and_get_draft_tp(
                        self.target_parallel_config,
                        self.draft_tensor_parallel_size,
                        self.draft_model_config.hf_config,
                    )
                )

                if self.method == "mtp" and match_target_rope_scaling(
                    self.target_model_config, self.draft_model_config
                ):
                    # The draft now covers the target's extended positions.
                    self.draft_model_config.max_model_len = max(
                        self.draft_model_config.max_model_len,
                        self.target_model_config.max_model_len,
                    )
                self.draft_model_config.max_model_len = (
                    SpeculativeConfig._maybe_override_draft_max_model_len(
                        self.max_model_len,
                        self.draft_model_config.max_model_len,
                        self.target_model_config.max_model_len,
                    )
                )

                self.draft_parallel_config = (
                    SpeculativeConfig.create_draft_parallel_config(
                        self.target_parallel_config,
                        self.draft_tensor_parallel_size,
                        # MRV2 constructs complete DFlash/DSpark drafters on the
                        # target model's final PP rank. They are local to that
                        # stage rather than partitioned across target PP ranks.
                        speculative_draft_pipeline_parallel_size=(
                            1 if self.use_dspark() or self.use_dflash() else None
                        ),
                    )
                )

        if self.index_share_for_mtp_iteration is not None:
            if self.method != "mtp" or self.draft_model_config is None:
                raise ValueError(
                    "index_share_for_mtp_iteration is only supported with method='mtp'"
                )
            self.draft_model_config.hf_config.index_share_for_mtp_iteration = (
                self.index_share_for_mtp_iteration
            )
        self._resolve_local_argmax_reduction()
        return self

    def _resolve_local_argmax_reduction(self) -> None:
        if self.use_local_argmax_reduction is not None:
            return
        import torch

        from vllm.platforms import current_platform

        draft_config = self.draft_model_config
        self.use_local_argmax_reduction = bool(
            self.method == "mtp"
            and self.draft_sample_method == "greedy"
            and not self.parallel_drafting
            and draft_config is not None
            and draft_config.hf_config.architectures == ["Qwen4ExpMTP"]
            and draft_config.dtype == torch.float16
            # The cross-rank top-1 merge works for any TP size > 1; which TP
            # sizes a model runs at is up to its ReVolta profile.
            and self.draft_parallel_config.tensor_parallel_size > 1
            and current_platform.is_cuda()
            and current_platform.is_device_capability((7, 0))
        )

    def _verify_dspark_final_stage_ownership(self) -> None:
        """Validate the layer contract for a final-stage-local drafter."""
        from vllm.distributed.utils import get_pp_indices

        pp_size = self.target_parallel_config.pipeline_parallel_size
        num_layers = self.target_model_config.get_total_num_hidden_layers()
        last_start, last_end = get_pp_indices(num_layers, pp_size - 1, pp_size)
        layer_ids = tuple(
            getattr(
                self.draft_model_config.hf_config,
                "dspark_target_layer_ids",
                (),
            )
        )
        outside_last_stage = [
            layer_id for layer_id in layer_ids if not last_start <= layer_id < last_end
        ]
        if not layer_ids or outside_last_stage:
            raise ValueError(
                "DSpark's final-stage-local drafter requires every "
                "dspark_target_layer_id to belong to the final target pipeline "
                f"stage [{last_start}, {last_end}); got {layer_ids}. Adjust "
                "VLLM_PP_LAYER_PARTITION or the DSpark layer contract."
            )

    def _inherit_target_rope_for_extended_native_mtp(self) -> None:
        """Validate and inherit target YaRN for an extended native drafter."""
        if (
            self.method != "mtp"
            or self.max_model_len is None
            or self.target_model_config is None
            or self.draft_model_config is None
            or self.model != self.target_model_config.model
        ):
            return

        draft_text_config = get_hf_text_config(self.draft_model_config.hf_config)
        draft_native_limit = getattr(draft_text_config, "max_position_embeddings", None)
        if draft_native_limit is None or self.max_model_len <= draft_native_limit:
            return

        target_text_config = get_hf_text_config(self.target_model_config.hf_config)
        rope_parameters = getattr(target_text_config, "rope_parameters", None)
        # A checkpoint may already carry valid scaling (including non-YaRN
        # scaling). Preserve it when both models agree and its derived limit
        # covers the request. Only missing extensions need target inheritance.
        if (
            getattr(draft_text_config, "rope_parameters", None) == rope_parameters
            and self.max_model_len <= self.draft_model_config.get_and_verify_max_len(-1)
        ):
            return
        if (
            not isinstance(rope_parameters, dict)
            or rope_parameters.get("rope_type") != "yarn"
        ):
            raise ValueError(
                "Extending native MTP beyond max_position_embeddings requires "
                "explicit target YaRN rope_parameters; got "
                f"{rope_parameters!r}."
            )

        original_limit = rope_parameters.get("original_max_position_embeddings")
        factor = rope_parameters.get("factor")
        try:
            if original_limit is None or factor is None:
                raise TypeError("YaRN original limit and factor must be present")
            original_limit_value = float(original_limit)
            factor_value = float(factor)
            draft_native_limit_value = float(draft_native_limit)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(
                "Native MTP YaRN extension requires numeric "
                "original_max_position_embeddings and factor."
            ) from error

        if (
            not math.isfinite(original_limit_value)
            or not math.isfinite(factor_value)
            or original_limit_value <= 0
            or factor_value <= 1
            or original_limit_value != draft_native_limit_value
        ):
            raise ValueError(
                "Native MTP YaRN extension requires the target's positive "
                "original_max_position_embeddings to match the drafter's "
                "native max_position_embeddings and factor to be greater "
                f"than one; got original={original_limit!r}, "
                f"native={draft_native_limit!r}, factor={factor!r}."
            )

        scaled_limit = original_limit_value * factor_value
        if not math.isfinite(scaled_limit):
            raise ValueError(
                "Native MTP YaRN extension requires a finite scaled limit."
            )
        validated_yarn_limit = int(scaled_limit)
        validated_limit = min(
            validated_yarn_limit,
            self.target_model_config.max_model_len,
        )
        if self.max_model_len > validated_limit:
            raise ValueError(
                f"Native MTP max_model_len={self.max_model_len} exceeds the "
                f"validated target YaRN limit={validated_limit}."
            )

        draft_text_config.rope_parameters = copy.deepcopy(rope_parameters)
        logger.info(
            "Extended native MTP context from %s to %s with validated target "
            "YaRN parameters (factor=%s).",
            draft_native_limit,
            self.max_model_len,
            factor,
        )

    def _inherit_target_rope_for_extended_dflash(self) -> None:
        draft = self.draft_model_config
        target = self.target_model_config
        draft_text = get_hf_text_config(draft.hf_config)
        native_limit = getattr(draft_text, "max_position_embeddings", None)
        # The DFlash worker uses the target limit for positions even when a
        # smaller speculative max_model_len was supplied.
        requested = target.max_model_len
        if native_limit is None or requested <= native_limit:
            return
        draft_rope = getattr(draft_text, "rope_parameters", None)
        if isinstance(draft_rope, dict) and draft_rope.get("rope_type") == "yarn":
            return
        target_text = get_hf_text_config(target.hf_config)
        target_rope = getattr(target_text, "rope_parameters", None)
        if not isinstance(target_rope, dict) or target_rope.get("rope_type") != "yarn":
            raise ValueError(
                "DFlash beyond draft max_position_embeddings requires target "
                "YaRN rope_parameters or a YaRN-configured draft."
            )
        SpeculativeConfig._validate_target_yarn_extension(
            target_rope, native_limit, requested, target.max_model_len, "DFlash"
        )
        inherited = copy.deepcopy(target_rope)
        # The draft uses its own 1D RoPE geometry, not target multimodal layout.
        inherited.pop("mrope_section", None)
        inherited.pop("mrope_interleaved", None)
        for key in ("rope_theta", "partial_rotary_factor", "rope_dim"):
            if isinstance(draft_rope, dict) and key in draft_rope:
                inherited[key] = draft_rope[key]
            else:
                inherited.pop(key, None)
        draft_text.rope_parameters = inherited
        draft.max_model_len = draft.get_and_verify_max_len(-1)

    @staticmethod
    def _validate_target_yarn_extension(
        rope_parameters: dict,
        draft_native_limit: int,
        requested: int,
        target_limit: int,
        label: str,
    ) -> None:
        original_limit = rope_parameters.get("original_max_position_embeddings")
        factor = rope_parameters.get("factor")
        try:
            if original_limit is None or factor is None:
                raise TypeError("YaRN original limit and factor must be present")
            original_limit_value = float(original_limit)
            factor_value = float(factor)
            draft_native_limit_value = float(draft_native_limit)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(
                f"{label} YaRN extension requires numeric "
                "original_max_position_embeddings and factor."
            ) from error

        if (
            not math.isfinite(original_limit_value)
            or not math.isfinite(factor_value)
            or original_limit_value <= 0
            or factor_value <= 1
            or original_limit_value != draft_native_limit_value
        ):
            raise ValueError(
                f"{label} YaRN extension requires the target's positive "
                "original_max_position_embeddings to match the drafter's "
                "native max_position_embeddings and factor to be greater "
                f"than one; got original={original_limit!r}, "
                f"native={draft_native_limit!r}, factor={factor!r}."
            )

        scaled_limit = original_limit_value * factor_value
        if not math.isfinite(scaled_limit):
            raise ValueError(f"{label} YaRN extension requires a finite scaled limit.")
        validated_yarn_limit = int(scaled_limit)
        validated_limit = min(
            validated_yarn_limit,
            target_limit,
        )
        if requested > validated_limit:
            raise ValueError(
                f"{label} max_model_len={requested} exceeds the "
                f"validated target YaRN limit={validated_limit}."
            )

    def _validate_suffix_decoding(self):
        if not has_arctic_inference():
            raise ImportError(
                "Arctic Inference is required for suffix decoding. "
                "Install via `pip install arctic-inference==0.2.0`."
            )
        if self.num_speculative_tokens is None:
            # Suffix decoding decides the actual number of speculative tokens
            # dynamically and treats num_speculative_tokens as a maximum limit.
            self.num_speculative_tokens = self.suffix_decoding_max_tree_depth
            logger.warning(
                "Defaulted num_speculative_tokens to %s for suffix decoding.",
                self.num_speculative_tokens,
            )
        # Validate values
        if self.suffix_decoding_max_tree_depth < 1:
            raise ValueError(
                f"suffix_decoding_max_tree_depth="
                f"{self.suffix_decoding_max_tree_depth} must be >= 1"
            )
        if self.suffix_decoding_max_cached_requests < 0:
            raise ValueError(
                f"suffix_decoding_max_cached_requests="
                f"{self.suffix_decoding_max_cached_requests} must be >= 0"
            )
        if self.suffix_decoding_max_spec_factor < 0:
            raise ValueError(
                f"suffix_decoding_max_spec_factor="
                f"{self.suffix_decoding_max_spec_factor} must be >= 0"
            )
        if not 0 <= self.suffix_decoding_min_token_prob <= 1:
            raise ValueError(
                f"suffix_decoding_min_token_prob="
                f"{self.suffix_decoding_min_token_prob} must be in [0, 1]"
            )

    @staticmethod
    def _maybe_override_draft_max_model_len(
        speculative_max_model_len: int | None,
        draft_max_model_len: int,
        target_max_model_len: int,
    ) -> int:
        """Determine the max sequence len for the draft model. This is usually
        the draft_max_model_len, but may be the target_max_model_len if it is
        less than the draft_max_model_len, or may be speculative_max_model_len
        if it is specified.

        This is necessary so that sequences do not exceed the capacity of the
        draft model or the target model.

        speculative_max_model_len is mainly used for testing that sequences can
        skip speculation.
        """

        if speculative_max_model_len is not None:
            if speculative_max_model_len > draft_max_model_len:
                raise ValueError(
                    f"{speculative_max_model_len=} cannot be "
                    f"larger than {draft_max_model_len=}"
                )

            if speculative_max_model_len > target_max_model_len:
                raise ValueError(
                    f"{speculative_max_model_len=} cannot be "
                    f"larger than {target_max_model_len=}"
                )

            return speculative_max_model_len

        result = min(
            draft_max_model_len,
            target_max_model_len,
        )
        if result != draft_max_model_len:
            logger.info(
                "Overriding draft model max model len from %d to %d",
                draft_max_model_len,
                result,
            )
        return result

    @staticmethod
    def _verify_and_get_draft_tp(
        target_parallel_config: ParallelConfig,
        speculative_draft_tensor_parallel_size: int | None,
        draft_hf_config: PretrainedConfig,
    ) -> int:
        """
        Verifies and adjusts the tensor parallel size for a draft model
        specified using speculative_draft_tensor_parallel_size.
        """
        # If speculative_draft_tensor_parallel_size is unset then set it
        # appropriately else verify that it is set correctly.
        if speculative_draft_tensor_parallel_size is None:
            if draft_hf_config.model_type == "mlp_speculator":
                speculative_draft_tensor_parallel_size = 1
                if target_parallel_config.tensor_parallel_size > 1:
                    logger.warning(
                        "%s cannot currently be run with tp>1; "
                        "setting speculative_draft_tensor_parallel_size=1",
                        draft_hf_config.model_type,
                    )
            else:
                speculative_draft_tensor_parallel_size = (
                    target_parallel_config.tensor_parallel_size
                )
        elif speculative_draft_tensor_parallel_size not in (
            1,
            target_parallel_config.tensor_parallel_size,
        ):
            raise ValueError(
                f"{speculative_draft_tensor_parallel_size=} cannot be "
                f"other value than 1 or target model tensor_parallel_size"
            )
        return speculative_draft_tensor_parallel_size

    def update_arch_(self):
        """
        EagleConfig and ExtractHiddenStatesConfig update architectures, so update all
        architectures-related fields in self.draft_model_config
        """
        self.draft_model_config.hf_text_config = get_hf_text_config(
            self.draft_model_config.hf_config
        )
        self.draft_model_config.model_arch_config = (
            self.draft_model_config.get_model_arch_config()
        )
        model_info, arch = self.draft_model_config.registry.inspect_model_cls(
            self.draft_model_config.architectures,
            self.draft_model_config,
        )
        self.draft_model_config._model_info = model_info
        self.draft_model_config._architecture = arch

    @staticmethod
    def create_draft_parallel_config(
        target_parallel_config: ParallelConfig,
        speculative_draft_tensor_parallel_size: int,
        speculative_draft_pipeline_parallel_size: int | None = None,
    ) -> ParallelConfig:
        """Create a parallel config for use by the draft worker.

        This is mostly a copy of the target parallel config, except the draft
        tensor size and, for final-stage-local drafters, pipeline size.
        """
        draft_parallel_config = ParallelConfig(
            pipeline_parallel_size=(
                target_parallel_config.pipeline_parallel_size
                if speculative_draft_pipeline_parallel_size is None
                else speculative_draft_pipeline_parallel_size
            ),
            tensor_parallel_size=speculative_draft_tensor_parallel_size,
            distributed_executor_backend=target_parallel_config.distributed_executor_backend,
            max_parallel_loading_workers=target_parallel_config.max_parallel_loading_workers,
            disable_custom_all_reduce=target_parallel_config.disable_custom_all_reduce,
            ray_workers_use_nsight=target_parallel_config.ray_workers_use_nsight,
            placement_group=target_parallel_config.placement_group,
            enable_hc_sp=False,
        )

        return draft_parallel_config

    @field_validator("attention_backend", mode="before")
    @classmethod
    def _parse_attention_backend(cls, value: Any) -> Any:
        if isinstance(value, str):
            if value.lower() == "auto":
                return None
            return AttentionBackendEnum[value.upper()]
        return value

    @model_validator(mode="after")
    def _verify_args(self) -> Self:
        if self.tensor_parallel_size is not None:
            raise ValueError(
                "'tensor_parallel_size' is not a valid argument in the "
                "speculative_config. Please pass 'draft_tensor_parallel_size' instead."
            )

        if self.num_speculative_tokens is None:
            raise ValueError(
                "num_speculative_tokens must be provided with "
                "speculative model unless the draft model config contains an "
                "n_predict parameter."
            )

        if self.num_speculative_tokens <= 0:
            raise ValueError(
                "Expected num_speculative_tokens to be greater "
                f"than zero ({self.num_speculative_tokens})."
            )
        ladder = self.dflash_concurrency_drafts
        if ladder is not None:
            if self.num_speculative_tokens_per_batch_size is not None:
                raise ValueError(
                    "Set only one of dflash_concurrency_drafts and "
                    "num_speculative_tokens_per_batch_size."
                )
            check_dflash_concurrency_drafts(
                ladder,
                dflash=self.use_dflash(),
                ngram_assist=self.ngram_assist,
                num_speculative_tokens=self.num_speculative_tokens,
            )
            logger.warning_once(
                "dflash_concurrency_drafts is deprecated and will be removed "
                "after this release. Use num_speculative_tokens_per_batch_size."
            )
            if ladder:
                steps = sorted(ladder.items())
                first_threshold = steps[0][0]
                last_threshold, last_drafts = steps[-1]
                self.num_speculative_tokens_per_batch_size = [
                    (1, first_threshold - 1, self.num_speculative_tokens),
                    *[
                        (start, next_start - 1, drafts)
                        for (start, drafts), (next_start, _) in pairwise(steps)
                    ],
                    (last_threshold, last_threshold, last_drafts),
                ]
            self.dflash_concurrency_drafts = None
        if self.ngram_assist:
            if not self.use_dflash():
                raise ValueError("ngram_assist is only supported with method='dflash'.")
            draft_hf_config = getattr(self.draft_model_config, "hf_config", None)
            dflash_config = getattr(draft_hf_config, "dflash_config", None) or {}
            if int(dflash_config.get("selector_top_k", 0) or 0) <= 0:
                raise ValueError("ngram_assist requires DFlash2 selector capability.")
        if self.use_dflash_ddtree():
            if self.ddtree_budget is None:
                self.ddtree_budget = self.num_speculative_tokens
            if (
                not self.ddtree_disable_tree_verify
                and self.ddtree_budget < self.num_speculative_tokens
            ):
                raise ValueError(
                    "ddtree_budget must be >= num_speculative_tokens when "
                    "dflash_ddtree tree verification is enabled."
                )

        self._verify_mtp_expert_quantization()
        if self.rejection_sample_method == "synthetic":
            # Consolidate to per-position rates
            self.synthetic_acceptance_rates = self._resolve_synthetic_acceptance_rates(
                self.num_speculative_tokens,
                self.synthetic_acceptance_rates,
                self.synthetic_acceptance_length,
            )
            self.synthetic_acceptance_length = None
        elif (
            self.synthetic_acceptance_rates is not None
            or self.synthetic_acceptance_length is not None
        ):
            raise ValueError(
                "synthetic_acceptance_rates / synthetic_acceptance_length "
                "are only valid with rejection_sample_method='synthetic'."
            )

        if self.draft_model_config:
            self.draft_model_config.verify_with_parallel_config(
                self.draft_parallel_config
            )

        self.verify_equal_vocab_size_if_draft_model()
        return self

    def _verify_mtp_expert_quantization(self):
        if self.mtp_expert_quantization is None:
            return
        from vllm.platforms import current_platform

        if not current_platform.is_cuda() or not current_platform.is_device_capability(
            (7, 0)
        ):
            raise ValueError("mtp_expert_quantization currently requires CUDA SM70")
        hf_config = getattr(self.draft_model_config, "hf_config", None)
        if self.method != "mtp" or getattr(hf_config, "architectures", []) != [
            "Qwen4ExpMTP"
        ]:
            raise ValueError("mtp_expert_quantization currently requires Qwen4Exp MTP")
        if self.rejection_sample_method != "standard":
            raise ValueError(
                "mtp_expert_quantization requires standard rejection sampling"
            )

    def verify_equal_vocab_size_if_draft_model(self):
        if (
            self.method == "draft_model"
            and self.target_model_config is not None
            and self.draft_model_config is not None
        ):
            target_vocab_size = self.target_model_config.get_vocab_size()
            draft_vocab_size = self.draft_model_config.get_vocab_size()
            if target_vocab_size != draft_vocab_size:
                raise ValueError(
                    f"Target and draft model should have the same vocabulary size. "
                    f"Target model vocab_size={target_vocab_size}. "
                    f"Draft model vocab_size={draft_vocab_size}. "
                    f"Using models with different tokenizers can cause out-of-bounds "
                    f"errors during speculative decoding."
                )

    @property
    def max_num_new_slots_for_drafting(self) -> int:
        """
        Calculate the maximum number of new slots that might be added to the batch
        when drafting.
        """
        if self.use_dflash():
            # MRV2 DFlash uses one bonus query followed by K mask queries. The
            # scheduler already owns the target query slot, so K more slots
            # must be available to the drafter.
            return self.num_speculative_tokens

        slots_per_req = 0  # for serial non-draft-model methods, no change needed
        if self.parallel_drafting:
            # For parallel drafting, we need one new slot per 'masked' token
            slots_per_req = self.num_speculative_tokens - 1
        if self.uses_draft_model():
            # For draft model-based speculation, we need one new slot per request
            # Since we do not slice the draft tokens
            slots_per_req += 1
        return slots_per_req

    @property
    def max_num_new_target_slots_for_drafting(self) -> int:
        """Return extra slots inserted into the target runner's input batch.

        MRV2 DFlash builds its K+1 query batch in a separate ``InputBuffers``
        instance. Its K draft slots therefore consume draft-runner capacity,
        not the target scheduler's prefill budget. Other proposers retain the
        existing shared-batch accounting.
        """
        if self.use_dflash():
            return 0
        return self.max_num_new_slots_for_drafting

    def use_gemma4_mtp(self) -> bool:
        return (
            self.method == "mtp"
            and self.draft_model_config is not None
            and getattr(self.draft_model_config.hf_config, "model_type", None)
            == "gemma4_mtp"
        )

    def use_step3p5_mtp(self) -> bool:
        return (
            self.method == "mtp"
            and self.draft_model_config is not None
            and getattr(self.draft_model_config.hf_config, "model_type", None)
            == "step3p5_mtp"
        )

    def use_qwen4_exp_mtp(self) -> bool:
        """Return whether Qwen4Exp needs its dedicated proposer."""
        return (
            self.method == "mtp"
            and self.draft_model_config is not None
            and getattr(self.draft_model_config.hf_config, "model_type", None)
            == "qwen4_exp_mtp"
        )

    def use_eagle(self) -> bool:
        return (
            self.method in ("eagle", "eagle3", "mtp")
            or self.use_dflash_family()
            or self.use_dspark()
        )

    def use_eagle_kv_cache(self) -> bool:
        """Whether prefix hits need Eagle's final target-block recompute."""
        # MRV2 DFlash caches its projected draft context KV alongside the
        # target KV. It only needs target hidden states for the uncached suffix,
        # so dropping an additional target block is both unnecessary and can
        # eliminate all prefix hits when hybrid page unification makes blocks
        # large. Keep DDTree and DSpark on their established V1 semantics.
        return self.use_eagle() and not self.use_dflash()

    def use_dflash(self) -> bool:
        return self.method == "dflash"

    def use_dflash_ddtree(self) -> bool:
        return self.method == "dflash_ddtree"

    def use_dflash_family(self) -> bool:
        return self.use_dflash() or self.use_dflash_ddtree()

    def use_dspark(self) -> bool:
        return self.method == "dspark"

    def num_speculative_state_tokens(self) -> int:
        num_spec_tokens = self.num_speculative_tokens or 0
        if self.use_dflash_ddtree() and not self.ddtree_disable_tree_verify:
            return max(num_spec_tokens, self.ddtree_budget or num_spec_tokens)
        return num_spec_tokens

    def num_speculative_state_blocks(self) -> int:
        """State blocks a recurrent cache group allocates per speculative position.

        Zero when accepted GDN tokens are replayed: the state table keeps its
        num_speculative_state_tokens() columns, padded, without blocks behind them.
        """
        if self.gdn_spec_state_replay:
            return 0
        return self.num_speculative_state_tokens()

    def gdn_replay_graph_enabled(self) -> bool:
        """Resolve the graph switch without borrowing DFlash policy for MTP."""
        if self.gdn_state_replay_graph is not None:
            return self.gdn_state_replay_graph
        return self.sm70_dflash2.spec_state_replay_graph if self.use_dflash() else True

    def uses_draft_model(self) -> bool:
        return self.method == "draft_model"

    def uses_extract_hidden_states(self) -> bool:
        return self.method == "extract_hidden_states"

    def use_ngram_gpu(self) -> bool:
        return self.method == "ngram_gpu"

    def __repr__(self) -> str:
        method = self.method
        model = (
            None
            if method
            in (
                "ngram",
                "suffix",
                "extract_hidden_states",
                "custom_class",
            )
            else self.draft_model_config.model
        )
        num_spec_tokens = self.num_speculative_tokens
        return f"SpeculativeConfig({method=}, {model=}, {num_spec_tokens=})"
