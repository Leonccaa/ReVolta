# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFlash2 pipeline policy; operator admission remains beside each operator."""

import os

from pydantic import Field

from vllm import envs
from vllm.config.utils import config
from vllm.logger import init_logger

logger = init_logger(__name__)

# Retain the qualified pipeline schedule, including FP32 logits and dense tie order.
SM70_DFLASH2_VERIFIER_DEFAULTS = {
    "VLLM_SM70_DFLASH2_FUSED_GDN_VERIFY": "1",
    "VLLM_SM70_DFLASH2_FUSED_GDN_COMBINED_SPLIT": "1",
    "VLLM_SM70_DFLASH2_CONTEXT_PIPELINE": "1",
    "VLLM_SM70_DFLASH2_CONTEXT_KV_GRAPH": "1",
    "VLLM_SM70_DFLASH2_QUANT_LM_HEAD": "1",
    "VLLM_SM70_DFLASH2_FP32_LOGITS": "1",
    "VLLM_SM70_FP8_QPN8": "1",
    "VLLM_SM70_DFLASH2_QPN8_RERANK": "1",
    "VLLM_SM70_DFLASH2_VERIFY_FASTPATH": "1",
    "VLLM_SM70_DFLASH2_FUSED_GDN_METADATA": "1",
    "VLLM_SM70_DFLASH2_FUSED_GDN_NORM": "1",
    "VLLM_SM70_DFLASH2_FUSED_GDN_SPLIT": "1",
    "VLLM_SM70_DFLASH2_FUSED_GEMMA_RMS": "1",
    "VLLM_SM70_DFLASH2_FIXED_GEMMA_RMS": "1",
    "VLLM_SM70_DFLASH2_FUSED_SMALLQ_METADATA": "1",
    "VLLM_SM70_DFLASH2_GROUPED_SMALLQ_METADATA": "1",
    "VLLM_SM70_DFLASH2_SPARSE_TARGET_REJECTION": "1",
    "VLLM_SM70_DFLASH2_SHARDED_CONTEXT_FC": "1",
}

# What spec_state_replay=None means. One line to flip the release default;
# supported ordinary routes replay by default for more KV capacity, at a small
# per-step cost. Explicit choices and packed-verifier precedence remain intact.
SM70_DFLASH2_SPEC_STATE_REPLAY_DEFAULT = True

SM70_DFLASH2_LEGACY_FIELDS = {
    "VLLM_SM70_DFLASH2_FUSED_GDN_VERIFY": "fused_gdn_verify",
    "VLLM_SM70_DFLASH2_FUSED_GDN_COMBINED_SPLIT": "fused_gdn_combined_split",
    "VLLM_SM70_DFLASH2_CONTEXT_PIPELINE": "context_pipeline",
    "VLLM_SM70_DFLASH2_CONTEXT_KV_GRAPH": "context_kv_graph",
    "VLLM_SM70_DFLASH2_QUANT_LM_HEAD": "quant_lm_head",
    "VLLM_SM70_DFLASH2_FP32_LOGITS": "fp32_logits",
    "VLLM_SM70_FP8_QPN8": "target_fp8_qpn8",
    "VLLM_SM70_DFLASH2_QPN8_RERANK": "qpn8_rerank",
    "VLLM_SM70_DFLASH2_VERIFY_FASTPATH": "verify_fastpath",
    "VLLM_SM70_DFLASH2_FUSED_GDN_METADATA": "fused_gdn_metadata",
    "VLLM_SM70_DFLASH2_FUSED_GDN_NORM": "fused_gdn_norm",
    "VLLM_SM70_DFLASH2_FUSED_GDN_SPLIT": "fused_gdn_split",
    "VLLM_SM70_DFLASH2_FUSED_GEMMA_RMS": "fused_gemma_rms",
    "VLLM_SM70_DFLASH2_FIXED_GEMMA_RMS": "fixed_gemma_rms",
    "VLLM_SM70_DFLASH2_FUSED_SMALLQ_METADATA": "fused_smallq_metadata",
    "VLLM_SM70_DFLASH2_GROUPED_SMALLQ_METADATA": "grouped_smallq_metadata",
    "VLLM_SM70_DFLASH2_SPARSE_TARGET_REJECTION": "sparse_target_rejection",
    "VLLM_SM70_DFLASH2_SHARDED_CONTEXT_FC": "sharded_context_fc",
}


@config
class Sm70DFlash2Config:
    """Per-engine verifier decisions. None selects the qualified model policy.

    Operator dtype/layout/shape/native checks still govern every dispatch.
    Explicit settings take precedence over legacy aliases during compatibility.
    """

    fused_gdn_verify: bool | None = None
    """Policy for fused gdn verify; None retains automatic qualification."""

    fused_gdn_combined_split: bool | None = None
    """Policy for fused gdn combined split; None retains automatic qualification."""

    context_pipeline: bool | None = None
    """Policy for context pipeline; None retains automatic qualification."""

    context_kv_graph: bool | None = None
    """Policy for context kv graph; None retains automatic qualification."""

    quant_lm_head: bool | None = None
    """Policy for quant lm head; None retains automatic qualification."""

    fp32_logits: bool | None = None
    """Policy for fp32 logits; None retains automatic qualification."""

    target_fp8_qpn8: bool | None = None
    """Policy for target fp8 qpn8; None retains automatic qualification."""

    qpn8_rerank: bool | None = None
    """Policy for qpn8 rerank; None retains automatic qualification."""

    verify_fastpath: bool | None = None
    """Policy for verify fastpath; None retains automatic qualification."""

    fused_gdn_metadata: bool | None = None
    """Policy for fused gdn metadata; None retains automatic qualification."""

    fused_gdn_norm: bool | None = None
    """Policy for fused gdn norm; None retains automatic qualification."""

    fused_gdn_split: bool | None = None
    """Policy for fused gdn split; None retains automatic qualification."""

    fused_gemma_rms: bool | None = None
    """Policy for fused gemma rms; None retains automatic qualification."""

    fixed_gemma_rms: bool | None = None
    """Policy for fixed gemma rms; None retains automatic qualification."""

    fused_smallq_metadata: bool | None = None
    """Policy for fused smallq metadata; None retains automatic qualification."""

    grouped_smallq_metadata: bool | None = None
    """Policy for grouped smallq metadata; None retains automatic qualification."""

    sparse_target_rejection: bool | None = None
    """Policy for sparse target rejection; None retains automatic qualification."""

    qwen4_context_push: bool = False
    """Use the TP4 push buffer for eligible sharded Qwen4 context projections."""

    qwen4_sharded_context_fc: bool = False
    """Shard the FP16 Qwen4 context projection on SM70 NVLink TP4."""

    sharded_context_fc: bool | None = None
    """Policy for sharded context fc; None retains automatic qualification."""

    spec_state_replay: bool | None = None
    """Replay accepted GDN tokens instead of keeping a state block per draft.

    The verifier keeps each recurrent layer's inputs and stores no per-position
    state; once the accepted count is known, the same kernel launch is replayed
    into the request's state block. Each running request then holds 2 instead
    of 2 + num_speculative_tokens state blocks per GDN cache group. None (the
    default) follows SM70_DFLASH2_SPEC_STATE_REPLAY_DEFAULT (on); when that is
    on, it enables replay wherever it is supported, but yields to a packed
    verifier (fused_gdn_verify) enabled by the qualified policy or explicitly.
    True overrides an automatic packed default; explicitly enabling both
    options raises a ValueError.
    False keeps one state block per speculative position. Configuration only,
    no environment alias."""

    spec_state_replay_graph: bool = True
    """Capture the post-sampling GDN state replay in CUDA graphs.

    One graph per FULL verify shape, captured the second time the shape runs;
    mixed steps replay eagerly. Without it the replay's per-layer launches run
    from the host, which costs several milliseconds per step once sampling has
    drained the GPU queue. Only used with spec_state_replay. Configuration only,
    no environment alias."""

    sharded_selector_codebook: bool = True
    """Shard the candidate selector's two vocabulary codebooks across TP ranks.

    Each rank keeps 1/TP of the rows; a lookup reads the owner's rows and an
    all-reduce preserves finite nonzero values bitwise on every rank. Zero
    values are equal, but their sign may change when adding +0. Saves
    (TP-1)/TP of the codebooks' memory per GPU for one small all-reduce per
    codebook and draft step. On by default; set False to keep full codebooks
    on every rank. Configuration only, no environment alias."""

    qualified: bool = Field(default=False, init=False, repr=False)
    """Whether the retained complete-model validation boundary matches."""

    resolved: bool = Field(default=False, init=False, repr=False)
    """Whether the per-engine policy has been resolved."""

    explicit_fields: tuple[str, ...] = Field(default=(), init=False, repr=False)
    """Explicit configuration or legacy settings, used by mixed-format defaults."""

    def resolve(self, *, qualified: bool) -> None:
        if "VLLM_SM70_DFLASH2_QPN8_DENSE_ORDER" in os.environ:
            logger.warning_once(
                "VLLM_SM70_DFLASH2_QPN8_DENSE_ORDER is deprecated and ignored: "
                "dense tie ordering is mandatory after retiring the failed "
                "candidate-order experiment. No replacement switch is needed. "
                "The alias remains for one full released compatibility cycle."
            )
        if self.resolved:
            return
        explicit = []
        for name, field in SM70_DFLASH2_LEGACY_FIELDS.items():
            configured = getattr(self, field)
            if configured is not None or name in os.environ:
                explicit.append(field)
            if name in os.environ:
                logger.warning_once(
                    "%s is deprecated; use speculative_config.sm70_dflash2.%s. "
                    "Explicit configuration takes precedence. The alias remains "
                    "for one full released compatibility cycle.",
                    name,
                    field,
                )
            if configured is None:
                configured = (
                    bool(int(SM70_DFLASH2_VERIFIER_DEFAULTS[name]))
                    if qualified and name not in os.environ
                    else envs.environment_variables[name]()
                )
            setattr(self, field, configured)
        self.explicit_fields = tuple(explicit)
        self.qualified = qualified
        self.resolved = True

    def fill_unset(self, field: str, value: bool) -> None:
        """Set a model default; configuration and the legacy alias win."""
        name = next(k for k, v in SM70_DFLASH2_LEGACY_FIELDS.items() if v == field)
        if getattr(self, field) is None and name not in os.environ:
            setattr(self, field, value)

    def graph_options(self) -> dict[str, bool | None]:
        options = {
            field: getattr(self, field) for field in SM70_DFLASH2_LEGACY_FIELDS.values()
        }
        # Listed only when on, so turning it off keeps the earlier compile keys.
        if self.sharded_selector_codebook:
            options["sharded_selector_codebook"] = True
        # The push option affects only eager collection before graph replay.
        if self.qwen4_sharded_context_fc:
            options["qwen4_sharded_context_fc"] = True
        return options


def capture_sm70_dflash2_config(vllm_config=None) -> Sm70DFlash2Config | None:
    """Capture during initialization, then pass the object with its owning layer."""
    if vllm_config is None:
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
    spec = getattr(vllm_config, "speculative_config", None)
    return getattr(spec, "sm70_dflash2", None)


def sm70_dflash2_enabled(field: str, policy: Sm70DFlash2Config | None) -> bool:
    if policy is not None and policy.resolved:
        return bool(getattr(policy, field))
    # Direct operator tests and unconfigured callers retain the legacy contract.
    name = next(
        name for name, value in SM70_DFLASH2_LEGACY_FIELDS.items() if value == field
    )
    return bool(getattr(envs, name))
