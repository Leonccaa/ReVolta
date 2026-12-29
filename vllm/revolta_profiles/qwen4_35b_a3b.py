# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4-35B-A3B defaults: Qwen4MoeForConditionalGeneration.

Takes the shared Qwen QSA tables in qwen_qsa.py; the speculative tables
below are this model's alone. Measurement notes sit next to each value.
"""

import os
from argparse import Namespace
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.revolta_profiles import qwen_qsa
from vllm.revolta_profiles.base import (
    RevoltaModelProfile,
    RevoltaProfileContext,
)

if TYPE_CHECKING:
    from vllm.config.vllm import VllmConfig
    from vllm.engine.arg_utils import EngineArgs
    from vllm.revolta_profile import InterconnectMode

logger = init_logger(__name__)


class Qwen4_35BA3BProfile(RevoltaModelProfile):
    QWEN_QSA_POLICY = True

    # The GDN geometry the values below were measured with; another shape
    # under this architecture name takes no defaults.
    GDN_SHAPE = (
        ("hidden_size", 2048),
        ("linear_num_key_heads", 16),
        ("linear_num_value_heads", 32),
        ("linear_key_head_dim", 128),
        ("linear_value_head_dim", 128),
    )
    # The Flash-Next TP4 batched-HC chain is built for hidden 2560 only, so
    # the MTP and DFlash2 verify batches (2..64 rows) reach a fused HC only
    # through the replicated packs. Custom all-reduce reports PCIe TP4 as
    # fully connected, which would otherwise skip them. The target keeps the
    # replicated packs resident. An admitted NVLink HC LL uses shard packs.
    # At TP4 the model has 4 key and 8 value GDN heads per rank. With FP8
    # weights and MTP3 on four PCIe V100s the native verifier raised
    # single-request decode from 50.8 to 51.9 verification steps per second.
    # DFlash2 replays states through the same verifier launch (width 8), so
    # it takes it as well.
    # The remaining routes were measured together on four PCIe V100s with
    # NVFP4 weights and INT8 KV: single-request decode went from 17.2 to
    # 10.8 ms per verification step with MTP3, and from 21.6 to 13.4 ms with
    # DFlash2 and seven drafts.
    QWEN4_35B_SPEC_DEFAULTS = {
        "VLLM_SM70_QWEN38_HC_PREFER_REPLICATED": "1",
        "VLLM_SM70_MTP_GDN_NATIVE_VERIFY": "1",
        "VLLM_SM70_QWEN4_HC_ALLREDUCE_COMBINE": "1",
        # The split-K4 GDN input projection: 6 us less per GDN layer for a
        # packed copy of the projection weights, about 364 MiB per rank.
        "VLLM_SM70_QWEN38_GDN_NO_PACK": "0",
    }
    # The draft vocabulary ranking only narrows what the drafter can propose;
    # the target still verifies against the full vocabulary.
    QWEN4_35B_MTP_DEFAULTS = {
        "VLLM_SM70_MTP_STATIC_DRAFT_VOCAB_RANKING": "qwen4_bpe_special",
        "VLLM_SM70_MTP_DRAFT_SINGLE_GRAPH": "1",
    }
    QWEN4_35B_SPEC_KERNEL_DEFAULTS = {
        "sm70_qsa_device_history": True,
        "sm70_qsa_input_batch": True,
        # Long-chunk HC kernels: with the NVFP4 M64 expert prefill, 4K
        # prompt processing went from 5,821 to 6,307 tokens per second.
        # piecewise_prefill_scope turns it off for the form measured there.
        "sm70_hc_down_fixed_order": True,
        # One resident copy of the replicated HC weights (about 0.65 GiB per
        # GPU less); turn off to reload weights in place.
        "sm70_hc_single_copy": True,
    }
    # The block-level FP8 expert decode needs its own weight layout, which
    # the single-token compact route (on by default) would otherwise claim at
    # load.
    QWEN4_35B_SPEC_FP8_DEFAULTS = {
        "VLLM_SM70_QWEN4_FP8_MOE_FUSED_DECODE": "1",
        "VLLM_SM70_FP8_MOE_LEGACY_SINGLE_TOKEN_COMPACT": "0",
        # The indexed MoE W13 of 1 to 16 rows (8 to 128 routed slots). The
        # startup measurement picked different launches from one start to the
        # next (decode at 8 requests 868 to 947 tokens per second on four PCIe
        # V100s). Measured in the serving graphs there, 8x128x32 with 6 splits
        # was the fastest or within 1% at 1, 2, 4 and 8 requests (78.0 decode
        # steps per second per request at 8 requests, against 77.0 with 9 and
        # 76.6 with 12 splits).
        "VLLM_SM70_MOE_GEMM_LAUNCHES": (
            "sm70_f16_e4m3k128_f16_tnt_ibb_8x256x2048_256|8x128x32:6:0:1;"
            "sm70_f16_e4m3k128_f16_tnt_ibb_16x256x2048_256|8x128x32:6:0:1;"
            "sm70_f16_e4m3k128_f16_tnt_ibb_24x256x2048_256|8x128x32:6:0:1;"
            "sm70_f16_e4m3k128_f16_tnt_ibb_32x256x2048_256|8x128x32:6:0:1;"
            "sm70_f16_e4m3k128_f16_tnt_ibb_40x256x2048_256|8x128x32:6:0:1;"
            "sm70_f16_e4m3k128_f16_tnt_ibb_48x256x2048_256|8x128x32:6:0:1;"
            "sm70_f16_e4m3k128_f16_tnt_ibb_56x256x2048_256|8x128x32:6:0:1;"
            "sm70_f16_e4m3k128_f16_tnt_ibb_64x256x2048_256|8x128x32:6:0:1;"
            "sm70_f16_e4m3k128_f16_tnt_ibb_72x256x2048_256|8x128x32:6:0:1;"
            "sm70_f16_e4m3k128_f16_tnt_ibb_80x256x2048_256|8x128x32:6:0:1;"
            "sm70_f16_e4m3k128_f16_tnt_ibb_88x256x2048_256|8x128x32:6:0:1;"
            "sm70_f16_e4m3k128_f16_tnt_ibb_96x256x2048_256|8x128x32:6:0:1;"
            "sm70_f16_e4m3k128_f16_tnt_ibb_104x256x2048_256|8x128x32:6:0:1;"
            "sm70_f16_e4m3k128_f16_tnt_ibb_112x256x2048_256|8x128x32:6:0:1;"
            "sm70_f16_e4m3k128_f16_tnt_ibb_120x256x2048_256|8x128x32:6:0:1;"
            "sm70_f16_e4m3k128_f16_tnt_ibb_128x256x2048_256|8x128x32:6:0:1"
        ),
    }
    # One 32 GB card has the GPU memory of two 16 GB cards at TP2, where the
    # packed weight copies left a negative KV budget (docs/qwen4-35b-a3b.md,
    # 16 GB cards): TP1 leaves them out as that recipe does, and the drafter
    # reads the main lm_head instead of its own 147,456-row copy (0.28 GiB
    # per card at TP2; about 5% slower at one request). Each name set in the
    # environment wins.
    TP1_MEMORY_DEFAULTS = {
        "VLLM_SM70_QWEN38_GDN_NO_PACK": "1",
        "VLLM_SM70_QWEN38_BATCH_FASTPATH": "0",
        "VLLM_SM70_MTP_HC_BATCH": "0",
        "VLLM_SM70_MTP_ROUTER_BATCH": "0",
        "VLLM_SM70_MTP_SHARED_BATCH": "0",
        "VLLM_SM70_MTP_STATIC_DRAFT_VOCAB_RANKING": "",
    }
    # Audited for this model only, so other models keep their audit line.
    QWEN4_35B_AUDITED_NAMES = tuple(
        sorted(
            set(QWEN4_35B_SPEC_DEFAULTS)
            | set(QWEN4_35B_MTP_DEFAULTS)
            | set(QWEN4_35B_SPEC_FP8_DEFAULTS)
            | set(TP1_MEMORY_DEFAULTS)
        )
    )
    # Measured fastest for thinking requests (four PCIe V100s); without
    # thinking, 1 draft is faster from 3 requests up.
    DFLASH2_K7_SCHEDULE = [(1, 1, 7), (2, 16, 3)]
    # Images default to 1 MP each (see the ProcessingInfo). A chat that resends
    # its earlier images counts them again; the context bounds a request first.
    MM_LIMITS = {"image": 128, "video": 1}
    # Eight frames, so a video keeps four temporal positions (the encoder
    # pairs frames), each about 0.5 MP by the video pixel default (see the
    # ProcessingInfo): a video still takes at most about 2,048 tokens.
    MM_VIDEO_NUM_FRAMES = 8
    RUST_IMAGE_MAX_PIXELS = qwen_qsa.IMAGE_MAX_PIXELS
    RUST_VIDEO_MAX_PIXELS = qwen_qsa.VIDEO_MAX_PIXELS
    # Multimodal encoder outputs are cached in an ECCPUConnector host region.
    EC_CPU_CACHE_DEFAULT = True

    # A TP2 rank carries twice the TP4 width, and so do its decode graphs.
    # Graph reserve (MiB) of NVFP4 + MTP with a planar cache on TP2, by the
    # largest capture size, as (up to this size, reserve); the last tier
    # takes every larger size and a size not known yet. Measured per rank on
    # two V100s with the INT8 cache: capture sizes [4, 8, 16] took 0.22-0.23
    # GiB at four requests on the GPU cache and 0.29 GiB with Host KV for
    # four requests of up to 256K with the custom all-reduce, and about 369
    # MiB on NCCL; the default sizes took 1.34-1.39 GiB. On TP2 the frontend
    # does not always know whether the workers end up on the custom
    # all-reduce or NCCL, so each tier takes the larger of the two. With
    # sixteen requests on 32 GB V100s, sizes [4, 8, 12, 16] took 0.25 GiB
    # with the custom all-reduce and 0.40 GiB (about 414 MiB) on NCCL, and
    # sizes up to 64 tokens 0.53 and 0.89 GiB.
    TP2_MTP_PLANAR_KV_GRAPH_TIERS: tuple[tuple[int | None, int], ...] = (
        (16, 450),
        (None, 1500),
    )
    # The same for FP8 weights, measured as above: sizes [4, 8, 12, 16] took
    # 0.36 GiB with the custom all-reduce and 0.52 GiB on NCCL, sizes up to
    # 64 tokens 0.70 and 1.08 GiB.
    TP2_FP8_MTP_PLANAR_KV_GRAPH_TIERS: tuple[tuple[int | None, int], ...] = (
        (16, 600),
        (None, 1200),
    )
    # The same for NVFP4 + MTP3 with an explicit FP16 cache on TP2, which
    # takes no planar-cache defaults and so had no tier before. Measured per
    # rank on two 32 GB V100s with NCCL and the prefill lane off: sizes up to
    # 16 took 0.29-0.36 GiB at four requests, sizes [4, ..., 32] 0.80 GiB at
    # eight requests (about 820 MiB), and sizes up to 64 tokens 0.98 GiB at
    # sixteen requests. The 850 tier is the eight-request measurement rounded
    # up, with a small margin; 450 and 1200 are the maintainers' values for
    # the four- and sixteen-request measurements. Only NCCL was measured: the
    # custom all-reduce, 16 GB cards and Host KV at sixteen requests were not.
    TP2_MTP_FP16_KV_GRAPH_TIERS: tuple[tuple[int | None, int], ...] = (
        (16, 450),
        (32, 850),
        (None, 1200),
    )
    # Graph reserve (MiB) of NVFP4 + MTP with a planar cache on TP1. Graphs
    # of up to 16 tokens took about 0.29 GiB on one V100; above that is
    # twice the TP2 tier, not measured.
    # VLLM_V2_CUDAGRAPH_MEM_MIB overrides it.
    TP1_MTP_PLANAR_KV_GRAPH_TIERS: tuple[tuple[int | None, int], ...] = (
        (16, 400),
        (None, 3000),
    )

    @classmethod
    def lane_graph_node_bytes(cls, model_config: Any) -> int:
        from vllm import revolta_profile

        # On V100 TP4, seven NVFP4 captures added 186 MiB per rank outside
        # the PyTorch allocator. At 40 layers and ~75 nodes per layer and
        # shape, that is about 9 KiB per node.
        if revolta_profile.has_nvfp4_weights(model_config):
            return 9 * 1024
        return super().lane_graph_node_bytes(model_config)

    @classmethod
    def prefill_lane_defaults(cls, ctx: RevoltaProfileContext) -> dict[str, Any]:
        # The only main-path kernel that needs CTAs at once is the NVLink HC
        # LL up kernel: 6 CTAs per 8-row group, 8 per V100 SM (cuobjdump).
        # Restricted-tier chunks as large as the full tier's (8192 rounds
        # down to seven 1072-token state blocks): the peer-copy lane pays a
        # fixed number of synchronizations per chunk, so larger chunks carry
        # more tokens each. On four V100s (TP4, MTP3, mixed load) one, three
        # and seven blocks gave 2329, 3966 and 4684 lane tokens/s over NVLink
        # with decode TPOT unchanged; lane memory is sized by the full tier.
        return {
            "enabled": True,
            "main_coresident_sms": 1,
            "chunk_tokens": 8192,
            # Long prompts take turns in the lane instead of prefilling on the
            # main path (capped at max_num_seqs). Four PCIe V100s, FP8 TP4,
            # two 48-64K prefills and four 6-10K decodes: decode TPOT median
            # 137.7 ms with one lane job, 9.2 with four, 6.9 with sixteen;
            # medium-prompt first token 10.8, 7.0 and 7.6 s. No limit of the
            # lane's own (max_jobs): max_num_seqs bounds the jobs.
            # Images and video take the lane too.
            "multimodal": True,
            # What the lane allocates once the KV cache exists. Its restricted
            # tiers run and its attention workspaces are created before the
            # KV cache, so only block tables and attention metadata are left:
            # 2 MiB per rank on four PCIe V100s (FP8 TP4, MTP3, INT8 cache,
            # 16 requests of up to 131072 tokens); they grow with max_num_seqs
            # and max_model_len. The rest covers a full forward peaking above
            # the profiled one (about 32 MiB on TP4 without sequence
            # parallelism). On TP2 a long prefill takes the folded H8 INT8
            # reader, which the start-up warm-up does not run, with a
            # transient copy of its selection table (about 128 MiB at 8192
            # rows): 192 MiB there, from that estimate, not measured.
            "post_kv_reserve_mib": 64 if ctx.tensor_parallel_size == 4 else 192,
            # The main path's step: one 1072-token state block beside 16
            # decodes with up to 7 draft tokens (DFlash2; MTP3 takes 64).
            # The tail a lane job leaves to the main path (one to two state
            # blocks) then takes at most two steps. The KV cache sets aside
            # the main path's activations for this step, not for
            # max_num_batched_tokens.
            "main_step_tokens": 1072 + 16 * 8,
            # Prompts the main path reads in two such steps stay on it.
            "min_prompt_tokens": 2 * 1072,
            # The hidden-state all-reduce (or sequence-parallel reduce-scatter)
            # of a whole chunk, 8192 tokens x 2048 x FP16 = 32 MiB, takes one
            # round. Wider collectives take more: the sequence-parallel
            # all-gathers of the four HC streams (up to 80 MiB with MTP), the
            # MTP draft input gather and the DCP attention all-to-all.
            "peer_copy_staging_mib": 32,
            # Over NVLink the lane waits on its kernel launches, which the
            # graphs remove: on two machines with four V100-SXM2 (FP8 TP4,
            # MTP3, 8192-token chunks) an idle 64K prompt's first token came
            # 8.5-9.5% sooner (16K and 32K 8-9%), mixed load the same, for
            # 0.66 GiB of KV cache per GPU. Over PCIe the lane waits on the
            # GPU: 1% sooner for 0.6 GiB, so off.
            "cuda_graphs": ctx.interconnect_mode == "nvlink",
        }

    @classmethod
    def apply_late_defaults(
        cls, vllm_config: "VllmConfig", topology_mode: "InterconnectMode | None"
    ) -> bool:
        """Set the PCIe lane defaults once KV precision and scheduling are known."""
        from vllm import revolta_profile

        lane = vllm_config.prefill_lane_config
        parallel = vllm_config.parallel_config
        cache = vllm_config.cache_config
        spec = vllm_config.speculative_config
        if (
            parallel.sm70_tp4_pcie
            and parallel.decode_context_parallel_size == 1
            and lane.enabled
            and lane.comm_backend == "peer_copy"
            and not lane.main_reserved_sms
            and not lane.cuda_graphs
            and lane.sm_tiers == [48]
            and spec is not None
            and spec.method == "mtp"
            and spec.num_speculative_tokens == 3
            and spec.num_speculative_tokens_per_batch_size is not None
            and vllm_config.scheduler_config.async_scheduling
            and cache.cache_dtype == "int8"
            and not cache.kv_cache_memory_bytes
            and not vllm_config.kernel_config.long_context_kv.enabled
            and revolta_profile.has_nvfp4_weights(vllm_config.model_config)
        ):
            # Two concurrent 64K prompts reached first text 7.25 and 2.58 s
            # sooner, at a cost of 10% of background decode frames per second.
            if revolta_profile._profile_filled(
                lane, "twin_pipeline", lane.twin_pipeline
            ):
                lane.twin_pipeline = True
                lane._profile_values["twin_pipeline"] = True
            if lane.twin_pipeline:
                lane.set_default_chunk_limits(7 * 1072)
        # This hook's return value selects the Flash-Next wide verifier.
        return False

    @classmethod
    def check_rust_auto(cls, model_config: Any, args: Namespace, *, epd: bool) -> None:
        from vllm import revolta_profile

        quant = getattr(model_config.hf_config, "quantization_config", None) or {}
        nvfp4 = revolta_profile.has_nvfp4_weights(model_config)
        if (quant.get("quant_method") != "fp8" and not nvfp4) or not cls.has_gdn_shape(
            model_config
        ):
            raise ValueError("Qwen4-35B auto requires FP8 or NVFP4 serving")
        if epd and args.mm_encoder_only:
            return
        if args.tensor_parallel_size == 1 and not nvfp4:
            raise ValueError("Qwen4-35B auto requires NVFP4 for TP1")
        if (
            args.decode_context_parallel_size != 1
            or args.tokenizer_mode != "qwen4"
            or args.reasoning_parser != "qwen4"
            or args.tool_call_parser != "qwen4"
        ):
            raise ValueError(
                "Qwen4-35B auto requires DCP1 and native qwen4 tokenizer and parsers"
            )

    @classmethod
    def admits_parallel(
        cls, tensor_parallel_size: int, decode_context_parallel_size: int
    ) -> bool:
        # TP2 takes the TP4 env, kernel config, INT8 KV, async MTP and MTP
        # schedule tables (the native paths check their own per-rank
        # shapes); only the measured graph reserve differs. The schedule is
        # to be adjusted after TP2 measurements. TP2 and TP1 need DCP 1.
        return tensor_parallel_size == 4 or (
            tensor_parallel_size in (1, 2) and decode_context_parallel_size == 1
        )

    @classmethod
    def has_gdn_shape(cls, model_config: Any) -> bool:
        text = getattr(model_config, "hf_text_config", None)
        return all(getattr(text, name, None) == value for name, value in cls.GDN_SHAPE)

    @classmethod
    def has_qsa_capability(cls, model_config: Any) -> bool:
        if not qwen_qsa.has_qwen_qsa_capability(model_config):
            logger.info_once(
                "Qwen4-35B-A3B without QSA selector metadata; "
                "ReVolta Qwen4-35B-A3B defaults are not applied."
            )
            return False
        if not cls.has_gdn_shape(model_config):
            logger.info_once(
                "Qwen4MoeForConditionalGeneration with a GDN shape other than "
                "Qwen4-35B-A3B's; ReVolta Qwen4-35B-A3B defaults are not applied."
            )
            return False
        return True

    @classmethod
    def nvlink_auto_profile(cls, model_config: Any, mode: "InterconnectMode") -> bool:
        from vllm import revolta_profile

        quantization = getattr(model_config, "quantization", None)
        return mode == "nvlink" and (
            quantization == "awq"
            or revolta_profile.has_nvfp4_weights(model_config)
            # The HC and NVLink paths do not depend on the expert weight
            # format, and the official checkpoint is FP8.
            or quantization == "fp8"
        )

    @classmethod
    def hc_sp_default(cls, model_config: Any, mode: "InterconnectMode | None") -> bool:
        """Also on PCIe, with or without P2P (without P2P, which the frontend
        cannot tell apart before the workers start, it was not measured).
        Figures in docs/qwen4-35b-a3b.md (Speed)."""
        return mode in ("pex_p2p", "no_p2p") or super().hc_sp_default(
            model_config, mode
        )

    @classmethod
    def mtp_defaults_to_async_scheduling(
        cls, model_config: Any, mode: "InterconnectMode"
    ) -> bool:
        """GDN state replay needs synchronous scheduling, which puts the
        scheduling and input preparation of the next step between two
        verifier launches. For this model that host time is a larger share of
        the step than the replay saves in KV memory, on any interconnect."""
        return True

    @classmethod
    def env_defaults(
        cls,
        model_config: Any,
        tensor_parallel_size: int,
        *,
        interconnect_mode: "InterconnectMode" = "pex_p2p",
        speculative_method: str | None = None,
        hybrid_serving: bool = False,
        allow_shared_expert_overlap: bool = True,
        kv_cache_dtype: str | None = None,
        num_speculative_tokens_per_batch_size: list[tuple[int, int, int]] | None = None,
        num_speculative_tokens: int | None = None,
        mixed_prefill_step_latency_ms: float = 0,
        max_cudagraph_capture_size: int | None = None,
    ) -> dict[str, str]:
        """Environment defaults of an admitted model, before native imports.

        A later call may refine a value written here (EngineArgs may not
        know the speculative method or the KV dtype that VllmConfig
        resolves). Explicit environment values always win. AWQ takes no
        format tier: the QPN banks need hidden 2560.
        """
        from vllm import revolta_profile

        defaults = dict(qwen_qsa.COMMON_DEFAULTS)
        planar_kv = kv_cache_dtype in qwen_qsa.PLANAR_KV_DTYPES
        graph_reserve = None
        quantization = getattr(model_config, "quantization", None)
        if revolta_profile.has_nvfp4_weights(model_config):
            defaults.update(qwen_qsa.NVFP4_DEFAULTS)
            if speculative_method == "dflash":
                defaults.update(qwen_qsa.DFLASH_DEFAULTS)
                if planar_kv:
                    defaults.update(qwen_qsa.NVFP4_DFLASH_PLANAR_KV_DEFAULTS)
            elif speculative_method == "mtp" and planar_kv:
                defaults.update(
                    qwen_qsa.mtp_planar_kv_defaults(
                        num_speculative_tokens_per_batch_size, num_speculative_tokens
                    )
                )
                tiers = {
                    1: cls.TP1_MTP_PLANAR_KV_GRAPH_TIERS,
                    2: cls.TP2_MTP_PLANAR_KV_GRAPH_TIERS,
                }.get(tensor_parallel_size)
                if tiers is not None:
                    graph_reserve = _graph_reserve_tier(
                        tiers, max_cudagraph_capture_size
                    )
            elif (
                speculative_method == "mtp"
                and kv_cache_dtype == "float16"
                and tensor_parallel_size == 2
            ):
                graph_reserve = _graph_reserve_tier(
                    cls.TP2_MTP_FP16_KV_GRAPH_TIERS, max_cudagraph_capture_size
                )
        elif quantization == "fp8" and speculative_method == "dflash":
            # Not measured with FP8 weights: the NVFP4 values, since the
            # graphs follow the speculative method rather than the format.
            defaults.update(qwen_qsa.DFLASH_DEFAULTS)
            if planar_kv:
                defaults.update(qwen_qsa.NVFP4_DFLASH_PLANAR_KV_DEFAULTS)
        elif quantization == "fp8" and speculative_method == "mtp" and planar_kv:
            if tensor_parallel_size == 2:
                graph_reserve = _graph_reserve_tier(
                    cls.TP2_FP8_MTP_PLANAR_KV_GRAPH_TIERS,
                    max_cudagraph_capture_size,
                )
            elif tensor_parallel_size == 4 and interconnect_mode != "no_p2p":
                # The NVFP4 MTP tiers: FP8 + MTP3 (with a schedule) and the
                # INT8 cache captured 0.48 GiB per rank on four PCIe V100s
                # with the custom all-reduce (graphs up to 64 tokens), under
                # the 705 MiB tier; without a value the reserve was the
                # 8192-token profile peak, 0.93 GiB. With NCCL instead
                # (no_p2p, e.g. the custom all-reduce off) the same graphs
                # took 0.84 GiB, above every tier, so that path keeps the
                # profiled peak.
                defaults.update(
                    qwen_qsa.mtp_planar_kv_defaults(
                        num_speculative_tokens_per_batch_size, num_speculative_tokens
                    )
                )
        if speculative_method in ("mtp", "dflash"):
            defaults.update(cls.QWEN4_35B_SPEC_DEFAULTS)
            if speculative_method == "mtp":
                defaults.update(cls.QWEN4_35B_MTP_DEFAULTS)
            if quantization == "fp8":
                defaults.update(cls.QWEN4_35B_SPEC_FP8_DEFAULTS)
        if tensor_parallel_size == 1:
            defaults.update(cls.TP1_MEMORY_DEFAULTS)
        qwen_qsa.add_interconnect_and_serving_defaults(
            defaults,
            interconnect_mode=interconnect_mode,
            speculative_method=speculative_method,
            nvlink_auto=cls.nvlink_auto_profile(model_config, interconnect_mode),
            hybrid_serving=hybrid_serving,
        )
        if graph_reserve is not None:
            # Kept under no_p2p too: there the profiled peak the reserve
            # would fall back to was 0.10 GiB. TP1 has no all-reduce at all.
            defaults["VLLM_V2_CUDAGRAPH_MEM_MIB"] = str(graph_reserve)
        return defaults

    @classmethod
    def apply_env_defaults(cls, model_config: Any, *args: Any, **kwargs: Any) -> None:
        from vllm import revolta_profile

        if kwargs.get("interconnect_mode") == "no_p2p":
            revolta_profile.withdraw_custom_ar_defaults()
        revolta_profile._apply_profile_defaults(
            cls.env_defaults(model_config, *args, **kwargs)
        )

    @classmethod
    def apply_engine_defaults(
        cls, engine_args: "EngineArgs", model_config: Any, ctx: RevoltaProfileContext
    ) -> None:
        qwen_qsa.apply_serving_arguments(engine_args, model_config, ctx, qwen4=True)
        cls.apply_env_defaults(
            model_config,
            engine_args.tensor_parallel_size,
            interconnect_mode=ctx.interconnect_mode,
            speculative_method=(engine_args.speculative_config or {}).get("method"),
            hybrid_serving=qwen_qsa.is_hybrid_serving(model_config, ctx),
            allow_shared_expert_overlap=not (
                engine_args.enable_expert_parallel or engine_args.enable_dbo
            ),
        )

    @classmethod
    def speculative_config_defaults(
        cls, engine_args: "EngineArgs", spec: Any, lookup_source: Any
    ) -> dict[str, Any]:
        model_config = spec.target_model_config
        return qwen_qsa.speculative_config_defaults(
            engine_args,
            spec,
            lookup_source,
            nvlink_auto=lambda mode: cls.nvlink_auto_profile(model_config, mode),
            async_mtp=lambda mode: cls.mtp_defaults_to_async_scheduling(
                model_config, mode
            ),
            dflash2_k7_schedule=cls.DFLASH2_K7_SCHEDULE,
        )

    @classmethod
    def refine_config(
        cls, vllm_config: "VllmConfig", ctx: RevoltaProfileContext
    ) -> None:
        parallel = vllm_config.parallel_config
        cls.apply_env_defaults(
            vllm_config.model_config,
            parallel.tensor_parallel_size,
            interconnect_mode=ctx.interconnect_mode,
            speculative_method=getattr(vllm_config.speculative_config, "method", None),
            allow_shared_expert_overlap=not (
                parallel.enable_expert_parallel or parallel.enable_dbo
            ),
            hybrid_serving=ctx.serving,
        )

    @classmethod
    def refine_resolved_config(
        cls, vllm_config: "VllmConfig", ctx: RevoltaProfileContext
    ) -> None:
        parallel = vllm_config.parallel_config
        cls.apply_env_defaults(
            vllm_config.model_config,
            parallel.tensor_parallel_size,
            interconnect_mode=ctx.interconnect_mode,
            speculative_method=getattr(vllm_config.speculative_config, "method", None),
            allow_shared_expert_overlap=not (
                parallel.enable_expert_parallel or parallel.enable_dbo
            ),
            **qwen_qsa.refine_resolved_args(vllm_config),
            max_cudagraph_capture_size=_explicit_max_capture_size(vllm_config),
        )

    @classmethod
    def has_spec_profile(cls, vllm_config: "VllmConfig") -> bool:
        spec = vllm_config.speculative_config
        return spec is not None and spec.method in ("mtp", "dflash")

    @classmethod
    def skinny_moe_default(cls, vllm_config: "VllmConfig") -> bool:
        """Enable the block-level Skinny decode for MTP and DFlash2."""
        return cls.has_spec_profile(vllm_config)

    @classmethod
    def skinny_prefill_default(cls, vllm_config: "VllmConfig") -> bool:
        from vllm import revolta_profile

        return (
            vllm_config.parallel_config.tensor_parallel_size == 4
            and revolta_profile.has_nvfp4_weights(vllm_config.model_config)
        )

    @classmethod
    def piecewise_prefill_scope(cls, vllm_config: "VllmConfig") -> bool:
        """Whether steps with prefill rows replay graphs by default.

        With the fixed-order HC down projection on, they run without graph
        replay, which costs short prompts about 70 ms to the first token (see
        tests/config/revolta_profiles/INVENTORY.md). Only the measured form
        leaves the kernel off: NVFP4, MTP3 with a schedule, planar KV, four
        PCIe V100s, graphs captured at the default sizes, and no more requests
        than the MTP graph request cap (16 by default).
        """
        from vllm import revolta_profile
        from vllm.config.compilation import CompilationMode, CUDAGraphMode
        from vllm.config.vllm import _SM70_MTP_CUDAGRAPH_MAX_REQUESTS

        spec = vllm_config.speculative_config
        mode = vllm_config.compilation_config.cudagraph_mode
        compile_mode = vllm_config.compilation_config.mode
        max_graph_reqs = (
            vllm_config.kernel_config.sm70_mtp_graph_max_requests
            or _SM70_MTP_CUDAGRAPH_MAX_REQUESTS
        )
        # The split MTP default (on) is set after the kernel defaults, so only an
        # explicit value is visible here.
        return (
            not vllm_config.model_config.enforce_eager
            and bool(int(os.environ.get("VLLM_SM70_MTP_SPLIT_DRAFT_CUDAGRAPHS", "1")))
            and compile_mode in (None, CompilationMode.VLLM_COMPILE)
            and vllm_config.scheduler_config.max_num_seqs <= max_graph_reqs
            and (mode is None or mode.mixed_mode() == CUDAGraphMode.PIECEWISE)
            and vllm_config.parallel_config.sm70_tp4_topology == "pex_p2p"
            and spec is not None
            and spec.method == "mtp"
            and spec.num_speculative_tokens == 3
            and spec.num_speculative_tokens_per_batch_size is not None
            and vllm_config.cache_config.cache_dtype in qwen_qsa.PLANAR_KV_DTYPES
            and revolta_profile.has_nvfp4_weights(vllm_config.model_config)
        )

    @classmethod
    def mtp_prefill_graph_token_sizes(
        cls, vllm_config: "VllmConfig"
    ) -> tuple[int, ...]:
        # With the fixed-order kernel on, steps with prefill rows never replay
        # a graph. An explicit switch outside the measured form adds nothing.
        if (
            vllm_config.kernel_config.sm70_hc_down_fixed_order is False
            and cls.piecewise_prefill_scope(vllm_config)
        ):
            return vllm_config.kernel_config.sm70_graph_sizes.mixed_prefill_token_sizes
        return ()

    @classmethod
    def kernel_config_defaults(cls, vllm_config: "VllmConfig") -> dict[str, Any]:
        from vllm.config.kernel import Sm70GdnTuningConfig, Sm70PleTuningConfig

        defaults: dict[str, Any] = {
            "sm70_ple_tuning": Sm70PleTuningConfig(),
            "sm70_gdn_tuning": Sm70GdnTuningConfig(),
            "sm70_qsa_prefill_page4": True,
            **qwen_qsa.sm70_qsa_tuning_defaults(),
        }
        if cls.has_spec_profile(vllm_config):
            defaults.update(cls.QWEN4_35B_SPEC_KERNEL_DEFAULTS)
            if cls.piecewise_prefill_scope(vllm_config):
                defaults["sm70_hc_down_fixed_order"] = False
        return defaults

    @classmethod
    def audited_names(cls, model_config: Any) -> tuple[str, ...]:
        return cls.QWEN4_35B_AUDITED_NAMES if cls.has_gdn_shape(model_config) else ()

    @classmethod
    def mm_limits_default(cls) -> dict[str, int] | None:
        return cls.MM_LIMITS


def _explicit_max_capture_size(vllm_config: "VllmConfig") -> int | None:
    """The largest CUDA graph capture size known so far, if any.

    The first resolved pass runs before VllmConfig fills in the default
    capture sizes and sees only configured ones; the pass after the sizer
    sees the final size.
    """
    compilation = vllm_config.compilation_config
    if compilation.max_cudagraph_capture_size is not None:
        return compilation.max_cudagraph_capture_size
    sizes = compilation.cudagraph_capture_sizes
    return max(sizes) if sizes else None


def _graph_reserve_tier(
    tiers: tuple[tuple[int | None, int], ...], max_capture_size: int | None
) -> int:
    """The reserve of the first tier that covers the size; else the last."""
    for bound, reserve in tiers[:-1]:
        if (
            max_capture_size is not None
            and bound is not None
            and max_capture_size <= bound
        ):
            return reserve
    return tiers[-1][1]
