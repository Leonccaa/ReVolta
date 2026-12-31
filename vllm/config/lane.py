# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any, Literal

from pydantic import Field

from vllm.config.utils import config
from vllm.v1.lane.jobs import MIN_LANE_CHUNK_TOKENS

# Used where neither the user nor the model profile sets a value.
_BUILTIN_DEFAULTS = {
    "enabled": False,
    "min_prompt_tokens": 4096,
    # With the lane on, the main path's largest step.
    "main_step_tokens": 4096,
    "sm_tiers": [48],
    "chunk_tokens": 2048,
    # None: max_num_batched_tokens.
    "chunk_tokens_full": None,
    # None: estimated from the lane's start-up activation peak.
    "post_kv_reserve_mib": None,
    "hang_timeout_s": 120.0,
    # None: 0 with comm_backend "peer_copy", 2 with "nccl".
    "main_reserved_sms": None,
    "main_coresident_sms": 0,
    # The lane thread and the main thread share the GIL. With Python's 5 ms
    # the peer-copy lane's collectives waited about 2 ms per round and the
    # main path's steps grew from 59 to 86 ms; 1e-4 brought both back (V100
    # NVLink, Qwen4 FP8 TP4), and the NCCL mode's main path did not slow
    # down with it.
    "gil_switch_interval_s": 1e-4,
    # None: max_num_seqs (no limit of the lane's own).
    "max_jobs": None,
    "multimodal": False,
    "multimodal_max_jobs": 1,
    "cuda_graphs": False,
    "graph_sm_tiers": [],
    "peer_copy_staging_mib": 64,
    "twin_pipeline": False,
    "compact_buffers": False,
    # None: half the text-only start-up activation peak per SM tier.
    "twin_reserve_mib": None,
    # The main path's (vllm.v1.worker.gpu.model_runner.HC_SP_MIN_TOKENS).
    "hc_sp_min_tokens": 4096,
}


@config
class PrefillLaneConfig:
    """Configuration for the same-GPU prefill lane.

    The scheduler hands the prefill of a long prompt to a second model runner
    on a side thread of the same worker. It shares the model, the drafter and
    the KV cache with the main runner. Before each chunk the lane picks an SM
    tier from the main path's load: all SMs but a few while the main path is
    idle, a smaller subset while it runs requests, so the decodes keep their
    full-GPU steps.
    """

    enabled: bool | None = None
    """Hand long prompts to the prefill lane. None takes the model profile's
    value (on for Qwen4-35B-A3B and Qwen3.8 Flash-Next), else off. On by the
    profile's value, the lane turns itself off at start-up where it cannot
    run (see the start-up log line ``Prefill lane disabled:``) or where the
    KV cache would not hold one ``max_model_len`` request with it, and the
    server runs without it. ``{"enabled": true}`` makes start-up fail there
    instead. ``{"enabled": false}`` turns it off. A lane job that fails while
    serving stops the engine either way."""

    enabled_by_default: bool = False
    """Set by ``resolve``: ``enabled`` was unset and took the model profile's
    (or the built-in) value. Not an option."""

    _profile_values: dict[str, Any] = Field(
        default_factory=dict, init=False, repr=False
    )
    """Values ``resolve`` filled in. ``VllmConfig.__post_init__`` runs again
    after the engine handshake; a field still holding its filled value is the
    profile's there, not the user's (as for KernelConfig)."""

    _scheduled_tokens_from_lane: bool = Field(default=False, init=False, repr=False)
    """Set by ``VllmConfig``: max_num_scheduled_tokens was derived from
    ``main_step_tokens``, so a lane turned off before the main path's
    buffers exist gives it back (``VllmConfig.drop_prefill_lane_step``)."""

    multimodal: bool | None = None
    """For debugging, not kept long term: ``{"multimodal": false}`` keeps
    prompts with images or video on the main path while the lane still takes
    long text. None takes the model profile's value (on for Qwen4-35B-A3B and
    Qwen3.8 Flash-Next), else off. The behaviour is
    in docs/prefill-lane.md, "Images and video"."""

    multimodal_max_jobs: int | None = Field(default=None, ge=1)
    """With ``multimodal``: lane jobs with images or video to encode in flight
    at the same time (within ``max_jobs``); more wait for the lane. The lane's
    memory profile holds the encoder outputs of each, so a larger value
    leaves less memory for the KV cache. None takes the model profile's
    value, else 1."""

    min_prompt_tokens: int | None = Field(default=None, ge=MIN_LANE_CHUNK_TOKENS)
    """Smallest number of prompt tokens left to compute, after the prefix
    cache hit, for which a request takes the lane. None takes the model
    profile's value, else 4096."""

    host_hot_wait_steps: int = Field(default=32, ge=0)
    """Maximum times a request can be deferred for lack of hot slots while
    the lane is idle and the main path is busy. At the next admission check
    it takes the main path if slots are still short. Zero skips this wait."""

    host_hot_lane_share: float = Field(default=1.0, ge=0, le=1)
    """With Active Host KV in the shared hot-pool mode (``host_hot_mode``
    "shared"), the most of the shared hot region (the IDs donated to the main
    path and the ones lent to the lane) all running lane jobs hold together.
    Each job borrows its slots as its own partition: its whole history's
    while other jobs hold slots (else it waits for the lane), at least one
    row's working set when it runs alone; groups in another job's or the
    main path's slots are still read, by copy. 1 (the default): no limit of
    its own; the hot region's floor already keeps every admitted request's
    decode working set for the main path. Lower it to leave the main path
    more cache. Without the shared mode it has no effect."""

    main_step_tokens: int | None = Field(default=None, ge=1)
    """With the lane on, the largest step of the main path, in tokens: the
    scheduler issues at most this many per step (``max_num_scheduled_tokens``,
    less the draft slots a speculative method may add), and the main path's
    memory profile runs a forward of this size, so the KV cache sets aside
    the main path's activations for it rather than for
    ``max_num_batched_tokens``. Long prompts take the lane, whose chunks have
    their own limits (``chunk_tokens``, ``chunk_tokens_full``); the main path
    keeps decodes, prompts under ``min_prompt_tokens`` and the requests that
    stay off the lane (multimodal, prompt logprobs, a full lane), which it
    prefills in steps of this size. At or above ``max_num_batched_tokens``
    a profile default has no effect, and a value the user sets fails at
    start-up; with ``max_num_scheduled_tokens`` given it has no effect. It
    applies whenever the lane is enabled in the configuration; when the lane
    turns itself off at start-up the main path keeps the cap, as its memory
    was profiled for it. None takes the model
    profile's value, else 4096."""

    sm_tiers: list[int] | None = None
    """SM counts of the restricted tiers, used while the main path runs
    requests; each is rounded to the device's partition granularity. With n
    requests on the main path the lane uses the n-th largest tier (the
    smallest once n exceeds the number of tiers). The full tier, used while
    the main path is idle, always exists (see ``main_reserved_sms``); no
    restricted tier may be larger. None takes the model profile's value,
    else ``[48]``."""

    chunk_tokens: int | None = Field(default=None, ge=MIN_LANE_CHUNK_TOKENS)
    """Largest number of tokens the lane runs in one forward on a restricted
    tier. None takes the model profile's value, else 2048."""

    chunk_tokens_full: int | None = Field(default=None, ge=MIN_LANE_CHUNK_TOKENS)
    """Largest number of tokens the lane runs in one forward on the full
    tier (at least ``chunk_tokens``); lane memory is reserved for it. None
    takes the model profile's value, else max_num_batched_tokens."""

    main_reserved_sms: int | None = Field(default=None, ge=0)
    """SMs the lane leaves to the main path on every tier, the full tier
    included: the full tier is a partition of the other SMs, rounded down to
    the device's granularity, and no restricted tier may be larger. The
    lane's kernels never run there, so a main-path collective keeps SMs to
    progress on even while lane collectives on another communicator occupy
    every SM open to them. A main-path kernel whose blocks wait on each other
    needs room there for the blocks that must run at once, so a profile may
    raise this per interconnect. 0 runs the full tier as a plain stream on
    the whole GPU. None takes the model profile's value, else 0 with
    ``comm_backend="peer_copy"`` (no lane kernel waits for another GPU, so
    the main path's collectives always get SMs back) and 2 with ``nccl``."""

    main_coresident_sms: int | None = Field(default=None, ge=0)
    """Most SMs one main-path kernel needs at once: a cooperative launch, or
    CTAs that wait for each other. The lane's NCCL kernels wait for the other
    ranks while they hold SMs (one CTA per SM on V100), so each lane
    communicator is capped (ncclConfig_t maxCTAs) at half of the SMs left
    over, rounded down to a power of two: two lane kernels at once still leave
    the main path that kernel's SMs. None takes the model profile's value,
    else 0."""

    comm_timing: bool = False
    """Debug: time the lane's collective calls (wall time inside them and the
    CPU time between consecutive ones) and add the totals to each lane job's
    log line. Two clock reads per collective."""

    twin_pipeline: bool | None = None
    """A second lane runner, on a second lane thread with a scope of its own,
    overlaps the forwards of a text-only lane job: one queues compute while
    the other's TP collective runs on a stream of its own, in the same order
    on every rank (vllm.v1.lane.pipeline). The forwards are split as the
    lane runner alone splits them and run in segments of up to 4 on one
    tier; the lane takes turns between jobs after each segment. Before each
    later forward of a segment the ranks agree on the main path's load; when
    it gives another tier, the segment stops there and the next one starts
    on that tier. A job of one forward runs it on the lane runner alone. A
    configuration it does not support is logged at start-up and turns it
    off.

    A forward must not reach a layer before the forward ahead of it has
    passed it: the QSA, gated delta net and PLE layers hold it back there
    (vllm.v1.lane.pipeline.enter_layer). A model with other attention or
    recurrent layers (such as Qwen3NextAttention) needs the hook added first.

    The pipelining runs on whichever tier the main path's load gives: on the
    full tier with no request on the main path, on a restricted tier (which
    leaves the main path its SMs) with some.

    The second runner has its own copy of the lane buffers that are live
    across a collective (counted by memory profiling), and two forwards in
    flight peak above one: see ``twin_reserve_mib``. The collectives write
    into outputs allocated on the compute stream, so the comm stream keeps
    no pool of its own. None: the model profile's value, else off."""

    twin_reserve_mib: int | None = Field(default=None, ge=0)
    """With ``twin_pipeline``: GPU memory set aside before the KV cache is
    sized for the second forward in flight of a pipelined segment, on top of
    ``post_kv_reserve_mib`` (taken from the KV cache). None takes the model
    profile's value, else half the text-only start-up activation peak per SM
    tier (each tier's stream keeps its own pool)."""

    hc_sp_min_tokens: int | None = Field(default=None, ge=MIN_LANE_CHUNK_TOKENS)
    """Fewest tokens a lane chunk runs the HC sequence-parallel view with,
    where the lane runs without CUDA graphs (smaller chunks run the plain
    model); with ``cuda_graphs`` the full tier runs every chunk in the view.
    Only for models with that view (``enable_hc_sp``). None takes the model
    profile's value, else 4096 (HC_SP_MIN_TOKENS)."""

    cuda_graphs: bool | None = None
    """Capture the full-GPU tier's chunks as CUDA graphs, one per stretch between
    two collectives (the collectives stay eager, so the lane still waits for its
    peers on the CPU): the CPU then launches one graph per stretch instead of every
    kernel. Costs graph memory, taken from the KV cache (0.66 GiB per GPU for
    Qwen4-35B FP8 TP4 with 8192-token chunks), and takes effect only with the
    peer-copy communicator, TP4, the lane's sequence-parallel view and a model with
    state blocks; elsewhere the lane runs eager and logs why. None takes the model
    profile's value, else off: Qwen4-35B turns it on where every pair of TP GPUs
    has NVLink. On two machines with four NVLink V100s (Qwen4-35B FP8 TP4) an idle
    64K prompt's first token came 0.63-0.77 s (8.5-9.5%) sooner, with mixed load
    the same; on four PCIe V100s, where the lane waits on the GPU rather than on
    kernel launches, 0.09 s (1%)."""

    graph_sm_tiers: list[int] | None = None
    """Restricted SM counts to capture when cuda_graphs is enabled. Matches
    the actual SM counts after partition rounding. Each selected tier captures
    the full tier's sequence-parallel sizes that fit its chunk limit. Serial
    tiers share physical scratch pages. None takes the model profile's value,
    else an empty list (full tier only). Experimental, requires the native
    PyTorch CUDA allocator and CUDA virtual memory."""

    max_jobs: int | None = Field(default=None, ge=1)
    """Lane jobs in flight at the same time; the lane takes turns between
    them one forward at a time, so a short prompt does not wait for a long one
    to finish. A long prompt that comes while the lane holds max_jobs waits
    for the lane instead of falling back to the main path (1: one long
    prompt at a time); later requests are still admitted meanwhile. Each job
    holds one of the scheduler's request slots, so max_num_seqs bounds them
    anyway; None (the default) leaves that as the only bound. More jobs take
    turns, so each long prompt's first token comes later; with Active Host
    KV each running job also borrows hot slots from the main path's hot
    pool."""

    hang_timeout_s: float | None = Field(default=None, ge=0)
    """Debug check, on by default in release candidates: a lane chunk still
    running after this many seconds is taken as a hang (a chunk normally
    takes seconds), and the worker logs where the lane stood and every
    thread's stack, then exits with an error instead of waiting for the
    engine's RPC timeout. The lane's collectives run beside the main path's
    on their own communicators without a cross-rank order, which NCCL does not
    guarantee to make progress; this measures how often that happens. None
    takes the model profile's value, else 120; 0 turns the check off."""

    comm_backend: Literal["nccl", "peer_copy"] = "peer_copy"
    """How the lane's cross-GPU collectives run. ``peer_copy`` copies through
    buffers the ranks share and synchronises the ranks on the CPU, so no lane
    kernel waits for another GPU and the lane cannot block the main path's
    collectives. ``nccl`` uses NCCL communicators of the lane's own; their
    kernels wait for the other ranks on the GPU and can deadlock with the
    main path's (seen on NVLink and PCIe V100s), so it is for comparison
    only. A lane collective that waits more than half of ``hang_timeout_s``
    for its peers within one round (at most 60 s; 60 s with the hang check
    off) fails the lane job on every rank, which stops the engine. Only
    ``peer_copy``'s abort makes every rank fail a lane job together after a
    failure on one rank: NCCL ignores it, so in the ``nccl`` mode the other
    ranks may wait in a collective that rank never joins until the engine
    shuts them down.
    ``peer_copy`` needs peer access between the TP GPUs, unless
    ``peer_copy_staging`` is ``host`` (experimental). With the PLE CPU
    offload worker (``VLLM_PLE_CPU_OFFLOAD=1``, the table in the worker's
    memory or on disk, or the PLE disk cascade) the lane is experimental: it
    waits on the CPU for the worker's results before it queues each chunk, so
    the main path is not held back by that wait."""

    peer_copy_one_step_kib: int | None = Field(default=None, ge=0)
    """With ``comm_backend="peer_copy"``: all-reduces up to this size take one
    step (each GPU pulls every peer's whole payload and adds locally: half the
    rounds, more bytes moved). None keeps the backend's default."""

    peer_copy_pairwise_min_kib: int | None = Field(default=None, ge=0)
    """With ``comm_backend="peer_copy"``: all-reduces, all-gathers and
    reduce-scatters of at least this size exchange in pairs (with four ranks
    0-1 and 2-3, then 0-2 and 1-3), so each GPU talks to one peer at a time;
    the bytes moved are the same as the default exchange with every peer at
    once. Only the rounds differ: a step in pairs takes log2(ranks) rounds
    where the default takes one, and the payload splits into pieces of other
    sizes, so the count depends on the collective and the size (with two ranks
    it is never higher). With a rank count that is not a power of two it has
    no effect. Pays off where pulling from several peers together shares a
    link's bandwidth: on four PCIe V100s it halved 8-64 MiB collectives. None:
    when the lane starts, 1024 if the main path's custom all-reduce runs in
    its PCIe P2P mode (the mode in effect, also when VLLM_SM70_INTERCONNECT
    forces it), else off (NVLink gives every pair its own link; the extra
    rounds would only add waits). 0 turns it off."""

    peer_copy_concurrent_min_kib: int | None = Field(default=None, ge=0)
    """With ``comm_backend="peer_copy"``: from this many KiB per peer on, each
    GPU reads its peers at the same time, one copy stream each, instead of one
    after another. Where every pair of GPUs has its own link (NVLink) that
    uses several links at once; on PCIe the reads share one link and gain
    nothing. Only chunks on the full SM tier (the main path idle) do it: with
    the main path busy it gained nothing and the main path's first tokens came
    later. Exchanges in pairs (``peer_copy_pairwise_min_kib``) read one peer
    per round and are not affected. None: when the lane starts, 2048 if the
    main path's custom all-reduce runs in its NVLink mode (the mode in effect,
    also when VLLM_SM70_INTERCONNECT forces it); with custom all-reduce off,
    2048 where every pair of TP GPUs has NVLink; else off. 0 turns it off."""

    gil_switch_interval_s: float | None = Field(default=None, gt=0)
    """Python thread switch interval (``sys.setswitchinterval``) the worker
    sets when the lane starts, and restores when the lane shuts down (also
    when it is given up during start-up). The lane thread and the main thread
    share the GIL, and each waits up to this long to get it back; with
    Python's 5 ms a lane collective that hands the GIL over several times can
    wait milliseconds. None takes the model profile's value if it sets one,
    else 1e-4 s."""

    peer_copy_staging_mib: int | None = Field(default=None, ge=1)
    """With ``comm_backend="peer_copy"``: the size of one staging slot. Each
    GPU holds two slots for each lane communicator (TP, and DCP when DCP > 1),
    allocated when the lane starts and kept until the worker exits. When the
    lane is turned off before the KV cache is allocated (the KV cache would
    not hold a max_model_len request with it, or a fixed KV cache size leaves
    it too little), they are freed with the lane; when it turns itself off
    after the KV cache exists, they are kept. A larger payload is sent in
    several rounds: an all-reduce, a reduce-scatter or an all-to-all puts a
    rank's whole input in one slot, an all-gather the rank's own part (half
    the group's parts when exchanging in pairs). None takes the model
    profile's value (32 for Qwen4-35B-A3B), else 64."""

    peer_copy_staging: Literal["device", "host"] = "device"
    """With ``comm_backend="peer_copy"``: where the staging slots live.
    ``device``: in GPU memory, which needs peer access between the TP GPUs;
    without it the lane turns itself off. ``host`` (experimental): in host
    shared memory, which needs no peer access. It takes world x 2 slots of
    /dev/shm (256 MiB at TP2 with 64 MiB slots); containers may need
    ``--ipc=host`` or a larger ``--shm-size``."""

    post_kv_reserve_mib: int | None = Field(default=None, ge=0)
    """GPU memory set aside before the KV cache is sized, for what the lane
    needs only once the KV cache exists, beyond the activation peak memory
    profiling already counts: its attention metadata builders, block tables
    and buffers bound to the KV cache, and how much a full forward with
    attention peaks above the start-up forward. Every MiB here is taken from
    the KV cache (with host KV, from the GPU-resident history and hot pool).
    None takes the model profile's value, else three quarters of the start-up
    activation peak, at least 512 MiB. With a value (set here or by the
    profile) and no fixed kv_cache_memory_bytes, each restricted SM tier also
    runs once before memory profiling, and the attention's workspaces are
    created then, so this only covers what needs the KV cache. With a fixed
    kv_cache_memory_bytes the estimate stays the floor, even when this is set
    lower. With the lane's CUDA graphs, their pool and the driver's graph
    instances are estimated and set aside on top of this value. If the lane
    needs more at startup, it is disabled on every rank and the log gives
    the measured amount to set here."""

    mtp_tail: bool = False
    """Under decode pressure, let the lane finish one more full state block
    of a text prompt after keeping the MTP replay checkpoint. Requires
    synchronous scheduling, aligned state caching and Active Host KV.
    Off by default. A separate lane job can delay the prompt's first token."""

    compact_buffers: bool | None = None
    """Use a compact lane directory and share DCP and MTP scratch space.
    On by default for Flash-Next NVFP4 on four peer-connected PCIe V100s
    with staged Host KV, hot-slot lending, DCP2 all-to-all and eager twin
    execution. Use equal chunk limits on the two tiers (INT8: 3264, 4896,
    6528 or 8192; FP16: 4160 or 4992). The directory and scratch space
    have separate runtime checks. The post-KV reserve check counts the
    twin view with either layout. Restart to change the layout."""

    def given_limits(self) -> dict[str, int]:
        """The step and chunk limits set by the user."""
        from vllm.revolta_profile import _profile_filled

        names = ("main_step_tokens", "chunk_tokens", "chunk_tokens_full")
        return {
            n: v
            for n in names
            if (v := getattr(self, n)) is not None and not _profile_filled(self, n, v)
        }

    def set_default_chunk_limits(self, tokens: int) -> None:
        """Refine both tiers together, keeping any user-defined split."""
        if {"chunk_tokens", "chunk_tokens_full"}.intersection(self.given_limits()):
            return
        self.chunk_tokens = self.chunk_tokens_full = tokens
        # The engine handshake resolves the profile again.
        self._profile_values.update(chunk_tokens=tokens, chunk_tokens_full=tokens)

    def check_given_limits(
        self, given: dict[str, int], max_num_batched_tokens: int
    ) -> None:
        """The main path's step, the lane's chunks and the lane threshold are
        set independently. The one hard limit: a step or chunk set by the
        user cannot exceed max_num_batched_tokens, which sizes both runners'
        buffers; that fails here rather than being lowered. A model
        profile's default above it is lowered to it (the start-up log gives
        the values in use)."""
        for name, value in given.items():
            if value > max_num_batched_tokens:
                raise ValueError(
                    f"prefill_lane_config.{name}={value} is larger than "
                    f"max_num_batched_tokens={max_num_batched_tokens}, which "
                    "sizes the main path's and the lane's buffers: raise "
                    "max_num_batched_tokens or lower the value"
                )

    def threshold_for_main_step(self, max_num_seqs: int, draft_tokens: int) -> int:
        """The lane threshold for the main step: the prompt the main path
        reads in two steps beside a full batch of decodes (each with its
        draft tokens)."""
        assert self.main_step_tokens is not None  # resolved
        decode = max_num_seqs * (1 + draft_tokens)
        return max(MIN_LANE_CHUNK_TOKENS, 2 * (self.main_step_tokens - decode))

    def resolve(self, profile_defaults: dict[str, Any]) -> None:
        """Fill the unset fields from the model profile, then the built-in
        defaults. Explicit values are kept."""
        if self.enabled is None:
            self.enabled_by_default = True
        for name, default in _BUILTIN_DEFAULTS.items():
            if getattr(self, name) is None:
                setattr(self, name, profile_defaults.get(name, default))
                self._profile_values[name] = getattr(self, name)
        if self.main_reserved_sms is None:
            self.main_reserved_sms = 0 if self.comm_backend == "peer_copy" else 2
