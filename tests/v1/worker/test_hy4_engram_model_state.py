# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hy4 Flash Engram lookback tokens on Model Runner V2 (CPU)."""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.hy_v4_flash.nvidia.model_state import HYV4FlashModelState

pytestmark = pytest.mark.skip_global_cleanup


def make_state(max_num_reqs: int = 4) -> HYV4FlashModelState:
    state = object.__new__(HYV4FlashModelState)
    state.rope_state = None
    state.supports_mm_inputs = False
    state.lookback_len = 2
    state.pad_token_id = 99
    state.lookback_token_ids = torch.full((max_num_reqs, 2), 99, dtype=torch.int32)
    state.lookback_offsets = torch.arange(-2, 0, dtype=torch.int64)
    return state


def make_inputs(computed: list[int], idx_mapping: list[int], num_reqs_padded: int):
    tokens = torch.tensor([[7, 8, 9, 10, 11, 12]] * 4, dtype=torch.int32)
    req_states = SimpleNamespace(
        all_token_ids=SimpleNamespace(gpu=tokens),
        num_computed_tokens=SimpleNamespace(
            gpu=torch.tensor(computed, dtype=torch.int32)
        ),
    )
    batch = SimpleNamespace(
        num_reqs=len(idx_mapping),
        num_reqs_after_padding=num_reqs_padded,
        idx_mapping=torch.tensor(idx_mapping, dtype=torch.int32),
    )
    return batch, req_states


def test_lookback_uses_committed_cursor_like_v1() -> None:
    # Same cursors as the V1 test: first chunk, next chunk, cached prefix and
    # resumed request each read that request's committed tokens.
    state = make_state()
    batch, req_states = make_inputs([0, 1, 3, 5], [0, 1, 2, 3], 4)
    out = state.prepare_inputs(batch, req_states)["lookback_token_ids"]
    torch.testing.assert_close(
        out,
        torch.tensor([[99, 99], [99, 7], [8, 9], [10, 11]], dtype=torch.int32),
        rtol=0,
        atol=0,
    )
    assert out.data_ptr() == state.lookback_token_ids.data_ptr()


def test_batch_order_follows_idx_mapping_and_padding_uses_pad() -> None:
    state = make_state()
    batch, req_states = make_inputs([0, 1, 3, 5], [3, 1], 4)
    out = state.prepare_inputs(batch, req_states)["lookback_token_ids"]
    torch.testing.assert_close(
        out,
        torch.tensor([[10, 11], [99, 7], [99, 99], [99, 99]], dtype=torch.int32),
        rtol=0,
        atol=0,
    )


def test_dummy_inputs_reuse_buffer_with_pad() -> None:
    state = make_state()
    state.lookback_token_ids.fill_(5)
    out = state.prepare_dummy_inputs(3, 3)["lookback_token_ids"]
    torch.testing.assert_close(out, torch.full((3, 2), 99, dtype=torch.int32))
    assert out.data_ptr() == state.lookback_token_ids.data_ptr()


def test_no_engram_layers_adds_nothing() -> None:
    state = make_state()
    state.lookback_len = 0
    batch, req_states = make_inputs([0], [0], 1)
    assert "lookback_token_ids" not in state.prepare_inputs(batch, req_states)
    assert "lookback_token_ids" not in state.prepare_dummy_inputs(1, 1)


def test_mrope_keeps_runner_logical_positions() -> None:
    state = make_state()
    batch, req_states = make_inputs([0, 3, 0, 0], [1], 1)
    batch.positions = torch.arange(3, 7)
    batch.query_start_loc = torch.tensor([0, 4])
    batch.num_tokens_after_padding = 4
    req_states.prefill_len = SimpleNamespace(gpu=torch.tensor([0, 7, 0, 0]))
    axes = torch.tensor([[3, 3, 3, 5], [3, 3, 4, 5], [3, 4, 3, 5]])
    state.rope_state = SimpleNamespace(
        prepare_positions=lambda *args: None, get_positions=lambda n: axes[:, :n]
    )
    prepared = state.prepare_inputs(batch, req_states)
    assert prepared["positions"] is batch.positions
    assert torch.equal(prepared["rope_positions"], axes)
    assert prepared["lookback_token_ids"].tolist() == [[8, 9]]
    dummy = state.prepare_dummy_inputs(1, 4)
    assert "positions" not in dummy  # The graph uses the runner's 1D buffer.
    assert torch.equal(dummy["rope_positions"], axes)


@pytest.mark.parametrize("quantized", [False, True])
def test_hy4_flash_defaults_to_model_runner_v2(quantized: bool) -> None:
    from vllm.config.vllm import VllmConfig

    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            runner_type="generate",
            architectures=["HYV4FlashForCausalLM"],
            is_moe=True,
            is_quantized=quantized,
        )
    )
    assert VllmConfig._is_default_v2_model_runner_model(cfg)  # type: ignore[arg-type]


def _runner_config(monkeypatch, env: bool | None, unsupported: list[str]):
    from vllm.config import vllm as vllm_config_mod
    from vllm.config.vllm import VllmConfig

    monkeypatch.setattr(vllm_config_mod.envs, "VLLM_USE_V2_MODEL_RUNNER", env)
    monkeypatch.setattr(vllm_config_mod, "HAS_TRITON", True)
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            runner_type="generate",
            architectures=["HYV4FlashForCausalLM"],
            is_moe=True,
            is_quantized=True,
        ),
        speculative_config=None,
        _is_default_v2_model_runner_model=lambda: True,
        _get_v2_model_runner_unsupported_features=lambda: unsupported,
    )
    return VllmConfig.use_v2_model_runner.fget(cfg)  # type: ignore[attr-defined]


def test_hy4_flash_rejects_model_runner_v1(monkeypatch) -> None:
    with pytest.raises(ValueError, match="Hy4 Flash requires Model Runner V2"):
        _runner_config(monkeypatch, False, [])
    assert _runner_config(monkeypatch, True, []) is True
    assert _runner_config(monkeypatch, None, []) is True


def test_hy4_flash_does_not_fall_back_to_v1(monkeypatch) -> None:
    with pytest.raises(ValueError, match="does not yet support: prompt embeds"):
        _runner_config(monkeypatch, None, ["prompt embeds"])
