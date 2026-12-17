# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""REVOLTA_RESEARCH_PREFIX_HASH_RUST: the vllm._prefix_hash block hasher must
return exactly the Python hashes, and fall back to Python where it cannot."""

import random
import sys
from types import SimpleNamespace

import pytest
import torch

import vllm.v1.core.kv_cache_utils as kv_cache_utils
from vllm.lora.request import LoRARequest
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256, sha256_cbor
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test


def _has_extension() -> bool:
    try:
        from vllm import _prefix_hash  # noqa: F401
    except ImportError:
        return False
    return True


needs_extension = pytest.mark.skipif(
    not _has_extension(), reason="vllm._prefix_hash is not built"
)


@pytest.fixture
def rust_on(monkeypatch):
    monkeypatch.setenv("REVOLTA_RESEARCH_PREFIX_HASH_RUST", "1")


@pytest.fixture(autouse=True)
def _reload_extension():
    # The import and self-check are cached per process.
    kv_cache_utils._load_native_prefix_hash.cache_clear()
    yield
    kv_cache_utils._load_native_prefix_hash.cache_clear()


def _python_hasher(block_size):
    # The switch is read when the hasher is created.
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("REVOLTA_RESEARCH_PREFIX_HASH_RUST", raising=False)
        hasher = get_request_block_hasher(block_size, sha256)
    assert hasher.__name__ == "request_block_hasher"
    return hasher


def _request(prompt, hasher, **kwargs) -> Request:
    params = SamplingParams(max_tokens=17)
    params.update_from_generation_config({}, eos_token_id=100)
    return Request(
        request_id="r",
        prompt_token_ids=None if prompt is None else list(prompt),
        sampling_params=params,
        pooling_params=None,
        block_hasher=hasher,
        **kwargs,
    )


def _from_scratch(token_ids, block_size, **kwargs) -> list[bytes]:
    return _request(token_ids, _python_hasher(block_size), **kwargs).block_hashes


@needs_extension
@pytest.mark.parametrize("seed_env", [None, "0", "235711"])
@pytest.mark.parametrize("block_size", [1, 2, 3, 4, 8, 12, 16, 1088])
def test_native_matches_python_prompt_and_appends(
    monkeypatch, rust_on, seed_env, block_size
):
    if seed_env is None:
        monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    else:
        monkeypatch.setenv("PYTHONHASHSEED", seed_env)
    init_none_hash(sha256)
    hasher = get_request_block_hasher(block_size, sha256)
    assert hasher.__name__ == "native_request_block_hasher"

    rng = random.Random(block_size)
    prompt = [rng.randrange(0, 1 << 31) for _ in range(5 * block_size + 3)]
    prompt[:4] = [0, 255, 65535, 151645]
    request = _request(prompt, hasher)
    assert request.block_hashes == _from_scratch(prompt, block_size)

    # MTP-like appends of 1-6 accepted tokens, one-by-one or as lists.
    for step in range(200):
        n = rng.randint(1, 6)
        new = [rng.randrange(0, 200000) for _ in range(n)]
        if n == 1 and step % 2:
            request.append_output_token_ids(new[0])
        else:
            request.append_output_token_ids(new)
    assert request.block_hashes == _from_scratch(request.all_token_ids, block_size)


@needs_extension
@pytest.mark.parametrize("block_size", [4, 12])
def test_native_long_prompt_crosses_segments(rust_on, block_size):
    init_none_hash(sha256)
    rng = random.Random(7)
    prompt = [rng.randrange(0, 1 << 20) for _ in range(3 * 16384 + 2 * block_size)]
    request = _request(prompt, get_request_block_hasher(block_size, sha256))
    assert len(request.block_hashes) == len(prompt) // block_size
    assert request.block_hashes == _from_scratch(prompt, block_size)


@needs_extension
@pytest.mark.parametrize(
    "tokens",
    [
        [True, 1, 2, 3],
        [1, 2, 3, 1 << 31],
        [1, 2, 3, -(1 << 31) - 1],
        [1, 2, 3, -1],
    ],
)
def test_native_unsupported_tokens_match_python(rust_on, tokens):
    init_none_hash(sha256)
    prompt = list(range(8)) + tokens
    request = _request(prompt, get_request_block_hasher(4, sha256))
    assert request.block_hashes == _from_scratch(prompt, 4)
    # Unsupported tokens appended later also fall back.
    request.append_output_token_ids([1 << 40, 5, 6, 7])
    assert request.block_hashes == _from_scratch(request.all_token_ids, 4)


@needs_extension
def test_native_extra_keys_use_python(rust_on):
    init_none_hash(sha256)
    hasher = get_request_block_hasher(4, sha256)
    text = list(range(40))
    cases = [
        (text, {"cache_salt": "salt"}),
        (text, {"lora_request": LoRARequest("adapter", 1, "/adapter")}),
        # Embeds-only prompts hash placeholder ids [0] * n plus embeds keys.
        (None, {"prompt_embeds": torch.zeros(40, 8)}),
        (
            text,
            {
                "mm_features": [
                    MultiModalFeatureSpec(
                        data=MultiModalKwargsItem.dummy(),
                        mm_position=PlaceholderRange(offset=5, length=6),
                        identifier="img",
                        modality="image",
                    )
                ]
            },
        ),
    ]
    for prompt, kwargs in cases:
        native = _request(prompt, hasher, **kwargs)
        assert native.block_hashes == _from_scratch(prompt, 4, **kwargs), kwargs
        # The extra keys took effect, so this was not the plain-text path.
        plain = _from_scratch(native.all_token_ids[:40], 4)
        assert native.block_hashes != plain, kwargs


@needs_extension
def test_native_resumes_after_truncation(rust_on):
    """Streaming input and preemption truncate tokens and block hashes; the
    next call chains from the remaining last hash."""
    init_none_hash(sha256)
    request = _request(list(range(30)), get_request_block_hasher(4, sha256))
    del request._all_token_ids[13:]
    del request.block_hashes[3:]
    request.append_output_token_ids(list(range(500, 520)))
    assert request.block_hashes == _from_scratch(request.all_token_ids, 4)


@needs_extension
def test_native_binding_contract():
    from vllm import _prefix_hash

    parent = bytes(range(32))
    assert _prefix_hash.hash_blocks(parent, [1, 2, 3], 0, 0, 3) == []
    # The largest supported frame stays byte-identical. Larger blocks
    # or non-SHA256 parents explicitly request the Python path.
    n = (65536 - 43) // 5
    ids = [70000] * (n + 1)
    assert _prefix_hash.hash_blocks(parent, ids, 0, n, n) == [
        sha256((parent, tuple(ids[:n]), None))
    ]
    assert _prefix_hash.hash_blocks(parent, ids, 0, n + 1, n + 1) is None
    assert _prefix_hash.hash_blocks(b"ab", ids, 0, n, n) is None
    for args in [
        (b"", [1, 2], 0, 2, 2),  # empty parent
        (parent, [1, 2, 3], 0, 2, 4),  # partial block
        (parent, [1, 2], 0, 4, 2),  # past the end
        (parent, [1, 2], 0, 2, 0),  # zero block size
    ]:
        with pytest.raises(ValueError):
            _prefix_hash.hash_blocks(*args)


def test_switch_off_keeps_python(monkeypatch):
    monkeypatch.delenv("REVOLTA_RESEARCH_PREFIX_HASH_RUST", raising=False)
    assert get_request_block_hasher(4, sha256).__name__ == "request_block_hasher"


def test_other_algorithm_keeps_python(rust_on):
    hasher = get_request_block_hasher(4, sha256_cbor)
    assert hasher.__name__ == "request_block_hasher"


def test_missing_extension_keeps_python(monkeypatch, rust_on):
    # A None entry makes `from vllm import _prefix_hash` raise ImportError.
    monkeypatch.setitem(sys.modules, "vllm._prefix_hash", None)
    import vllm

    monkeypatch.delattr(vllm, "_prefix_hash", raising=False)
    init_none_hash(sha256)
    hasher = get_request_block_hasher(4, sha256)
    assert hasher.__name__ == "request_block_hasher"
    prompt = list(range(10))
    assert _request(prompt, hasher).block_hashes == _from_scratch(prompt, 4)


def test_failed_self_check_keeps_python(monkeypatch, rust_on):
    fake = SimpleNamespace()
    fake.hash_blocks = lambda parent, ids, start, end, bs: [b"\0" * 32] * (
        (end - start) // bs
    )
    monkeypatch.setitem(sys.modules, "vllm._prefix_hash", fake)
    import vllm

    monkeypatch.setattr(vllm, "_prefix_hash", fake, raising=False)
    assert kv_cache_utils._native_prefix_hash_mismatch(fake.hash_blocks)
    assert get_request_block_hasher(4, sha256).__name__ == "request_block_hasher"
