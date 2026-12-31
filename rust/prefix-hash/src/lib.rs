// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! `vllm._prefix_hash`: native prefix-cache block hashes for plain-text
//! requests hashed with `sha256` (pickle protocol 5).
//!
//! The Python request keeps owning its `block_hashes`; each call only hashes
//! the new full blocks after them. Requests with extra keys (multimodal, LoRA,
//! cache salt, prompt embeds) and other algorithms stay on the Python hasher,
//! see `vllm/v1/core/kv_cache_utils.py`.

mod hash;

#[cfg(feature = "python")]
mod binding;
