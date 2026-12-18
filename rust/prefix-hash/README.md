# vllm._prefix_hash

Optional PyO3 extension that computes prefix-cache block hashes of plain-text
requests with the `sha256` algorithm (pickle protocol 5), byte-identical to
`vllm.v1.core.kv_cache_utils.hash_block_tokens`. It is used only when
`REVOLTA_RESEARCH_PREFIX_HASH_RUST=1`; see
[Prefix-cache hashing in Rust](../../docs/configuration.md#prefix-cache-hashing-in-rust-research).

- The Python `Request` keeps owning `block_hashes`. Each call passes the
  parent hash (the last block hash or `NONE_HASH`) and the token list with the
  range of new full blocks; no request state lives in Rust.
- The token list is copied in segments of about 16K tokens while holding the
  GIL. Segments of at least 1,024 tokens are hashed with the GIL released.
- Tokens that are not exact `int`s in the `i32` range make the call return
  `None`, and Python hashes the request instead. Requests with extra keys
  (multimodal, LoRA, cache salt, prompt embeds) and other algorithms never
  reach the extension.

## Source and license

The integer encoding and prompt test vectors in `src/hash.rs` are adapted
from [vLLM PR #66862](https://github.com/vllm-project/vllm/pull/66862) at
commit `74edd7fede3bdbc0570411567a6f848e2c9f3fc1`. The binding encodes only
plain keys that fit in one protocol-5 frame. Larger blocks use Python.
All files are Apache-2.0, copyright contributors to the vLLM project.

The crate is not a member of the `rust/` workspace: it has its own
`Cargo.lock` with only `pyo3` and `sha2`, so it does not change the `vllm-rs` dependency graph.

## Build

```bash
# Release build into vllm/_prefix_hash.abi3.so (toolchain from rust-toolchain.toml).
bash rust/prefix-hash/build.sh

# Offline, from crates already in ~/.cargo/registry:
CARGO_NET_OFFLINE=true bash rust/prefix-hash/build.sh

# Prefetch the locked crates once while online (for a later offline build):
cargo fetch --locked --manifest-path rust/prefix-hash/Cargo.toml

# Pure-Rust tests (no Python library needed):
cargo test --locked --manifest-path rust/prefix-hash/Cargo.toml --no-default-features
```

Packaging:

- **Docker:** the `rust-build` stage runs `build.sh` after `vllm-rs` and the
  wheel stage copies `_prefix_hash.abi3.so` into `vllm/`. `setup.py` ships an
  in-tree `vllm/_prefix_hash.abi3.so` as package data.
- **Source build without the in-tree file:** `setup.py` adds an optional
  setuptools-rust `RustExtension`; a missing Rust toolchain only skips it.
  When `vllm/vllm-rs` is precompiled, setuptools-rust skips all Rust targets,
  so run `build.sh` first to include the extension.

The module is abi3 (CPython 3.10+), so it needs no Python at build time
(`PYO3_NO_PYTHON=1` when no interpreter is found).
