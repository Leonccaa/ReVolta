#!/bin/bash
# Build the `vllm._prefix_hash` extension and install it into the vllm package.
# Usage: rust/prefix-hash/build.sh [--debug]
#
# PREFIX_HASH_TARGET_PATH  destination (default: vllm/_prefix_hash.abi3.so)
# CARGO_TARGET_DIR         cargo target directory (default: rust/prefix-hash/target)
# Set CARGO_NET_OFFLINE=true to build from the local cargo registry only.

set -euo pipefail

CRATE_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$CRATE_DIR/../.." && pwd)"
TARGET_PATH="${PREFIX_HASH_TARGET_PATH:-$REPO_ROOT/vllm/_prefix_hash.abi3.so}"
TARGET_DIR="${CARGO_TARGET_DIR:-$CRATE_DIR/target}"

if [[ "${1:-}" == "--debug" ]]; then
    PROFILE_ARGS=()
    PROFILE_DIR="debug"
else
    PROFILE_ARGS=(--release)
    PROFILE_DIR="release"
fi

# The abi3 build needs no Python library; without an interpreter, tell PyO3
# to use its abi3 defaults instead of probing one.
if ! command -v "${PYO3_PYTHON:-python3}" &>/dev/null; then
    export PYO3_NO_PYTHON=1
fi

cargo build "${PROFILE_ARGS[@]}" \
    --locked \
    --manifest-path "$CRATE_DIR/Cargo.toml" \
    --target-dir "$TARGET_DIR"

mkdir -p "$(dirname "$TARGET_PATH")"
cp "$TARGET_DIR/$PROFILE_DIR/lib_prefix_hash.so" "$TARGET_PATH"
echo "Installed vllm._prefix_hash to $TARGET_PATH"
