// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Prefix-caching block hashes, bitwise identical to `vllm.utils.hashing` and
//! `vllm.v1.core.kv_cache_utils.hash_block_tokens`.
//!
//! Integer encoding and test vectors adapted from vLLM PR #66862.
//! Only one-frame keys of the form (32-byte parent, tuple[int, ...], None)
//! are handled here. Other keys use the original Python hasher.

use sha2::{Digest, Sha256};

type BlockHash = [u8; 32];

// CPython commits a frame at an opcode boundary once it reaches 64 KiB.
// Reserve 43 bytes for SHORT_BINBYTES + parent, MARK, tuple opcodes,
// MEMOIZE, NONE and STOP. An i32 token uses at most five bytes.
pub(crate) const MAX_BLOCK: usize = (64 * 1024 - 43) / 5;
const BININT: u8 = b'J';
const BININT1: u8 = b'K';
const BININT2: u8 = b'M';

/// The `BININT*` opcode of an `i32` and its length (2, 3 or 5 bytes).
///
/// Branch-free, since token ids of random widths would mispredict.
#[inline(always)]
fn binint(v: i32) -> ([u8; 5], usize) {
    let u = v as u32;
    // Negative values are written as 4-byte `BININT`s.
    let le_ff = usize::from(u <= 0xff);
    let le_ffff = usize::from(u <= 0xffff);
    let op = [BININT, BININT2, BININT1][le_ff + le_ffff];
    let b = u.to_le_bytes();
    ([op, b[0], b[1], b[2], b[3]], 5 - 2 * le_ffff - le_ff)
}

/// Pickle protocol 5, including the length of this particular frame.
fn encode_key(out: &mut Vec<u8>, parent: &BlockHash, block: &[i32]) {
    out.clear();
    out.extend_from_slice(&[0x80, 5, 0x95]); // PROTO 5, FRAME
    out.extend_from_slice(&[0; 8]);
    out.extend_from_slice(&[b'C', 32]); // SHORT_BINBYTES
    out.extend_from_slice(parent);
    out.push(0x94); // MEMOIZE
    if block.len() > 3 {
        out.push(b'('); // MARK
    }
    for &token in block {
        let (bytes, n) = binint(token);
        out.extend_from_slice(&bytes[..n]);
    }
    let tuple = match block.len() {
        1 => 0x85,
        2 => 0x86,
        3 => 0x87,
        _ => b't',
    };
    // Token tuple, MEMOIZE, NONE, TUPLE3, MEMOIZE, STOP.
    out.extend_from_slice(&[tuple, 0x94, b'N', 0x87, 0x94, b'.']);
    let size = (out.len() - 11) as u64;
    out[3..11].copy_from_slice(&size.to_le_bytes());
}

pub(crate) fn sha256_block_hashes(
    parent: &BlockHash,
    tokens: &[i32],
    block_size: usize,
) -> Vec<BlockHash> {
    let mut out = Vec::with_capacity(tokens.len() / block_size);
    let mut buf = Vec::with_capacity(block_size * 5 + 54);
    for block in tokens.chunks_exact(block_size) {
        encode_key(&mut buf, out.last().unwrap_or(parent), block);
        out.push(Sha256::digest(&buf).into());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_and_resume_match_python() {
        let tokens = [0, 1, 23, 24, 255, 256, 65535, 65536, 151645, i32::MAX].repeat(2);
        let parent = std::array::from_fn(|i| i as u8);
        let hashes = sha256_block_hashes(&parent, &tokens, 4);
        let expected = [
            0x70f798233be8503c,
            0xebe92f43acf62a5d,
            0x133204a2c07f9f30,
            0x8d2abae6f258cc3d,
            0x213d9864b73613d0,
        ];
        assert_eq!(hashes.len(), expected.len());
        for (hash, value) in hashes.iter().zip(expected) {
            assert_eq!(u64::from_be_bytes(hash[..8].try_into().unwrap()), value);
        }
        assert_eq!(
            sha256_block_hashes(&hashes[1], &tokens[8..19], 4),
            hashes[2..4]
        );
    }
}
