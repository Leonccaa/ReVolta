// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Python binding of [`crate::hash`].

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyInt, PyList};

use crate::hash::{MAX_BLOCK, sha256_block_hashes};

/// Tokens read from the Python list per segment while holding the GIL. Bounds
/// both the GIL hold of one conversion and the owned copy.
const SEGMENT_TOKENS: usize = 16384;
/// Segments of at least this many tokens are hashed with the GIL released.
/// Shorter ones (decode appends) skip the release and reacquire.
const DETACH_TOKENS: usize = 1024;

/// Hash the full blocks of `token_ids[start:end]`, chained from `parent`, as
/// `request_block_hasher` does for a request without extra keys.
///
/// `parent` is the last existing block hash or `NONE_HASH`, and
/// `end - start` must be a multiple of `block_size`. Returns the new hashes,
/// or `None` if a token is not an exact `int` in the `i32` range; the caller
/// then uses the Python hasher, whose pickle encoding differs for those.
#[pyfunction]
fn hash_blocks<'py>(
    py: Python<'py>,
    parent: &[u8],
    token_ids: &Bound<'py, PyList>,
    start: usize,
    end: usize,
    block_size: usize,
) -> PyResult<Option<Bound<'py, PyList>>> {
    if block_size == 0
        || parent.is_empty()
        || start > end
        || (end - start) % block_size != 0
        || end > token_ids.len()
    {
        return Err(PyValueError::new_err(
            "expected a non-empty parent and whole blocks inside token_ids",
        ));
    }
    let Ok(mut parent) = <[u8; 32]>::try_from(parent) else {
        return Ok(None);
    };
    if block_size > MAX_BLOCK {
        return Ok(None);
    }
    let segment = (SEGMENT_TOKENS / block_size).max(1) * block_size;
    let out = PyList::empty(py);
    let mut tokens: Vec<i32> = Vec::with_capacity(segment.min(end - start));
    let mut pos = start;
    while pos < end {
        let seg_end = end.min(pos + segment);
        tokens.clear();
        for i in pos..seg_end {
            let item = token_ids.get_item(i)?;
            if !item.is_exact_instance_of::<PyInt>() {
                return Ok(None);
            }
            let Ok(token) = item.extract::<i32>() else {
                return Ok(None);
            };
            tokens.push(token);
        }
        // The tokens are owned by Rust now; other Python threads may run.
        let calculate = || sha256_block_hashes(&parent, &tokens, block_size);
        let hashes = if tokens.len() >= DETACH_TOKENS {
            py.detach(calculate)
        } else {
            calculate()
        };
        for hash in &hashes {
            out.append(PyBytes::new(py, hash))?;
        }
        if let Some(last) = hashes.last() {
            parent = *last;
        }
        pos = seg_end;
    }
    Ok(Some(out))
}

#[pymodule]
fn _prefix_hash(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(hash_blocks, m)?)?;
    // The pickle protocol the encoding reproduces (`pickle.HIGHEST_PROTOCOL`
    // as used by `vllm.utils.hashing.sha256`).
    m.add("PICKLE_PROTOCOL", 5)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
