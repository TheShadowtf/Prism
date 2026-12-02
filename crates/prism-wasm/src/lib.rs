//! `prism-wasm`: Zero-dependency WebAssembly / WASI entrypoints for client-side & edge pre-hashing.

use core::slice;
use prism_core::compute_signature;
use prism_core::freq_hash::{global_similarity, GLOBAL_HASH_BYTES};

/// Allocates a byte buffer in WASM linear memory for host-to-guest pixel transfer.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_alloc(size: usize) -> *mut u8 {
    let mut buf = Vec::<u8>::with_capacity(size);
    let ptr = buf.as_mut_ptr();
    core::mem::forget(buf);
    ptr
}

/// Frees a byte buffer previously allocated with `wasm_alloc`.
///
/// # Safety
/// `ptr` must have been returned by `wasm_alloc(size)` and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wasm_free(ptr: *mut u8, size: usize) {
    if !ptr.is_null() && size > 0 {
        unsafe {
            let _ = Vec::from_raw_parts(ptr, 0, size);
        }
    }
}

/// Computes the 48-byte global hash into `out_hash` (`48` bytes). Returns `0` on success, `< 0` on error.
///
/// # Safety
/// Caller must ensure `pixels_ptr` has `width * height * 3` bytes and `out_hash_ptr` has `48` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wasm_compute_global_hash(
    pixels_ptr: *const u8,
    width: u32,
    height: u32,
    out_hash_ptr: *mut u8,
) -> i32 {
    if pixels_ptr.is_null() || out_hash_ptr.is_null() {
        return -1;
    }
    let Some(len) = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
    else {
        return -2;
    };
    let pixels = unsafe { slice::from_raw_parts(pixels_ptr, len) };
    match compute_signature(pixels, width, height, None, 0) {
        Ok(sig) => {
            let out = unsafe { slice::from_raw_parts_mut(out_hash_ptr, GLOBAL_HASH_BYTES) };
            out.copy_from_slice(&sig.global_hash);
            0
        }
        Err(_) => -3,
    }
}

/// Computes similarity `[0.0, 1.0]` between two 48-byte global hashes.
///
/// # Safety
/// Both pointers must point to 48 readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wasm_global_similarity(a_ptr: *const u8, b_ptr: *const u8) -> f32 {
    if a_ptr.is_null() || b_ptr.is_null() {
        return 0.0;
    }
    let a: &[u8; GLOBAL_HASH_BYTES] = unsafe { &*(a_ptr as *const [u8; GLOBAL_HASH_BYTES]) };
    let b: &[u8; GLOBAL_HASH_BYTES] = unsafe { &*(b_ptr as *const [u8; GLOBAL_HASH_BYTES]) };
    global_similarity(a, b)
}
