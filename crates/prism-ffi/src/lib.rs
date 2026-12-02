//! `prism-ffi`: Flat `extern "C"` shared library matching `include/prism_engine.h`.

use core::slice;
use prism_core::geom::{
    deserialize_keypoints, merge_keypoint_sets, serialize_keypoints, MAX_KEYPOINTS_BUFFER_BYTES,
};
use prism_core::triage::{evaluate_triage, TriageTier};
use prism_core::{compute_signature, error::PrismError};

pub const PRISM_FLAG_LOW_ENTROPY_REJECTED: u8 = 0x01;
pub const PRISM_FLAG_KEYED_PROJECTION: u8 = 0x02;

pub const PRISM_OK: i32 = 0;
pub const PRISM_ERR_NULL_POINTER: i32 = -1;
pub const PRISM_ERR_INVALID_DIMENSIONS: i32 = -2;
pub const PRISM_ERR_LOW_ENTROPY: i32 = -3;
pub const PRISM_ERR_BUFFER_TOO_SMALL: i32 = -4;

#[repr(C)]
pub struct PrismSignatureC {
    pub global_hash: [u8; 48],
    pub keypoints_buffer: [u8; MAX_KEYPOINTS_BUFFER_BYTES],
    pub keypoints_size: u32,
    pub key_epoch: u32,
    pub flags: u8,
}

/// Computes a Prism signature from a raw sRGB pixel buffer.
///
/// # Safety
/// Caller must ensure `raw_srgb_pixels` points to `width * height * 3` valid bytes,
/// `out_sig` is a valid writable pointer, and `secret_seed` (if non-null) has `secret_seed_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn prism_compute_signature(
    raw_srgb_pixels: *const u8,
    width: u32,
    height: u32,
    secret_seed: *const u8,
    secret_seed_len: u32,
    key_epoch: u32,
    out_sig: *mut PrismSignatureC,
) -> i32 {
    if raw_srgb_pixels.is_null() || out_sig.is_null() {
        return PRISM_ERR_NULL_POINTER;
    }
    let Some(pixel_len) = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
    else {
        return PRISM_ERR_INVALID_DIMENSIONS;
    };

    let pixels = unsafe { slice::from_raw_parts(raw_srgb_pixels, pixel_len) };
    let seed = if !secret_seed.is_null() && secret_seed_len > 0 {
        Some(unsafe { slice::from_raw_parts(secret_seed, secret_seed_len as usize) })
    } else {
        None
    };

    let out = unsafe { &mut *out_sig };
    match compute_signature(pixels, width, height, seed, key_epoch) {
        Ok(sig) => {
            out.global_hash = sig.global_hash;
            out.key_epoch = sig.key_epoch;
            out.flags = if seed.is_some() { PRISM_FLAG_KEYED_PROJECTION } else { 0 };
            match sig.serialize_keypoints() {
                Ok(bytes) if bytes.len() <= MAX_KEYPOINTS_BUFFER_BYTES => {
                    out.keypoints_buffer.fill(0);
                    out.keypoints_buffer[..bytes.len()].copy_from_slice(&bytes);
                    out.keypoints_size = bytes.len() as u32;
                    PRISM_OK
                }
                _ => PRISM_ERR_BUFFER_TOO_SMALL,
            }
        }
        Err(PrismError::LowEntropy { .. }) => {
            out.global_hash.fill(0);
            out.keypoints_size = 0;
            out.flags = PRISM_FLAG_LOW_ENTROPY_REJECTED;
            PRISM_ERR_LOW_ENTROPY
        }
        Err(_) => PRISM_ERR_INVALID_DIMENSIONS,
    }
}

/// Compares two signatures; returns `true` for High or Medium confidence triage matches.
///
/// # Safety
/// Caller must pass valid pointers for `sig1` and `sig2`. Output pointers may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn prism_verify_match(
    sig1: *const PrismSignatureC,
    sig2: *const PrismSignatureC,
    out_global_similarity: *mut f32,
    out_inliers: *mut u32,
) -> bool {
    if sig1.is_null() || sig2.is_null() {
        return false;
    }
    let s1 = unsafe { &*sig1 };
    let s2 = unsafe { &*sig2 };

    let len1 = (s1.keypoints_size as usize).min(MAX_KEYPOINTS_BUFFER_BYTES);
    let len2 = (s2.keypoints_size as usize).min(MAX_KEYPOINTS_BUFFER_BYTES);
    let kps1 = deserialize_keypoints(&s1.keypoints_buffer[..len1]).unwrap_or_default();
    let kps2 = deserialize_keypoints(&s2.keypoints_buffer[..len2]).unwrap_or_default();

    let report = evaluate_triage(&s1.global_hash, &kps1, &s2.global_hash, &kps2);
    if !out_global_similarity.is_null() {
        unsafe { *out_global_similarity = report.global_similarity };
    }
    if !out_inliers.is_null() {
        unsafe { *out_inliers = report.geometry.inliers };
    }
    matches!(report.tier, TriageTier::HighConfidence | TriageTier::MediumConfidence)
}

/// Merges two serialized keypoint buffers into `out_merged_keypoints`, returning bytes written.
///
/// # Safety
/// Caller must ensure all non-null buffers match their specified byte lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn prism_merge_keypoints(
    base_keypoints: *const u8,
    base_size: u32,
    new_keypoints: *const u8,
    new_size: u32,
    out_merged_keypoints: *mut u8,
    out_capacity: u32,
) -> u32 {
    if out_merged_keypoints.is_null() || out_capacity == 0 {
        return 0;
    }
    let base_slice = if base_keypoints.is_null() || base_size == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(base_keypoints, base_size as usize) }
    };
    let new_slice = if new_keypoints.is_null() || new_size == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(new_keypoints, new_size as usize) }
    };

    let k1 = deserialize_keypoints(base_slice).unwrap_or_default();
    let k2 = deserialize_keypoints(new_slice).unwrap_or_default();
    let merged = merge_keypoint_sets(&k1, &k2, 128);
    let Ok(bytes) = serialize_keypoints(&merged, out_capacity as usize) else {
        return 0;
    };
    let out = unsafe { slice::from_raw_parts_mut(out_merged_keypoints, out_capacity as usize) };
    out[..bytes.len()].copy_from_slice(&bytes);
    bytes.len() as u32
}
