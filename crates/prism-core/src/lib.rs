//! `prism-core`: Deterministic, non-AI perceptual hashing and geometric verification engine.

pub mod crypto;
pub mod error;
pub mod freq_hash;
pub mod geom;
pub mod sanitizer;
pub mod triage;

use error::PrismError;
use freq_hash::{compute_global_hash, GLOBAL_HASH_BYTES};
use geom::{extract_orb_features, serialize_keypoints, OrbKeypoint, MAX_KEYPOINTS_BUFFER_BYTES};
use sanitizer::sanitize_srgb;

/// Complete Prism signature for an image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrismSignature {
    pub global_hash: [u8; GLOBAL_HASH_BYTES],
    pub keypoints: Vec<OrbKeypoint>,
    pub key_epoch: u32,
}

impl PrismSignature {
    /// Serializes keypoints into a compact byte vector (capped at `MAX_KEYPOINTS_BUFFER_BYTES`).
    pub fn serialize_keypoints(&self) -> Result<Vec<u8>, PrismError> {
        serialize_keypoints(&self.keypoints, MAX_KEYPOINTS_BUFFER_BYTES)
    }
}

/// Computes a full Prism signature from canonical sRGB pixels (`width * height * 3`).
pub fn compute_signature(
    raw_srgb_pixels: &[u8],
    width: u32,
    height: u32,
    secret_seed: Option<&[u8]>,
    key_epoch: u32,
) -> Result<PrismSignature, PrismError> {
    let (sig, _) = compute_signature_with_branches(raw_srgb_pixels, width, height, secret_seed, key_epoch)?;
    Ok(sig)
}

/// Standard ASIFT-lite affine view parameters `(sx, sy, shear_x)` for perspective/aspect invariance.
pub const ASIFT_LITE_VIEWS: [(f32, f32, f32); 4] = [
    (1.0, 0.60, 0.0),   // Vertical squash / horizontal stretch (16:9 <-> 1:1)
    (0.60, 1.0, 0.0),   // Horizontal squash / vertical stretch (9:16 <-> 1:1)
    (0.85, 0.85, 0.35), // Positive perspective shear
    (0.85, 0.85, -0.35), // Negative perspective shear
];

/// Computes a single ASIFT-lite view signature for a given `(sx, sy, shear_x)` tuple.
pub fn compute_asift_view_signature(
    raw_srgb_pixels: &[u8],
    width: u32,
    height: u32,
    view: (f32, f32, f32),
    secret_seed: Option<&[u8]>,
    key_epoch: u32,
) -> Result<PrismSignature, PrismError> {
    let (aw, ah, apix) = sanitizer::affine_tilt_srgb(raw_srgb_pixels, width, height, view.0, view.1, view.2);
    compute_signature(&apix, aw, ah, secret_seed, key_epoch)
}

/// Computes a Prism signature and also returns the Stage 1 dual-branch images for visualization.
pub fn compute_signature_with_branches(
    raw_srgb_pixels: &[u8],
    width: u32,
    height: u32,
    secret_seed: Option<&[u8]>,
    key_epoch: u32,
) -> Result<(PrismSignature, sanitizer::SanitizedBranches), PrismError> {
    let branches = sanitize_srgb(raw_srgb_pixels, width, height)?;
    let global_hash = compute_global_hash(&branches.frequency, secret_seed, key_epoch);
    let keypoints = extract_orb_features(&branches.geometry, secret_seed, key_epoch);

    Ok((
        PrismSignature {
            global_hash,
            keypoints,
            key_epoch,
        },
        branches,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::triage::{evaluate_triage, TriageTier};

    /// Generates a deterministic textured synthetic sRGB image (rich edges + color gradients).
    fn make_synthetic_scene(w: u32, h: u32) -> Vec<u8> {
        let mut buf = vec![0u8; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 3) as usize;
                let checker = (((x / 16) ^ (y / 16)) & 1) as u8;
                let circle = if ((x as i32 - (w as i32 / 2)).pow(2) + (y as i32 - (h as i32 / 2)).pow(2)) < ((w as i32 / 4).pow(2)) {
                    80
                } else {
                    0
                };
                let diag = if (x as i32 - y as i32).abs() < 6 { 120 } else { 0 };
                buf[idx] = (40u16 + checker as u16 * 140 + diag as u16).min(255) as u8;
                buf[idx + 1] = ((y * 220 / h) as u8).saturating_add(circle);
                buf[idx + 2] = ((x * 220 / w) as u8).saturating_add(checker * 50);
            }
        }
        buf
    }

    #[test]
    fn rejects_flat_low_entropy_image() {
        let flat = vec![128u8; 128 * 128 * 3];
        let err = compute_signature(&flat, 128, 128, None, 0).unwrap_err();
        assert!(matches!(err, PrismError::LowEntropy { .. }));
    }

    #[test]
    fn identical_scene_yields_high_confidence() {
        let img = make_synthetic_scene(256, 256);
        let sig1 = compute_signature(&img, 256, 256, None, 0).unwrap();
        let sig2 = compute_signature(&img, 256, 256, None, 0).unwrap();
        assert_eq!(sig1.global_hash, sig2.global_hash);
        assert!(!sig1.keypoints.is_empty());

        let report = evaluate_triage(&sig1.global_hash, &sig1.keypoints, &sig2.global_hash, &sig2.keypoints);
        assert_eq!(report.tier, TriageTier::HighConfidence);
        assert_eq!(report.hamming_distance, 0);
    }

    #[test]
    fn survives_letterbox_border_and_salt_pepper_noise() {
        let inner = make_synthetic_scene(200, 200);
        // Add 28px black letterbox border -> 256x256
        let mut bordered = vec![0u8; 256 * 256 * 3];
        for y in 0..200 {
            for x in 0..200 {
                let s = (y * 200 + x) * 3;
                let d = ((y + 28) * 256 + (x + 28)) * 3;
                bordered[d..d + 3].copy_from_slice(&inner[s..s + 3]);
            }
        }
        // Inject deterministic salt-and-pepper noise (~2% pixels)
        let mut noisy = bordered.clone();
        for i in (0..(256 * 256)).step_by(53) {
            let p = i * 3;
            let val = if (i % 2) == 0 { 255 } else { 0 };
            noisy[p] = val;
            noisy[p + 1] = val;
            noisy[p + 2] = val;
        }

        let sig_clean = compute_signature(&inner, 200, 200, None, 0).unwrap();
        let sig_attacked = compute_signature(&noisy, 256, 256, None, 0).unwrap();
        let report = evaluate_triage(
            &sig_clean.global_hash,
            &sig_clean.keypoints,
            &sig_attacked.global_hash,
            &sig_attacked.keypoints,
        );
        assert!(report.global_similarity > 0.90, "sim={}", report.global_similarity);
    }

    #[test]
    fn keyed_projection_differs_from_unkeyed() {
        let img = make_synthetic_scene(256, 256);
        let unkeyed = compute_signature(&img, 256, 256, None, 0).unwrap();
        let keyed = compute_signature(&img, 256, 256, Some(b"super-secret-seed-material"), 1).unwrap();
        assert_ne!(unkeyed.global_hash, keyed.global_hash);
    }

    #[test]
    fn keypoint_serialization_roundtrip() {
        let img = make_synthetic_scene(256, 256);
        let sig = compute_signature(&img, 256, 256, None, 0).unwrap();
        let bytes = sig.serialize_keypoints().unwrap();
        assert!(bytes.len() <= MAX_KEYPOINTS_BUFFER_BYTES);
        let decoded = geom::deserialize_keypoints(&bytes).unwrap();
        assert_eq!(&sig.keypoints[..decoded.len()], decoded.as_slice());
    }
}
