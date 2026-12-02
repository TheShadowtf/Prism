//! Multi-tier Triage Decision Matrix and Signature Verification.

use crate::freq_hash::{channel_similarities, global_similarity, hamming_distance, GLOBAL_HASH_BYTES};
use crate::geom::{verify_geometry, GeometryMatchResult, OrbKeypoint};

/// Triage priority tier produced by dual-domain evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TriageTier {
    /// Global > 92% AND RANSAC >= 15, OR Path B ORB >= 20 inliers with ratio >= 0.35.
    HighConfidence,
    /// Global > 90% AND RANSAC < 15, OR Path B ORB 10..20 inliers.
    MediumConfidence,
    /// Below thresholds or chrominance divergence.
    LowConfidence,
}

impl TriageTier {
    pub fn recommended_action(self) -> &'static str {
        match self {
            Self::HighConfidence => "QUARANTINE_AND_NOTIFY",
            Self::MediumConfidence => "HUMAN_TRIAGE_QUEUE",
            Self::LowConfidence => "IGNORE",
        }
    }

    pub fn priority_label(self) -> &'static str {
        match self {
            Self::HighConfidence => "CRITICAL",
            Self::MediumConfidence => "MEDIUM",
            Self::LowConfidence => "LOW",
        }
    }
}

/// Detailed comparison signals between two Prism signatures.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TriageReport {
    pub tier: TriageTier,
    pub global_similarity: f32,
    pub hamming_distance: u32,
    pub y_similarity: f32,
    pub cb_similarity: f32,
    pub cr_similarity: f32,
    pub geometry: GeometryMatchResult,
}

/// Evaluates two signatures using both frequency (Path A) and geometric (Path B) signals.
pub fn evaluate_triage(
    hash_a: &[u8; GLOBAL_HASH_BYTES],
    kps_a: &[OrbKeypoint],
    hash_b: &[u8; GLOBAL_HASH_BYTES],
    kps_b: &[OrbKeypoint],
) -> TriageReport {
    let dist = hamming_distance(hash_a, hash_b);
    let g_sim = global_similarity(hash_a, hash_b);
    let (y_sim, cb_sim, cr_sim) = channel_similarities(hash_a, hash_b);
    let color_ok = cb_sim >= 0.75 && cr_sim >= 0.75;

    let geometry = verify_geometry(kps_a, kps_b);

    // Also handle color-inverted (negative) global hashes when geometry confirms or hash is inverted
    let inv_g_sim = 1.0 - g_sim;
    let inv_color_ok = (1.0 - cb_sim) >= 0.75 && (1.0 - cr_sim) >= 0.75;
    let effective_g_sim = if inv_g_sim > g_sim && inv_color_ok && geometry.inliers >= 12 {
        inv_g_sim
    } else {
        g_sim
    };
    let effective_color_ok = color_ok || (inv_g_sim > g_sim && inv_color_ok && geometry.inliers >= 12);

    let tier = if (effective_g_sim > 0.92 && effective_color_ok && geometry.inliers >= 15)
        || (effective_g_sim >= 0.95 && effective_color_ok && geometry.inliers >= 6)
        || (effective_g_sim >= 0.96 && effective_color_ok && y_sim >= 0.96)
        || (geometry.inliers >= 20 && geometry.inlier_ratio >= 0.35)
    {
        TriageTier::HighConfidence
    } else if (effective_g_sim >= 0.87 && effective_color_ok && geometry.inliers >= 4)
        || (y_sim >= 0.93 && cb_sim >= 0.75 && cr_sim >= 0.75)
        || ((8..20).contains(&geometry.inliers) && geometry.inlier_ratio >= 0.25)
    {
        TriageTier::MediumConfidence
    } else {
        TriageTier::LowConfidence
    };

    TriageReport {
        tier,
        global_similarity: effective_g_sim,
        hamming_distance: dist,
        y_similarity: y_sim,
        cb_similarity: cb_sim,
        cr_similarity: cr_sim,
        geometry,
    }
}
