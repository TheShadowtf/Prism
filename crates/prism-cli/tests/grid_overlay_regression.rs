//! Regression test for the grid-lines overlay attack (adversarial_suite #26).
//! Skips gracefully when the test assets are not on disk.

use prism_core::compute_signature;
use prism_core::triage::{evaluate_triage, TriageTier};

fn load(rel: &str) -> Option<(u32, u32, Vec<u8>)> {
    // tests run with cwd = crate dir; assets live at the workspace root
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("workspace root");
    let path = root.join(rel);
    if !path.exists() {
        eprintln!("skipping: {} not found", path.display());
        return None;
    }
    let img = image::open(&path).ok()?.to_rgb8();
    Some((img.width(), img.height(), img.into_raw()))
}

#[test]
fn grid_lines_overlay_still_matches_reference() {
    let Some((rw, rh, deer)) = load("test_images/banned/alpha.jpg") else {
        return;
    };
    let Some((qw, qh, grid)) = load("test_images/adversarial_suite/26_grid_lines_overlay.jpg")
    else {
        return;
    };

    let deer_sig = compute_signature(&deer, rw, rh, None, 0).unwrap();
    let grid_sig = compute_signature(&grid, qw, qh, None, 0).unwrap();
    let report = evaluate_triage(
        &deer_sig.global_hash,
        &deer_sig.keypoints,
        &grid_sig.global_hash,
        &grid_sig.keypoints,
    );

    println!(
        "grid overlay: sim={:.2}% y={:.2}% cb={:.2}% cr={:.2}% inliers={} tier={:?}",
        report.global_similarity * 100.0,
        report.y_similarity * 100.0,
        report.cb_similarity * 100.0,
        report.cr_similarity * 100.0,
        report.geometry.inliers,
        report.tier
    );

    assert!(
        report.tier != TriageTier::LowConfidence,
        "grid-lines overlay regression: query triaged LOW (sim={:.2}%)",
        report.global_similarity * 100.0
    );
}
