//! Dumps ORB keypoint coordinates and Lowe-ratio matches between two images as JSON
//! (plus Prism's RANSAC verification counts) for external visualization tooling.
//!
//! Usage: `cargo run --release -p prism-cli --example dump_matches -- <imageA> <imageB>`

use prism_core::compute_signature;
use prism_core::geom::{descriptor_distance, verify_geometry};

fn load_srgb(path: &str) -> (u32, u32, Vec<u8>) {
    let img = image::open(path).expect("failed to open image");
    let rgb = img.to_rgb8();
    (rgb.width(), rgb.height(), rgb.into_raw())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (Some(path_a), Some(path_b)) = (args.get(1), args.get(2)) else {
        eprintln!("Usage: dump_matches <imageA> <imageB>");
        std::process::exit(1);
    };

    let (wa, ha, pix_a) = load_srgb(path_a);
    let (wb, hb, pix_b) = load_srgb(path_b);
    let sig_a = compute_signature(&pix_a, wa, ha, None, 0).expect("signature A");
    let sig_b = compute_signature(&pix_b, wb, hb, None, 0).expect("signature B");

    // Brute-force 2-NN matching with Lowe's ratio test (mirror of geom.rs, normal mode).
    let mut matches: Vec<(usize, usize)> = Vec::new();
    for (i, ka) in sig_a.keypoints.iter().enumerate() {
        let mut best_d = u32::MAX;
        let mut second_d = u32::MAX;
        let mut best_j = 0usize;
        for (j, kb) in sig_b.keypoints.iter().enumerate() {
            let d = descriptor_distance(&ka.descriptor, &kb.descriptor);
            if d < best_d {
                second_d = best_d;
                best_d = d;
                best_j = j;
            } else if d < second_d {
                second_d = d;
            }
        }
        if best_d <= 64 && (best_d as f32) < 0.80 * (second_d as f32) {
            matches.push((i, best_j));
        }
    }

    let geo = verify_geometry(&sig_a.keypoints, &sig_b.keypoints);

    let pts = |kps: &[prism_core::geom::OrbKeypoint]| -> String {
        kps.iter()
            .map(|k| format!("[{},{}]", k.x, k.y))
            .collect::<Vec<_>>()
            .join(",")
    };
    let pairs = matches
        .iter()
        .map(|(i, j)| format!("[{},{}]", i, j))
        .collect::<Vec<_>>()
        .join(",");

    println!("{{");
    println!("  \"image_a\": \"{}\",", path_a);
    println!("  \"image_b\": \"{}\",", path_b);
    println!("  \"kps_a\": [{}],", pts(&sig_a.keypoints));
    println!("  \"kps_b\": [{}],", pts(&sig_b.keypoints));
    println!("  \"matches\": [{}],", pairs);
    println!(
        "  \"prism_inliers\": {}, \"prism_total_matches\": {}, \"prism_inlier_ratio\": {:.4}",
        geo.inliers, geo.total_matches, geo.inlier_ratio
    );
    println!("}}");
}
