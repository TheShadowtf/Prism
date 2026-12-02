//! `prism-cli`: Command-line tool and adversarial benchmark suite for HashLens (Prism Engine).

use std::env;
use std::time::Instant;

use prism_core::{compute_asift_view_signature, compute_signature, ASIFT_LITE_VIEWS};
use prism_core::sanitizer::{flip_horizontal_srgb, invert_srgb};
use prism_core::triage::{evaluate_triage, TriageTier};
use prism_index::PrismStore;

fn main() {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("bench") | None => run_benchmarks(),
        Some("bench-scale") => run_scale_benchmark(),
        Some("bench-roc") => run_roc_benchmark(),
        Some("bench-disc21") => run_disc21_benchmark(),
        Some("hash") => {
            let Some(path) = args.get(2) else {
                eprintln!("Usage: prism-cli hash <image>");
                std::process::exit(1);
            };
            hash_image_file(path);
        }
        Some("compare") => {
            let (Some(p1), Some(p2)) = (args.get(2), args.get(3)) else {
                eprintln!("Usage: prism-cli compare <image1> <image2>");
                std::process::exit(1);
            };
            compare_image_files(p1, p2);
        }
        Some(other) => {
            eprintln!("Unknown command '{}'. Use: bench | hash <image> | compare <img1> <img2>", other);
            std::process::exit(1);
        }
    }
}

fn generate_scene(w: u32, h: u32) -> Vec<u8> {
    let mut buf = vec![0u8; (w * h * 3) as usize];
    for y in 0..h {
        for x in 0..w {
            let i = ((y * w + x) * 3) as usize;
            let checker = (((x / 16) ^ (y / 16)) & 1) as u8;
            let ring = if ((x as i32 - (w as i32 / 2)).pow(2) + (y as i32 - (h as i32 / 2)).pow(2))
                < ((w as i32 / 4).pow(2))
            {
                75
            } else {
                0
            };
            let diag = if (x as i32 - y as i32).abs() < 6 { 110 } else { 0 };
            buf[i] = (35u16 + checker as u16 * 140 + diag as u16).min(255) as u8;
            buf[i + 1] = ((y * 210 / h) as u8).saturating_add(ring);
            buf[i + 2] = ((x * 210 / w) as u8).saturating_add(checker * 55);
        }
    }
    buf
}

fn rotate_and_crop_15deg(src: &[u8], w: u32, h: u32) -> Vec<u8> {
    let angle = 15.0f32.to_radians();
    let cos_a = angle.cos();
    let sin_a = angle.sin();
    let cx = w as f32 / 2.0;
    let cy = h as f32 / 2.0;
    let mut out = vec![0u8; (w * h * 3) as usize];
    for y in 0..h {
        for x in 0..w {
            // Zoom slightly (0.88) to simulate crop + 15 deg rotation
            let dx = (x as f32 - cx) * 0.88;
            let dy = (y as f32 - cy) * 0.88;
            let sx = (cx + dx * cos_a - dy * sin_a).round() as isize;
            let sy = (cy + dx * sin_a + dy * cos_a).round() as isize;
            let dst_i = ((y * w + x) * 3) as usize;
            if sx >= 0 && sx < w as isize && sy >= 0 && sy < h as isize {
                let src_i = ((sy as u32 * w + sx as u32) * 3) as usize;
                out[dst_i..dst_i + 3].copy_from_slice(&src[src_i..src_i + 3]);
            }
        }
    }
    out
}

fn run_benchmarks() {
    println!("=== HashLens (Prism Engine v2) Adversarial Benchmark ===");
    let base = generate_scene(256, 256);

    let t0 = Instant::now();
    let sig_base = compute_signature(&base, 256, 256, None, 0).unwrap();
    let sign_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "Baseline signature: {:.2} ms | Keypoints: {} | Global Hash: {}...",
        sign_ms,
        sig_base.keypoints.len(),
        hex_prefix(&sig_base.global_hash, 8)
    );

    let mut store = PrismStore::new();
    store.insert_cluster("BENCH_ASSET_01", &sig_base);

    // Attack 1: Salt-and-pepper + brightness shift
    let mut noisy = base.clone();
    for i in (0..(256 * 256)).step_by(41) {
        let p = i * 3;
        let v = if i % 2 == 0 { 255 } else { 0 };
        noisy[p] = v;
        noisy[p + 1] = v;
        noisy[p + 2] = v;
    }
    let sig_noisy = compute_signature(&noisy, 256, 256, None, 0).unwrap();
    let rep_noisy = evaluate_triage(
        &sig_base.global_hash,
        &sig_base.keypoints,
        &sig_noisy.global_hash,
        &sig_noisy.keypoints,
    );
    println!(
        "[Attack: Salt-Pepper Noise]   Sim={:.2}% | Hamming={} | Inliers={} | Tier={:?}",
        rep_noisy.global_similarity * 100.0,
        rep_noisy.hamming_distance,
        rep_noisy.geometry.inliers,
        rep_noisy.tier
    );

    // Attack 2: 15-degree rotation + crop (Path B ORB+RANSAC recovery)
    let rot = rotate_and_crop_15deg(&base, 256, 256);
    let sig_rot = compute_signature(&rot, 256, 256, None, 0).unwrap();
    let tq = Instant::now();
    let query_res = store.query(&sig_rot);
    let query_ms = tq.elapsed().as_secs_f64() * 1000.0;
    if let Some((cid, rep)) = query_res {
        println!(
            "[Attack: 15deg Rot + Crop]     Cluster={} | Sim={:.2}% | Inliers={} ({}/{}) | Tier={:?} | Query={:.2}ms",
            cid,
            rep.global_similarity * 100.0,
            rep.geometry.inliers,
            rep.geometry.inliers,
            rep.geometry.total_matches,
            rep.tier,
            query_ms
        );
    } else {
        println!("[Attack: 15deg Rot + Crop]     No candidate retrieved");
    }

    // Attack 3: Unrelated scene (different pattern)
    let mut unrelated = vec![0u8; 256 * 256 * 3];
    for y in 0..256u32 {
        for x in 0..256u32 {
            let i = ((y * 256 + x) * 3) as usize;
            unrelated[i] = ((x * 7 + y * 3) % 256) as u8;
            unrelated[i + 1] = ((x * 3 + y * 11) % 256) as u8;
            unrelated[i + 2] = 200u8.saturating_sub((x / 2) as u8);
        }
    }
    let sig_unrel = compute_signature(&unrelated, 256, 256, None, 0).unwrap();
    let rep_unrel = evaluate_triage(
        &sig_base.global_hash,
        &sig_base.keypoints,
        &sig_unrel.global_hash,
        &sig_unrel.keypoints,
    );
    println!(
        "[Negative: Unrelated Image]    Sim={:.2}% | Hamming={} | Inliers={} | Tier={:?}",
        rep_unrel.global_similarity * 100.0,
        rep_unrel.hamming_distance,
        rep_unrel.geometry.inliers,
        rep_unrel.tier
    );
}

fn load_srgb(path: &str) -> (u32, u32, Vec<u8>) {
    let img = image::open(path).expect("failed to open image file");
    let rgb = img.to_rgb8();
    (rgb.width(), rgb.height(), rgb.into_raw())
}

fn hash_image_file(path: &str) {
    let (w, h, pixels) = load_srgb(path);
    let t0 = Instant::now();
    let sig = compute_signature(&pixels, w, h, None, 0).expect("failed to hash image");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("{{");
    println!("  \"width\": {},", w);
    println!("  \"height\": {},", h);
    println!("  \"global_hash\": \"{}\",", hex_prefix(&sig.global_hash, 48));
    println!("  \"keypoints_count\": {},", sig.keypoints.len());
    println!("  \"pipeline_execution_ms\": {:.2}", elapsed_ms);
    println!("}}");
}

fn compare_image_files(path1: &str, path2: &str) {
    let (w1, h1, p1) = load_srgb(path1);
    let (w2, h2, p2) = load_srgb(path2);
    let sig1 = compute_signature(&p1, w1, h1, None, 0).expect("failed to hash image1");
    let sig2 = compute_signature(&p2, w2, h2, None, 0).expect("failed to hash image2");
    let mut rep = evaluate_triage(&sig1.global_hash, &sig1.keypoints, &sig2.global_hash, &sig2.keypoints);
    if rep.tier != TriageTier::HighConfidence {
        for variant in [flip_horizontal_srgb(&p2, w2, h2), invert_srgb(&p2)] {
            if let Ok(vsig) = compute_signature(&variant, w2, h2, None, 0) {
                let vrep = evaluate_triage(&sig1.global_hash, &sig1.keypoints, &vsig.global_hash, &vsig.keypoints);
                if (vrep.tier as u8) < (rep.tier as u8) {
                    rep = vrep;
                }
            }
        }
        if rep.tier != TriageTier::HighConfidence {
            for &view in &ASIFT_LITE_VIEWS {
                if let Ok(asig) = compute_asift_view_signature(&p2, w2, h2, view, None, 0) {
                    let arep = evaluate_triage(&sig1.global_hash, &sig1.keypoints, &asig.global_hash, &asig.keypoints);
                    if (arep.tier as u8) < (rep.tier as u8)
                        || (arep.tier == rep.tier && arep.geometry.inliers > rep.geometry.inliers)
                    {
                        rep = arep;
                    }
                }
            }
        }
    }
    println!(
        "Tier: {:?} | Action: {} | Global Sim: {:.2}% (Hamming {}) | Y={:.1}% Cb={:.1}% Cr={:.1}% | RANSAC Inliers: {}/{}",
        rep.tier,
        rep.tier.recommended_action(),
        rep.global_similarity * 100.0,
        rep.hamming_distance,
        rep.y_similarity * 100.0,
        rep.cb_similarity * 100.0,
        rep.cr_similarity * 100.0,
        rep.geometry.inliers,
        rep.geometry.total_matches
    );
}

fn hex_prefix(bytes: &[u8], n: usize) -> String {
    bytes.iter().take(n).map(|b| format!("{:02x}", b)).collect()
}

fn run_scale_benchmark() {
    use prism_core::crypto::DeterministicRng;
    use prism_core::geom::OrbKeypoint;
    use prism_core::PrismSignature;

    const N: usize = 100_000;
    println!("=== HashLens 100,000-Cluster Scale Benchmark ===");
    let mut store = PrismStore::new();
    let mut rng = DeterministicRng::from_seed(b"scale-bench-seed", 0);

    let t_insert = Instant::now();
    for i in 0..N {
        let mut hash = [0u8; 48];
        for w in (0..48).step_by(4) {
            hash[w..w + 4].copy_from_slice(&rng.next_u32().to_le_bytes());
        }
        // 32 keypoints per synthetic cluster (3.2M keypoints total)
        let kps: Vec<OrbKeypoint> = (0..32)
            .map(|k| {
                let mut desc = [0u8; 32];
                for w in (0..32).step_by(4) {
                    desc[w..w + 4].copy_from_slice(&rng.next_u32().to_le_bytes());
                }
                OrbKeypoint {
                    x: ((k * 13) % 480 + 16) as u16,
                    y: ((k * 17) % 480 + 16) as u16,
                    descriptor: desc,
                }
            })
            .collect();
        let sig = PrismSignature {
            global_hash: hash,
            keypoints: kps,
            key_epoch: 0,
        };
        store.insert_cluster(format!("CAT_{}", i % 10), &sig);
    }
    println!(
        "Inserted {} clusters (3.2M ORB keypoints) in {:.2} s",
        N,
        t_insert.elapsed().as_secs_f64()
    );

    // Insert real alpha.jpg as cluster N+1 and query with rotated/cropped variant
    let (w1, h1, p1) = load_srgb("test_images/banned/alpha.jpg");
    let sig_alpha = compute_signature(&p1, w1, h1, None, 0).unwrap();
    let target_id = store.insert_cluster("TARGET_ALPHA", &sig_alpha);

    let (w2, h2, p2) = load_srgb("test_images/attacked/alpha_rot12_crop.jpg");
    let sig_rot = compute_signature(&p2, w2, h2, None, 0).unwrap();

    let t_q1 = Instant::now();
    let res_hit = store.query(&sig_rot);
    let q_hit_ms = t_q1.elapsed().as_secs_f64() * 1000.0;
    println!(
        "Query HIT (12deg rot+crop in 100k DB): found={:?} (expected {}) | {:.2} ms",
        res_hit.map(|(id, r)| (id, r.tier, r.geometry.inliers)),
        target_id,
        q_hit_ms
    );

    let (w3, h3, p3) = load_srgb("test_images/clean/foxtrot.jpg");
    let sig_clean = compute_signature(&p3, w3, h3, None, 0).unwrap();
    let t_q2 = Instant::now();
    let res_miss = store.query(&sig_clean);
    let q_miss_ms = t_q2.elapsed().as_secs_f64() * 1000.0;
    println!(
        "Query CLEAN (miss in 100k DB): res={:?} | {:.2} ms",
        res_miss.map(|(id, r)| (id, r.tier, r.geometry.inliers)),
        q_miss_ms
    );
}

fn run_roc_benchmark() {
    use prism_core::crypto::DeterministicRng;
    use prism_core::geom::OrbKeypoint;
    use prism_core::PrismSignature;
    use prism_core::sanitizer::flip_horizontal_srgb;

    println!("=== HashLens Production Stress & ROC Benchmark ===");
    let mut store = PrismStore::new();
    let mut rng = DeterministicRng::from_seed(b"roc-distractor-seed", 0);

    // 1. Load 100,000 distractors + 5 real banned photos
    const DISTRACTORS: usize = 100_000;
    for i in 0..DISTRACTORS {
        let mut hash = [0u8; 48];
        for w in (0..48).step_by(4) {
            hash[w..w + 4].copy_from_slice(&rng.next_u32().to_le_bytes());
        }
        let kps: Vec<OrbKeypoint> = (0..32)
            .map(|k| {
                let mut desc = [0u8; 32];
                for w in (0..32).step_by(4) {
                    desc[w..w + 4].copy_from_slice(&rng.next_u32().to_le_bytes());
                }
                OrbKeypoint {
                    x: ((k * 13) % 480 + 16) as u16,
                    y: ((k * 17) % 480 + 16) as u16,
                    descriptor: desc,
                }
            })
            .collect();
        store.insert_cluster(
            format!("DIST_{}", i % 10),
            &PrismSignature {
                global_hash: hash,
                keypoints: kps,
                key_epoch: 0,
            },
        );
    }

    let banned_names = ["alpha", "bravo", "charlie", "delta", "echo"];
    let mut banned_imgs = Vec::new();
    let mut banned_ids = Vec::new();
    for name in banned_names {
        let path = format!("test_images/banned/{}.jpg", name);
        let (w, h, rgb) = load_srgb(&path);
        let sig = compute_signature(&rgb, w, h, None, 0).unwrap();
        let cid = store.insert_cluster(format!("BANNED_{}", name.to_uppercase()), &sig);
        banned_imgs.push((name, w, h, rgb));
        banned_ids.push(cid);
    }

    // 2. Discord-style Hard Negatives (1,000 repeating grids, chessboards, UI code mockups, gradients)
    let mut hard_neg_high = 0usize;
    let mut hard_neg_med = 0usize;
    let mut tile_neg_high = 0usize;
    let mut tile_neg_med = 0usize;
    let mut tile_recovered = 0usize;
    let mut latencies_ms: Vec<f64> = Vec::with_capacity(1050);
    let mut scored_samples: Vec<(bool, f32)> = Vec::with_capacity(1050);

    for idx in 0..1000u32 {
        let rgb = make_discord_hard_negative(idx);
        let Ok(sig) = compute_signature(&rgb, 256, 256, None, 0) else {
            continue; // LowEntropy rejections are safe (ignored)
        };
        let tq = Instant::now();
        let res = store.query(&sig);
        latencies_ms.push(tq.elapsed().as_secs_f64() * 1000.0);

        let (tier, score) = match res {
            Some((_, r)) => {
                let s = (r.geometry.inliers as f32 / 20.0).max(r.global_similarity);
                (r.tier, s)
            }
            None => (TriageTier::LowConfidence, 0.0),
        };
        if tier == TriageTier::HighConfidence {
            hard_neg_high += 1;
        } else if tier == TriageTier::MediumConfidence {
            hard_neg_med += 1;
        }
        // Tile sweep FPR: exactly the condition under which the server would run it.
        if tier != TriageTier::HighConfidence {
            if let Some(t) = prism_index::query_tiled(&store, &rgb, 256, 256, None, 0, &[0.55, 0.34]) {
                if t.report.tier == TriageTier::HighConfidence {
                    tile_neg_high += 1;
                } else if t.report.tier == TriageTier::MediumConfidence {
                    tile_neg_med += 1;
                }
            }
        }
        scored_samples.push((false, score));
    }

    // 3. True-Positive Copydays / Multi-Attack Suite (8 attacks x 5 banned photos = 40 positives)
    let mut tp_high = 0usize;
    let mut tp_med = 0usize;
    let mut tp_total = 0usize;

    for (b_idx, (name, w, h, rgb)) in banned_imgs.iter().enumerate() {
        let expected_cid = banned_ids[b_idx];
        let attacks: Vec<(&str, u32, u32, Vec<u8>)> = vec![
            ("crop_50pct", *w / 2, *h / 2, crop_rgb(rgb, *w, *h, 0, 0, *w / 2, *h / 2)),
            ("rot15_crop", *w, *h, rotate_rgb(rgb, *w, *h, 15.0, 0.88)),
            ("blur_r2", *w, *h, box_blur_rgb(rgb, *w, *h, 2)),
            ("h_flip", *w, *h, flip_horizontal_srgb(rgb, *w, *h)),
            ("neon_wash_55", *w, *h, tint_wash_rgb(rgb, 255, 20, 180, 0.55)),
            ("pip_35pct_bg", 512, 512, pip_embed_rgb(rgb, *w, *h, &banned_imgs[(b_idx + 1) % 5].3)),
            ("combo_rot12_blur_wash", *w, *h, tint_wash_rgb(&box_blur_rgb(&rotate_rgb(rgb, *w, *h, 12.0, 0.90), *w, *h, 1), 0, 220, 255, 0.35)),
            ("grayscale", *w, *h, grayscale_rgb(rgb)),
        ];

        for (atk_name, aw, ah, apix) in attacks {
            tp_total += 1;
            let sig = compute_signature(&apix, aw, ah, None, 0).unwrap();
            let tq = Instant::now();
            let mut res = store.query(&sig);
            if res.as_ref().map_or(true, |(_, r)| r.tier == TriageTier::LowConfidence) {
                let flipped = flip_horizontal_srgb(&apix, aw, ah);
                if let Ok(msig) = compute_signature(&flipped, aw, ah, None, 0) {
                    if let Some((cid, r)) = store.query(&msig) {
                        if r.tier != TriageTier::LowConfidence {
                            res = Some((cid, r));
                        }
                    }
                }
            }
            latencies_ms.push(tq.elapsed().as_secs_f64() * 1000.0);

            let (hit, tier, score) = match res {
                Some((cid, r)) if cid == expected_cid => {
                    let s = (r.geometry.inliers as f32 / 20.0).max(r.global_similarity);
                    (true, r.tier, s)
                }
                _ => (false, TriageTier::LowConfidence, 0.0),
            };
            if hit && tier == TriageTier::HighConfidence {
                tp_high += 1;
            } else if hit && tier == TriageTier::MediumConfidence {
                tp_med += 1;
            } else {
                // Tile sweep on misses: can a sub-region match recover the attack?
                if let Some(t) = prism_index::query_tiled(&store, &apix, aw, ah, None, 0, &[0.55, 0.34]) {
                    if t.cluster_id == expected_cid && t.report.tier != TriageTier::LowConfidence {
                        tile_recovered += 1;
                        println!(
                            "  [TILE-RECOVERED] {} / {} -> {:?} region={:?}",
                            name, atk_name, t.report.tier, t.region
                        );
                    } else {
                        println!("  [MISS] {} / {} -> {:?}", name, atk_name, tier);
                    }
                } else {
                    println!("  [MISS] {} / {} -> {:?}", name, atk_name, tier);
                }
            }
            scored_samples.push((true, score));
        }
    }

    latencies_ms.sort_by(|a, b| a.total_cmp(b));
    let p50 = latencies_ms[latencies_ms.len() / 2];
    let p99 = latencies_ms[(latencies_ms.len() * 99) / 100];

    // Compute exact micro-Average Precision (uAP)
    scored_samples.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut tp_cum = 0usize;
    let mut ap_sum = 0.0f64;
    for (rank, &(is_pos, _)) in scored_samples.iter().enumerate() {
        if is_pos {
            tp_cum += 1;
            ap_sum += (tp_cum as f64) / ((rank + 1) as f64);
        }
    }
    let uap = ap_sum / (tp_total.max(1) as f64);

    println!("--------------------------------------------------");
    println!("Hard Negatives (1,000 Discord-style): HighFP={} | MedFP={} | FPR(High)={:.4}%", hard_neg_high, hard_neg_med, (hard_neg_high as f64 / 10.0));
    println!("Tile Sweep 3x3 (runs when full-frame < HIGH): HighFP={} | MedFP={} | TP-recovered={}", tile_neg_high, tile_neg_med, tile_recovered);
    println!("True Positives ({} attacks): High={} ({:.1}%) | High+Med={} ({:.1}%)",
        tp_total, tp_high, (tp_high as f64 / tp_total as f64) * 100.0,
        tp_high + tp_med, ((tp_high + tp_med) as f64 / tp_total as f64) * 100.0);
    println!("micro-Average Precision (uAP): {:.4}", uap);
    println!("Query Latency @ 100k DB: p50={:.2} ms | p99={:.2} ms", p50, p99);
}

fn make_discord_hard_negative(seed: u32) -> Vec<u8> {
    let mut buf = vec![0u8; 256 * 256 * 3];
    let kind = seed % 4;
    let p = (seed / 4) % 32 + 8;
    for y in 0..256u32 {
        for x in 0..256u32 {
            let off = ((y * 256 + x) * 3) as usize;
            let (r, g, b) = match kind {
                0 => {
                    // Spreadsheet / repeating grid
                    let line = (x % p == 0) || (y % (p / 2).max(4) == 0);
                    if y < 24 { (45, 55, 72) } else if line { (200, 205, 215) } else { (248, 250, 252) }
                }
                1 => {
                    // Chessboard with varying tile size & tint
                    let c = (((x / p) ^ (y / p)) & 1) == 0;
                    if c { (230, 230 - (seed % 40) as u8, 220) } else { (30, 35 + (seed % 40) as u8, 45) }
                }
                2 => {
                    // Code editor / UI mockup
                    if x < 48 { (30, 34, 42) }
                    else if y % 12 < 5 && x > 60 && x < (100 + ((y * 17 + seed * 13) % 140)) {
                        (110 + ((y * 29) % 120) as u8, 170, 220)
                    } else { (22, 25, 32) }
                }
                _ => {
                    // Sunset / smooth gradient + mild banding
                    let r = ((y + seed * 3) % 255) as u8;
                    let g = (255 - (y / 2)) as u8;
                    let b = ((x / 2 + seed) % 200) as u8;
                    (r, g, b)
                }
            };
            buf[off] = r;
            buf[off + 1] = g;
            buf[off + 2] = b;
        }
    }
    buf
}

fn crop_rgb(src: &[u8], w: u32, _h: u32, x0: u32, y0: u32, cw: u32, ch: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((cw * ch * 3) as usize);
    for y in y0..(y0 + ch) {
        let off = ((y * w + x0) * 3) as usize;
        out.extend_from_slice(&src[off..off + (cw * 3) as usize]);
    }
    out
}

fn rotate_rgb(src: &[u8], w: u32, h: u32, deg: f32, zoom: f32) -> Vec<u8> {
    let rad = deg.to_radians();
    let (ca, sa) = (rad.cos(), rad.sin());
    let (cx, cy) = (w as f32 / 2.0, h as f32 / 2.0);
    let mut out = vec![0u8; (w * h * 3) as usize];
    for y in 0..h {
        for x in 0..w {
            let dx = (x as f32 - cx) * zoom;
            let dy = (y as f32 - cy) * zoom;
            let sx = (cx + dx * ca - dy * sa).round() as isize;
            let sy = (cy + dx * sa + dy * ca).round() as isize;
            if sx >= 0 && sx < w as isize && sy >= 0 && sy < h as isize {
                let s = ((sy as u32 * w + sx as u32) * 3) as usize;
                let d = ((y * w + x) * 3) as usize;
                out[d..d + 3].copy_from_slice(&src[s..s + 3]);
            }
        }
    }
    out
}

fn box_blur_rgb(src: &[u8], w: u32, h: u32, r: isize) -> Vec<u8> {
    let mut out = vec![0u8; src.len()];
    let (wi, hi) = (w as isize, h as isize);
    for y in 0..hi {
        for x in 0..wi {
            let (mut sr, mut sg, mut sb, mut cnt) = (0u32, 0u32, 0u32, 0u32);
            for dy in -r..=r {
                for dx in -r..=r {
                    let nx = (x + dx).clamp(0, wi - 1) as usize;
                    let ny = (y + dy).clamp(0, hi - 1) as usize;
                    let off = (ny * w as usize + nx) * 3;
                    sr += src[off] as u32;
                    sg += src[off + 1] as u32;
                    sb += src[off + 2] as u32;
                    cnt += 1;
                }
            }
            let d = ((y as usize) * (w as usize) + (x as usize)) * 3;
            out[d] = (sr / cnt) as u8;
            out[d + 1] = (sg / cnt) as u8;
            out[d + 2] = (sb / cnt) as u8;
        }
    }
    out
}

fn tint_wash_rgb(src: &[u8], tr: u8, tg: u8, tb: u8, alpha: f32) -> Vec<u8> {
    let inv = 1.0 - alpha;
    let mut out = vec![0u8; src.len()];
    for i in (0..src.len()).step_by(3) {
        out[i] = (src[i] as f32 * inv + tr as f32 * alpha) as u8;
        out[i + 1] = (src[i + 1] as f32 * inv + tg as f32 * alpha) as u8;
        out[i + 2] = (src[i + 2] as f32 * inv + tb as f32 * alpha) as u8;
    }
    out
}

fn grayscale_rgb(src: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; src.len()];
    for i in (0..src.len()).step_by(3) {
        let y = ((77 * src[i] as u32 + 150 * src[i + 1] as u32 + 29 * src[i + 2] as u32) >> 8) as u8;
        out[i] = y;
        out[i + 1] = y;
        out[i + 2] = y;
    }
    out
}

fn pip_embed_rgb(fg: &[u8], fw: u32, fh: u32, bg: &[u8]) -> Vec<u8> {
    // Embed fg scaled to 55% (280x280) centered on top of unrelated bg (512x512)
    let mut out = bg.to_vec();
    let (pw, ph) = (280usize, 280usize);
    let (ox, oy) = (116usize, 116usize);
    for y in 0..ph {
        let sy = (y * fh as usize) / ph;
        for x in 0..pw {
            let sx = (x * fw as usize) / pw;
            let s = (sy * fw as usize + sx) * 3;
            let d = ((oy + y) * 512 + (ox + x)) * 3;
            out[d..d + 3].copy_from_slice(&fg[s..s + 3]);
        }
    }
    out
}

fn run_disc21_benchmark() {
    use rayon::prelude::*;
    use std::collections::{HashMap, HashSet};
    use std::fs::File;
    use std::io::Read;
    use zip::ZipArchive;

    println!("=== HashLens Real DISC21 Shard-0 Benchmark (50,000 Refs) ===");
    let gt_text = std::fs::read_to_string("db-images/dev_ground_truth.csv")
        .expect("missing db-images/dev_ground_truth.csv");

    let mut all_gt_queries: HashSet<String> = HashSet::new();
    let mut shard0_gt: HashMap<String, String> = HashMap::new();
    for line in gt_text.lines() {
        let parts: Vec<&str> = line.trim().split(',').collect();
        if parts.len() == 2 {
            all_gt_queries.insert(parts[0].to_string());
            if let Ok(r_num) = parts[1].trim_start_matches('R').parse::<u32>() {
                if r_num < 50_000 {
                    shard0_gt.insert(parts[0].to_string(), parts[1].to_string());
                }
            }
        }
    }
    println!(
        "GT pairs in references_0.zip: {} (out of {} total GT)",
        shard0_gt.len(),
        all_gt_queries.len()
    );

    // 1. Read all 50,000 reference JPEGs from references_0.zip and hash in parallel batches
    let t_ref = Instant::now();
    let ref_file = File::open("db-images/references_0.zip").expect("missing db-images/references_0.zip");
    let mut ref_zip = ZipArchive::new(ref_file).expect("bad references_0.zip");
    let total_refs = ref_zip.len();

    let mut store = PrismStore::new();
    let mut r_to_cid: HashMap<String, u64> = HashMap::with_capacity(50_000);
    let mut cid_to_r: HashMap<u64, String> = HashMap::with_capacity(50_000);
    let mut skipped_refs = 0usize;

    let batch_size = 1000usize;
    let mut idx = 0usize;
    while idx < total_refs {
        let end = (idx + batch_size).min(total_refs);
        let mut raw_batch: Vec<(String, Vec<u8>)> = Vec::with_capacity(end - idx);
        for i in idx..end {
            if let Ok(mut entry) = ref_zip.by_index(i) {
                let name = entry.name().to_string();
                if name.ends_with(".jpg") {
                    let r_id = name
                        .rsplit('/')
                        .next()
                        .unwrap_or("")
                        .trim_end_matches(".jpg")
                        .to_string();
                    let mut buf = Vec::with_capacity(entry.size() as usize);
                    if entry.read_to_end(&mut buf).is_ok() {
                        raw_batch.push((r_id, buf));
                    }
                }
            }
        }

        let hashed: Vec<(String, Option<(prism_core::PrismSignature, prism_core::PrismSignature)>)> = raw_batch
            .into_par_iter()
            .map(|(r_id, bytes)| {
                let pair = image::load_from_memory(&bytes).ok().and_then(|im| {
                    let rgb = im.to_rgb8();
                    let (w, h, raw) = (rgb.width(), rgb.height(), rgb.into_raw());
                    let sig = compute_signature(&raw, w, h, None, 0).ok()?;
                    let flipped = flip_horizontal_srgb(&raw, w, h);
                    let msig = compute_signature(&flipped, w, h, None, 0).ok()?;
                    Some((sig, msig))
                });
                (r_id, pair)
            })
            .collect();

        for (r_id, pair_opt) in hashed {
            if let Some((sig, msig)) = pair_opt {
                let cid = store.insert_cluster_with_mirror(r_id.clone(), &sig, &msig);
                r_to_cid.insert(r_id.clone(), cid);
                cid_to_r.insert(cid, r_id);
            } else {
                skipped_refs += 1;
            }
        }
        idx = end;
        if idx % 10_000 == 0 || idx == total_refs {
            println!("  Indexed {}/{} refs ({:.1}s)...", r_to_cid.len(), idx, t_ref.elapsed().as_secs_f64());
        }
    }
    println!(
        "Indexed {} refs in {:.2}s (skipped {} low-entropy/bad)",
        r_to_cid.len(),
        t_ref.elapsed().as_secs_f64(),
        skipped_refs
    );

    // 2. Collect all 529 positive queries + 2,000 true-negative queries from dev_queries.zip
    let q_file = File::open("db-images/dev_queries.zip").expect("missing db-images/dev_queries.zip");
    let mut q_zip = ZipArchive::new(q_file).expect("bad dev_queries.zip");
    let mut query_items: Vec<(String, Option<String>, Vec<u8>)> = Vec::with_capacity(2600);
    let mut neg_count = 0usize;
    const MAX_NEG: usize = 2000;

    for i in 0..q_zip.len() {
        if let Ok(mut entry) = q_zip.by_index(i) {
            let name = entry.name().to_string();
            if !name.ends_with(".jpg") {
                continue;
            }
            let q_id = name
                .rsplit('/')
                .next()
                .unwrap_or("")
                .trim_end_matches(".jpg")
                .to_string();
            if let Some(target_r) = shard0_gt.get(&q_id) {
                let mut buf = Vec::with_capacity(entry.size() as usize);
                if entry.read_to_end(&mut buf).is_ok() {
                    query_items.push((q_id, Some(target_r.clone()), buf));
                }
            } else if !all_gt_queries.contains(&q_id) && neg_count < MAX_NEG {
                let mut buf = Vec::with_capacity(entry.size() as usize);
                if entry.read_to_end(&mut buf).is_ok() {
                    neg_count += 1;
                    query_items.push((q_id, None, buf));
                }
            }
        }
    }
    println!("Loaded {} queries ({} positives, {} negatives). Hashing...", query_items.len(), shard0_gt.len(), neg_count);

    let decoded_queries: Vec<(String, Option<String>, Option<prism_core::PrismSignature>)> = query_items
        .into_par_iter()
        .map(|(q_id, target, bytes)| {
            let parsed = image::load_from_memory(&bytes).ok().and_then(|im| {
                let rgb = im.to_rgb8();
                let (w, h, raw) = (rgb.width(), rgb.height(), rgb.into_raw());
                compute_signature(&raw, w, h, None, 0).ok()
            });
            (q_id, target, parsed)
        })
        .collect();

    let mut pos_total = 0usize;
    let mut pos_high = 0usize;
    let mut pos_med = 0usize;
    let mut pos_wrong_match = 0usize;
    let mut neg_total = 0usize;
    let mut neg_high_fp = 0usize;
    let mut neg_med_fp = 0usize;
    let mut latencies_ms: Vec<f64> = Vec::with_capacity(decoded_queries.len());
    let mut scored_samples: Vec<(bool, f32)> = Vec::with_capacity(decoded_queries.len());

    for (q_id, target_opt, sig_opt) in decoded_queries {
        let Some(sig) = sig_opt else {
            if target_opt.is_some() {
                pos_total += 1;
                scored_samples.push((true, 0.0));
            }
            continue;
        };

        let tq = Instant::now();
        let res = store.query(&sig);
        latencies_ms.push(tq.elapsed().as_secs_f64() * 1000.0);

        match target_opt {
            Some(expected_r) => {
                pos_total += 1;
                let expected_cid = r_to_cid.get(&expected_r).copied().unwrap_or(0);
                match res {
                    Some((cid, r)) if cid == expected_cid => {
                        let s = (r.geometry.inliers as f32 / 20.0).max(r.global_similarity);
                        if r.tier == TriageTier::HighConfidence {
                            pos_high += 1;
                        } else if r.tier == TriageTier::MediumConfidence {
                            pos_med += 1;
                        }
                        scored_samples.push((true, s));
                    }
                    Some((_, r)) if r.tier != TriageTier::LowConfidence => {
                        pos_wrong_match += 1;
                        scored_samples.push((true, 0.0));
                    }
                    _ => {
                        scored_samples.push((true, 0.0));
                    }
                }
            }
            None => {
                neg_total += 1;
                match res {
                    Some((cid, r)) => {
                        let s = (r.geometry.inliers as f32 / 20.0).max(r.global_similarity);
                        if r.tier == TriageTier::HighConfidence {
                            neg_high_fp += 1;
                            println!(
                                "  [FP HIGH] {} -> {} (sim={:.2}%, inliers={})",
                                q_id,
                                cid_to_r.get(&cid).map(String::as_str).unwrap_or("?"),
                                r.global_similarity * 100.0,
                                r.geometry.inliers
                            );
                        } else if r.tier == TriageTier::MediumConfidence {
                            neg_med_fp += 1;
                        }
                        scored_samples.push((false, s));
                    }
                    None => scored_samples.push((false, 0.0)),
                }
            }
        }
    }

    latencies_ms.sort_by(|a, b| a.total_cmp(b));
    let p50 = latencies_ms[latencies_ms.len() / 2];
    let p99 = latencies_ms[(latencies_ms.len() * 99) / 100];

    scored_samples.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut tp_cum = 0usize;
    let mut ap_sum = 0.0f64;
    for (rank, &(is_pos, _)) in scored_samples.iter().enumerate() {
        if is_pos {
            tp_cum += 1;
            ap_sum += (tp_cum as f64) / ((rank + 1) as f64);
        }
    }
    let uap = ap_sum / (pos_total.max(1) as f64);

    println!("==================================================");
    println!("DISC21 Shard-0 Results (50,000 Real Reference Images):");
    println!(
        "  Positives ({}): High={} ({:.1}%) | High+Med={} ({:.1}%) | WrongRef={}",
        pos_total,
        pos_high,
        (pos_high as f64 / pos_total.max(1) as f64) * 100.0,
        pos_high + pos_med,
        ((pos_high + pos_med) as f64 / pos_total.max(1) as f64) * 100.0,
        pos_wrong_match
    );
    println!(
        "  Negatives ({}): HighFP={} ({:.4}%) | MedFP={} ({:.4}%)",
        neg_total,
        neg_high_fp,
        (neg_high_fp as f64 / neg_total.max(1) as f64) * 100.0,
        neg_med_fp,
        (neg_med_fp as f64 / neg_total.max(1) as f64) * 100.0
    );
    println!("  micro-Average Precision (uAP): {:.4}", uap);
    println!("  Query Latency @ 50k Real DB: p50={:.2} ms | p99={:.2} ms", p50, p99);
}
