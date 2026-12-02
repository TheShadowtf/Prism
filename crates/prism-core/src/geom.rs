//! Stage 3: Deterministic ORB Keypoint Extraction, Rotated BRIEF, and RANSAC Homography.

use crate::crypto::DeterministicRng;
use crate::error::PrismError;
use crate::sanitizer::RgbImage;

pub const MAX_KEYPOINTS: usize = 96; // Rust core extracts 96; FFI buffer (2048B) safely caps at 56 on serialize
pub const KEYPOINT_RECORD_BYTES: usize = 36;
pub const MAX_KEYPOINTS_BUFFER_BYTES: usize = 2048;

/// A single ORB keypoint with its 256-bit Rotated BRIEF descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrbKeypoint {
    pub x: u16,
    pub y: u16,
    pub descriptor: [u8; 32],
}

/// Result of ORB descriptor matching + RANSAC homography verification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeometryMatchResult {
    pub inliers: u32,
    pub total_matches: u32,
    pub inlier_ratio: f32,
}

/// 16-pixel Bresenham circle offsets for FAST-9.
const FAST_CIRCLE: [(i32, i32); 16] = [
    (0, -3), (1, -3), (2, -2), (3, -1),
    (3, 0), (3, 1), (2, 2), (1, 3),
    (0, 3), (-1, 3), (-2, 2), (-3, 1),
    (-3, 0), (-3, -1), (-2, -2), (-1, -3),
];

/// Deterministic BRIEF sampling pairs within [-11, 11] x [-11, 11] (generated with fixed LCG).
fn brief_pairs() -> [(i8, i8, i8, i8); 256] {
    let mut pairs = [(0i8, 0i8, 0i8, 0i8); 256];
    let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_coord = || -> i8 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let v = ((s >> 32) % 23) as i32 - 11;
        v as i8
    };
    for p in &mut pairs {
        p.0 = next_coord();
        p.1 = next_coord();
        p.2 = next_coord();
        p.3 = next_coord();
    }
    pairs
}

/// Extracts up to `MAX_KEYPOINTS` multi-scale ORB keypoints and 256-bit descriptors from Branch A sRGB.
/// Uses a 4-level image pyramid (1.0x, 0.70x, 0.50x, 0.35x) so blurred edges remain sharp at coarser scales.
pub fn extract_orb_features(
    img: &RgbImage,
    secret_seed: Option<&[u8]>,
    key_epoch: u32,
) -> Vec<OrbKeypoint> {
    let w = img.width as usize;
    let h = img.height as usize;
    if w < 32 || h < 32 {
        return Vec::new();
    }

    // Convert to base grayscale luminance
    let mut base_gray = vec![0u8; w * h];
    for i in 0..(w * h) {
        let p = i * 3;
        base_gray[i] = ((77 * img.data[p] as u32 + 150 * img.data[p + 1] as u32 + 29 * img.data[p + 2] as u32) >> 8) as u8;
    }
    // 2nd-98th percentile contrast stretch recovers corners on dark-crushed and washed-out images
    contrast_stretch_p2_p98(&mut base_gray);

    // Optional keyed bit-permutation for open-source white-box resilience
    let mut bit_perm: [usize; 256] = core::array::from_fn(|i| i);
    if let Some(seed) = secret_seed {
        if !seed.is_empty() {
            let mut rng = DeterministicRng::from_seed(seed, key_epoch ^ 0x4F52_4231);
            rng.shuffle(&mut bit_perm);
        }
    }

    let pairs = brief_pairs();
    let scales: [(f32, usize); 4] = [(1.0, 32), (0.70, 24), (0.50, 24), (0.35, 16)];
    let mut all_keypoints: Vec<(f32, OrbKeypoint)> = Vec::with_capacity(MAX_KEYPOINTS);

    for &(scale, level_cap) in &scales {
        let lw = ((w as f32 * scale).round() as usize).max(28);
        let lh = ((h as f32 * scale).round() as usize).max(28);
        if lw < 28 || lh < 28 {
            continue;
        }
        let gray = if (scale - 1.0).abs() < f32::EPSILON {
            base_gray.clone()
        } else {
            downsample_gray(&base_gray, w, h, lw, lh)
        };
        let smoothed = gaussian_3x3(&gray, lw, lh);

        // Adaptive FAST threshold: 20 -> 10 -> 6 (use smoothed plane at coarse scales for grain resilience)
        let detect_src = if scale <= 0.55 { &smoothed } else { &gray };
        let mut candidates = detect_fast(detect_src, lw, lh, 20);
        if candidates.len() < 16 {
            candidates = detect_fast(detect_src, lw, lh, 10);
        }
        if candidates.len() < 12 {
            candidates = detect_fast(detect_src, lw, lh, 6);
        }

        let mut scored: Vec<(usize, usize, f32)> = candidates
            .into_iter()
            .map(|(x, y)| (x, y, harris_response(&gray, lw, lh, x, y)))
            .collect();
        scored.sort_by(|a, b| b.2.total_cmp(&a.2));

        let mut level_selected: Vec<(usize, usize, f32)> = Vec::with_capacity(level_cap);
        for (x, y, score) in scored {
            if level_selected.iter().all(|&(sx, sy, _)| {
                let dx = x as isize - sx as isize;
                let dy = y as isize - sy as isize;
                dx * dx + dy * dy >= 16
            }) {
                level_selected.push((x, y, score));
                if level_selected.len() >= level_cap {
                    break;
                }
            }
        }

        for (x, y, score) in level_selected {
            let angle = intensity_centroid_angle(&smoothed, lw, lh, x, y);
            let cos_a = angle.cos();
            let sin_a = angle.sin();

            let mut desc = [0u8; 32];
            for (bit_idx, &(dx1, dy1, dx2, dy2)) in pairs.iter().enumerate() {
                let rx1 = (x as f32 + (dx1 as f32 * cos_a - dy1 as f32 * sin_a)).round() as isize;
                let ry1 = (y as f32 + (dx1 as f32 * sin_a + dy1 as f32 * cos_a)).round() as isize;
                let rx2 = (x as f32 + (dx2 as f32 * cos_a - dy2 as f32 * sin_a)).round() as isize;
                let ry2 = (y as f32 + (dx2 as f32 * sin_a + dy2 as f32 * cos_a)).round() as isize;

                let v1 = sample_clamped(&smoothed, lw, lh, rx1, ry1);
                let v2 = sample_clamped(&smoothed, lw, lh, rx2, ry2);

                if v1 < v2 {
                    let target_bit = bit_perm[bit_idx];
                    desc[target_bit >> 3] |= 1u8 << (7 - (target_bit & 7));
                }
            }

            let base_x = ((x as f32 / scale).round() as usize).min(w - 1) as u16;
            let base_y = ((y as f32 / scale).round() as usize).min(h - 1) as u16;
            all_keypoints.push((
                score,
                OrbKeypoint {
                    x: base_x,
                    y: base_y,
                    descriptor: desc,
                },
            ));
        }
    }

    all_keypoints.sort_by(|a, b| b.0.total_cmp(&a.0));

    // 3x3 spatial grid quota: guarantees keypoints in both the center (defeating patterned borders)
    // and all 4 quadrants/corners (defeating 75% corner crops & PiP embeddings).
    let mut grid_counts = [0usize; 9];
    const CELL_QUOTA: usize = 6; // 9 * 6 = 54 spatially guaranteed, remaining 42 by top Harris score
    let mut chosen: Vec<OrbKeypoint> = Vec::with_capacity(MAX_KEYPOINTS);
    let mut overflow: Vec<OrbKeypoint> = Vec::new();

    for (_, kp) in all_keypoints {
        let gx = ((kp.x as usize * 3) / w.max(1)).min(2);
        let gy = ((kp.y as usize * 3) / h.max(1)).min(2);
        let cell = gy * 3 + gx;
        if grid_counts[cell] < CELL_QUOTA {
            grid_counts[cell] += 1;
            chosen.push(kp);
        } else {
            overflow.push(kp);
        }
    }
    for kp in overflow {
        if chosen.len() >= MAX_KEYPOINTS {
            break;
        }
        chosen.push(kp);
    }
    chosen
}

fn contrast_stretch_p2_p98(gray: &mut [u8]) {
    if gray.is_empty() {
        return;
    }
    let mut hist = [0usize; 256];
    for &v in gray.iter() {
        hist[v as usize] += 1;
    }
    let n = gray.len();
    let low_target = (n * 2) / 100;
    let high_target = (n * 98) / 100;

    let mut acc = 0usize;
    let mut p2 = 0u8;
    let mut p98 = 255u8;
    let mut found_low = false;
    for (val, &cnt) in hist.iter().enumerate() {
        acc += cnt;
        if !found_low && acc >= low_target {
            p2 = val as u8;
            found_low = true;
        }
        if acc >= high_target {
            p98 = val as u8;
            break;
        }
    }
    let span = p98.saturating_sub(p2);
    if span > 8 && span < 210 {
        let lo = p2 as f32;
        let scale = 255.0 / (span as f32);
        for v in gray.iter_mut() {
            *v = (((*v as f32 - lo) * scale).round().clamp(0.0, 255.0)) as u8;
        }
    }
}

fn downsample_gray(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut out = vec![0u8; dw * dh];
    let xr = ((sw - 1) as f32) / (dw.max(1) as f32);
    let yr = ((sh - 1) as f32) / (dh.max(1) as f32);
    for dy in 0..dh {
        let sy = dy as f32 * yr;
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = sy - y0 as f32;
        for dx in 0..dw {
            let sx = dx as f32 * xr;
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = sx - x0 as f32;
            let v00 = src[y0 * sw + x0] as f32;
            let v10 = src[y0 * sw + x1] as f32;
            let v01 = src[y1 * sw + x0] as f32;
            let v11 = src[y1 * sw + x1] as f32;
            let val = v00 * (1.0 - wx) * (1.0 - wy)
                + v10 * wx * (1.0 - wy)
                + v01 * (1.0 - wx) * wy
                + v11 * wx * wy;
            out[dy * dw + dx] = val.round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

#[inline]
fn sample_clamped(img: &[u8], w: usize, h: usize, x: isize, y: isize) -> u8 {
    let cx = x.clamp(0, (w - 1) as isize) as usize;
    let cy = y.clamp(0, (h - 1) as isize) as usize;
    img[cy * w + cx]
}

fn gaussian_3x3(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut out = src.to_vec();
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let sum = src[(y - 1) * w + x - 1] as u32
                + 2 * src[(y - 1) * w + x] as u32
                + src[(y - 1) * w + x + 1] as u32
                + 2 * src[y * w + x - 1] as u32
                + 4 * src[y * w + x] as u32
                + 2 * src[y * w + x + 1] as u32
                + src[(y + 1) * w + x - 1] as u32
                + 2 * src[(y + 1) * w + x] as u32
                + src[(y + 1) * w + x + 1] as u32;
            out[y * w + x] = (sum >> 4) as u8;
        }
    }
    out
}

fn detect_fast(gray: &[u8], w: usize, h: usize, thresh: i32) -> Vec<(usize, usize)> {
    let margin = 12usize;
    if w <= margin * 2 || h <= margin * 2 {
        return Vec::new();
    }
    let mut pts = Vec::new();
    for y in margin..(h - margin) {
        for x in margin..(w - margin) {
            let c = gray[y * w + x] as i32;
            // Quick cardinal check
            let mut hi = 0;
            let mut lo = 0;
            for &idx in &[0usize, 4, 8, 12] {
                let (dx, dy) = FAST_CIRCLE[idx];
                let p = gray[(y as i32 + dy) as usize * w + (x as i32 + dx) as usize] as i32;
                if p > c + thresh { hi += 1; }
                if p < c - thresh { lo += 1; }
            }
            if hi < 3 && lo < 3 {
                continue;
            }
            // Full 9-contiguous arc check (unrolled wrap-around)
            let mut flags = [0i8; 32];
            for i in 0..16 {
                let (dx, dy) = FAST_CIRCLE[i];
                let p = gray[(y as i32 + dy) as usize * w + (x as i32 + dx) as usize] as i32;
                let f = if p > c + thresh { 1 } else if p < c - thresh { -1 } else { 0 };
                flags[i] = f;
                flags[i + 16] = f;
            }
            let mut run_pos = 0;
            let mut run_neg = 0;
            let mut is_corner = false;
            for &f in &flags {
                if f == 1 {
                    run_pos += 1;
                    run_neg = 0;
                    if run_pos >= 9 { is_corner = true; break; }
                } else if f == -1 {
                    run_neg += 1;
                    run_pos = 0;
                    if run_neg >= 9 { is_corner = true; break; }
                } else {
                    run_pos = 0;
                    run_neg = 0;
                }
            }
            if is_corner {
                pts.push((x, y));
            }
        }
    }
    pts
}

fn harris_response(gray: &[u8], w: usize, _h: usize, cx: usize, cy: usize) -> f32 {
    let mut ixx = 0.0f32;
    let mut iyy = 0.0f32;
    let mut ixy = 0.0f32;
    for dy in -2isize..=2 {
        for dx in -2isize..=2 {
            let x = (cx as isize + dx) as usize;
            let y = (cy as isize + dy) as usize;
            let gx = (gray[y * w + x + 1] as f32 - gray[y * w + x - 1] as f32) * 0.5;
            let gy = (gray[(y + 1) * w + x] as f32 - gray[(y - 1) * w + x] as f32) * 0.5;
            ixx += gx * gx;
            iyy += gy * gy;
            ixy += gx * gy;
        }
    }
    let det = ixx * iyy - ixy * ixy;
    let trace = ixx + iyy;
    det - 0.04 * trace * trace
}

fn intensity_centroid_angle(gray: &[u8], w: usize, _h: usize, cx: usize, cy: usize) -> f32 {
    let mut m10 = 0.0f32;
    let mut m01 = 0.0f32;
    for dy in -7isize..=7 {
        for dx in -7isize..=7 {
            if dx * dx + dy * dy <= 49 {
                let x = (cx as isize + dx) as usize;
                let y = (cy as isize + dy) as usize;
                let val = gray[y * w + x] as f32;
                m10 += (dx as f32) * val;
                m01 += (dy as f32) * val;
            }
        }
    }
    m01.atan2(m10)
}

/// Hamming distance between two 256-bit ORB descriptors.
#[inline]
pub fn descriptor_distance(a: &[u8; 32], b: &[u8; 32]) -> u32 {
    let mut d = 0u32;
    for i in (0..32).step_by(8) {
        let wa = u64::from_ne_bytes(a[i..i + 8].try_into().unwrap());
        let wb = u64::from_ne_bytes(b[i..i + 8].try_into().unwrap());
        d += (wa ^ wb).count_ones();
    }
    d
}

/// Matches ORB keypoints via Lowe's ratio test and verifies spatial homography via RANSAC.
/// Checks both normal and bitwise-inverted descriptors (for negative/inverted images).
pub fn verify_geometry(kps1: &[OrbKeypoint], kps2: &[OrbKeypoint]) -> GeometryMatchResult {
    let normal = verify_geometry_mode(kps1, kps2, false);
    if normal.inliers >= 15 {
        return normal;
    }
    let inverted = verify_geometry_mode(kps1, kps2, true);
    if inverted.inliers > normal.inliers {
        inverted
    } else {
        normal
    }
}

fn verify_geometry_mode(kps1: &[OrbKeypoint], kps2: &[OrbKeypoint], invert_b: bool) -> GeometryMatchResult {
    if kps1.len() < 4 || kps2.len() < 4 {
        return GeometryMatchResult {
            inliers: 0,
            total_matches: 0,
            inlier_ratio: 0.0,
        };
    }

    // Brute-force 2-NN matching with Lowe's ratio test (0.8) and max distance 64 bits
    let mut matches: Vec<(usize, usize)> = Vec::new();
    for (i, kp1) in kps1.iter().enumerate() {
        let mut best_d = u32::MAX;
        let mut second_d = u32::MAX;
        let mut best_j = 0usize;
        for (j, kp2) in kps2.iter().enumerate() {
            let raw_d = descriptor_distance(&kp1.descriptor, &kp2.descriptor);
            let d = if invert_b { 256 - raw_d } else { raw_d };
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

    let total_matches = matches.len() as u32;
    if matches.len() < 4 {
        return GeometryMatchResult {
            inliers: 0,
            total_matches,
            inlier_ratio: 0.0,
        };
    }

    // Deterministic RANSAC seeded from first match descriptor
    let mut rng = DeterministicRng::from_seed(&kps1[matches[0].0].descriptor, total_matches);
    let mut best_inliers = 0u32;
    let iterations = 150usize.min(matches.len() * 10);

    for _ in 0..iterations {
        // Sample 4 distinct match indices
        let mut idx = [0usize; 4];
        for k in 0..4 {
            loop {
                let candidate = rng.next_usize(matches.len());
                if !idx[..k].contains(&candidate) {
                    idx[k] = candidate;
                    break;
                }
            }
        }

        let src: [(f64, f64); 4] = core::array::from_fn(|k| {
            let kp = &kps1[matches[idx[k]].0];
            (kp.x as f64, kp.y as f64)
        });
        let dst: [(f64, f64); 4] = core::array::from_fn(|k| {
            let kp = &kps2[matches[idx[k]].1];
            (kp.x as f64, kp.y as f64)
        });

        if is_degenerate_quad(&src) || is_degenerate_quad(&dst) {
            continue;
        }

        if let Some(h) = solve_homography(&src, &dst) {
            // Degeneracy guard on top-left 2x2 affine determinant (reject extreme scale/reflection)
            let det = h[0] * h[4] - h[1] * h[3];
            if !(0.05..=20.0).contains(&det) {
                continue;
            }

            let mut inliers = 0u32;
            for &(m_i, m_j) in &matches {
                let p = &kps1[m_i];
                let q = &kps2[m_j];
                let x = p.x as f64;
                let y = p.y as f64;
                let w = h[6] * x + h[7] * y + h[8];
                if w.abs() < 1e-6 {
                    continue;
                }
                let px = (h[0] * x + h[1] * y + h[2]) / w;
                let py = (h[3] * x + h[4] * y + h[5]) / w;
                let dx = px - q.x as f64;
                let dy = py - q.y as f64;
                if dx * dx + dy * dy <= 36.0 {
                    // <= 6.0 px reprojection error
                    inliers += 1;
                }
            }
            if inliers > best_inliers {
                best_inliers = inliers;
            }
        }
    }

    let inlier_ratio = best_inliers as f32 / total_matches as f32;
    GeometryMatchResult {
        inliers: best_inliers,
        total_matches,
        inlier_ratio,
    }
}

fn is_degenerate_quad(pts: &[(f64, f64); 4]) -> bool {
    // Reject if any 3 points are nearly collinear
    for i in 0..4 {
        let a = pts[i];
        let b = pts[(i + 1) % 4];
        let c = pts[(i + 2) % 4];
        let area2 = ((b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)).abs();
        if area2 < 16.0 {
            return true;
        }
    }
    false
}

/// Solves 8-DOF homography `H` (row-major 3x3 with h[8]=1.0) via 8x8 Gaussian elimination.
fn solve_homography(src: &[(f64, f64); 4], dst: &[(f64, f64); 4]) -> Option<[f64; 9]> {
    let mut a = [[0.0f64; 9]; 8];
    for i in 0..4 {
        let (x, y) = src[i];
        let (u, v) = dst[i];
        a[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u];
        a[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v];
    }

    for col in 0..8 {
        let mut pivot_row = col;
        let mut max_val = a[col][col].abs();
        for r in (col + 1)..8 {
            if a[r][col].abs() > max_val {
                max_val = a[r][col].abs();
                pivot_row = r;
            }
        }
        if max_val < 1e-9 {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
        }
        let piv = a[col][col];
        for c in col..9 {
            a[col][c] /= piv;
        }
        for r in 0..8 {
            if r == col { continue; }
            let factor = a[r][col];
            for c in col..9 {
                a[r][c] -= factor * a[col][c];
            }
        }
    }

    Some([
        a[0][8], a[1][8], a[2][8],
        a[3][8], a[4][8], a[5][8],
        a[6][8], a[7][8], 1.0,
    ])
}

/// Serializes keypoints into a compact byte vector (`[count: u16 LE][records...]`).
pub fn serialize_keypoints(kps: &[OrbKeypoint], max_bytes: usize) -> Result<Vec<u8>, PrismError> {
    let max_fit = max_bytes.saturating_sub(2) / KEYPOINT_RECORD_BYTES;
    let count = kps.len().min(max_fit).min(u16::MAX as usize);
    let mut out = Vec::with_capacity(2 + count * KEYPOINT_RECORD_BYTES);
    out.extend_from_slice(&(count as u16).to_le_bytes());
    for kp in &kps[..count] {
        out.extend_from_slice(&kp.x.to_le_bytes());
        out.extend_from_slice(&kp.y.to_le_bytes());
        out.extend_from_slice(&kp.descriptor);
    }
    Ok(out)
}

/// Deserializes keypoints from a compact byte slice.
pub fn deserialize_keypoints(bytes: &[u8]) -> Result<Vec<OrbKeypoint>, PrismError> {
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    if bytes.len() < 2 {
        return Err(PrismError::SerializationError("keypoint buffer truncated"));
    }
    let count = u16::from_le_bytes([bytes[0], bytes[1]]) as usize;
    let expected = 2 + count * KEYPOINT_RECORD_BYTES;
    if bytes.len() < expected {
        return Err(PrismError::SerializationError("keypoint record length mismatch"));
    }
    let mut kps = Vec::with_capacity(count);
    for i in 0..count {
        let off = 2 + i * KEYPOINT_RECORD_BYTES;
        let x = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
        let y = u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]);
        let mut descriptor = [0u8; 32];
        descriptor.copy_from_slice(&bytes[off + 4..off + 36]);
        kps.push(OrbKeypoint { x, y, descriptor });
    }
    Ok(kps)
}

/// Merges two keypoint sets, deduplicating near-identical descriptors, up to `max_keypoints`.
pub fn merge_keypoint_sets(
    base: &[OrbKeypoint],
    incoming: &[OrbKeypoint],
    max_keypoints: usize,
) -> Vec<OrbKeypoint> {
    let mut merged = base.to_vec();
    for kp in incoming {
        if merged.len() >= max_keypoints {
            break;
        }
        let is_duplicate = merged
            .iter()
            .any(|existing| descriptor_distance(&existing.descriptor, &kp.descriptor) < 24);
        if !is_duplicate {
            merged.push(kp.clone());
        }
    }
    merged.truncate(max_keypoints);
    merged
}
