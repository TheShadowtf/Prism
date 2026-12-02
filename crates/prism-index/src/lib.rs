//! `prism-index`: In-memory Hamming scanner, ORB LSH inverted index, cluster assimilation, and video sequence matching.

use std::collections::HashMap;

use prism_core::compute_signature;
use prism_core::freq_hash::{hamming_distance, GLOBAL_HASH_BYTES};
use prism_core::geom::{merge_keypoint_sets, OrbKeypoint};
use prism_core::sanitizer::resize_bilinear;
use prism_core::triage::{evaluate_triage, TriageReport, TriageTier};
use prism_core::PrismSignature;

pub const MAX_SATELLITES_PER_CLUSTER: usize = 10;
pub const MAX_COMPOSITE_KEYPOINTS: usize = 128;

/// Extracts 4 16-bit LSH bands (stored as `i32` for PostgreSQL `INT`) from a 384-bit hash.
pub fn lsh_bands_i32(hash: &[u8; GLOBAL_HASH_BYTES]) -> [i32; 4] {
    let b1 = u16::from_be_bytes([hash[0], hash[1]]) as i32;
    let b2 = u16::from_be_bytes([hash[12], hash[13]]) as i32;
    let b3 = u16::from_be_bytes([hash[24], hash[25]]) as i32;
    let b4 = u16::from_be_bytes([hash[36], hash[37]]) as i32;
    [b1, b2, b3, b4]
}

/// Computes the bit-wise majority consensus centroid hash across a slice of 384-bit hashes.
pub fn compute_centroid_hash(hashes: &[[u8; GLOBAL_HASH_BYTES]]) -> [u8; GLOBAL_HASH_BYTES] {
    if hashes.is_empty() {
        return [0u8; GLOBAL_HASH_BYTES];
    }
    let threshold = hashes.len() / 2;
    let mut centroid = [0u8; GLOBAL_HASH_BYTES];
    for byte_idx in 0..GLOBAL_HASH_BYTES {
        let mut out_byte = 0u8;
        for bit in 0..8 {
            let mask = 1u8 << (7 - bit);
            let ones = hashes.iter().filter(|h| (h[byte_idx] & mask) != 0).count();
            if ones > threshold {
                out_byte |= mask;
            }
        }
        centroid[byte_idx] = out_byte;
    }
    centroid
}

#[derive(Debug, Clone)]
struct GlobalEntry {
    cluster_id: u64,
    key_epoch: u32,
    hash: [u8; GLOBAL_HASH_BYTES],
}

/// Fast in-memory Path A scanner over packed 48-byte global hashes.
#[derive(Debug, Default)]
pub struct GlobalHashIndex {
    entries: Vec<GlobalEntry>,
}

impl GlobalHashIndex {
    pub fn new() -> Self {
        Self { entries: Vec::new() }
    }

    pub fn insert(&mut self, cluster_id: u64, key_epoch: u32, hash: [u8; GLOBAL_HASH_BYTES]) {
        self.entries.push(GlobalEntry {
            cluster_id,
            key_epoch,
            hash,
        });
    }

    /// Exact Hamming scan returning `(cluster_id, distance)` sorted ascending by distance.
    pub fn search(
        &self,
        query: &[u8; GLOBAL_HASH_BYTES],
        key_epoch: u32,
        max_hamming: u32,
    ) -> Vec<(u64, u32)> {
        let mut hits: Vec<(u64, u32)> = self
            .entries
            .iter()
            .filter(|e| e.key_epoch == key_epoch)
            .filter_map(|e| {
                let d = hamming_distance(query, &e.hash);
                if d <= max_hamming {
                    Some((e.cluster_id, d))
                } else {
                    None
                }
            })
            .collect();
        hits.sort_by_key(|&(_, d)| d);
        hits
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Path B: 8-band 24-bit LSH inverted index over 256-bit ORB descriptors for O(1) crop/rotation retrieval at 500k+ scale.
#[derive(Debug, Default)]
pub struct OrbLshIndex {
    tables: [HashMap<u32, Vec<u64>>; 8],
}

impl OrbLshIndex {
    const MAX_BUCKET_SCAN: usize = 256;

    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn bands(desc: &[u8; 32]) -> [u32; 8] {
        core::array::from_fn(|i| {
            let off = i * 4;
            ((desc[off] as u32) << 16) | ((desc[off + 1] as u32) << 8) | (desc[off + 2] as u32)
        })
    }

    pub fn insert(&mut self, cluster_id: u64, keypoints: &[OrbKeypoint]) {
        for kp in keypoints {
            let b = Self::bands(&kp.descriptor);
            for (t, &band) in b.iter().enumerate() {
                let list = self.tables[t].entry(band).or_default();
                if list.last().copied() != Some(cluster_id) {
                    list.push(cluster_id);
                }
            }
        }
    }

    /// Returns top candidate `cluster_id`s ranked by descriptor-band vote count (normal + inverted).
    pub fn query_candidates(&self, keypoints: &[OrbKeypoint], top_k: usize) -> Vec<u64> {
        let mut votes: HashMap<u64, u32> = HashMap::new();
        for kp in keypoints {
            let b = Self::bands(&kp.descriptor);
            for (t, &band) in b.iter().enumerate() {
                if let Some(clusters) = self.tables[t].get(&band) {
                    for &cid in clusters.iter().take(Self::MAX_BUCKET_SCAN) {
                        *votes.entry(cid).or_insert(0) += 1;
                    }
                }
                // Probe bitwise-inverted 24-bit band for color-negative/inverted images
                let inv_band = (!band) & 0x00FF_FFFF;
                if let Some(clusters) = self.tables[t].get(&inv_band) {
                    for &cid in clusters.iter().take(Self::MAX_BUCKET_SCAN) {
                        *votes.entry(cid).or_insert(0) += 1;
                    }
                }
            }
        }
        let mut ranked: Vec<(u64, u32)> = votes.into_iter().collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1));
        ranked.truncate(top_k);
        ranked.into_iter().map(|(cid, _)| cid).collect()
    }
}

/// A self-assimilating signature cluster.
#[derive(Debug, Clone)]
pub struct SignatureCluster {
    pub cluster_id: u64,
    pub category: String,
    pub key_epoch: u32,
    pub centroid_hash: [u8; GLOBAL_HASH_BYTES],
    pub satellites: Vec<[u8; GLOBAL_HASH_BYTES]>,
    pub composite_keypoints: Vec<OrbKeypoint>,
    pub mirror: Option<([u8; GLOBAL_HASH_BYTES], Vec<OrbKeypoint>)>,
}

/// Combined dual-path index + self-assimilating cluster store.
#[derive(Debug, Default)]
pub struct PrismStore {
    next_id: u64,
    clusters: HashMap<u64, SignatureCluster>,
    global_index: GlobalHashIndex,
    orb_index: OrbLshIndex,
}

impl PrismStore {
    pub fn new() -> Self {
        Self {
            next_id: 1,
            clusters: HashMap::new(),
            global_index: GlobalHashIndex::new(),
            orb_index: OrbLshIndex::new(),
        }
    }

    /// Inserts a new cluster and indexes both its global hash (Path A) and ORB keypoints (Path B).
    pub fn insert_cluster(&mut self, category: impl Into<String>, sig: &PrismSignature) -> u64 {
        self.insert_cluster_inner(category, sig, None)
    }

    /// Inserts a cluster along with its pre-computed horizontally flipped signature for O(1) mirror matching.
    pub fn insert_cluster_with_mirror(
        &mut self,
        category: impl Into<String>,
        sig: &PrismSignature,
        mirror_sig: &PrismSignature,
    ) -> u64 {
        self.insert_cluster_inner(category, sig, Some(mirror_sig))
    }

    fn insert_cluster_inner(
        &mut self,
        category: impl Into<String>,
        sig: &PrismSignature,
        mirror_sig: Option<&PrismSignature>,
    ) -> u64 {
        let id = self.next_id;
        self.next_id += 1;

        self.global_index.insert(id, sig.key_epoch, sig.global_hash);
        self.orb_index.insert(id, &sig.keypoints);

        let mirror = mirror_sig.map(|ms| {
            // Pre-index only the 48-byte flipped global hash; keep OrbLshIndex on unflipped keypoints
            // to avoid 2x LSH bucket crowding.
            self.global_index.insert(id, ms.key_epoch, ms.global_hash);
            (ms.global_hash, ms.keypoints.clone())
        });

        let cluster = SignatureCluster {
            cluster_id: id,
            category: category.into(),
            key_epoch: sig.key_epoch,
            centroid_hash: sig.global_hash,
            satellites: vec![sig.global_hash],
            composite_keypoints: sig.keypoints.clone(),
            mirror,
        };
        self.clusters.insert(id, cluster);
        id
    }

    /// Queries both Path A (Global Hamming <= 38) and Path B (ORB LSH), returning best triage match.
    pub fn query(&self, sig: &PrismSignature) -> Option<(u64, TriageReport)> {
        let mut candidate_ids: Vec<u64> = self
            .global_index
            .search(&sig.global_hash, sig.key_epoch, 38)
            .into_iter()
            .take(16)
            .map(|(cid, _)| cid)
            .collect();

        for cid in self.orb_index.query_candidates(&sig.keypoints, 16) {
            if !candidate_ids.contains(&cid) {
                candidate_ids.push(cid);
            }
        }

        let mut best: Option<(u64, TriageReport)> = None;
        for cid in candidate_ids {
            if let Some(cluster) = self.clusters.get(&cid) {
                if cluster.key_epoch != sig.key_epoch {
                    continue;
                }
                // Score against the NEAREST stored hash (centroid or any
                // satellite), not just the centroid: a majority-vote centroid
                // over heterogeneous variants (crop, rotation, meme, recapture)
                // is a chimera that no single variant resembles anymore, which
                // would silently degrade every hash-path match for the cluster.
                let mut best_hash = cluster.centroid_hash;
                let mut best_d = hamming_distance(&sig.global_hash, &best_hash);
                for s in &cluster.satellites {
                    let d = hamming_distance(&sig.global_hash, s);
                    if d < best_d {
                        best_d = d;
                        best_hash = *s;
                    }
                }
                let mut report = evaluate_triage(
                    &sig.global_hash,
                    &sig.keypoints,
                    &best_hash,
                    &cluster.composite_keypoints,
                );
                if let Some((ref m_hash, ref m_kps)) = cluster.mirror {
                    let m_rep = evaluate_triage(&sig.global_hash, &sig.keypoints, m_hash, m_kps);
                    if (m_rep.tier as u8) < (report.tier as u8)
                        || (m_rep.tier == report.tier
                            && (m_rep.geometry.inliers > report.geometry.inliers
                                || m_rep.global_similarity > report.global_similarity))
                    {
                        report = m_rep;
                    }
                }
                let replace = match &best {
                    None => true,
                    Some((_, prev)) => {
                        (report.tier as u8) < (prev.tier as u8)
                            || (report.tier == prev.tier
                                && (report.geometry.inliers > prev.geometry.inliers
                                    || report.global_similarity > prev.global_similarity))
                    }
                };
                if replace {
                    best = Some((cid, report));
                }
            }
        }
        best
    }

    /// Assimilates a high-confidence variant into an existing cluster (capped at 10 satellites / 128 keypoints).
    pub fn assimilate(&mut self, cluster_id: u64, sig: &PrismSignature) -> bool {
        let Some(cluster) = self.clusters.get_mut(&cluster_id) else {
            return false;
        };
        if cluster.satellites.len() < MAX_SATELLITES_PER_CLUSTER {
            let already_close = cluster
                .satellites
                .iter()
                .any(|s| hamming_distance(s, &sig.global_hash) <= 2);
            if !already_close {
                cluster.satellites.push(sig.global_hash);
                cluster.centroid_hash = compute_centroid_hash(&cluster.satellites);
                self.global_index.insert(cluster_id, sig.key_epoch, sig.global_hash);
            }
        }
        cluster.composite_keypoints = merge_keypoint_sets(
            &cluster.composite_keypoints,
            &sig.keypoints,
            MAX_COMPOSITE_KEYPOINTS,
        );
        self.orb_index.insert(cluster_id, &cluster.composite_keypoints);
        true
    }

    pub fn get_cluster(&self, cluster_id: u64) -> Option<&SignatureCluster> {
        self.clusters.get(&cluster_id)
    }
}

/// A query result that may have come from a sub-region (tile) of a larger image.
#[derive(Debug, Clone)]
pub struct TiledQueryResult {
    pub cluster_id: u64,
    pub report: TriageReport,
    /// Bounding box `[x, y, w, h]` of the matching tile in the query image,
    /// or `None` when the best evidence came from the full-frame query.
    pub region: Option<[u32; 4]>,
    /// Signature of the region that produced the match (used for assimilation).
    pub signature: PrismSignature,
    /// Distinct tiles that matched the same cluster at MEDIUM/HIGH (incl. best).
    pub agreeing_tiles: u32,
    /// Sum of RANSAC inliers across those agreeing tiles.
    pub agreeing_inliers: u32,
}

/// Generates a `grid x grid` set of overlapping tile crops covering the image.
/// Tile side is `tile_frac` of the dimension; with `grid = 3` the positions are
/// left / center / right so adjacent tiles overlap substantially.
pub fn tile_crops(width: u32, height: u32, grid: usize, tile_frac: f32) -> Vec<[u32; 4]> {
    if grid == 0 || width == 0 || height == 0 {
        return Vec::new();
    }
    let tw = (((width as f32) * tile_frac).round() as u32).clamp(16, width);
    let th = (((height as f32) * tile_frac).round() as u32).clamp(16, height);
    if grid == 1 {
        return vec![[0, 0, width, height]];
    }
    let sx = if width > tw { (width - tw) / (grid as u32 - 1) } else { 0 };
    let sy = if height > th { (height - th) / (grid as u32 - 1) } else { 0 };
    let mut out = Vec::with_capacity(grid * grid);
    for r in 0..grid as u32 {
        for c in 0..grid as u32 {
            let x = (c * sx).min(width - tw);
            let y = (r * sy).min(height - th);
            out.push([x, y, tw, th]);
        }
    }
    out
}

/// Dense tiling with 50% overlap between adjacent tiles plus guaranteed
/// right/bottom edge coverage. Every image point sits at most tile/4 from some
/// tile center, so framed sub-images (screenshot panels, collage cells) are
/// always captured near-centered by at least one tile.
/// Dense tiling with 50% overlap between adjacent tiles plus guaranteed
/// right/bottom edge coverage (public for tooling and examples).
pub fn dense_tile_crops(width: u32, height: u32, tile_frac: f32) -> Vec<[u32; 4]> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let tw = (((width as f32) * tile_frac).round() as u32).clamp(16, width);
    let th = (((height as f32) * tile_frac).round() as u32).clamp(16, height);
    let axis = |dim: u32, t: u32| -> Vec<u32> {
        if dim <= t {
            return vec![0];
        }
        let stride = (t / 2).max(1);
        let mut pos: Vec<u32> = Vec::new();
        let mut x = 0u32;
        while x + t <= dim {
            pos.push(x);
            x += stride;
        }
        let last = dim - t;
        if pos.last().copied() != Some(last) {
            pos.push(last);
        }
        pos
    };
    let xs = axis(width, tw);
    let ys = axis(height, th);
    let mut out = Vec::with_capacity(xs.len() * ys.len());
    for &y in &ys {
        for &x in &xs {
            out.push([x, y, tw, th]);
        }
    }
    out
}

/// Crops an sRGB pixel buffer (public for tooling and examples).
pub fn crop_rgb_pixels(pixels: &[u8], width: u32, x: u32, y: u32, cw: u32, ch: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((cw as usize) * (ch as usize) * 3);
    for row in y..(y + ch) {
        let start = ((row as usize) * (width as usize) + x as usize) * 3;
        out.extend_from_slice(&pixels[start..start + (cw as usize) * 3]);
    }
    out
}

/// Sub-region sweep for partial-content matches: collages, screenshot grids,
/// picture-in-picture embeds, and screen recaptures. The query image is tiled
/// on a `grid x grid` layout at each fraction in `tile_fracs` (e.g. `[0.55, 0.34]`
/// for two scales — small sub-images need the finer scale), every tile is signed
/// and queried independently, and the best-scoring tile wins (full evidence, no
/// relaxed thresholds).
///
/// Tiles are signed in parallel on scoped OS threads; low-entropy or undecodable
/// tiles are skipped. Images above `TILE_SOURCE_MAX_DIM` are downscaled first so
/// per-tile cost stays bounded on large screenshots.
pub const TILE_SOURCE_MAX_DIM: u32 = 1024;

pub fn query_tiled(
    store: &PrismStore,
    pixels: &[u8],
    width: u32,
    height: u32,
    secret_seed: Option<&[u8]>,
    key_epoch: u32,
    tile_fracs: &[f32],
) -> Option<TiledQueryResult> {
    let (px, w, h): (std::borrow::Cow<[u8]>, u32, u32) =
        if width.max(height) > TILE_SOURCE_MAX_DIM {
            let scale = TILE_SOURCE_MAX_DIM as f32 / width.max(height) as f32;
            let nw = (((width as f32) * scale).round() as u32).clamp(16, TILE_SOURCE_MAX_DIM);
            let nh = (((height as f32) * scale).round() as u32).clamp(16, TILE_SOURCE_MAX_DIM);
            let src = prism_core::sanitizer::RgbImage {
                width,
                height,
                data: pixels.to_vec(),
            };
            let small = resize_bilinear(&src, nw, nh);
            (std::borrow::Cow::Owned(small.data), nw, nh)
        } else {
            (std::borrow::Cow::Borrowed(pixels), width, height)
        };

    let mut crops: Vec<[u32; 4]> = Vec::new();
    for &frac in tile_fracs {
        crops.extend(dense_tile_crops(w, h, frac));
    }
    if crops.is_empty() {
        return None;
    }
    let tile_debug = std::env::var("PRISM_TILE_DEBUG").is_ok();

    let per_tile: Vec<Option<(u64, TriageReport, PrismSignature)>> = std::thread::scope(|s| {
        let handles: Vec<_> = crops
            .iter()
            .map(|&[x, y, tw, th]| {
                let px = &px[..];
                s.spawn(move || {
                    let crop = crop_rgb_pixels(px, w, x, y, tw, th);
                    let sig = compute_signature(&crop, tw, th, secret_seed, key_epoch).ok()?;
                    let q = store.query(&sig);
                    if tile_debug {
                        eprintln!(
                            "[tile] ({x},{y},{tw},{th}) -> {:?}",
                            q.as_ref().map(|(c, r)| (
                                c,
                                format!("{:?}", r.tier),
                                format!("{:.1}%", r.global_similarity * 100.0),
                                r.geometry.inliers
                            ))
                        );
                    }
                    q.map(|(cid, rep)| (cid, rep, sig))
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().ok().flatten())
            .collect()
    });

    let mut best: Option<TiledQueryResult> = None;
    // Per-cluster consensus across tiles: two-plus independent regions agreeing
    // on one cluster is materially stronger evidence than any single tile.
    let mut agreeing: HashMap<u64, (u32, u32)> = HashMap::new();
    for (idx, res) in per_tile.into_iter().enumerate() {
        let Some((cluster_id, report, signature)) = res else {
            continue;
        };
        if report.tier as u8 <= TriageTier::MediumConfidence as u8 {
            let e = agreeing.entry(cluster_id).or_insert((0, 0));
            e.0 += 1;
            e.1 += report.geometry.inliers;
        }
        let replace = match &best {
            None => true,
            Some(prev) => {
                (report.tier as u8) < (prev.report.tier as u8)
                    || (report.tier == prev.report.tier
                        && (report.geometry.inliers > prev.report.geometry.inliers
                            || report.global_similarity > prev.report.global_similarity))
            }
        };
        if replace {
            let [x, y, tw, th] = crops[idx];
            best = Some(TiledQueryResult {
                cluster_id,
                report,
                region: Some([x, y, tw, th]),
                signature,
                agreeing_tiles: 0,
                agreeing_inliers: 0,
            });
        }
    }

    if let Some(mut b) = best {
        // Report the region in the ORIGINAL image coordinates, even when the
        // sweep ran on a downscaled copy.
        if let Some([x, y, tw, th]) = b.region {
            let sx = width as f32 / w as f32;
            let sy = height as f32 / h as f32;
            let x2 = ((x as f32 * sx).round() as u32).min(width);
            let y2 = ((y as f32 * sy).round() as u32).min(height);
            let x1 = (((x + tw) as f32 * sx).round() as u32).clamp(x2 + 1, width);
            let y1 = (((y + th) as f32 * sy).round() as u32).clamp(y2 + 1, height);
            b.region = Some([x2, y2, x1 - x2, y1 - y2]);
        }
        if let Some(&(count, inlier_sum)) = agreeing.get(&b.cluster_id) {
            b.agreeing_tiles = count;
            b.agreeing_inliers = inlier_sum;
            // Consensus escalation: several independent sub-regions matching the
            // same cluster with combined geometric evidence is treated as the
            // full-frame HIGH gate. Measured by bench-roc's tile-FPR line.
            if b.report.tier == TriageTier::MediumConfidence && count >= 2 && inlier_sum >= 20 {
                b.report.tier = TriageTier::HighConfidence;
            }
        }
        return Some(b);
    }
    None
}

/// Video Stream Extension: 16-bin luminance histogram scene-change detector + temporal window matcher.
pub struct VideoKeyframeDetector {
    prev_hist: Option<[f32; 16]>,
    scene_threshold: f32,
}

impl VideoKeyframeDetector {
    pub fn new(scene_threshold: f32) -> Self {
        Self {
            prev_hist: None,
            scene_threshold,
        }
    }

    /// Returns `true` if this sRGB frame represents a scene change (or is the first frame).
    pub fn is_keyframe(&mut self, srgb_pixels: &[u8]) -> bool {
        let mut hist = [0.0f32; 16];
        let total = (srgb_pixels.len() / 3).max(1) as f32;
        for px in srgb_pixels.chunks_exact(3) {
            let y = (77 * px[0] as u32 + 150 * px[1] as u32 + 29 * px[2] as u32) >> 8;
            hist[(y >> 4) as usize] += 1.0 / total;
        }
        let emit = match self.prev_hist {
            None => true,
            Some(prev) => {
                let l1: f32 = hist.iter().zip(prev.iter()).map(|(a, b)| (a - b).abs()).sum();
                l1 >= self.scene_threshold
            }
        };
        if emit {
            self.prev_hist = Some(hist);
        }
        emit
    }
}

/// Matches a short query sequence of 384-bit frame hashes against a longer stream via sliding window.
pub fn match_video_sequence(
    query_seq: &[[u8; GLOBAL_HASH_BYTES]],
    stream_seq: &[[u8; GLOBAL_HASH_BYTES]],
    max_frame_hamming: u32,
) -> Option<(usize, f32)> {
    if query_seq.is_empty() || stream_seq.len() < query_seq.len() {
        return None;
    }
    let mut best: Option<(usize, f32)> = None;
    for start in 0..=(stream_seq.len() - query_seq.len()) {
        let mut matched = 0usize;
        for (i, qh) in query_seq.iter().enumerate() {
            if hamming_distance(qh, &stream_seq[start + i]) <= max_frame_hamming {
                matched += 1;
            }
        }
        let ratio = matched as f32 / query_seq.len() as f32;
        if best.map_or(true, |(_, br)| ratio > br) {
            best = Some((start, ratio));
        }
    }
    best.filter(|&(_, r)| r >= 0.70)
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_core::compute_signature;
    use prism_core::triage::TriageTier;

    fn textured_img(w: u32, h: u32) -> Vec<u8> {
        let mut buf = vec![0u8; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 3) as usize;
                let c = (((x / 16) ^ (y / 16)) & 1) as u8;
                let circle = if ((x as i32 - (w as i32 / 2)).pow(2) + (y as i32 - (h as i32 / 2)).pow(2)) < ((w as i32 / 4).pow(2)) {
                    80
                } else {
                    0
                };
                let diag = if (x as i32 - y as i32).abs() < 6 { 120 } else { 0 };
                buf[i] = (40u16 + c as u16 * 140 + diag as u16).min(255) as u8;
                buf[i + 1] = ((y * 220 / h) as u8).saturating_add(circle);
                buf[i + 2] = ((x * 220 / w) as u8).saturating_add(c * 50);
            }
        }
        buf
    }

    #[test]
    fn store_retrieves_and_assimilates() {
        let img = textured_img(256, 256);
        let sig = compute_signature(&img, 256, 256, None, 0).unwrap();

        let mut store = PrismStore::new();
        let cid = store.insert_cluster("TEST_SERIES", &sig);
        let (found_id, report) = store.query(&sig).expect("should find inserted cluster");
        assert_eq!(found_id, cid);
        assert_eq!(report.tier, TriageTier::HighConfidence);
        assert!(store.assimilate(cid, &sig));
    }

    #[test]
    fn bitwise_majority_centroid_works() {
        let mut a = [0u8; GLOBAL_HASH_BYTES];
        let mut b = [0u8; GLOBAL_HASH_BYTES];
        let mut c = [0u8; GLOBAL_HASH_BYTES];
        a[0] = 0b1111_0000;
        b[0] = 0b1100_1100;
        c[0] = 0b1010_0000;
        let centroid = compute_centroid_hash(&[a, b, c]);
        assert_eq!(centroid[0], 0b1110_0000);
    }

    #[test]
    fn tile_crops_stay_in_bounds_and_overlap() {
        let crops = tile_crops(300, 200, 3, 0.55);
        assert_eq!(crops.len(), 9);
        for &[x, y, tw, th] in &crops {
            assert!(x + tw <= 300, "x={} tw={}", x, tw);
            assert!(y + th <= 200, "y={} th={}", y, th);
            assert!(tw >= 100 && th >= 100);
        }
        // left and center tiles must overlap
        let [x0, _, tw0, _] = crops[0];
        let [x1, ..] = crops[1];
        assert!(x0 + tw0 > x1);
    }

    #[test]
    fn tiled_query_finds_cluster_in_half_sized_crop() {
        let full = textured_img(256, 256);
        let sig = compute_signature(&full, 256, 256, None, 0).unwrap();
        let mut store = PrismStore::new();
        let cid = store.insert_cluster("TILE_TEST", &sig);

        // deer occupies the top-left quadrant of a synthetic collage
        let mut collage = vec![24u8; 256 * 256 * 3];
        let tile = crop_rgb_pixels(&full, 256, 0, 0, 128, 128);
        for y in 0..128usize {
            for x in 0..128usize {
                let s = (y * 128 + x) * 3;
                let d = (y * 256 + x) * 3;
                collage[d..d + 3].copy_from_slice(&tile[s..s + 3]);
            }
        }

        let res =
            query_tiled(&store, &collage, 256, 256, None, 0, &[0.55]).expect("tile hit expected");
        assert_eq!(res.cluster_id, cid);
        assert!(res.region.is_some());
    }
}
