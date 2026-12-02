//! Stage 2: 384-bit Color-Aware Global Frequency Hash (Y 2D DWT + Cb/Cr DCT + Keyed Projections).

use crate::crypto::DeterministicRng;
use crate::sanitizer::{RgbImage, CANONICAL_FREQ_DIM};

pub const GLOBAL_HASH_BYTES: usize = 48; // 384 bits
pub const GLOBAL_HASH_BITS: usize = 384;

/// Computes the 384-bit (48-byte) global frequency hash from the 256x256 Branch B image.
pub fn compute_global_hash(
    img: &RgbImage,
    secret_seed: Option<&[u8]>,
    key_epoch: u32,
) -> [u8; GLOBAL_HASH_BYTES] {
    debug_assert_eq!(img.width as usize, CANONICAL_FREQ_DIM);
    debug_assert_eq!(img.height as usize, CANONICAL_FREQ_DIM);

    let n = CANONICAL_FREQ_DIM * CANONICAL_FREQ_DIM;
    let mut y_plane = vec![0.0f32; n];
    let mut cb_plane = vec![0.0f32; n];
    let mut cr_plane = vec![0.0f32; n];

    // BT.601 sRGB -> YCbCr
    for i in 0..n {
        let r = img.data[i * 3] as f32;
        let g = img.data[i * 3 + 1] as f32;
        let b = img.data[i * 3 + 2] as f32;
        y_plane[i] = 0.299 * r + 0.587 * g + 0.114 * b;
        cb_plane[i] = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b;
        cr_plane[i] = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b;
    }

    // 1. Y Channel: 2D Haar DWT down to 16x16 LL sub-band (256 coefficients -> 256 bits)
    let mut y_ll = haar_dwt_to_16x16(&y_plane, CANONICAL_FREQ_DIM);

    // 2. Cb & Cr Channels: downsample to 32x32 and extract 64 low-frequency DCT AC coefficients each
    let mut cb_coeffs = dct_64_ac(&downsample_to_32x32(&cb_plane, CANONICAL_FREQ_DIM));
    let mut cr_coeffs = dct_64_ac(&downsample_to_32x32(&cr_plane, CANONICAL_FREQ_DIM));

    // Optional Stage 4: Keyed projections (permutes & sign-randomizes sub-band coefficients)
    if let Some(seed) = secret_seed {
        if !seed.is_empty() {
            let mut rng = DeterministicRng::from_seed(seed, key_epoch);
            apply_keyed_projection(&mut y_ll, &mut rng);
            apply_keyed_projection(&mut cb_coeffs, &mut rng);
            apply_keyed_projection(&mut cr_coeffs, &mut rng);
        }
    }

    let mut out = [0u8; GLOBAL_HASH_BYTES];
    pack_median_bits(&y_ll, &mut out[0..32]);
    pack_median_bits(&cb_coeffs, &mut out[32..40]);
    pack_median_bits(&cr_coeffs, &mut out[40..48]);
    out
}

/// 4-level 2D Haar DWT on a 256x256 plane, returning the 16x16 LL sub-band (256 values).
fn haar_dwt_to_16x16(plane: &[f32], size: usize) -> Vec<f32> {
    let mut cur = plane.to_vec();
    let mut dim = size;

    while dim > 16 {
        let half = dim / 2;
        let mut next = vec![0.0f32; half * half];
        // Separable 2D Haar LL pass: average of each 2x2 block scaled by 0.5
        for y in 0..half {
            let r0 = (2 * y) * dim;
            let r1 = (2 * y + 1) * dim;
            for x in 0..half {
                let c0 = 2 * x;
                let ll = 0.5 * (cur[r0 + c0] + cur[r0 + c0 + 1] + cur[r1 + c0] + cur[r1 + c0 + 1]);
                next[y * half + x] = ll;
            }
        }
        cur = next;
        dim = half;
    }
    cur
}

/// Downsamples a 256x256 plane to 32x32 via 8x8 box averaging.
fn downsample_to_32x32(plane: &[f32], size: usize) -> [f32; 32 * 32] {
    let mut out = [0.0f32; 32 * 32];
    let block = size / 32;
    let inv = 1.0 / ((block * block) as f32);
    for by in 0..32 {
        for bx in 0..32 {
            let mut sum = 0.0f32;
            for dy in 0..block {
                let row = (by * block + dy) * size + bx * block;
                for dx in 0..block {
                    sum += plane[row + dx];
                }
            }
            out[by * 32 + bx] = sum * inv;
        }
    }
    out
}

/// Computes a 32x32 2D DCT on low-frequency 9x9 region and returns 64 AC coefficients (skipping DC).
fn dct_64_ac(grid: &[f32; 32 * 32]) -> Vec<f32> {
    const N: usize = 32;
    const K: usize = 9; // 9x9 = 81 low-freq coeffs; skip (0,0) and take first 64 AC in zig-zag/row order

    let mut cos_tbl = [[0.0f32; N]; K];
    for u in 0..K {
        for x in 0..N {
            cos_tbl[u][x] = (((2 * x + 1) as f32) * (u as f32) * core::f32::consts::PI / (2.0 * N as f32)).cos();
        }
    }

    // Separable 1D DCT along rows for u in 0..K
    let mut tmp = [0.0f32; N * K];
    for y in 0..N {
        for u in 0..K {
            let mut s = 0.0f32;
            for x in 0..N {
                s += grid[y * N + x] * cos_tbl[u][x];
            }
            tmp[y * K + u] = s;
        }
    }

    // Separable 1D DCT along columns for v in 0..K
    let mut coeffs = Vec::with_capacity(64);
    'outer: for v in 0..K {
        for u in 0..K {
            if u == 0 && v == 0 {
                continue; // skip DC
            }
            let mut s = 0.0f32;
            for y in 0..N {
                s += tmp[y * K + u] * cos_tbl[v][y];
            }
            coeffs.push(s);
            if coeffs.len() == 64 {
                break 'outer;
            }
        }
    }
    coeffs
}

/// Keyed orthogonal-like mixing: pairs and permutes coefficients with random sign flips.
fn apply_keyed_projection(coeffs: &mut [f32], rng: &mut DeterministicRng) {
    let n = coeffs.len();
    let mut perm: Vec<usize> = (0..n).collect();
    rng.shuffle(&mut perm);
    let orig = coeffs.to_vec();
    for i in 0..n {
        let a = orig[perm[i]];
        let b = orig[perm[(i + 1) % n]];
        let sign = if (rng.next_u32() & 1) == 0 { 1.0 } else { -1.0 };
        coeffs[i] = sign * (a + 0.5 * b);
    }
}

/// Thresholds coefficients relative to their median and packs bits into `out`.
fn pack_median_bits(coeffs: &[f32], out: &mut [u8]) {
    let mut sorted = coeffs.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mid = sorted.len() / 2;
    let median = if sorted.len() % 2 == 0 {
        0.5 * (sorted[mid - 1] + sorted[mid])
    } else {
        sorted[mid]
    };

    out.fill(0);
    for (idx, &val) in coeffs.iter().enumerate() {
        if val > median {
            out[idx >> 3] |= 1u8 << (7 - (idx & 7));
        }
    }
}

/// Computes exact Hamming distance between two 384-bit global hashes.
#[inline]
pub fn hamming_distance(a: &[u8; GLOBAL_HASH_BYTES], b: &[u8; GLOBAL_HASH_BYTES]) -> u32 {
    let mut dist = 0u32;
    for i in (0..GLOBAL_HASH_BYTES).step_by(8) {
        let wa = u64::from_ne_bytes(a[i..i + 8].try_into().unwrap());
        let wb = u64::from_ne_bytes(b[i..i + 8].try_into().unwrap());
        dist += (wa ^ wb).count_ones();
    }
    dist
}

/// Computes normalized global similarity in `[0.0, 1.0]`.
#[inline]
pub fn global_similarity(a: &[u8; GLOBAL_HASH_BYTES], b: &[u8; GLOBAL_HASH_BYTES]) -> f32 {
    let d = hamming_distance(a, b);
    1.0 - (d as f32 / GLOBAL_HASH_BITS as f32)
}

/// Computes per-channel similarity `(y_sim, cb_sim, cr_sim)`.
pub fn channel_similarities(a: &[u8; GLOBAL_HASH_BYTES], b: &[u8; GLOBAL_HASH_BYTES]) -> (f32, f32, f32) {
    let y_d: u32 = (0..32).map(|i| (a[i] ^ b[i]).count_ones()).sum();
    let cb_d: u32 = (32..40).map(|i| (a[i] ^ b[i]).count_ones()).sum();
    let cr_d: u32 = (40..48).map(|i| (a[i] ^ b[i]).count_ones()).sum();
    (
        1.0 - (y_d as f32 / 256.0),
        1.0 - (cb_d as f32 / 64.0),
        1.0 - (cr_d as f32 / 64.0),
    )
}
