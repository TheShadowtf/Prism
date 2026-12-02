//! Stage 1: Input bounds, low-entropy rejection, border auto-crop, and dual-branch sanitization.

use crate::error::PrismError;

pub const MIN_IMAGE_DIM: u32 = 16;
pub const MAX_IMAGE_DIM: u32 = 16_384;
pub const CANONICAL_FREQ_DIM: usize = 256;
pub const MAX_GEOM_DIM: u32 = 512;
/// Minimum luminance variance required to accept an image (rejects flat/blank frames).
pub const MIN_LUMINANCE_VARIANCE: u32 = 12;

/// An RGB image buffer (3 bytes per pixel: R, G, B).
#[derive(Debug, Clone)]
pub struct RgbImage {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

/// Dual-branch output from Stage 1 sanitization.
#[derive(Debug, Clone)]
pub struct SanitizedBranches {
    /// Branch A: Border-cropped, proportionally scaled (max 512px), unblurred sRGB for ORB.
    pub geometry: RgbImage,
    /// Branch B: Canonical 256x256, 3x3 median-filtered, 8x8 block-DCT quantized sRGB for DWT/DCT.
    pub frequency: RgbImage,
}

/// Validates input dimensions/buffer and runs Stage 1 dual-branch sanitization.
pub fn sanitize_srgb(
    pixels: &[u8],
    width: u32,
    height: u32,
) -> Result<SanitizedBranches, PrismError> {
    if width < MIN_IMAGE_DIM || height < MIN_IMAGE_DIM || width > MAX_IMAGE_DIM || height > MAX_IMAGE_DIM {
        return Err(PrismError::InvalidDimensions { width, height });
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or(PrismError::InvalidDimensions { width, height })?;
    if pixels.len() != expected {
        return Err(PrismError::BufferSizeMismatch {
            expected,
            actual: pixels.len(),
        });
    }

    // Check global luminance variance before cropping to reject blank/flat frames.
    let variance = compute_luma_variance(pixels, width, height);
    if variance < MIN_LUMINANCE_VARIANCE {
        return Err(PrismError::LowEntropy { variance });
    }

    // Auto-crop solid borders & letterboxing.
    let cropped = auto_crop_borders(pixels, width, height);
    let crop_var = compute_luma_variance(&cropped.data, cropped.width, cropped.height);
    if crop_var < MIN_LUMINANCE_VARIANCE {
        return Err(PrismError::LowEntropy { variance: crop_var });
    }

    // Branch A (Geometry): preserve sharp corners, cap max dimension at 512px.
    let max_d = cropped.width.max(cropped.height);
    let geometry = if max_d > MAX_GEOM_DIM {
        let scale = MAX_GEOM_DIM as f32 / max_d as f32;
        let nw = ((cropped.width as f32 * scale).round() as u32).max(MIN_IMAGE_DIM);
        let nh = ((cropped.height as f32 * scale).round() as u32).max(MIN_IMAGE_DIM);
        resize_bilinear(&cropped, nw, nh)
    } else {
        cropped.clone()
    };

    // Branch B (Frequency): 256x256 -> 3x3 median filter -> 8x8 block-DCT quantization (Q75-eq).
    let resized = resize_bilinear(&cropped, CANONICAL_FREQ_DIM as u32, CANONICAL_FREQ_DIM as u32);
    // Periodic-line overlays (grid/mesh filters) survive a 3x3 median when the
    // lines are ~2 px wide and leak into the Haar LL2 band (pitch ~ cell size),
    // flipping whole runs of hash bits. When a crossing thin-line grid is
    // detected, a 5x5 morphological filter (min for bright lines, max for dark)
    // erases the lattice — intersections included, where medians get polluted —
    // and the normal 3x3 + Q75 pipeline continues on the repaired image.
    // Detection is structure-gated (bimodal strong+quiet rows AND columns) so
    // grain, pixelation edges, scanlines, UI text, and plain photos never
    // trigger it.
    let frequency = if let Some(bright_grid) = detect_grid_overlay(&resized) {
        if std::env::var("PRISM_GRID_DEBUG").is_ok() {
            eprintln!(
                "[grid] {}x{} overlay detected (bright={}) -> morph repair",
                resized.width,
                resized.height,
                bright_grid
            );
        }
        let repaired = morph_filter_5x5(&resized, !bright_grid);
        block_dct_quantize_q75(&median_filter_3x3(&repaired))
    } else {
        let median = median_filter_3x3(&resized);
        block_dct_quantize_q75(&median)
    };

    Ok(SanitizedBranches { geometry, frequency })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(w: u32, h: u32, v: u8) -> RgbImage {
        RgbImage { width: w, height: h, data: vec![v; (w * h * 3) as usize] }
    }

    fn draw_grid(img: &mut RgbImage, pitch: u32, width: u32, v: u8) {
        let w = img.width as usize;
        for y in 0..img.height as usize {
            for x in 0..img.width as usize {
                let on_line = (x % pitch as usize) < width as usize
                    || (y % pitch as usize) < width as usize;
                if on_line {
                    let i = (y * w + x) * 3;
                    img.data[i] = v;
                    img.data[i + 1] = v;
                    img.data[i + 2] = v;
                }
            }
        }
    }

    #[test]
    fn grid_overlay_is_detected() {
        // mid-gray textured background + white 2px grid every 16px (like the attack)
        let mut img = solid(256, 256, 110);
        draw_grid(&mut img, 16, 2, 245);
        assert!(
            matches!(detect_grid_overlay(&img), Some(true)),
            "crossing bright grid overlay must be detected"
        );
    }

    #[test]
    fn plain_and_grain_images_are_not_detected() {
        // soft gradient background (no thin lines)
        let mut plain = solid(256, 256, 110);
        for y in 0..256usize {
            for x in 0..256usize {
                let i = (y * 256 + x) * 3;
                let v = (40 + ((x / 16) ^ (y / 16)) * 20) as u8;
                plain.data[i] = v;
                plain.data[i + 1] = v.saturating_add(10);
                plain.data[i + 2] = v.saturating_add(20);
            }
        }
        assert!(detect_grid_overlay(&plain).is_none(), "plain content must not be flagged");

        // dense uniform grain: many deviating pixels but no bimodal line structure
        let mut grain = plain.clone();
        let mut s = 0x9E37u64;
        for i in 0..grain.data.len() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            grain.data[i] = grain.data[i].wrapping_add(((s >> 33) % 60) as i32 as u8);
        }
        assert!(detect_grid_overlay(&grain).is_none(), "uniform grain must not be flagged");
    }

    #[test]
    fn scanlines_single_axis_are_not_detected() {
        let mut img = solid(256, 256, 120);
        for y in (0..256usize).step_by(4) {
            for x in 0..256 {
                let i = (y * 256 + x) * 3;
                img.data[i] = img.data[i].saturating_sub(60);
                img.data[i + 1] = img.data[i + 1].saturating_sub(60);
                img.data[i + 2] = img.data[i + 2].saturating_sub(60);
            }
        }
        assert!(detect_grid_overlay(&img).is_none(), "single-axis lines must not be flagged");
    }

}

/// Luma deviation from the 5x5 median background that marks a thin-line pixel.
const GRID_LINE_RESIDUAL: i32 = 16;

/// Luminance plane (BT.601 integer approximation).
fn luma_plane(data: &[u8]) -> Vec<u8> {
    data.chunks_exact(3)
        .map(|p| rgb_to_luma(p[0], p[1], p[2]) as u8)
        .collect()
}

/// Median of the (2r+1)^2 clamped window around (x, y) in a single-channel plane.
pub fn plane_median(src: &[u8], w: usize, h: usize, x: usize, y: usize, r: usize) -> u8 {
    debug_assert!(r >= 1 && r <= 2);
    let mut win = [0u8; 25];
    let mut n = 0usize;
    for dy in -(r as isize)..=(r as isize) {
        let yy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
        for dx in -(r as isize)..=(r as isize) {
            let xx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
            win[n] = src[yy * w + xx];
            n += 1;
        }
    }
    win[..n].sort_unstable();
    win[n / 2]
}

/// Detects a crossing thin-line grid overlay (photo-grid / mesh filters).
///
/// A pixel is a "line pixel" when it deviates strongly from its 5x5 median
/// background. Single edges or block boundaries do not qualify — their 5x5
/// window is majority-own-side, so the median tracks the pixel. The pattern is
/// only accepted as a grid when BOTH axes show many strong (>= 50% line pixels)
/// lines AND many quiet (< 10%) background lines — the bimodality that
/// distinguishes a periodic grid from film grain (uniform), scanlines
/// (single-axis), text/UI content (partial rows), and plain photos.
/// Detects a crossing thin-line grid overlay. Returns `Some(bright_dominant)`
/// when a grid is present (`true` = bright lines, e.g. white mesh; `false` =
/// dark lines), `None` otherwise.
pub fn detect_grid_overlay(img: &RgbImage) -> Option<bool> {
    const GRID_RESIDUAL: i32 = GRID_LINE_RESIDUAL;
    const MIN_STRONG_LINES: usize = 6;
    const MIN_QUIET_LINES: usize = 24;

    let w = img.width as usize;
    let h = img.height as usize;
    if w < 32 || h < 32 {
        return None;
    }
    let luma = luma_plane(&img.data);

    let mut row_line = vec![0u32; h];
    let mut col_line = vec![0u32; w];
    let (mut bright, mut dark) = (0u64, 0u64);
    for y in 0..h {
        for x in 0..w {
            let v = luma[y * w + x] as i32;
            let m5 = plane_median(&luma, w, h, x, y, 2) as i32;
            if v - m5 > GRID_RESIDUAL {
                row_line[y] += 1;
                col_line[x] += 1;
                bright += 1;
            } else if m5 - v > GRID_RESIDUAL {
                row_line[y] += 1;
                col_line[x] += 1;
                dark += 1;
            }
        }
    }

    let (mut strong_rows, mut quiet_rows) = (0usize, 0usize);
    for &c in &row_line {
        // Background rows of a cross grid still carry the perpendicular lines'
        // pixels (~line density), so quiet tolerance must exceed that (~12-15%).
        if c as usize * 2 >= w {
            strong_rows += 1;
        } else if c as usize * 5 <= w {
            quiet_rows += 1;
        }
    }
    let (mut strong_cols, mut quiet_cols) = (0usize, 0usize);
    for &c in &col_line {
        if c as usize * 2 >= h {
            strong_cols += 1;
        } else if c as usize * 5 <= h {
            quiet_cols += 1;
        }
    }
    let is_grid = strong_rows >= MIN_STRONG_LINES
        && strong_cols >= MIN_STRONG_LINES
        && quiet_rows >= MIN_QUIET_LINES
        && quiet_cols >= MIN_QUIET_LINES;
    if is_grid {
        Some(bright >= dark)
    } else {
        None
    }
}

/// 5x5 morphological filter per RGB channel: minimum (erodes bright thin
/// structures — removes bright line overlays, intersections included) or
/// maximum (removes dark line overlays). Cheap folds, no sort.
fn morph_filter_5x5(src: &RgbImage, use_max: bool) -> RgbImage {
    let w = src.width as usize;
    let h = src.height as usize;
    let mut out = vec![0u8; w * h * 3];

    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                let mut acc = if use_max { 0u8 } else { u8::MAX };
                for dy in -2isize..=2 {
                    let yy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                    for dx in -2isize..=2 {
                        let xx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                        let v = src.data[(yy * w + xx) * 3 + c];
                        acc = if use_max { acc.max(v) } else { acc.min(v) };
                    }
                }
                out[(y * w + x) * 3 + c] = acc;
            }
        }
    }
    RgbImage { width: src.width, height: src.height, data: out }
}

#[inline]
fn rgb_to_luma(r: u8, g: u8, b: u8) -> u32 {
    // BT.601 integer approximation: (77*R + 150*G + 29*B) >> 8
    (77 * (r as u32) + 150 * (g as u32) + 29 * (b as u32)) >> 8
}

fn compute_luma_variance(pixels: &[u8], width: u32, height: u32) -> u32 {
    let step = (((width * height) / 4096).max(1) as usize) | 1;
    let mut count: u64 = 0;
    let mut sum: u64 = 0;
    let mut sum_sq: u64 = 0;

    let mut i = 0usize;
    let total_px = (width as usize) * (height as usize);
    while i < total_px {
        let off = i * 3;
        let y = rgb_to_luma(pixels[off], pixels[off + 1], pixels[off + 2]) as u64;
        sum += y;
        sum_sq += y * y;
        count += 1;
        i += step;
    }
    if count == 0 {
        return 0;
    }
    let mean_sq = (sum * sum) / (count * count);
    let ex2 = sum_sq / count;
    ex2.saturating_sub(mean_sq) as u32
}

/// Scans inward from all 4 edges to strip uniform borders/letterboxing.
fn auto_crop_borders(pixels: &[u8], width: u32, height: u32) -> RgbImage {
    let w = width as usize;
    let h = height as usize;
    const BORDER_VAR_THRESH: u32 = 18;

    let row_is_uniform = |y: usize| -> bool {
        let row_off = y * w * 3;
        let mut s = [0, w / 4, w / 2, (3 * w) / 4, w - 1].map(|sx| {
            let p = row_off + sx * 3;
            rgb_to_luma(pixels[p], pixels[p + 1], pixels[p + 2])
        });
        s.sort_unstable();
        let base = s[2];
        let mut outliers = 0usize;
        for x in 0..w {
            let p = row_off + x * 3;
            let l = rgb_to_luma(pixels[p], pixels[p + 1], pixels[p + 2]);
            if l.abs_diff(base) > BORDER_VAR_THRESH {
                outliers += 1;
            }
        }
        outliers * 16 <= w // <= 6.25% noisy pixels allowed in a uniform border
    };

    let col_is_uniform = |x: usize, top: usize, bottom: usize| -> bool {
        let ch = bottom - top + 1;
        let mut s = [top, top + ch / 4, top + ch / 2, top + (3 * ch) / 4, bottom].map(|sy| {
            let p = (sy * w + x) * 3;
            rgb_to_luma(pixels[p], pixels[p + 1], pixels[p + 2])
        });
        s.sort_unstable();
        let base = s[2];
        let mut outliers = 0usize;
        for y in top..=bottom {
            let p = (y * w + x) * 3;
            let l = rgb_to_luma(pixels[p], pixels[p + 1], pixels[p + 2]);
            if l.abs_diff(base) > BORDER_VAR_THRESH {
                outliers += 1;
            }
        }
        outliers * 16 <= ch
    };

    let max_crop_y = (h * 3) / 8;
    let max_crop_x = (w * 3) / 8;

    let mut top = 0usize;
    while top < max_crop_y && row_is_uniform(top) {
        top += 1;
    }
    let mut bottom = h - 1;
    while bottom > top + (h / 4) && (h - 1 - bottom) < max_crop_y && row_is_uniform(bottom) {
        bottom -= 1;
    }

    let mut left = 0usize;
    while left < max_crop_x && col_is_uniform(left, top, bottom) {
        left += 1;
    }
    let mut right = w - 1;
    while right > left + (w / 4) && (w - 1 - right) < max_crop_x && col_is_uniform(right, top, bottom) {
        right -= 1;
    }

    let cw = right - left + 1;
    let ch = bottom - top + 1;
    if cw < MIN_IMAGE_DIM as usize || ch < MIN_IMAGE_DIM as usize {
        return RgbImage {
            width,
            height,
            data: pixels.to_vec(),
        };
    }

    let mut out = Vec::with_capacity(cw * ch * 3);
    for y in top..=bottom {
        let start = (y * w + left) * 3;
        out.extend_from_slice(&pixels[start..start + cw * 3]);
    }
    RgbImage {
        width: cw as u32,
        height: ch as u32,
        data: out,
    }
}

/// Deterministic bilinear resize for sRGB images.
pub fn resize_bilinear(src: &RgbImage, dst_w: u32, dst_h: u32) -> RgbImage {
    let sw = src.width as usize;
    let sh = src.height as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let mut out = vec![0u8; dw * dh * 3];

    if sw == dw && sh == dh {
        out.copy_from_slice(&src.data);
        return RgbImage { width: dst_w, height: dst_h, data: out };
    }

    // Use 16.16 fixed-point coordinates for bit-exact cross-platform determinism.
    let x_ratio = (((sw - 1) as u64) << 16) / (dw.max(1) as u64);
    let y_ratio = (((sh - 1) as u64) << 16) / (dh.max(1) as u64);

    for dy in 0..dh {
        let sy_fp = (dy as u64) * y_ratio;
        let y0 = (sy_fp >> 16) as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = (sy_fp & 0xFFFF) as u64;
        let inv_wy = 65536 - wy;

        for dx in 0..dw {
            let sx_fp = (dx as u64) * x_ratio;
            let x0 = (sx_fp >> 16) as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = (sx_fp & 0xFFFF) as u64;
            let inv_wx = 65536 - wx;

            let p00 = (y0 * sw + x0) * 3;
            let p10 = (y0 * sw + x1) * 3;
            let p01 = (y1 * sw + x0) * 3;
            let p11 = (y1 * sw + x1) * 3;
            let dst_idx = (dy * dw + dx) * 3;

            let w00 = (inv_wx * inv_wy) >> 16;
            let w10 = (wx * inv_wy) >> 16;
            let w01 = (inv_wx * wy) >> 16;
            let w11 = (wx * wy) >> 16;

            for c in 0..3 {
                let val = (src.data[p00 + c] as u64) * w00
                    + (src.data[p10 + c] as u64) * w10
                    + (src.data[p01 + c] as u64) * w01
                    + (src.data[p11 + c] as u64) * w11;
                out[dst_idx + c] = ((val + 32768) >> 16).min(255) as u8;
            }
        }
    }
    RgbImage { width: dst_w, height: dst_h, data: out }
}

/// Horizontally mirrors a canonical sRGB pixel buffer (`width * height * 3`).
pub fn flip_horizontal_srgb(pixels: &[u8], width: u32, height: u32) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let mut out = vec![0u8; w * h * 3];
    for y in 0..h {
        let row = y * w * 3;
        for x in 0..w {
            let src = row + x * 3;
            let dst = row + (w - 1 - x) * 3;
            out[dst..dst + 3].copy_from_slice(&pixels[src..src + 3]);
        }
    }
    out
}

/// Color-inverts (negative) a canonical sRGB pixel buffer (`255 - p`).
pub fn invert_srgb(pixels: &[u8]) -> Vec<u8> {
    pixels.iter().map(|&b| 255 - b).collect()
}

/// Applies an affine scale + horizontal shear `(sx, sy, shear_x)` around the image center
/// for ASIFT-lite perspective/aspect simulation.
pub fn affine_tilt_srgb(
    pixels: &[u8],
    width: u32,
    height: u32,
    sx: f32,
    sy: f32,
    shear_x: f32,
) -> (u32, u32, Vec<u8>) {
    let sw = width as usize;
    let sh = height as usize;
    let dw = ((sw as f32 * sx).round() as u32).clamp(MIN_IMAGE_DIM, MAX_GEOM_DIM);
    let dh = ((sh as f32 * sy).round() as u32).clamp(MIN_IMAGE_DIM, MAX_GEOM_DIM);
    let mut out = vec![0u8; (dw as usize) * (dh as usize) * 3];

    let scx = (sw as f32) * 0.5;
    let scy = (sh as f32) * 0.5;
    let dcx = (dw as f32) * 0.5;
    let dcy = (dh as f32) * 0.5;
    let inv_sx = 1.0 / sx.max(0.1);
    let inv_sy = 1.0 / sy.max(0.1);

    for dy in 0..(dh as usize) {
        let ny = (dy as f32 - dcy) * inv_sy;
        let src_y = scy + ny;
        if src_y < 0.0 || src_y >= (sh - 1) as f32 {
            continue;
        }
        let y0 = src_y.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = src_y - y0 as f32;

        for dx in 0..(dw as usize) {
            let nx = (dx as f32 - dcx) * inv_sx - shear_x * ny;
            let src_x = scx + nx;
            if src_x < 0.0 || src_x >= (sw - 1) as f32 {
                continue;
            }
            let x0 = src_x.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = src_x - x0 as f32;

            let p00 = (y0 * sw + x0) * 3;
            let p10 = (y0 * sw + x1) * 3;
            let p01 = (y1 * sw + x0) * 3;
            let p11 = (y1 * sw + x1) * 3;
            let dst = (dy * (dw as usize) + dx) * 3;

            let w00 = (1.0 - wx) * (1.0 - wy);
            let w10 = wx * (1.0 - wy);
            let w01 = (1.0 - wx) * wy;
            let w11 = wx * wy;
            for c in 0..3 {
                let v = pixels[p00 + c] as f32 * w00
                    + pixels[p10 + c] as f32 * w10
                    + pixels[p01 + c] as f32 * w01
                    + pixels[p11 + c] as f32 * w11;
                out[dst + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    (dw, dh, out)
}

/// 3x3 non-linear 2D median filter per RGB channel to remove salt-and-pepper/single-pixel noise.
pub fn median_filter_3x3(src: &RgbImage) -> RgbImage {
    let w = src.width as usize;
    let h = src.height as usize;
    let mut out = vec![0u8; w * h * 3];

    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y2 = (y + 1).min(h - 1);
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            let x2 = (x + 1).min(w - 1);
            let dst = (y * w + x) * 3;

            for c in 0..3 {
                let mut win = [
                    src.data[(y0 * w + x0) * 3 + c],
                    src.data[(y0 * w + x) * 3 + c],
                    src.data[(y0 * w + x2) * 3 + c],
                    src.data[(y * w + x0) * 3 + c],
                    src.data[(y * w + x) * 3 + c],
                    src.data[(y * w + x2) * 3 + c],
                    src.data[(y2 * w + x0) * 3 + c],
                    src.data[(y2 * w + x) * 3 + c],
                    src.data[(y2 * w + x2) * 3 + c],
                ];
                win.sort_unstable();
                out[dst + c] = win[4];
            }
        }
    }
    RgbImage { width: src.width, height: src.height, data: out }
}

/// Standard JPEG Q~75 luminance quantization table.
const Q75_TABLE: [f32; 64] = [
    8.0, 6.0, 5.0, 8.0, 12.0, 20.0, 26.0, 31.0,
    6.0, 6.0, 7.0, 10.0, 13.0, 29.0, 30.0, 28.0,
    7.0, 7.0, 8.0, 12.0, 20.0, 29.0, 35.0, 28.0,
    7.0, 9.0, 11.0, 15.0, 26.0, 44.0, 40.0, 31.0,
    9.0, 11.0, 19.0, 28.0, 34.0, 55.0, 52.0, 39.0,
    12.0, 18.0, 28.0, 32.0, 41.0, 52.0, 57.0, 46.0,
    25.0, 32.0, 39.0, 44.0, 52.0, 61.0, 60.0, 51.0,
    36.0, 46.0, 48.0, 49.0, 56.0, 50.0, 52.0, 50.0,
];

/// Lightweight 8x8 block-DCT quantization pass (simulates JPEG Q75 without Huffman overhead).
pub fn block_dct_quantize_q75(src: &RgbImage) -> RgbImage {
    let w = src.width as usize;
    let h = src.height as usize;
    let mut out = src.data.clone();

    // Precompute 8x8 DCT cosine basis.
    let mut cos_tbl = [[0.0f32; 8]; 8];
    for k in 0..8 {
        for n in 0..8 {
            cos_tbl[k][n] = (((2 * n + 1) as f32) * (k as f32) * core::f32::consts::PI / 16.0).cos();
        }
    }
    let alpha = |k: usize| -> f32 { if k == 0 { 0.70710677 } else { 1.0 } };

    for by in (0..h).step_by(8) {
        if by + 8 > h { break; }
        for bx in (0..w).step_by(8) {
            if bx + 8 > w { break; }
            for c in 0..3 {
                let mut block = [0.0f32; 64];
                for y in 0..8 {
                    for x in 0..8 {
                        block[y * 8 + x] = src.data[((by + y) * w + (bx + x)) * 3 + c] as f32 - 128.0;
                    }
                }
                // Forward 2D DCT (separable 1D)
                let mut tmp = [0.0f32; 64];
                for y in 0..8 {
                    for u in 0..8 {
                        let mut s = 0.0f32;
                        for x in 0..8 {
                            s += block[y * 8 + x] * cos_tbl[u][x];
                        }
                        tmp[y * 8 + u] = 0.5 * alpha(u) * s;
                    }
                }
                let mut dct = [0.0f32; 64];
                for u in 0..8 {
                    for v in 0..8 {
                        let mut s = 0.0f32;
                        for y in 0..8 {
                            s += tmp[y * 8 + u] * cos_tbl[v][y];
                        }
                        let coeff = 0.5 * alpha(v) * s;
                        let q = Q75_TABLE[v * 8 + u];
                        dct[v * 8 + u] = (coeff / q).round() * q;
                    }
                }
                // Inverse 2D DCT
                for v in 0..8 {
                    for x in 0..8 {
                        let mut s = 0.0f32;
                        for u in 0..8 {
                            s += alpha(u) * dct[v * 8 + u] * cos_tbl[u][x];
                        }
                        tmp[v * 8 + x] = 0.5 * s;
                    }
                }
                for x in 0..8 {
                    for y in 0..8 {
                        let mut s = 0.0f32;
                        for v in 0..8 {
                            s += alpha(v) * tmp[v * 8 + x] * cos_tbl[v][y];
                        }
                        let val = (0.5 * s + 128.0).round().clamp(0.0, 255.0) as u8;
                        out[((by + y) * w + (bx + x)) * 3 + c] = val;
                    }
                }
            }
        }
    }
    RgbImage { width: src.width, height: src.height, data: out }
}
