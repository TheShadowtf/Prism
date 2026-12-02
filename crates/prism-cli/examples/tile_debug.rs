//! Debug harness: replicate the server sweep on an image against the banned DB.
//! Usage: `cargo run --release -p prism-cli --example tile_debug -- <image>`

use prism_core::compute_signature;
use prism_index::PrismStore;

fn load_srgb(path: &str) -> (u32, u32, Vec<u8>) {
    let img = image::open(path).expect("open failed");
    let rgb = img.to_rgb8();
    (rgb.width(), rgb.height(), rgb.into_raw())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--detect") {
        // --detect <image>: print per-row flagged-pixel fractions of the grid detector
        let (w, h, px) = load_srgb(&args[2]);
        let src = if w.max(h) > 256 {
            let scale = 256f32 / w.max(h) as f32;
            let nw = ((w as f32 * scale).round() as u32).max(16);
            let nh = ((h as f32 * scale).round() as u32).max(16);
            let img = prism_core::sanitizer::RgbImage { width: w, height: h, data: px };
            let s = prism_core::sanitizer::resize_bilinear(&img, nw, nh);
            (s.data, nw as usize, nh as usize)
        } else {
            (px, w as usize, h as usize)
        };
        let luma: Vec<u8> = src
            .0
            .chunks_exact(3)
            .map(|p| ((77 * p[0] as u32 + 150 * p[1] as u32 + 29 * p[2] as u32) >> 8) as u8)
            .collect();
        let (ww, hh) = (src.1, src.2);
        let mut row_frac = vec![0f32; hh];
        for y in 0..hh {
            let mut n = 0u32;
            for x in 0..ww {
                let v = luma[y * ww + x] as i32;
                let m5 = prism_core::sanitizer::plane_median(&luma, ww, hh, x, y, 2) as i32;
                // (same helper the detector uses)
                if (v - m5).abs() > 16 {
                    n += 1;
                }
            }
            row_frac[y] = n as f32 / ww as f32;
        }
        let strong = row_frac.iter().filter(|&&f| f >= 0.5).count();
        println!("{}: {}x{} strong_rows(>=0.5)={}", args[2], ww, hh, strong);
        for (y, f) in row_frac.iter().enumerate() {
            if *f >= 0.3 {
                println!("  row {:3}: {:.2}", y, f);
            }
        }
        return;
    }
    if args.get(1).map(String::as_str) == Some("--dump") {
        // --dump <image> <x> <y> <w> <h> <out.png>
        let (w, h, px) = load_srgb(&args[2]);
        let x: u32 = args[3].parse().unwrap();
        let y: u32 = args[4].parse().unwrap();
        let cw: u32 = args[5].parse().unwrap();
        let ch: u32 = args[6].parse().unwrap();
        let crop = prism_index::crop_rgb_pixels(&px, w, x, y, cw, ch);
        image::save_buffer(&args[7], &crop, cw, ch, image::ExtendedColorType::Rgb8)
            .expect("save failed");
        println!("dumped {}x{} -> {}", cw, ch, args[7]);
        return;
    }
    let path = args.get(1).expect("usage: tile_debug <image>");

    let mut store = PrismStore::new();
    for name in ["alpha", "bravo", "charlie", "delta", "echo"] {
        let p = format!("test_images/banned/{}.jpg", name);
        let (w, h, px) = load_srgb(&p);
        let sig = compute_signature(&px, w, h, None, 0).unwrap();
        store.insert_cluster(format!("BANNED_{}", name.to_uppercase()), &sig);
    }

    let (w, h, px) = load_srgb(&path);
    println!("query {} = {}x{}", path, w, h);

    let full = compute_signature(&px, w, h, None, 0).ok().and_then(|s| store.query(&s));
    println!("full-frame: {:?}", full.as_ref().map(|(c, r)| (c, r.tier, r.global_similarity)));

    let (px, w, h) = if w.max(h) > 1024 {
        let scale = 1024f32 / w.max(h) as f32;
        let nw = ((w as f32 * scale).round() as u32).clamp(16, 1024);
        let nh = ((h as f32 * scale).round() as u32).clamp(16, 1024);
        let src = prism_core::sanitizer::RgbImage { width: w, height: h, data: px };
        let small = prism_core::sanitizer::resize_bilinear(&src, nw, nh);
        (small.data, nw, nh)
    } else {
        (px, w, h)
    };

    let mut crops = Vec::new();
    for &frac in &[0.55f32, 0.34] {
        crops.extend(prism_index::dense_tile_crops(w, h, frac));
    }
    println!("tiles: {}", crops.len());
    for (i, &[x, y, tw, th]) in crops.iter().enumerate() {
        let crop = prism_index::crop_rgb_pixels(&px, w, x, y, tw, th);
        let Ok(sig) = compute_signature(&crop, tw, th, None, 0) else {
            println!("  [{:2}] ({:3},{:3},{:3},{:3}) skip", i, x, y, tw, th);
            continue;
        };
        let q = store.query(&sig);
        println!(
            "  [{:2}] ({:3},{:3},{:3},{:3}) {:?}",
            i, x, y, tw, th,
            q.map(|(c, r)| (c, r.tier, format!("{:.1}%", r.global_similarity * 100.0), r.geometry.inliers))
        );
    }
}
