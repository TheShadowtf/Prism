# Prism

**Prism** is a deterministic, non-AI perceptual hashing and image triage engine written in pure Rust. It detects images that have been re-encoded, cropped, rotated, mirrored, recolored, pixelated, overlaid, embedded in collages, or photographed off a screen — and returns an auditable tiered verdict (HIGH / MEDIUM / LOW) instead of a binary yes/no.

No neural networks, no GPU, no float chaos: every computation is integer or fixed-point, so the same image always produces the **exact same 48-byte signature** on x86_64, ARM64, and WebAssembly.

```
Apache-2.0 licensed · prism-core has zero dependencies · Rust 2024 edition
```

> **Status:** built by a solo developer, tested on a small set of images — see [Status & Disclaimer](#status--disclaimer) below. Bug reports are very welcome.

---

## How it works

Each image is sanitized once, then fingerprinted along two independent axes:

| Signal | What it catches | Mechanism |
|---|---|---|
| **384-bit global hash** | re-encoding, blur, noise, brightness, tint, pixelation | Haar DWT on luminance + block-DCT on chrominance, median-thresholded to bits |
| **96 ORB keypoints** | crops, rotations, mirror, aspect squash, perspective | FAST-9 + Harris corners, rotated-BRIEF descriptors, RANSAC homography |
| **Tile sweep** | collages, screenshot grids, picture-in-picture, phone recaptures | dense two-scale sub-region querying with consensus escalation |

Matches are verified geometrically (a fitted homography must be consistent across ≥ 15 inliers), scored by a triage matrix, and reported with full numeric evidence.

![Pipeline](docs/pipeline.png)

The full mathematics, attack evaluation, and design rationale live in [`Prism_Whitepaper.docx`](Prism_Whitepaper.docx).

---

## Quick start

**Prerequisites:** [Rust](https://rustup.rs) **1.85 or newer** (the workspace uses edition 2024). No other toolchain is required.

```bash
git clone <this-repo>
cd HashLens

# build everything (server, CLI, FFI, WASM, index, core)
cargo build --release

# start the triage server
cargo run --release -p prism-server
```

Open **http://127.0.0.1:8080** — you get a web UI where you can:

1. **Scan** an image against the banned database (returns tier + evidence + a visual breakdown of how Prism sees the image),
2. **Ban** an image (hash it and add it to the database),
3. Browse the indexed clusters.

On first start the server auto-seeds itself from `test_images/banned/` so you can try it immediately — drop any image on the left panel and watch the verdict.

> ⚠️ **Always use `--release`.** Debug builds are ~15× slower (≈1 s per scan instead of ≈70 ms).

---

## Using the server

The server listens on `127.0.0.1:8080` and exposes a small JSON API.

| Endpoint | Method | Body | Purpose |
|---|---|---|---|
| `/` | GET | — | Interactive web UI |
| `/api/check` | POST | multipart `file=<image>` | Scan an image against the DB |
| `/api/ban` | POST | multipart `file=<image>`, `category=<text>` | Hash + add to the DB |
| `/api/clusters` | GET | — | List indexed clusters |

**Scan an image:**

```bash
curl -F "file=@photo.jpg" http://127.0.0.1:8080/api/check
```

```json
{
  "confidence_score": 0.9896,
  "match_details": {
    "category": "BANNED_ALPHA",
    "cluster_id": 1,
    "global_hamming_distance": 4,
    "ransac_inliers": 32,
    "total_orb_matches": 38,
    "matched_region": [520, 696, 522, 696],
    "agreeing_tiles": 5
  },
  "match_found": true,
  "recommended_action": "QUARANTINE_AND_NOTIFY",
  "triage_priority": "CRITICAL",
  "signals": {
    "luminance_dwt_similarity": 0.988,
    "cb_dct_similarity": 0.984,
    "cr_dct_similarity": 1.0,
    "geometric_ransac_verified": true
  },
  "processing_metrics": { "pipeline_execution_ms": 31.7, "query_ms": 0.9 },
  "layers": { "stage1_orb_keypoints": "data:image/png;base64,...", "...": "5 more" }
}
```

**Triage tiers:** `CRITICAL` → quarantine, `MEDIUM` → human review queue, `LOW` → ignore.
A partial match (`matched_region`) means the image was found *inside* the upload — a collage, screenshot, or recapture — and `agreeing_tiles ≥ 2` is the multi-tile consensus that escalated it to HIGH.

**Ban an image:**

```bash
curl -F "file=@banned.jpg" -F "category=BANNED_CONTENT" http://127.0.0.1:8080/api/ban
```

Bans are persisted immediately and survive restarts (see [Persistence](#persistence)).

---

## Using the CLI

```bash
cargo run --release -p prism-cli -- <command>
```

| Command | What it does |
|---|---|
| `hash <image>` | Print the 48-byte global hash + keypoint count as JSON |
| `compare <a> <b>` | Full dual-domain comparison of two images (tier + evidence) |
| `bench` | Quick adversarial smoke test |
| `bench-scale` | Insert 100,000 clusters, measure query latency |
| `bench-roc` | 100k distractors + 1,000 hard negatives + 40 attacks: FPR / recall / uAP |
| `bench-disc21` | Real DISC21 shard-0 benchmark (50,000 images — needs `db-images/`) |

Examples (also useful as debugging tools):

```bash
cargo run --release -p prism-cli --example dump_matches -- imageA.jpg imageB.jpg   # keypoint matches as JSON
cargo run --release -p prism-cli --example tile_debug -- image.jpg                 # per-tile sweep analysis
```

`bench-*` commands expect the bundled test assets: `test_images/` (attacks, clean controls, banned seeds) and `db-images/` for DISC21.

---

## Using Prism in your own Rust project

`prism-core` and `prism-index` are plain libraries with **zero external dependencies**.

```toml
[dependencies]
prism-core  = { path = "crates/prism-core" }
prism-index = { path = "crates/prism-index" }
```

```rust
use prism_core::{compute_signature, triage::evaluate_triage};
use prism_index::PrismStore;

fn main() {
    // raw sRGB pixels: width * height * 3 bytes, u8
    let (w, h, pixels) = load_image_somehow("photo.jpg");

    // 1. fingerprint (Option<&[u8]> = optional secret seed, u32 = key epoch)
    let sig = compute_signature(&pixels, w, h, None, 0).unwrap();
    println!("hash: {}", sig.global_hash.iter().map(|b| format!("{b:02x}")).collect::<String>());

    // 2. compare two signatures (full dual-domain triage)
    let report = evaluate_triage(&sig.global_hash, &sig.keypoints,
                                 &sig.global_hash, &sig.keypoints);
    println!("{:?} -> {}", report.tier, report.tier.recommended_action());

    // 3. or run a full store with dual-path retrieval + tile sweep
    let mut store = PrismStore::new();
    let cluster = store.insert_cluster("MY_CATEGORY", &sig);
    if let Some((id, report)) = store.query(&sig) {
        println!("matched cluster {id}: {:?}", report.tier);
    }
}
```

Everything is deterministic: the same pixels give the same signature on every machine, forever.

---

## Using Prism from C / C++ / other languages

`prism-ffi` builds a flat C shared library. The header is at
[`crates/prism-ffi/include/prism_engine.h`](crates/prism-ffi/include/prism_engine.h).

```bash
cargo build --release -p prism-ffi
# artifact: target/release/prism_ffi.dll  (Windows)
#           target/release/libprism_ffi.so (Linux) / .dylib (macOS)
```

```c
#include "prism_engine.h"

PrismSignature sig;
int32_t rc = prism_compute_signature(pixels, width, height,
                                     NULL, 0,   /* secret seed: NULL = unkeyed */
                                     0,         /* key epoch */
                                     &sig);
if (rc == PRISM_OK) {
    float similarity;
    uint32_t inliers;
    bool matched = prism_verify_match(&sig, &stored, &similarity, &inliers);
}
```

`prism-wasm` builds the same core for WebAssembly:

```bash
cargo build --release -p prism-wasm --target wasm32-wasip1
```

Exports: `wasm_alloc`, `wasm_free`, `wasm_compute_global_hash`, `wasm_global_similarity` — enough to fingerprint in the browser and compare hashes server-side.

---

## Persistence

| File / store | Written when | Contents |
|---|---|---|
| `data/banned_db.wal` | every `/api/ban` | append-only records: category + key_epoch + 48-byte hash + keypoints (magic header `PRISMWL1`, reloads on startup) |
| `data/low_signals.wal` | every scan with no match | LOW_TELEMETRY tripwire — signatures of everything that *didn't* match, so evasion probing shows up in logs |
| PostgreSQL | every `/api/ban` (if `DATABASE_URL` is set) | full cluster/variant tables; schema auto-applies from `migrations/001_init.sql` |

Enable PostgreSQL:

```bash
DATABASE_URL=postgres://user:pass@localhost/prism cargo run --release -p prism-server
```

If Postgres is unreachable the server falls back to the WAL automatically. Assimilation (confirmed HIGH matches becoming permanent variants of a cluster) happens in memory and in Postgres when enabled.

---

## Configuration (environment variables)

| Variable | Default | Purpose |
|---|---|---|
| `PRISM_SECRET_SEED` | unset | Enable keyed projections (hash + descriptor permutation). **Required for adversarial deployments** — without it the engine is in dedup/non-adversarial mode |
| `PRISM_KEY_EPOCH` | 1 (keyed) / 0 (unkeyed) | Key rotation epoch; workers can dual-compute during rotation |
| `DATABASE_URL` | unset | PostgreSQL connection; WAL fallback otherwise |
| `PRISM_TILE_DEBUG=1` | off | Log every tile-sweep result |
| `PRISM_GRID_DEBUG=1` | off | Log grid-overlay detection events |

---

## Performance (release build, single desktop machine)

| Operation | Measured |
|---|---|
| Full signature (sanitize + hash + 96 keypoints) | ~7 ms |
| HTTP scan, direct hit | ~44-70 ms |
| HTTP scan, clean image (fallbacks + tile sweep) | ~100-240 ms |
| Query @ 100,000 clusters | p50 ≈ 2 ms, p99 ≈ 10-26 ms |
| Robustness | 16/16 attacks quarantined or queued on the reference image |
| False positives | 0 on 1,000 adversarial hard negatives; 0 HIGH-tier on 2,000 DISC21 negatives |

Full methodology and the DISC21 (real-dataset) numbers are in the whitepaper.

---

## Testing

```bash
cargo test --workspace          # unit + integration tests
cargo run --release -p prism-cli -- bench-roc   # full false-positive/recall suite
```

The integration test in `crates/prism-cli/tests/grid_overlay_regression.rs` uses the bundled attack images and skips automatically if they are missing.

---

## Status & Disclaimer

Please read this before deploying Prism for anything serious.

- **Solo project.** Prism is designed, built, and maintained by a single developer. There is no team behind it, no formal review board, and no long-term institutional support.
- **Limited testing.** It has been tested on a *handful of images* and only against the attack scenarios the author knew of and could think of. Real-world abuse evolves constantly, and there are entire categories of manipulation that were never tested here.
- **Young vs. battle-tested.** Prism is, in a way, production-ready — the pipeline is deterministic, fast, and self-consistent — but it has **not** been deployed and hardened for ~20 years the way the established industry hash standards have. That history of real-world traffic, adversarial research, and legal scrutiny simply does not exist for a new engine, and no benchmark can fully substitute for it.
- **Use it with judgment.** Validate on your own data before relying on it, keep a human in the loop for enforcement decisions, and don't run it as your only safety mechanism. The software is provided as-is, without warranty of any kind (Apache-2.0, §7).

**Found a bug, a false positive, a false negative, or anything that just looks wrong?** Please open a [GitHub Issue](../../issues) — ideally with the images or steps that triggered it. Reports like that are the single most valuable contribution you can make: they feed directly into the benchmark suites, so every fixed bug becomes a permanent regression test.

---

## Project layout

```
crates/
├── prism-core/     # zero-dep engine: sanitization, hashing, grid repair, ORB+RANSAC, triage
├── prism-index/    # Hamming scan, LSH index, tile sweep, clusters, video matching
├── prism-cli/      # hash/compare tools + benchmark suites (+ debug examples)
├── prism-server/   # axum HTTP API + web UI + WAL/PostgreSQL persistence
├── prism-ffi/      # C ABI shared library (prism_engine.h)
└── prism-wasm/     # WASI build for browser/edge fingerprinting
test_images/        # banned seeds, clean controls, attack suites
db-images/          # DISC21 dataset (needed only for bench-disc21)
migrations/         # PostgreSQL schema
docs/               # pipeline diagram
data/               # WAL files (created at runtime)
```

---

## License

Apache-2.0 — see [LICENSE](LICENSE) (or the license header in each crate's manifest). Third-party Rust dependencies are MIT/Apache-2.0 permissive; their notices remain intact in the lockfile.
