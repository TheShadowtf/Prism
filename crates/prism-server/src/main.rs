//! `prism-server`: HTTP Triage API, disk/PostgreSQL-backed banned DB, and interactive upload UI.

mod pg_store;

use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use axum::extract::{DefaultBodyLimit, Multipart, State};
use axum::http::StatusCode;
use axum::response::{Html, IntoResponse};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;

use prism_core::freq_hash::GLOBAL_HASH_BYTES;
use prism_core::geom::{deserialize_keypoints, serialize_keypoints, OrbKeypoint, MAX_KEYPOINTS_BUFFER_BYTES};
use prism_core::sanitizer::{flip_horizontal_srgb, invert_srgb, RgbImage};
use prism_core::triage::TriageTier;
use prism_core::{
    compute_asift_view_signature, compute_signature, compute_signature_with_branches,
    PrismSignature, ASIFT_LITE_VIEWS,
};
use prism_index::PrismStore;

const WAL_PATH: &str = "data/banned_db.wal";
/// Tripwire log: signatures of every upload that triaged to LOW (no match).
/// Costs one ~2 KB append per clean scan; makes evasion probing visible.
const LOW_WAL_PATH: &str = "data/low_signals.wal";
const LEGACY_JSON_PATH: &str = "data/banned_db.json";
const SEED_DIR: &str = "test_images/banned";

/// WAL v2 magic header. Record layout (after the header):
/// `[u16 cat_len LE][category][u32 key_epoch LE][48-byte hash][u16 kp_len LE][keypoints]`
const WAL_MAGIC: [u8; 8] = *b"PRISMWL\x01";

#[derive(Clone)]
struct AppState {
    inner: Arc<RwLock<PersistedDb>>,
    secret_seed: Option<Arc<Vec<u8>>>,
    key_epoch: u32,
}

struct PersistedDb {
    store: PrismStore,
    records: Vec<StoredClusterRecord>,
    pg: Option<pg_store::PgBackend>,
}

#[derive(Serialize, Deserialize, Clone)]
struct StoredClusterRecord {
    cluster_id: u64,
    category: String,
    global_hash_hex: String,
    keypoints_hex: String,
    keypoints_count: usize,
}

#[derive(Serialize)]
struct ClusterSummary {
    cluster_id: u64,
    category: String,
    keypoints_count: usize,
    hash_prefix: String,
}

#[derive(Serialize)]
struct PipelineLayers {
    stage1_orb_keypoints: String,
    stage1_freq_sanitized: String,
    stage2_y_luminance: String,
    stage2_cb_chroma: String,
    stage2_cr_chroma: String,
    stage2_hash_bits: String,
}

#[derive(Serialize)]
struct TriageResponse {
    status: &'static str,
    match_found: bool,
    confidence_score: f32,
    triage_priority: &'static str,
    recommended_action: &'static str,
    match_details: Option<MatchDetails>,
    signals: Option<Signals>,
    processing_metrics: ProcessingMetrics,
    layers: PipelineLayers,
}

#[derive(Serialize)]
struct MatchDetails {
    cluster_id: u64,
    category: String,
    global_hamming_distance: u32,
    ransac_inliers: u32,
    total_orb_matches: u32,
    /// `[x, y, w, h]` of the matching sub-region (tile) when the match came from
    /// a partial-content sweep; absent for full-frame matches.
    #[serde(skip_serializing_if = "Option::is_none")]
    matched_region: Option<[u32; 4]>,
    /// Number of independent tiles agreeing on this cluster (consensus evidence).
    #[serde(skip_serializing_if = "Option::is_none")]
    agreeing_tiles: Option<u32>,
}

#[derive(Serialize)]
struct Signals {
    luminance_dwt_similarity: f32,
    cb_dct_similarity: f32,
    cr_dct_similarity: f32,
    geometric_ransac_verified: bool,
}

#[derive(Serialize)]
struct ProcessingMetrics {
    pipeline_execution_ms: f64,
    query_ms: f64,
}

#[tokio::main]
async fn main() {
    let secret_seed = env::var("PRISM_SECRET_SEED")
        .ok()
        .filter(|s| !s.is_empty())
        .map(|s| Arc::new(s.into_bytes()));
    let key_epoch: u32 = env::var("PRISM_KEY_EPOCH")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(if secret_seed.is_some() { 1 } else { 0 });

    let db = if let Ok(db_url) = env::var("DATABASE_URL") {
        let mut store = PrismStore::new();
        match pg_store::PgBackend::connect_and_load(&db_url, &mut store, key_epoch).await {
            Ok((pg, loaded)) => {
                println!("Connected to PostgreSQL (loaded {} clusters).", loaded.len());
                let records = loaded
                    .into_iter()
                    .map(|(cid, category, kp_count, hash)| StoredClusterRecord {
                        cluster_id: cid,
                        category,
                        global_hash_hex: to_hex(&hash),
                        keypoints_hex: String::new(),
                        keypoints_count: kp_count,
                    })
                    .collect();
                PersistedDb {
                    store,
                    records,
                    pg: Some(pg),
                }
            }
            Err(e) => {
                eprintln!("PostgreSQL unavailable ({}); falling back to local WAL.", e);
                load_or_seed_db(secret_seed.as_deref().map(|v| v.as_slice()), key_epoch)
            }
        }
    } else {
        load_or_seed_db(secret_seed.as_deref().map(|v| v.as_slice()), key_epoch)
    };

    let count = db.records.len();
    let state = AppState {
        inner: Arc::new(RwLock::new(db)),
        secret_seed: secret_seed.clone(),
        key_epoch,
    };

    let app = Router::new()
        .route("/", get(serve_ui))
        .route("/api/check", post(handle_check))
        .route("/api/ban", post(handle_ban))
        .route("/api/clusters", get(handle_clusters))
        .layer(DefaultBodyLimit::max(25 * 1024 * 1024))
        .with_state(state);

    let addr = "127.0.0.1:8080";
    println!("HashLens (Prism Server) listening on http://{}", addr);
    println!(
        "Loaded {} banned clusters | Keyed projection: {} (epoch={})",
        count,
        if secret_seed.is_some() { "ENABLED" } else { "unkeyed" },
        key_epoch
    );
    let listener = tokio::net::TcpListener::bind(addr).await.unwrap();
    axum::serve(listener, app).await.unwrap();
}

async fn serve_ui() -> Html<&'static str> {
    Html(include_str!("ui.html"))
}

async fn handle_clusters(State(state): State<AppState>) -> impl IntoResponse {
    let db = state.inner.read().await;
    let list: Vec<ClusterSummary> = db
        .records
        .iter()
        .rev()
        .take(200)
        .map(|r| ClusterSummary {
            cluster_id: r.cluster_id,
            category: r.category.clone(),
            keypoints_count: r.keypoints_count,
            hash_prefix: r.global_hash_hex.chars().take(16).collect(),
        })
        .collect();
    Json(list)
}

async fn handle_check(State(state): State<AppState>, mut multipart: Multipart) -> impl IntoResponse {
    let mut file_bytes: Option<Vec<u8>> = None;
    while let Ok(Some(field)) = multipart.next_field().await {
        if field.name() == Some("file") {
            if let Ok(bytes) = field.bytes().await {
                file_bytes = Some(bytes.to_vec());
            }
        }
    }

    let Some(bytes) = file_bytes else {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": "missing 'file' multipart field" })),
        );
    };

    let t0 = Instant::now();
    let bytes_arc = Arc::new(bytes);
    let b1 = Arc::clone(&bytes_arc);
    let seed_primary = state.secret_seed.clone();
    let epoch = state.key_epoch;
    let primary = tokio::task::spawn_blocking(move || -> Result<(u32, u32, Vec<u8>, PrismSignature, prism_core::sanitizer::SanitizedBranches), (StatusCode, String)> {
        let (w, h, rgb) = decode_to_srgb(&b1).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
        let seed_ref = seed_primary.as_deref().map(|v| v.as_slice());
        let (sig, branches) = compute_signature_with_branches(&rgb, w, h, seed_ref, epoch)
            .map_err(|e| (StatusCode::UNPROCESSABLE_ENTITY, e.to_string()))?;
        Ok((w, h, rgb, sig, branches))
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()));

    let (w, h, rgb, sig, branches) = match primary {
        Ok(Ok(v)) => v,
        Ok(Err((code, msg))) | Err((code, msg)) => {
            return (code, Json(serde_json::json!({ "error": msg })));
        }
    };

    let pipeline_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let layers = build_layers(
        &branches.geometry,
        &branches.frequency,
        &sig.keypoints,
        &sig.global_hash,
    );

    let tq = Instant::now();
    let mut query_res = {
        let db = state.inner.read().await;
        db.store.query(&sig)
    };
    let mut fallback_sig: Option<PrismSignature> = None;
    // Bounding box + consensus count of a tile-region match, set by the sweep below.
    let mut matched_region: Option<[u32; 4]> = None;
    let mut agreeing_tiles: Option<u32> = None;

    if query_res
        .as_ref()
        .map_or(true, |(_, r)| r.tier != TriageTier::HighConfidence)
    {
        // Compute mirror, inverted, and 4 ASIFT-lite views in parallel off the async runtime
        let geom_arc = Arc::new(branches.geometry);
        let rgb_arc = Arc::new(rgb);
        let is_low = query_res
            .as_ref()
            .map_or(true, |(_, r)| r.tier == TriageTier::LowConfidence);

        let r_m = Arc::clone(&rgb_arc);
        let r_i = Arc::clone(&rgb_arc);
        let g0 = Arc::clone(&geom_arc);
        let g1 = Arc::clone(&geom_arc);
        let g2 = Arc::clone(&geom_arc);
        let g3 = Arc::clone(&geom_arc);
        let sm = state.secret_seed.clone();
        let si = state.secret_seed.clone();
        let s0 = state.secret_seed.clone();
        let s1 = state.secret_seed.clone();
        let s2 = state.secret_seed.clone();
        let s3 = state.secret_seed.clone();

        let (m_res, i_res, a0, a1, a2, a3) = tokio::join!(
            tokio::task::spawn_blocking(move || if is_low {
                let flipped = flip_horizontal_srgb(&r_m, w, h);
                compute_signature(&flipped, w, h, sm.as_deref().map(|v| v.as_slice()), epoch).ok()
            } else {
                None
            }),
            tokio::task::spawn_blocking(move || if is_low {
                let inverted = invert_srgb(&r_i);
                compute_signature(&inverted, w, h, si.as_deref().map(|v| v.as_slice()), epoch).ok()
            } else {
                None
            }),
            tokio::task::spawn_blocking(move || compute_asift_view_signature(
                &g0.data,
                g0.width,
                g0.height,
                ASIFT_LITE_VIEWS[0],
                s0.as_deref().map(|v| v.as_slice()),
                epoch
            )
            .ok()),
            tokio::task::spawn_blocking(move || compute_asift_view_signature(
                &g1.data,
                g1.width,
                g1.height,
                ASIFT_LITE_VIEWS[1],
                s1.as_deref().map(|v| v.as_slice()),
                epoch
            )
            .ok()),
            tokio::task::spawn_blocking(move || compute_asift_view_signature(
                &g2.data,
                g2.width,
                g2.height,
                ASIFT_LITE_VIEWS[2],
                s2.as_deref().map(|v| v.as_slice()),
                epoch
            )
            .ok()),
            tokio::task::spawn_blocking(move || compute_asift_view_signature(
                &g3.data,
                g3.width,
                g3.height,
                ASIFT_LITE_VIEWS[3],
                s3.as_deref().map(|v| v.as_slice()),
                epoch
            )
            .ok()),
        );

        let db = state.inner.read().await;
        for cand in [m_res, i_res, a0, a1, a2, a3]
            .into_iter()
            .filter_map(|r| r.ok().flatten())
        {
            if let Some((cid, v_rep)) = db.store.query(&cand) {
                let better = match &query_res {
                    None => v_rep.tier != TriageTier::LowConfidence,
                    Some((_, prev)) => {
                        (v_rep.tier as u8) < (prev.tier as u8)
                            || (v_rep.tier == prev.tier
                                && v_rep.geometry.inliers > prev.geometry.inliers)
                    }
                };
                if better {
                    query_res = Some((cid, v_rep));
                    fallback_sig = Some(cand);
                    if v_rep.tier == TriageTier::HighConfidence {
                        break;
                    }
                }
            }
        }

        // 3x3 overlapping tile sweep at two scales: catches the banned image
        // occupying only a sub-region (collages, screenshot grids, PiP, screen
        // recaptures). Runs only while still below HIGH; a tile must pass the
        // full triage matrix independently — no relaxed thresholds.
        if query_res.as_ref().map_or(true, |(_, r)| r.tier != TriageTier::HighConfidence) {
            if let Some(t) = prism_index::query_tiled(
                &db.store,
                rgb_arc.as_slice(),
                w,
                h,
                state.secret_seed.as_deref().map(|v| v.as_slice()),
                epoch,
                &[0.55, 0.34],
            ) {
                let better = match &query_res {
                    None => t.report.tier != TriageTier::LowConfidence,
                    Some((_, prev)) => {
                        (t.report.tier as u8) < (prev.tier as u8)
                            || (t.report.tier == prev.tier
                                && t.report.geometry.inliers > prev.geometry.inliers)
                    }
                };
                if better {
                    query_res = Some((t.cluster_id, t.report));
                    fallback_sig = Some(t.signature);
                    matched_region = t.region;
                    agreeing_tiles = Some(t.agreeing_tiles);
                }
            }
        }
    }

    let matched_sig = fallback_sig.as_ref().unwrap_or(&sig);
    let query_ms = tq.elapsed().as_secs_f64() * 1000.0;

    let mut db = state.inner.write().await;

    let resp = match query_res {
        Some((cid, report)) if report.tier != TriageTier::LowConfidence => {
            let category = db
                .store
                .get_cluster(cid)
                .map(|c| c.category.clone())
                .unwrap_or_else(|| "UNKNOWN".to_string());
            if report.tier == TriageTier::HighConfidence {
                db.store.assimilate(cid, matched_sig);
                if let Some(ref pg) = db.pg {
                    pg.assimilate_variant(cid, matched_sig).await;
                }
            }
            TriageResponse {
                status: "success",
                match_found: true,
                confidence_score: report.global_similarity,
                triage_priority: report.tier.priority_label(),
                recommended_action: report.tier.recommended_action(),
                match_details: Some(MatchDetails {
                    cluster_id: cid,
                    category,
                    global_hamming_distance: report.hamming_distance,
                    ransac_inliers: report.geometry.inliers,
                    total_orb_matches: report.geometry.total_matches,
                    matched_region,
                    agreeing_tiles,
                }),
                signals: Some(Signals {
                    luminance_dwt_similarity: report.y_similarity,
                    cb_dct_similarity: report.cb_similarity,
                    cr_dct_similarity: report.cr_similarity,
                    geometric_ransac_verified: report.geometry.inliers >= 15,
                }),
                processing_metrics: ProcessingMetrics {
                    pipeline_execution_ms: pipeline_ms,
                    query_ms,
                },
                layers,
            }
        }
        Some((_, report)) => TriageResponse {
            status: "success",
            match_found: false,
            confidence_score: report.global_similarity,
            triage_priority: "LOW",
            recommended_action: "IGNORE",
            match_details: None,
            signals: Some(Signals {
                luminance_dwt_similarity: report.y_similarity,
                cb_dct_similarity: report.cb_similarity,
                cr_dct_similarity: report.cr_similarity,
                geometric_ransac_verified: report.geometry.inliers >= 15,
            }),
            processing_metrics: ProcessingMetrics {
                pipeline_execution_ms: pipeline_ms,
                query_ms,
            },
            layers,
        },
        None => TriageResponse {
            status: "success",
            match_found: false,
            confidence_score: 0.0,
            triage_priority: "LOW",
            recommended_action: "IGNORE",
            match_details: None,
            signals: None,
            processing_metrics: ProcessingMetrics {
                pipeline_execution_ms: pipeline_ms,
                query_ms,
            },
            layers,
        },
    };

    // Tripwire: persist the signature of every scan that found nothing, so
    // evasion probing (recaptures, collages, perturbations) shows up in logs.
    if !resp.match_found {
        append_wal_record_at(LOW_WAL_PATH, "LOW_TELEMETRY", &sig);
    }

    (StatusCode::OK, Json(serde_json::to_value(resp).unwrap()))
}

async fn handle_ban(State(state): State<AppState>, mut multipart: Multipart) -> impl IntoResponse {
    let mut file_bytes: Option<Vec<u8>> = None;
    let mut category = "BANNED_CONTENT".to_string();

    while let Ok(Some(field)) = multipart.next_field().await {
        match field.name() {
            Some("file") => {
                if let Ok(bytes) = field.bytes().await {
                    file_bytes = Some(bytes.to_vec());
                }
            }
            Some("category") => {
                if let Ok(txt) = field.text().await {
                    let trimmed = txt.trim();
                    if !trimmed.is_empty() {
                        category = trimmed.chars().take(64).collect();
                    }
                }
            }
            _ => {}
        }
    }

    let Some(bytes) = file_bytes else {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": "missing 'file' multipart field" })),
        );
    };

    let (w, h, rgb) = match decode_to_srgb(&bytes) {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": e })),
            )
        }
    };

    let seed_ref = state.secret_seed.as_deref().map(|v| v.as_slice());
    let sig = match compute_signature(&rgb, w, h, seed_ref, state.key_epoch) {
        Ok(s) => s,
        Err(e) => {
            return (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(serde_json::json!({ "error": e.to_string() })),
            )
        }
    };

    let mut db = state.inner.write().await;
    let cid = insert_and_record(&mut db, category.clone(), &sig);
    if let Some(ref mut pg) = db.pg {
        if let Err(e) = pg.insert_cluster(cid, &category, &sig).await {
            eprintln!("postgres insert warning: {}", e);
        }
    } else {
        append_wal_record(&category, &sig);
    }

    (
        StatusCode::OK,
        Json(serde_json::json!({
            "status": "banned",
            "cluster_id": cid,
            "category": category,
            "keypoints_count": sig.keypoints.len(),
            "global_hash": to_hex(&sig.global_hash),
        })),
    )
}

fn decode_to_srgb(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    let img = image::load_from_memory(bytes).map_err(|e| format!("image decode failed: {}", e))?;
    let rgb = img.to_rgb8();
    Ok((rgb.width(), rgb.height(), rgb.into_raw()))
}

fn insert_and_record(db: &mut PersistedDb, category: String, sig: &PrismSignature) -> u64 {
    let cid = db.store.insert_cluster(category.clone(), sig);
    db.records.push(StoredClusterRecord {
        cluster_id: cid,
        category,
        global_hash_hex: to_hex(&sig.global_hash),
        keypoints_hex: String::new(),
        keypoints_count: sig.keypoints.len(),
    });
    cid
}

fn load_or_seed_db(secret_seed: Option<&[u8]>, key_epoch: u32) -> PersistedDb {
    let mut db = PersistedDb {
        store: PrismStore::new(),
        records: Vec::new(),
        pg: None,
    };

    // 1. Load from append-only binary WAL if present (fast O(N) sequential read)
    if Path::new(WAL_PATH).exists() {
        if let Ok(data) = fs::read(WAL_PATH) {
            let records = if data.len() >= WAL_MAGIC.len() && data[..WAL_MAGIC.len()] == WAL_MAGIC {
                parse_wal_body(&data[WAL_MAGIC.len()..], false, key_epoch)
            } else {
                // Legacy WAL has no stored key_epoch: stamp the current one, then
                // upgrade the file in place to the v2 format.
                let records = parse_wal_body(&data, true, key_epoch);
                rewrite_wal_v2(&records);
                records
            };
            for (category, sig) in records {
                insert_and_record(&mut db, category, &sig);
            }
            return db;
        }
    }

    // 2. Migrate legacy JSON if present
    if Path::new(LEGACY_JSON_PATH).exists() {
        if let Ok(txt) = fs::read_to_string(LEGACY_JSON_PATH) {
            if let Ok(records) = serde_json::from_str::<Vec<StoredClusterRecord>>(&txt) {
                for rec in records {
                    if let (Some(hash), Some(kp_bytes)) =
                        (from_hex_48(&rec.global_hash_hex), from_hex(&rec.keypoints_hex))
                    {
                        let keypoints = deserialize_keypoints(&kp_bytes).unwrap_or_default();
                        let sig = PrismSignature {
                            global_hash: hash,
                            keypoints,
                            key_epoch,
                        };
                        insert_and_record(&mut db, rec.category.clone(), &sig);
                        append_wal_record(&rec.category, &sig);
                    }
                }
                return db;
            }
        }
    }

    // 3. Auto-seed from test_images/banned if present
    let seed_dir = PathBuf::from(SEED_DIR);
    if seed_dir.is_dir() {
        if let Ok(entries) = fs::read_dir(&seed_dir) {
            let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|x| x.path())).collect();
            paths.sort();
            for path in paths {
                if let Ok(bytes) = fs::read(&path) {
                    if let Ok((w, h, rgb)) = decode_to_srgb(&bytes) {
                        if let Ok(sig) = compute_signature(&rgb, w, h, secret_seed, key_epoch) {
                            let label = path
                                .file_stem()
                                .and_then(|s| s.to_str())
                                .unwrap_or("BANNED_SEED")
                                .to_uppercase();
                            let cat = format!("BANNED_{}", label);
                            insert_and_record(&mut db, cat.clone(), &sig);
                            append_wal_record(&cat, &sig);
                        }
                    }
                }
            }
        }
    }
    db
}

/// Encodes one v2 WAL record (category, key_epoch, hash, keypoints) into `buf`.
fn encode_wal_record(buf: &mut Vec<u8>, category: &str, sig: &PrismSignature) {
    let cat_bytes = category.as_bytes();
    let cat_len = cat_bytes.len().min(u16::MAX as usize) as u16;
    let kp_bytes = serialize_keypoints(&sig.keypoints, MAX_KEYPOINTS_BUFFER_BYTES).unwrap_or_default();
    let kp_len = kp_bytes.len().min(u16::MAX as usize) as u16;

    buf.extend_from_slice(&cat_len.to_le_bytes());
    buf.extend_from_slice(&cat_bytes[..cat_len as usize]);
    buf.extend_from_slice(&sig.key_epoch.to_le_bytes());
    buf.extend_from_slice(&sig.global_hash);
    buf.extend_from_slice(&kp_len.to_le_bytes());
    buf.extend_from_slice(&kp_bytes[..kp_len as usize]);
}

/// Appends a single cluster record to the binary WAL in O(1) (~2 KB write).
fn append_wal_record(category: &str, sig: &PrismSignature) {
    append_wal_record_at(WAL_PATH, category, sig);
}

/// Appends a single cluster record to an arbitrary WAL path (banned DB or tripwire log).
fn append_wal_record_at(path: &str, category: &str, sig: &PrismSignature) {
    if let Some(parent) = Path::new(path).parent() {
        let _ = fs::create_dir_all(parent);
    }
    let needs_header = fs::metadata(path).map(|m| m.len() == 0).unwrap_or(true);
    let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) else {
        return;
    };
    let mut buf = Vec::with_capacity(2 + category.len() + 4 + GLOBAL_HASH_BYTES + 2 + 2048);
    if needs_header {
        buf.extend_from_slice(&WAL_MAGIC);
    }
    encode_wal_record(&mut buf, category, sig);
    let _ = file.write_all(&buf);
    let _ = file.flush();
}

/// Parses WAL records from a headerless body. Legacy records carry no `key_epoch`
/// and receive `default_epoch`; truncated trailing bytes are discarded.
fn parse_wal_body(mut body: &[u8], legacy: bool, default_epoch: u32) -> Vec<(String, PrismSignature)> {
    let mut records = Vec::new();
    while body.len() >= 2 {
        let cat_len = u16::from_le_bytes([body[0], body[1]]) as usize;
        body = &body[2..];
        if body.len() < cat_len {
            break;
        }
        let category = String::from_utf8_lossy(&body[..cat_len]).into_owned();
        body = &body[cat_len..];

        let (key_epoch, hash, rest) = if legacy {
            if body.len() < GLOBAL_HASH_BYTES {
                break;
            }
            let mut hash = [0u8; GLOBAL_HASH_BYTES];
            hash.copy_from_slice(&body[..GLOBAL_HASH_BYTES]);
            (default_epoch, hash, &body[GLOBAL_HASH_BYTES..])
        } else {
            if body.len() < 4 + GLOBAL_HASH_BYTES {
                break;
            }
            let key_epoch = u32::from_le_bytes([body[0], body[1], body[2], body[3]]);
            let mut hash = [0u8; GLOBAL_HASH_BYTES];
            hash.copy_from_slice(&body[4..4 + GLOBAL_HASH_BYTES]);
            (key_epoch, hash, &body[4 + GLOBAL_HASH_BYTES..])
        };
        body = rest;

        if body.len() < 2 {
            break;
        }
        let kp_len = u16::from_le_bytes([body[0], body[1]]) as usize;
        body = &body[2..];
        if body.len() < kp_len {
            break;
        }
        let keypoints = deserialize_keypoints(&body[..kp_len]).unwrap_or_default();
        body = &body[kp_len..];

        records.push((
            category,
            PrismSignature {
                global_hash: hash,
                keypoints,
                key_epoch,
            },
        ));
    }
    records
}

/// Rewrites the WAL in the v2 format (used to migrate legacy epoch-less files).
fn rewrite_wal_v2(records: &[(String, PrismSignature)]) {
    let mut buf = Vec::with_capacity(WAL_MAGIC.len() + records.len() * 2100);
    buf.extend_from_slice(&WAL_MAGIC);
    for (category, sig) in records {
        encode_wal_record(&mut buf, category, sig);
    }
    let tmp_path = format!("{}.tmp", WAL_PATH);
    if fs::write(&tmp_path, &buf).is_ok() {
        let _ = fs::rename(&tmp_path, WAL_PATH);
    }
}

fn to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{:02x}", b)).collect()
}

fn from_hex(s: &str) -> Option<Vec<u8>> {
    if s.len() % 2 != 0 {
        return None;
    }
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).ok())
        .collect()
}

fn from_hex_48(s: &str) -> Option<[u8; GLOBAL_HASH_BYTES]> {
    let v = from_hex(s)?;
    v.try_into().ok()
}

fn build_layers(
    geom: &RgbImage,
    freq: &RgbImage,
    kps: &[OrbKeypoint],
    global_hash: &[u8; GLOBAL_HASH_BYTES],
) -> PipelineLayers {
    // 1A: Geometry branch with cyan ORB keypoint rings
    let mut orb_rgb = geom.data.clone();
    let gw = geom.width as isize;
    let gh = geom.height as isize;
    for kp in kps {
        let cx = kp.x as isize;
        let cy = kp.y as isize;
        for dy in -5isize..=5 {
            for dx in -5isize..=5 {
                let d2 = dx * dx + dy * dy;
                if (16..=26).contains(&d2) || d2 <= 2 {
                    let px = cx + dx;
                    let py = cy + dy;
                    if px >= 0 && px < gw && py >= 0 && py < gh {
                        let off = ((py * gw + px) * 3) as usize;
                        orb_rgb[off] = 34;
                        orb_rgb[off + 1] = 211;
                        orb_rgb[off + 2] = 238;
                    }
                }
            }
        }
    }

    // 2A/2B/2C: Y, Cb, Cr visualizations from 256x256 frequency branch
    let fw = freq.width;
    let fh = freq.height;
    let n = (fw * fh) as usize;
    let mut y_rgb = vec![0u8; n * 3];
    let mut cb_rgb = vec![0u8; n * 3];
    let mut cr_rgb = vec![0u8; n * 3];
    for i in 0..n {
        let r = freq.data[i * 3] as f32;
        let g = freq.data[i * 3 + 1] as f32;
        let b = freq.data[i * 3 + 2] as f32;
        let y = (0.299 * r + 0.587 * g + 0.114 * b).clamp(0.0, 255.0) as u8;
        let cb = (128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b).clamp(0.0, 255.0) as u8;
        let cr = (128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b).clamp(0.0, 255.0) as u8;

        y_rgb[i * 3] = y;
        y_rgb[i * 3 + 1] = y;
        y_rgb[i * 3 + 2] = y;

        // Blue-Yellow visualization for Cb
        cb_rgb[i * 3] = 255 - cb;
        cb_rgb[i * 3 + 1] = 255 - cb;
        cb_rgb[i * 3 + 2] = cb;

        // Red-Green visualization for Cr
        cr_rgb[i * 3] = cr;
        cr_rgb[i * 3 + 1] = 255 - cr;
        cr_rgb[i * 3 + 2] = 128;
    }

    // 2D: 384-bit hash matrix (24 cols x 16 rows)
    let mut bits_rgb = vec![17u8; 24 * 16 * 3];
    for bit_idx in 0..384 {
        let byte = global_hash[bit_idx >> 3];
        let is_one = ((byte >> (7 - (bit_idx & 7))) & 1) == 1;
        let off = bit_idx * 3;
        if is_one {
            if bit_idx < 256 {
                // Y DWT bits: cyan
                bits_rgb[off] = 34;
                bits_rgb[off + 1] = 211;
                bits_rgb[off + 2] = 238;
            } else {
                // Cb/Cr DCT bits: magenta
                bits_rgb[off] = 232;
                bits_rgb[off + 1] = 121;
                bits_rgb[off + 2] = 249;
            }
        }
    }

    PipelineLayers {
        stage1_orb_keypoints: encode_png_data_url(&orb_rgb, geom.width, geom.height),
        stage1_freq_sanitized: encode_png_data_url(&freq.data, fw, fh),
        stage2_y_luminance: encode_png_data_url(&y_rgb, fw, fh),
        stage2_cb_chroma: encode_png_data_url(&cb_rgb, fw, fh),
        stage2_cr_chroma: encode_png_data_url(&cr_rgb, fw, fh),
        stage2_hash_bits: encode_png_data_url(&bits_rgb, 24, 16),
    }
}

fn encode_png_data_url(rgb: &[u8], w: u32, h: u32) -> String {
    use image::ImageEncoder;
    let mut buf = Vec::new();
    let encoder = image::codecs::png::PngEncoder::new(&mut buf);
    let _ = encoder.write_image(rgb, w, h, image::ExtendedColorType::Rgb8);
    format!("data:image/png;base64,{}", base64_encode(&buf))
}

fn base64_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as usize;
        let b1 = *chunk.get(1).unwrap_or(&0) as usize;
        let b2 = *chunk.get(2).unwrap_or(&0) as usize;
        out.push(TABLE[b0 >> 2] as char);
        out.push(TABLE[((b0 & 3) << 4) | (b1 >> 4)] as char);
        out.push(if chunk.len() > 1 { TABLE[((b1 & 15) << 2) | (b2 >> 6)] as char } else { '=' });
        out.push(if chunk.len() > 2 { TABLE[b2 & 63] as char } else { '=' });
    }
    out
}
