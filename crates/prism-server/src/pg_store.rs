//! PostgreSQL persistence backend matching `migrations/001_init.sql`.

use std::collections::HashMap;

use prism_core::freq_hash::GLOBAL_HASH_BYTES;
use prism_core::geom::{deserialize_keypoints, serialize_keypoints, MAX_KEYPOINTS_BUFFER_BYTES};
use prism_core::PrismSignature;
use prism_index::{lsh_bands_i32, PrismStore};
use tokio_postgres::{Client, NoTls};

const INIT_SQL: &str = r#"
CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS signature_clusters (
    cluster_id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    category            VARCHAR(64) NOT NULL,
    key_epoch           INT NOT NULL DEFAULT 0,
    centroid_hash       BYTEA NOT NULL,
    composite_keypoints BYTEA NOT NULL,
    satellite_count     INT NOT NULL DEFAULT 1,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);

CREATE TABLE IF NOT EXISTS hash_variants (
    variant_id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    cluster_id          UUID NOT NULL REFERENCES signature_clusters(cluster_id) ON DELETE CASCADE,
    key_epoch           INT NOT NULL DEFAULT 0,
    full_hash           BYTEA NOT NULL,
    band_1              INT NOT NULL,
    band_2              INT NOT NULL,
    band_3              INT NOT NULL,
    band_4              INT NOT NULL,
    orb_descriptors     BYTEA,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);

CREATE INDEX IF NOT EXISTS idx_hv_epoch_b1 ON hash_variants(key_epoch, band_1);
CREATE INDEX IF NOT EXISTS idx_hv_epoch_b2 ON hash_variants(key_epoch, band_2);
CREATE INDEX IF NOT EXISTS idx_hv_epoch_b3 ON hash_variants(key_epoch, band_3);
CREATE INDEX IF NOT EXISTS idx_hv_epoch_b4 ON hash_variants(key_epoch, band_4);
"#;

pub struct PgBackend {
    client: Client,
    pub id_to_uuid: HashMap<u64, String>,
}

impl PgBackend {
    /// Connects to PostgreSQL, ensures schema exists, and loads existing clusters into `store`.
    pub async fn connect_and_load(
        database_url: &str,
        store: &mut PrismStore,
        key_epoch_filter: u32,
    ) -> Result<(Self, Vec<(u64, String, usize, [u8; GLOBAL_HASH_BYTES])>), String> {
        let (client, connection) = tokio_postgres::connect(database_url, NoTls)
            .await
            .map_err(|e| format!("postgres connect failed: {}", e))?;

        tokio::spawn(async move {
            if let Err(e) = connection.await {
                eprintln!("postgres connection error: {}", e);
            }
        });

        client
            .batch_execute(INIT_SQL)
            .await
            .map_err(|e| format!("postgres schema init failed: {}", e))?;

        let rows = client
            .query(
                "SELECT cluster_id::text, category, key_epoch, centroid_hash, composite_keypoints \
                 FROM signature_clusters WHERE key_epoch = $1 ORDER BY created_at ASC",
                &[&(key_epoch_filter as i32)],
            )
            .await
            .map_err(|e| format!("postgres load failed: {}", e))?;

        let mut id_to_uuid = HashMap::with_capacity(rows.len());
        let mut loaded = Vec::with_capacity(rows.len());

        for row in rows {
            let uuid: String = row.get(0);
            let category: String = row.get(1);
            let epoch: i32 = row.get(2);
            let hash_bytes: Vec<u8> = row.get(3);
            let kp_bytes: Vec<u8> = row.get(4);

            let Ok(global_hash): Result<[u8; GLOBAL_HASH_BYTES], _> = hash_bytes.try_into() else {
                continue;
            };
            let keypoints = deserialize_keypoints(&kp_bytes).unwrap_or_default();
            let kp_count = keypoints.len();
            let sig = PrismSignature {
                global_hash,
                keypoints,
                key_epoch: epoch as u32,
            };
            let cid = store.insert_cluster(category.clone(), &sig);
            id_to_uuid.insert(cid, uuid);
            loaded.push((cid, category, kp_count, global_hash));
        }

        Ok((Self { client, id_to_uuid }, loaded))
    }

    /// Persists a newly banned cluster and its primary hash variant in PostgreSQL.
    pub async fn insert_cluster(
        &mut self,
        local_cid: u64,
        category: &str,
        sig: &PrismSignature,
    ) -> Result<(), String> {
        let kp_bytes = serialize_keypoints(&sig.keypoints, MAX_KEYPOINTS_BUFFER_BYTES)
            .unwrap_or_default();
        let epoch = sig.key_epoch as i32;
        let hash_slice: &[u8] = &sig.global_hash;
        let kp_slice: &[u8] = &kp_bytes;

        let row = self
            .client
            .query_one(
                "INSERT INTO signature_clusters (category, key_epoch, centroid_hash, composite_keypoints) \
                 VALUES ($1, $2, $3, $4) RETURNING cluster_id::text",
                &[&category, &epoch, &hash_slice, &kp_slice],
            )
            .await
            .map_err(|e| format!("postgres insert cluster failed: {}", e))?;

        let uuid: String = row.get(0);
        let [b1, b2, b3, b4] = lsh_bands_i32(&sig.global_hash);

        self.client
            .execute(
                "INSERT INTO hash_variants (cluster_id, key_epoch, full_hash, band_1, band_2, band_3, band_4, orb_descriptors) \
                 VALUES ($1::uuid, $2, $3, $4, $5, $6, $7, $8)",
                &[&uuid, &epoch, &hash_slice, &b1, &b2, &b3, &b4, &kp_slice],
            )
            .await
            .map_err(|e| format!("postgres insert variant failed: {}", e))?;

        self.id_to_uuid.insert(local_cid, uuid);
        Ok(())
    }

    /// Assimilates a high-confidence variant into `hash_variants` for an existing cluster.
    pub async fn assimilate_variant(&self, local_cid: u64, sig: &PrismSignature) {
        let Some(uuid) = self.id_to_uuid.get(&local_cid) else {
            return;
        };
        let kp_bytes = serialize_keypoints(&sig.keypoints, MAX_KEYPOINTS_BUFFER_BYTES)
            .unwrap_or_default();
        let [b1, b2, b3, b4] = lsh_bands_i32(&sig.global_hash);
        let epoch = sig.key_epoch as i32;
        let hash_slice: &[u8] = &sig.global_hash;
        let kp_slice: &[u8] = &kp_bytes;

        let _ = self
            .client
            .execute(
                "INSERT INTO hash_variants (cluster_id, key_epoch, full_hash, band_1, band_2, band_3, band_4, orb_descriptors) \
                 VALUES ($1::uuid, $2, $3, $4, $5, $6, $7, $8)",
                &[uuid, &epoch, &hash_slice, &b1, &b2, &b3, &b4, &kp_slice],
            )
            .await;
    }
}
