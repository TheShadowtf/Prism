#ifndef PRISM_ENGINE_H
#define PRISM_ENGINE_H

#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PRISM_FLAG_LOW_ENTROPY_REJECTED 0x01
#define PRISM_FLAG_KEYED_PROJECTION     0x02

#define PRISM_OK                        0
#define PRISM_ERR_NULL_POINTER         -1
#define PRISM_ERR_INVALID_DIMENSIONS   -2
#define PRISM_ERR_LOW_ENTROPY          -3
#define PRISM_ERR_BUFFER_TOO_SMALL     -4

typedef struct {
    uint8_t  global_hash[48];        // 384-bit Global DWT+DCT Hash
    uint8_t  keypoints_buffer[2048]; // Serialized ORB Keypoints & Descriptors
    uint32_t keypoints_size;
    uint32_t key_epoch;              // Projection key epoch (0 = unkeyed)
    uint8_t  flags;                  // Bitflags (e.g., PRISM_FLAG_LOW_ENTROPY_REJECTED)
} PrismSignature;

// Computes signature from raw sRGB pixel buffer (3 bytes per pixel: R, G, B).
int32_t prism_compute_signature(
    const uint8_t* raw_srgb_pixels,
    uint32_t width,
    uint32_t height,
    const uint8_t* secret_seed,
    uint32_t secret_seed_len,
    uint32_t key_epoch,
    PrismSignature* out_sig
);

// Compares two signatures; returns true if match exceeds triage criteria.
bool prism_verify_match(
    const PrismSignature* sig1,
    const PrismSignature* sig2,
    float* out_global_similarity,
    uint32_t* out_inliers
);

// Merges candidate keypoints into composite array (returns bytes written).
uint32_t prism_merge_keypoints(
    const uint8_t* base_keypoints,
    uint32_t base_size,
    const uint8_t* new_keypoints,
    uint32_t new_size,
    uint8_t* out_merged_keypoints,
    uint32_t out_capacity
);

#ifdef __cplusplus
}
#endif

#endif // PRISM_ENGINE_H
