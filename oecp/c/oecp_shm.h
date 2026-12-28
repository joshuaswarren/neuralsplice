/* OECP-1.0 Non-Coherent Shared-Memory Fabric (`cxl_shm`) C99 Binding.
 *
 * Implements SPEC.md section 5.3 & section 8 invariants:
 *   1. Pointer-free base-relative 64-bit byte offsets only (no host virtual pointers).
 *   2. Cache-line (64 B) isolated header lines, directory slots, and payload alignment.
 *   3. Two-tiered lock (local lock + coarse fabric lease).
 *   4. Software visibility barrier (msync + memory barrier) before epoch publish
 *      and before reading newly published slots.
 *   5. Strict 0600 permissions and deterministic OECP_ERR_* error mapping.
 *
 * Binary layout matches oecp/oecp/cxl_shm.py bit-for-bit.
 */
#ifndef OECP_SHM_H
#define OECP_SHM_H

#include "oecp.h"

#ifdef __cplusplus
extern "C" {
#endif

#define OECP_CXL_MAGIC          0x4C58434Fu /* "OCXL" little-endian */
#define OECP_CXL_VERSION        1u
#define OECP_CXL_CACHE_LINE     64u
#define OECP_CXL_DIR_OFFSET     256u
#define OECP_CXL_SLOT_BYTES     64u
#define OECP_CXL_DEFAULT_SLOTS  32u
#define OECP_CXL_MAX_SLOTS      4096u
#define OECP_CXL_PAGE_BYTES     4096u

#define OECP_CXL_SLOT_VALID     (1u << 0)
#define OECP_CXL_SLOT_SEALED    (1u << 1)

typedef struct oecp_cxl_region oecp_cxl_region_t;

typedef struct oecp_cxl_slot_info {
    uint64_t slot_id;
    uint64_t prefix_hash_lo;
    uint64_t data_offset;
    uint64_t payload_len;
    uint64_t epoch;
    uint32_t payload_crc32;
    uint32_t state_flags;
    uint32_t layer_index;
    uint32_t token_count;
} oecp_cxl_slot_info_t;

typedef struct oecp_cxl_header_info {
    uint32_t version;
    uint32_t cache_line_bytes;
    uint32_t max_slots;
    uint64_t region_size;
    uint64_t dir_offset;
    uint64_t data_offset;
    uint64_t data_capacity;
    uint64_t publish_epoch;
    uint64_t fabric_lease_owner;
    uint64_t write_cursor;
    uint64_t active_slots;
} oecp_cxl_header_info_t;

/* Create a new 0600-mode cxl_shm region file at `path`.
 * Publishes the initialized region atomically, replacing a stale regular file
 * at `path` only if unlink_existing is true. */
oecp_status_t oecp_cxl_shm_create(const char *path,
                                  uint64_t data_capacity,
                                  uint32_t max_slots,
                                  bool unlink_existing,
                                  oecp_cxl_region_t **out_region);

/* Open an existing cxl_shm region file and validate magic, version, CRC, bounds,
 * and (when require_private_mode is true) 0600 permissions. */
oecp_status_t oecp_cxl_shm_open(const char *path,
                                bool require_private_mode,
                                oecp_cxl_region_t **out_region);

void oecp_cxl_shm_close(oecp_cxl_region_t *region);

/* Inspect region header metadata (refreshes reader visibility first). */
oecp_status_t oecp_cxl_shm_header(oecp_cxl_region_t *region,
                                  oecp_cxl_header_info_t *out_info);

/* Coarse fabric-level lease acquire/release (returns OECP_ERR_BUSY if held by another owner). */
oecp_status_t oecp_cxl_shm_lease_acquire(oecp_cxl_region_t *region, uint64_t owner_id);
oecp_status_t oecp_cxl_shm_lease_release(oecp_cxl_region_t *region, uint64_t owner_id);

/* Publish a payload at a 64-byte aligned base-relative offset, flush dirty lines
 * (software visibility barrier), and advance publish_epoch. */
oecp_status_t oecp_cxl_shm_publish(oecp_cxl_region_t *region,
                                   uint64_t owner_id,
                                   uint64_t slot_id,
                                   uint64_t prefix_hash_lo,
                                   uint32_t layer_index,
                                   uint32_t token_count,
                                   const uint8_t *payload,
                                   size_t payload_len,
                                   oecp_cxl_slot_info_t *out_slot);

/* Zero-copy read view into mapped region for `slot_id`. Validates entry CRC,
 * bounds, cache-line alignment, and payload CRC-32. */
oecp_status_t oecp_cxl_shm_read_view(oecp_cxl_region_t *region,
                                     uint64_t slot_id,
                                     oecp_cxl_slot_info_t *out_slot,
                                     const uint8_t **out_ptr);

/* Clear all slots and zero data arena (prevents cross-request state leakage). */
oecp_status_t oecp_cxl_shm_reset(oecp_cxl_region_t *region, uint64_t owner_id);

#ifdef __cplusplus
}
#endif
#endif /* OECP_SHM_H */
