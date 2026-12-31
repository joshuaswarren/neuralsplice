/* tier2_shm.h — Lock-free single-writer/single-reader shared-memory ABI
 * between Tier-1 (splice-core Zig hot loop) and Tier-2 (Apple ANE / NPU
 * neural metacontroller worker).
 *
 * Header-clean C99: translate-c'd directly into Zig (`tier2_bridge.zig`)
 * and mirrored byte-for-byte in Python (`tier2_ane/shm_bridge.py`).
 *
 * Concurrency contract:
 *   - Telemetry slot (bytes 64..1023): single writer Tier-1 -> single reader Tier-2.
 *     Protected by seqlock `telem_seq` (odd = writer active, even = stable).
 *   - Advisory slot (bytes 1024..2047): single writer Tier-2 -> single reader Tier-1.
 *     Protected by seqlock `advisory_seq` (odd = writer active, even = stable).
 *   - Zero-stall fail-open rule: Tier-1 NEVER spins waiting on an odd seqlock or
 *     stale TTL (`current_step > valid_until_step`); any contention, crash, or
 *     expired TTL immediately fails open to Tier-1 in <50 ns.
 */
#ifndef SPLICE_TIER2_SHM_H
#define SPLICE_TIER2_SHM_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TIER2_SHM_MAGIC              0x5432414Eu /* "T2AN" */
#define TIER2_SHM_ABI_VERSION        1u
#define TIER2_WINDOW_STEPS           16u
#define TIER2_FEATURE_DIM            8u
#define TIER2_SHM_BYTES              4096u

#define TIER2_HDR_FLAG_WORKER_ONLINE (1u << 0)
#define TIER2_HDR_FLAG_ANE_HARDWARE  (1u << 1)

#define TIER2_HW_XKV_PREFILL_NODE    (1u << 0)
#define TIER2_HW_DUAL_QUANT_DECODE   (1u << 1)
#define TIER2_HW_LOW_VRAM_OFFLOAD    (1u << 2)

#define TIER2_MAX_PROPOSALS          8u

typedef enum tier2_preemptive_action {
    TIER2_ACTION_NONE               = 0u,
    TIER2_ACTION_ADJUST_SAMPLING    = 1u,
    TIER2_ACTION_DISABLE_SPEC       = 2u,
    TIER2_ACTION_ANCHOR_CHECKPOINT  = 3u,
    TIER2_ACTION_ESCALATE_PRECISION = 4u
} tier2_preemptive_action_t;

typedef enum tier2_phase_route {
    TIER2_ROUTE_KEEP_CURRENT        = 0u,
    TIER2_ROUTE_XKV_PREFILL_OFFLOAD = 1u,
    TIER2_ROUTE_DUAL_QUANT_SPLIT    = 2u,
    TIER2_ROUTE_FALLBACK_MONOLITH   = 3u
} tier2_phase_route_t;

typedef enum tier2_backend_kind {
    TIER2_BACKEND_NONE              = 0u,
    TIER2_BACKEND_CPU_REF           = 1u,
    TIER2_BACKEND_APPLE_ANE_H13     = 2u,
    TIER2_BACKEND_APPLE_ANE_H14     = 3u,
    TIER2_BACKEND_APPLE_COREML_ANE  = 4u,
    TIER2_BACKEND_HAILO_10H_USB     = 5u
} tier2_backend_kind_t;

typedef struct tier2_shm_header {
    uint32_t magic;
    uint32_t abi_version;
    uint32_t window_steps;
    uint32_t feature_dim;
    uint32_t flags;
    uint32_t default_ttl_steps;
    uint8_t  _pad0[40];
} tier2_shm_header_t;

typedef struct tier2_telemetry_slot {
    uint64_t telem_seq;
    uint64_t latest_step;
    uint64_t latest_timestamp_ns;
    uint32_t draft_k_cur;
    uint32_t moe_k_train;
    float    vram_pressure;
    float    kv_occupancy;
    uint32_t prompt_tokens;
    uint32_t hardware_flags;
    uint32_t valid_steps;
    uint32_t misses;     /* rejections among last eight tested proposals */
    uint32_t recurrence; /* longest matching suffix at lags 1..8, capped at 8 */
    float cycle_progress; /* suffix matches / period, capped at two; formerly zero padding */
    float    window_features[TIER2_WINDOW_STEPS][TIER2_FEATURE_DIM];
    /* Realized last-round outcome + per-proposal margin vector (Owner C lever).
       All zeros when the engine cannot supply margins — consumers must treat
       margin_proposals_n==0 as "no margin data", never as a low-confidence
       signal. margin_last[i] is the drafter's own confidence for proposal i
       of the last completed round (engine-internal signal surfaced here). */
    uint32_t offered_last;
    uint32_t matched_last;
    uint32_t zero_match_run;  /* consecutive spec rounds with zero accepts, cap 8 */
    uint32_t margin_proposals_n; /* 0..TIER2_MAX_PROPOSALS: valid entries in margin_last */
    float    margin_last[8];  /* per-proposal margins, last draft round */
    uint8_t  _pad2[336];
} tier2_telemetry_slot_t;

typedef struct tier2_advisory_slot {
    uint64_t advisory_seq;
    uint64_t issued_step;
    uint64_t valid_until_step;
    uint64_t issued_timestamp_ns;
    float    ane_exec_us;
    float    proactive_spiral_prob;
    float    spiral_prob_h8;
    float    spiral_prob_h16;
    uint32_t preemptive_action;
    uint32_t recommended_moe_k;
    uint8_t  eq4_rescale_enabled;
    uint8_t  _pad_eq4[3];
    float    eq4_alpha_hint;
    float    moe_difficulty_score;
    uint32_t recommended_phase_route;
    float    route_confidence;
    uint32_t backend_kind;
    uint64_t worker_alive_epoch;
    uint8_t  _pad3[936];
} tier2_advisory_slot_t;

typedef struct tier2_shm_stats {
    uint64_t tier2_heartbeat_ns;
    uint64_t tier2_inferences_total;
    uint64_t tier2_ane_jobs_total;
    uint64_t tier1_polls_total;
    uint64_t tier1_advisories_applied;
    uint64_t tier1_stale_fallbacks;
    uint64_t tier1_torn_fallbacks;
    uint8_t  _pad4[1992];
} tier2_shm_stats_t;

typedef struct tier2_shm_region {
    tier2_shm_header_t     header;
    tier2_telemetry_slot_t telemetry;
    tier2_advisory_slot_t  advisory;
    tier2_shm_stats_t      stats;
} tier2_shm_region_t;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(tier2_shm_header_t) == 64, "header must be 64B");
_Static_assert(sizeof(tier2_telemetry_slot_t) == 960, "telemetry slot must be 960B");
_Static_assert(sizeof(tier2_advisory_slot_t) == 1024, "advisory slot must be 1024B");
_Static_assert(sizeof(tier2_shm_stats_t) == 2048, "stats must be 2048B");
_Static_assert(sizeof(tier2_shm_region_t) == TIER2_SHM_BYTES, "region must be 4096B");
_Static_assert(offsetof(tier2_shm_region_t, telemetry) == 64, "telemetry offset 64");
_Static_assert(offsetof(tier2_shm_region_t, advisory) == 1024, "advisory offset 1024");
_Static_assert(offsetof(tier2_shm_region_t, stats) == 2048, "stats offset 2048");
#endif

#ifdef __cplusplus
}
#endif

#endif /* SPLICE_TIER2_SHM_H */
