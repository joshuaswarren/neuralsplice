/* C99 Test Suite for OECP-1.0 ABI (oecp.h/oecp.c) and cxl_shm (oecp_shm.h/oecp_shm.c). */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1  /* Expose O_NOFOLLOW and mkdtemp. */
#endif

#include "oecp.h"
#include "oecp_shm.h"

#include <assert.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct fake_session {
    uint32_t pos;
    uint32_t fail_managed_invariant;
} fake_session_t;

typedef struct fake_engine {
    const char *caps_json;
    uint32_t    fail_managed_invariant;
} fake_engine_t;

static oecp_status_t fake_caps(void *ctx, char *buf, size_t cap, size_t *out_len) {
    fake_engine_t *fe = (fake_engine_t *)ctx;
    size_t n = strlen(fe->caps_json);
    *out_len = n;
    if (!buf || cap < n) {
        return OECP_ERR_CAPACITY;
    }
    memcpy(buf, fe->caps_json, n);
    return OECP_OK;
}

static oecp_status_t fake_open(void *ctx, oecp_str_t model_id, uint32_t max_ctx,
                               uint64_t vocab_fp, uint32_t flags, void **out_sess_ctx) {
    fake_engine_t *fe = (fake_engine_t *)ctx;
    fake_session_t *fs;
    (void)model_id;
    (void)max_ctx;
    (void)vocab_fp;
    (void)flags;
    fs = (fake_session_t *)calloc(1u, sizeof(fake_session_t));
    if (!fs) {
        return OECP_ERR_CAPACITY;
    }
    fs->fail_managed_invariant = fe->fail_managed_invariant;
    *out_sess_ctx = fs;
    return OECP_OK;
}

static oecp_status_t fake_reset(void *sess_ctx) {
    fake_session_t *fs = (fake_session_t *)sess_ctx;
    fs->pos = 0u;
    return OECP_OK;
}

static void fake_close(void *sess_ctx) {
    free(sess_ctx);
}

static oecp_status_t fake_prefill(void *sess_ctx, const uint32_t *tokens, uint32_t n_tokens,
                                  uint32_t pos0, uint32_t flags, uint32_t *out_next_token,
                                  oecp_step_metrics_t *out_metrics) {
    fake_session_t *fs = (fake_session_t *)sess_ctx;
    (void)flags;
    fs->pos = pos0 + n_tokens;
    *out_next_token = tokens[n_tokens - 1u] + 1u;
    if (out_metrics) {
        memset(out_metrics, 0, sizeof(*out_metrics));
        out_metrics->logit_margin  = 3.5f;
        out_metrics->top1_prob     = 0.92f;
        out_metrics->entropy_nats  = 0.25f;
        out_metrics->valid_flags   = OECP_METRICS_VALID_MARGIN | OECP_METRICS_VALID_PROB | OECP_METRICS_VALID_ENTROPY;
        out_metrics->kv_bytes_used = (uint64_t)fs->pos * 1024u;
        out_metrics->decode_us     = 42u;
    }
    return OECP_OK;
}

static oecp_status_t fake_verify(void *sess_ctx, const oecp_verify_req_t *req, oecp_verify_resp_t *resp) {
    fake_session_t *fs = (fake_session_t *)sess_ctx;
    uint32_t i;
    for (i = 0; i < req->n_tokens; i++) {
        resp->argmax_ids[i] = req->tokens[i] + 10u;
    }
    resp->rows_evaluated = req->n_tokens;
    resp->eog_ordinal    = 0u;
    resp->verify_us      = 15u;
    fs->pos += resp->rows_evaluated;
    return OECP_OK;
}

static oecp_status_t fake_rewind(void *sess_ctx, uint32_t keep_pos) {
    fake_session_t *fs = (fake_session_t *)sess_ctx;
    fs->pos = keep_pos;
    return OECP_OK;
}

static oecp_status_t fake_managed(void *sess_ctx, const oecp_managed_req_t *req, oecp_managed_resp_t *resp) {
    fake_session_t *fs = (fake_session_t *)sess_ctx;
    if (fs->fail_managed_invariant) {
        resp->offered     = 2u;
        resp->accepted    = 3u; /* violates accepted <= offered */
        resp->n_emitted   = 4u;
        resp->verify_rows = 3u;
        return OECP_OK;
    }
    if ((req->flags & OECP_MANAGED_FLAG_DISABLE_SPEC) || req->max_k == 0u) {
        resp->offered           = 0u;
        resp->accepted          = 0u;
        resp->n_emitted         = 1u;
        resp->verify_rows       = 1u;
        resp->emitted_tokens[0] = req->anchor_token + 1u;
    } else {
        uint32_t acc = req->max_k > 1u ? 2u : req->max_k;
        uint32_t i;
        resp->offered     = req->max_k;
        resp->accepted    = acc;
        resp->n_emitted   = acc + 1u;
        resp->verify_rows = req->max_k + 1u;
        for (i = 0; i < resp->n_emitted; i++) {
            resp->emitted_tokens[i] = req->anchor_token + i + 1u;
        }
    }
    resp->eog_ordinal = 0u;
    resp->draft_us    = 5u;
    resp->verify_us   = 12u;
    resp->commit_us   = 2u;
    fs->pos += resp->n_emitted;
    return OECP_OK;
}

static void test_all_12_status_codes(void) {
    static const char *const expected[OECP_STATUS_COUNT] = {
        "OECP_OK",
        "OECP_ERR_UNSUPPORTED",
        "OECP_ERR_INVALID_ARG",
        "OECP_ERR_VOCAB_MISMATCH",
        "OECP_ERR_EXACTNESS_LIMIT",
        "OECP_ERR_ROLLBACK_RANGE",
        "OECP_ERR_STATE_FORMAT",
        "OECP_ERR_INTEGRITY",
        "OECP_ERR_CARRIER_MISMATCH",
        "OECP_ERR_CAPACITY",
        "OECP_ERR_BUSY",
        "OECP_ERR_INTERNAL"
    };
    uint32_t i;

    assert(oecp_abi_version() == 1u);
    assert(sizeof(oecp_step_metrics_t) == 32u);

    for (i = 0; i < OECP_STATUS_COUNT; i++) {
        oecp_status_t parsed = OECP_ERR_INTERNAL;
        const char *name = oecp_status_name((oecp_status_t)i);
        assert(oecp_status_is_valid((int32_t)i));
        assert(name != NULL);
        assert(strcmp(name, expected[i]) == 0);
        assert(oecp_status_from_name(name, &parsed) == OECP_OK);
        assert((uint32_t)parsed == i);
    }

    assert(!oecp_status_is_valid(-1));
    assert(!oecp_status_is_valid(12));
    assert(oecp_status_name((oecp_status_t)12) == NULL);
    {
        oecp_status_t out = OECP_OK;
        assert(oecp_status_from_name("OECP_ERR_NONEXISTENT", &out) == OECP_ERR_INVALID_ARG);
    }
}

static void test_descriptors_and_uds_framing(void) {
    oecp_transport_desc_t td;
    oecp_uds_frame_header_t hdr;
    oecp_uds_frame_header_t dec;
    uint8_t wire[OECP_UDS_HEADER_SIZE];

    memset(&td, 0, sizeof(td));
    td.size              = (uint32_t)sizeof(td);
    td.kind              = OECP_TRANSPORT_UDS_BIN;
    td.version           = OECP_ABI_VERSION;
    td.mode_bits         = 0600u;
    td.max_payload_bytes = OECP_UDS_MAX_PAYLOAD;
    td.supported         = true;
    assert(oecp_validate_transport_desc(&td) == OECP_OK);

    /* Non-0600 UDS mode must be rejected. */
    td.mode_bits = 0644u;
    assert(oecp_validate_transport_desc(&td) == OECP_ERR_INVALID_ARG);
    td.mode_bits = 0600u;
    td.max_payload_bytes = OECP_UDS_MAX_PAYLOAD + 1u;
    assert(oecp_validate_transport_desc(&td) == OECP_ERR_CAPACITY);

    /* Exact 24-byte UDS header encode/decode round-trip. */
    hdr.magic           = OECP_WIRE_MAGIC;
    hdr.version         = OECP_ABI_VERSION;
    hdr.opcode          = OECP_UDS_OP_VERIFY_BATCH;
    hdr.req_id          = 0x0102030405060708ULL;
    hdr.status_or_flags = OECP_VERIFY_FLAG_PREFIX;
    hdr.payload_len     = 128u;
    assert(oecp_uds_header_encode(&hdr, wire) == OECP_OK);
    assert(wire[0] == 'O' && wire[1] == 'E' && wire[2] == 'C' && wire[3] == 'P');
    assert(oecp_uds_header_decode(wire, OECP_UDS_MAX_PAYLOAD, &dec) == OECP_OK);
    assert(dec.magic == hdr.magic);
    assert(dec.version == hdr.version);
    assert(dec.opcode == hdr.opcode);
    assert(dec.req_id == hdr.req_id);
    assert(dec.status_or_flags == hdr.status_or_flags);
    assert(dec.payload_len == hdr.payload_len);

    /* Oversized frame rejected with OECP_ERR_CAPACITY. */
    hdr.payload_len = OECP_UDS_MAX_PAYLOAD + 1u;
    assert(oecp_uds_header_encode(&hdr, wire) == OECP_ERR_CAPACITY);

    /* Corrupt magic rejected with OECP_ERR_INTEGRITY. */
    wire[0] = 'X';
    assert(oecp_uds_header_decode(wire, OECP_UDS_MAX_PAYLOAD, &dec) == OECP_ERR_INTEGRITY);
}

static void test_engine_and_session_lifecycle(void) {
    fake_engine_t fe;
    oecp_capability_desc_t caps;
    oecp_engine_ops_t ops;
    oecp_engine_t *eng = NULL;
    oecp_session_t *sid = NULL;
    char buf[128];
    size_t out_len = 0;
    oecp_str_t mid;
    uint32_t prompt[3] = {10u, 20u, 30u};
    uint32_t next_tok = 0;
    oecp_step_metrics_t metrics;

    fe.caps_json = "{\"oecp_version\":\"1.0\"}";
    fe.fail_managed_invariant = 0u;

    memset(&caps, 0, sizeof(caps));
    caps.size                           = (uint32_t)sizeof(caps);
    caps.abi_version                    = OECP_ABI_VERSION;
    caps.supported_levels_mask          = OECP_LEVEL_0_BIT | OECP_LEVEL_1_BIT;
    caps.greedy_batched_exact_max_width = 4u;
    caps.rollback_strategy              = OECP_ROLLBACK_RING_SNAPSHOT;
    caps.rollback_max_depth             = 8;
    caps.carrier_layout                 = OECP_CARRIER_NONE;
    caps.vocab_size                     = 1000u;
    caps.vocab_fingerprint              = 0x1122334455667788ULL;
    caps.reference_mode                 = true;
    caps.rollback_exact                 = true;

    memset(&ops, 0, sizeof(ops));
    ops.size                  = (uint32_t)sizeof(ops);
    ops.get_capabilities_json = fake_caps;
    ops.session_open          = fake_open;
    ops.session_reset         = fake_reset;
    ops.session_close         = fake_close;
    ops.prefill               = fake_prefill;
    ops.verify_batch          = fake_verify;
    ops.commit_rewind         = fake_rewind;
    ops.managed_round         = fake_managed;

    assert(oecp_engine_create(&caps, &ops, &fe, &eng) == OECP_OK);

    /* L0 capabilities buffer sizing */
    assert(oecp_get_capabilities_json(eng, buf, 4u, &out_len) == OECP_ERR_CAPACITY);
    assert(out_len == strlen(fe.caps_json));
    assert(oecp_get_capabilities_json(eng, buf, sizeof(buf), &out_len) == OECP_OK);
    assert(memcmp(buf, fe.caps_json, out_len) == 0);

    /* L1 vocab mismatch fail-closed */
    mid.ptr = "test-model";
    mid.len = strlen(mid.ptr);
    assert(oecp_session_open(eng, mid, 64u, 0xDEADBEEFULL, 0u, &sid) == OECP_ERR_VOCAB_MISMATCH);
    assert(oecp_session_open(eng, mid, 64u, caps.vocab_fingerprint, 0u, &sid) == OECP_OK);

    /* Prefill */
    assert(oecp_prefill(sid, prompt, 3u, 1u, 0u, &next_tok, &metrics) == OECP_ERR_INVALID_ARG);
    assert(oecp_prefill(sid, prompt, 3u, 0u, 0u, &next_tok, &metrics) == OECP_OK);
    assert(next_tok == 31u);
    assert(metrics.decode_us == 42u);

    /* Verify batch exactness limit enforcement */
    {
        uint32_t cands[5] = {1u, 2u, 3u, 4u, 5u};
        uint32_t argmax[5] = {0};
        oecp_verify_req_t vreq;
        oecp_verify_resp_t vresp;

        memset(&vreq, 0, sizeof(vreq));
        memset(&vresp, 0, sizeof(vresp));
        vreq.size     = (uint32_t)sizeof(vreq);
        vreq.tokens   = cands;
        vreq.n_tokens = 5u;
        vreq.flags    = 0u;
        vresp.size       = (uint32_t)sizeof(vresp);
        vresp.argmax_ids = argmax;

        assert(oecp_verify_batch(sid, &vreq, &vresp) == OECP_ERR_EXACTNESS_LIMIT);
        vreq.n_tokens = 4u;
        assert(oecp_verify_batch(sid, &vreq, &vresp) == OECP_OK);
        assert(vresp.rows_evaluated == 4u);
        assert(argmax[0] == 11u && argmax[3] == 14u);

        /* Undersized ABI struct rejected */
        vreq.size = 4u;
        assert(oecp_verify_batch(sid, &vreq, &vresp) == OECP_ERR_INVALID_ARG);
    }

    /* Commit rewind within and beyond range */
    assert(oecp_commit_rewind(sid, 99u) == OECP_ERR_ROLLBACK_RANGE);
    assert(oecp_commit_rewind(sid, 3u) == OECP_OK);

    /* Managed round valid + invariant violation -> OECP_ERR_INTERNAL */
    {
        uint32_t emitted[8] = {0};
        oecp_managed_req_t mreq;
        oecp_managed_resp_t mresp;

        memset(&mreq, 0, sizeof(mreq));
        memset(&mresp, 0, sizeof(mresp));
        mreq.size         = (uint32_t)sizeof(mreq);
        mreq.anchor_token = 50u;
        mreq.max_k        = 4u;
        mresp.size           = (uint32_t)sizeof(mresp);
        mresp.emitted_tokens = emitted;

        assert(oecp_managed_round(sid, &mreq, &mresp) == OECP_OK);
        assert(mresp.offered == 4u && mresp.accepted == 2u && mresp.n_emitted == 3u);

        /* Overflow guard: max_k == UINT32_MAX must never wrap max_k + 1 to 0 */
        mreq.max_k = UINT32_MAX;
        assert(oecp_validate_managed_req(&mreq) == OECP_ERR_CAPACITY);
        assert(oecp_managed_round(sid, &mreq, &mresp) == OECP_ERR_CAPACITY);
        mreq.max_k = 4u;

        /* Overflow guard: accepted == UINT32_MAX, n_emitted == 0 must not pass */
        {
            oecp_managed_resp_t wrap_resp;
            memset(&wrap_resp, 0, sizeof(wrap_resp));
            wrap_resp.size           = (uint32_t)sizeof(wrap_resp);
            wrap_resp.emitted_tokens = emitted;
            wrap_resp.offered        = UINT32_MAX;
            wrap_resp.accepted       = UINT32_MAX;
            wrap_resp.n_emitted      = 0u;
            assert(oecp_validate_managed_resp(&wrap_resp, UINT32_MAX) == OECP_ERR_INTERNAL);
        }

        assert(oecp_session_reset(sid) == OECP_OK);
        oecp_session_close(sid);
        sid = NULL;

        /* Trigger invariant violation on a new session */
        fe.fail_managed_invariant = 1u;
        assert(oecp_session_open(eng, mid, 64u, caps.vocab_fingerprint, 0u, &sid) == OECP_OK);
        assert(oecp_managed_round(sid, &mreq, &mresp) == OECP_ERR_INTERNAL);
        oecp_session_close(sid);
    }

    oecp_engine_destroy(eng);

    /* Fail-closed OECP_ERR_UNSUPPORTED when vtable hooks are NULL */
    memset(&ops, 0, sizeof(ops));
    ops.size = (uint32_t)sizeof(ops);
    assert(oecp_engine_create(&caps, &ops, &fe, &eng) == OECP_OK);
    assert(oecp_get_capabilities_json(eng, buf, sizeof(buf), &out_len) == OECP_ERR_UNSUPPORTED);
    assert(oecp_session_open(eng, mid, 64u, caps.vocab_fingerprint, 0u, &sid) == OECP_ERR_UNSUPPORTED);
    oecp_engine_destroy(eng);
}

static void test_cxl_shm_roundtrip_and_negative_controls(void) {
    const char *tmp = getenv("TMPDIR");
    char dir[PATH_MAX], path[PATH_MAX];
    int n, fd;
    oecp_cxl_region_t *writer = NULL;
    oecp_cxl_region_t *reader = NULL;
    oecp_cxl_slot_info_t wslot;
    oecp_cxl_slot_info_t rslot;
    oecp_cxl_header_info_t hinfo;
    const uint8_t *view = NULL;
    const uint8_t payload[] = "OECP-1 cxl_shm zero-copy KV block payload 0123456789";
    struct stat st;

    n = snprintf(dir, sizeof(dir), "%s/oecp-XXXXXX", tmp && *tmp ? tmp : "/tmp");
    assert(n > 0 && (size_t)n < sizeof(dir) && mkdtemp(dir));
    n = snprintf(path, sizeof(path), "%s/test.shm", dir);
    assert(n > 0 && (size_t)n < sizeof(path));

    /* Create 0600 region */
    assert(oecp_cxl_shm_create(path, 8192u, 8u, true, &writer) == OECP_OK);
    fd = open(path, O_RDWR | O_NOFOLLOW);
    assert(fd >= 0 && fstat(fd, &st) == 0);
    assert((st.st_mode & 0777) == 0600);

    assert(oecp_cxl_shm_create(path, 8192u, 8u, false, &reader) == OECP_ERR_BUSY);
    assert(oecp_cxl_shm_create(path, INT64_MAX, 8u, true, &reader) == OECP_ERR_CAPACITY);
    assert(fstat(fd, &st) == 0 && st.st_nlink == 1);

    /* Publish and verify 64-byte alignment + visibility barrier */
    assert(oecp_cxl_shm_publish(writer, 101u, 1u, 0xCAFEBABEULL, 3u, 128u,
                                payload, sizeof(payload), &wslot) == OECP_OK);
    assert((wslot.data_offset % OECP_CXL_CACHE_LINE) == 0u);
    assert(wslot.data_offset >= OECP_CXL_PAGE_BYTES);
    assert(wslot.payload_len == sizeof(payload));

    /* Reader opens and reads zero-copy */
    assert(oecp_cxl_shm_open(path, true, &reader) == OECP_OK);
    assert(oecp_cxl_shm_header(reader, &hinfo) == OECP_OK);
    assert(hinfo.version == OECP_CXL_VERSION);
    assert(hinfo.cache_line_bytes == OECP_CXL_CACHE_LINE);
    assert(hinfo.active_slots == 1u);
    assert(hinfo.publish_epoch == 1u);

    assert(oecp_cxl_shm_read_view(reader, 1u, &rslot, &view) == OECP_OK);
    assert(rslot.payload_len == sizeof(payload));
    assert(rslot.layer_index == 3u && rslot.token_count == 128u);
    assert(memcmp(view, payload, sizeof(payload)) == 0);

    /* Lease contention -> OECP_ERR_BUSY */
    assert(oecp_cxl_shm_lease_acquire(writer, 101u) == OECP_OK);
    assert(oecp_cxl_shm_lease_acquire(reader, 202u) == OECP_ERR_BUSY);
    assert(oecp_cxl_shm_publish(reader, 202u, 2u, 0u, 0u, 0u, payload, sizeof(payload), &wslot) == OECP_ERR_BUSY);
    assert(oecp_cxl_shm_lease_release(writer, 101u) == OECP_OK);

    /* Capacity overflow -> OECP_ERR_CAPACITY */
    {
        uint8_t huge[9000];
        memset(huge, 0xAB, sizeof(huge));
        assert(oecp_cxl_shm_publish(writer, 101u, 2u, 0u, 0u, 0u, huge, sizeof(huge), &wslot) == OECP_ERR_CAPACITY);
    }

    /* Reset wipes slots & arena */
    assert(oecp_cxl_shm_reset(writer, 101u) == OECP_OK);
    assert(oecp_cxl_shm_read_view(reader, 1u, &rslot, &view) == OECP_ERR_INVALID_ARG);

    oecp_cxl_shm_close(reader);
    oecp_cxl_shm_close(writer);

    /* Negative controls: crafted dir_offset wraparound (2^64 - 2048, max_slots = 32)
     * and oversized max_slots (> OECP_CXL_MAX_SLOTS) with VALID header CRC-32 must
     * fail closed with OECP_ERR_INTEGRITY. */
    {
        uint8_t hdr[52];
        uint32_t crc;
        uint64_t wrap_dir = UINT64_MAX - 2047ULL; /* 2^64 - 2048 (64-byte aligned) */
        uint32_t slots_32 = 32u;
        uint32_t slots_too_many = OECP_CXL_MAX_SLOTS + 1u;
        uint64_t orig_dir = OECP_CXL_DIR_OFFSET;
        assert(pread(fd, hdr, sizeof(hdr), 0) == (ssize_t)sizeof(hdr));

        /* Crafted wraparound dir_offset = 2^64 - 2048, max_slots = 32 */
        hdr[12] = (uint8_t)(slots_32 & 0xFFu);
        hdr[13] = (uint8_t)((slots_32 >> 8) & 0xFFu);
        hdr[14] = (uint8_t)((slots_32 >> 16) & 0xFFu);
        hdr[15] = (uint8_t)((slots_32 >> 24) & 0xFFu);
        {
            unsigned int b;
            for (b = 0; b < 8u; b++) {
                hdr[24u + b] = (uint8_t)((wrap_dir >> (8u * b)) & 0xFFu);
            }
        }
        crc = oecp_crc32(0u, hdr, 48u);
        hdr[48] = (uint8_t)(crc & 0xFFu);
        hdr[49] = (uint8_t)((crc >> 8) & 0xFFu);
        hdr[50] = (uint8_t)((crc >> 16) & 0xFFu);
        hdr[51] = (uint8_t)((crc >> 24) & 0xFFu);
        assert(pwrite(fd, hdr, sizeof(hdr), 0) == (ssize_t)sizeof(hdr));
        assert(oecp_cxl_shm_open(path, true, &reader) == OECP_ERR_INTEGRITY);

        /* Crafted max_slots > OECP_CXL_MAX_SLOTS with valid dir_offset and CRC-32 */
        hdr[12] = (uint8_t)(slots_too_many & 0xFFu);
        hdr[13] = (uint8_t)((slots_too_many >> 8) & 0xFFu);
        hdr[14] = (uint8_t)((slots_too_many >> 16) & 0xFFu);
        hdr[15] = (uint8_t)((slots_too_many >> 24) & 0xFFu);
        {
            unsigned int b;
            for (b = 0; b < 8u; b++) {
                hdr[24u + b] = (uint8_t)((orig_dir >> (8u * b)) & 0xFFu);
            }
        }
        crc = oecp_crc32(0u, hdr, 48u);
        hdr[48] = (uint8_t)(crc & 0xFFu);
        hdr[49] = (uint8_t)((crc >> 8) & 0xFFu);
        hdr[50] = (uint8_t)((crc >> 16) & 0xFFu);
        hdr[51] = (uint8_t)((crc >> 24) & 0xFFu);
        assert(pwrite(fd, hdr, sizeof(hdr), 0) == (ssize_t)sizeof(hdr));
        assert(oecp_cxl_shm_open(path, true, &reader) == OECP_ERR_INTEGRITY);

        /* Bad version -> OECP_ERR_STATE_FORMAT, bad magic -> OECP_ERR_INTEGRITY */
        {
            uint8_t bad_ver[4] = {2u, 0u, 0u, 0u};
            uint8_t bad_magic[4] = {'N', 'O', 'P', 'E'};
            assert(pwrite(fd, bad_ver, 4u, 4) == 4);
            assert(oecp_cxl_shm_open(path, true, &reader) == OECP_ERR_STATE_FORMAT);
            assert(pwrite(fd, bad_magic, 4u, 0) == 4);
            assert(oecp_cxl_shm_open(path, true, &reader) == OECP_ERR_INTEGRITY);
        }
        /* Truncated file -> OECP_ERR_INTEGRITY */
        assert(ftruncate(fd, 128) == 0);
        assert(oecp_cxl_shm_open(path, true, &reader) == OECP_ERR_INTEGRITY);
        close(fd);
    }

    assert(oecp_cxl_shm_create(path, 8192u, 8u, true, &writer) == OECP_OK);
    assert(oecp_cxl_shm_open(path, true, &reader) == OECP_OK);
    oecp_cxl_shm_close(reader);
    oecp_cxl_shm_close(writer);
    assert(unlink(path) == 0);
    assert(symlink("absent", path) == 0);
    assert(oecp_cxl_shm_create(path, 8192u, 8u, true, &writer) == OECP_ERR_INVALID_ARG);
    {
        char target[16];
        assert(readlink(path, target, sizeof(target)) == 6 && memcmp(target, "absent", 6) == 0);
    }
    assert(unlink(path) == 0);
    assert(rmdir(dir) == 0);
}

int main(void) {
    test_all_12_status_codes();
    test_descriptors_and_uds_framing();
    test_engine_and_session_lifecycle();
    test_cxl_shm_roundtrip_and_negative_controls();
    printf("oecp C99 ABI + cxl_shm tests: ALL PASSED\n");
    return 0;
}
