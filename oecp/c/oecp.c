/* OECP-1.0 Pure C99 Reference Implementation (oecp.h). */
#include "oecp.h"

#include <stdlib.h>
#include <string.h>

struct oecp_engine {
    oecp_capability_desc_t caps;
    oecp_engine_ops_t      ops;
    void                  *ctx;
};

struct oecp_session {
    oecp_engine_t *eng;
    void          *sess_ctx;
    uint32_t       max_ctx;
    uint32_t       pos;
};

static const char *const k_status_names[OECP_STATUS_COUNT] = {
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

static void put_le16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void put_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void put_le64(uint8_t *p, uint64_t v) {
    put_le32(p, (uint32_t)(v & 0xFFFFFFFFu));
    put_le32(p + 4, (uint32_t)((v >> 32) & 0xFFFFFFFFu));
}

static uint16_t get_le16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t get_le32(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static uint64_t get_le64(const uint8_t *p) {
    return (uint64_t)get_le32(p) | ((uint64_t)get_le32(p + 4) << 32);
}

uint32_t oecp_abi_version(void) {
    return OECP_ABI_VERSION;
}

bool oecp_status_is_valid(int32_t code) {
    return code >= 0 && code < (int32_t)OECP_STATUS_COUNT;
}

const char *oecp_status_name(oecp_status_t status) {
    int32_t code = (int32_t)status;
    if (!oecp_status_is_valid(code)) {
        return NULL;
    }
    return k_status_names[code];
}

oecp_status_t oecp_status_from_name(const char *name, oecp_status_t *out_status) {
    uint32_t i;
    if (!name || !out_status) {
        return OECP_ERR_INVALID_ARG;
    }
    for (i = 0; i < OECP_STATUS_COUNT; i++) {
        if (strcmp(name, k_status_names[i]) == 0) {
            *out_status = (oecp_status_t)i;
            return OECP_OK;
        }
    }
    return OECP_ERR_INVALID_ARG;
}

oecp_status_t oecp_validate_capability_desc(const oecp_capability_desc_t *caps) {
    if (!caps || caps->size < sizeof(oecp_capability_desc_t)) {
        return OECP_ERR_INVALID_ARG;
    }
    if (caps->abi_version != OECP_ABI_VERSION) {
        return OECP_ERR_STATE_FORMAT;
    }
    if ((caps->supported_levels_mask & OECP_LEVEL_0_BIT) == 0u) {
        return OECP_ERR_INVALID_ARG;
    }
    if (caps->greedy_batched_exact_max_width == 0u) {
        return OECP_ERR_INVALID_ARG;
    }
    if (caps->rollback_strategy > OECP_ROLLBACK_WINDOW_ONLY) {
        return OECP_ERR_INVALID_ARG;
    }
    if (caps->carrier_layout > OECP_CARRIER_CONCAT_ATTN) {
        return OECP_ERR_CARRIER_MISMATCH;
    }
    return OECP_OK;
}

oecp_status_t oecp_validate_transport_desc(const oecp_transport_desc_t *desc) {
    if (!desc || desc->size < sizeof(oecp_transport_desc_t)) {
        return OECP_ERR_INVALID_ARG;
    }
    if (desc->kind < OECP_TRANSPORT_HTTP || desc->kind > OECP_TRANSPORT_XKV1) {
        return OECP_ERR_UNSUPPORTED;
    }
    if (desc->supported) {
        if (desc->version != OECP_ABI_VERSION) {
            return OECP_ERR_STATE_FORMAT;
        }
        if (desc->kind == OECP_TRANSPORT_UDS_BIN) {
            if (desc->max_payload_bytes == 0u || desc->max_payload_bytes > OECP_UDS_MAX_PAYLOAD) {
                return OECP_ERR_CAPACITY;
            }
            if ((desc->mode_bits & 0777u) != OECP_SOCKET_MODE) {
                return OECP_ERR_INVALID_ARG;
            }
        }
        if (desc->kind == OECP_TRANSPORT_CXL_SHM || desc->kind == OECP_TRANSPORT_SHM_SPSC) {
            if ((desc->mode_bits & 0777u) != OECP_SOCKET_MODE) {
                return OECP_ERR_INVALID_ARG;
            }
        }
    }
    return OECP_OK;
}

oecp_status_t oecp_validate_verify_req(const oecp_verify_req_t *req, uint32_t max_exact_width) {
    if (!req || req->size < sizeof(oecp_verify_req_t)) {
        return OECP_ERR_INVALID_ARG;
    }
    if (!req->tokens || req->n_tokens == 0u) {
        return OECP_ERR_INVALID_ARG;
    }
    if (max_exact_width > 0u && req->n_tokens > max_exact_width &&
        (req->flags & OECP_VERIFY_FLAG_ALLOW_INEXACT) == 0u) {
        return OECP_ERR_EXACTNESS_LIMIT;
    }
    return OECP_OK;
}

oecp_status_t oecp_validate_verify_resp(const oecp_verify_resp_t *resp, uint32_t n_tokens) {
    if (!resp || resp->size < sizeof(oecp_verify_resp_t)) {
        return OECP_ERR_INVALID_ARG;
    }
    if (!resp->argmax_ids) {
        return OECP_ERR_INVALID_ARG;
    }
    if (resp->rows_evaluated > n_tokens) {
        return OECP_ERR_INTERNAL;
    }
    if (resp->eog_ordinal > resp->rows_evaluated) {
        return OECP_ERR_INTERNAL;
    }
    return OECP_OK;
}

oecp_status_t oecp_validate_managed_req(const oecp_managed_req_t *req) {
    if (!req || req->size < sizeof(oecp_managed_req_t)) {
        return OECP_ERR_INVALID_ARG;
    }
    if (req->max_k == UINT32_MAX) {
        return OECP_ERR_CAPACITY;
    }
    return OECP_OK;
}

oecp_status_t oecp_validate_managed_resp(const oecp_managed_resp_t *resp, uint32_t max_k) {
    if (!resp || resp->size < sizeof(oecp_managed_resp_t)) {
        return OECP_ERR_INVALID_ARG;
    }
    if (!resp->emitted_tokens) {
        return OECP_ERR_INVALID_ARG;
    }
    /* Hard protocol invariants (SPEC.md section 4.2.5):
     *   offered <= max_k
     *   accepted <= offered
     *   n_emitted == accepted + 1  (guard UINT32_MAX against wrap)
     */
    if (resp->accepted == UINT32_MAX ||
        resp->offered > max_k ||
        resp->accepted > resp->offered ||
        resp->n_emitted != resp->accepted + 1u) {
        return OECP_ERR_INTERNAL;
    }
    if (resp->eog_ordinal > resp->n_emitted) {
        return OECP_ERR_INTERNAL;
    }
    return OECP_OK;
}

oecp_status_t oecp_uds_header_encode(const oecp_uds_frame_header_t *hdr,
                                     uint8_t out_buf[OECP_UDS_HEADER_SIZE]) {
    if (!hdr || !out_buf) {
        return OECP_ERR_INVALID_ARG;
    }
    if (hdr->magic != OECP_WIRE_MAGIC) {
        return OECP_ERR_INTEGRITY;
    }
    if (hdr->version != OECP_ABI_VERSION) {
        return OECP_ERR_INTEGRITY;
    }
    if (hdr->payload_len > OECP_UDS_MAX_PAYLOAD) {
        return OECP_ERR_CAPACITY;
    }
    put_le32(out_buf + 0, hdr->magic);
    put_le16(out_buf + 4, hdr->version);
    put_le16(out_buf + 6, hdr->opcode);
    put_le64(out_buf + 8, hdr->req_id);
    put_le32(out_buf + 16, hdr->status_or_flags);
    put_le32(out_buf + 20, hdr->payload_len);
    return OECP_OK;
}

oecp_status_t oecp_uds_header_decode(const uint8_t in_buf[OECP_UDS_HEADER_SIZE],
                                     uint32_t max_payload,
                                     oecp_uds_frame_header_t *out_hdr) {
    oecp_uds_frame_header_t h;
    uint32_t limit;

    if (!in_buf || !out_hdr) {
        return OECP_ERR_INVALID_ARG;
    }
    limit = (max_payload == 0u || max_payload > OECP_UDS_MAX_PAYLOAD)
          ? OECP_UDS_MAX_PAYLOAD
          : max_payload;

    h.magic           = get_le32(in_buf + 0);
    h.version         = get_le16(in_buf + 4);
    h.opcode          = get_le16(in_buf + 6);
    h.req_id          = get_le64(in_buf + 8);
    h.status_or_flags = get_le32(in_buf + 16);
    h.payload_len     = get_le32(in_buf + 20);

    if (h.magic != OECP_WIRE_MAGIC || h.version != OECP_ABI_VERSION) {
        return OECP_ERR_INTEGRITY;
    }
    if (h.payload_len > limit) {
        return OECP_ERR_CAPACITY;
    }
    *out_hdr = h;
    return OECP_OK;
}

/* Eight reflected IEEE CRC-32 steps (polynomial 0xEDB88320) for each byte. */
static const uint32_t crc32_table[256] = {
    0x00000000u, 0x77073096u, 0xee0e612cu, 0x990951bau, 0x076dc419u, 0x706af48fu, 0xe963a535u, 0x9e6495a3u,
    0x0edb8832u, 0x79dcb8a4u, 0xe0d5e91eu, 0x97d2d988u, 0x09b64c2bu, 0x7eb17cbdu, 0xe7b82d07u, 0x90bf1d91u,
    0x1db71064u, 0x6ab020f2u, 0xf3b97148u, 0x84be41deu, 0x1adad47du, 0x6ddde4ebu, 0xf4d4b551u, 0x83d385c7u,
    0x136c9856u, 0x646ba8c0u, 0xfd62f97au, 0x8a65c9ecu, 0x14015c4fu, 0x63066cd9u, 0xfa0f3d63u, 0x8d080df5u,
    0x3b6e20c8u, 0x4c69105eu, 0xd56041e4u, 0xa2677172u, 0x3c03e4d1u, 0x4b04d447u, 0xd20d85fdu, 0xa50ab56bu,
    0x35b5a8fau, 0x42b2986cu, 0xdbbbc9d6u, 0xacbcf940u, 0x32d86ce3u, 0x45df5c75u, 0xdcd60dcfu, 0xabd13d59u,
    0x26d930acu, 0x51de003au, 0xc8d75180u, 0xbfd06116u, 0x21b4f4b5u, 0x56b3c423u, 0xcfba9599u, 0xb8bda50fu,
    0x2802b89eu, 0x5f058808u, 0xc60cd9b2u, 0xb10be924u, 0x2f6f7c87u, 0x58684c11u, 0xc1611dabu, 0xb6662d3du,
    0x76dc4190u, 0x01db7106u, 0x98d220bcu, 0xefd5102au, 0x71b18589u, 0x06b6b51fu, 0x9fbfe4a5u, 0xe8b8d433u,
    0x7807c9a2u, 0x0f00f934u, 0x9609a88eu, 0xe10e9818u, 0x7f6a0dbbu, 0x086d3d2du, 0x91646c97u, 0xe6635c01u,
    0x6b6b51f4u, 0x1c6c6162u, 0x856530d8u, 0xf262004eu, 0x6c0695edu, 0x1b01a57bu, 0x8208f4c1u, 0xf50fc457u,
    0x65b0d9c6u, 0x12b7e950u, 0x8bbeb8eau, 0xfcb9887cu, 0x62dd1ddfu, 0x15da2d49u, 0x8cd37cf3u, 0xfbd44c65u,
    0x4db26158u, 0x3ab551ceu, 0xa3bc0074u, 0xd4bb30e2u, 0x4adfa541u, 0x3dd895d7u, 0xa4d1c46du, 0xd3d6f4fbu,
    0x4369e96au, 0x346ed9fcu, 0xad678846u, 0xda60b8d0u, 0x44042d73u, 0x33031de5u, 0xaa0a4c5fu, 0xdd0d7cc9u,
    0x5005713cu, 0x270241aau, 0xbe0b1010u, 0xc90c2086u, 0x5768b525u, 0x206f85b3u, 0xb966d409u, 0xce61e49fu,
    0x5edef90eu, 0x29d9c998u, 0xb0d09822u, 0xc7d7a8b4u, 0x59b33d17u, 0x2eb40d81u, 0xb7bd5c3bu, 0xc0ba6cadu,
    0xedb88320u, 0x9abfb3b6u, 0x03b6e20cu, 0x74b1d29au, 0xead54739u, 0x9dd277afu, 0x04db2615u, 0x73dc1683u,
    0xe3630b12u, 0x94643b84u, 0x0d6d6a3eu, 0x7a6a5aa8u, 0xe40ecf0bu, 0x9309ff9du, 0x0a00ae27u, 0x7d079eb1u,
    0xf00f9344u, 0x8708a3d2u, 0x1e01f268u, 0x6906c2feu, 0xf762575du, 0x806567cbu, 0x196c3671u, 0x6e6b06e7u,
    0xfed41b76u, 0x89d32be0u, 0x10da7a5au, 0x67dd4accu, 0xf9b9df6fu, 0x8ebeeff9u, 0x17b7be43u, 0x60b08ed5u,
    0xd6d6a3e8u, 0xa1d1937eu, 0x38d8c2c4u, 0x4fdff252u, 0xd1bb67f1u, 0xa6bc5767u, 0x3fb506ddu, 0x48b2364bu,
    0xd80d2bdau, 0xaf0a1b4cu, 0x36034af6u, 0x41047a60u, 0xdf60efc3u, 0xa867df55u, 0x316e8eefu, 0x4669be79u,
    0xcb61b38cu, 0xbc66831au, 0x256fd2a0u, 0x5268e236u, 0xcc0c7795u, 0xbb0b4703u, 0x220216b9u, 0x5505262fu,
    0xc5ba3bbeu, 0xb2bd0b28u, 0x2bb45a92u, 0x5cb36a04u, 0xc2d7ffa7u, 0xb5d0cf31u, 0x2cd99e8bu, 0x5bdeae1du,
    0x9b64c2b0u, 0xec63f226u, 0x756aa39cu, 0x026d930au, 0x9c0906a9u, 0xeb0e363fu, 0x72076785u, 0x05005713u,
    0x95bf4a82u, 0xe2b87a14u, 0x7bb12baeu, 0x0cb61b38u, 0x92d28e9bu, 0xe5d5be0du, 0x7cdcefb7u, 0x0bdbdf21u,
    0x86d3d2d4u, 0xf1d4e242u, 0x68ddb3f8u, 0x1fda836eu, 0x81be16cdu, 0xf6b9265bu, 0x6fb077e1u, 0x18b74777u,
    0x88085ae6u, 0xff0f6a70u, 0x66063bcau, 0x11010b5cu, 0x8f659effu, 0xf862ae69u, 0x616bffd3u, 0x166ccf45u,
    0xa00ae278u, 0xd70dd2eeu, 0x4e048354u, 0x3903b3c2u, 0xa7672661u, 0xd06016f7u, 0x4969474du, 0x3e6e77dbu,
    0xaed16a4au, 0xd9d65adcu, 0x40df0b66u, 0x37d83bf0u, 0xa9bcae53u, 0xdebb9ec5u, 0x47b2cf7fu, 0x30b5ffe9u,
    0xbdbdf21cu, 0xcabac28au, 0x53b39330u, 0x24b4a3a6u, 0xbad03605u, 0xcdd70693u, 0x54de5729u, 0x23d967bfu,
    0xb3667a2eu, 0xc4614ab8u, 0x5d681b02u, 0x2a6f2b94u, 0xb40bbe37u, 0xc30c8ea1u, 0x5a05df1bu, 0x2d02ef8du,
};

uint32_t oecp_crc32(uint32_t init_crc, const uint8_t *data, size_t len) {
    uint32_t crc = init_crc ^ 0xFFFFFFFFu;
    size_t i;

    if (!data) {
        return init_crc;
    }
    for (i = 0; i < len; i++) {
        crc = (crc >> 8) ^ crc32_table[(crc ^ data[i]) & 0xFFu];
    }
    return crc ^ 0xFFFFFFFFu;
}

oecp_status_t oecp_engine_create(const oecp_capability_desc_t *caps,
                                 const oecp_engine_ops_t *ops,
                                 void *ctx,
                                 oecp_engine_t **out_eng) {
    oecp_status_t st;
    oecp_engine_t *eng;

    if (!caps || !ops || !out_eng) {
        return OECP_ERR_INVALID_ARG;
    }
    if (ops->size < sizeof(oecp_engine_ops_t)) {
        return OECP_ERR_INVALID_ARG;
    }
    st = oecp_validate_capability_desc(caps);
    if (st != OECP_OK) {
        return st;
    }
    eng = (oecp_engine_t *)calloc(1u, sizeof(oecp_engine_t));
    if (!eng) {
        return OECP_ERR_CAPACITY;
    }
    eng->caps = *caps;
    eng->ops  = *ops;
    eng->ctx  = ctx;
    *out_eng  = eng;
    return OECP_OK;
}

void oecp_engine_destroy(oecp_engine_t *eng) {
    free(eng);
}

oecp_status_t oecp_get_capabilities_json(const oecp_engine_t *eng, char *buf, size_t cap, size_t *out_len) {
    if (!eng || !out_len) {
        return OECP_ERR_INVALID_ARG;
    }
    if (!eng->ops.get_capabilities_json) {
        return OECP_ERR_UNSUPPORTED;
    }
    return eng->ops.get_capabilities_json(eng->ctx, buf, cap, out_len);
}

oecp_status_t oecp_session_open(oecp_engine_t *eng, oecp_str_t model_id, uint32_t max_ctx,
                                uint64_t vocab_fp, uint32_t flags, oecp_session_t **out_sid) {
    oecp_status_t st;
    oecp_session_t *sid;
    void *sess_ctx = NULL;

    if (!eng || !out_sid || !model_id.ptr || model_id.len == 0u || max_ctx == 0u) {
        return OECP_ERR_INVALID_ARG;
    }
    if (!eng->ops.session_open) {
        return OECP_ERR_UNSUPPORTED;
    }
    if (eng->caps.vocab_fingerprint != 0u && vocab_fp != eng->caps.vocab_fingerprint) {
        return OECP_ERR_VOCAB_MISMATCH;
    }
    st = eng->ops.session_open(eng->ctx, model_id, max_ctx, vocab_fp, flags, &sess_ctx);
    if (st != OECP_OK) {
        return st;
    }
    sid = (oecp_session_t *)calloc(1u, sizeof(oecp_session_t));
    if (!sid) {
        if (eng->ops.session_close) {
            eng->ops.session_close(sess_ctx);
        }
        return OECP_ERR_CAPACITY;
    }
    sid->eng      = eng;
    sid->sess_ctx = sess_ctx;
    sid->max_ctx  = max_ctx;
    sid->pos      = 0u;
    *out_sid      = sid;
    return OECP_OK;
}

oecp_status_t oecp_session_reset(oecp_session_t *sid) {
    oecp_status_t st;

    if (!sid || !sid->eng) {
        return OECP_ERR_INVALID_ARG;
    }
    if (!sid->eng->ops.session_reset) {
        return OECP_ERR_UNSUPPORTED;
    }
    st = sid->eng->ops.session_reset(sid->sess_ctx);
    if (st == OECP_OK) {
        sid->pos = 0u;
    }
    return st;
}

void oecp_session_close(oecp_session_t *sid) {
    if (!sid) {
        return;
    }
    if (sid->eng && sid->eng->ops.session_close) {
        sid->eng->ops.session_close(sid->sess_ctx);
    }
    free(sid);
}

oecp_status_t oecp_prefill(oecp_session_t *sid, const uint32_t *tokens, uint32_t n_tokens,
                           uint32_t pos0, uint32_t flags, uint32_t *out_next_token,
                           oecp_step_metrics_t *out_metrics) {
    oecp_status_t st;

    if (!sid || !sid->eng || !tokens || n_tokens == 0u || !out_next_token) {
        return OECP_ERR_INVALID_ARG;
    }
    if (!sid->eng->ops.prefill) {
        return OECP_ERR_UNSUPPORTED;
    }
    if (pos0 != sid->pos) {
        return OECP_ERR_INVALID_ARG;
    }
    if (n_tokens > sid->max_ctx || pos0 > sid->max_ctx - n_tokens) {
        return OECP_ERR_CAPACITY;
    }
    st = sid->eng->ops.prefill(sid->sess_ctx, tokens, n_tokens, pos0, flags, out_next_token, out_metrics);
    if (st == OECP_OK) {
        sid->pos = pos0 + n_tokens;
    }
    return st;
}

oecp_status_t oecp_verify_batch(oecp_session_t *sid, const oecp_verify_req_t *req,
                                oecp_verify_resp_t *resp) {
    oecp_status_t st;

    if (!sid || !sid->eng || !req || !resp) {
        return OECP_ERR_INVALID_ARG;
    }
    if (!sid->eng->ops.verify_batch) {
        return OECP_ERR_UNSUPPORTED;
    }
    st = oecp_validate_verify_req(req, sid->eng->caps.greedy_batched_exact_max_width);
    if (st != OECP_OK) {
        return st;
    }
    if (resp->size < sizeof(oecp_verify_resp_t) || !resp->argmax_ids) {
        return OECP_ERR_INVALID_ARG;
    }
    if (req->n_tokens > sid->max_ctx || sid->pos > sid->max_ctx - req->n_tokens) {
        return OECP_ERR_CAPACITY;
    }
    st = sid->eng->ops.verify_batch(sid->sess_ctx, req, resp);
    if (st != OECP_OK) {
        return st;
    }
    st = oecp_validate_verify_resp(resp, req->n_tokens);
    if (st != OECP_OK) {
        return st;
    }
    sid->pos += resp->rows_evaluated;
    return OECP_OK;
}

oecp_status_t oecp_commit_rewind(oecp_session_t *sid, uint32_t keep_pos) {
    oecp_status_t st;

    if (!sid || !sid->eng) {
        return OECP_ERR_INVALID_ARG;
    }
    if (!sid->eng->ops.commit_rewind) {
        return OECP_ERR_UNSUPPORTED;
    }
    if (keep_pos > sid->pos) {
        return OECP_ERR_ROLLBACK_RANGE;
    }
    if (sid->eng->caps.rollback_max_depth >= 0) {
        uint32_t delta = sid->pos - keep_pos;
        if (delta > (uint32_t)sid->eng->caps.rollback_max_depth) {
            return OECP_ERR_ROLLBACK_RANGE;
        }
    }
    st = sid->eng->ops.commit_rewind(sid->sess_ctx, keep_pos);
    if (st == OECP_OK) {
        sid->pos = keep_pos;
    }
    return st;
}

oecp_status_t oecp_managed_round(oecp_session_t *sid, const oecp_managed_req_t *req,
                                 oecp_managed_resp_t *resp) {
    oecp_status_t st;
    uint32_t effective_max_k;

    if (!sid || !sid->eng || !req || !resp) {
        return OECP_ERR_INVALID_ARG;
    }
    if (!sid->eng->ops.managed_round) {
        return OECP_ERR_UNSUPPORTED;
    }
    st = oecp_validate_managed_req(req);
    if (st != OECP_OK) {
        return st;
    }
    if (resp->size < sizeof(oecp_managed_resp_t) || !resp->emitted_tokens) {
        return OECP_ERR_INVALID_ARG;
    }
    effective_max_k = (req->flags & OECP_MANAGED_FLAG_DISABLE_SPEC) ? 0u : req->max_k;
    if (effective_max_k == UINT32_MAX ||
        effective_max_k >= sid->max_ctx ||
        sid->pos > sid->max_ctx - (effective_max_k + 1u)) {
        return OECP_ERR_CAPACITY;
    }
    st = sid->eng->ops.managed_round(sid->sess_ctx, req, resp);
    if (st != OECP_OK) {
        return st;
    }
    st = oecp_validate_managed_resp(resp, effective_max_k);
    if (st != OECP_OK) {
        return st;
    }
    sid->pos += resp->n_emitted;
    return OECP_OK;
}
