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

uint32_t oecp_crc32(uint32_t init_crc, const uint8_t *data, size_t len) {
    uint32_t crc = init_crc ^ 0xFFFFFFFFu;
    size_t i;
    int bit;

    if (!data && len > 0u) {
        return init_crc;
    }
    for (i = 0; i < len; i++) {
        crc ^= (uint32_t)data[i];
        for (bit = 0; bit < 8; bit++) {
            uint32_t mask = (uint32_t)(-(int32_t)(crc & 1u));
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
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
