// ls_engine_stub.c — conformance stub implementing ls_engine.h with no
// real model: D = 64 fixed, identity hidden pass, checksum on full models.
// Exercises the LSP1 protocol on any host (no GPU/engine needed);
// engines replace this file with their real backend.

#include "ls_engine.h"
#include "lsp1.h"

#include <string.h>
#include <stdlib.h>

struct ls_engine {
    uint32_t n_embd, n_vocab, n_owned;
    uint32_t remaining;
    uint32_t checksum;
    bool snapshot, forbid_rewind, trace, dirty;
    uint32_t ctx, saved_remaining, saved_checksum;
    int parts;
    bool first, last;
    const char * err;
};

ls_engine *ls_engine_open(const char *model_path, int lo, int hi, int parts,
                          bool first, bool last, int n_ctx,
                          const char **err) {
    static bool opened;
    const bool snapshot = !strcmp(model_path, "snapshot");
    if (snapshot && opened) {
        *err = "snapshot backend must not reload";
        return NULL;
    }
    if (lo < 0 || hi < lo || parts < 0 || parts > 3) {
        *err = "bad range/parts";
        return NULL;
    }
    if (hi == lo && parts != 3) {
        // ABI: an empty layer range is legal only as a norm+head tail stage
        *err = "empty layer range is norm-tail only";
        return NULL;
    }
    if (first && last && parts != 0) {
        *err = "stub: no single-stage plans";
        return NULL;
    }
    ls_engine * e = calloc(1, sizeof *e);
    e->snapshot = snapshot;
    e->trace = !strcmp(model_path, "trace");
    e->forbid_rewind = !opened && !strcmp(model_path, "interleave");
    opened = true;
    e->ctx = n_ctx;
    e->checksum = 36;
    e->n_embd = 64; e->n_vocab = 128;
    e->remaining = (uint32_t) n_ctx;
    e->n_owned = (uint32_t) (hi - lo);
    e->parts = parts; e->first = first; e->last = last;
    return e;
}

uint32_t ls_engine_n_embd(const ls_engine * e)  { return e->n_embd; }
uint32_t ls_engine_n_vocab(const ls_engine * e) { return e->n_vocab; }
uint32_t ls_engine_n_owned(const ls_engine * e) { return e->n_owned; }

bool ls_engine_is_eog(const ls_engine *e, uint32_t token) {
    (void)e;
    return token == 51 || token == 57 || token == 66;
}

int ls_engine_forward(ls_engine * e, int cursor, const void * in,
                      uint32_t n_rows, uint32_t flags, void * out,
                      float *logits_out) {
    if (e->trace && e->dirty) {
        e->err = "stale backend";
        return -1;
    }
    if (e->snapshot && (flags & LSP1_VERIFY)) {
        e->saved_remaining = e->remaining;
        e->saved_checksum = e->checksum;
    }
    // A resident engine consumes context even if the worker resets its own cursor.
    if (cursor < 0) {
        if (n_rows > e->remaining) {
            e->err = "stub context exhausted";
            return -1;
        }
        e->remaining -= n_rows;
    }
    // argmax only on the tail forward: --last/norm + final hop (or non-hop)
    const bool tail = (e->last || e->parts == 3) &&
                      (cursor < 0 || cursor == (int) e->n_owned - 1);
    if (tail) {
        if (e->first && cursor < 0) {
            const uint32_t *ids = in;
            for (uint32_t i = 0; i < n_rows; i++)
                e->checksum = (e->checksum + ids[i]) % e->n_vocab;
        }
        const uint32_t tok = e->first ? e->checksum : 42;
        *(uint32_t *) out = tok;
        if (flags & LSP1_SEND_LOGITS && logits_out) {
            for (uint32_t v = 0; v < e->n_vocab; v++) logits_out[v] = e->first ? -200.0f : 0.0f;
            logits_out[tok] = e->first ? -1.0f : 1.0f;
            if (e->first) logits_out[(tok + 1) % e->n_vocab] = -2.0f - tok;
        }
        return 0;
    }
    if (e->first) {
        // embed: out[i,:] = row pattern from token id
        const uint32_t * ids = in;
        for (uint32_t i = 0; i < n_rows; i++)
            for (uint32_t j = 0; j < e->n_embd; j++)
                ((float *) out)[i * e->n_embd + j] = (float) ids[i] * 0.001f;
    } else {
        memcpy(out, in, (size_t) n_rows * e->n_embd * sizeof(float));
    }
    return 0;
}

int ls_engine_draft(ls_engine *e, uint32_t anchor, uint32_t k, uint32_t *out) {
    (void)anchor;
    if (!e->trace) {
        e->err = "draft unsupported";
        return -1;
    }
    if (k > e->remaining) {
        e->err = "stub context exhausted";
        return -1;
    }
    for (uint32_t i = 0; i < k; i++) out[i] = 100 + i;
    e->remaining -= k;
    e->dirty = true;
    return 0;
}

int ls_engine_kv_import(ls_engine *e, const ls_kv_desc *desc,
                        const void *src, size_t nbytes) {
    (void)src;
    if (!e->trace) {
        e->err = "kv import unsupported";
        return -1;
    }
    if (desc->dtype != LSP1_DTYPE_BF16 ||
        nbytes != (size_t)desc->hkv * desc->t_live * desc->d * 2 ||
        desc->t_live > e->remaining) {
        e->err = "kv import refused";
        return -1;
    }
    e->remaining -= desc->t_live;
    e->dirty = true;
    return 0;
}

uint32_t ls_engine_rewind(ls_engine *e, uint32_t keep) {
    if (e->forbid_rewind) return e->ctx + 1; // stale checkpoint must never be consulted
    const uint32_t start = e->ctx - e->saved_remaining;
    if (!e->snapshot || keep < start) return UINT32_MAX;
    e->remaining = e->saved_remaining;
    e->checksum = e->saved_checksum;
    return start;
}

const char *ls_engine_last_error(const ls_engine * e) { return e->err; }
void ls_engine_close(ls_engine * e) { free(e); }

const char *ls_engine_capabilities(void) {
    return "engine=stub\n"
           "abi=lsp1.1\n"
           "engine_bind=linked (conformance stub)\n"
           "cap=layer_range supported\n"
           "cap=embed supported (--first)\n"
           "cap=lm_head supported (--last)\n"
           "cap=attn supported\n"
           "cap=mlp supported\n"
           "cap=norm_tail supported\n"
           "cap=hop supported\n"
           "cap=sample argmax (fixed 42)\n"
           "cap=shared_expert absent\n"
           "cap=routed_experts absent\n"
           "cap=kv_export absent\n"
           "cap=kv_import absent\n"
           "cap=draft_verify absent\n"
           "wire=hidden [1,S,D] f32; tokens [1,S] u32; argmax [1,1] u32; "
           "logits [1,1,V] f16\n";
}
