// ls-worker-generic: LayerSplice worker over the ls_engine.h backend ABI.
// One process owns a contiguous transformer-layer range (or a norm+head
// tail) on one engine; activations cross via LSP1 SHM channels (frozen ABI
// v1, post-residual fp32 stream). All mailbox/scheduling logic lives here;
// an engine backend implements only ls_engine.h's component math.
//
// Protocol (mirrors worker_mlx.py / ls-worker-llamacpp):
//   --first   -> input token ids [1,S] u32 (embedded in-engine)
//   otherwise -> input hidden    [1,S,D] fp32
//   non-last  -> output hidden   [1,S,D] fp32
//   --last / parts=norm -> argmax [1,1] u32; +[1,1,V] fp16 on SEND_LOGITS
// END_OF_SESSION on the last input record ends the worker.
//
// Hop mode (--hop, multi-layer range): each record drives ONE layer's
// component (cursor cycles 0..n_owned-1). Cursor 0 of a --first attn stage
// reads token ids from --chan-tok; the final argmax goes to --chan-out2.

#include "lsp1.h"
#include "ls_engine.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

__attribute__((weak)) uint32_t ls_engine_rewind(ls_engine *e, uint32_t keep) {
    (void)e;
    (void)keep;
    return UINT32_MAX;
}

__attribute__((weak)) int ls_engine_draft(ls_engine *e, uint32_t anchor,
                                          uint32_t k, uint32_t *out) {
    (void)e;
    (void)anchor;
    (void)k;
    (void)out;
    return -1;
}

__attribute__((weak)) size_t ls_engine_kv_export(ls_engine *e, ls_kv_desc *desc,
                                                 void *dst, size_t dst_cap) {
    (void)e;
    (void)desc;
    (void)dst;
    (void)dst_cap;
    return 0;
}

__attribute__((weak)) int ls_engine_kv_import(ls_engine *e, const ls_kv_desc *desc,
                                              const void *src, size_t nbytes) {
    (void)e;
    (void)desc;
    (void)src;
    (void)nbytes;
    return -1;
}

__attribute__((weak)) bool ls_engine_is_eog(const ls_engine *e, uint32_t token) {
    (void)e;
    (void)token;
    return false;
}

static void die(ls_engine * e, const char * msg) {
    const char * ee = e ? ls_engine_last_error(e) : NULL;
    fprintf(stderr, "ls-worker-generic: %s%s%s\n", msg,
            ee ? ": " : "", ee ? ee : "");
    exit(1);
}

static int parts_code(const char * v) {
    if (!strcmp(v, "all"))            return 0;
    if (!strcmp(v, "attn"))           return 1;
    if (!strcmp(v, "mlp"))            return 2;
    if (!strcmp(v, "norm"))           return 3;
    if (!strcmp(v, "shared_expert"))  return 4;
    if (!strcmp(v, "routed_experts")) return 5;
    if (!strcmp(v, "embed"))          return 6;
    if (!strcmp(v, "lm_head"))        return 7;
    return -1;
}

/* fp32 -> IEEE fp16, round-to-nearest-even (matches mlx's cast so the
 * SEND_LOGITS tail stays bit-comparable across engines). */
static uint16_t f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t)((x >> 23) & 0xff) - 127;
    uint32_t m = x & 0x7fffffu;
    if (e == 128) return (uint16_t)(sign | (m ? 0x7e00u : 0x7c00u));
    int32_t e16 = e + 15;
    if (e16 >= 31) return (uint16_t)(sign | 0x7c00u);
    if (e16 <= 0) {
        if (e16 < -10) return (uint16_t)sign;
        m |= 0x800000u;
        int shift = 14 - e16;
        uint32_t rem = m & ((1u << shift) - 1);
        uint32_t half = m >> shift;
        if (rem > (1u << (shift - 1)) ||
            (rem == (1u << (shift - 1)) && (half & 1)))
            half++;
        return (uint16_t)(sign | half);
    }
    uint32_t rem = m & 0x1fffu;
    uint32_t half = ((uint32_t) e16 << 10) | (m >> 13);
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1)))
        half++;
    return (uint16_t)(sign | half);
}

static uint16_t margin(const float *logits, uint32_t vocab, uint32_t best) {
    float second = -INFINITY;
    for (uint32_t v = 0; v < vocab; v++)
        if (v != best && logits[v] > second) second = logits[v];
    return f32_to_f16(logits[best] - second);
}

int main(int argc, char ** argv) {
    const char *model_path = NULL, *session = NULL, *chan_in = NULL,
               *chan_out = NULL, *ready_file = NULL, *report = NULL,
               *chan_tok = NULL, *chan_out2 = NULL,
               *chan_kv = NULL, *chan_kv_in = NULL;
    int lo = -1, hi = -1, parts = 0;
    bool first = false, last = false, hop_mode = false;
    int n_ctx = 16384;

    for (int i = 1; i < argc; i++) {
        const char * a = argv[i];
        const char * need = (i + 1 < argc) ? argv[i + 1] : NULL;
        if      (!strcmp(a, "--model")    && need) model_path = need, i++;
        else if (!strcmp(a, "--layers")   && need) {
            if (sscanf(need, "%d:%d", &lo, &hi) != 2) die(NULL, "--layers lo:hi");
            i++;
        }
        else if (!strcmp(a, "--first"))     first = true;
        else if (!strcmp(a, "--last"))      last = true;
        else if (!strcmp(a, "--hop"))       hop_mode = true;
        else if (!strcmp(a, "--chan-tok")  && need) chan_tok = need, i++;
        else if (!strcmp(a, "--chan-out2") && need) chan_out2 = need, i++;
        else if (!strcmp(a, "--chan-kv") && need) chan_kv = need, i++;
        else if (!strcmp(a, "--chan-kv-in") && need) chan_kv_in = need, i++;
        else if (!strcmp(a, "--parts")     && need) {
            parts = parts_code(need);
            if (parts < 0) die(NULL, "--parts must be all|attn|mlp|norm|"
                                     "shared_expert|routed_experts|"
                                     "embed|lm_head");
            i++;
        }
        else if (!strcmp(a, "--session")   && need) session = need, i++;
        else if (!strcmp(a, "--chan-in")   && need) chan_in = need, i++;
        else if (!strcmp(a, "--chan-out")  && need) chan_out = need, i++;
        else if (!strcmp(a, "--ready-file") && need) ready_file = need, i++;
        else if (!strcmp(a, "--report")    && need) report = need, i++;
        else if (!strcmp(a, "--n-ctx")     && need) n_ctx = atoi(need), i++;
        /* llamacpp-compat flags accepted and ignored so the stub can stand
         * in for a llamacpp spec (engine extras like --n-gpu-layers 99). */
        else if (!strcmp(a, "--n-gpu-layers") && need) i++;
        else if (!strcmp(a, "--threads")   && need) i++;
        else if (!strcmp(a, "--capabilities")) {
            fputs(ls_engine_capabilities(), stdout);
            return 0;
        }
        else die(NULL, "unknown arg");
    }
    if (!model_path || !session || !chan_in || !chan_out || lo < 0)
        die(NULL, "required: --model --session --layers lo:hi --chan-in --chan-out");

    if (n_ctx <= 0) die(NULL, "invalid --n-ctx");
    const char * err = NULL;
    ls_engine * eng = ls_engine_open(model_path, lo, hi, parts, first, last,
                                     n_ctx, &err);
    if (!eng) {
        fprintf(stderr, "ls-worker-generic: engine open failed: %s\n",
                err ? err : "?");
        return 1;
    }
    const uint32_t n_embd = ls_engine_n_embd(eng);
    const uint32_t n_vocab = ls_engine_n_vocab(eng);
    const uint32_t n_owned = ls_engine_n_owned(eng);
    fprintf(stderr, "ls-worker-generic: model=%s layers=%d:%d n_embd=%u "
            "n_vocab=%u parts=%d\n", model_path, lo, hi, n_embd, n_vocab, parts);

    char p_in[LSP1_PATH_MAX], p_out[LSP1_PATH_MAX];
    lsp1_channel_path(p_in, session, chan_in);
    lsp1_channel_path(p_out, session, chan_out);
    lsp1_channel * in = lsp1_channel_open(p_in, false, 300.0);
    lsp1_channel * out = lsp1_channel_open(p_out, false, 300.0);
    lsp1_channel * in_tok = NULL, * out2 = NULL;
    if (!in || !out) die(eng, "channel open failed");
    if (chan_tok) {
        char p[LSP1_PATH_MAX];
        lsp1_channel_path(p, session, chan_tok);
        in_tok = lsp1_channel_open(p, false, 300.0);
        if (!in_tok) die(eng, "chan-tok open failed");
    }
    if (chan_out2) {
        char p[LSP1_PATH_MAX];
        lsp1_channel_path(p, session, chan_out2);
        out2 = lsp1_channel_open(p, false, 300.0);
        if (!out2) die(eng, "chan-out2 open failed");
    }

    // component split: hop + multi-layer range -> one record per layer's
    // sub-block. Cursor 0 of a --first stage takes token ids via chan_tok;
    // the final layer's hop argmaxes on --last. Non-hop stages run the
    // whole owned range per record (cursor = -1).
    const bool component = (hop_mode && n_owned > 1);
    int hop = 0;
    uint32_t pos = 0, verify_start = UINT32_MAX, import_pos = 0, import_n = 0;
    bool pending_end = false, have_state = false;
    ls_kv_desc *import_descs = NULL;
    uint8_t **import_copies = NULL;
    size_t *import_lens = NULL;

    lsp1_channel *kv_out = NULL, *kv_in = NULL;
    if (chan_kv) {
        char p[LSP1_PATH_MAX];
        lsp1_channel_path(p, session, chan_kv);
        kv_out = lsp1_channel_open(p, false, 300.0);
        if (!kv_out) die(eng, "chan-kv open failed");
        if (lsp1_channel_dtype(kv_out) != LSP1_DTYPE_BF16)
            die(eng, "kv export channel is not BF16");
    }
    if (chan_kv_in) {
        char p[LSP1_PATH_MAX];
        lsp1_channel_path(p, session, chan_kv_in);
        kv_in = lsp1_channel_open(p, false, 300.0);
        if (!kv_in) die(eng, "chan-kv-in open failed");
        if (lsp1_channel_dtype(kv_in) != LSP1_DTYPE_BF16)
            die(eng, "kv import channel is not BF16");
        if (n_owned == 0) die(eng, "kv import on empty layer range");
        if (hop_mode || parts != 0 || !first || !last || lo != 0)
            die(eng, "kv import requires full-span first+last non-hop parts=all");
        const uint32_t need = n_owned * 2;
        ls_kv_desc *descs = calloc(need, sizeof(*descs));
        uint8_t **copies = calloc(need, sizeof(*copies));
        size_t *lens = calloc(need, sizeof(*lens));
        if (!descs || !copies || !lens) die(eng, "alloc failed");
        uint32_t got = 0;
        for (;;) {
            if (lsp1_wait(kv_in, 60.0) <= 0)
                die(eng, "kv import short stream");
            uint32_t shape[3], kflags;
            uint64_t nbytes = 0;
            const void *view = lsp1_peek(kv_in, shape, &kflags, &nbytes);
            if (kflags & LSP1_END_OF_SESSION) {
                lsp1_ack(kv_in);
                break;
            }
            if (got >= need) die(eng, "kv import extra frame before END");
            if (!shape[0] || !shape[1] || !shape[2])
                die(eng, "kv import empty shape");
            const uint64_t expect =
                (uint64_t)shape[0] * shape[1] * shape[2] * 2;
            if (nbytes < expect) die(eng, "kv import short frame");
            if (got && shape[1] != descs[0].t_live)
                die(eng, "kv import live T mismatch");
            descs[got].layer = (uint32_t)lo + got / 2;
            descs[got].which = got % 2;
            descs[got].dtype = LSP1_DTYPE_BF16;
            descs[got].hkv = shape[0];
            descs[got].t_live = shape[1];
            descs[got].d = shape[2];
            descs[got].pos = shape[1];
            descs[got].ring_start = 0;
            descs[got].capacity = shape[1];
            copies[got] = malloc(expect);
            if (!copies[got]) die(eng, "alloc failed");
            memcpy(copies[got], view, expect);
            lens[got] = expect;
            got++;
            lsp1_ack(kv_in);
        }
        if (got != need) die(eng, "kv import short stream");
        if (descs[0].t_live > (uint32_t)n_ctx)
            die(eng, "kv import T exceeds --n-ctx");
        for (uint32_t i = 0; i < got; i++) {
            if (ls_engine_kv_import(eng, &descs[i], copies[i], lens[i]) != 0)
                die(eng, "kv import unsupported");
        }
        import_descs = descs;
        import_copies = copies;
        import_lens = lens;
        import_n = got;
        import_pos = descs[0].pos;
        pos = import_pos;
        have_state = true;
    }
    if (ready_file) {
        FILE * f = fopen(ready_file, "w");
        if (f) { fputc('1', f); fclose(f); }
    }

    /* in_tok may have a larger capacity than in — size the read buffer to
     * whichever channel can actually hand us a record. */
    uint64_t buf_cap = lsp1_channel_capacity(in);
    if (in_tok && lsp1_channel_capacity(in_tok) > buf_cap)
        buf_cap = lsp1_channel_capacity(in_tok);
    uint8_t  * buf = malloc(buf_cap);
    float    * h_out = malloc((size_t) n_ctx * n_embd * sizeof(float));
    float    * logits = malloc((size_t) n_vocab * sizeof(float));
    const size_t scores = n_vocab > (uint32_t)n_ctx ? n_vocab : (uint32_t)n_ctx;
    uint16_t * logits16 = malloc(scores * sizeof(uint16_t));
    // Retain forward boundaries for engines or trim ranges without a native rewind.
    const size_t stride = first ? 4 : (size_t)n_embd * 4;
    uint8_t *history = component ? NULL : calloc(n_ctx, stride);
    uint32_t *rows = component ? NULL : calloc(n_ctx, sizeof(*rows));
    if (!buf || !h_out || !logits || !logits16 || (!component && (!history || !rows)))
        die(eng, "alloc failed");

    for (;;) {
        uint32_t shape[3], flags;
        lsp1_channel * chan_now = in;
        if (component && first && (hop % n_owned) == 0 && in_tok)
            chan_now = in_tok;
        int rc = lsp1_consume(chan_now, buf, buf_cap, shape, &flags, 600.0);
        if (rc <= 0) die(eng, "consume timeout");
        pending_end |= !!(flags & LSP1_END_OF_SESSION);
        if (flags & LSP1_NEXT_COMPANION) {
            /* A companion frame is a second input for the same request. The
             * generic worker has no MoE seam, so it would otherwise run the
             * leftover half as a new request. Refuse by name, before the
             * request mutates any cursor or reaches the engine. */
            die(eng, "LSP1_NEXT_COMPANION unsupported");
        }
        if (flags & (LSP1_COMMIT | LSP1_RESET)) {
            /* ABI.md: COMMIT(UINT32_MAX) is the legacy request reset. */
            uint64_t nb = lsp1_channel_dtype_size(chan_now);
            for (int d = 0; d < 3; d++)
                nb *= shape[d] ? shape[d] : 1;
            if (nb < 4) die(eng, "commit payload < 4 bytes");
            const uint32_t n_trim = *(const uint32_t *) buf;
            const bool reset = (flags & LSP1_RESET) || n_trim == UINT32_MAX;
            if (!reset && n_trim > pos) die(eng, "commit trim underflow");
            if (!reset && n_trim && component) die(eng, "cannot trim component hops");
            if (!reset && import_n && pos - n_trim < import_pos)
                die(eng, "unavailable rewind into imported baseline");
            pos = reset ? 0 : pos - n_trim;
            if (have_state && (reset || n_trim)) {
                uint32_t start = !reset && pos >= verify_start
                    ? ls_engine_rewind(eng, pos) : UINT32_MAX;
                if (start == UINT32_MAX) {
                    ls_engine_close(eng);
                    err = NULL;
                    eng = ls_engine_open(model_path, lo, hi, parts, first, last, n_ctx, &err);
                    if (!eng) die(NULL, err ? err : "engine reopen failed");
                    if (ls_engine_n_embd(eng) != n_embd || ls_engine_n_vocab(eng) != n_vocab ||
                        ls_engine_n_owned(eng) != n_owned)
                        die(eng, "engine dimensions changed on reset");
                    if (reset) {
                        for (uint32_t i = 0; i < import_n; i++)
                            free(import_copies[i]);
                        free(import_descs);
                        free(import_copies);
                        free(import_lens);
                        import_descs = NULL;
                        import_copies = NULL;
                        import_lens = NULL;
                        import_n = 0;
                        import_pos = 0;
                        start = 0;
                    } else {
                        for (uint32_t i = 0; i < import_n; i++) {
                            if (ls_engine_kv_import(eng, &import_descs[i],
                                                    import_copies[i], import_lens[i]) != 0)
                                die(eng, "kv import unsupported");
                        }
                        start = import_pos;
                    }
                } else if (start != pos && start != verify_start) {
                    die(eng, "invalid rewind position");
                }
                for (uint32_t i = start; i < pos; i += rows[i]) {
                    if (rows[i] == 0) die(eng, "replay hit a zero row");
                    if (rows[i] > pos - i) rows[i] = pos - i;
                    if (ls_engine_forward(eng, -1, history + i * stride, rows[i], 0,
                                          h_out, logits) != 0) die(eng, "replay failed");
                }
            }
            verify_start = UINT32_MAX;
            if (reset) { hop = 0; have_state = false; }
            if ((!reset || (flags & LSP1_RESET)) && !last && parts != 3 && !component &&
                !lsp1_produce(out, buf, 4, shape, flags, pending_end))
                die(eng, "forward commit failed");
            if (pending_end) break;
            continue;
        }
        if ((flags & LSP1_EXPORT_KV) && !kv_out)
            die(eng, "kv export channel absent");
        if (flags & LSP1_DRAFT) {
            /* Exact {anchor, K}. Checks run before the backend so a
             * successful draft cannot advance a hop stage or a short reply. */
            uint64_t nb = lsp1_channel_dtype_size(chan_now);
            for (int d = 0; d < 3; d++)
                nb *= shape[d] ? shape[d] : 1;
            if (nb != 8)
                die(eng, "FLAG_DRAFT request must be exactly two u32");
            if (!first || !last || hop_mode || parts != 0)
                die(eng, "FLAG_DRAFT requires full-span first+last non-hop parts=all");
            const uint32_t anchor = ((const uint32_t *)buf)[0];
            const uint32_t k = ((const uint32_t *)buf)[1];
            if (k == 0 || k > (uint32_t)n_ctx - pos)
                die(eng, "FLAG_DRAFT K exceeds context");
            if ((uint64_t)k * 4 > lsp1_channel_capacity(out))
                die(eng, "FLAG_DRAFT reply exceeds channel");
            uint32_t *prop = calloc(k, sizeof(uint32_t));
            if (!prop) die(eng, "alloc failed");
            if (ls_engine_draft(eng, anchor, k, prop) != 0) {
                free(prop);
                die(eng, "FLAG_DRAFT unsupported");
            }
            /* K one-row boundaries: anchor, then the first K-1 proposals.
             * A later COMMIT trims this window; the old verify window is dead. */
            uint32_t *ids = (uint32_t *)(history + (size_t)pos * stride);
            ids[0] = anchor;
            for (uint32_t i = 1; i < k; i++)
                ids[i] = prop[i - 1];
            for (uint32_t i = 0; i < k; i++)
                rows[pos + i] = 1;
            pos += k;
            verify_start = UINT32_MAX;
            have_state = true;
            uint32_t sh[3] = {1, k, 1};
            if (!lsp1_produce(out, prop, (uint64_t)k * 4, sh, 0, pending_end)) {
                free(prop);
                die(eng, "draft produce failed");
            }
            free(prop);
            if (pending_end) break;
            continue;
        }
        const uint32_t S = shape[1] ? shape[1] : shape[0];
        /* wire-controlled row count: a malformed record must not let the
         * engine write past h_out (sized n_ctx rows). */
        if (S == 0 || S > (uint32_t) n_ctx)
            die(eng, "record row count exceeds --n-ctx");

        const int cursor = component ? (hop % (int) n_owned) : -1;
        const bool is_last = (last || parts == 3) &&
                             (!component || cursor == (int) n_owned - 1);
        const bool is_tok = first && (!component || cursor == 0);

        /* Bound the engine's read to what the record actually carries:
         * record bytes = prod(shape) * channel dtype; a lying shape must
         * never let ls_engine_forward read past buf ([1,S,1] with
         * huge S passed S<=n_ctx then OOB-read the capacity-sized buf).
         * Hidden rows also pin shape[2] to the model's n_embd. */
        uint64_t rec_bytes = (uint64_t) lsp1_channel_dtype_size(chan_now);
        for (int d = 0; d < 3; d++)
            rec_bytes *= shape[d] ? shape[d] : 1;
        if (is_tok) {
            if ((uint64_t) S * 4 > rec_bytes || rec_bytes > buf_cap)
                die(eng, "ids record undersized for its shape");
        } else {
            if (shape[0] != 1 || shape[2] != n_embd ||
                (uint64_t) S * n_embd * 4 > rec_bytes || rec_bytes > buf_cap)
                die(eng, "hidden record shape/dim mismatch vs n_embd");
        }

        const bool verify = flags & LSP1_VERIFY;
        if (component && verify) die(eng, "VERIFY requires a non-hop stage");
        if (!component) {
            if (S > (uint32_t)n_ctx - pos) die(eng, "context exhausted");
            memcpy(history + pos * stride, buf, S * stride);
        }
        // The engine ABI returns only the last row's argmax and logits.
        verify_start = UINT32_MAX;
        const uint32_t step = verify ? 1 : S;
        for (uint32_t i = 0; i < S; i += step) {
            void *dst = is_last ? (void *)((uint32_t *)h_out + i) : h_out + (size_t)i * n_embd;
            if (ls_engine_forward(eng, cursor, buf + i * stride, step, i ? flags & ~LSP1_VERIFY : flags,
                                  dst, logits) != 0) die(eng, "forward failed");
            if (is_last && verify && (flags & LSP1_SEND_LOGITS)) {
                const uint32_t best = *(uint32_t *)dst;
                if (best >= n_vocab) die(eng, "invalid argmax");
                logits16[i] = margin(logits, n_vocab, best);
            }
            if (!component) rows[pos + i] = step;
        }
        // Only a completed VERIFY can authorize the immediately following trim.
        if (verify) verify_start = pos;
        if (!component) pos += S;
        have_state = true;

        if (is_last) {
            uint32_t oshape[3] = { 1, verify ? S : 1, 1 };
            flags &= UINT16_MAX; // upper bits belong to this reply, not the request
            for (uint32_t i = 0; i < oshape[1]; ++i) {
                if (ls_engine_is_eog(eng, ((uint32_t *)h_out)[i])) {
                    if (i >= UINT16_MAX) die(eng, "EOG position exceeds LSP1");
                    flags |= (i + 1) << LSP1_EOG_SHIFT;
                    break;
                }
            }
            lsp1_channel * out_now = (component && out2) ? out2 : out;
            if (!lsp1_produce(out_now, h_out, (uint64_t)oshape[1] * 4, oshape,
                              flags & ~LSP1_END_OF_SESSION, pending_end))
                die(eng, "argmax publish failed");
            if ((flags & LSP1_EXPORT_KV) && kv_out) {
                for (uint32_t layer = 0; layer < n_owned; layer++) {
                    for (uint32_t which = 0; which < 2; which++) {
                        ls_kv_desc d = {0};
                        d.layer = (uint32_t)lo + layer;
                        d.which = which;
                        const size_t n = ls_engine_kv_export(eng, &d, NULL, 0);
                        if (n == 0) die(eng, "kv export unsupported");
                        if (d.dtype != LSP1_DTYPE_BF16)
                            die(eng, "kv export refused non-BF16");
                        const uint64_t expect =
                            (uint64_t)d.hkv * d.t_live * d.d * 2;
                        if (n != expect || d.t_live != pos)
                            die(eng, "kv export length mismatch");
                        void *frame = malloc(n);
                        if (!frame) die(eng, "alloc failed");
                        if (ls_engine_kv_export(eng, &d, frame, n) != n) {
                            free(frame);
                            die(eng, "kv export short copy");
                        }
                        uint32_t ksh[3] = {d.hkv, d.t_live, d.d};
                        if (!lsp1_produce(kv_out, frame, n, ksh, 0, false)) {
                            free(frame);
                            die(eng, "kv export produce failed");
                        }
                        free(frame);
                    }
                }
                uint32_t end_shape[3] = {1, 0, 0};
                if (!lsp1_produce(kv_out, "", 0, end_shape, LSP1_END_OF_SESSION, true))
                    die(eng, "kv export end failed");
            }
            if (flags & LSP1_SEND_LOGITS) {
                if (!verify) {
                    for (uint32_t v = 0; v < n_vocab; v++) logits16[v] = f32_to_f16(logits[v]);
                    oshape[2] = n_vocab;
                }
                if (!lsp1_produce(out_now, logits16, (uint64_t)(verify ? S : n_vocab) * 2,
                                  oshape, 0, false)) die(eng, "logits publish failed");
            }
            if ((flags & LSP1_EXPORT_KV) && kv_out)
                break;
        } else {
            uint32_t oshape[3] = { 1, S, n_embd };
            if (!lsp1_produce(out, h_out, (uint64_t) S * n_embd * 4, oshape,
                              flags & ~LSP1_END_OF_SESSION,
                              component && cursor != (int) n_owned - 1
                                  ? false : pending_end))
                die(eng, "hidden output exceeds channel capacity");
        }
        if (pending_end && (!component || cursor == (int) n_owned - 1))
            break;
        hop++;
    }

    if (report) {
        FILE * f = fopen(report, "w");
        if (f) {
            fprintf(f, "{\"layers\":[%d,%d],\"parts\":%d,\"hops\":%d}\n",
                    lo, hi, parts, hop);
            fclose(f);
        }
    }
    if (import_copies) {
        for (uint32_t i = 0; i < import_n; i++)
            free(import_copies[i]);
    }
    free(import_descs);
    free(import_copies);
    free(import_lens);
    free(history); free(rows);
    free(buf); free(h_out); free(logits); free(logits16);
    lsp1_channel_close(in);
    lsp1_channel_close(out);
    if (in_tok) lsp1_channel_close(in_tok);
    if (out2) lsp1_channel_close(out2);
    if (kv_out) lsp1_channel_close(kv_out);
    if (kv_in) lsp1_channel_close(kv_in);
    ls_engine_close(eng);
    return 0;
}
