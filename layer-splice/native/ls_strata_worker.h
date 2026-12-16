// ls_strata_worker.h: the LSP1 record loop for ls-worker-strata, pulled out
// of ls_worker_strata.cpp so a test can drive it over real channels with a
// fake engine (test_strata_worker.cpp, mirroring test_tqllm_worker).
//
// The loop is engine-free: Eng must provide
//     int64_t wire_d, n_vocab, n_layers;  int max_t;
//     float * hand_in, * hand_out;         // stage hand-off rows (mapped mem)
//     std::vector<int32_t> dummy_ids;
//     bool run(int T, const int32_t * toks, int64_t pos0, int32_t * out);
//     bool commit(int n_keep);
//     bool copy_logits(int t, float * host);
//     bool disp_failed();
//     bool reset();                        // drop every position: a new request
//     bool is_eog(int32_t tok);            // the token ends a generation
// and, under -DHAVE_STRATA_LS, `ver` for the strata_ls_* calls.
//
// Optionally the engine's own NextN (MTP) head, which drafts for LSP1_MANAGED
// rounds in process. `next[t]` is the token that follows row t of a window that
// started at pos0; rows 0..a are committed:
//     bool mtp_prefill(int T, const int32_t * next, int64_t pos0);
//     int mtp_propose(int T, const int32_t * next, int64_t pos0, int a,
//                     uint32_t K, uint32_t * out);   // proposals after row a
// The head reads the window's final residuals, so the loop calls one of them
// before the next window overwrites those rows.
//
// LS_STRATA_DIE(msg) handles every refusal. The default prints and exits;
// a test defines it to throw before including this header.

#ifndef LS_STRATA_WORKER_H
#define LS_STRATA_WORKER_H

#include "lsp1.h"
#include "ls_managed.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

[[noreturn]] static inline void ls_strata_die(const char * msg) {
    fprintf(stderr, "ls-worker-strata: %s\n", msg);
    exit(1);
}

#ifndef LS_STRATA_DIE
#define LS_STRATA_DIE(msg) ls_strata_die(msg)
#endif

// Does Eng carry the NextN head? Without it a MANAGED round offers nothing and
// verifies the anchor alone: a plain decode step with honest zero counters.
template <typename T, typename = void>
struct ls_has_mtp : std::false_type {};
template <typename T>
struct ls_has_mtp<T, std::void_t<decltype(std::declval<T &>().mtp_propose(
                         0, std::declval<const int32_t *>(), (int64_t) 0, 0,
                         (uint32_t) 0, std::declval<uint32_t *>()))>> : std::true_type {};

// argmax over a fp32 logits row: strictly-greater compare, so ties keep
// the lowest index — identical to the scalar loop this replaces. The
// branchy scan tops out ~6-12ms on a 248K vocab; NEON runs it ~10x down.
// Kept verbatim from ls_worker_llamacpp.cpp: Strata's windows return the
// argmax themselves, but the patched parts paths compute it host-side.
[[maybe_unused]]
static int32_t argmax_f32(const float * x, int32_t n) {
#if defined(__ARM_NEON)
    int32_t i = 0;
    if (n >= 4) {
    float32x4_t vmax = vld1q_f32(x);
    int32x4_t  vidx = {0, 1, 2, 3};
    int32x4_t  cur = {4, 5, 6, 7};
    const int32x4_t step = vdupq_n_s32(4);
    for (i = 4; i + 4 <= n; i += 4) {
        float32x4_t xv = vld1q_f32(x + i);
        uint32x4_t  m = vcgtq_f32(xv, vmax);      // NaN-safe: false on NaN
        vmax = vbslq_f32(m, xv, vmax);
        vidx = vbslq_s32(m, cur, vidx);
        cur = vaddq_s32(cur, step);
    }
    // reduce 4 lanes: best value, lowest index on ties
    float bv[4]; int32_t bi[4];
    vst1q_f32(bv, vmax); vst1q_s32(bi, vidx);
    int32_t best = bi[0]; float bvf = bv[0];
    for (int j = 1; j < 4; j++)
        if (bv[j] > bvf || (bv[j] == bvf && bi[j] < best)) {
            bvf = bv[j]; best = bi[j];
    }
    for (; i < n; i++)
        if (x[i] > bvf) { bvf = x[i]; best = i; }
    return best;
    }
    int32_t best = 0;
    for (int32_t v = 1; v < n; v++)
        if (x[v] > x[best]) best = v;
    return best;
#else
    int32_t best = 0;
    for (int32_t v = 1; v < n; v++)
        if (x[v] > x[best]) best = v;
    return best;
#endif
}

// fp32 -> fp16 (round-to-nearest-even, flush denorms); SEND_LOGITS payloads
static uint16_t f32_to_f16(float x) {
    uint32_t b;
    memcpy(&b, &x, 4);
    uint32_t sign = (b >> 16) & 0x8000u;
    int e = (int) ((b >> 23) & 0xff) - 112;
    uint32_t m = b & 0x7fffffu;
    if (e <= 0)   return (uint16_t) sign;
    if (e >= 31)  return (uint16_t) (sign | 0x7bffu);
    return (uint16_t) (sign | ((e << 10) +
            ((m + 0xfffu + (m >> 13 & 1)) >> 13)));
}

// fp32 -> bf16 (round-to-nearest-even); wire KV records carry bf16 bits
[[maybe_unused]]
static uint16_t f32_to_bf16(float x) {
    uint32_t b;
    memcpy(&b, &x, 4);
    return (uint16_t) ((b + 0x7fffu + ((b >> 16) & 1)) >> 16);
}

[[maybe_unused]]
static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

struct LsStrataServeOpts {
    bool first = false;
    bool last = false;
    int lo = 0;
    int hi = -1;
    std::string report;             // optional --report path
    std::string loaded_file;        // optional --loaded-file: written after kv import
};

// The record loop. Owns `pos` and the pending-window bookkeeping; emits one
// reply per input record (control ops emit nothing). Returns 0 on EOS.
template <class Eng>
static int ls_strata_serve(Eng & eng,
                           lsp1_channel * in, lsp1_channel * out,
                           lsp1_channel * kv_out, lsp1_channel * kv_in,
                           const LsStrataServeOpts & o) {
    const bool first = o.first, last = o.last;
    (void) kv_out; (void) kv_in;   // used under HAVE_STRATA_LS only

    // Window commit bookkeeping: run() leaves the last window tentative; it
    // is committed (Verifier::commit) lazily — before the next window, at a
    // COMMIT record (which may shrink it), or on exit. A MANAGED round keeps
    // only its emitted rows; `pos` already stands past them.
    int64_t pos = 0;
    int pending_t = 0;              // rows of the last, still tentative window
    int pending_keep = 0;           // the rows of it that the commit keeps
    const bool dbg = getenv("LS_DEBUG") != nullptr;

    // The last whole-model window, for the NextN head: where it started, the
    // token after each row, and the last committed row. Live until the head
    // has read the window's residuals or the next window overwrites them.
    struct HeadTail {
        bool live = false;
        int64_t pos0 = 0;
        int a = 0;
        std::vector<int32_t> next;
    } tail;
    auto head_catch_up = [&]() {
        if constexpr (ls_has_mtp<Eng>::value) {
            if (tail.live && !eng.mtp_prefill((int) tail.next.size(), tail.next.data(), tail.pos0))
                LS_STRATA_DIE("mtp prefill failed");
        }
        tail.live = false;
    };

#ifdef HAVE_STRATA_LS
    // kv-in: decode side of the phase split — consume 2 records per QSA layer
    // ([n_kv,n_pos,hd] bf16 K then V), import into the cache, then resume
    // decode at pos = n_pos. Mirrors the llamacpp worker's import loop.
    if (kv_in) {
        if (!o.loaded_file.empty()) {
            FILE * f = fopen(o.loaded_file.c_str(), "w");
            if (f) { fputc('1', f); fclose(f); }
        }
        std::vector<uint16_t> kbuf, vbuf;
        std::vector<float> kf, vf;
        uint32_t shape[3], flags;
        std::vector<uint8_t> kvb(lsp1_channel_capacity(kv_in));
        for (int64_t il = 0; il < eng.n_layers; il++) {
            int32_t n_kv = 0, n_pos = 0, hd = 0;
            // BINDING: strata-ls-porting.txt — returns >0 only for the
            // stage's QSA layers; other layer kinds carry no KV records.
            if (strata_ls_kv_shape(eng.ver, (int32_t) il, &n_kv, &n_pos, &hd) <= 0)
                continue;
            uint32_t kdims[3] = { 0, 0, 0 };
            for (int kv = 0; kv < 2; kv++) {
                int rc = lsp1_consume(kv_in, kvb.data(), kvb.size(), shape, &flags, 600.0);
                if (rc <= 0) LS_STRATA_DIE("kv-in consume timeout");
                uint32_t dims[3] = { 0, 0, 0 };
                int nd = 0;
                for (int d = 0; d < 3; d++) if (shape[d]) dims[nd++] = shape[d];
                if (nd < 2) LS_STRATA_DIE("kv-in record rank < 2");
                if (dims[0] != (uint32_t) n_kv) LS_STRATA_DIE("kv head count mismatch");
                const int np   = (int) dims[1];
                const int hd_r = nd > 2 ? (int) dims[2] : 1;
                const size_t n = (size_t) n_kv * np * hd_r;
                const size_t wire_n = (size_t) dims[0] * dims[1] * dims[2];
                if (wire_n != n) LS_STRATA_DIE("kv-in record size mismatch");
                if (kv == 0) {
                    kdims[0] = dims[0]; kdims[1] = dims[1]; kdims[2] = dims[2];
                    kbuf.resize(n); kf.resize(n);
                    memcpy(kbuf.data(), kvb.data(), n * 2);
                    pos = np;
                } else {
                    if (dims[0] != kdims[0] || dims[1] != kdims[1] ||
                        dims[2] != kdims[2]) LS_STRATA_DIE("kv-in V shape != K shape");
                    vbuf.resize(n); vf.resize(n);
                    memcpy(vbuf.data(), kvb.data(), n * 2);
                }
            }
            for (size_t i = 0; i < kf.size(); i++) kf[i] = bf16_to_f32(kbuf[i]);
            for (size_t i = 0; i < vf.size(); i++) vf[i] = bf16_to_f32(vbuf[i]);
            if (strata_ls_kv_write(eng.ver, (int32_t) il, kf.data(), vf.data(),
                                   (int32_t) pos) != 0)
                LS_STRATA_DIE("kv write failed");
        }
        lsp1_consume(kv_in, kvb.data(), kvb.size(), shape, &flags, 60.0);
        fprintf(stderr, "ls-worker-strata: imported kv, pos=%lld\n", (long long) pos);
    }
#endif

    auto flush_pending = [&]() {
        if (pending_t > 0) {
            if (!eng.commit(pending_keep)) LS_STRATA_DIE("commit failed");
            pending_t = pending_keep = 0;
        }
    };
    auto eog_at = [&](const int32_t * toks, int n) -> uint32_t {
        for (int i = 0; i < n; i++)
            if (eng.is_eog(toks[i])) return (uint32_t) (i + 1) << LSP1_EOG_SHIFT;
        return 0;
    };

    std::vector<uint8_t> buf;
    std::vector<float> h_out;
    std::vector<int32_t> toks((size_t) (eng.max_t > 0 ? eng.max_t : 1)), vtoks;
    std::vector<float> logits;
    for (;;) {
        uint32_t shape[3], flags;
        if (buf.size() < lsp1_channel_capacity(in))
            buf.resize(lsp1_channel_capacity(in));
        int rc = lsp1_consume(in, buf.data(), buf.size(), shape, &flags, 600.0);
        if (rc <= 0) LS_STRATA_DIE("consume timeout");
        bool pending_end = !!(flags & LSP1_END_OF_SESSION);

        if (flags & LSP1_COMMIT) {
            // spec-decode trim: drop the last n_trim ingested positions.
            // Expressible only inside the still-tentative last window —
            // Verifier::commit keeps a prefix of it. A deeper trim needs
            // strata_ls_seq_rm over the committed tail (patch).
            uint64_t nb = 1;
            for (int i = 0; i < 3; i++)
                if (shape[i]) nb *= shape[i];
            nb *= lsp1_channel_dtype_size(in);
            if (nb < 4) LS_STRATA_DIE("commit payload < 4 bytes");
            const uint32_t n_trim = *(const uint32_t *) buf.data();
            if ((flags & LSP1_RESET) || n_trim == UINT32_MAX) {
                // request boundary (COMMIT 0xFFFFFFFF): every position goes
                flush_pending();
                if (!eng.reset()) LS_STRATA_DIE("reset failed");
                pos = 0;
                tail.live = false;
            } else if (n_trim == 0) {
                flush_pending();
            } else {
                if (n_trim > (uint32_t) pending_keep)
                    LS_STRATA_DIE("commit trim crosses a committed window (needs strata_ls_seq_rm)");
                const int n_keep = pending_keep - (int) n_trim;
                if (n_keep < 1) LS_STRATA_DIE("commit trims the whole last window");
                if (!eng.commit(n_keep)) LS_STRATA_DIE("commit failed");
                pending_t = pending_keep = 0;
                pos -= (int64_t) n_trim;
                tail.live = false;  // its rows past the trim never happened
            }
            if (dbg) fprintf(stderr, "COMMIT trim=%u pos=%lld\n",
                             n_trim, (long long) pos);
            if (pending_end) break;
            continue; /* control op: emit nothing */
        }

        if (flags & (LSP1_ROOT_SNAP | LSP1_ROOT_RESTORE | LSP1_ROOT_DROP)) {
            // No parked root image on this engine: every op answers status 9
            // (unsupported), so the door reseeds instead of restoring.
            const uint32_t reply[2] = { 9, (uint32_t) pos };
            const uint32_t rshape[3] = { 1, 2, 1 };
            lsp1_produce(out, reply, sizeof reply, rshape, 0, pending_end);
            if (pending_end) break;
            continue;
        }

        if (flags & LSP1_MANAGED) {
            // One managed round: payload u32 {anchor, K}. The NextN head
            // proposes up to K tokens after anchor, one window verifies
            // [anchor, proposals], and the window keeps the rows up to the
            // first rejection. Every emitted token is a target argmax.
            if (!(first && last))
                LS_STRATA_DIE("managed op requires --first --last");
            uint64_t nb = 1;
            for (int i = 0; i < 3; i++)
                if (shape[i]) nb *= shape[i];
            nb *= lsp1_channel_dtype_size(in);
            if (nb < 8) LS_STRATA_DIE("managed payload < 8 bytes");
            const int32_t anchor = ((const int32_t *) buf.data())[0];
            const uint32_t K = std::min(((const uint32_t *) buf.data())[1],
                                        (uint32_t) (eng.max_t - 1));
            const auto t0 = std::chrono::steady_clock::now();
            flush_pending();
            std::vector<uint32_t> drafts(K + 1);
            uint32_t n = 0;
            if constexpr (ls_has_mtp<Eng>::value) {
                // The head drafts from the last window's rows only when that
                // window's last committed row is what produced the anchor.
                if (tail.live && K > 0 && tail.next[(size_t) tail.a] == anchor) {
                    const int got = eng.mtp_propose((int) tail.next.size(), tail.next.data(),
                                                    tail.pos0, tail.a, K, drafts.data());
                    if (got < 0) LS_STRATA_DIE("mtp propose failed");
                    n = std::min((uint32_t) got, K);
                    tail.live = false;
                }
            }
            head_catch_up();
            const auto t1 = std::chrono::steady_clock::now();
            const int T = (int) n + 1;
            std::vector<int32_t> window((size_t) T), rows((size_t) T);
            window[0] = anchor;
            for (uint32_t i = 0; i < n; i++) window[i + 1] = (int32_t) drafts[i];
            if (!eng.run(T, window.data(), pos, rows.data())) LS_STRATA_DIE("managed window run failed");
            if (eng.disp_failed()) LS_STRATA_DIE("expert dispatch failed");
            const ManagedRound r = managed_resolve(drafts.data(), n, (const uint32_t *) rows.data(), (uint32_t) T, 0);
            if (!r.ok) LS_STRATA_DIE("managed verify left no correction row");
            const int64_t pos0 = pos;
            pending_t = T;
            pending_keep = (int) r.emit;
            pos += r.emit;
            const auto t2 = std::chrono::steady_clock::now();
            if constexpr (ls_has_mtp<Eng>::value) {
                tail.live = true;
                tail.pos0 = pos0;
                tail.a = (int) r.accepted;
                tail.next.assign(rows.begin(), rows.end());
            }
            const uint32_t eog = eog_at(rows.data(), (int) r.emit);
            const uint32_t oshape[3] = { 1, r.emit, 1 };
            lsp1_produce(out, rows.data(), (uint64_t) r.emit * 4, oshape,
                         eog | LSP1_MANAGED_DONE, false);
            const auto us = [](auto d) {
                return (uint32_t) std::chrono::duration_cast<std::chrono::microseconds>(d).count();
            };
            // draft_us, verify_us, commit_us: the commit runs before the next window
            const uint32_t stats[LSP1_MANAGED_STATS] = { n, r.accepted, (uint32_t) T, us(t1 - t0), us(t2 - t1), 0 };
            const uint32_t sshape[3] = { 1, LSP1_MANAGED_STATS, 1 };
            lsp1_produce(out, stats, sizeof stats, sshape, 0, pending_end);
            if (dbg)
                fprintf(stderr, "MANAGED anchor=%d offered=%u accepted=%u pos=%lld\n",
                        anchor, n, r.accepted, (long long) pos);
            if (pending_end) break;
            continue;
        }

        if (flags & LSP1_DRAFT) {
            // spec-decode drafting: payload u32 {anchor, K}; run K greedy
            // single-token windows and emit the K proposed ids. Whole-model
            // workers only, mirroring the llamacpp draft arm.
            if (!(first && last))
                LS_STRATA_DIE("draft op requires --first --last");
            uint64_t nb = 1;
            for (int i = 0; i < 3; i++)
                if (shape[i]) nb *= shape[i];
            nb *= lsp1_channel_dtype_size(in);
            if (nb < 8) LS_STRATA_DIE("draft payload < 8 bytes");
            const uint32_t anchor = ((const uint32_t *) buf.data())[0];
            const uint32_t K = ((const uint32_t *) buf.data())[1];
            if (K == 0 || K > 512) LS_STRATA_DIE("bad draft K");
            std::vector<uint32_t> out_toks(K);
            head_catch_up();
            int32_t cur = (int32_t) anchor;
            for (uint32_t i = 0; i < K; i++) {
                flush_pending();
                int32_t one = -1;
                auto _d0 = std::chrono::steady_clock::now();
                if (!eng.run(1, &cur, pos, &one)) LS_STRATA_DIE("draft run failed");
                // a one-token window self-commits; no pending entry
                pos += 1;
                out_toks[i] = (uint32_t) one;
                cur = one;
                if (dbg)
                    fprintf(stderr, "draft %u/%u %.2fms pos=%lld\n", i + 1, K,
                            std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - _d0).count(),
                            (long long) pos);
            }
            uint32_t dshape[3] = { 1, K, 1 };
            lsp1_produce(out, out_toks.data(), (uint64_t) K * 4, dshape,
                         flags & ~(LSP1_END_OF_SESSION | LSP1_DRAFT),
                         pending_end);
            if (pending_end) break;
            continue;
        }

        const int S = (int) (shape[1] ? shape[1] : shape[0]);
        if (dbg)
            fprintf(stderr, "IN shape=[%u,%u,%u]\n", shape[0], shape[1], shape[2]);

        // Chunk the record into verify windows of at most max_t rows.
        if (!first) {
            if (shape[2] != (uint32_t) eng.wire_d)
                LS_STRATA_DIE("hidden record width is not the stage hand-off size "
                              "(hc*n_embd + n_embd + hc per token)");
        }
        if (!last)
            h_out.resize((size_t) S * (size_t) eng.wire_d);
        if (last) vtoks.resize((size_t) S);
        const bool verify_rows = last && (flags & LSP1_VERIFY);

        for (int off = 0; off < S; off += eng.max_t) {
            const int T = std::min((int64_t) eng.max_t, (int64_t) S - off);
            flush_pending();
            int32_t * ids = nullptr;
            if (first) {
                ids = (int32_t *) (buf.data() + (size_t) off * 4);
            } else {
                // stage the hand-off rows [R|bo|inj] per token, then run
                memcpy(eng.hand_in, buf.data() + (size_t) off * (size_t) eng.wire_d * 4,
                       (size_t) T * (size_t) eng.wire_d * 4);
                ids = eng.dummy_ids.data();
            }
            head_catch_up();
            auto _t0 = std::chrono::steady_clock::now();
            if (!eng.run(T, ids, pos, toks.data())) LS_STRATA_DIE("window run failed");
            if (eng.disp_failed()) LS_STRATA_DIE("expert dispatch failed");
            if constexpr (ls_has_mtp<Eng>::value) {
                if (first && last) {
                    // row t is followed by the record's next id, or the argmax past its end
                    tail.live = true;
                    tail.pos0 = pos;
                    tail.a = T - 1;
                    tail.next.assign(ids + 1, ids + T);
                    tail.next.push_back(off + T < S ? ((const int32_t *) buf.data())[off + T] : toks[T - 1]);
                }
            }
            pos += T;
            pending_t = pending_keep = T;
            if (dbg)
                fprintf(stderr, "COMPUTE T=%d %.2fms pos=%lld\n", T,
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - _t0).count(),
                        (long long) pos);

            if (last) {
                for (int t = 0; t < T; t++) vtoks[(size_t) off + t] = toks[t];
            } else {
                memcpy(h_out.data() + (size_t) off * (size_t) eng.wire_d,
                       eng.hand_out, (size_t) T * (size_t) eng.wire_d * 4);
            }
        }

        if (last) {
            if (verify_rows) {
                // specsplit verify: one argmax per position, (1,S,1) u32.
                std::vector<uint32_t> rows((size_t) S);
                for (int i = 0; i < S; i++) rows[i] = (uint32_t) vtoks[i];
                uint32_t vshape[3] = { 1, (uint32_t) S, 1 };
                lsp1_produce(out, rows.data(), (uint64_t) S * 4, vshape,
                             (flags & ~LSP1_END_OF_SESSION) | eog_at(vtoks.data(), S), pending_end);
            } else {
                uint32_t tok = (uint32_t) vtoks[S - 1];
                uint32_t oshape[3] = { 1, 1, 1 };
                lsp1_produce(out, &tok, sizeof tok, oshape,
                             (flags & ~LSP1_END_OF_SESSION) | eog_at(&vtoks[S - 1], 1), pending_end);
            }
            if (flags & LSP1_SEND_LOGITS) {
                static std::vector<uint16_t> hbuf;
                if (verify_rows) {
                    // worker_mlx parity: per-position top1-top2 gap, fp16 —
                    // for the last window's rows (the only logits readable).
                    hbuf.resize((size_t) pending_t);
                    logits.resize((size_t) eng.n_vocab);
                    for (int t = 0; t < pending_t; t++) {
                        if (!eng.copy_logits(t, logits.data()))
                            LS_STRATA_DIE("copy_logits failed");
                        const int32_t best = vtoks[(size_t) S - pending_t + t];
                        const float top1 = logits[best];
                        float top2 = -1e30f;
                        for (int64_t v = 0; v < eng.n_vocab; v++)
                            if (v != (int64_t) best && logits[v] > top2)
                                top2 = logits[v];
                        hbuf[t] = f32_to_f16(top1 - top2);
                    }
                    uint32_t gshape[3] = { 1, (uint32_t) pending_t, 1 };
                    lsp1_produce(out, hbuf.data(), (uint64_t) pending_t * 2,
                                 gshape, 0, false);
                } else {
                    logits.resize((size_t) eng.n_vocab);
                    if (!eng.copy_logits(pending_t - 1, logits.data()))
                        LS_STRATA_DIE("copy_logits failed");
                    hbuf.resize((size_t) eng.n_vocab);
                    for (int64_t i = 0; i < eng.n_vocab; i++)
                        hbuf[i] = f32_to_f16(logits[i]);
                    uint32_t lshape[3] = { 1, 1, (uint32_t) eng.n_vocab };
                    lsp1_produce(out, hbuf.data(), (uint64_t) eng.n_vocab * 2,
                                 lshape, 0, false);
                }
            }
        } else {
            uint32_t oshape[3] = { 1, (uint32_t) S, (uint32_t) eng.wire_d };
            lsp1_produce(out, h_out.data(), h_out.size() * 4, oshape,
                         flags & ~LSP1_END_OF_SESSION, pending_end);
        }
        if (flags & LSP1_EXPORT_KV) {
#ifdef HAVE_STRATA_LS
            // BINDING: strata-ls-porting.txt — QSA layers' K/V stream as
            // [n_kv,n_pos,hd] bf16 records (K then V per layer, layer order),
            // then an EOS sentinel. Mirrors worker_mlx's --chan-kv export.
            if (!kv_out) LS_STRATA_DIE("EXPORT_KV without --chan-kv");
            std::vector<float> kvf, vvf;
            std::vector<uint16_t> kvb;
            int n_exported = 0;
            for (int64_t il = o.lo; il < o.hi; il++) {
                int32_t n_kv = 0, n_pos = 0, hd = 0;
                if (strata_ls_kv_shape(eng.ver, (int32_t) il, &n_kv, &n_pos, &hd) <= 0)
                    continue;   // GDN layers carry no KV records
                kvf.resize((size_t) n_kv * n_pos * hd);
                vvf.resize((size_t) n_kv * n_pos * hd);
                kvb.resize((size_t) n_kv * n_pos * hd);
                if (strata_ls_kv_read(eng.ver, (int32_t) il, kvf.data(), vvf.data()) <= 0)
                    LS_STRATA_DIE("kv read failed");
                uint32_t kshape[3] = { (uint32_t) n_kv, (uint32_t) n_pos,
                                       (uint32_t) hd };
                for (size_t e = 0; e < kvb.size(); e++)
                    kvb[e] = f32_to_bf16(kvf[e]);
                lsp1_produce(kv_out, kvb.data(), (uint64_t) kvb.size() * 2,
                             kshape, 0, false);
                for (size_t e = 0; e < kvb.size(); e++)
                    kvb[e] = f32_to_bf16(vvf[e]);
                lsp1_produce(kv_out, kvb.data(), (uint64_t) kvb.size() * 2,
                             kshape, 0, false);
                n_exported++;
            }
            uint16_t eos = 0;
            uint32_t eshape[3] = { 1, 0, 0 };
            lsp1_produce(kv_out, &eos, 2, eshape, LSP1_END_OF_SESSION, true);
            fprintf(stderr, "ls-worker-strata: kv exported %d layers\n", n_exported);
            if (last)
                break; // consumer role hands off to the decode stage
#else
            LS_STRATA_DIE("EXPORT_KV requires strata_ls_kv_* (strata_ls patch)");
#endif
        }
        if (pending_end) break;
    }

    flush_pending();
    if (!o.report.empty()) {
        FILE * f = fopen(o.report.c_str(), "w");
        if (f) {
            fprintf(f, "{\"engine\":\"strata\",\"layers\":[%d,%d],\"pos\":%lld}\n",
                    o.lo, o.hi, (long long) pos);
            fclose(f);
        }
    }
    return 0;
}

#endif // LS_STRATA_WORKER_H
