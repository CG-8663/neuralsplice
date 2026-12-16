// test_strata_worker: unit coverage for the ls-worker-strata record loop
// (ls_strata_worker.h) over real LSP1 channels with a deterministic fake
// engine — the strata analogue of test_tqllm_worker. No CUDA, no Strata
// SDK, no model: every run path the loop owns (chunking, COMMIT trims,
// DRAFT autoregression, VERIFY rows, SEND_LOGITS packing, hidden-width and
// control-op refusals, EOS) is exercised here.
//
// LS_STRATA_DIE throws LsWorkerRefusal so a refusal is assertable in-process
// instead of exiting.

#include <exception>
#include <string>

struct LsWorkerRefusal : std::exception {
    std::string msg;
    explicit LsWorkerRefusal(const char * m) : msg(m) {}
    const char * what() const noexcept override { return msg.c_str(); }
};

#define LS_STRATA_DIE(msg) throw LsWorkerRefusal(msg)
#include "ls_strata_worker.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

static int failures = 0;
#define CHECK(cond, ...)                                                  \
    do {                                                                  \
        if (!(cond)) {                                                    \
            failures++;                                                   \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);          \
            fprintf(stderr, __VA_ARGS__);                                 \
            fprintf(stderr, "\n");                                        \
        }                                                                 \
    } while (0)

// Deterministic pseudo-engine. A non-last stage maps each input row r to
// r + shift elementwise (so full = A-then-B compositions stay exact). A
// last stage emits the argmax index of the transformed row mod n_vocab —
// a pure function of the row, so split and whole-model arms agree.
struct FakeStrata {
    float * hand_in = nullptr;
    float * hand_out = nullptr;
    std::vector<int32_t> dummy_ids;
    int64_t wire_d = 8;
    int64_t n_vocab = 16;
    int64_t n_layers = 4;
    int max_t = 4;
    bool first = false, last = false;
    float shift = 0.0f;
    std::vector<std::pair<int, int64_t>> runs;
    std::vector<int> commits;
    bool ok = true;
    std::string err;

    FakeStrata(bool f, bool l, float s) : first(f), last(l), shift(s) {
        hand_in = new float[(size_t) max_t * wire_d];
        hand_out = new float[(size_t) max_t * wire_d];
        dummy_ids.assign((size_t) max_t, 0);
    }
    ~FakeStrata() { delete[] hand_in; delete[] hand_out; }

    static float embed(int32_t tok, int64_t j) {
        return (float) ((tok * 31 + (int32_t) j * 7) % 97);
    }

    bool run(int T, const int32_t * toks, int64_t pos0, int32_t * out) {
        runs.emplace_back(T, pos0);
        for (int t = 0; t < T; t++) {
            int best = 0;
            float bv = -1e30f;
            for (int64_t j = 0; j < wire_d; j++) {
                float v = first ? embed(toks[t], j) : hand_in[t * wire_d + j];
                v += shift;
                if (!last) hand_out[t * wire_d + j] = v;
                if (v > bv) { bv = v; best = (int) j; }
            }
            out[t] = best % (int) n_vocab;
            (void) pos0;
        }
        return true;
    }
    bool commit(int n_keep) { commits.push_back(n_keep); return true; }
    bool copy_logits(int t, float * host) {
        for (int64_t v = 0; v < n_vocab; v++) host[v] = (float) v * 0.5f + (float) t;
        return true;
    }
    bool disp_failed() { return false; }
};

// A live channel pair on disk under a per-case session.
struct Pipe {
    std::string sess;
    lsp1_channel * w_in = nullptr;   // test produces records here
    lsp1_channel * r_in = nullptr;   // serve consumes here
    lsp1_channel * w_out = nullptr;  // serve produces replies here
    lsp1_channel * r_out = nullptr;  // test reads replies here

    Pipe(const char * tag, uint32_t in_dtype, uint32_t out_dtype) {
        sess = std::string("tw-") + tag + "-" +
               std::to_string((long long) std::chrono::steady_clock::now()
                              .time_since_epoch().count());
        char p[LSP1_PATH_MAX];
        lsp1_channel_path(p, sess.c_str(), "in");
        lsp1_channel * c_in = lsp1_channel_create(p, "in", 1u << 20, in_dtype, 3);
        lsp1_channel_path(p, sess.c_str(), "out");
        lsp1_channel * c_out = lsp1_channel_create(p, "out", 1u << 20, out_dtype, 3);
        lsp1_channel_close(c_in);
        lsp1_channel_close(c_out);
        lsp1_channel_path(p, sess.c_str(), "in");
        w_in = lsp1_channel_open(p, false, 5.0);
        r_in = lsp1_channel_open(p, false, 5.0);
        lsp1_channel_path(p, sess.c_str(), "out");
        w_out = lsp1_channel_open(p, false, 5.0);
        r_out = lsp1_channel_open(p, false, 5.0);
    }
    ~Pipe() {
        lsp1_channel_close(w_in); lsp1_channel_close(r_in);
        lsp1_channel_close(w_out); lsp1_channel_close(r_out);
        char p[LSP1_PATH_MAX];
        lsp1_channel_path(p, sess.c_str(), "in"); unlink(p);
        lsp1_channel_path(p, sess.c_str(), "out"); unlink(p);
    }
};

// Serve harness: runs the loop on a thread; a thrown LsWorkerRefusal lands
// in `died` (empty = clean EOS or still running).
struct Serve {
    FakeStrata * eng;
    Pipe * pipe;
    LsStrataServeOpts opts;
    std::thread th;
    std::string died;
    int rc = -1;

    Serve(FakeStrata * e, Pipe * p, const LsStrataServeOpts & o)
        : eng(e), pipe(p), opts(o) {
        th = std::thread([this] {
            try {
                rc = ls_strata_serve(*eng, pipe->r_in, pipe->w_out,
                                     nullptr, nullptr, opts);
            } catch (const LsWorkerRefusal & r) {
                died = r.msg;
            }
        });
    }
    void join() { if (th.joinable()) th.join(); }
};

static void send(lsp1_channel * ch, const void * data, uint64_t nbytes,
                 const uint32_t shape[3], uint32_t flags, bool end) {
    uint32_t wr = lsp1_produce(ch, data, nbytes, shape, flags, end);
    CHECK(wr > 0, "produce returned %u", wr);
}

static bool recv(lsp1_channel * ch, std::vector<uint8_t> & dst,
                 uint32_t shape[3], uint32_t * flags, double timeout_s = 5.0) {
    dst.resize(lsp1_channel_capacity(ch));
    return lsp1_consume(ch, dst.data(), dst.size(), shape, flags, timeout_s) == 1;
}

// ------------------------------------------------------------------ cases

static void t_hidden_to_hidden() { // mid stage: rows pass through + shift
    Pipe p("h2h", LSP1_DTYPE_FP32, LSP1_DTYPE_FP32);
    FakeStrata eng(false, false, 10.0f);
    LsStrataServeOpts o; o.lo = 1; o.hi = 3;
    Serve s(&eng, &p, o);
    // S=6 rows, max_t=4 -> windows 4+2
    std::vector<float> rows(6 * 8);
    for (size_t i = 0; i < rows.size(); i++) rows[i] = (float) (i % 13);
    uint32_t shp[3] = { 1, 6, 8 };
    send(p.w_in, rows.data(), rows.size() * 4, shp, 0, false);
    std::vector<uint8_t> got; uint32_t rshp[3], rflags;
    CHECK(recv(p.r_out, got, rshp, &rflags), "no reply on h2h");
    CHECK(rshp[0] == 1 && rshp[1] == 6 && rshp[2] == 8,
          "h2h shape [%u,%u,%u]", rshp[0], rshp[1], rshp[2]);
    const float * out = (const float *) got.data();
    bool okf = true;
    for (size_t i = 0; i < rows.size(); i++)
        if (out[i] != rows[i] + 10.0f) okf = false;
    CHECK(okf, "h2h payload not row+shift");
    CHECK(eng.runs.size() == 2 && eng.runs[0].first == 4 &&
          eng.runs[1].first == 2 && eng.runs[1].second == 4,
          "chunking runs=%zu", eng.runs.size());
    // EOS arrives as end=true on a valid record; flush commits both windows
    std::vector<float> tail(8, 2.0f);
    uint32_t esh[3] = { 1, 1, 8 };
    send(p.w_in, tail.data(), tail.size() * 4, esh, 0, true);
    std::vector<uint8_t> got2; uint32_t rs2[3], rf2;
    CHECK(recv(p.r_out, got2, rs2, &rf2), "no EOS reply");
    s.join();
    CHECK(s.died.empty(), "h2h died: %s", s.died.c_str());
    CHECK(s.rc == 0, "h2h rc=%d", s.rc);
    // each new window commits the previous one, EOS commits the last
    CHECK(eng.commits == std::vector<int>({ 4, 2, 1 }),
          "commits=%zu", eng.commits.size());
}

static void t_tokens_to_argmax() { // whole model: u32 ids -> u32 argmax
    Pipe p("t2a", LSP1_DTYPE_U32, LSP1_DTYPE_U32);
    FakeStrata eng(true, true, 0.0f);
    LsStrataServeOpts o; o.first = true; o.last = true; o.lo = 0; o.hi = 4;
    Serve s(&eng, &p, o);
    std::vector<uint32_t> ids = { 5, 6, 7 };
    uint32_t shp[3] = { 1, 3, 0 };
    send(p.w_in, ids.data(), ids.size() * 4, shp, 0, false);
    std::vector<uint8_t> got; uint32_t rshp[3], rflags;
    CHECK(recv(p.r_out, got, rshp, &rflags), "no reply on t2a");
    CHECK(rshp[0] == 1 && rshp[1] == 1 && rshp[2] == 1,
          "t2a reply shape [%u,%u,%u]", rshp[0], rshp[1], rshp[2]);
    // expected: argmax of embed(7) row (last row of the window)
    int want = 0; float bv = -1e30f;
    for (int64_t j = 0; j < 8; j++)
        if (FakeStrata::embed(7, j) > bv) { bv = FakeStrata::embed(7, j); want = (int) j; }
    CHECK(*(const uint32_t *) got.data() == (uint32_t) want,
          "t2a argmax %u != %d", *(const uint32_t *) got.data(), want);
    uint32_t tail = 11;
    uint32_t esh[3] = { 1, 1, 0 };
    send(p.w_in, &tail, 4, esh, 0, true);
    std::vector<uint8_t> got2; uint32_t rs2[3], rf2;
    CHECK(recv(p.r_out, got2, rs2, &rf2), "no EOS reply");
    s.join();
    CHECK(s.died.empty() && s.rc == 0, "t2a died: %s rc=%d",
          s.died.c_str(), s.rc);
}

static void t_hidden_width_refusal() {
    Pipe p("wid", LSP1_DTYPE_FP32, LSP1_DTYPE_U32);
    FakeStrata eng(false, true, 0.0f);
    LsStrataServeOpts o; o.last = true; o.lo = 2; o.hi = 4;
    Serve s(&eng, &p, o);
    std::vector<float> rows(2 * 7, 1.0f);      // width 7 != wire_d 8
    uint32_t shp[3] = { 1, 2, 7 };
    send(p.w_in, rows.data(), rows.size() * 4, shp, 0, false);
    s.join();
    CHECK(s.died.find("hand-off size") != std::string::npos,
          "width refusal msg: %s", s.died.c_str());
}

static void t_commit_paths() {
    // trim inside the tentative window -> commit(n_keep), pos rewound
    {
        Pipe p("ci", LSP1_DTYPE_FP32, LSP1_DTYPE_FP32);
        FakeStrata eng(false, false, 0.0f);
        LsStrataServeOpts o; o.lo = 1; o.hi = 2;
        Serve s(&eng, &p, o);
        std::vector<float> rows(4 * 8, 1.0f);
        uint32_t shp[3] = { 1, 4, 8 };
        send(p.w_in, rows.data(), rows.size() * 4, shp, 0, false);
        std::vector<uint8_t> got; uint32_t rs[3], rf;
        recv(p.r_out, got, rs, &rf);
        uint32_t trim = 2;
        uint32_t csh[3] = { 1, 1, 0 };
        send(p.w_in, &trim, 4, csh, LSP1_COMMIT, false);
        std::vector<float> tail(8, 1.0f);
        uint32_t esh[3] = { 1, 1, 8 };
        send(p.w_in, tail.data(), tail.size() * 4, esh, 0, true);
        recv(p.r_out, got, rs, &rf);
        s.join();
        CHECK(s.died.empty(), "commit-inside died: %s", s.died.c_str());
        CHECK(eng.commits == std::vector<int>({ 2, 1 }),
              "commit-inside commits=%zu", eng.commits.size());
        // pos rewound by the trim: the EOS window ran at pos = 4 - 2 = 2
        CHECK(eng.runs.back().second == 2, "post-trim pos0=%lld",
              (long long) eng.runs.back().second);
    }
    // trim past the tentative window -> refusal
    {
        Pipe p("cx", LSP1_DTYPE_FP32, LSP1_DTYPE_FP32);
        FakeStrata eng(false, false, 0.0f);
        LsStrataServeOpts o; o.lo = 1; o.hi = 2;
        Serve s(&eng, &p, o);
        std::vector<float> rows(4 * 8, 1.0f);
        uint32_t shp[3] = { 1, 4, 8 };
        send(p.w_in, rows.data(), rows.size() * 4, shp, 0, false);
        std::vector<uint8_t> got; uint32_t rs[3], rf;
        recv(p.r_out, got, rs, &rf);
        uint32_t trim = 5;
        uint32_t csh[3] = { 1, 1, 0 };
        send(p.w_in, &trim, 4, csh, LSP1_COMMIT, false);
        s.join();
        CHECK(s.died.find("crosses a committed window") != std::string::npos,
              "cross-window msg: %s", s.died.c_str());
    }
    // trim == pending_t (whole window) -> refusal
    {
        Pipe p("cw", LSP1_DTYPE_FP32, LSP1_DTYPE_FP32);
        FakeStrata eng(false, false, 0.0f);
        LsStrataServeOpts o; o.lo = 1; o.hi = 2;
        Serve s(&eng, &p, o);
        std::vector<float> rows(4 * 8, 1.0f);
        uint32_t shp[3] = { 1, 4, 8 };
        send(p.w_in, rows.data(), rows.size() * 4, shp, 0, false);
        std::vector<uint8_t> got; uint32_t rs[3], rf;
        recv(p.r_out, got, rs, &rf);
        uint32_t trim = 4;
        uint32_t csh[3] = { 1, 1, 0 };
        send(p.w_in, &trim, 4, csh, LSP1_COMMIT, false);
        s.join();
        CHECK(s.died.find("whole last window") != std::string::npos,
              "whole-window msg: %s", s.died.c_str());
    }
    // commit payload < 4 -> refusal (reachable on a 2-byte-dtype channel)
    {
        Pipe p("cp", LSP1_DTYPE_FP16, LSP1_DTYPE_FP32);
        FakeStrata eng(false, false, 0.0f);
        LsStrataServeOpts o; o.lo = 1; o.hi = 2;
        Serve s(&eng, &p, o);
        uint16_t tiny = 0;
        uint32_t csh[3] = { 1, 1, 0 };   // 1 elem * 2B = 2 < 4
        send(p.w_in, &tiny, 2, csh, LSP1_COMMIT, false);
        s.join();
        CHECK(s.died.find("commit payload < 4 bytes") != std::string::npos,
              "short-commit msg: %s", s.died.c_str());
    }
    // n_trim = 0 flushes the pending window, emits nothing
    {
        Pipe p("c0", LSP1_DTYPE_FP32, LSP1_DTYPE_FP32);
        FakeStrata eng(false, false, 0.0f);
        LsStrataServeOpts o; o.lo = 1; o.hi = 2;
        Serve s(&eng, &p, o);
        std::vector<float> rows(4 * 8, 1.0f);
        uint32_t shp[3] = { 1, 4, 8 };
        send(p.w_in, rows.data(), rows.size() * 4, shp, 0, false);
        std::vector<uint8_t> got; uint32_t rs[3], rf;
        recv(p.r_out, got, rs, &rf);
        uint32_t trim = 0;
        uint32_t csh[3] = { 1, 1, 0 };
        send(p.w_in, &trim, 4, csh, LSP1_COMMIT, false);
        std::vector<float> tail(8, 1.0f);
        uint32_t esh[3] = { 1, 1, 8 };
        send(p.w_in, tail.data(), tail.size() * 4, esh, 0, true);
        recv(p.r_out, got, rs, &rf);
        s.join();
        CHECK(s.died.empty(), "commit-0 died: %s", s.died.c_str());
        CHECK(eng.commits == std::vector<int>({ 4, 1 }),
              "commit-0 commits=%zu", eng.commits.size());
    }
}

static void t_draft() {
    // {anchor,K} -> K autoregressive ids
    {
        Pipe p("dr", LSP1_DTYPE_U32, LSP1_DTYPE_U32);
        FakeStrata eng(true, true, 0.0f);
        LsStrataServeOpts o; o.first = true; o.last = true; o.lo = 0; o.hi = 4;
        Serve s(&eng, &p, o);
        uint32_t pl[2] = { 9, 3 };
        uint32_t dsh[3] = { 1, 2, 0 };
        send(p.w_in, pl, 8, dsh, LSP1_DRAFT, false);
        std::vector<uint8_t> got; uint32_t rs[3], rf;
        CHECK(recv(p.r_out, got, rs, &rf), "no draft reply");
        CHECK(rs[0] == 1 && rs[1] == 3 && rs[2] == 1,
              "draft shape [%u,%u,%u]", rs[0], rs[1], rs[2]);
        const uint32_t * toks = (const uint32_t *) got.data();
        int32_t cur = 9;
        for (int i = 0; i < 3; i++) {
            int want = 0; float bv = -1e30f;
            for (int64_t j = 0; j < 8; j++)
                if (FakeStrata::embed(cur, j) > bv) { bv = FakeStrata::embed(cur, j); want = (int) j; }
            CHECK(toks[i] == (uint32_t) want, "draft[%d] %u != %d", i, toks[i], want);
            cur = (int32_t) toks[i];
        }
        CHECK(eng.runs.size() == 3, "draft runs=%zu", eng.runs.size());
        uint32_t tail = 4;
        uint32_t esh[3] = { 1, 1, 0 };
        send(p.w_in, &tail, 4, esh, 0, true);
        std::vector<uint8_t> got2; uint32_t rs2[3], rf2;
        recv(p.r_out, got2, rs2, &rf2);
        s.join();
        CHECK(s.died.empty(), "draft died: %s", s.died.c_str());
    }
    // draft on a non-whole-model worker refuses
    {
        Pipe p("drx", LSP1_DTYPE_FP32, LSP1_DTYPE_FP32);
        FakeStrata eng(false, false, 0.0f);
        LsStrataServeOpts o; o.lo = 1; o.hi = 2;
        Serve s(&eng, &p, o);
        uint32_t pl[2] = { 1, 3 };
        uint32_t dsh[3] = { 1, 2, 0 };
        send(p.w_in, pl, 8, dsh, LSP1_DRAFT, false);
        s.join();
        CHECK(s.died.find("requires --first --last") != std::string::npos,
              "draft-scope msg: %s", s.died.c_str());
    }
    // draft payload < 8 / K out of range -> refusals
    for (const char * which : { "short", "k0", "kmax" }) {
        Pipe p(which, LSP1_DTYPE_U32, LSP1_DTYPE_U32);
        FakeStrata eng(true, true, 0.0f);
        LsStrataServeOpts o; o.first = true; o.last = true;
        Serve s(&eng, &p, o);
        uint32_t pl[2] = { 1, 0 };
        if (std::string(which) == "kmax") pl[1] = 513;
        uint32_t dsh[3] = { 1, std::string(which) == "short" ? 0u : 2u, 0 };
        send(p.w_in, pl, std::string(which) == "short" ? 4 : 8, dsh,
             LSP1_DRAFT, false);
        s.join();
        const char * want = std::string(which) == "short"
            ? "draft payload < 8 bytes" : "bad draft K";
        CHECK(s.died.find(want) != std::string::npos,
              "%s msg: %s", which, s.died.c_str());
    }
}

// Eng surface with the one-shot NextN MTP head (strata-mtp-porting.txt):
// forwards the whole FakeStrata surface and adds mtp_draft. mtp_ok=false
// models a pack without the NextN tensor — the member exists, the head
// refuses (n < 0), and the loop must fall back to autoregression.
struct FakeStrataWithMtp {
    FakeStrata inner = FakeStrata(true, true, 0.0f);
    bool mtp_ok = false;
    int mtp_calls = 0;

    int64_t & wire_d = inner.wire_d;
    int64_t & n_vocab = inner.n_vocab;
    int64_t & n_layers = inner.n_layers;
    int & max_t = inner.max_t;
    float * & hand_in = inner.hand_in;
    float * & hand_out = inner.hand_out;
    std::vector<int32_t> & dummy_ids = inner.dummy_ids;

    bool run(int T, const int32_t * toks, int64_t pos0, int32_t * out) {
        return inner.run(T, toks, pos0, out);
    }
    bool commit(int n_keep) { return inner.commit(n_keep); }
    bool copy_logits(int t, float * host) { return inner.copy_logits(t, host); }
    bool disp_failed() { return inner.disp_failed(); }

    // One graph launch: k proposals off the embedded NextN head.
    // Deterministic fn of (anchor, i) so the test pins every byte.
    int mtp_draft(int32_t anchor, uint32_t K, uint32_t * out) {
        mtp_calls++;
        if (!mtp_ok) return -1;
        for (uint32_t i = 0; i < K; i++)
            out[i] = (uint32_t)((anchor + 3 * (int32_t) i + 1) % (int32_t) inner.n_vocab);
        return (int) K;
    }
};

// Serve harness for any Eng type (the MTP cases need a different engine
// than the hard-typed FakeStrata harness above).
struct ServeAny {
    Pipe * pipe;
    LsStrataServeOpts opts;
    std::thread th;
    std::string died;
    int rc = -1;
    template <typename Eng>
    ServeAny(Eng * e, Pipe * p, const LsStrataServeOpts & o)
        : pipe(p), opts(o) {
        th = std::thread([this, e] {
            try {
                rc = ls_strata_serve(*e, pipe->r_in, pipe->w_out,
                                     nullptr, nullptr, opts);
            } catch (const LsWorkerRefusal & r) {
                died = r.msg;
            }
        });
    }
    void join() { if (th.joinable()) th.join(); }
};

static void t_draft_mtp() {
    // fast path: the NextN head answers in one call, zero autoregression runs
    {
        Pipe p("mt1", LSP1_DTYPE_U32, LSP1_DTYPE_U32);
        FakeStrataWithMtp eng;
        eng.mtp_ok = true;
        LsStrataServeOpts o; o.first = true; o.last = true; o.lo = 0; o.hi = 4;
        ServeAny s(&eng, &p, o);
        uint32_t pl[2] = { 9, 3 };
        uint32_t dsh[3] = { 1, 2, 0 };
        send(p.w_in, pl, 8, dsh, LSP1_DRAFT, false);
        std::vector<uint8_t> got; uint32_t rs[3], rf;
        CHECK(recv(p.r_out, got, rs, &rf), "mtp: no draft reply");
        CHECK(rs[0] == 1 && rs[1] == 3 && rs[2] == 1,
              "mtp shape [%u,%u,%u]", rs[0], rs[1], rs[2]);
        const uint32_t * toks = (const uint32_t *) got.data();
        for (int i = 0; i < 3; i++)
            CHECK(toks[i] == (uint32_t)((9 + 3 * i + 1) % 16),
                  "mtp[%d] %u != %d", i, toks[i], (9 + 3 * i + 1) % 16);
        CHECK(eng.mtp_calls == 1, "mtp calls=%d", eng.mtp_calls);
        CHECK(eng.inner.runs.empty(), "mtp fast path ran %zu windows",
              eng.inner.runs.size());
        uint32_t tail = 4; uint32_t esh[3] = { 1, 1, 0 };
        send(p.w_in, &tail, 4, esh, 0, true);
        std::vector<uint8_t> g2; uint32_t r2[3], f2;
        recv(p.r_out, g2, r2, &f2);
        s.join();
        CHECK(s.died.empty(), "mtp died: %s", s.died.c_str());
    }
    // head present but refuses (no NextN tensor): exact fallback semantics —
    // same autoregressive ids the plain arm produces, windows run again
    {
        Pipe p("mt0", LSP1_DTYPE_U32, LSP1_DTYPE_U32);
        FakeStrataWithMtp eng;
        eng.mtp_ok = false;
        LsStrataServeOpts o; o.first = true; o.last = true; o.lo = 0; o.hi = 4;
        ServeAny s(&eng, &p, o);
        uint32_t pl[2] = { 9, 3 };
        uint32_t dsh[3] = { 1, 2, 0 };
        send(p.w_in, pl, 8, dsh, LSP1_DRAFT, false);
        std::vector<uint8_t> got; uint32_t rs[3], rf;
        CHECK(recv(p.r_out, got, rs, &rf), "fallback: no draft reply");
        CHECK(rs[1] == 3, "fallback K=%u", rs[1]);
        const uint32_t * toks = (const uint32_t *) got.data();
        int32_t cur = 9;
        for (int i = 0; i < 3; i++) {
            int want = 0; float bv = -1e30f;
            for (int64_t j = 0; j < 8; j++)
                if (FakeStrata::embed(cur, j) > bv) { bv = FakeStrata::embed(cur, j); want = (int) j; }
            CHECK(toks[i] == (uint32_t) want, "fb[%d] %u != %d", i, toks[i], want);
            cur = (int32_t) toks[i];
        }
        CHECK(eng.mtp_calls == 1, "fallback mtp calls=%d", eng.mtp_calls);
        CHECK(eng.inner.runs.size() == 3, "fallback runs=%zu", eng.inner.runs.size());
        uint32_t tail = 4; uint32_t esh[3] = { 1, 1, 0 };
        send(p.w_in, &tail, 4, esh, 0, true);
        std::vector<uint8_t> g2; uint32_t r2[3], f2;
        recv(p.r_out, g2, r2, &f2);
        s.join();
        CHECK(s.died.empty(), "fallback died: %s", s.died.c_str());
    }
}

static void t_verify_and_logits() {
    // VERIFY on last: per-row argmax (1,S,1) u32
    {
        Pipe p("vr", LSP1_DTYPE_FP32, LSP1_DTYPE_U32);
        FakeStrata eng(false, true, 0.0f);
        LsStrataServeOpts o; o.last = true; o.lo = 2; o.hi = 4;
        Serve s(&eng, &p, o);
        std::vector<float> rows(3 * 8);
        for (size_t i = 0; i < rows.size(); i++) rows[i] = (float) (i % 5);
        uint32_t shp[3] = { 1, 3, 8 };
        send(p.w_in, rows.data(), rows.size() * 4, shp, LSP1_VERIFY, false);
        std::vector<uint8_t> got; uint32_t rs[3], rf;
        CHECK(recv(p.r_out, got, rs, &rf), "no verify reply");
        CHECK(rs[0] == 1 && rs[1] == 3 && rs[2] == 1,
              "verify shape [%u,%u,%u]", rs[0], rs[1], rs[2]);
        const uint32_t * r = (const uint32_t *) got.data();
        for (int t = 0; t < 3; t++) {
            int want = 0; float bv = -1e30f;
            for (int64_t j = 0; j < 8; j++)
                if (rows[t * 8 + j] > bv) { bv = rows[t * 8 + j]; want = (int) j; }
            CHECK(r[t] == (uint32_t) want, "verify row %d: %u != %d", t, r[t], want);
        }
        std::vector<float> tail(8, 1.0f);
        uint32_t esh[3] = { 1, 1, 8 };
        send(p.w_in, tail.data(), tail.size() * 4, esh, 0, true);
        recv(p.r_out, got, rs, &rf);
        s.join();
        CHECK(s.died.empty(), "verify died: %s", s.died.c_str());
    }
    // SEND_LOGITS on last (no verify): trailing [1,1,V] f16 record
    {
        Pipe p("lg", LSP1_DTYPE_FP32, LSP1_DTYPE_U32);
        FakeStrata eng(false, true, 0.0f);
        LsStrataServeOpts o; o.last = true; o.lo = 2; o.hi = 4;
        Serve s(&eng, &p, o);
        std::vector<float> rows(2 * 8, 1.0f);
        uint32_t shp[3] = { 1, 2, 8 };
        send(p.w_in, rows.data(), rows.size() * 4, shp, LSP1_SEND_LOGITS, false);
        std::vector<uint8_t> got; uint32_t rs[3], rf;
        CHECK(recv(p.r_out, got, rs, &rf), "no argmax reply");
        std::vector<uint8_t> got2; uint32_t rs2[3], rf2;
        CHECK(recv(p.r_out, got2, rs2, &rf2), "no logits record");
        CHECK(rs2[0] == 1 && rs2[1] == 1 && rs2[2] == 16,
              "logits shape [%u,%u,%u]", rs2[0], rs2[1], rs2[2]);
        const uint16_t * h = (const uint16_t *) got2.data();
        // copy_logits fills host[v] = v*0.5 + t; row t=1 -> v*0.5+1
        CHECK(h[15] == f32_to_f16(8.5f), "logits[15] %04x != %04x",
              h[15], f32_to_f16(8.5f));
        CHECK(h[0] == f32_to_f16(1.0f), "logits[0] %04x != %04x",
              h[0], f32_to_f16(1.0f));
        std::vector<float> tail(8, 1.0f);
        uint32_t esh[3] = { 1, 1, 8 };
        send(p.w_in, tail.data(), tail.size() * 4, esh, 0, true);
        recv(p.r_out, got, rs, &rf);
        s.join();
        CHECK(s.died.empty(), "logits died: %s", s.died.c_str());
    }
    // VERIFY + SEND_LOGITS: gap record (1,pending_t,1) f16 after rows
    {
        Pipe p("vg", LSP1_DTYPE_FP32, LSP1_DTYPE_U32);
        FakeStrata eng(false, true, 0.0f);
        LsStrataServeOpts o; o.last = true; o.lo = 2; o.hi = 4;
        Serve s(&eng, &p, o);
        std::vector<float> rows(2 * 8, 1.0f);
        uint32_t shp[3] = { 1, 2, 8 };
        send(p.w_in, rows.data(), rows.size() * 4, shp,
             LSP1_VERIFY | LSP1_SEND_LOGITS, false);
        std::vector<uint8_t> got; uint32_t rs[3], rf;
        CHECK(recv(p.r_out, got, rs, &rf), "no verify rows");
        std::vector<uint8_t> got2; uint32_t rs2[3], rf2;
        CHECK(recv(p.r_out, got2, rs2, &rf2), "no gap record");
        CHECK(rs2[0] == 1 && rs2[1] == 2 && rs2[2] == 1,
              "gap shape [%u,%u,%u]", rs2[0], rs2[1], rs2[2]);
        // input row all 1.0 -> fake's argmax = index 0 (ties keep lowest);
        // gap = logits[0] - max(other) = (0.5*0 + t) - (0.5*15 + t) = -7.5
        const uint16_t * g = (const uint16_t *) got2.data();
        for (int t = 0; t < 2; t++) {
            float want = 0.5f * 0 - 0.5f * 15;
            CHECK(g[t] == f32_to_f16(want), "gap[%d] %04x != %04x",
                  t, g[t], f32_to_f16(want));
        }
        std::vector<float> tail(8, 1.0f);
        uint32_t esh[3] = { 1, 1, 8 };
        send(p.w_in, tail.data(), tail.size() * 4, esh, 0, true);
        recv(p.r_out, got, rs, &rf);
        s.join();
        CHECK(s.died.empty(), "verify+gap died: %s", s.died.c_str());
    }
}

static void t_export_kv_refusal() {
    Pipe p("kv", LSP1_DTYPE_FP32, LSP1_DTYPE_U32);
    FakeStrata eng(false, true, 0.0f);
    LsStrataServeOpts o; o.last = true; o.lo = 2; o.hi = 4;
    Serve s(&eng, &p, o);
    std::vector<float> rows(8, 1.0f);
    uint32_t shp[3] = { 1, 1, 8 };
    send(p.w_in, rows.data(), rows.size() * 4, shp, LSP1_EXPORT_KV, false);
    s.join();
    CHECK(s.died.find("requires strata_ls_kv_") != std::string::npos,
          "export-kv msg: %s", s.died.c_str());
}

int main() {
    char tmpl[] = "/tmp/lstw-XXXXXX";
    const char * dir = mkdtemp(tmpl);
    if (!dir) { perror("mkdtemp"); return 2; }
    setenv("LSP1_SHM_DIR", dir, 1);

    t_hidden_to_hidden();
    t_tokens_to_argmax();
    t_hidden_width_refusal();
    t_commit_paths();
    t_draft();
    t_draft_mtp();
    t_verify_and_logits();
    t_export_kv_refusal();

    if (failures == 0) {
        printf("test_strata_worker: all checks passed\n");
        return 0;
    }
    fprintf(stderr, "test_strata_worker: %d failure(s)\n", failures);
    return 1;
}
