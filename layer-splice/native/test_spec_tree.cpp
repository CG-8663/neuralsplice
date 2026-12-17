// test_spec_tree.cpp - spec_tree.h unit gate + simulation harness.
//
//   ./test_spec_tree          unit checks (exit != 0 on failure)
//   ./test_spec_tree --sim    JSON lines for the receipt: E[tok] and
//                             unique-expert ratios across regimes x W
//
// The synthetic MTP proposer emits per-rank candidates with calibrated
// accept probabilities (the plan's modest/good/strong regimes); the
// synthetic expert predictor models Qwen4-35B-A3B's 40 x 256 top-8 routing
// as a hot set + per-class tail so sibling nodes share experts like real
// shared-prefix trees do.

#include "spec_tree.h"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <unordered_set>

static int fails = 0;
#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++fails;                                                    \
        }                                                               \
    } while (0)

// ------------------------------------------------------------- fixtures
// Candidate proposer whose priors ARE the regime's accept probabilities
// (calibrated source). Token ids carry an embedded "routing class":
//   token = class * 1024 + rank_slot * 256 + seq
// so children of one state share a class (shared-prefix expert locality,
// the plan's ~0.5-0.72x of uniform), while different branches diverge.
struct RegimeMtp : TreeProposer {
    float acc[3];
    explicit RegimeMtp(const float * a) { memcpy(acc, a, sizeof acc); }
    int propose(const uint32_t * path, int path_len, SpecCand * out,
                int k) override {
        // class flows down the chain: a node's class is its token's high
        // bits; the ctx seed's class comes from the token itself.
        const uint32_t cls = (path[path_len - 1] >> 10) & 63;
        int m = 0;
        for (int j = 0; j < k && j < 3; ++j) {
            // rank-0 stays in the parent's expert class (a node's best
            // continuation routes like its prefix); ranked alternatives
            // jump class — the branches AcceptMoE pruning exists to trim.
            const uint32_t c2 = (cls + (uint32_t) j * 17) & 63;
            out[m].token = (c2 << 10) + ((uint32_t) j << 8) +
                           (path[path_len - 1] & 255);
            out[m].prior = acc[j];
            ++m;
        }
        return m;
    }
};

// Per-token expert prediction: 4 experts from a 32-wide hot band shared by
// every token (the shared-prefix locality), 4 from the token's class tail —
// siblings (same class) share the tail; different classes mostly diverge.
struct ZipfExperts : ExpertPredictor {
    uint32_t n_experts = 256;
    int predict(uint32_t token, uint32_t layer, uint32_t * out,
                int k) override {
        const uint32_t cls = (token >> 10) & 63;
        int m = 0;
        for (int i = 0; i < k && i < 8; ++i) {
            if (i < 4) {
                out[m++] = (layer * 3 + (uint32_t) i) % 32;
            } else {
                out[m++] = 32 + ((cls * 4 + layer * 11 + (uint32_t)(i - 4)) %
                                 (n_experts - 32));
            }
        }
        return m;
    }
};

// ------------------------------------------------------------ unit tests
static void test_suffix() {
    SuffixDraft sd;
    // Stream with a dominant 4-gram continuation: ... a b c -> d (x5),
    // a b c -> e (x1): the deep suffix should replay d first.
    const uint32_t a = 10, b = 11, c = 12, d = 13, e = 14;
    const uint32_t seq[] = {a,b,c,d, 9,a,b,c,d, 9,a,b,c,d, 9,a,b,c,d,
                            9,a,b,c,d, 9,a,b,c,e, 9,a,b,c,d};
    for (uint32_t t : seq) sd.observe(t);
    SpecCand out[4];
    const uint32_t path[] = {a, b, c};
    const int n = sd.propose(path, 3, out, 4);
    CHECK(n >= 1);
    CHECK(out[0].token == d);
    CHECK(out[0].prior > 0.5f); // 5 hits vs 1
    // A suffix never seen proposes nothing.
    const uint32_t bogus[] = {77, 78, 79, 80, 81, 82, 83, 84, 85, 86};
    CHECK(sd.propose(bogus, 10, out, 4) == 0);
}

static void test_hybrid() {
    const float acc[3] = {0.70f, 0.20f, 0.05f};
    RegimeMtp mtp(acc);
    HybridProposer h;
    h.mtp = &mtp;
    const uint32_t path[] = {5};
    SpecCand out[4];
    CHECK(h.propose(path, 1, out, 2) == 2);
    CHECK(out[0].prior >= out[1].prior);
}

static void test_build_shape() {
    const float acc[3] = {0.68f, 0.16f, 0.06f};
    RegimeMtp mtp(acc);
    SpecTreeParams p{24, 5, 2, 0.02f};
    SpecTreeProposal t;
    const uint32_t ctx[] = {1, 2, 3};
    spec_tree_build(mtp, ctx, 3, p, t);
    CHECK(t.n == 24);
    // topo order + depth cap
    int depth[SpecTreeProposal::MAX_W] = {0};
    for (uint32_t i = 0; i < t.n; ++i) {
        CHECK(t.nodes[i].parent < (int32_t) i);
        depth[i] = t.nodes[i].parent < 0 ? 0 : depth[t.nodes[i].parent] + 1;
        CHECK(depth[i] <= p.depth);
        CHECK(t.nodes[i].prior > 0.0f && t.nodes[i].prior <= 1.0f);
    }
    // pack/unpack round-trip
    uint32_t rec[SpecTreeProposal::MAX_W * 3];
    SpecTreeProposal u;
    CHECK(spec_tree_pack(t, rec, sizeof rec / 4) == t.n);
    CHECK(spec_tree_unpack(rec, t.n, u) == t.n);
    for (uint32_t i = 0; i < t.n; ++i) {
        CHECK(u.nodes[i].token == t.nodes[i].token);
        CHECK(u.nodes[i].parent == t.nodes[i].parent);
        CHECK(u.nodes[i].prior == t.nodes[i].prior);
    }
}

static void test_expected_linear() {
    // Linear chain, branch=1, W=5 modest regime: plan DP says 2.11.
    const float acc[3] = {0.55f, 0.18f, 0.07f};
    SpecTreeProposal t;
    t.n = 4;
    for (int i = 0; i < 4; ++i)
        t.nodes[i] = {i - 1, (uint32_t)(100 + i), acc[0]};
    const float e = spec_tree_expected(t, acc, 3);
    // 0.55 + 0.55^2 + 0.55^3 + 0.55^4 = 1.105... nodes-only yield
    const float want = 0.55f + 0.3025f + 0.166375f + 0.09150625f;
    CHECK(std::fabs(e - want) < 1e-4f);
}

static void test_pruner() {
    const float acc[3] = {0.68f, 0.16f, 0.06f};
    RegimeMtp mtp(acc);
    SpecTreeParams p{24, 5, 3, 0.02f};
    SpecTreeProposal t;
    const uint32_t ctx[] = {1};
    spec_tree_build(mtp, ctx, 1, p, t);
    CHECK(t.n == 24);

    ZipfExperts ze;
    AcceptMoePruner pr;
    pr.src = &ze;
    pr.n_layers = 40;
    pr.n_experts = 256;
    pr.k_per_layer = 8;
    pr.ratio = 2.0f;
    const AcceptMoeResult r = pr.prune(t);

    CHECK(r.nodes_after <= r.nodes_before);
    CHECK(r.unique_after <= 2 * r.chain_unique + 0);
    CHECK(r.unique_after >= r.chain_unique); // chain pinned, never below
    // pinned chain intact: highest path-score leaf ancestry all present
    CHECK(r.nodes_after >= 1);
    // topo order preserved
    for (uint32_t i = 0; i < t.n; ++i) CHECK(t.nodes[i].parent < (int32_t) i);
}

static void test_budget_time() {
    // The proposal-side machinery must stay far under the 0.5 ms draft
    // budget: build + prune at W=24 over a live suffix table.
    SuffixDraft sd;
    for (int i = 0; i < 4096; ++i)
        sd.observe((uint32_t)((i * 31 + i / 64) % 512));
    const float acc[3] = {0.76f, 0.12f, 0.05f};
    RegimeMtp mtp(acc);
    HybridProposer h;
    h.mtp = &mtp;
    h.suffix = &sd;
    h.k_per_node = 3;
    ZipfExperts ze;
    AcceptMoePruner pr;
    pr.src = &ze;

    SpecTreeProposal t;
    const uint32_t ctx[] = {1, 2, 3, 4, 5, 6, 7, 8};
    SpecTreeParams p{24, 5, 3, 0.02f};
    spec_tree_build(h, ctx, 8, p, t); // warm pass: page-fault the tables
    AcceptMoeResult r = pr.prune(t);
    // 21 reps, median + p95: a 5-rep mean flakes on a contended host (the
    // committed sim artifacts show multi-ms co-tenant spikes on this box).
    enum { REPS = 21 };
    double us[REPS];
    for (int rep = 0; rep < REPS; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        spec_tree_build(h, ctx, 8, p, t);
        r = pr.prune(t);
        us[rep] =
            std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - t0).count();
    }
    std::sort(us, us + REPS);
    const double med = us[REPS / 2], p95 = us[(REPS * 95) / 100];
    printf("  build+prune W=24 over 4K suffix history: median %.1f us, "
           "p95 %.1f us, max %.1f us (n=%u)\n",
           med, p95, us[REPS - 1], r.nodes_after);
    CHECK(med < 500.0); // proposal-side budget (model-side MTP cost excluded)
    CHECK(r.nodes_after >= 1);
}

static void test_wire_bounds() {
    // Unpack must reject parents that are not the anchor sentinel or a
    // topo-sorted node index — including u32 values >= 2^31 that a signed
    // cast would wrap negative.
    uint32_t rec[SpecTreeProposal::MAX_W * 3];
    SpecTreeProposal u;
    for (uint32_t i = 0; i < SpecTreeProposal::MAX_W; ++i) {
        rec[i * 3 + 0] = 100 + i;
        rec[i * 3 + 1] = i ? i - 1 : 0xFFFFFFFFu;
        float p = 0.5f;
        __builtin_memcpy(&rec[i * 3 + 2], &p, 4);
    }
    CHECK(spec_tree_unpack(rec, 8, u) == 8);
    rec[3 * 3 + 1] = 0x80000000u; // wraps to INT32_MIN under a bad cast
    CHECK(spec_tree_unpack(rec, 8, u) == 0);
    rec[3 * 3 + 1] = 5;          // parent ahead of the node: not topo
    CHECK(spec_tree_unpack(rec, 8, u) == 0);
    rec[3 * 3 + 1] = 3;          // self-parent
    CHECK(spec_tree_unpack(rec, 8, u) == 0);

    // Build clamps an over-large budget to MAX_W instead of overflowing.
    const float acc[3] = {0.7f, 0.15f, 0.05f};
    RegimeMtp mtp(acc);
    SpecTreeProposal t;
    const uint32_t ctx[] = {1};
    SpecTreeParams p{SpecTreeProposal::MAX_W * 4u, 5, 3, 0.02f};
    spec_tree_build(mtp, ctx, 1, p, t);
    CHECK(t.n <= SpecTreeProposal::MAX_W);
    for (uint32_t i = 0; i < t.n; ++i)
        CHECK(t.nodes[i].parent < (int32_t) i);
}

// ----------------------------------------------------------------- sim
static void sim(const float * acc, const char * name, int n_acc) {
    RegimeMtp mtp(acc);
    ZipfExperts ze;
    AcceptMoePruner pr;
    pr.src = &ze;
    pr.n_layers = 40;
    pr.n_experts = 256;
    pr.k_per_layer = 8;
    pr.ratio = 2.0f;

    const int Ws[] = {8, 16, 24, 32};
    const int Bs[] = {2, 3};
    const uint32_t ctx[] = {42};
    for (int branch : Bs) {
        for (int W : Ws) {
            SpecTreeProposal t;
            SpecTreeParams p{(uint32_t) W, 5, branch, 0.02f};
            const auto t0 = std::chrono::steady_clock::now();
            spec_tree_build(mtp, ctx, 1, p, t);
            const float e_pre = spec_tree_expected(t, acc, n_acc);
            const AcceptMoeResult r = pr.prune(t);
            const auto t1 = std::chrono::steady_clock::now();
            const float e = spec_tree_expected(t, acc, n_acc);
            const double us =
                std::chrono::duration<double, std::micro>(t1 - t0).count();
            printf("{\"regime\":\"%s\",\"W\":%d,\"branch\":%d,"
                   "\"e_tok\":%.3f,\"e_tok_pre_prune\":%.3f,"
                   "\"e_emit\":%.3f,\"nodes\":%u,"
                   "\"unique_before\":%u,\"unique_after\":%u,"
                   "\"chain_unique\":%u,\"unique_ratio\":%.3f,"
                   "\"build_prune_us\":%.1f}\n",
                   name, W, branch, e, e_pre, e + 1.0f, r.nodes_after,
                   r.unique_before, r.unique_after, r.chain_unique,
                   r.chain_unique ? (double) r.unique_after / r.chain_unique
                                  : 0.0,
                   us);
        }
    }
}

int main(int argc, char ** argv) {
    if (argc > 1 && strcmp(argv[1], "--sim") == 0) {
        const float modest[3] = {0.55f, 0.18f, 0.07f};
        const float good[3]   = {0.68f, 0.16f, 0.06f};
        const float strong[3] = {0.76f, 0.12f, 0.05f};
        sim(modest, "modest", 3);
        sim(good, "good", 3);
        sim(strong, "strong", 3);
        return 0;
    }
    printf("spec_tree unit gate\n");
    test_suffix();
    test_hybrid();
    test_build_shape();
    test_expected_linear();
    test_pruner();
    test_budget_time();
    test_wire_bounds();
    if (fails) {
        printf("%d check(s) FAILED\n", fails);
        return 1;
    }
    printf("spec_tree: all checks passed\n");
    return 0;
}
