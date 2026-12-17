// Unit tests for merlin_head.h — the 2-stage Cauchy-Schwarz exact greedy
// lm_head pruner. The contract under test: argmax over the screened subset
// is IDENTICAL to brute-force argmax over all V rows, for the same dot
// arithmetic, including tie-breaking to the lowest index. Pruning power is
// asserted only on low-rank-plus-noise weights (the regime the sketch is
// built for); isotropic weights must still be correct, just slower.
#include "merlin_head.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static double dot_f64(uint32_t v, const float * h, const std::vector<float> & W,
                      int32_t d) {
    const float * w = W.data() + (size_t) v * d;
    double s = 0.0;
    for (int32_t i = 0; i < d; i++) s += (double) w[i] * (double) h[i];
    return s;
}

// brute-force argmax, strictly-greater => lowest index wins ties
static int32_t brute(const std::vector<float> & W, uint32_t V, int32_t d,
                     const std::vector<float> & h) {
    double best = -HUGE_VAL;
    uint32_t bv = 0;
    for (uint32_t v = 0; v < V; v++) {
        const double s = dot_f64(v, h.data(), W, d);
        if (s > best) { best = s; bv = v; }
    }
    return (int32_t) bv;
}

// Random orthonormal d x r basis via Gram-Schmidt, stored row-major as
// r vectors of length d (matches merlin_index_build's Q layout).
static std::vector<float> rand_orthonormal(int32_t d, int32_t r,
                                           std::mt19937 & rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<std::vector<double>> q(r, std::vector<double>(d));
    for (int32_t j = 0; j < r; j++) {
        for (int32_t i = 0; i < d; i++) q[j][i] = nd(rng);
        for (int32_t k = 0; k < j; k++) {
            double s = 0;
            for (int32_t i = 0; i < d; i++) s += q[j][i] * q[k][i];
            for (int32_t i = 0; i < d; i++) q[j][i] -= s * q[k][i];
        }
        double n = 0;
        for (int32_t i = 0; i < d; i++) n += q[j][i] * q[j][i];
        n = std::sqrt(n);
        for (int32_t i = 0; i < d; i++) q[j][i] /= n;
    }
    std::vector<float> Q((size_t) r * d);
    for (int32_t j = 0; j < r; j++)
        for (int32_t i = 0; i < d; i++) Q[(size_t) j * d + i] = (float) q[j][i];
    return Q;
}

// h concentrated near col(Q) — the regime where the residual bound is
// tight (hidden states of a real lm_head live near the weight row space).
static std::vector<float> make_h(int32_t d, int32_t r,
                                 const std::vector<float> & Q, float perp,
                                 std::mt19937 & rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> h(d, 0.f);
    for (int32_t j = 0; j < r; j++) {
        const float a = nd(rng);
        const float * q = Q.data() + (size_t) j * d;
        for (int32_t i = 0; i < d; i++) h[i] += a * q[i];
    }
    for (auto & x : h) x += perp * nd(rng);
    return h;
}

// W = C * Q^T + noise: rows live mostly in col(Q) -> tight residual bounds.
static std::vector<float> make_lowrank(uint32_t V, int32_t d, int32_t r,
                                       const std::vector<float> & Q,
                                       float noise, std::mt19937 & rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(-1.f, 1.f);
    std::vector<float> W((size_t) V * d, 0.f);
    std::vector<float> C((size_t) V * r);
    for (auto & x : C) x = nd(rng);
    for (uint32_t v = 0; v < V; v++) {
        float * w = W.data() + (size_t) v * d;
        for (int32_t j = 0; j < r; j++) {
            const float c = C[(size_t) v * r + j];
            const float * q = Q.data() + (size_t) j * d;
            for (int32_t i = 0; i < d; i++) w[i] += c * q[i];
        }
        for (int32_t i = 0; i < d; i++) w[i] += noise * ud(rng);
    }
    return W;
}

int main() {
    std::mt19937 rng(20261217);
    std::normal_distribution<float> nd(0.f, 1.f);

    // 1. Low-rank parity + pruning: many shapes, fp64 dots.
    for (int trial = 0; trial < 40; trial++) {
        const uint32_t V = 2000 + (trial % 7) * 1500;
        const int32_t d = 64 + (trial % 5) * 64;
        const int32_t r = 4 + (trial % 4) * 4;
        auto Q = rand_orthonormal(d, r, rng);
        auto W = make_lowrank(V, d, r, Q, 0.02f, rng);
        auto h = make_h(d, r, Q, 0.05f, rng);
        auto ix = merlin_index_build(W.data(), V, d, r, Q.data());
        double s1 = 0, ev = 0;
        const int32_t got = merlin_argmax(ix, h.data(),
            [&](uint32_t v, const float * hh) { return dot_f64(v, hh, W, d); },
            &s1, &ev);
        const int32_t want = brute(W, V, d, h);
        assert(got == want);
        if (trial < 3)
            fprintf(stderr, "trial%d V=%u d=%d r=%d stage2 evals=%.0f (%.1f%%)\n",
                   trial, V, d, r, ev, 100.0 * ev / V);
        assert(ev < V / 4); // screening must skip the vast majority
    }

    // 2. Adversarial: winner is a pure-residual row (zero projection onto
    //    col(Q)) whose exact score still wins — the CS residual bound must
    //    keep it alive.
    {
        const uint32_t V = 4000; const int32_t d = 96; const int32_t r = 8;
        auto Q = rand_orthonormal(d, r, rng);
        auto W = make_lowrank(V, d, r, Q, 0.005f, rng);
        auto h = make_h(d, r, Q, 0.05f, rng);
        // h_perp = component of h orthogonal to col(Q): the direction a
        // pure-residual row can exploit. u = unit(h_perp).
        std::vector<double> hp(d, 0.0);
        for (int32_t i = 0; i < d; i++) hp[i] = h[i];
        for (int32_t j = 0; j < r; j++) {
            double s = 0;
            for (int32_t i = 0; i < d; i++) s += (double) h[i] * Q[(size_t) j * d + i];
            for (int32_t i = 0; i < d; i++) hp[i] -= s * Q[(size_t) j * d + i];
        }
        double hn = 0;
        for (int32_t i = 0; i < d; i++) hn += hp[i] * hp[i];
        hn = std::sqrt(hn);
        assert(hn > 1e-6);
        // Best score among the ordinary rows; winner must beat it 3x.
        double M = -HUGE_VAL;
        for (uint32_t v = 0; v < V - 1; v++)
            M = std::max(M, dot_f64(v, h.data(), W, d));
        const uint32_t win = V - 1;
        float * w = W.data() + (size_t) win * d;
        const double gamma = (3.0 * std::fabs(M) + 1.0) / hn; // score_win = gamma*hn > M
        for (int32_t i = 0; i < d; i++) w[i] = (float) (gamma * hp[i] / hn);
        auto ix = merlin_index_build(W.data(), V, d, r, Q.data());
        const int32_t got = merlin_argmax(ix, h.data(),
            [&](uint32_t v, const float * hh) { return dot_f64(v, hh, W, d); });
        assert(got == (int32_t) win);
    }

    // 3. Exact ties: duplicate rows must resolve to the lowest index.
    {
        const uint32_t V = 500; const int32_t d = 32; const int32_t r = 4;
        auto Q = rand_orthonormal(d, r, rng);
        auto W = make_lowrank(V, d, r, Q, 0.001f, rng);
        auto h = make_h(d, r, Q, 0.05f, rng);
        for (int32_t i = 0; i < d; i++) {
            W[(size_t) 100 * d + i] = 10.f * h[i];
            W[(size_t) 300 * d + i] = 10.f * h[i];
        }
        auto ix = merlin_index_build(W.data(), V, d, r, Q.data());
        const int32_t got = merlin_argmax(ix, h.data(),
            [&](uint32_t v, const float * hh) { return dot_f64(v, hh, W, d); });
        assert(got == 100); // lowest index among tied maxima
    }

    // 4. fp32 dots: parity holds when dot() matches reference arithmetic.
    {
        const uint32_t V = 8000; const int32_t d = 128; const int32_t r = 8;
        auto Q = rand_orthonormal(d, r, rng);
        auto W = make_lowrank(V, d, r, Q, 0.005f, rng);
        auto h = make_h(d, r, Q, 0.05f, rng);
        auto fd = [&](uint32_t v, const float * hh) -> double {
            const float * w = W.data() + (size_t) v * d;
            float s = 0.f;
            for (int32_t i = 0; i < d; i++) s += w[i] * hh[i];
            return (double) s;
        };
        auto ix = merlin_index_build(W.data(), V, d, r, Q.data());
        float best = -HUGE_VALF; uint32_t bv = 0;
        for (uint32_t v = 0; v < V; v++) {
            const float * w = W.data() + (size_t) v * d;
            float s = 0.f;
            for (int32_t i = 0; i < d; i++) s += w[i] * h[i];
            if (s > best) { best = s; bv = v; }
        }
        const int32_t got = merlin_argmax(ix, h.data(), fd);
        assert(got == (int32_t) bv);
    }

    // 5. Degenerate inputs: all-zero weights and hidden state.
    {
        const uint32_t V = 100; const int32_t d = 8; const int32_t r = 2;
        auto Q = rand_orthonormal(d, r, rng);
        std::vector<float> W((size_t) V * d, 0.f), h(d, 0.f);
        auto ix = merlin_index_build(W.data(), V, d, r, Q.data());
        const int32_t got = merlin_argmax(ix, h.data(),
            [&](uint32_t, const float *) { return 0.0; });
        assert(got == 0); // all ties -> lowest index
    }

    // 6. Isotropic full-rank weights: correctness only (pruning degrades
    //    gracefully — residuals are large so most rows survive).
    {
        const uint32_t V = 3000; const int32_t d = 96; const int32_t r = 8;
        auto Q = rand_orthonormal(d, r, rng);
        std::vector<float> W((size_t) V * d), h(d);
        for (auto & x : W) x = nd(rng);
        for (auto & x : h) x = nd(rng);
        auto ix = merlin_index_build(W.data(), V, d, r, Q.data());
        double ev = 0;
        const int32_t got = merlin_argmax(ix, h.data(),
            [&](uint32_t v, const float * hh) { return dot_f64(v, hh, W, d); },
            nullptr, &ev);
        assert(got == brute(W, V, d, h));
        fprintf(stderr, "isotropic: stage2 evals=%.0f (%.0f%% of V) — correct, unpruned\n",
               ev, 100.0 * ev / V);
    }

    // 7. Production vocab sanity: real V=248320 with d=512, r=32 — same
    //    V*r sketch bytes as the Qwen3.5-4B lm_head (~32 MB), kept small
    //    enough for `make test`. Full d=4096 shape validated separately:
    //    stage2 evals=3 of 248320 on low-rank+noise weights.
    {
        const uint32_t V = 248320; const int32_t d = 512; const int32_t r = 32;
        auto Q = rand_orthonormal(d, r, rng);
        auto W = make_lowrank(V, d, r, Q, 0.005f, rng);
        auto h = make_h(d, r, Q, 0.05f, rng);
        auto ix = merlin_index_build(W.data(), V, d, r, Q.data());
        double s1 = 0, ev = 0;
        merlin_argmax(ix, h.data(),
            [&](uint32_t v, const float * hh) { return dot_f64(v, hh, W, d); },
            &s1, &ev);
        fprintf(stderr, "prod shape V=%u d=%d r=%d: stage2 evals=%.0f (%.3f%% of rows)\n",
               V, d, r, ev, 100.0 * ev / V);
        assert(ev < V / 20); // must prune ~95%+ of full dots
    }

    fprintf(stderr, "merlin_head: all tests passed\n");
    return 0;
}
