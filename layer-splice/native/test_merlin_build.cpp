// Unit tests for merlin_build.h — the randomized-SVD sketch basis and
// index serialization that feed merlin_head.h. The contract: the sketched
// basis must be orthonormal and capture the dominant row space closely
// enough that the runtime pruner still returns the exact argmax, and a
// written index must round-trip byte-for-byte.
#include "merlin_build.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static auto serial_for = [](int64_t n, auto && fn) {
    for (int64_t i = 0; i < n; i++) fn(i);
};

static double dot_f64(uint32_t v, const float * h, const std::vector<float> & W,
                      int32_t d) {
    const float * w = W.data() + (size_t) v * d;
    double s = 0.0;
    for (int32_t i = 0; i < d; i++) s += (double) w[i] * (double) h[i];
    return s;
}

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

// True row space: r_true orthonormal directions in R^d.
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

// W = C * Q_true^T + small noise, rows mostly inside col(Q_true).
static std::vector<float> make_lowrank(uint32_t V, int32_t d, int32_t r_true,
                                       const std::vector<float> & Qt,
                                       float noise, std::mt19937 & rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(-1.f, 1.f);
    std::vector<float> W((size_t) V * d, 0.f);
    std::vector<float> C((size_t) V * r_true);
    for (auto & x : C) x = nd(rng);
    for (uint32_t v = 0; v < V; v++) {
        float * w = W.data() + (size_t) v * d;
        for (int32_t j = 0; j < r_true; j++) {
            const float c = C[(size_t) v * r_true + j];
            const float * q = Qt.data() + (size_t) j * d;
            for (int32_t i = 0; i < d; i++) w[i] += c * q[i];
        }
        for (int32_t i = 0; i < d; i++) w[i] += noise * ud(rng);
    }
    return W;
}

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

int main() {
    std::mt19937 rng(20261218);

    // 1. Basis quality: sketched_basis on low-rank+noise W must return an
    //    orthonormal r x d basis whose span captures the true row space —
    //    measured by how well the index prunes while staying exact.
    for (int trial = 0; trial < 12; trial++) {
        const uint32_t V = 1500 + (trial % 5) * 1000;
        const int32_t d = 64 + (trial % 4) * 32;
        const int32_t r_true = 4 + (trial % 3) * 2;
        const int32_t r = r_true + 4;
        auto Qt = rand_orthonormal(d, r_true, rng);
        auto W = make_lowrank(V, d, r_true, Qt, 0.01f, rng);
        auto row_at = [&](uint32_t v) { return W.data() + (size_t) v * d; };
        auto Qd = merlin_build::sketched_basis(row_at, V, d, r, 8, 1234 + trial, serial_for);
        assert((int64_t) Qd.size() == (int64_t) r * d);

        // Orthonormality: |<q_j, q_k>| ~ delta_jk.
        double max_off = 0.0, min_diag = HUGE_VAL;
        for (int32_t j = 0; j < r; j++) {
            for (int32_t k = 0; k < r; k++) {
                double s = 0;
                for (int32_t i = 0; i < d; i++)
                    s += Qd[(size_t) j * d + i] * Qd[(size_t) k * d + i];
                if (j == k) min_diag = std::min(min_diag, std::fabs(s - 1.0));
                else max_off = std::max(max_off, std::fabs(s));
            }
        }
        assert(min_diag < 1e-6 && max_off < 1e-6);

        // Exact reference basis: true row space padded to r orthonormal
        // vectors. The sketched basis should prune nearly as well.
        std::vector<float> Qx = Qt;
        {
            std::normal_distribution<float> nd(0.f, 1.f);
            std::vector<std::vector<double>> q(r, std::vector<double>(d));
            for (int32_t j = 0; j < r_true; j++)
                for (int32_t i = 0; i < d; i++) q[j][i] = Qt[(size_t) j * d + i];
            for (int32_t j = r_true; j < r; j++) {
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
            Qx.assign((size_t) r * d, 0.f);
            for (int32_t j = 0; j < r; j++)
                for (int32_t i = 0; i < d; i++) Qx[(size_t) j * d + i] = (float) q[j][i];
        }

        std::vector<float> Qf(Qd.begin(), Qd.end());
        auto h = make_h(d, r_true, Qt, 0.05f, rng);
        auto fdot = [&](uint32_t v, const float * hh) { return dot_f64(v, hh, W, d); };
        auto ix = merlin_index_build(W.data(), V, d, r, Qf.data());
        auto ix_exact = merlin_index_build(W.data(), V, d, r, Qx.data());
        double ev = 0, ev_exact = 0;
        const int32_t got = merlin_argmax(ix, h.data(), fdot, nullptr, &ev);
        merlin_argmax(ix_exact, h.data(), fdot, nullptr, &ev_exact);
        assert(got == brute(W, V, d, h));
        if (trial < 3)
            fprintf(stderr, "build trial%d V=%u d=%d r=%d evals=%.0f exact=%.0f\n",
                   trial, V, d, r, ev, ev_exact);
        // Sketch basis must prune within ~1.5x of the exact basis (+8 rows
        // of slack for bucket granularity).
        assert(ev <= ev_exact * 1.5 + 8.0);
    }

    // 2. Index round-trip: write + read preserves every field and the
    //    pruner still returns the exact argmax from the loaded index.
    {
        const uint32_t V = 3000; const int32_t d = 96; const int32_t r = 8;
        auto Qt = rand_orthonormal(d, 6, rng);
        auto W = make_lowrank(V, d, 6, Qt, 0.01f, rng);
        auto row_at = [&](uint32_t v) { return W.data() + (size_t) v * d; };
        auto Qd = merlin_build::sketched_basis(row_at, V, d, r, 8, 77, serial_for);
        std::vector<float> Qf(Qd.begin(), Qd.end());
        auto ix = merlin_index_build(W.data(), V, d, r, Qf.data());
        const char * path = "/tmp/merlin_build_test.idx";
        merlin_build::write_index(path, ix);
        auto ix2 = merlin_build::read_index(path);
        assert(ix2.d == ix.d && ix2.r == ix.r && ix2.V == ix.V);
        assert(ix2.q == ix.q && ix2.proj == ix.proj);
        for (uint32_t v = 0; v < V; v++)
            assert(std::fabs(ix2.res_norm[v] - ix.res_norm[v]) < 1e-6);
        auto h = make_h(d, 6, Qt, 0.05f, rng);
        const int32_t got = merlin_argmax(ix2, h.data(),
            [&](uint32_t v, const float * hh) { return dot_f64(v, hh, W, d); });
        assert(got == brute(W, V, d, h));
    }

    // 3. read_index rejects garbage.
    {
        FILE * f = std::fopen("/tmp/merlin_build_bad.idx", "wb");
        std::fputs("NOTMERLIN", f);
        std::fclose(f);
        bool threw = false;
        try { (void) merlin_build::read_index("/tmp/merlin_build_bad.idx"); }
        catch (const std::exception &) { threw = true; }
        assert(threw);
    }

    fprintf(stderr, "merlin_build: all tests passed\n");
    return 0;
}
