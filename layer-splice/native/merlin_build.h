// Merlin sketch-index builder: randomized SVD basis + index serialize.
//
// merlin_head.h consumes (Q, proj, res_norm); this header produces Q from
// any row provider. The basis is the top-r right-singular subspace of W
// estimated by randomized SVD:
//   Z = W^T G        (d x p,  G ~ N(0,1) V x p)
//   Q_p = qr(Z)      (d x p orthonormal, modified Gram-Schmidt x2)
//   B = W Q_p        (V x p)
//   S = B^T B        (p x p); top-r eigenvectors U_r (last r of ascending)
//   Q  = Q_p U_r      (r x d row-major, matching merlin_head's q layout)
//
// All accumulation is fp64; emitted arrays are fp32 (the runtime bound's
// slack term already covers fp32-class error).
//
// parallel_for contract: parallel_for(n, fn) invokes fn(i) for i in
// [0, n), possibly concurrently — fn must be thread-safe for distinct i.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "merlin_head.h"

namespace merlin_build {

inline void basis_qr(std::vector<double> & A, int64_t rows, int64_t cols) {
    // In-place modified Gram-Schmidt, twice for stability. A is rows x cols
    // row-major; on return columns are orthonormal.
    for (int pass = 0; pass < 2; pass++) {
        for (int64_t j = 0; j < cols; j++) {
            for (int64_t k = 0; k < j; k++) {
                double s = 0.0;
                for (int64_t i = 0; i < rows; i++) s += A[(size_t) i * cols + j] * A[(size_t) i * cols + k];
                for (int64_t i = 0; i < rows; i++) A[(size_t) i * cols + j] -= s * A[(size_t) i * cols + k];
            }
            double n = 0.0;
            for (int64_t i = 0; i < rows; i++) { double x = A[(size_t) i * cols + j]; n += x * x; }
            n = std::sqrt(n);
            if (n == 0.0) throw std::runtime_error("merlin basis: degenerate sketch column");
            for (int64_t i = 0; i < rows; i++) A[(size_t) i * cols + j] /= n;
        }
    }
}

// Jacobi eigendecomposition of a small symmetric n x n matrix (row-major).
// eval[i] pairs with evec column i (evec[k*n + i]); pairs are UNSORTED —
// callers rank them explicitly.
inline void jacobi_eigh(std::vector<double> & A, int64_t n,
                        std::vector<double> & eval, std::vector<double> & evec) {
    evec.assign((size_t) n * n, 0.0);
    for (int64_t i = 0; i < n; i++) evec[(size_t) i * n + i] = 1.0;
    for (int sweep = 0; sweep < 100; sweep++) {
        double off = 0.0;
        for (int64_t p = 0; p < n; p++)
            for (int64_t q = p + 1; q < n; q++) off += A[(size_t) p * n + q] * A[(size_t) p * n + q];
        if (off < 1e-24) break;
        for (int64_t p = 0; p < n; p++) {
            for (int64_t q = p + 1; q < n; q++) {
                const double apq = A[(size_t) p * n + q];
                if (std::fabs(apq) < 1e-18) continue;
                const double app = A[(size_t) p * n + p], aqq = A[(size_t) q * n + q];
                const double theta = (aqq - app) / (2.0 * apq);
                const double t = (theta >= 0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
                for (int64_t k = 0; k < n; k++) {
                    const double akp = A[(size_t) k * n + p], akq = A[(size_t) k * n + q];
                    A[(size_t) k * n + p] = c * akp - s * akq;
                    A[(size_t) k * n + q] = s * akp + c * akq;
                }
                for (int64_t k = 0; k < n; k++) {
                    const double apk = A[(size_t) p * n + k], aqk = A[(size_t) q * n + k];
                    A[(size_t) p * n + k] = c * apk - s * aqk;
                    A[(size_t) q * n + k] = s * apk + c * aqk;
                }
                for (int64_t k = 0; k < n; k++) {
                    const double vkp = evec[(size_t) k * n + p], vkq = evec[(size_t) k * n + q];
                    evec[(size_t) k * n + p] = c * vkp - s * vkq;
                    evec[(size_t) k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    eval.resize(n);
    for (int64_t i = 0; i < n; i++) eval[i] = A[(size_t) i * n + i];
}

// Randomized SVD basis. row_at(v) -> d contiguous float values.
// Returns Q as r x d row-major fp64 (q_j = row j = the j-th basis vector,
// matching merlin_head.h's "q_j = Q + j*d" column access).
template <typename RowAt, typename ParFor>
inline std::vector<double> sketched_basis(RowAt && row_at, uint32_t V, int64_t d,
                                          int32_t r, int32_t oversample,
                                          uint64_t seed, ParFor && parallel_for) {
    const int64_t p = r + oversample;
    if (p > d) throw std::runtime_error("merlin basis: oversample exceeds d");
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> gauss(0.0, 1.0);

    // G is V x p — ~47 MB at V=248320, p=48. Resident.
    std::vector<float> G((size_t) V * p);
    for (auto & x : G) x = (float) gauss(rng);

    // Row chunks: each chunk accumulates private partials, then reduce.
    constexpr uint32_t CHUNKS = 16;
    const uint32_t per = (V + CHUNKS - 1) / CHUNKS;
    std::vector<std::pair<uint32_t, uint32_t>> ranges;
    for (uint32_t c = 0; c < CHUNKS; c++) {
        const uint32_t a = c * per, b = std::min(V, a + per);
        if (a < b) ranges.push_back({a, b});
    }

    // Z = W^T G, d x p row-major. Z[i][j] += w_v[i] * G[v][j].
    std::vector<std::vector<double>> zparts(ranges.size(),
        std::vector<double>((size_t) d * p, 0.0));
    parallel_for(ranges.size(), [&](int64_t i) {
        auto & Zp = zparts[i];
        const uint32_t a = ranges[i].first, b = ranges[i].second;
        for (uint32_t v = a; v < b; v++) {
            const float * w = row_at(v);
            const float * g = G.data() + (size_t) v * p;
            for (int64_t k = 0; k < d; k++) {
                const double wk = (double) w[k];
                double * zrow = Zp.data() + (size_t) k * p;
                for (int64_t j = 0; j < p; j++) zrow[j] += wk * (double) g[j];
            }
        }
    });
    std::vector<double> Z((size_t) d * p, 0.0);
    for (auto & part : zparts)
        for (size_t i = 0; i < Z.size(); i++) Z[i] += part[i];
    zparts.clear(); zparts.shrink_to_fit();

    basis_qr(Z, d, p); // Z is now Q_p (d x p, column-orthonormal)

    // B = W Q_p, V x p row-major. B[v][j] = <w_v, Q_p[:,j]>.
    std::vector<std::vector<float>> bparts(ranges.size());
    parallel_for(ranges.size(), [&](int64_t i) {
        const uint32_t a = ranges[i].first, b = ranges[i].second;
        auto & Bp = bparts[i];
        Bp.assign((size_t) (b - a) * p, 0.0f);
        for (uint32_t v = a; v < b; v++) {
            const float * w = row_at(v);
            float * brow = Bp.data() + (size_t) (v - a) * p;
            for (int64_t j = 0; j < p; j++) {
                double s = 0.0;
                for (int64_t k = 0; k < d; k++) s += (double) w[k] * Z[(size_t) k * p + j];
                brow[j] = (float) s;
            }
        }
    });
    std::vector<float> B((size_t) V * p);
    for (size_t i = 0; i < ranges.size(); i++)
        std::memcpy(B.data() + (size_t) ranges[i].first * p, bparts[i].data(),
                    bparts[i].size() * sizeof(float));
    bparts.clear(); bparts.shrink_to_fit();

    // S = B^T B (p x p), fp64.
    std::vector<double> S((size_t) p * p, 0.0);
    for (uint32_t v = 0; v < V; v++) {
        const float * brow = B.data() + (size_t) v * p;
        for (int64_t j = 0; j < p; j++) {
            const double bj = brow[j];
            for (int64_t k = j; k < p; k++) S[(size_t) j * p + k] += bj * (double) brow[k];
        }
    }
    for (int64_t j = 0; j < p; j++)
        for (int64_t k = 0; k < j; k++) S[(size_t) j * p + k] = S[(size_t) k * p + j];

    std::vector<double> eval, evec;
    jacobi_eigh(S, p, eval, evec);

    // Jacobi leaves eigenpairs unordered: sort descending by eigenvalue and
    // take the top r. evec column j = evec[m*p + j].
    std::vector<int64_t> ord(p);
    for (int64_t i = 0; i < p; i++) ord[i] = i;
    std::sort(ord.begin(), ord.end(),
              [&](int64_t a, int64_t b) { return eval[a] > eval[b]; });

    // Q_r = Q_p * U_r: Q[j*d + k] = sum_m Z[k*p + m] * evec[m*p + ord[j]].
    // Store r x d row-major (q_j = row j = j-th basis vector).
    std::vector<double> Q((size_t) r * d, 0.0);
    for (int64_t j = 0; j < r; j++) {
        const int64_t src = ord[j];
        for (int64_t k = 0; k < d; k++) {
            double s = 0.0;
            for (int64_t m = 0; m < p; m++) s += Z[(size_t) k * p + m] * evec[(size_t) m * p + src];
            Q[(size_t) j * d + k] = s;
        }
    }
    return Q;
}

// Serialize a built index: magic, version, d, r, V, then q (d*r f32 in
// merlin_head layout), proj (V*r f32), res_norm (V f32).
inline void write_index(const char * path, const MerlinHead & ix) {
    FILE * f = std::fopen(path, "wb");
    if (!f) throw std::runtime_error(std::string("cannot write ") + path);
    const char magic[8] = {'M', 'E', 'R', 'L', 'I', 'N', '1', '\0'};
    const uint32_t ver = 1;
    std::fwrite(magic, 1, 8, f);
    std::fwrite(&ver, 4, 1, f);
    std::fwrite(&ix.d, 4, 1, f);
    std::fwrite(&ix.r, 4, 1, f);
    std::fwrite(&ix.V, 4, 1, f);
    std::vector<float> qf(ix.q.begin(), ix.q.end());
    std::vector<float> rf(ix.res_norm.begin(), ix.res_norm.end());
    std::fwrite(qf.data(), 4, qf.size(), f);
    std::fwrite(ix.proj.data(), 4, ix.proj.size(), f);
    std::fwrite(rf.data(), 4, rf.size(), f);
    if (std::fclose(f) != 0) throw std::runtime_error("index write failed");
}

inline MerlinHead read_index(const char * path) {
    FILE * f = std::fopen(path, "rb");
    if (!f) throw std::runtime_error(std::string("cannot read ") + path);
    char magic[8];
    uint32_t ver, d, r, V;
    if (std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "MERLIN1", 7) != 0)
        throw std::runtime_error("bad merlin index magic");
    if (std::fread(&ver, 4, 1, f) != 1 || ver != 1) throw std::runtime_error("bad index version");
    if (std::fread(&d, 4, 1, f) != 1 || std::fread(&r, 4, 1, f) != 1 || std::fread(&V, 4, 1, f) != 1)
        throw std::runtime_error("truncated index header");
    MerlinHead ix;
    ix.d = (int32_t) d; ix.r = (int32_t) r; ix.V = V;
    ix.q.resize((size_t) d * r);
    ix.proj.resize((size_t) V * r);
    ix.res_norm.resize(V);
    std::vector<float> rf(V);
    if (std::fread(ix.q.data(), 4, ix.q.size(), f) != ix.q.size() ||
        std::fread(ix.proj.data(), 4, ix.proj.size(), f) != ix.proj.size() ||
        std::fread(rf.data(), 4, V, f) != V)
        throw std::runtime_error("truncated index body");
    for (uint32_t v = 0; v < V; v++) ix.res_norm[v] = rf[v];
    ix.ub.resize(V); ix.rows.resize(V); ix.start.assign(4097, 0);
    std::fclose(f);
    return ix;
}

} // namespace merlin_build
