// merlin_build: offline builder for the Merlin lm_head sketch index.
//
//   merlin_build --gguf model.gguf [--tensor output.weight]
//                [--rank 32] [--oversample 16] [--seed 1]
//                [--out index.merlin] [--verify 8] [--threads 8]
//
// Reads the lm_head tensor straight out of the GGUF (any ggml quant type,
// dequantized per-row through ggml's to_float), estimates the top-r
// right-singular subspace with randomized SVD, emits the sketch index
// (Q + per-row projections + residual norms, ~32 MB at r=32), and
// optionally spot-checks exact argmax parity against fp32 brute force.
//
// The emitted index feeds merlin_head.h at runtime; the ggml/CUDA op that
// consumes it plugs the engine's own quantized dot as fdot() so stage-2
// survivors reproduce reference arithmetic bit-for-bit.
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "gguf.h"
#include "ggml.h"
#include "merlin_build.h"

namespace {

struct TensorView {
    const uint8_t * data = nullptr; // mmap'd tensor bytes
    size_t   size = 0;
    int64_t  ne[GGML_MAX_DIMS] = {};
    int      n_dims = 0;
    int      type = -1;
    size_t   row_bytes = 0;
    int64_t  d = 0;   // elements per row (ne[0])
    uint32_t V = 0;   // rows (ne[1])
};

TensorView open_tensor(const char * path, const char * name) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) throw std::runtime_error(std::string("open ") + path);
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); throw std::runtime_error("stat failed"); }
    void * map = mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { close(fd); throw std::runtime_error("mmap failed"); }
    close(fd);

    gguf_init_params params = { /*no_alloc*/ false, /*ctx*/ nullptr };
    gguf_context * ctx = gguf_init_from_file(path, params);
    if (!ctx) throw std::runtime_error("gguf_init_from_file failed");
    int64_t tid = name ? gguf_find_tensor(ctx, name) : -1;
    if (tid < 0 && !name) {
        // Auto-pick: prefer known lm_head/embedding names; never silently
        // grab an arbitrary huge 2-D tensor (e.g. per-layer embeddings).
        static const char * prefer[] = {
            "output.weight", "lm_head.weight", "token_embd.weight", "embd.weight",
        };
        for (const char * cand : prefer) {
            tid = gguf_find_tensor(ctx, cand);
            if (tid >= 0) break;
        }
        if (tid < 0) {
            std::string list;
            for (int64_t i = 0; i < gguf_get_n_tensors(ctx) && list.size() < 400; i++) {
                const int64_t * ne = gguf_get_tensor_ne(ctx, i);
                int nd = 0;
                while (nd < GGML_MAX_DIMS && ne[nd] > 1) nd++;
                if (nd == 2) {
                    char buf[160];
                    std::snprintf(buf, sizeof buf, "%s ", gguf_get_tensor_name(ctx, i));
                    list += buf;
                }
            }
            gguf_free(ctx); munmap(map, (size_t) st.st_size);
            throw std::runtime_error("no lm_head tensor found; 2-D candidates: " + list +
                                     "(pass --tensor NAME)");
        }
        std::fprintf(stderr, "merlin_build: auto tensor %s\n", gguf_get_tensor_name(ctx, tid));
    }
    if (tid < 0) { gguf_free(ctx); munmap(map, (size_t) st.st_size); throw std::runtime_error("tensor not found"); }
    TensorView tv;
    tv.data = (const uint8_t *) map + gguf_get_data_offset(ctx) + gguf_get_tensor_offset(ctx, tid);
    tv.size = gguf_get_tensor_size(ctx, tid);
    const int64_t * ne = gguf_get_tensor_ne(ctx, tid);
    for (int i = 0; i < GGML_MAX_DIMS; i++) tv.ne[i] = ne[i];
    tv.n_dims = 0;
    while (tv.n_dims < GGML_MAX_DIMS && ne[tv.n_dims] > 1) tv.n_dims++;
    if (tv.n_dims != 2) {
        gguf_free(ctx); munmap(map, (size_t) st.st_size);
        throw std::runtime_error("tensor is not 2-D");
    }
    tv.d = ne[0];
    tv.V = (uint32_t) ne[1];
    tv.type = (int) gguf_get_tensor_type(ctx, tid);
    tv.row_bytes = tv.size / tv.V;
    gguf_free(ctx);
    if (tv.size % tv.V != 0) throw std::runtime_error("row stride not uniform");
    const ggml_type_traits * tr = ggml_get_type_traits((enum ggml_type) tv.type);
    if (!tr || !tr->to_float) throw std::runtime_error("type has no to_float");
    if (tv.d % tr->blck_size != 0)
        throw std::runtime_error("ne[0] not a multiple of the quant block size");
    return tv;
}

// Per-thread dequant scratch: row_at is called from parallel chunks; each
// call returns a thread_local buffer valid until the next call on that
// thread.
struct RowSource {
    TensorView tv;
    const ggml_type_traits * tr;
    std::vector<float> row_buf; // unused; thread_local below

    const float * operator()(uint32_t v) {
        thread_local std::vector<float> buf;
        if ((int64_t) buf.size() != tv.d) buf.resize(tv.d);
        tr->to_float(tv.data + (size_t) v * tv.row_bytes, buf.data(), tv.d);
        return buf.data();
    }
};

double fp32_dot(const float * a, const float * b, int64_t n) {
    // Reference arithmetic for the offline tool: fp64 accumulate of fp32
    // products (close enough to validate the bound logic; the 0-ULP claim
    // belongs to the runtime ggml op, not this builder).
    double s = 0.0;
    for (int64_t i = 0; i < n; i++) s += (double) a[i] * (double) b[i];
    return s;
}

} // namespace

int main(int argc, char ** argv) {
    const char * gguf_path = nullptr, * tensor = nullptr, * out = nullptr;
    int rank = 32, oversample = 16, verify = 0, threads = 8;
    uint64_t seed = 1;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char * {
            if (++i >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[i];
        };
        if (a == "--gguf") gguf_path = next();
        else if (a == "--tensor") tensor = next();
        else if (a == "--rank") rank = std::atoi(next());
        else if (a == "--oversample") oversample = std::atoi(next());
        else if (a == "--seed") seed = std::strtoull(next(), nullptr, 10);
        else if (a == "--out") out = next();
        else if (a == "--verify") verify = std::atoi(next());
        else if (a == "--threads") threads = std::atoi(next());
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (!gguf_path || !out) {
        std::fprintf(stderr, "usage: merlin_build --gguf PATH [--tensor NAME] --out FILE "
                     "[--rank 32] [--oversample 16] [--seed 1] [--verify N] [--threads T]\n");
        return 2;
    }
    if (threads < 1) threads = 1;

    auto t0 = std::chrono::steady_clock::now();
    TensorView tv = open_tensor(gguf_path, tensor);
    std::fprintf(stderr, "merlin_build: tensor %s V=%u d=%lld type=%d row_bytes=%zu\n",
                 tensor ? tensor : "(auto)", tv.V, (long long) tv.d, tv.type, tv.row_bytes);

    RowSource src{tv, ggml_get_type_traits((enum ggml_type) tv.type), {}};
    auto row_at = [&](uint32_t v) { return src(v); };

    auto pfor = [&](int64_t n, auto && fn) {
        if (threads <= 1) { for (int64_t i = 0; i < n; i++) fn(i); return; }
        std::atomic<int64_t> next{0};
        std::vector<std::thread> pool;
        for (int t = 0; t < threads; t++) {
            pool.emplace_back([&]() {
                for (;;) {
                    int64_t i = next.fetch_add(1);
                    if (i >= n) break;
                    fn(i);
                }
            });
        }
        for (auto & th : pool) th.join();
    };

    // 1. Sketch basis Q (r x d, fp64).
    std::vector<double> Qd = merlin_build::sketched_basis(
        row_at, tv.V, tv.d, rank, oversample, seed, pfor);
    std::vector<float> Qf(Qd.begin(), Qd.end());
    Qd.clear(); Qd.shrink_to_fit();

    // 2. Index: proj + res_norm (one pass over W).
    MerlinHead ix = merlin_index_build(tv.V, (int32_t) tv.d, rank, row_at, Qf.data());

    auto t1 = std::chrono::steady_clock::now();
    std::fprintf(stderr, "merlin_build: basis+index %.1fs\n",
                 std::chrono::duration<double>(t1 - t0).count());

    // 3. Optional parity spot-check vs fp32 brute force.
    if (verify > 0) {
        std::mt19937_64 rng(seed ^ 0x9e3779b97f4a7c15ULL);
        std::normal_distribution<float> gauss(0.0f, 1.0f);
        int bad = 0;
        double eval_sum = 0.0;
        for (int t = 0; t < verify; t++) {
            std::vector<float> h(tv.d);
            for (auto & x : h) x = gauss(rng);
            // Brute force argmax.
            double best = -HUGE_VAL;
            uint32_t best_v = 0;
            for (uint32_t v = 0; v < tv.V; v++) {
                const float * w = row_at(v);
                double s = fp32_dot(w, h.data(), tv.d);
                if (s > best || (s == best && v < best_v)) { best = s; best_v = v; }
            }
            double s1 = 0, ev = 0;
            auto fdot = [&](uint32_t v, const float * hh) {
                return fp32_dot(row_at(v), hh, tv.d);
            };
            int32_t mv = merlin_argmax(ix, h.data(), fdot, &s1, &ev);
            eval_sum += ev;
            if ((uint32_t) mv != best_v) {
                bad++;
                std::fprintf(stderr, "merlin_build: verify %d MISMATCH merlin=%d brute=%u\n",
                             t, mv, best_v);
            }
        }
        std::fprintf(stderr, "merlin_build: verify %d/%d exact, mean evals %.1f\n",
                     verify - bad, verify, eval_sum / verify);
        if (bad) return 1;
    }

    merlin_build::write_index(out, ix);
    auto t2 = std::chrono::steady_clock::now();
    std::fprintf(stderr, "merlin_build: wrote %s (%.1fs total)\n", out,
                 std::chrono::duration<double>(t2 - t0).count());
    return 0;
}
