// Per weight type: is the n-column mat-vec kernel (MUL_MAT, and MUL_MAT_ID for experts) column-exact against the
// one-column kernel on this Vulkan device? Random weights quantized on the host; every output compared bitwise.
// usage: vk-mmv-cols [split]   split: set the split VERIFY mode (ggml_vk_splice_q4_v1) while computing
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static int g_mode = 0;

static void fill(ggml_tensor * t, std::mt19937 & rng) {
    std::normal_distribution<float> d(0.0f, 0.05f);
    const int64_t k = t->ne[0], rows = ggml_nelements(t) / k;
    std::vector<float> f(k * rows);
    for (auto & v : f) v = d(rng);
    if (t->type == GGML_TYPE_F32) { ggml_backend_tensor_set(t, f.data(), 0, f.size() * 4); return; }
    std::vector<float> im(k, 1.0f);
    std::vector<uint8_t> q(ggml_nbytes(t));
    ggml_quantize_chunk(t->type, f.data(), q.data(), 0, rows, k, ggml_quantize_requires_imatrix(t->type) ? im.data() : nullptr);
    ggml_backend_tensor_set(t, q.data(), 0, q.size());
}

// mul_mat: [k, m] x [k, n] vs n x [k, 1]; mul_mat_id: experts [k, m, E] picked per token by ids [2, n].
static int check(ggml_backend_t be, ggml_type type, bool id, int64_t k, int64_t m, int n) {
    ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    const int64_t E = 8;
    ggml_tensor * w = id ? ggml_new_tensor_3d(ctx, type, k, m, E) : ggml_new_tensor_2d(ctx, type, k, m);
    ggml_tensor * x = id ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, 1, n) : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    ggml_tensor * ids = id ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, n) : nullptr;
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_tensor * all = id ? ggml_mul_mat_id(ctx, w, x, ids) : ggml_mul_mat(ctx, w, x);
    ggml_build_forward_expand(gf, all);
    std::vector<ggml_tensor *> one(n);
    for (int j = 0; j < n; ++j) {
        ggml_tensor * xj = id ? ggml_view_3d(ctx, x, k, 1, 1, x->nb[1], x->nb[2], j * x->nb[2]) : ggml_view_2d(ctx, x, k, 1, x->nb[1], j * x->nb[1]);
        ggml_tensor * ij = id ? ggml_view_2d(ctx, ids, 2, 1, ids->nb[1], j * ids->nb[1]) : nullptr;
        one[j] = id ? ggml_mul_mat_id(ctx, w, xj, ij) : ggml_mul_mat(ctx, w, xj);
        ggml_build_forward_expand(gf, one[j]);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf || !ggml_backend_supports_op(be, all)) { ggml_free(ctx); if (buf) ggml_backend_buffer_free(buf); return -1; }
    std::mt19937 rng(1234 + type);
    fill(w, rng);
    fill(x, rng);
    if (ids) {
        std::vector<int32_t> v(2 * n);
        for (int j = 0; j < n; ++j) { v[2 * j] = j % E; v[2 * j + 1] = (j * 3 + 1) % E; }  // shared and distinct experts
        ggml_backend_tensor_set(ids, v.data(), 0, v.size() * 4);
    }
    using setter = int (*)(int);
    auto set = (setter) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(ggml_backend_get_device(be)), "ggml_vk_splice_q4_v1");
    if (set) set(g_mode);
    ggml_backend_graph_compute(be, gf);
    if (set) set(0);
    const int64_t per = id ? m * 2 : m;
    std::vector<float> a(per * n), b(per);
    ggml_backend_tensor_get(all, a.data(), 0, a.size() * 4);
    int bad = 0;
    for (int j = 0; j < n; ++j) {
        ggml_backend_tensor_get(one[j], b.data(), 0, b.size() * 4);
        if (memcmp(a.data() + j * per, b.data(), per * 4)) ++bad;
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return bad;
}

int main(int argc, char ** argv) {
    g_mode = argc > 1 && !strcmp(argv[1], "split") ? 1 : 0;
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    if (!dev) dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) return 2;
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    std::printf("device %s, mode %d\n", ggml_backend_dev_description(dev), g_mode);
    const ggml_type types[] = { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1,
        GGML_TYPE_Q5_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ1_S,
        GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,
        GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL, GGML_TYPE_MXFP4 };
    for (ggml_type t : types) {
        std::printf("%-8s", ggml_type_name(t));
        for (int n = 2; n <= 4; ++n) {
            const int a = check(be, t, false, 8192, 260, n), b = check(be, t, true, 2048, 512, n);
            std::printf("  n=%d mm %s id %s", n, a < 0 ? "n/a" : a ? "INEXACT" : "exact", b < 0 ? "n/a" : b ? "INEXACT" : "exact");
        }
        std::printf("\n");
    }
    ggml_backend_free(be);
    return 0;
}
