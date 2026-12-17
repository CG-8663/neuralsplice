#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
constexpr int k = 2048, heads = 24, kv_heads = 8, d = 128, kv = 256, rel = 17;

std::vector<float> input(size_t n, uint32_t state) {
    std::vector<float> result(n);
    for (float & v : result) {
        state = state * 1664525u + 1013904223u;
        v = float(int32_t(state >> 16) - 32768) / 32768.0f;
    }
    return result;
}

struct graph {
    ggml_context * ctx = ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_backend_buffer_t buffer = nullptr;
    ggml_cgraph * g = ggml_new_graph(ctx);
    ggml_tensor * out = nullptr;
    ~graph() {
        if (buffer) ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
    bool alloc(ggml_backend_t backend, ggml_tensor * y) {
        out = y;
        ggml_build_forward_expand(g, out);
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        return buffer && ggml_backend_supports_op(backend, out);
    }
    std::vector<float> compute(ggml_backend_t backend) {
        if (ggml_backend_graph_compute(backend, g) != GGML_STATUS_SUCCESS) return {};
        std::vector<float> y(ggml_nelements(out));
        ggml_backend_tensor_get(out, y.data(), 0, y.size() * sizeof(float));
        return y;
    }
};

std::vector<float> ple(ggml_backend_t backend, int m, int first, int width, const std::vector<ggml_bf16_t> & w,
                       const std::vector<float> & x) {
    graph g;
    auto * a = ggml_new_tensor_2d(g.ctx, GGML_TYPE_BF16, k, m);
    auto * b = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, k, width);
    if (!g.alloc(backend, ggml_mul_mat(g.ctx, a, b))) return {};
    ggml_backend_tensor_set(a, w.data(), 0, ggml_nbytes(a));
    ggml_backend_tensor_set(b, x.data() + first*k, 0, ggml_nbytes(b));
    return g.compute(backend);
}

std::vector<float> attn(ggml_backend_t backend, bool indexed, int first, int width,
                        const std::vector<float> & queries, const std::vector<ggml_fp16_t> & keys,
                        const std::vector<ggml_fp16_t> & values, const std::vector<float> & bias_data) {
    graph g;
    auto * qs = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, d, heads, width);
    auto * ks = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F16, d, kv_heads, kv);
    auto * vs = ggml_dup_tensor(g.ctx, ks);
    auto * q = ggml_permute(g.ctx, qs, 0, 2, 1, 3);
    auto * key = ggml_permute(g.ctx, ks, 0, 2, 1, 3);
    auto * value = ggml_permute(g.ctx, vs, 0, 2, 1, 3);
    auto * mask = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F16, kv, width);
    auto * y = ggml_flash_attn_ext(g.ctx, q, key, value, mask, 1.0f/std::sqrt(float(d)), 0, 0);
    ggml_tensor * bias = nullptr, * indices = nullptr;
    if (indexed) {
        bias = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, rel, heads, width);
        indices = ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, kv, width);
        ggml_flash_attn_ext_set_bias(y, bias, indices);
    }
    if (!g.alloc(backend, y)) return {};
    ggml_backend_tensor_set(qs, queries.data() + first*d*heads, 0, ggml_nbytes(qs));
    ggml_backend_tensor_set(ks, keys.data(), 0, ggml_nbytes(ks));
    ggml_backend_tensor_set(vs, values.data(), 0, ggml_nbytes(vs));
    std::vector<ggml_fp16_t> mask_data(width*kv);
    std::vector<int32_t> index_data(width*kv);
    for (int j = 0; j < width; ++j) for (int i = 0; i < kv; ++i) {
        mask_data[j*kv+i] = ggml_fp32_to_fp16(i < 49+first+j ? 0.0f : -INFINITY);
        index_data[j*kv+i] = (i + 7*(first+j)) % rel;
    }
    ggml_backend_tensor_set(mask, mask_data.data(), 0, ggml_nbytes(mask));
    if (indexed) {
        ggml_backend_tensor_set(bias, bias_data.data() + first*rel*heads, 0, ggml_nbytes(bias));
        ggml_backend_tensor_set(indices, index_data.data(), 0, ggml_nbytes(indices));
    }
    return g.compute(backend);
}

std::vector<float> relative(ggml_backend_t backend, int first, int width,
                            const std::vector<float> & w, const std::vector<float> & x) {
    graph g;
    auto * a = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 16, 1025);
    auto * b = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, 16, heads, width);
    if (!g.alloc(backend, ggml_mul_mat(g.ctx, a, b))) return {};
    ggml_backend_tensor_set(a, w.data(), 0, ggml_nbytes(a));
    ggml_backend_tensor_set(b, x.data() + first * 16 * heads, 0, ggml_nbytes(b));
    return g.compute(backend);
}

std::vector<float> imrope(ggml_backend_t backend, int first, int width,
                          const std::vector<float> & w, const std::vector<float> & x) {
    graph g;
    auto * weights = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, 256);
    auto * a = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, 256, 16, width);
    auto * pos = ggml_new_tensor_1d(g.ctx, GGML_TYPE_I32, 4 * width);
    const auto * source = x.data() + first * 256 * 16;
    int sections[4] = {11, 11, 10, 0};
    auto * scaled = ggml_mul(g.ctx, ggml_rms_norm(g.ctx, a, 1.0e-6f), weights);
    auto * y = ggml_rope_multi(g.ctx, scaled, pos, nullptr, 64, sections, GGML_ROPE_TYPE_IMROPE,
                               0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    if (!g.alloc(backend, y)) return {};
    std::vector<int32_t> positions(4 * width);
    for (int i = 0; i < 4 * width; ++i) positions[i] = 48 + first + i % width;
    ggml_backend_tensor_set(a, source, 0, ggml_nbytes(a));
    ggml_backend_tensor_set(weights, w.data(), 0, ggml_nbytes(weights));
    ggml_backend_tensor_set(pos, positions.data(), 0, ggml_nbytes(pos));
    return g.compute(backend);
}

template<typename Run>
int compare(const char * op, int m, Run run) {
    std::vector<float> serial;
    for (int row = 0; row < 4; ++row) {
        const auto one = run(row, 1);
        if (one.size() != size_t(m)) return -1;
        serial.insert(serial.end(), one.begin(), one.end());
    }
    int failures = 0;
    for (int width = 2; width <= 4; ++width) {
        const auto wide = run(0, width);
        if (wide.size() != size_t(m*width)) return -1;
        int diff = 0;
        for (size_t i = 0; i < wide.size(); ++i) {
            if (!std::isfinite(serial[i]) || !std::isfinite(wide[i])) return -1;
            diff += std::memcmp(&serial[i], &wide[i], sizeof(float)) != 0;
        }
        std::printf("ROW_PROBE op=%s m=%d width=%d diff=%d/%zu\n", op, m, width, diff, wide.size());
        failures += diff != 0;
    }
    return failures;
}
}

int main() {
    if (ggml_backend_cuda_get_device_count() != 1) return 2;
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) return 2;
    int failures = 0;
    const auto x = input(k*4, 42);
    for (int m : {2048, 8192}) {
        const auto tmp = input(k*m, 183);
        std::vector<ggml_bf16_t> weights(k*m);
        ggml_fp32_to_bf16_row(tmp.data(), weights.data(), tmp.size());
        const int rc = compare("PLE_BF16", m, [&](int first, int width) { return ple(backend, m, first, width, weights, x); });
        if (rc < 0) return 2;
        failures += rc;
    }
    const auto q = input(d*heads*4, 31), b = input(rel*heads*4, 99);
    const auto kf = input(d*kv_heads*kv, 312), vf = input(d*kv_heads*kv, 271);
    std::vector<ggml_fp16_t> keys(kf.size()), values(vf.size());
    ggml_fp32_to_fp16_row(kf.data(), keys.data(), keys.size());
    ggml_fp32_to_fp16_row(vf.data(), values.data(), values.size());
    for (bool indexed : {false, true}) {
        const int rc = compare(indexed ? "INDEXED_FA" : "PLAIN_FA", d*heads, [&](int first, int width) {
            return attn(backend, indexed, first, width, q, keys, values, b);
        });
        if (rc < 0) return 2;
        failures += rc;
    }
    const auto rw = input(16*1025, 273), rx = input(16*heads*4, 23);
    const auto iw = input(256, 8), ix = input(256*16*4, 49);
    const int rel_err = compare("INKLING_RELATIVE_F32", 1025*heads, [&](int first, int width) {
        return relative(backend, first, width, rw, rx);
    });
    const int rope_err = compare("QWEN_IMROPE_256", 256*16, [&](int first, int width) {
        return imrope(backend, first, width, iw, ix);
    });
    ggml_backend_free(backend);
    if (rel_err < 0 || rope_err < 0) return 2;
    return failures + rel_err + rope_err != 0;
}
