#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
constexpr int k = 2048, m = 128, experts = 8, routed = 2, max_rows = 4;
using Output = std::array<float, m * routed * max_rows>;

bool run(ggml_backend_t backend, ggml_type type, const std::vector<uint8_t> & weights,
         const float * x, const int32_t * ids, int channels, int rows, Output & out) {
    ggml_context * ctx = ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_tensor * a = ggml_new_tensor_3d(ctx, type, k, m, experts);
    ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, channels, rows);
    ggml_tensor * route = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, routed, rows);
    ggml_tensor * y = ggml_mul_mat_id(ctx, a, b, route);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    bool ok = buffer && ggml_backend_supports_op(backend, y);
    if (ok) {
        ggml_backend_tensor_set(a, weights.data(), 0, weights.size());
        ggml_backend_tensor_set(b, x, 0, ggml_nbytes(b));
        ggml_backend_tensor_set(route, ids, 0, ggml_nbytes(route));
        ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
        if (ok) {
            ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
        }
    }
    if (buffer) {
        ggml_backend_buffer_free(buffer);
    }
    ggml_free(ctx);
    return ok;
}
}

int main() {
    if (ggml_backend_cuda_get_device_count() != 1) {
        std::fprintf(stderr, "requires exactly one visible CUDA GPU\n");
        return 2;
    }
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) {
        return 2;
    }
    uint32_t rng = 0x421ba953;
    auto value = [&rng](int i) {
        rng = rng * 1664525u + 1013904223u;
        return float(int32_t(rng >> 16) - 32768) * (1.0f / 32768) * (i % 13 == 0 ? 32 : 1);
    };
    std::vector<float> source(k * m * experts), x(k * routed * max_rows);
    for (size_t i = 0; i < source.size(); ++i) source[i] = value(i);
    for (size_t i = 0; i < x.size(); ++i) x[i] = value(i);
    const int32_t ids[max_rows * routed] = {0, 7, 4, 0, 7, 2, 3, 4};
    int failures = 0;
    for (ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_IQ3_XXS}) {
        std::vector<uint8_t> weights(ggml_row_size(type, k) * m * experts);
        if (ggml_quantize_chunk(type, source.data(), weights.data(), 0, m * experts, k, nullptr) != weights.size()) {
            return 2;
        }
        for (int channels : {1, routed}) {
            Output serial{};
            for (int row = 0; row < max_rows; ++row) {
                Output single{};
                if (!run(backend, type, weights, x.data() + k * channels * row, ids + routed * row,
                         channels, 1, single)) return 2;
                std::copy_n(single.begin(), m * routed, serial.begin() + row * m * routed);
            }
            for (int rows = 2; rows <= max_rows; ++rows) {
                Output batch{};
                if (!run(backend, type, weights, x.data(), ids, channels, rows, batch)) return 2;
                int mismatch = 0;
                for (int i = 0; i < rows * m * routed; ++i) {
                    mismatch += std::memcmp(&serial[i], &batch[i], sizeof(float)) != 0;
                }
                failures += mismatch != 0;
                std::printf("MUL_MAT_ID %s channels=%d width=%d differences=%d/%d\n",
                            ggml_type_name(type), channels, rows, mismatch, rows * m * routed);
            }
        }
    }
    ggml_backend_free(backend);
    return failures != 0;
}
