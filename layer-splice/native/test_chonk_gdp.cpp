// Use the Chonk CPU kernel as an oracle for the compact slot order, not a model or GPU benchmark.
#include "ls_managed.h"
#include "ggml.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#undef GGML_ABORT
#define GGML_ABORT(...) std::abort()
#include "ggml-cpu/ops.h"
#include "ggml-cpu/common.h"
#include "ggml-cpu/vec.h"

static constexpr int K = 128, V = 64, R = 3, STATE = K * V;

static ggml_tensor tensor(float * data, int x, int y, int z, int w) {
    ggml_tensor t{};
    t.type = GGML_TYPE_F32;
    t.data = data;
    t.ne[0] = x; t.ne[1] = y; t.ne[2] = z; t.ne[3] = w;
    t.nb[0] = sizeof(float);
    for (int i = 1; i < 4; ++i) t.nb[i] = t.nb[i - 1] * t.ne[i - 1];
    return t;
}

// One sequence and one head. Each token has three distinct updates and exactly one saved state.
static std::vector<float> decode(float * state, int start, int n) {
    std::vector<float> q(n*K), k(n*R*K), v(n*R*V), decay(n, -0.125f), beta(n*R, 0.25f);
    for (int i = 0; i < n; ++i) {
        const int token = start + i;
        q[i*K + token] = 1;
        for (int r = 0; r < R; ++r) {
            k[(i*R + r)*K + token] = 0.5f;
            v[(i*R + r)*V + r] = float(token + 1);
        }
    }
    ggml_tensor inputs[] = {tensor(q.data(), K, 1, n, 1), tensor(k.data(), K, 1, n*R, 1),
                            tensor(v.data(), V, 1, R, n), tensor(decay.data(), 1, 1, n, 1),
                            tensor(beta.data(), 1, 1, n*R, 1), tensor(state, K, V, 1, 1)};
    std::vector<float> out(n*(V + STATE)), work(STATE + K + V + CACHE_LINE_SIZE_F32);
    ggml_tensor result = tensor(out.data(), out.size(), 1, 1, 1);
    for (int i = 0; i < 6; ++i) result.src[i] = &inputs[i];
    result.op_params[0] = R;
    result.op_params[1] = n;
    ggml_compute_params params{};
    params.nth = 1;
    params.wsize = work.size()*sizeof(float);
    params.wdata = work.data();
    ggml_compute_forward_gated_delta_product(&params, &result);
    return out;
}

int main() {
    float initial[STATE] = {};
    initial[0] = 1;
    const uint32_t draft[] = {11, 12};
    for (int width : {2, 3}) {
        auto batch = decode(initial, 1, width);
        float * serial = initial;
        std::vector<float> step;
        for (int kept = 1; kept <= width; ++kept) {
            step = decode(serial, kept, 1);
            serial = step.data() + V;
            uint32_t target[] = {11, 12, 13};
            target[kept - 1] = 27;
            const auto r = managed_resolve(draft, width - 1, target, width, 0);
            assert(r.ok && r.emit == (uint32_t) kept);
            float * restored = batch.data() + width*V + r.trim*STATE;
            assert(!memcmp(serial, restored, STATE*sizeof(float)));
            assert(!memcmp(step.data(), batch.data() + (kept - 1)*V, V*sizeof(float)));
            // A correction must continue from the kept token, not from the rejected tail.
            const auto correction = decode(serial, 7, 1);
            assert(decode(restored, 7, 1) == correction);
            if (r.trim) assert(decode(batch.data() + width*V, 7, 1) != correction);
        }
    }
    std::puts("PASS Chonk CPU GDP3 compact 128x64 state: 5/5 accepts and trims, wrong-slot controls");
}
