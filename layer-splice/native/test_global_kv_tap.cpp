// Unit test for ls_global_kv_tap.h — the GlobalKVTap port (index-free
// sink+strided+recent selector, FP32 attn_sink, zero-init o_up).
#include "ls_global_kv_tap.h"

#include <cstdio>
#include <cmath>

static int failures = 0;
#define CHECK(cond) do { \
    if (!(cond)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++failures; } \
} while (0)
#define CHECK_NEAR(a, b, tol) CHECK(std::fabs((a) - (b)) <= (tol))

int main() {
    using namespace ls_gkv;

    // committed_bound: exclusive anchor, compressed, clamped.
    CHECK(committed_bound(1000, 4, 4096) == 250);
    CHECK(committed_bound(0, 1, 4096) == 0);
    CHECK(committed_bound(8192, 1, 1000) == 1000);
    CHECK(committed_bound(-5, 1, 100) == 0);
    CHECK(committed_bound(100, 0, 100) == 100); // ratio < 1 treated as 1

    // lim <= width: every committed slot selected, in order.
    {
        TapParams p; p.k_sel = 512;
        auto idx = select_committed(100, p, 4096);
        CHECK(idx.size() == 100);
        for (int i = 0; i < 100; ++i) CHECK(idx[i] == i);
    }

    // lim > width: 16 sink + 240 strided + 256 recent, deterministic.
    {
        TapParams p; // k_sel=512, sink=16, recent=256
        auto idx = select_committed(10000, p, 65536);
        CHECK(idx.size() == 512);
        for (int i = 0; i < 16; ++i) CHECK(idx[i] == i);          // sink
        for (int i = 0; i < 256; ++i) CHECK(idx[256 + i] == 9744 + i); // recent tail
        // Strided middle: reference FP32 torch.linspace(16, 9743, 240).long()
        // samples at CPU (no formula duplication here).
        CHECK(idx[16] == 16);
        CHECK(idx[17] == 56);
        CHECK(idx[76] == 2457);
        CHECK(idx[136] == 4899);
        CHECK(idx[183] == 6812);
        CHECK(idx[255] == 9743);
        // Monotone non-decreasing, in-bounds, deterministic across calls.
        for (size_t i = 1; i < idx.size(); ++i) CHECK(idx[i] >= idx[i - 1]);
        CHECK(idx.back() == 9999);
        auto again = select_committed(10000, p, 65536);
        CHECK(again == idx);
    }

    // k_sel clipped to n_slots.
    {
        TapParams p;
        auto idx = select_committed(100, p, 64);
        CHECK(idx.size() == 64);
        CHECK(idx.back() == 63);
    }

    // Sink+recent over-budget: sink wins the whole width.
    {
        TapParams p; p.k_sel = 8;
        auto idx = select_committed(1000, p, 65536);
        CHECK(idx.size() == 8);
        for (int i = 0; i < 8; ++i) CHECK(idx[i] == i);
    }

    // Reference-derived golden at committed_length == n_slots == 262144:
    // torch.linspace(16, 261887, 240).long()[167] is 182997 on CPU (FP32),
    // where double interpolation would give 182996.
    {
        TapParams p; // k_sel=512, sink=16, recent=256
        auto idx = select_committed(262144, p, 262144);
        CHECK(idx.size() == 512);
        for (int i = 0; i < 16; ++i) CHECK(idx[i] == i);
        CHECK(idx[17] == 1111);
        CHECK(idx[76] == 65757);
        CHECK(idx[136] == 131499);
        CHECK(idx[183] == 182997);
        CHECK(idx[219] == 222442);
        CHECK(idx[255] == 261887);
        for (int i = 0; i < 256; ++i) CHECK(idx[256 + i] == 261888 + i);
        CHECK(idx.back() == 262143);
    }

    // Same reference at committed_length=65536 covers the symmetric second
    // half (end - step*(steps-i-1)), which differs from start + step*i here.
    {
        TapParams p;
        auto idx = select_committed(65536, p, 65536);
        CHECK(idx.size() == 512);
        CHECK(idx[240] == 61182);
    }

    // No committed tokens: empty selection.
    {
        TapParams p;
        CHECK(select_committed(0, p, 65536).empty());
    }

    // Nonpositive width / k_sel: empty, never a size_t allocation error.
    {
        TapParams neg; neg.k_sel = -1;
        CHECK(select_committed(100, neg, 4096).empty());
        CHECK(select_committed(0, neg, 4096).empty());
        TapParams d;
        CHECK(select_committed(100, d, 0).empty());
        CHECK(select_committed(100, d, -5).empty());
    }

    // Sparse-indexer reuse: -1 pads, >= lim and >= n_slots invalidate.
    {
        const int64_t sparse[5] = {-1, 5, 40, 128, 39};
        int32_t idx[5]; bool valid[5];
        const int n = mask_sparse_indices(sparse, 5, 40, 100, idx, valid);
        CHECK(n == 5);
        CHECK(!valid[0]);
        CHECK(valid[1] && idx[1] == 5);
        CHECK(!valid[2]);               // 40 == lim
        CHECK(!valid[3]);               // 128 >= n_slots
        CHECK(valid[4] && idx[4] == 39);
    }

    // attn_sink: virtual zero-value column shares the denominator only.
    {
        const float scores[3] = {0.0f, 0.0f, 0.0f};
        const bool valid[3] = {true, true, true};
        const float v[3 * 2] = {1, 0, 0, 1, 1, 1};
        float out[2]; float sink_w = -1;
        // sink = 0: four equal logits -> each weight 0.25; sink adds zero value.
        attend_with_sink(scores, valid, 3, 0.0f, v, 2, out, &sink_w);
        CHECK_NEAR(sink_w, 0.25f, 1e-6f);
        CHECK_NEAR(out[0], 0.5f, 1e-6f);  // (1+0+1)*0.25
        CHECK_NEAR(out[1], 0.5f, 1e-6f);
        // Very negative sink: weights approach plain softmax over tapped slots.
        attend_with_sink(scores, valid, 3, -30.0f, v, 2, out, &sink_w);
        CHECK(sink_w < 1e-8f);
        CHECK_NEAR(out[0], 2.0f / 3.0f, 1e-6f);
        // Very positive sink: output collapses toward the zero-value row.
        attend_with_sink(scores, valid, 3, 30.0f, v, 2, out, &sink_w);
        CHECK(sink_w > 1.0f - 1e-6f);
        CHECK(std::fabs(out[0]) < 1e-6f);
        // Invalid slots are excluded even at high score.
        const bool one[3] = {false, true, false};
        attend_with_sink(scores, one, 3, 0.0f, v, 2, out, &sink_w);
        CHECK_NEAR(sink_w, 0.5f, 1e-6f);
        CHECK_NEAR(out[0], 0.0f, 1e-6f);
        CHECK_NEAR(out[1], 0.5f, 1e-6f);
    }

    // o_up: exact zero-init gives bit-identical output (0-ULP step-0 parity).
    {
        float x[2][4] = {{0.5f, -1.25f, 3.0f, 42.0f}, {1e-8f, 0.0f, 7.5f, 2.0f}};
        float ref[2][4];
        std::memcpy(ref, x, sizeof(x));
        const float o_low[2][2] = {{1.0f, 2.0f}, {3.0f, 4.0f}};
        const float o_up[4][2] = {}; // zero-init, [D=4, r=2]
        apply_o_up(&x[0][0], &o_low[0][0], &o_up[0][0], 2, 2, 4);
        CHECK(std::memcmp(x, ref, sizeof(x)) == 0);
        // -0.0 input: zero delta skips the add, preserving every input bit.
        x[0][1] = -0.0f;
        std::memcpy(ref, x, sizeof(x));
        apply_o_up(&x[0][0], &o_low[0][0], &o_up[0][0], 2, 2, 4);
        CHECK(std::memcmp(x, ref, sizeof(x)) == 0);
        CHECK(std::signbit(x[0][1]));
    }

    // o_up: non-zero weights add o_low @ o_up^T.
    {
        float x[1][2] = {{0.0f, 0.0f}};
        const float o_low[1][2] = {{1.0f, 0.5f}};
        const float o_up[2][2] = {{2.0f, 0.0f}, {0.0f, 4.0f}}; // D=2, r=2
        apply_o_up(&x[0][0], &o_low[0][0], &o_up[0][0], 1, 2, 2);
        CHECK_NEAR(x[0][0], 2.0f, 1e-7f);
        CHECK_NEAR(x[0][1], 2.0f, 1e-7f);
    }

    if (failures == 0) std::printf("test_global_kv_tap: all checks passed\n");
    return failures ? 1 : 0;
}
