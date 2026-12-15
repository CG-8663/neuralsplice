#pragma once
#include "llama.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <vector>

static constexpr int CUDA_VERIFY_ROWS = 4;
// Qwen4-exp DFlash-2 verifies an anchor plus seven proposals: twice the ring.
static constexpr int CUDA_VERIFY_ROWS_WIDE = 8;

// Compare teacher-forced rows, not just winners. Caller owns an empty context.
static int cuda_verify_failures(llama_context * ctx, llama_batch_ext * batch, int vocab,
                                std::initializer_list<int> prefixes, int max_rows = CUDA_VERIFY_ROWS) {
    if (max_rows < 2 || max_rows > 9) return -1;
    // Only the probed rows need logits. Requesting them on a deep prefix would
    // pin prefix*vocab floats on the host for a pass whose output is discarded.
    auto submit = [&](int pos, int n, bool logits) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i < n; ++i) {
            llama_pos p = pos + i;
            const int idx = llama_batch_ext_add_token(batch, 0, (1000 + 13 * p) % vocab);
            if (idx < 0) return false;
            llama_batch_ext_set_pos(batch, idx, &p);
            llama_batch_ext_set_output_logits(batch, idx, logits);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) return false;
        return true;
    };
    int failures = 0;
    for (int prefix : prefixes) {
        std::vector<float> ref(size_t(max_rows) * vocab);
        for (int width = 1; width <= max_rows; ++width) {
            llama_memory_clear(llama_get_memory(ctx), true);
            if (!submit(0, prefix, false)) return -1;
            if (width > 1 && !submit(prefix, width, true)) return -1;
            for (int j = 0; j < (width == 1 ? max_rows : width); ++j) {
                if (width == 1 && !submit(prefix + j, 1, true)) return -1;
                const float * row = llama_get_logits_ith(ctx, width == 1 ? 0 : j);
                if (!row) return -1;
                float * expected = ref.data() + j * vocab;
                for (int k = 0; k < vocab; ++k) {
                    if (!std::isfinite(row[k])) return -1;
                    if (width == 1) expected[k] = row[k];
                    if (std::memcmp(row + k, expected + k, sizeof(float))) {
                        std::fprintf(stderr, "FAIL prefix=%d width=%d row=%d logit=%d %a vs %a\n",
                                    prefix, width, j, k, row[k], expected[k]);
                        ++failures;
                        break;
                    }
                }
            }
        }
    }
    return failures;
}

// A ring rollback (n_rs_seq) of t rows after a full-width VERIFY must leave the state a serial
// run would have: the next row's logits must match bitwise. t = 0 is a full accept, where the next
// row must replay every pending row. Caller owns an empty context.
static int cuda_rollback_failures(llama_context * ctx, llama_batch_ext * batch, int vocab,
                                  std::initializer_list<int> prefixes, int rows = CUDA_VERIFY_ROWS) {
    auto submit = [&](int pos, int n, bool all) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i < n; ++i) {
            llama_pos p = pos + i;
            const int idx = llama_batch_ext_add_token(batch, 0, (1000 + 13 * p) % vocab);
            if (idx < 0) return false;
            llama_batch_ext_set_pos(batch, idx, &p);
            llama_batch_ext_set_output_logits(batch, idx, all || i == n - 1);
        }
        return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0;
    };
    auto * mem = llama_get_memory(ctx);
    std::vector<float> ref(vocab);
    int failures = 0;
    for (int prefix : prefixes) {
        for (int t = 0; t < rows; ++t) {
            const int keep = rows - t;
            llama_memory_clear(mem, true);
            if (!submit(0, prefix, false)) return -1;
            for (int j = 0; j <= keep; ++j) if (!submit(prefix + j, 1, true)) return -1;
            const float * row = llama_get_logits_ith(ctx, 0);
            if (!row) return -1;
            std::memcpy(ref.data(), row, sizeof(float) * vocab);
            llama_memory_clear(mem, true);
            if (!submit(0, prefix, false) || !submit(prefix, rows, true)) return -1;
            if (!llama_memory_seq_rm(mem, 0, prefix + keep, -1)) {
                std::fprintf(stderr, "FAIL rollback prefix=%d trim=%d refused\n", prefix, t);
                ++failures;
                continue;
            }
            if (!submit(prefix + keep, 1, true) || !(row = llama_get_logits_ith(ctx, 0))) return -1;
            for (int k = 0; k < vocab; ++k) {
                if (std::memcmp(row + k, ref.data() + k, sizeof(float))) {
                    std::fprintf(stderr, "FAIL rollback prefix=%d trim=%d logit=%d %a vs %a\n",
                                 prefix, t, k, row[k], ref[k]);
                    ++failures;
                    break;
                }
            }
        }
    }
    return failures;
}
