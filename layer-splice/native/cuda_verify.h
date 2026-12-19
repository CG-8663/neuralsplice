#pragma once
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <vector>

static constexpr int CUDA_VERIFY_ROWS = 8;
// The dense whole-model calibration keeps its proven width; only the Qwen4
// split ring widens, so a width-5..8 mismatch there cannot cost dense VERIFY.
static constexpr int CUDA_VERIFY_DENSE_ROWS = 4;

// llama.cpp pads the attention's KV length to 256 cells. The row that fills a pad block sees that block
// alone but the next one too inside a batch that crosses the boundary, and GB10 flash attention splits its
// work by that length. Of n rows at pos, this many share pos's pad block and may be one physical VERIFY.
static constexpr int kv_block_rows(int pos, int n) { return std::min(n, 256 - pos % 256); }
static_assert(kv_block_rows(1023, 4) == 1 && kv_block_rows(1021, 4) == 3 && kv_block_rows(1024, 4) == 4 &&
              kv_block_rows(0, 2) == 2, "a physical VERIFY ends with the row that fills a pad block");

// Compare teacher-forced rows, not just winners. Caller owns an empty context.
// kv_blocks: submit as the dense worker does, never across a KV pad block.
static int cuda_verify_failures(llama_context * ctx, llama_batch_ext * batch, int vocab,
                                std::initializer_list<int> prefixes, int max_rows = CUDA_VERIFY_ROWS,
                                bool kv_blocks = false) {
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
            const int rows = width == 1 ? max_rows : width;
            for (int j = 0, base = 0, end = 0; j < rows; ++j) {
                if (j == end) {
                    base = end;
                    end += width == 1 ? 1 : kv_blocks ? kv_block_rows(prefix + base, rows - base) : rows - base;
                    if (!submit(prefix + base, end - base, true)) return -1;
                }
                const float * row = llama_get_logits_ith(ctx, j - base);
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
                                  std::initializer_list<int> prefixes, int width = CUDA_VERIFY_ROWS) {
    if (width < 2 || width > CUDA_VERIFY_ROWS) return -1;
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
        for (int t = 0; t < width; ++t) {
            const int keep = width - t;
            llama_memory_clear(mem, true);
            if (!submit(0, prefix, false)) return -1;
            for (int j = 0; j <= keep; ++j) if (!submit(prefix + j, 1, true)) return -1;
            const float * row = llama_get_logits_ith(ctx, 0);
            if (!row) return -1;
            std::memcpy(ref.data(), row, sizeof(float) * vocab);
            llama_memory_clear(mem, true);
            if (!submit(0, prefix, false) || !submit(prefix, width, true)) return -1;
            if (!llama_memory_seq_rm(mem, 0, prefix + keep, -1)) {
                std::fprintf(stderr, "FAIL rollback prefix=%d trim=%d refused\n", prefix, t);
                ++failures;
                continue;
            }
            if (!submit(prefix + keep, 1, true) || !(row = llama_get_logits_ith(ctx, 0))) return -1;
            for (int k = 0; k < vocab; ++k) {
                if (!std::isfinite(row[k]) || std::memcmp(row + k, ref.data() + k, sizeof(float))) {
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
