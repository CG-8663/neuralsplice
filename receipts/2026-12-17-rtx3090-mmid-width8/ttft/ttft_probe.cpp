// Cost of re-prefilling a prompt versus resuming from a cached prefix, on one GPU, greedy-free (timing only).
// usage: ttft_probe model.gguf [prompt_tokens=4096] [repeats=3]
// Prints per-repeat wall ms for: prefill of N tokens in 2048-token chunks (n_batch 2048, n_ubatch 512),
// the same prefill with the worker's chunking (2048, N-2048-516, 512, 4 tail), and one decode step after N-1 cached tokens.
#include "llama.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

static double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    const int N = argc > 2 ? atoi(argv[2]) : 4096;
    const int reps = argc > 3 ? atoi(argv[3]) : 3;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 2;
    auto cp = llama_context_default_params();
    cp.n_ctx = N + 512;
    cp.n_batch = 2048;
    cp.n_ubatch = 512;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 2;
    auto * batch = llama_batch_ext_init(ctx);
    auto * mem = llama_get_memory(ctx);
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto submit = [&](int pos, int n, bool last_logit) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i < n; ++i) {
            llama_pos p = pos + i;
            const int idx = llama_batch_ext_add_token(batch, 0, (1000 + 13 * p) % vocab);
            if (idx < 0) return false;
            llama_batch_ext_set_pos(batch, idx, &p);
            llama_batch_ext_set_output_logits(batch, idx, last_logit && i == n - 1);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) return false;
        if (last_logit && !llama_get_logits_ith(ctx, -1)) return false;
        return true;
    };
    auto run = [&](const std::vector<int> & chunks) {
        llama_memory_clear(mem, true);
        auto t = std::chrono::steady_clock::now();
        int pos = 0;
        for (size_t c = 0; c < chunks.size(); ++c) {
            if (!submit(pos, chunks[c], c + 1 == chunks.size())) return -1.0;
            pos += chunks[c];
        }
        return ms_since(t);
    };
    // Warm up: one full prefill (CUDA graphs, allocator, page cache) is not counted.
    run({2048, N - 2048});
    for (int r = 0; r < reps; ++r) {
        const double a = run({2048, N - 2048});
        const double b = N > 2048 + 516 + 4 ? run({2048, N - 2048 - 516, 512, 4}) : -1.0;
        // Resume case: N-1 tokens already cached, only the last prompt token is evaluated.
        llama_memory_clear(mem, true);
        bool ok = submit(0, 2048, false) && submit(2048, N - 2048 - 1, false);
        auto t = std::chrono::steady_clock::now();
        ok = ok && submit(N - 1, 1, true);
        const double c = ok ? ms_since(t) : -1.0;
        std::printf("rep=%d prefill_%d_2chunks_ms=%.1f prefill_worker_chunks_ms=%.1f one_token_after_cached_ms=%.1f\n",
                    r, N, a, b, c);
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
