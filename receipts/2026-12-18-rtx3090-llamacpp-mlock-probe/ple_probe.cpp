// Does the first touch of a token's per-layer-embedding row cost time? Decode steps with random (almost surely never seen) token ids,
// then the same ids again, then a fresh random set. Timing only; the ids are not text.
// usage: ple_probe model.gguf [steps=48] [width=1]
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    const int steps = argc > 2 ? atoi(argv[2]) : 48;
    const int width = argc > 3 ? atoi(argv[3]) : 1;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    // PLE_MLOCK=1 asks the loader to lock the host-mapped tables in RAM (needs RLIMIT_MEMLOCK above their size).
    if (getenv("PLE_MLOCK")) mp.load_mode = LLAMA_LOAD_MODE_MMAP_MLOCK;
    auto t_load = std::chrono::steady_clock::now();
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 2;
    std::printf("model load %.1f s, load_mode=%s\n", ms_since(t_load) / 1000, llama_load_mode_name(mp.load_mode));
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = 2048;
    cp.n_ubatch = 512;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 2;
    auto * batch = llama_batch_ext_init(ctx);
    auto * mem = llama_get_memory(ctx);
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::random_device rd;
    std::mt19937_64 rng(((uint64_t) rd() << 32) ^ rd());
    auto fresh = [&]() { std::vector<int> v(steps * width); for (auto & x : v) x = (int) (rng() % vocab); return v; };
    auto run = [&](const std::vector<int> & ids, const char * label) {
        llama_memory_clear(mem, true);
        std::vector<double> t;
        // 16 neutral steps first so graph warm-up and kernel setup are not counted
        for (int s = 0; s < steps; ++s) {
            llama_batch_ext_clear(batch);
            for (int i = 0; i < width; ++i) {
                llama_pos p = 16 + s * width + i;
                const int idx = llama_batch_ext_add_token(batch, 0, ids[s * width + i]);
                llama_batch_ext_set_pos(batch, idx, &p);
                llama_batch_ext_set_output_logits(batch, idx, i == width - 1);
            }
            auto t0 = std::chrono::steady_clock::now();
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) { std::printf("decode failed\n"); return; }
            if (!llama_get_logits_ith(ctx, -1)) return;
            t.push_back(ms_since(t0));
        }
        std::sort(t.begin(), t.end());
        double sum = 0;
        for (double x : t) sum += x;
        std::printf("%-22s width=%d steps=%d mean=%.2f ms median=%.2f p90=%.2f max=%.2f\n", label, width, steps, sum / t.size(),
                    t[t.size() / 2], t[(size_t) (t.size() * 0.9)], t.back());
    };
    auto warm = fresh();
    for (int k = 0; k < 2; ++k) run(warm, "warm-up (not counted)");
    auto a = fresh(), b = fresh();
    run(a, "novel ids, first time");
    run(a, "same ids, second time");
    run(b, "novel ids, first time");
    run(b, "same ids, second time");
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
