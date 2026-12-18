// Verify cost: ms per W-row all-logit decode of one sequence, W = 1..WFP_MAXW (default 4), after a 255-token prefill.
// Positions only advance (no rollback), so every width does the same kind of work.
#include "cuda_verify.h"
#include "llama.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 2 || argc > 4) return 2;   // model [n_rs_seq] [width pattern, e.g. 4,1,1]
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model || !(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) || ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU))) return 2;
    auto cp = llama_context_default_params();
    // WFP_NCTX / WFP_OUTMAX match the worker's context; WFP_CALIB=1 first runs the worker's throwaway
    // calibration context (all widths, all ring rollbacks) and frees it, as the worker does.
    const char * nctx = getenv("WFP_NCTX");
    cp.n_ctx = cp.n_batch = nctx ? (uint32_t) atoi(nctx) : 2048;
    cp.n_ubatch = 512;
    if (getenv("WFP_OUTMAX")) cp.n_outputs_max_per_seq = (uint32_t) atoi(getenv("WFP_OUTMAX"));
    cp.n_rs_seq = argc >= 3 ? (uint32_t) atoi(argv[2]) : 0;
    if (getenv("WFP_CALIB") && cp.n_rs_seq) {
        auto * c = llama_init_from_model(model, cp);
        if (!c) return 2;
        auto * b = llama_batch_ext_init(c);
        const int v = llama_vocab_n_tokens(llama_model_get_vocab(model));
        const int rows = cuda_verify_failures(c, b, v, {48, 255});
        const int rolls = cuda_rollback_failures(c, b, v, {48, 255});
        std::printf("calibration rows=%d rollbacks=%d\n", rows, rolls);
        llama_batch_ext_free(b);
        llama_free(c);
    }
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx || llama_n_rs_seq(ctx) != cp.n_rs_seq) return 2;
    std::printf("n_rs_seq=%u\n", llama_n_rs_seq(ctx));
    auto * batch = llama_batch_ext_init(ctx);
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto submit = [&](int pos, int n) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i < n; ++i) {
            llama_pos p = pos + i;
            const int idx = llama_batch_ext_add_token(batch, 0, (1000 + 13 * p) % vocab);
            if (idx < 0) return false;
            llama_batch_ext_set_pos(batch, idx, &p);
            llama_batch_ext_set_output_logits(batch, idx, true);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) return false;
        return llama_get_logits_ith(ctx, n - 1) != nullptr;  // forces the sync
    };
    if (argc == 4) {
        // A draft round alternates batch shapes; time whole cycles of the pattern after a warm pass.
        std::vector<int> pat;
        for (const char * c = argv[3]; *c; ++c) if (*c >= '1' && *c <= '9') pat.push_back(*c - '0');
        if (pat.empty()) return 2;
        int sum = 0;
        for (int w : pat) sum += w;
        llama_memory_clear(llama_get_memory(ctx), true);
        if (!submit(0, 255)) return 3;
        int pos = 255;
        for (int i = 0; i < 4; ++i) for (int w : pat) { if (!submit(pos, w)) return 3; pos += w; }
        const int cycles = 24;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < cycles; ++i) for (int w : pat) { if (!submit(pos, w)) return 3; pos += w; }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / cycles;
        std::printf("ALT_COST pattern=%s ms_per_cycle=%.3f rows=%d\n", argv[3], ms, sum);
        return 0;
    }
    const int maxw = getenv("WFP_MAXW") ? atoi(getenv("WFP_MAXW")) : 4;
    const int rounds = 48;
    for (int pass = 0; pass < 2; ++pass) {          // pass 0 warms CUDA graphs per width
        for (int w = 1; w <= maxw; ++w) {
            llama_memory_clear(llama_get_memory(ctx), true);
            if (!submit(0, 255)) return 3;
            int pos = 255;
            for (int i = 0; i < 4; ++i, pos += w) if (!submit(pos, w)) return 3;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < rounds; ++i, pos += w) if (!submit(pos, w)) return 3;
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / rounds;
            if (pass) std::printf("VERIFY_COST width=%d ms_per_batch=%.3f ms_per_row=%.3f\n", w, ms, ms / w);
        }
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
