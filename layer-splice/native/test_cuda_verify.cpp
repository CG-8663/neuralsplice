// Compare every logit. --ngram8 also tests all logical widths through eight proposals plus a bonus.
// --ring covers n_rs_seq 4..7: the rollback window must fit one physical ubatch.
#include "cuda_verify.h"

static int run_mode(const char * model_path, int n_rs_seq, int max_rows, bool rollback_ring) {
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    auto * model = llama_model_load_from_file(model_path, mp);
    if (!model || !ggml_backend_dev_by_name("CUDA0")) return 2;
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = 2048;
    cp.n_ubatch = 512;
    // A resident DFlash-3 context must retain four rollback rows even when lookup wins.
    if (n_rs_seq > 0) cp.n_rs_seq = n_rs_seq;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx || (n_rs_seq > 0 && llama_n_rs_seq(ctx) != (uint32_t) n_rs_seq)) {
        llama_backend_free();
        return 2;
    }
    auto * batch = llama_batch_ext_init(ctx);
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const auto prefixes = {48, 90, 128, 255};
    const int failures = cuda_verify_failures(ctx, batch, vocab, prefixes, max_rows);
    // The ring must also roll a full-width VERIFY back to exactly the serial state.
    const int rollback = rollback_ring
        ? cuda_rollback_failures(ctx, batch, vocab, prefixes, n_rs_seq + 1) : 0;
    const int rolled = int(prefixes.size()) * (n_rs_seq + 1);
    if (rollback_ring && rollback >= 0)
        std::printf("n_rs_seq=%d: %d/%d rollbacks bit-identical\n", n_rs_seq, rolled - rollback, rolled);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    if (failures < 0 || rollback < 0) return 2;
    const int compared = int(prefixes.size()) * (max_rows * (max_rows + 1) / 2 - 1);
    std::printf("n_rs_seq=%d: %d/%d rows bit-identical (%d logits/row)\n",
                n_rs_seq, compared - failures, compared, vocab);
    return failures != 0 || rollback != 0;
}

int main(int argc, char ** argv) {
    if (argc == 3 && !strcmp(argv[2], "--ring")) {
        int rc = 0;
        for (int n = 4; n <= 7; ++n)
            rc |= run_mode(argv[1], n, CUDA_VERIFY_ROWS_WIDE + 1, true);
        return rc;
    }
    const bool resident = argc == 3 && !strcmp(argv[2], "--resident");
    if (argc != 2 && !(argc == 3 && !strcmp(argv[2], "--ngram8")) && !resident) return 2;
    return run_mode(argv[1], resident ? 3 : 0, argc == 3 ? 9 : CUDA_VERIFY_ROWS, resident);
}
