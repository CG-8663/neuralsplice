// Compare every logit. --ngram8 also tests all logical widths through eight proposals plus a bonus.
// --kv-blocks submits as the Vulkan worker does: never across a 256-cell KV pad block, so its ring probes stop at 252.
#include "cuda_verify.h"

int main(int argc, char ** argv) {
    const bool kv_blocks = argc >= 3 && !strcmp(argv[argc - 1], "--kv-blocks");
    if (kv_blocks) --argc;
    const bool resident = argc == 3 && !strcmp(argv[2], "--resident");
    if (argc != 2 && !(argc == 3 && !strcmp(argv[2], "--ngram8")) && !resident) return 2;
    const int max_rows = argc == 3 ? 9 : CUDA_VERIFY_ROWS;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    auto * model = llama_model_load_from_file(argv[1], mp);
    // Any single GPU backend (CUDA0, Vulkan0, ...): exactness is a property of that backend's kernels.
    // Unified-memory GPUs (Apple, GB10 under Vulkan) report as IGPU.
    if (!model || !(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) ||
                    ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU))) return 2;
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = 2048;
    cp.n_ubatch = 512;
    // A resident context retains the worker's ring (CUDA_VERIFY_ROWS - 1 rows) so every trim the rollback probe tries is legal.
    if (resident) cp.n_rs_seq = CUDA_VERIFY_ROWS - 1;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx || (resident && llama_n_rs_seq(ctx) != CUDA_VERIFY_ROWS - 1)) return 2;
    auto * batch = llama_batch_ext_init(ctx);
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const auto prefixes = {48, 90, 128, 255};
    const int failures = cuda_verify_failures(ctx, batch, vocab, prefixes, max_rows, kv_blocks);
    // The ring must also roll a full-width VERIFY back to exactly the serial state.
    const int rollback = !resident ? 0 : kv_blocks ? cuda_rollback_failures(ctx, batch, vocab, {48, 90, 128, 252})
                                                   : cuda_rollback_failures(ctx, batch, vocab, prefixes);
    const int rolled = int(prefixes.size()) * CUDA_VERIFY_ROWS;
    if (resident && rollback >= 0) std::printf("%d/%d rollbacks bit-identical\n", rolled - rollback, rolled);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    if (failures < 0 || rollback < 0) return 2;
    const int compared = int(prefixes.size()) * (max_rows * (max_rows + 1) / 2 - 1);
    std::printf("%d/%d rows bit-identical (%d logits/row)\n", compared - failures, compared, vocab);
    return failures != 0 || rollback != 0;
}
