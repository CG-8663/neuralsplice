// Live backend test, not an argmax test. Run with the Qwen3 Q4_K_M target GGUF.
#include "cuda_verify.h"

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    llama_backend_init();
    const auto gpu = ggml_backend_dev_by_name("CUDA0");
    using VerifyEnabled = bool (*)();
    const auto enabled = gpu ? reinterpret_cast<VerifyEnabled>(ggml_backend_reg_get_proc_address(
        ggml_backend_dev_backend_reg(gpu), "ggml_cuda_splice_verify_v1")) : nullptr;
    if (!enabled || !enabled()) {
        std::fputs("CUDA batch-invariant verification was not enabled by the backend\n", stderr);
        return 2;
    }
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 2;
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = 2048;
    cp.n_ubatch = 512;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 2;
    auto * batch = llama_batch_ext_init(ctx);
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int failures = cuda_verify_failures(ctx, batch, vocab, {48, 90, 128, 255});
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    if (failures < 0) return 2;
    std::printf("%d/36 rows bit-identical (%d logits/row)\n", 36 - failures, vocab);
    return failures != 0;
}
