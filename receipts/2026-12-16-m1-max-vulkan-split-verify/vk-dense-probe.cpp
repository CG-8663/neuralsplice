// Dense control for the Vulkan split VERIFY backend mode: every logit of 2-4 row batches vs serial single-row decode.
// llama only enters the mode for Qwen4, so this probe sets it directly (ggml_vk_splice_q4_v1) and, like the Qwen4 path,
// never submits a physical batch across a 256-cell KV pad block.
// usage: vk-dense-probe MODEL [--off]   (--off: stock dispatch, the control arm)
#include "cuda_verify.h"
#include "ggml-backend.h"

int main(int argc, char ** argv) {
    if (argc < 2 || (argc == 3 && strcmp(argv[2], "--off")) || argc > 3) return 2;
    const bool on = argc == 2;
    llama_backend_init();
    auto * reg = ggml_backend_reg_by_name("Vulkan");
    using setter = int (*)(int);
    auto set = reg ? (setter) ggml_backend_reg_get_proc_address(reg, "ggml_vk_splice_q4_v1") : nullptr;
    if (!set) { std::fprintf(stderr, "no Vulkan split VERIFY in this build\n"); return 2; }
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
    set(on ? 1 : 0);  // graph compute runs on this thread
    const auto prefixes = {48, 90, 128, 254, 255};
    const int failures = cuda_verify_failures(ctx, batch, vocab, prefixes, CUDA_VERIFY_ROWS, true);
    set(0);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    if (failures < 0) return 2;
    const int compared = int(prefixes.size()) * (CUDA_VERIFY_ROWS * (CUDA_VERIFY_ROWS + 1) / 2 - 1);
    std::printf("%s: %d/%d rows bit-identical (%d logits/row)\n", on ? "split" : "stock", compared - failures, compared, vocab);
    return failures != 0;
}
