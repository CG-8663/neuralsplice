// ls_probe: full-model greedy decode, dump h entering each layer per step.
// usage: ls_probe model.gguf out.bin steps
//   out.bin layout: [step][layer 1..36][n_embd fp32]
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cstdint>

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: ls_probe model out.bin steps\n"); return 1; }
    const char * model_path = argv[1];
    const char * out_path   = argv[2];
    const int    steps      = atoi(argv[3]);

    llama_backend_init();
    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = getenv("LS_CPU") ? 0 : -1;
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    auto cparams = llama_context_default_params();
    cparams.n_ctx = 2048; cparams.n_batch = 2048; cparams.n_ubatch = 512;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "ctx failed\n"); return 1; }

    const int n_layer = (int) llama_model_n_layer(model);
    const int n_embd  = llama_model_n_embd(model);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    for (int il = 1; il < n_layer; il++)
        if (getenv("LS_NO_LI") == NULL) llama_set_embeddings_layer_inp(ctx, il, true);

    FILE * out = fopen(out_path, "wb");
    if (!out) { fprintf(stderr, "open out failed\n"); return 1; }

    llama_ls_set_layer_range(ctx, 0, 36);
    llama_ls_set_parts(ctx, 0);
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    std::vector<float> hbuf((size_t) n_embd);
    llama_pos pos = 0;
    llama_token tok = 9707;
    for (int s = 0; s < steps; s++) {
        llama_batch_ext_clear(batch);
        int idx = llama_batch_ext_add_token(batch, 0, tok);
        llama_batch_ext_set_pos(batch, idx, &pos); pos++;
        llama_batch_ext_set_output_logits(batch, idx, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            fprintf(stderr, "process failed\n"); return 1;
        }
        if (getenv("LS_NO_LI") == NULL) for (int il = 1; il < n_layer; il++) {
            float * e = llama_get_embeddings_layer_inp(ctx, il);
            if (!e) { fprintf(stderr, "il %d null\n", il); continue; }
            fwrite(e, 4, n_embd, out);
        }
        float * logits = llama_get_logits_ith(ctx, -1);
        int32_t best = 0;
        for (int32_t v = 1; v < n_vocab; v++)
            if (logits[v] > logits[best]) best = v;
        tok = best;
        fprintf(stderr, "step %d tok=%d\n", s, (int) tok);
    }
    fclose(out);
    return 0;
}
