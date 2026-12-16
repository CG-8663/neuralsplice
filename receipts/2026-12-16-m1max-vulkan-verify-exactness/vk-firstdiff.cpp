// First graph node whose token-0 output differs between a 1-row and a 2-row decode at the same position.
// usage: vk-firstdiff MODEL [prefix]
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct Node { std::string name; std::string op; int64_t ne[4]; std::vector<float> row0; };
static bool g_capture = false;
static std::vector<Node> * g_nodes = nullptr;

static bool cb(ggml_tensor * t, bool ask, void *) {
    if (ask) return g_capture;  // only materialize nodes while capturing
    if (!g_capture || t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float) || !t->buffer ||
        (size_t) t->ne[0] * sizeof(float) > ggml_nbytes(t)) return true;
    Node n{t->name, ggml_op_desc(t), {t->ne[0], t->ne[1], t->ne[2], t->ne[3]}, std::vector<float>(t->ne[0])};
    ggml_backend_tensor_get(t, n.row0.data(), 0, t->ne[0] * sizeof(float));
    g_nodes->push_back(std::move(n));
    return true;
}

static bool decode(llama_context * ctx, llama_batch_ext * b, int pos, int n, bool out, int vocab) {
    llama_batch_ext_clear(b);
    for (int i = 0; i < n; ++i) {
        llama_pos p = pos + i;
        const int idx = llama_batch_ext_add_token(b, 0, (1000 + 13 * p) % vocab);
        llama_batch_ext_set_pos(b, idx, &p);
        llama_batch_ext_set_output_logits(b, idx, out);
    }
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0;
}

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    const int prefix = argc > 2 ? atoi(argv[2]) : 48;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 2;
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = 2048;
    cp.n_ubatch = 512;
    cp.cb_eval = cb;
    auto * ctx = llama_init_from_model(model, cp);
    auto * b = llama_batch_ext_init(ctx);
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<Node> one, two;
    for (int width : {1, 2}) {
        llama_memory_clear(llama_get_memory(ctx), true);
        if (!decode(ctx, b, 0, prefix, false, vocab)) return 3;
        g_nodes = width == 1 ? &one : &two;
        g_capture = true;
        if (!decode(ctx, b, prefix, width, true, vocab)) return 3;
        g_capture = false;
    }
    std::printf("nodes: 1-row %zu, 2-row %zu\n", one.size(), two.size());
    int shown = 0;
    for (size_t i = 0; i < one.size() && i < two.size() && shown < 6; ++i) {
        const Node & a = one[i], & c = two[i];
        if (a.name != c.name) { std::printf("graph differs at node %zu: %s vs %s\n", i, a.name.c_str(), c.name.c_str()); break; }
        if (a.row0.size() != c.row0.size()) continue;
        for (size_t k = 0; k < a.row0.size(); ++k) {
            if (std::memcmp(&a.row0[k], &c.row0[k], sizeof(float))) {
                std::printf("DIFF node %zu %-28s op=%-12s ne=[%lld,%lld,%lld,%lld] elem %zu: %a vs %a\n", i, a.name.c_str(), a.op.c_str(),
                            (long long) a.ne[0], (long long) a.ne[1], (long long) a.ne[2], (long long) a.ne[3], k, a.row0[k], c.row0[k]);
                ++shown;
                break;
            }
        }
    }
    if (!shown) std::printf("no differing node\n");
    llama_batch_ext_free(b);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
