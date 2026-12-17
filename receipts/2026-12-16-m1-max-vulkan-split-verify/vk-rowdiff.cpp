// For every row r of one W-row batch: the first graph node whose row-r output differs from serial single-row decode at
// the same position (vk-firstdiff of ../2026-12-16-m1-max-vulkan-verify-exactness compares row 0 of a 2-row batch only).
// cb_eval runs the graph node by node, so fusion differences are out of its reach.
// usage: vk-rowdiff MODEL PREFIX W     (Qwen4 runs the split VERIFY mode when LS_Q4_SPLIT_VERIFY=1)
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

struct Node { std::string name; std::string op; int64_t ne[4]; std::vector<std::vector<float>> rows; };
static bool g_capture = false;
static int64_t g_rows = 1;
static std::vector<Node> * g_nodes = nullptr;
static std::map<std::string, int> g_seen;  // occurrences of every observed node, so skipped nodes keep keys aligned

// Token rows run along dim 1 (activations) or dim 2 (heads, then tokens). Strided views are skipped.
static bool cb(ggml_tensor * t, bool ask, void *) {
    if (ask) return g_capture;
    if (!g_capture) return true;
    const std::string name = std::string(t->name) + "#" + std::to_string(g_seen[t->name]++);
    if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float) || !t->buffer || t->view_src) return true;
    const int dim = t->ne[1] == g_rows ? 1 : t->ne[2] == g_rows && t->ne[3] == 1 && t->nb[1] == t->ne[0] * sizeof(float) ? 2 : -1;
    if (dim < 0) return true;
    const int64_t n = dim == 1 ? t->ne[0] : t->ne[0] * t->ne[1];
    if ((g_rows - 1) * t->nb[dim] + n * sizeof(float) > ggml_nbytes(t)) return true;
    Node node{name, ggml_op_desc(t), {t->ne[0], t->ne[1], t->ne[2], t->ne[3]}, {}};
    for (int64_t r = 0; r < g_rows; ++r) {
        node.rows.emplace_back(n);
        ggml_backend_tensor_get(t, node.rows.back().data(), r * t->nb[dim], n * sizeof(float));
    }
    g_nodes->push_back(std::move(node));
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
    if (argc < 4) return 2;
    const int prefix = atoi(argv[2]), width = atoi(argv[3]);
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
    std::vector<std::vector<Node>> serial(width);
    std::vector<Node> batch;
    llama_memory_clear(llama_get_memory(ctx), true);
    if (!decode(ctx, b, 0, prefix, false, vocab)) return 3;
    for (int i = 0; i < width; ++i) {
        g_nodes = &serial[i]; g_rows = 1; g_capture = true; g_seen.clear();
        if (!decode(ctx, b, prefix + i, 1, true, vocab)) return 3;
    }
    g_capture = false;
    llama_memory_clear(llama_get_memory(ctx), true);
    if (!decode(ctx, b, 0, prefix, false, vocab)) return 3;
    g_nodes = &batch; g_rows = width; g_capture = true; g_seen.clear();
    if (!decode(ctx, b, prefix, width, true, vocab)) return 3;
    g_capture = false;
    std::map<std::string, const Node *> by_key;
    for (const Node & c : batch) by_key[c.name] = &c;
    for (int r = 0; r < width; ++r) {
        int shown = 0;
        for (const Node & a : serial[r]) {
            const auto it = by_key.find(a.name);
            if (it == by_key.end() || it->second->rows[r].size() != a.rows[0].size()) continue;
            const auto & x = a.rows[0], & y = it->second->rows[r];
            for (size_t k = 0; k < x.size(); ++k) {
                if (std::memcmp(&x[k], &y[k], sizeof(float))) {
                    std::printf("row %d DIFF %-28s op=%-14s ne=[%lld,%lld,%lld,%lld] elem %zu: %a vs %a\n", r, a.name.c_str(), a.op.c_str(),
                                (long long) it->second->ne[0], (long long) it->second->ne[1], (long long) it->second->ne[2],
                                (long long) it->second->ne[3], k, x[k], y[k]);
                    ++shown;
                    break;
                }
            }
            if (shown == 4) break;
        }
        if (!shown) std::printf("row %d: no differing node\n", r);
    }
    llama_batch_ext_free(b);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
