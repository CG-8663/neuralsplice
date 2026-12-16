// Single-row decode with the rollback ring (n_rs_seq = 3, rs_replay graphs) vs without (n_rs_seq = 0, the graph stock
// llama-server runs): the first step whose logits differ bitwise, and the Vulkan fusions one decode step performs in each.
// usage: vk-ringdiff MODEL [PREFIX] [STEPS] [NODE_STEP]
//   PROMPT_IDS=1,2,3 replaces the synthetic prefix with real token IDs and feeds each arm its own greedy pick, as the
//   worker does; N_CTX sets the context (the worker runs 4096).
//   NODE_STEP: also capture every contiguous F32 node of that step (cb_eval: both arms run unfused) and print the first
//   nodes whose values differ, matched by name and occurrence.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using Stats = std::map<std::string, uint64_t>;
struct Node { std::string op; std::vector<float> v; };
static bool g_capture = false;
static std::map<std::string, Node> * g_nodes = nullptr;
static std::map<std::string, int> g_seen;
static std::vector<std::string> * g_order = nullptr;

static bool cb(ggml_tensor * t, bool ask, void *) {
    if (ask) return g_capture;
    if (!g_capture) return true;
    const std::string key = std::string(t->name) + "#" + std::to_string(g_seen[t->name]++);
    if (t->type != GGML_TYPE_F32 || !t->buffer || !ggml_is_contiguous(t) || ggml_nelements(t) > (1 << 22)) return true;
    Node n{ggml_op_desc(t), std::vector<float>(ggml_nelements(t))};
    ggml_backend_tensor_get(t, n.v.data(), 0, ggml_nbytes(t));
    (*g_nodes)[key] = std::move(n);
    if (g_order) g_order->push_back(key);
    return true;
}
struct Fusion {
    void * dev = nullptr;
    void (*reset)(void *) = nullptr;
    int (*get)(void *, const char **, uint64_t *, int) = nullptr;
    Stats read() const {
        Stats s;
        if (!dev) return s;
        const int n = get(dev, nullptr, nullptr, 0);
        std::vector<const char *> l(n);
        std::vector<uint64_t> c(n);
        for (int i = 0, m = get(dev, l.data(), c.data(), n); i < m; ++i) if (c[i]) s[l[i]] = c[i];
        return s;
    }
};

static std::vector<int> g_ids;  // real tokens: prompt, then the arm's own greedy picks

static bool decode(llama_context * ctx, llama_batch_ext * b, int pos, int n, int vocab) {
    llama_batch_ext_clear(b);
    for (int i = 0; i < n; ++i) {
        llama_pos p = pos + i;
        const int idx = llama_batch_ext_add_token(b, 0, g_ids.empty() ? (1000 + 13 * p) % vocab : g_ids[p]);
        llama_batch_ext_set_pos(b, idx, &p);
        llama_batch_ext_set_output_logits(b, idx, i == n - 1);
    }
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0;
}

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    std::vector<int> prompt;
    if (const char * s = getenv("PROMPT_IDS")) for (char * e; *s; s = *e ? e + 1 : e) prompt.push_back((int) strtol(s, &e, 10));
    const int prefix = !prompt.empty() ? (int) prompt.size() : argc > 2 ? atoi(argv[2]) : 35;
    const int steps = argc > 3 ? atoi(argv[3]) : 96;
    const int node_step = argc > 4 ? atoi(argv[4]) : -1;
    std::map<std::string, Node> nodes[2];
    std::vector<std::string> order;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 2;
    Fusion f;
    auto * reg = ggml_backend_reg_by_name("Vulkan");
    auto * dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    if (reg && dev) {
        using get_t = void * (*)(ggml_backend_dev_t);
        auto fget = (get_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_get");
        auto init = (void (*)(void *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_stats_init");
        f.reset = (void (*)(void *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_stats_reset");
        f.get = (int (*)(void *, const char **, uint64_t *, int)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_stats_get");
        if (fget && init && f.reset && f.get) { f.dev = fget(dev); init(f.dev); }
    }
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<std::vector<float>> logits[2];
    Stats fused[2];
    for (int arm = 0; arm < 2; ++arm) {
        auto cp = llama_context_default_params();
        cp.n_ctx = cp.n_batch = getenv("N_CTX") ? (uint32_t) atoi(getenv("N_CTX")) : 2048;
        cp.n_ubatch = 512;
        cp.n_rs_seq = arm ? 3 : 0;
        if (node_step >= 0) cp.cb_eval = cb;
        auto * ctx = llama_init_from_model(model, cp);
        if (!ctx || llama_n_rs_seq(ctx) != cp.n_rs_seq) return 2;
        auto * b = llama_batch_ext_init(ctx);
        g_ids = prompt;
        if (!decode(ctx, b, 0, prefix, vocab)) return 3;
        if (!g_ids.empty()) {
            const float * row = llama_get_logits_ith(ctx, -1);
            g_ids.push_back((int) (std::max_element(row, row + vocab) - row));
        }
        for (int s = 0; s < steps; ++s) {
            if (f.dev && s == 1) f.reset(f.dev);
            g_capture = s == node_step;
            g_nodes = &nodes[arm];
            g_order = arm == 0 ? &order : nullptr;
            g_seen.clear();
            if (!decode(ctx, b, prefix + s, 1, vocab)) return 3;
            g_capture = false;
            if (f.dev && s == 1) fused[arm] = f.read();
            const float * row = llama_get_logits_ith(ctx, -1);
            logits[arm].emplace_back(row, row + vocab);
            if (!g_ids.empty()) g_ids.push_back((int) (std::max_element(row, row + vocab) - row));
        }
        llama_batch_ext_free(b);
        llama_free(ctx);
    }
    int first = -1;
    for (int s = 0; s < steps && first < 0; ++s)
        if (memcmp(logits[0][s].data(), logits[1][s].data(), vocab * sizeof(float))) first = s;
    std::printf("prefix %d, %d single-row steps: first step with differing logits: %d\n", prefix, steps, first);
    std::printf("fusions in one decode step (no ring | ring):\n");
    Stats all = fused[0];
    all.insert(fused[1].begin(), fused[1].end());
    for (const auto & [k, v] : all) {
        const uint64_t a = fused[0].count(k) ? fused[0][k] : 0, c = fused[1].count(k) ? fused[1][k] : 0;
        std::printf("  %-40s %5llu | %5llu%s\n", k.c_str(), (unsigned long long) a, (unsigned long long) c, a != c ? "   <-" : "");
    }
    if (node_step >= 0) {
        int shown = 0;
        for (const auto & key : order) {
            const auto it = nodes[1].find(key);
            if (it == nodes[1].end() || it->second.v.size() != nodes[0][key].v.size()) continue;
            const auto & a = nodes[0][key].v, & c = it->second.v;
            for (size_t k = 0; k < a.size(); ++k) {
                if (memcmp(&a[k], &c[k], sizeof(float))) {
                    std::printf("step %d DIFF %-32s op=%-14s n=%zu elem %zu: %a vs %a\n", node_step, key.c_str(),
                                nodes[0][key].op.c_str(), a.size(), k, a[k], c[k]);
                    break;
                }
            }
            if (memcmp(a.data(), c.data(), a.size() * sizeof(float)) && ++shown == 8) break;
        }
        std::printf("step %d: %zu nodes compared, %d shown\n", node_step, order.size(), shown);
    }
    llama_model_free(model);
    return 0;
}
