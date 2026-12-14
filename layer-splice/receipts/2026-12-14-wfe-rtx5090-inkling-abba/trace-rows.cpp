#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

struct trace {
    int width = 0;
    int matches = 0;
    int mismatches = 0;
    std::map<std::string, int> seen;
    std::map<std::pair<std::string, int>, std::vector<float>> serial;
    std::map<std::string, std::vector<unsigned char>> attention;
};

static void compare_attention(trace & s, ggml_tensor * op) {
    for (int i = 0; i < 8; ++i) {
        const auto * t = op->src[i];
        if (!t || ggml_is_quantized(t->type)) continue;
        const size_t row = ggml_row_size(t->type, t->ne[0]);
        if (t->nb[0] != ggml_type_size(t->type)) continue;
        // Query and mask: first token. K and V: slots visible to that token at prefix 48.
        const int64_t cols = i == 6 ? t->ne[1] : (i == 1 || i == 2) && t->ne[1] >= 49 ? 49 : 1;
        const int64_t planes = i == 6 ? 1 : t->ne[2];
        std::vector<unsigned char> bytes(row * cols * planes);
        for (int64_t head = 0; head < planes; ++head) {
            for (int64_t col = 0; col < cols; ++col) {
                ggml_backend_tensor_get(t, bytes.data() + row * (head * cols + col),
                                        head * t->nb[2] + col * t->nb[1], row);
            }
        }
        const auto name = std::to_string(i);
        if (s.width == 1) s.attention.emplace(name, std::move(bytes));
        else std::printf("TRACE_ATTN_INPUT src=%d name=%s type=%s shape=%lld,%lld,%lld,%lld equal=%d\n",
                         i, t->name, ggml_type_name(t->type), (long long) t->ne[0], (long long) t->ne[1],
                         (long long) t->ne[2], (long long) t->ne[3], s.attention.count(name) && s.attention.at(name) == bytes);
    }
}

static bool eval(ggml_tensor * t, bool ask, void * data) {
    auto & s = *static_cast<trace *>(data);
    const bool attn = t->op == GGML_OP_FLASH_ATTN_EXT;
    if (!s.width || t->type != GGML_TYPE_F32 || t->ne[3] != 1 || t->nb[0] != sizeof(float)) return false;
    const bool per_token_3d = t->ne[2] == s.width && t->ne[1] > 1 && t->nb[1] == t->ne[0] * sizeof(float);
    const size_t count = per_token_3d ? size_t(t->ne[0] * t->ne[1])
        : t->ne[1] == s.width && t->ne[2] == 1 ? size_t(t->ne[0]) : 0;
    if (!count) return false;
    std::string name = t->name;
    if (attn) name = "FLASH_ATTN_EXT";
    else if (t->ne[0] == 1025 && t->ne[1] == 24 && (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_SUB)) {
        name = std::string("InklingRelativeBias:") + ggml_op_name(t->op);
    } else if ((t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) && std::strstr(t->src[0]->name, "weight")) {
        name = t->src[0]->name;
    } else if (name.empty() || name[0] == ' ' || name.rfind("node_", 0) == 0 || t->op == GGML_OP_NONE) {
        return false;
    }
    if (ask) return true;
    const auto key = std::make_pair(name, s.seen[name]++);
    if (attn && key.second == 0) compare_attention(s, t);
    const auto it = s.serial.find(key);
    if (s.width != 1 && (it == s.serial.end() || it->second.size() != count)) return true;
    std::vector<float> row(count);
    ggml_backend_tensor_get(t, row.data(), 0, row.size() * sizeof(float));
    if (s.width == 1) {
        s.serial.emplace(key, std::move(row));
        return true;
    }
    if (name == "ple_embd") {
        std::printf("TRACE_PLE_INPUT first_row_equal=%d\n",
                    std::memcmp(row.data(), it->second.data(), count * sizeof(float)) == 0);
    }
    ++s.matches;
    const auto & ref = it->second;
    int first = -1, diff = 0;
    for (size_t i = 0; i < row.size(); ++i) {
        if (std::memcmp(&row[i], &ref[i], sizeof(float))) {
            if (first < 0) first = int(i);
            ++diff;
        }
    }
    if (diff && ++s.mismatches <= 12) {
        std::printf("TRACE_MISMATCH name=%s occurrence=%d op=%s bits_diff=%d/%zu index=%d %a vs %a src0_type=%s",
                    name.c_str(), key.second, ggml_op_name(t->op), diff, row.size(), first, row[first], ref[first],
                    t->src[0] ? ggml_type_name(t->src[0]->type) : "-");
        if (t->src[0] && t->src[1]) std::printf(" a=%s b=%s K=%lld", t->src[0]->name, t->src[1]->name,
                                                (long long) t->src[0]->ne[0]);
        if (attn) std::printf(" head=%lld mask=%d extra=%d", (long long) t->src[0]->ne[0],
                              t->src[3] != nullptr, t->src[5] != nullptr);
        std::putchar('\n');
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc != 3) return 2;
    const int target = std::atoi(argv[2]);
    if (target < 2 || target > 4) return 2;
    trace s;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model || !ggml_backend_dev_by_name("CUDA0")) return 2;
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = 2048;
    cp.n_ubatch = 512;
    cp.cb_eval = eval;
    cp.cb_eval_user_data = &s;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 2;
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
        return llama_get_logits_ith(ctx, 0) != nullptr;
    };
    for (int width : {1, target}) {
        s.width = 0;
        s.seen.clear();
        llama_memory_clear(llama_get_memory(ctx), true);
        if (!submit(0, 48)) return 2;
        s.width = width;
        if (!submit(48, width)) return 2;
    }
    std::printf("TRACE_COMPARABLE first_row_named_f32=%d mismatched=%d\n", s.matches, s.mismatches);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return s.matches == 0 ? 2 : 0;
}
