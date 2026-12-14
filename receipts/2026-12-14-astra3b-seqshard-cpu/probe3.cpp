// ASTRA-3b bisect: hash every computed tensor (first N rows) serial vs merged-batch.
// Node sequence is identical across runs; report the first divergent node.
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
#include <vector>
#include "llama.h"
#include "ggml.h"

static const char * PROMPT = "The quick brown fox jumps over the lazy dog.";

struct node_rec { int op; char opname[32]; char name[64]; int64_t ne[4]; uint64_t h; };
static std::vector<node_rec> recs;
static int row_limit = 11;

static uint64_t fnv(const void * p, size_t n) {
    const uint8_t * b = (const uint8_t*)p; uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}

static bool cb_eval(ggml_tensor * t, bool ask, void *) {
    if (ask || t->op == GGML_OP_NONE) return true;
    node_rec r{}; r.op = t->op;
    snprintf(r.opname, sizeof r.opname, "%s", ggml_op_name(t->op));
    snprintf(r.name, sizeof r.name, "%s", t->name ? t->name : "");
    for (int i = 0; i < 4; i++) r.ne[i] = t->ne[i];
    // hash the first row_limit rows of dim-1 (tokens dim): contiguous-major per row
    uint64_t h = 1469598103934665603ULL;
    size_t esz = ggml_type_size(t->type);
    int64_t rows = t->ne[1] < row_limit ? t->ne[1] : row_limit;
    for (int64_t r1 = 0; r1 < rows; r1++) {
        const char * row = (const char *) t->data + r1 * t->nb[1];
        h ^= fnv(row, t->ne[0] * esz / ggml_blck_size(t->type)); h *= 1099511628211ULL;
    }
    r.h = h;
    recs.push_back(r);
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s model.gguf [serial|batch|both]\n", argv[0]); return 1; }
    const char * mode = argc > 2 ? argv[2] : "both";
    ggml_backend_load_all();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    const llama_vocab * vocab = llama_model_get_vocab(model);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 2048; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_seq_max = 4;
    cp.cb_eval = cb_eval;
    cp.flash_attn_type = getenv("PROBE_NO_FA") ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;

    int need = -llama_tokenize(vocab, PROMPT, strlen(PROMPT), NULL, 0, true, true);
    std::vector<llama_token> toks(need);
    int n_prompt = llama_tokenize(vocab, PROMPT, strlen(PROMPT), toks.data(), need, true, true);
    row_limit = n_prompt;

    std::vector<node_rec> ser, bat;

    if (strcmp(mode,"batch")!=0) {
        recs.clear();
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch b = llama_batch_init(512, 0, 1);
        for (int t = 0; t < n_prompt; t++) {
            b.token[b.n_tokens]=toks[t]; b.pos[b.n_tokens]=t;
            b.n_seq_id[b.n_tokens]=1; b.seq_id[b.n_tokens][0]=0;
            b.logits[b.n_tokens]=(t==n_prompt-1); b.n_tokens++;
        }
        llama_decode(ctx, b); llama_batch_free(b);
        ser = recs;
    }
    if (strcmp(mode,"serial")!=0) {
        recs.clear();
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch b = llama_batch_init(512, 0, 4);
        for (int i = 0; i < 4; i++)
            for (int t = 0; t < n_prompt; t++) {
                b.token[b.n_tokens]=toks[t]; b.pos[b.n_tokens]=t;
                b.n_seq_id[b.n_tokens]=1; b.seq_id[b.n_tokens][0]=i;
                b.logits[b.n_tokens]=(t==n_prompt-1); b.n_tokens++;
            }
        llama_decode(ctx, b); llama_batch_free(b);
        bat = recs;
    }

    size_t n = ser.size() < bat.size() ? ser.size() : bat.size();
    fprintf(stderr, "nodes ser=%zu bat=%zu\n", ser.size(), bat.size());
    int shown = 0;
    for (size_t i = 0; i < n; i++) {
        if (ser[i].h != bat[i].h || ser[i].ne[1] != bat[i].ne[1]) {
            printf("node %zu: %s '%s' ne={%ld,%ld} vs {%ld,%ld} hash %016lx vs %016lx\n",
                i, ser[i].opname, ser[i].name, ser[i].ne[0], ser[i].ne[1],
                bat[i].ne[0], bat[i].ne[1], ser[i].h, bat[i].h);
            if (++shown >= 12) break;
        }
    }
    if (!shown) printf("ALL-MATCH\n");
    return 0;
}
