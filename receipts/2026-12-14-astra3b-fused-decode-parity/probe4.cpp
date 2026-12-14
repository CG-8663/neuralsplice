// ASTRA-3b decode-step bisect: identical seq states (serial prefills),
// then ONE merged 4-seq decode step vs serial decode control.
// Per-seq comparison: seq dim = the dim that is 4 in batched, 1 in serial.
// env: LLAMA_FUSED_DECODE=0 kills fused path; PROBE_NO_FA=1 disables FA.
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <stdint.h>
#include <vector>
#include "llama.h"
#include "ggml.h"

static const char * PROMPT = "The quick brown fox jumps over the lazy dog.";

struct node_rec { char opname[32]; char name[64]; int64_t ne[4]; uint64_t sh[4]; };
static std::vector<node_rec> recs;

static uint64_t fnv(const void * p, size_t n) {
    const uint8_t * b = (const uint8_t*)p; uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}

// hash of the tensor slice where the seq-dim coordinate == s (seqdim=-1 → whole tensor)
static uint64_t seqhash(const ggml_tensor * t, int s, int seqdim) {
    uint64_t h = 1469598103934665603ULL;
    size_t esz = ggml_type_size(t->type);
    int64_t blck = ggml_blck_size(t->type);
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++)
    for (int64_t i2 = 0; i2 < t->ne[2]; i2++)
    for (int64_t i1 = 0; i1 < t->ne[1]; i1++) {
        if (seqdim == 1 && i1 != s) continue;
        if (seqdim == 2 && i2 != s) continue;
        if (seqdim == 3 && i3 != s) continue;
        const char * p = (const char *)t->data + i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3];
        h ^= fnv(p, t->ne[0] * esz / blck); h *= 1099511628211ULL;
    }
    return h;
}

static bool cb_eval(ggml_tensor * t, bool ask, void *) {
    if (ask || t->op == GGML_OP_NONE) return true;
    node_rec r{};
    snprintf(r.opname, sizeof r.opname, "%s", ggml_op_name(t->op));
    snprintf(r.name, sizeof r.name, "%s", t->name ? t->name : "");
    for (int i = 0; i < 4; i++) r.ne[i] = t->ne[i];
    int seqdim = -1;
    for (int d = 1; d < 4; d++) if (t->ne[d] == 4) { seqdim = d; break; }
    for (int s = 0; s < 4; s++) r.sh[s] = seqhash(t, s, seqdim);
    recs.push_back(r);
    return true;
}

static llama_context * mkctx(llama_model * model) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 2048; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_seq_max = 4;
    cp.cb_eval = cb_eval;
    cp.flash_attn_type = getenv("PROBE_NO_FA") ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
    return llama_init_from_model(model, cp);
}

static void prefill(llama_context * ctx, const std::vector<llama_token> & toks, int n, llama_seq_id seq) {
    llama_batch b = llama_batch_init(512, 0, 1);
    for (int t = 0; t < n; t++) {
        b.token[b.n_tokens]=toks[t]; b.pos[b.n_tokens]=t;
        b.n_seq_id[b.n_tokens]=1; b.seq_id[b.n_tokens][0]=seq;
        b.logits[b.n_tokens]=(t==n-1); b.n_tokens++;
    }
    llama_decode(ctx, b); llama_batch_free(b);
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s model.gguf\n", argv[0]); return 1; }
    ggml_backend_load_all();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    int need = -llama_tokenize(vocab, PROMPT, strlen(PROMPT), NULL, 0, true, true);
    std::vector<llama_token> toks(need);
    int n_prompt = llama_tokenize(vocab, PROMPT, strlen(PROMPT), toks.data(), need, true, true);
    llama_token dec_tok = toks[0];

    const char * P2 = "Explain quantum computing and its applications in modern cryptography briefly.";
    int need2 = -llama_tokenize(vocab, P2, strlen(P2), NULL, 0, true, true);
    std::vector<llama_token> toks2(need2);
    int n_prompt2 = llama_tokenize(vocab, P2, strlen(P2), toks2.data(), need2, true, true);
    fprintf(stderr, "n_prompt=%d n_prompt2=%d\n", n_prompt, n_prompt2);

    std::vector<node_rec> ser, bat;

    {
        llama_context * ctx = mkctx(model);
        recs.clear(); prefill(ctx, toks2, n_prompt2, 0);
        recs.clear();
        llama_batch b = llama_batch_init(8, 0, 1);
        b.token[0]=dec_tok; b.pos[0]=n_prompt2; b.n_seq_id[0]=1; b.seq_id[0][0]=0;
        b.logits[0]=1; b.n_tokens=1;
        llama_decode(ctx, b); llama_batch_free(b);
        ser = recs;
        llama_free(ctx);
    }
    {
        llama_context * ctx = mkctx(model);
        for (int i = 0; i < 3; i++) { recs.clear(); prefill(ctx, toks, n_prompt, i); }
        recs.clear(); prefill(ctx, toks2, n_prompt2, 3);
        recs.clear();
        llama_batch b = llama_batch_init(8, 0, 4);
        for (int i = 0; i < 4; i++) {
            b.token[i]=dec_tok; b.pos[i]=(i==3?n_prompt2:n_prompt);
            b.n_seq_id[i]=1; b.seq_id[i][0]=i; b.logits[i]=1;
        }
        b.n_tokens = 4;
        llama_decode(ctx, b); llama_batch_free(b);
        bat = recs;
        llama_free(ctx);
    }

    fprintf(stderr, "nodes ser=%zu bat=%zu\n", ser.size(), bat.size());
    size_t n = ser.size() < bat.size() ? ser.size() : bat.size();
    int shown = 0, nstruct = 0, nmatch = 0;
    for (size_t i = 0; i < n; i++) {
        bool structural = strstr(ser[i].name, "cache_") || strstr(ser[i].name, "node_") ||
                          strstr(ser[i].name, "view") || strstr(ser[i].name, "inp_");
        bool diff = false;
        for (int k = 3; k < 4; k++) {
            if (ser[i].sh[0] != bat[i].sh[k]) {
                printf("node %zu: %s '%s' seq %d differs%s ser-ne={%ld,%ld,%ld} bat-ne={%ld,%ld,%ld}\n",
                       i, ser[i].opname, ser[i].name, k, structural ? " [structural]" : "",
                       ser[i].ne[0], ser[i].ne[1], ser[i].ne[2],
                       bat[i].ne[0], bat[i].ne[1], bat[i].ne[2]);
                diff = true;
                break;
            }
        }
        if (diff) {
            if (structural) nstruct++; else shown++;
        } else {
            nmatch++;
        }
        if (shown >= 20) break;
    }
    printf("NUMERIC-DIFFS=%d STRUCTURAL-DIFFS=%d MATCHED=%d\n", shown, nstruct, nmatch);
    return 0;
}
