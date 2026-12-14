// ls_splash.cpp — splash backend for the generic LayerSplice worker.
//
// Binds ls_engine.h to runtime/ls/LsPartial.{hpp,cpp}, the step-runner
// splash-ls-partial.patch adds to the splash tree (SPLASH_SRC). A stage
// is its owned layer range plus a component mask, post-residual
// handoffs, matching worker_mlx.py:
//   attn: h += mixer(inputNorm(h))  — GDN or attention; owns KV + state
//   mlp:  h += ffn(postAttentionNorm(h))
//   norm: outputNorm + lm_head (tail stage)
//   all:  attn + mlp
//
// LsPartial encodes the record's ops on a CommandGraph over the stage's
// own paged KV and GDN cells (both persist across forwards, as the
// worker's caches do), waits, and converts the bf16 stream to fp32.
// Tail forwards norm the last row, run the head on the decode plans'
// fp32 path, and argmax strictly-greater on the host (lowest id wins).
//
// splash's kernels are Metal (a Vulkan module on Linux); this backend
// compiles the engine path only on aarch64 macOS and keeps the pending
// error elsewhere. Set SPLASH_METALLIB or install splash.metallib beside
// the worker or in its build/ subdirectory.

#include "../ls_engine.h"
#include "../lsp1.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

#if defined(__APPLE__) && defined(__aarch64__)
#include "runtime/ls/LsPartial.hpp"
#include "splash_module.hpp"
#define LS_SPLASH_ENGINE 1
#else
#define LS_SPLASH_ENGINE 0
#endif

struct ls_engine {
    uint32_t n_embd = 0, n_vocab = 0, n_owned = 0;
    int lo = 0, hi = 0, parts = 0;
    bool first = false, last = false;
    std::string err;
#if LS_SPLASH_ENGINE
    std::unique_ptr<splash::ls::LsPartial> partial;
#endif
};

static void set_err(ls_engine * e, std::string m) { e->err = std::move(m); }

extern "C" {

ls_engine *ls_engine_open(const char *model_path, int lo, int hi, int parts,
                          bool first, bool last, int n_ctx,
                          const char **err) {
    if (lo < 0 || hi < lo || parts < 0 || parts > 7 || !model_path || n_ctx <= 0) {
        *err = "bad args";
        return nullptr;
    }
    if (hi == lo && parts != 3) {
        *err = "empty layer range is norm-tail only";
        return nullptr;
    }
    if (parts == 4 || parts == 5) {
        *err = "splash: shared/routed_experts absent (Qwen3.8 dense)";
        return nullptr;
    }
    if (parts == 6 || parts == 7) {
        *err = "splash: embed/lm_head are stage flags (--first/--last), "
               "not component parts";
        return nullptr;
    }
#if !LS_SPLASH_ENGINE
    (void) first; (void) last;
    *err = "splash backend: LsPartial binding pending fleet build "
           "(aarch64 macOS only)";
    return nullptr;
#else
    auto * e = new ls_engine();
    e->lo = lo; e->hi = hi; e->parts = parts;
    e->first = first; e->last = last;
    e->n_owned = (uint32_t) (hi - lo);

    splash::ls::LsPartialConfig config;
    config.layerLo = (uint32_t) lo;
    config.layerHi = (uint32_t) hi;
    config.parts = static_cast<splash::ls::LsParts>(parts);
    config.embedsTokens = first;
    config.tail = last;
    config.contextTokens = (uint32_t) n_ctx;
    try {
        config.modulePath = splash_module_path();
        e->partial = std::make_unique<splash::ls::LsPartial>(model_path, config);
        e->n_embd = e->partial->hiddenSize();
        e->n_vocab = e->partial->vocabularySize();
        e->n_owned = e->partial->ownedLayers();
    } catch (const std::exception &x) {
        // *err outlives e: the caller prints it after we return nullptr.
        static thread_local std::string open_err;
        open_err = x.what();
        *err = open_err.c_str();
        delete e;
        return nullptr;
    }
    return e;
#endif
}

uint32_t ls_engine_n_embd(const ls_engine * e)  { return e->n_embd; }
#if LS_SPLASH_ENGINE
bool ls_engine_is_eog(const ls_engine *e, uint32_t token) { return e->partial->isEog(token); }
#endif

uint32_t ls_engine_n_vocab(const ls_engine * e) { return e->n_vocab; }
uint32_t ls_engine_n_owned(const ls_engine * e) { return e->n_owned; }

int ls_engine_forward(ls_engine * e, int cursor, const void * in,
                      uint32_t n_rows, uint32_t flags, void * out,
                      float *logits_out) {
#if LS_SPLASH_ENGINE
    try {
        e->partial->forward(cursor, in, n_rows,
                            (flags & LSP1_SEND_LOGITS) != 0, out,
                            logits_out);
        return 0;
    } catch (const std::exception &x) {
        set_err(e, x.what());
        return -1;
    }
#else
    (void) cursor; (void) in; (void) n_rows; (void) flags;
    (void) out; (void) logits_out;
    set_err(e, "splash backend: forward binding pending");
    return -1;
#endif
}

const char *ls_engine_last_error(const ls_engine * e) {
    return e->err.empty() ? nullptr : e->err.c_str();
}

void ls_engine_close(ls_engine * e) { delete e; }

const char *ls_engine_capabilities(void) {
#if LS_SPLASH_ENGINE
    return "engine=splash\n"
           "abi=lsp1.1\n"
           "family=qwen3_8\n"
           "engine_bind=linked (LsPartial over CommandGraph)\n"
           "cap=layer_range supported\n"
           "cap=embed supported (--first)\n"
           "cap=lm_head supported (--last, decodeLinear fp32 logits)\n"
           "cap=attn supported (PagedAttention + GDN mixers, "
           "stage-owned KV pages and GDN state)\n"
           "cap=mlp supported (SwiGLU)\n"
           "cap=norm_tail supported (parts=3: output_norm + lm_head)\n"
           "cap=hop supported (cursor = one owned layer; state parity "
           "advances per visited layer)\n"
           "cap=sample argmax (strictly-greater, ties keep lowest id)\n"
           "cap=draft absent (use driver autoregression)\n"
           "cap=verify supported (non-hop, per-row argmax + fp16 margins)\n"
           "cap=commit_trim supported (non-hop prefix replay)\n"
           "cap=shared_expert absent (Qwen3.8 has no MoE mixers)\n"
           "cap=routed_experts absent\n"
           "cap=kv_export absent (paged KV lives in-engine; no "
           "export seam yet)\n"
           "cap=kv_import absent\n"
           "wire=hidden [1,S,D] f32 (bf16 in-engine); tokens [1,S] u32; "
           "argmax [1,1] u32; logits [1,1,V] f16\n";
#else
    return "engine=splash\n"
           "abi=lsp1.1\n"
           "engine_bind=none (engine path needs aarch64 macOS; this "
           "build returns pending-build errors)\n"
           "cap=layer_range stub\n"
           "cap=embed stub\n"
           "cap=attn stub\n"
           "cap=mlp stub\n"
           "cap=norm_tail stub\n"
           "cap=lm_head stub\n"
           "cap=hop stub\n"
           "wire=hidden [1,S,D] f32; tokens [1,S] u32; argmax [1,1] u32; "
           "logits [1,1,V] f16\n";
#endif
}

}
