// ls-worker-strata: LayerSplice worker on the Strata engine (Qwen3.8-Flash-Next /
// qwen4exp: MoE + GDN/QSA hybrid, CUDA/HIP). One process owns a contiguous
// transformer-layer range on one engine context; activations cross via LSP1 SHM
// channels (frozen ABI v1, post-residual fp32 stream). Mirrors
// ls_worker_llamacpp.cpp.
//
// Wire mapping (the Strata-specific part):
//   * A stage boundary is the engine's own layer-split hand-off record, NOT a
//     plain n_embd vector: per token, [R (hc*n_embd)][bo (n_embd)][inj (hc)]
//     f32 = Verifier::handoff_floats(g) floats. The gated residual carries a
//     pending block write (bo + inject) folded into the next stage's first
//     gr_read, so the hand-off is bit-exact with the unsplit model. Hidden
//     records are therefore [1,S,handoff_floats] f32; a record of the bare
//     n_embd width is refused loudly (it cannot rebuild bo/inj).
//   * --first -> token ids [1,S] u32, embedded by the window (stage at layer 0).
//   * non-last -> handoff rows [1,S,handoff_floats] f32.
//   * --last -> argmax [1,1] u32 (last row of the window); SEND_LOGITS adds a
//     [1,1,V] f16 logits record; VERIFY gives per-row argmax [1,S,1] u32 and
//     SEND_LOGITS there carries the per-row top1-top2 gap (f16, worker_mlx
//     parity) for the rows of the LAST window - the only logits the engine
//     exposes.
//   * LSP1 records may exceed one verify window: S is chunked to kVerifyMaxT.
//   * COMMIT(n_trim) maps to Verifier::commit(last_T - n_trim) on the window
//     still tentative; a trim that reaches an already-committed window needs
//     strata_ls_seq_rm (companion patch).
//   * DRAFT on a --first --last worker is a K-step autoregression of T=1 runs.
//
// Engine seam used directly (no patch needed for the core split):
//   strata::core::Verifier::set_stage(lo, hi, handoff_in, handoff_out) +
//   Verifier::run/commit/copy_logits, the SessionState carve
//   (session_bytes/session_init on [lo,hi)), NativeDense's layer-range weight
//   load, FileExpertSource + ExpertPool for the routed MoE experts (all
//   experts served by the CPU pool - correct, not fast).
//
// Component split (parts attn/mlp/shared_expert/routed_experts/norm), KV
// export/import, hop mode and cross-window COMMIT trims need the companion
// patch strata-ls-porting.txt (the strata_ls_* API). Built without it those
// paths die loudly, exactly like the unpatched llama.cpp build.
//
// --capabilities prints the composable capability manifest and exits.

#include "lsp1.h"

#include <algorithm>
#include <cstdint>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <set>
#include <string>
#include <vector>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

// ---------------------------------------------------------------- engine SDK
// The file must also parse with no engine SDK at all (protocol-only build):
// every Strata/CUDA call sits behind LS_STRATA_ENGINE.
#if defined(__has_include)
#  if __has_include("strata/core/verify.hpp") && __has_include(<cuda_runtime.h>)
#    define LS_STRATA_ENGINE 1
#    include <cuda_runtime.h>
#    include "strata/artifact/gguf_reader.hpp"
#    include "strata/artifact/gguf_split.hpp"
#    include "strata/artifact/model_family.hpp"
#    include "strata/core/verify.hpp"
#    include "strata/core/session.hpp"
#    include "strata/core/weights.hpp"
#    include "strata/core/expert_source.hpp"
#    include "strata/core/native_dense.hpp"
#    include "strata/core/native_head.hpp"
#    include "strata/kernels/cpu/expert_layout.hpp"
#    include "strata/kernels/cpu/pool.hpp"
#    include "strata/kernels/verify_kernels.hpp"
#    include "strata/kernels/gr.hpp"
#    include "strata/kernels/ple.hpp"
#    include "strata/kernels/ngram.hpp"
#    include "strata/kernels/shared_expert.hpp"
#    include "strata/kernels/native_moe.hpp"
#    include "strata/kernels/native_gdn.hpp"
#    include "strata/kernels/native_router.hpp"
#    include "strata/kernels/native_qsa.hpp"
#    include "strata/kernels/native_qsa_indexer.hpp"
#    include "strata/kernels/native_rope.hpp"
#  endif
#endif
#ifndef LS_STRATA_ENGINE
#  define LS_STRATA_ENGINE 0
#endif

static void die(const char * msg) {
    fprintf(stderr, "ls-worker-strata: %s\n", msg);
    exit(1);
}

// argmax over a fp32 logits row: strictly-greater compare, so ties keep
// the lowest index — identical to the scalar loop this replaces. The
// branchy scan tops out ~6-12ms on a 248K vocab; NEON runs it ~10x down.
// Kept verbatim from ls_worker_llamacpp.cpp: Strata's windows return the
// argmax themselves, but the patched parts paths compute it host-side.
[[maybe_unused]]
static int32_t argmax_f32(const float * x, int32_t n) {
#if defined(__ARM_NEON)
    int32_t i = 0;
    if (n >= 4) {
    float32x4_t vmax = vld1q_f32(x);
    int32x4_t  vidx = {0, 1, 2, 3};
    int32x4_t  cur = {4, 5, 6, 7};
    const int32x4_t step = vdupq_n_s32(4);
    for (i = 4; i + 4 <= n; i += 4) {
        float32x4_t xv = vld1q_f32(x + i);
        uint32x4_t  m = vcgtq_f32(xv, vmax);      // NaN-safe: false on NaN
        vmax = vbslq_f32(m, xv, vmax);
        vidx = vbslq_s32(m, cur, vidx);
        cur = vaddq_s32(cur, step);
    }
    // reduce 4 lanes: best value, lowest index on ties
    float bv[4]; int32_t bi[4];
    vst1q_f32(bv, vmax); vst1q_s32(bi, vidx);
    int32_t best = bi[0]; float bvf = bv[0];
    for (int j = 1; j < 4; j++)
        if (bv[j] > bvf || (bv[j] == bvf && bi[j] < best)) {
            bvf = bv[j]; best = bi[j];
        }
    for (; i < n; i++)
        if (x[i] > bvf) { bvf = x[i]; best = i; }
    return best;
    }
    int32_t best = 0;
    for (int32_t v = 1; v < n; v++)
        if (x[v] > x[best]) best = v;
    return best;
#else
    int32_t best = 0;
    for (int32_t v = 1; v < n; v++)
        if (x[v] > x[best]) best = v;
    return best;
#endif
}

// fp32 -> fp16 (round-to-nearest-even, flush denorms); SEND_LOGITS payloads
static uint16_t f32_to_f16(float x) {
    uint32_t b;
    memcpy(&b, &x, 4);
    uint32_t sign = (b >> 16) & 0x8000u;
    int e = (int) ((b >> 23) & 0xff) - 112;
    uint32_t m = b & 0x7fffffu;
    if (e <= 0)   return (uint16_t) sign;
    if (e >= 31)  return (uint16_t) (sign | 0x7bffu);
    return (uint16_t) (sign | ((e << 10) +
            ((m + 0xfffu + (m >> 13 & 1)) >> 13)));
}

// fp32 -> bf16 (round-to-nearest-even); wire KV records carry bf16 bits
[[maybe_unused]]
static uint16_t f32_to_bf16(float x) {
    uint32_t b;
    memcpy(&b, &x, 4);
    return (uint16_t) ((b + 0x7fffu + ((b >> 16) & 1)) >> 16);
}

[[maybe_unused]]
static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// ----------------------------------------------------------- capability set
// Composable cut-points this worker advertises in its manifest
// (--capabilities). Values:
//   supported                    - runs against the stock engine (the
//                                  Verifier layer-split seam)
//   requires-strata-ls-porting.txt - compiles and runs only with the
//                                  companion patch applied (-DHAVE_STRATA_LS)
static const char * cap_state(bool patched) {
    return patched ? "supported" : "requires-strata-ls-partial.patch";
}

static void print_capabilities() {
#if LS_STRATA_ENGINE
    const bool eng = true;
#else
    const bool eng = false;
#endif
#ifdef HAVE_STRATA_LS
    const bool patched = true;
#else
    const bool patched = false;
#endif
    printf("engine=strata\n");
    printf("abi=lsp1.1\n");
    printf("family=qwen4exp\n");
    printf("engine_bind=%s\n", eng ? "linked" : "none (protocol-only build)");
    printf("cap=layer_range %s\n",        eng ? "supported" : "stub");
    printf("cap=embed %s\n",              eng ? "supported (--first)" : "stub");
    printf("cap=lm_head %s\n",            eng ? "supported (--last)" : "stub");
    printf("cap=sample %s\n",             "argmax (strictly-greater, ties keep lowest index)");
    printf("cap=attn %s\n",               cap_state(patched));
    printf("cap=mlp %s\n",                cap_state(patched));
    printf("cap=shared_expert %s\n",      cap_state(patched));
    printf("cap=routed_experts %s\n",     eng ? "supported (CPU expert pool)" : "stub");
    printf("cap=norm_tail %s\n",          cap_state(patched));
    printf("cap=kv_export %s\n",          cap_state(patched));
    printf("cap=kv_import %s\n",          cap_state(patched));
    printf("cap=draft %s\n",              eng ? "supported (--first --last autoregression)" : "stub");
    printf("cap=verify %s\n",             eng ? "supported (per-row argmax record)" : "stub");
    printf("cap=commit_trim %s\n",        eng ? "supported within the last window" : "stub");
    printf("cap=hop %s\n",                cap_state(patched));
    printf("wire=hidden [1,S,hc*n_embd+n_embd+hc] f32; tokens [1,S] u32; "
           "argmax [1,1] u32; logits [1,1,V] f16; kv [n_kv,n_pos,hd] bf16\n");
}

// ------------------------------------------------------------ engine wrapper
// Everything Strata-side lives behind this struct; the protocol loop below is
// engine-free. Without the SDK each method dies the first time it is called.
struct LsStrata {
#if LS_STRATA_ENGINE
    strata::core::ModelGeometry g;
    strata::core::WeightTable wt;
    strata::core::NativeDense dense;
    strata::core::NativeEmbed embed;
    strata::core::NativeHead head;
    strata::core::FileExpertSource src;
    strata::core::ExpertDispatch disp;
    strata::kernels::cpu::ExpertPool * pool = nullptr;
    strata::core::SessionState ss;
    strata::core::Verifier ver;
    std::vector<int32_t> host_res;
    std::vector<int32_t> dummy_ids;
    void * arena = nullptr;       // canonical dense-weight arena (device)
    void * sbuf = nullptr;        // session carve (device)
    strata::kernels::PleTable ple_table;
    std::vector<float> ple_emb_host;
    float * ple_emb_dev = nullptr;
    float * ple_scratch = nullptr;
    float * hand_in = nullptr;    // mapped pinned stage-in rows
    float * hand_out = nullptr;   // mapped pinned stage-out rows
    cudaStream_t cs = nullptr;
#endif
    int64_t wire_d = 0;           // floats per hand-off row (= D on the wire)
    int64_t n_vocab = 0;
    int64_t n_layers = 0;
    int max_t = 0;                // verify-window row cap
    std::string err;
    bool ok = false;

#if LS_STRATA_ENGINE
    // BINDING: ExpertDispatch + expert_pool_dispatch_multi — the same adapter
    // generate.cpp's drive_pool_multi uses; every routed expert that is not
    // VRAM-resident is computed by the CPU pool (host_res all -1).
    static void ls_pool(void * u, const float * x, const int32_t * ids,
                        int64_t n, int64_t k, float * out, int64_t layer) {
        auto * d = (strata::core::ExpertDispatch *) u;
        d->layers = layer;
        strata::core::expert_pool_dispatch_multi(*d, x, ids, n, k, out);
    }
#endif

    // pack_dir: the model pack (index.txt + dense/experts planes).
    // native_gguf: optional --native model shard; adds the GGUF-form dense
    // projections, experts, embedding and head over the canonical pack.
    bool open(const char * pack_dir, const char * native_gguf,
              const char * ple_gguf,
              int lo, int hi, bool first, bool last, int parts,
              int n_ctx, int threads, int main_gpu) {
#if LS_STRATA_ENGINE
        using namespace strata;
        if (main_gpu > 0 && cudaSetDevice(main_gpu) != cudaSuccess)
            die("cudaSetDevice failed");

        std::vector<std::string> shards;
        if (native_gguf != nullptr && native_gguf[0] != '\0') {
            shards = gguf_split_paths(native_gguf);
            GgufFile meta(shards.front());
            err = read_geometry(meta, g);
            if (!err.empty()) { fprintf(stderr, "ls-worker-strata: %s\n", err.c_str()); return false; }
            err = geometry_unsupported(g);
            if (!err.empty()) { fprintf(stderr, "ls-worker-strata: %s\n", err.c_str()); return false; }
        } // else g stays the compiled geometry

        // The same native-mode toggles `strata generate` turns on under
        // --native (generate.cpp): the verify window only runs when the
        // layer path matches what it reproduces (layer_verify_compatible).
        const bool native_mode = !shards.empty();
        strata::kernels::gr_set_native_mmvf(native_mode);
        strata::core::layer_set_fused_gr(native_mode);
        strata::core::layer_set_native_bf16(native_mode);
        strata::kernels::ple_set_native_bf16(native_mode);
        strata::kernels::shared_expert_set_native_bf16(native_mode);
        strata::kernels::native_moe_combine_set_enabled(native_mode);
        strata::kernels::native_gdn_set_enabled(native_mode);
        strata::kernels::native_router_set_enabled(native_mode);
        strata::kernels::native_qsa_set_enabled(native_mode);
        strata::kernels::native_qsa_indexer_set_enabled(native_mode);
        strata::kernels::native_rope_set_enabled(native_mode);
        strata::kernels::ple_set_native_postops(native_mode);

        n_layers = g.n_layers;
        if (hi < 0) hi = (int) n_layers;
        n_vocab = g.n_vocab;
        max_t = strata::kernels::kVerifyMaxT;
        wire_d = strata::core::Verifier::handoff_floats(g);

        // ---- dense weights: canonical pack arena, then --native overrides
        std::set<std::string> skip;
        if (!shards.empty() &&
            !strata::core::NativeDense::served_names(shards, false, skip, err)) {
            fprintf(stderr, "ls-worker-strata: native served_names: %s\n", err.c_str());
            return false;
        }
        // The same bookkeeping generate does for a native pack: the head and
        // the token embedding come from the GGUF too, so the arena skips them;
        // a --compat-bf16 pack keeps its BF16 PLE key in the arena (#326).
        const bool native_pack = std::filesystem::exists(
            std::string(pack_dir) + "/native_experts.txt");
        if (!shards.empty() && (native_pack || last)) skip.insert("output.weight");
        if (!shards.empty() && (native_pack || first)) skip.insert("token_embd.weight");
        if (native_pack && !strata::core::NativeDense::keep_unquantized_ple_key(pack_dir, skip, err)) {
            fprintf(stderr, "ls-worker-strata: ple_key: %s\n", err.c_str());
            return false;
        }
        uint64_t arena_bytes = 0;
        if (!strata::core::WeightTable::pool_bytes(pack_dir, arena_bytes, err,
                                                 skip.empty() ? nullptr : &skip)) {
            fprintf(stderr, "ls-worker-strata: pool_bytes: %s\n", err.c_str());
            return false;
        }
        if (cudaMalloc(&arena, arena_bytes) != cudaSuccess) {
            err = std::string("dense weight arena cudaMalloc failed (") +
                  cudaGetErrorString(cudaGetLastError()) + ", " +
                  std::to_string(arena_bytes / 1048576) + " MiB)";
            fprintf(stderr, "ls-worker-strata: %s\n", err.c_str());
            return false;
        }
        if (!wt.load(pack_dir, arena, arena_bytes, err,
                     skip.empty() ? nullptr : &skip)) {
            fprintf(stderr, "ls-worker-strata: weight load: %s\n", err.c_str());
            return false;
        }
        if (!shards.empty() && !dense.load(shards, wt, err, false, lo, hi)) {
            fprintf(stderr, "ls-worker-strata: native dense load: %s\n", err.c_str());
            return false;
        }

        // ---- experts: the whole routed set through the CPU pool
        // FileExpertSource::open checks against the process-global layout
        // native_experts.txt loads into it first (generate does the same).
        if (native_pack &&
            !strata::kernels::cpu::expert_layout_load(pack_dir, g.n_layers, g.n_expert, err)) {
            fprintf(stderr, "ls-worker-strata: expert layout: %s\n", err.c_str());
            return false;
        }
        if (!shards.empty()) src.set_gguf(shards.front());
        if (!src.open(pack_dir, g.n_layers, g.n_expert, err)) {
            fprintf(stderr, "ls-worker-strata: expert source: %s\n", err.c_str());
            return false;
        }
        pool = new strata::kernels::cpu::ExpertPool(threads, true, true);
        disp.pool = pool;
        disp.src = &src;
        disp.n_expert = g.n_expert;
        host_res.assign((size_t) g.n_layers * (size_t) g.n_expert, -1);
        disp.host_res = host_res.data();

        // ---- embedding (--first) and head (--last)
        if (first && !shards.empty()) {
            if (!embed.load(shards, g.n_embd, g.n_vocab, err)) {
                fprintf(stderr, "ls-worker-strata: native embed: %s\n", err.c_str());
                return false;
            }
            strata::core::set_native_embed(&embed);
        }
        if (last && !shards.empty() &&
            !head.load(shards, g.n_embd, g.n_vocab, err)) {
            fprintf(stderr, "ls-worker-strata: native head: %s\n", err.c_str());
            return false;
        }

        // ---- session carve for exactly [lo, hi)
        const int64_t k = g.n_expert_used;
        const uint64_t sb = strata::core::session_bytes(g, n_ctx, k, lo, hi);
        if (cudaMalloc(&sbuf, sb) != cudaSuccess ||
            strata::core::session_init(g, n_ctx, k, sbuf, ss, lo, hi) == 0) {
            err = "session_init failed";
            fprintf(stderr, "ls-worker-strata: %s\n", err.c_str());
            return false;
        }
        if (cudaStreamCreate(&cs) != cudaSuccess) die("stream create failed");
        strata::core::session_zero(ss, g, nullptr, cs);

        // ---- PLE: the layer-1 per-layer embedding. Only the stage holding
        // layer 1 runs it (ple_stage: lb <= 1 < le); --native in generate
        // makes --ple-gguf mandatory, so a parity worker wires the same path:
        // the six blk.1.ple_* weights from the table, plus the n-gram table
        // the pack deliberately does not carry (wire_ple in generate.cpp).
        if (ple_gguf != nullptr && ple_gguf[0] != '\0' && lo <= 1 && 1 < hi) {
            strata::kernels::PleIoOptions pio;
            pio.mode = strata::kernels::PleIo::Mmap;
            if (!ple_table.open(ple_gguf, err, pio)) {
                fprintf(stderr, "ls-worker-strata: ple table: %s\n", err.c_str());
                return false;
            }
            const strata::core::WeightRef * wk = wt.find("blk.1.ple_key.weight");
            const strata::core::WeightRef * wv = wt.find("blk.1.ple_value.weight");
            const strata::core::WeightRef * wnk = wt.find("blk.1.ple_norm_key.weight");
            const strata::core::WeightRef * wnq = wt.find("blk.1.ple_norm_query.weight");
            const strata::core::WeightRef * wnc = wt.find("blk.1.ple_norm_conv.weight");
            const strata::core::WeightRef * wc = wt.find("blk.1.ple_conv1d.weight");
            if (!wk || !wv || !wnk || !wnq || !wnc || !wc) {
                err = "the pack has no blk.1.ple_* tensors, so the PLE cannot be wired";
                fprintf(stderr, "ls-worker-strata: %s\n", err.c_str());
                return false;
            }
            if (!wk->quantized()) {
                ss.ple.w.key_bf16 = (const uint16_t*) wk->data;
            } else if (wk->data != nullptr) {
                ss.ple.w.key_codes = (const uint8_t*) wk->data;
                ss.ple.w.key_scales = (const float*) ((const uint8_t*) wk->data + wk->codes_bytes);
            }
            ss.ple.w.value_bf16 = (const uint16_t*) wv->data;
            ss.ple.w.norm_key = (const float*) wnk->data;
            ss.ple.w.norm_query = (const float*) wnq->data;
            ss.ple.w.norm_conv = (const float*) wnc->data;
            const bool f16 = wc->kind == strata::core::WeightKind::F16InF32 ||
                             (wc->kind == strata::core::WeightKind::Verbatim && wc->code_bits == 0);
            if (!f16 || wc->bytes != (uint64_t) wc->elements * 2) {
                err = "blk.1.ple_conv1d.weight is not stored as F16; the PLE conv1d kernel reads F16";
                fprintf(stderr, "ls-worker-strata: %s\n", err.c_str());
                return false;
            }
            ss.ple.w.conv1d_f16 = (const uint16_t*) wc->data;
            // The model file's own PLE hash constants replace the artifact
            // defaults when it carries them (generate.cpp reads the same
            // three arrays off the --native shard's metadata).
            ss.ple.consts = strata::kernels::ple_artifact_consts();
            if (!shards.empty()) {
                strata::GgufFile pg(shards.front());
                const std::string p = std::string(strata::model_family_arch(g.family)) + ".";
                auto arr = [&](const char * k, std::vector<uint64_t> & out) {
                    const strata::MetaValue * v = pg.get(p + k);
                    if (v == nullptr || v->type != strata::MetaType::ARRAY) return false;
                    for (const strata::MetaValue & e : v->items) out.push_back(e.u);
                    return true;
                };
                std::vector<uint64_t> pm, pv, po;
                const bool a1 = arr("ple.layer_multipliers", pm),
                           a2 = arr("ple.head_vocab_sizes", pv),
                           a3 = arr("ple.head_offsets", po);
                if (a1 || a2 || a3) {
                    if (!(a1 && a2 && a3) ||
                        !strata::kernels::ple_consts_from_arrays(pm, pv, po, 0, ss.ple.consts, err)) {
                        fprintf(stderr, "ls-worker-strata: the model file's PLE hash constants are not usable: %s\n",
                                (a1 && a2 && a3) ? err.c_str() : "one of the three arrays is missing");
                        return false;
                    }
                }
            }
            for (int h = 0; h < strata::kernels::PLE_N_HEADS; ++h) {
                if (ss.ple.consts.offset[h] + ss.ple.consts.vocab[h] > ple_table.rows()) {
                    err = "ple consts reach past the table rows (wrong --ple-gguf?)";
                    fprintf(stderr, "ls-worker-strata: %s\n", err.c_str());
                    return false;
                }
            }
            ss.ple.table = &ple_table;
            ss.ple.token = &ss.ple_token;
            ss.ple.prev = ss.ple_prev;
            ss.ple.hist = ss.ple_hist;
            ple_emb_host.assign((size_t) strata::kernels::NG_N_EMBD, 0.0f);
            if (cudaMalloc(&ple_emb_dev, (size_t) strata::kernels::NG_N_EMBD * 4) != cudaSuccess ||
                cudaMalloc(&ple_scratch, strata::core::ple_run_scratch_bytes()) != cudaSuccess) {
                err = "ple device buffers cudaMalloc failed";
                fprintf(stderr, "ls-worker-strata: %s\n", err.c_str());
                return false;
            }
            ss.ple.emb_host = ple_emb_host.data();
            ss.ple.emb_dev = ple_emb_dev;
            ss.ple.scratch = ple_scratch;
            if (!ss.ple.ready()) {
                err = "ple wiring incomplete (ready() false)";
                fprintf(stderr, "ls-worker-strata: %s\n", err.c_str());
                return false;
            }
        }

        // ---- stage hand-off rows, device-visible mapped pinned memory
        const uint64_t hb_bytes = (uint64_t) max_t * (uint64_t) wire_d * 4;
        if (lo > 0 &&
            cudaHostAlloc(&hand_in, hb_bytes,
                          cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            err = "hand-off in alloc failed"; return false;
        }
        if (hi < n_layers &&
            cudaHostAlloc(&hand_out, hb_bytes,
                          cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            err = "hand-off out alloc failed"; return false;
        }
        ver.set_stage(lo, hi, hand_in, hand_out);
        dummy_ids.assign((size_t) max_t, 0);
        // The expert tier as all-misses: d_res is a device table of -1s (the
        // CPU pool serves every expert), blob is the per-expert blob size.
        // Verifier::init only insists the tier exists, not that it hits.
        strata::core::VerifyHits hits{};
        const size_t n_res = (size_t) g.n_layers * (size_t) g.n_expert;
        int32_t* d_res = nullptr;
        if (cudaMalloc(&d_res, n_res * sizeof(int32_t)) != cudaSuccess ||
            cudaMemset(d_res, 0xFF, n_res * sizeof(int32_t)) != cudaSuccess) {
            err = "expert residency table alloc failed";
            fprintf(stderr, "ls-worker-strata: %s\n", err.c_str());
            return false;
        }
        hits.d_res = d_res;
        hits.h_res = host_res.data();
        hits.blob = (int64_t) strata::kernels::cpu::expert_layout().max_blob;
        if (hits.blob <= 0) hits.blob = 1;
        if (!ver.init(wt, g, ss, hits,
                      head.loaded() ? &head : nullptr, max_t, err)) {
            fprintf(stderr, "ls-worker-strata: verifier init: %s\n", err.c_str());
            return false;
        }
#ifdef HAVE_STRATA_LS
        // BINDING: strata-ls-porting.txt — the window graph is captured per
        // sub-block (parts 1..5) instead of whole layers; lo == hi with
        // parts == 3 is the norm-tail stage (head only).
        strata_ls_set_parts(ver, parts);
#else
        (void) parts;
#endif
        ok = true;
        return true;
#else
        (void) pack_dir; (void) native_gguf; (void) lo; (void) hi;
        (void) first; (void) last; (void) parts; (void) n_ctx; (void) threads;
        (void) main_gpu;
        die("built without the Strata engine SDK (set STRATA_SRC)");
        return false;
#endif
    }

    // One window of T tokens (T <= max_t) starting at absolute position pos0.
    // `toks` are the token ids; a non-first stage passes dummy ids (Strata
    // stages a row per token even when the window never embeds them).
    bool run(int T, const int32_t * toks, int64_t pos0, int32_t * out) {
#if LS_STRATA_ENGINE
        return ver.run(T, toks, pos0, &LsStrata::ls_pool, &disp, out, err);
#else
        (void) T; (void) toks; (void) pos0; (void) out;
        die("no engine");
        return false;
#endif
    }

    // Keep the first n_keep (1..last_T) tokens of the last window.
    bool commit(int n_keep) {
#if LS_STRATA_ENGINE
        return ver.commit(n_keep, err);
#else
        (void) n_keep; die("no engine"); return false;
#endif
    }

    // Row `t` of the last window's head logits (n_vocab floats) to host.
    bool copy_logits(int t, float * host) {
#if LS_STRATA_ENGINE
        return ver.copy_logits(t, host);
#else
        (void) t; (void) host; die("no engine"); return false;
#endif
    }

    // The expert dispatch latch: a source failure inside a pool call surfaces
    // here (the pool signature has no error channel).
    bool disp_failed() {
#if LS_STRATA_ENGINE
        if (disp.failed) {
            fprintf(stderr, "ls-worker-strata: expert dispatch failed at layer %lld expert %lld: %s\n",
                    (long long) disp.fail_layer, (long long) disp.fail_expert,
                    disp.fail != nullptr ? disp.fail : "?");
            return true;
        }
        return false;
#else
        return false;
#endif
    }
};

int main(int argc, char ** argv) {
    std::string model_path, native_path, ple_path, session, chan_in, chan_out, ready_file, report;
    int lo = -1, hi = -1;
    bool first = false, last = false;
    int parts = 0; // 0=all 1=attn(mixer) 2=mlp 3=norm tail 4=shared_expert 5=routed_experts
    bool hop_mode = false;
    std::string chan_tok, chan_out2, chan_kv, chan_kv_in, loaded_file;
    int n_ctx = 16384, n_threads = 0, main_gpu = 0;
    int n_rs_seq = 32; // accepted for CLI parity; Strata commits per window

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto need = [&](const char * k) -> const char * {
            if (i + 1 >= argc) die(k);
            return argv[++i];
        };
        if      (a == "--model")      model_path = need("--model");
        else if (a == "--native")     native_path = need("--native");
        else if (a == "--ple-gguf")   ple_path = need("--ple-gguf");
        else if (a == "--layers") {   const char * l = need("--layers");
                                      if (sscanf(l, "%d:%d", &lo, &hi) != 2) die("--layers lo:hi"); }
        else if (a == "--lo")         lo = atoi(need("--lo"));
        else if (a == "--hi")         hi = atoi(need("--hi"));
        else if (a == "--first")      first = true;
        else if (a == "--last")       last = true;
        else if (a == "--hop")        hop_mode = true;
        else if (a == "--chan-tok" && i + 1 < argc) chan_tok = argv[++i];
        else if (a == "--chan-out2" && i + 1 < argc) chan_out2 = argv[++i];
        else if (a == "--chan-kv" && i + 1 < argc) chan_kv = argv[++i];
        else if (a == "--chan-kv-in" && i + 1 < argc) chan_kv_in = argv[++i];
        else if (a == "--loaded-file" && i + 1 < argc) loaded_file = argv[++i];
        else if (a == "--parts" && i + 1 < argc) {
            std::string v = argv[++i];
            if (v == "all")                  parts = 0;
            else if (v == "attn")            parts = 1;
            else if (v == "mlp")             parts = 2;
            else if (v == "norm")            parts = 3;
            else if (v == "shared_expert")   parts = 4;
            else if (v == "routed_experts")  parts = 5;
            else die("--parts must be all|attn|mlp|norm|shared_expert|routed_experts");
        }
        else if (a == "--session")    session = need("--session");
        else if (a == "--chan-in")    chan_in = need("--chan-in");
        else if (a == "--chan-out")   chan_out = need("--chan-out");
        else if (a == "--ready-file") ready_file = need("--ready-file");
        else if (a == "--report")     report = need("--report");
        else if (a == "--n-ctx")      n_ctx = atoi(need("--n-ctx"));
        else if (a == "--n-rs-seq")   n_rs_seq = atoi(need("--n-rs-seq"));
        else if (a == "--threads")    n_threads = atoi(need("--threads"));
        else if (a == "--n-gpu-layers") { (void) atoi(need("--n-gpu-layers")); } // N/A: Strata splits by stage
        else if (a == "--main-gpu")   main_gpu = atoi(need("--main-gpu"));
        else if (a == "--capabilities") { print_capabilities(); return 0; }
        else die("unknown arg");
    }
    if (model_path.empty() || session.empty() || lo < 0)
        die("required: --model --session --layers lo:hi (or --lo N --hi N)");
    (void) n_rs_seq;

    // What this build can actually serve.
    if (hop_mode) die("--hop component mode requires the strata_ls patch");
    if (!chan_tok.empty() || !chan_out2.empty())
        die("--chan-tok/--chan-out2 are component-mode channels (strata_ls patch)");
    if (parts == 3 && lo != hi)
        die("--parts norm requires lo == hi (a norm-tail stage owns no layers)");
    if (lo == hi && parts != 3 && parts != 0)
        die("empty layer range is only legal as a norm-tail stage (--parts norm)");
#ifdef HAVE_STRATA_LS
    if (parts != 0 && !(parts == 3 && lo == hi) && (hi >= 0 && hi <= lo))
        die("--parts component split needs a non-empty layer range");
#else
    if (parts != 0) die("--parts requires strata_ls_set_parts (strata_ls patch)");
    if (!chan_kv.empty() || !chan_kv_in.empty())
        die("--chan-kv/--chan-kv-in require strata_ls_kv_* (strata_ls patch)");
#endif
    if (first && lo != 0) die("--first stage must own layer 0");

    LsStrata eng;
    if (!eng.open(model_path.c_str(),
                  native_path.empty() ? nullptr : native_path.c_str(),
                  ple_path.empty() ? nullptr : ple_path.c_str(),
                  lo, hi, first, last, parts, n_ctx, n_threads, main_gpu))
        die("engine open failed");
    if (hi < 0) hi = (int) eng.n_layers;

    fprintf(stderr, "ls-worker-strata: model=%s layers=%d:%d wire_d=%lld n_vocab=%lld max_t=%d\n",
            model_path.c_str(), lo, hi, (long long) eng.wire_d,
            (long long) eng.n_vocab, eng.max_t);

    char p_in[LSP1_PATH_MAX], p_out[LSP1_PATH_MAX];
    lsp1_channel_path(p_in, session.c_str(), chan_in.c_str());
    lsp1_channel_path(p_out, session.c_str(), chan_out.c_str());
    lsp1_channel * in = lsp1_channel_open(p_in, false, 300.0);
    lsp1_channel * out = lsp1_channel_open(p_out, false, 300.0);
    if (!in || !out) die("channel open failed");
    [[maybe_unused]] lsp1_channel * kv_out = nullptr;
    [[maybe_unused]] lsp1_channel * kv_in = nullptr;
#ifdef HAVE_STRATA_LS
    if (!chan_kv.empty()) {
        char p[LSP1_PATH_MAX];
        lsp1_channel_path(p, session.c_str(), chan_kv.c_str());
        kv_out = lsp1_channel_open(p, false, 300.0);
        if (!kv_out) die("chan-kv open failed");
    }
    if (!chan_kv_in.empty()) {
        char p[LSP1_PATH_MAX];
        lsp1_channel_path(p, session.c_str(), chan_kv_in.c_str());
        kv_in = lsp1_channel_open(p, true, 600.0);
        if (!kv_in) die("chan-kv-in open failed");
    }
#endif

    if (!ready_file.empty()) {
        FILE * f = fopen(ready_file.c_str(), "w");
        if (f) { fputc('1', f); fclose(f); }
    }

    // Window commit bookkeeping: run() leaves the last window tentative; it is
    // committed (Verifier::commit) lazily — before the next window, at a COMMIT
    // record (which may shrink it), or on exit.
    int64_t pos = 0;
    int pending_t = 0;              // tokens of the last, still tentative window
    const bool dbg = getenv("LS_DEBUG") != nullptr;

#ifdef HAVE_STRATA_LS
    // kv-in: decode side of the phase split — consume 2 records per QSA layer
    // ([n_kv,n_pos,hd] bf16 K then V), import into the cache, then resume
    // decode at pos = n_pos. Mirrors the llamacpp worker's import loop.
    if (kv_in) {
        if (!loaded_file.empty()) {
            FILE * f = fopen(loaded_file.c_str(), "w");
            if (f) { fputc('1', f); fclose(f); }
        }
        std::vector<uint16_t> kbuf, vbuf;
        std::vector<float> kf, vf;
        uint32_t shape[3], flags;
        std::vector<uint8_t> kvb(lsp1_channel_capacity(kv_in));
        for (int64_t il = 0; il < eng.n_layers; il++) {
            int32_t n_kv = 0, n_pos = 0, hd = 0;
            // BINDING: strata-ls-porting.txt — returns >0 only for the
            // stage's QSA layers; other layer kinds carry no KV records.
            if (strata_ls_kv_shape(eng.ver, (int32_t) il, &n_kv, &n_pos, &hd) <= 0)
                continue;
            uint32_t kdims[3] = { 0, 0, 0 };
            for (int kv = 0; kv < 2; kv++) {
                int rc = lsp1_consume(kv_in, kvb.data(), kvb.size(), shape, &flags, 600.0);
                if (rc <= 0) die("kv-in consume timeout");
                uint32_t dims[3] = { 0, 0, 0 };
                int nd = 0;
                for (int d = 0; d < 3; d++) if (shape[d]) dims[nd++] = shape[d];
                if (nd < 2) die("kv-in record rank < 2");
                if (dims[0] != (uint32_t) n_kv) die("kv head count mismatch");
                const int np   = (int) dims[1];
                const int hd_r = nd > 2 ? (int) dims[2] : 1;
                const size_t n = (size_t) n_kv * np * hd_r;
                const size_t wire_n = (size_t) dims[0] * dims[1] * dims[2];
                if (wire_n != n) die("kv-in record size mismatch");
                if (kv == 0) {
                    kdims[0] = dims[0]; kdims[1] = dims[1]; kdims[2] = dims[2];
                    kbuf.resize(n); kf.resize(n);
                    memcpy(kbuf.data(), kvb.data(), n * 2);
                    pos = np;
                } else {
                    if (dims[0] != kdims[0] || dims[1] != kdims[1] ||
                        dims[2] != kdims[2]) die("kv-in V shape != K shape");
                    vbuf.resize(n); vf.resize(n);
                    memcpy(vbuf.data(), kvb.data(), n * 2);
                }
            }
            for (size_t i = 0; i < kf.size(); i++) kf[i] = bf16_to_f32(kbuf[i]);
            for (size_t i = 0; i < vf.size(); i++) vf[i] = bf16_to_f32(vbuf[i]);
            if (strata_ls_kv_write(eng.ver, (int32_t) il, kf.data(), vf.data(),
                                   (int32_t) pos) != 0)
                die("kv write failed");
        }
        lsp1_consume(kv_in, kvb.data(), kvb.size(), shape, &flags, 60.0);
        fprintf(stderr, "ls-worker-strata: imported kv, pos=%lld\n", (long long) pos);
    }
#endif

    auto flush_pending = [&]() {
        if (pending_t > 0) {
            if (!eng.commit(pending_t)) die("commit failed");
            pending_t = 0;
        }
    };

    std::vector<uint8_t> buf;
    std::vector<float> h_out;
    std::vector<int32_t> toks((size_t) (eng.max_t > 0 ? eng.max_t : 1)), vtoks;
    std::vector<float> logits;
    for (;;) {
        uint32_t shape[3], flags;
        if (buf.size() < lsp1_channel_capacity(in))
            buf.resize(lsp1_channel_capacity(in));
        int rc = lsp1_consume(in, buf.data(), buf.size(), shape, &flags, 600.0);
        if (rc <= 0) die("consume timeout");
        bool pending_end = !!(flags & LSP1_END_OF_SESSION);

        if (flags & LSP1_COMMIT) {
            // spec-decode trim: drop the last n_trim ingested positions.
            // Expressible only inside the still-tentative last window —
            // Verifier::commit keeps a prefix of it. A deeper trim needs
            // strata_ls_seq_rm over the committed tail (patch).
            uint64_t nb = 1;
            for (int i = 0; i < 3; i++)
                if (shape[i]) nb *= shape[i];
            nb *= lsp1_channel_dtype_size(in);
            if (nb < 4) die("commit payload < 4 bytes");
            const uint32_t n_trim = *(const uint32_t *) buf.data();
            if (n_trim == 0) {
                flush_pending();
            } else {
                if (n_trim > (uint32_t) pending_t)
                    die("commit trim crosses a committed window (needs strata_ls_seq_rm)");
                const int n_keep = pending_t - (int) n_trim;
                if (n_keep < 1) die("commit trims the whole last window");
                if (!eng.commit(n_keep)) die("commit failed");
                pending_t = 0;
                pos -= (int64_t) n_trim;
            }
            if (dbg) fprintf(stderr, "COMMIT trim=%u pos=%lld\n",
                             n_trim, (long long) pos);
            if (pending_end) break;
            continue; /* control op: emit nothing */
        }

        if (flags & LSP1_DRAFT) {
            // spec-decode drafting: payload u32 {anchor, K}; run K greedy
            // single-token windows and emit the K proposed ids. Whole-model
            // workers only, mirroring the llamacpp draft arm.
            if (!(first && last))
                die("draft op requires --first --last");
            uint64_t nb = 1;
            for (int i = 0; i < 3; i++)
                if (shape[i]) nb *= shape[i];
            nb *= lsp1_channel_dtype_size(in);
            if (nb < 8) die("draft payload < 8 bytes");
            const uint32_t anchor = ((const uint32_t *) buf.data())[0];
            const uint32_t K = ((const uint32_t *) buf.data())[1];
            if (K == 0 || K > 512) die("bad draft K");
            std::vector<uint32_t> out_toks(K);
            int32_t cur = (int32_t) anchor;
            for (uint32_t i = 0; i < K; i++) {
                flush_pending();
                int32_t one = -1;
                auto _d0 = std::chrono::steady_clock::now();
                if (!eng.run(1, &cur, pos, &one)) die("draft run failed");
                // a one-token window self-commits; no pending entry
                pos += 1;
                out_toks[i] = (uint32_t) one;
                cur = one;
                if (dbg)
                    fprintf(stderr, "draft %u/%u %.2fms pos=%lld\n", i + 1, K,
                            std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - _d0).count(),
                            (long long) pos);
            }
            uint32_t dshape[3] = { 1, K, 1 };
            lsp1_produce(out, out_toks.data(), (uint64_t) K * 4, dshape,
                         flags & ~(LSP1_END_OF_SESSION | LSP1_DRAFT),
                         pending_end);
            if (pending_end) break;
            continue;
        }

        const int S = (int) (shape[1] ? shape[1] : shape[0]);
        if (dbg)
            fprintf(stderr, "IN shape=[%u,%u,%u]\n", shape[0], shape[1], shape[2]);

        // Chunk the record into verify windows of at most max_t rows.
        if (!first) {
            if (shape[2] != (uint32_t) eng.wire_d)
                die("hidden record width is not the stage hand-off size "
                    "(hc*n_embd + n_embd + hc per token)");
        }
        if (!last)
            h_out.resize((size_t) S * (size_t) eng.wire_d);
        if (last) vtoks.resize((size_t) S);
        const bool verify_rows = last && (flags & LSP1_VERIFY);

        for (int off = 0; off < S; off += eng.max_t) {
            const int T = std::min(eng.max_t, S - off);
            flush_pending();
            int32_t * ids = nullptr;
#if LS_STRATA_ENGINE
            if (first) {
                ids = (int32_t *) (buf.data() + (size_t) off * 4);
            } else {
                // stage the hand-off rows [R|bo|inj] per token, then run
                memcpy(eng.hand_in, buf.data() + (size_t) off * (size_t) eng.wire_d * 4,
                       (size_t) T * (size_t) eng.wire_d * 4);
                ids = eng.dummy_ids.data();
            }
#endif
            auto _t0 = std::chrono::steady_clock::now();
            if (!eng.run(T, ids, pos, toks.data())) die("window run failed");
            if (eng.disp_failed()) die("expert dispatch failed");
            pos += T;
            pending_t = T;
            if (dbg)
                fprintf(stderr, "COMPUTE T=%d %.2fms pos=%lld\n", T,
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - _t0).count(),
                        (long long) pos);

            if (last) {
                for (int t = 0; t < T; t++) vtoks[(size_t) off + t] = toks[t];
            } else {
#if LS_STRATA_ENGINE
                memcpy(h_out.data() + (size_t) off * (size_t) eng.wire_d,
                       eng.hand_out, (size_t) T * (size_t) eng.wire_d * 4);
#endif
            }
        }

        if (last) {
            if (verify_rows) {
                // specsplit verify: one argmax per position, (1,S,1) u32.
                std::vector<uint32_t> rows((size_t) S);
                for (int i = 0; i < S; i++) rows[i] = (uint32_t) vtoks[i];
                uint32_t vshape[3] = { 1, (uint32_t) S, 1 };
                lsp1_produce(out, rows.data(), (uint64_t) S * 4, vshape,
                             flags & ~LSP1_END_OF_SESSION, pending_end);
            } else {
                uint32_t tok = (uint32_t) vtoks[S - 1];
                uint32_t oshape[3] = { 1, 1, 1 };
                lsp1_produce(out, &tok, sizeof tok, oshape,
                             flags & ~LSP1_END_OF_SESSION, pending_end);
            }
            if (flags & LSP1_SEND_LOGITS) {
                static std::vector<uint16_t> hbuf;
                if (verify_rows) {
                    // worker_mlx parity: per-position top1-top2 gap, fp16 —
                    // for the last window's rows (the only logits readable).
                    hbuf.resize((size_t) pending_t);
                    logits.resize((size_t) eng.n_vocab);
                    for (int t = 0; t < pending_t; t++) {
                        if (!eng.copy_logits(t, logits.data()))
                            die("copy_logits failed");
                        const int32_t best = vtoks[(size_t) S - pending_t + t];
                        const float top1 = logits[best];
                        float top2 = -1e30f;
                        for (int64_t v = 0; v < eng.n_vocab; v++)
                            if (v != (int64_t) best && logits[v] > top2)
                                top2 = logits[v];
                        hbuf[t] = f32_to_f16(top1 - top2);
                    }
                    uint32_t gshape[3] = { 1, (uint32_t) pending_t, 1 };
                    lsp1_produce(out, hbuf.data(), (uint64_t) pending_t * 2,
                                 gshape, 0, false);
                } else {
                    logits.resize((size_t) eng.n_vocab);
                    if (!eng.copy_logits(pending_t - 1, logits.data()))
                        die("copy_logits failed");
                    hbuf.resize((size_t) eng.n_vocab);
                    for (int64_t i = 0; i < eng.n_vocab; i++)
                        hbuf[i] = f32_to_f16(logits[i]);
                    uint32_t lshape[3] = { 1, 1, (uint32_t) eng.n_vocab };
                    lsp1_produce(out, hbuf.data(), (uint64_t) eng.n_vocab * 2,
                                 lshape, 0, false);
                }
            }
        } else {
            uint32_t oshape[3] = { 1, (uint32_t) S, (uint32_t) eng.wire_d };
            lsp1_produce(out, h_out.data(), h_out.size() * 4, oshape,
                         flags & ~LSP1_END_OF_SESSION, pending_end);
        }
        if (flags & LSP1_EXPORT_KV) {
#ifdef HAVE_STRATA_LS
            // BINDING: strata-ls-porting.txt — QSA layers' K/V stream as
            // [n_kv,n_pos,hd] bf16 records (K then V per layer, layer order),
            // then an EOS sentinel. Mirrors worker_mlx's --chan-kv export.
            if (!kv_out) die("EXPORT_KV without --chan-kv");
            std::vector<float> kvf, vvf;
            std::vector<uint16_t> kvb;
            int n_exported = 0;
            for (int64_t il = lo; il < hi; il++) {
                int32_t n_kv = 0, n_pos = 0, hd = 0;
                if (strata_ls_kv_shape(eng.ver, (int32_t) il, &n_kv, &n_pos, &hd) <= 0)
                    continue;   // GDN layers carry no KV records
                kvf.resize((size_t) n_kv * n_pos * hd);
                vvf.resize((size_t) n_kv * n_pos * hd);
                kvb.resize((size_t) n_kv * n_pos * hd);
                if (strata_ls_kv_read(eng.ver, (int32_t) il, kvf.data(), vvf.data()) <= 0)
                    die("kv read failed");
                uint32_t kshape[3] = { (uint32_t) n_kv, (uint32_t) n_pos,
                                       (uint32_t) hd };
                for (size_t e = 0; e < kvb.size(); e++)
                    kvb[e] = f32_to_bf16(kvf[e]);
                lsp1_produce(kv_out, kvb.data(), (uint64_t) kvb.size() * 2,
                             kshape, 0, false);
                for (size_t e = 0; e < kvb.size(); e++)
                    kvb[e] = f32_to_bf16(vvf[e]);
                lsp1_produce(kv_out, kvb.data(), (uint64_t) kvb.size() * 2,
                             kshape, 0, false);
                n_exported++;
            }
            uint16_t eos = 0;
            uint32_t eshape[3] = { 1, 0, 0 };
            lsp1_produce(kv_out, &eos, 2, eshape, LSP1_END_OF_SESSION, true);
            fprintf(stderr, "ls-worker-strata: kv exported %d layers\n", n_exported);
            if (last)
                break; // consumer role hands off to the decode stage
#else
            die("EXPORT_KV requires strata_ls_kv_* (strata_ls patch)");
#endif
        }
        if (pending_end) break;
    }

    flush_pending();
    if (!report.empty()) {
        FILE * f = fopen(report.c_str(), "w");
        if (f) {
            fprintf(f, "{\"engine\":\"strata\",\"layers\":[%d,%d],\"pos\":%lld}\n",
                    lo, hi, (long long) pos);
            fclose(f);
        }
    }
    lsp1_channel_close(in);
    lsp1_channel_close(out);
    return 0;
}
