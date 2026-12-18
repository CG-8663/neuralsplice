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
//   * MANAGED on a --first --last worker is one in-process round: the pack's
//     own NextN head (--mtp RT_DIR, Strata's MtpDrafter) proposes after the
//     last committed row, one window verifies [anchor, proposals], and the
//     window keeps the rows up to the first rejection.
//   * COMMIT(0xFFFFFFFF) with RESET starts a new request at position 0.
//
// Engine seam used directly (no patch needed for the core split):
//   strata::core::Verifier::set_stage(lo, hi, handoff_in, handoff_out) +
//   Verifier::run/commit/copy_logits, the SessionState carve
//   (session_bytes/session_init on [lo,hi)), NativeDense's layer-range weight
//   load, FileExpertSource + ExpertPool for the routed MoE experts. With
//   --expert-vram-mib the hottest experts of --expert-profile (every expert
//   when the slots hold them all) live in Strata's ExpertCache and the window
//   computes them on the GPU; the rest stay with the CPU pool.
//
// Component split (parts attn/mlp/shared_expert/routed_experts/norm), KV
// export/import, hop mode and cross-window COMMIT trims need the companion
// patch strata-ls-porting.txt (the strata_ls_* API). Built without it those
// paths die loudly, exactly like the unpatched llama.cpp build.
//
// --capabilities prints the composable capability manifest and exits.

#include "lsp1.h"
#include "ls_strata_worker.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <set>
#include <string>
#include <vector>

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
#    include "strata/core/expert_cache.hpp"
#    include "strata/core/mtp.hpp"
#    include "strata/spec/ubtree.hpp"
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
    printf("cap=routed_experts %s\n",     eng ? "supported (VRAM tier with --expert-vram-mib, CPU pool for the rest)" : "stub");
    printf("cap=norm_tail %s\n",          cap_state(patched));
    printf("cap=kv_export %s\n",          cap_state(patched));
    printf("cap=kv_import %s\n",          cap_state(patched));
    /* Draft claims need a managed receipt (offered/accepted
     * + lossless parity). The NextN managed round is wired (--mtp) and
     * receipted: layer-splice/receipts/strata-managed-mtp-gb10.json. */
    printf("cap=draft %s\n",              eng ? "supported (NextN managed rounds with --mtp; receipt layer-splice/receipts/strata-managed-mtp-gb10.json)" : "stub");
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
    strata::core::ExpertCache xcache;   // the VRAM expert tier (--expert-vram-mib)
    strata::core::MtpDrafter mtp;       // the NextN head (--mtp)
    bool mtp_on = false;
    bool tree_on_ = false;              // run_tree/commit_tree usable (PLE precondition)
    float * tree_R_ = nullptr;          // gathered accepted-path residuals (kMaxT rows)
    bool mtp_tree_rows_ = false;        // tree_R_ holds the live tail's residuals
    FILE * act_file = nullptr;          // LS_STRATA_ACT_DUMP: raw fp32 h rows
    std::vector<int32_t> host_res;
    void * arena = nullptr;       // canonical dense-weight arena (device)
    void * sbuf = nullptr;        // session carve (device)
    strata::kernels::PleTable ple_table;
    std::vector<float> ple_emb_host;
    float * ple_emb_dev = nullptr;
    float * ple_scratch = nullptr;
    cudaStream_t cs = nullptr;
#endif
    float * hand_in = nullptr;    // mapped pinned stage-in rows
    float * hand_out = nullptr;   // mapped pinned stage-out rows
    std::vector<int32_t> dummy_ids;
    int64_t wire_d = 0;           // floats per hand-off row (= D on the wire)
    int64_t n_vocab = 0;
    int64_t n_layers = 0;
    int max_t = 0;                // verify-window row cap
    std::vector<int32_t> eog_ids; // sorted (--eog)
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
    // mtp_dir: optional NextN runtime (tools/mtp_rt.py) for managed rounds.
    // expert_vram_mib / expert_profile: the VRAM expert tier and its fill order.
    bool open(const char * pack_dir, const char * native_gguf,
              const char * ple_gguf, const char * mtp_dir,
              int64_t expert_vram_mib, const char * expert_profile,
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

        // ---- the NextN head: loaded before the expert tier takes the VRAM
        // (generate.cpp's order); it drafts for the whole model only.
        if (mtp_dir != nullptr && mtp_dir[0] != '\0') {
            if (!(first && last) || shards.empty()) {
                err = "--mtp drafts for the whole model: it needs --first --last and --native";
                fprintf(stderr, "ls-worker-strata: %s\n", err.c_str());
                return false;
            }
            if (!mtp.load(mtp_dir, g, ss, strata::kernels::kVerifyMaxT, err)) {
                fprintf(stderr, "ls-worker-strata: mtp load: %s\n", err.c_str());
                return false;
            }
            mtp_on = true;
        }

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
        // ---- the expert tier. Without --expert-vram-mib every expert is a
        // miss the CPU pool serves. With it, the slots take the profile's
        // hottest experts (generate.cpp's R4.2e fill, no eviction), or every
        // expert when they all fit; host_res records which, and the window
        // computes those on the GPU while the pool leaves their rows at zero.
        strata::core::VerifyHits hits{};
        hits.blob = (int64_t) strata::kernels::cpu::expert_layout().max_blob;
        if (hits.blob <= 0) hits.blob = 1;
        if (expert_vram_mib > 0) {
            const int64_t n_all = g.n_layers * g.n_expert;
            const int64_t n_slots = std::min<int64_t>((expert_vram_mib << 20) / hits.blob, n_all);
            std::vector<std::pair<int32_t, int32_t>> profile;
            int64_t pslots = 0;
            if (expert_profile != nullptr && expert_profile[0] != '\0' &&
                !strata::core::read_expert_profile(expert_profile, g.n_layers, g.n_expert, profile, pslots, err)) {
                fprintf(stderr, "ls-worker-strata: expert profile: %s\n", err.c_str());
                return false;
            }
            if (profile.empty()) {
                if (n_slots < n_all) {
                    err = "--expert-vram-mib holds " + std::to_string(n_slots) + " of " + std::to_string(n_all) +
                          " experts: name the hot ones with --expert-profile";
                    fprintf(stderr, "ls-worker-strata: %s\n", err.c_str());
                    return false;
                }
                for (int64_t l = 0; l < g.n_layers; ++l)
                    for (int64_t e = 0; e < g.n_expert; ++e) profile.emplace_back((int32_t) l, (int32_t) e);
            }
            if (n_slots <= 0 || !xcache.open(n_slots, g.n_layers, g.n_expert, hits.blob, err)) {
                fprintf(stderr, "ls-worker-strata: expert cache: %s\n", n_slots <= 0 ? "no slot fits" : err.c_str());
                return false;
            }
            for (const auto & [l, e] : profile) {
                const int32_t slot = xcache.admit(l, e);
                if (slot == strata::core::kNotResident) break;
                const uint8_t * b = src.blob_stable(l, e);
                if (b == nullptr || !xcache.fill_slot_blocking(slot, b, err,
                        (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(l))) {
                    fprintf(stderr, "ls-worker-strata: expert fill (%d,%d): %s\n", l, e, err.c_str());
                    return false;
                }
                host_res[(size_t) l * (size_t) g.n_expert + (size_t) e] = slot;
            }
            hits.cache_base = xcache.device_slot(0);
            hits.slot_off = xcache.slot_offsets();
            hits.n_slots = xcache.slots();
            fprintf(stderr, "ls-worker-strata: %lld of %lld experts in VRAM (%.2f GiB)\n",
                    (long long) xcache.resident(), (long long) n_all, xcache.gib());
        }
        const size_t n_res = host_res.size();
        int32_t* d_res = nullptr;
        if (cudaMalloc(&d_res, n_res * sizeof(int32_t)) != cudaSuccess ||
            cudaMemcpy(d_res, host_res.data(), n_res * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaStreamSynchronize(nullptr) != cudaSuccess) {
            err = "expert residency table alloc failed";
            fprintf(stderr, "ls-worker-strata: %s\n", err.c_str());
            return false;
        }
        hits.d_res = d_res;
        hits.h_res = host_res.data();
        if (!ver.init(wt, g, ss, hits,
                      head.loaded() ? &head : nullptr, max_t, err)) {
            fprintf(stderr, "ls-worker-strata: verifier init: %s\n", err.c_str());
            return false;
        }
        if (mtp_on && !mtp.bind(wt, &head, ver.final_R_all(), err)) {
            fprintf(stderr, "ls-worker-strata: mtp bind: %s\n", err.c_str());
            return false;
        }
        // run_tree/commit_tree need the same PLE-key precondition generate
        // checks (BF16 or native key + BF16 value); anything else falls back
        // to linear managed rounds.
        tree_on_ = !(ss.ple.ready() &&
            ((ss.ple.w.key_bf16 == nullptr && ss.ple.w.key_native_data == nullptr) ||
             ss.ple.w.value_bf16 == nullptr));
        if (mtp_on && tree_on_ && tree_R_ == nullptr) {
            const int64_t hcn = g.hc * g.n_embd;
            if (cudaMalloc(&tree_R_,
                           (size_t) strata::spec::TreePlan::kMaxT * (size_t) hcn * sizeof(float)) != cudaSuccess) {
                fprintf(stderr, "ls-worker-strata: tree residual buffer alloc failed\n");
                return false;
            }
        }
        // LS_STRATA_ACT_DUMP=path: append every window's lm_head inputs
        // (head_mixed_, n_embd fp32 per row) as raw fp32 rows — the
        // --activations capture format merlin_build consumes.
        if (const char * ad = getenv("LS_STRATA_ACT_DUMP"); ad != nullptr && ad[0] != '\0' && head.loaded()) {
            act_file = fopen(ad, "wb");
            if (act_file == nullptr)
                fprintf(stderr, "ls-worker-strata: act dump open failed: %s\n", ad);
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
        (void) pack_dir; (void) native_gguf; (void) ple_gguf; (void) mtp_dir; (void) lo; (void) hi;
        (void) expert_vram_mib; (void) expert_profile;
        (void) first; (void) last; (void) parts; (void) n_ctx; (void) threads;
        (void) main_gpu;
        die("built without the Strata engine SDK (set STRATA_SRC)");
        return false;
#endif
    }

    // Dump the window's lm_head inputs (head_mixed_, T rows of n_embd
    // fp32) for the --activations basis capture. Device is idle here:
    // run()/run_tree() only return after their host argmax copy.
    void act_dump_rows(int T) {
#if LS_STRATA_ENGINE
        if (act_file == nullptr || T <= 0) return;
        const float * h = ver.head_mixed_all();
        if (h == nullptr) return;
        const size_t n = (size_t) T * (size_t) g.n_embd;
        std::vector<float> buf(n);
        if (cudaMemcpy(buf.data(), h, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            return;
        fwrite(buf.data(), sizeof(float), n, act_file);
        fflush(act_file);
#endif
    }

    // One window of T tokens (T <= max_t) starting at absolute position pos0.
    // `toks` are the token ids; a non-first stage passes dummy ids (Strata
    // stages a row per token even when the window never embeds them).
    bool run(int T, const int32_t * toks, int64_t pos0, int32_t * out) {
#if LS_STRATA_ENGINE
        mtp_tree_rows_ = false;   // a new window invalidates gathered path rows
        const bool ok = ver.run(T, toks, pos0, &LsStrata::ls_pool, &disp, out, err);
        if (ok) act_dump_rows(T);
        return ok;
#else
        (void) T; (void) toks; (void) pos0; (void) out;
        die("no engine");
        return false;
#endif
    }

    // Tree-verify seam for spec_tree.h proposals (ls_has_tree):
    // tree_cap is the largest window the engine will run at pos0 —
    // min(kMaxT, max_t, QSA exact cap). tree_run converts the proposal to
    // a strata::spec::TreePlan (nodes[] order IS a valid parent-before-
    // child order) and runs it; tree_sync gathers the accepted path's
    // residual rows for the NextN head; tree_commit keeps the path prefix.
    int tree_cap(int64_t pos0, int want) const {
#if LS_STRATA_ENGINE
        if (!tree_on_) return 0;
        const int64_t qsa_cap = g.idx_top_k > 0
            ? (int64_t) g.idx_top_k + (int64_t) g.idx_block - 1 : 0;
        return strata::spec::ubtree_exact_qsa_cap(
            pos0, qsa_cap,
            std::min<int>({ want, strata::spec::TreePlan::kMaxT, max_t }));
#else
        (void) pos0; (void) want; return 0;
#endif
    }

    bool tree_run(const SpecTreeProposal & prop, int32_t anchor,
                  int64_t pos0, int32_t * argmax) {
#if LS_STRATA_ENGINE
        mtp_tree_rows_ = false;
        if (prop.n + 1 > (uint32_t) strata::spec::TreePlan::kMaxT) {
            err = "tree proposal exceeds kMaxT";
            return false;
        }
        strata::spec::TreePlan plan{};
        plan.T = (int) prop.n + 1;
        plan.tok[0] = anchor;
        plan.parent[0] = -1;
        plan.depth[0] = 0;
        plan.anc_mask[0] = 0;
        plan.reach[0] = 1.0f;
        for (uint32_t i = 0; i < prop.n; ++i) {
            const int u = (int) i + 1;
            plan.tok[u] = (int32_t) prop.nodes[i].token;
            plan.parent[u] = prop.nodes[i].parent < 0 ? 0 : prop.nodes[i].parent + 1;
            plan.depth[u] = plan.depth[plan.parent[u]] + 1;
            plan.anc_mask[u] = plan.anc_mask[plan.parent[u]] |
                               (1u << plan.parent[u]);
            plan.reach[u] = plan.reach[plan.parent[u]] *
                            std::max(prop.nodes[i].prior, 1e-6f);
        }
        std::vector<int32_t> out((size_t) plan.T);
        const bool ok = ver.run_tree(plan.T, plan, pos0, &LsStrata::ls_pool,
                                     &disp, out.data(), err);
        if (ok) {
            memcpy(argmax, out.data(), (size_t) plan.T * sizeof(int32_t));
            act_dump_rows(plan.T);
        }
        return ok;
#else
        (void) prop; (void) anchor; (void) pos0; (void) argmax;
        die("no engine");
        return false;
#endif
    }

    // Gather the accepted path's final residuals into tree_R_ (plan row
    // order -> contiguous committed order) for the NextN head's catch-up.
    // path[] is proposal-index space (-1 = anchor), n_keep entries.
    bool tree_sync(const int32_t * path, int n_keep) {
#if LS_STRATA_ENGINE
        if (!mtp_on || tree_R_ == nullptr) return true;
        const float * R = ver.final_R_all();
        if (R == nullptr) { err = "tree sync: no residuals"; return false; }
        const int64_t hcn = g.hc * g.n_embd;
        for (int k = 0; k < n_keep; ++k) {
            const int pi = path[k] < 0 ? 0 : path[k] + 1;
            if (cudaMemcpy(tree_R_ + (size_t) k * (size_t) hcn,
                           R + (size_t) pi * (size_t) hcn,
                           (size_t) hcn * sizeof(float),
                           cudaMemcpyDeviceToDevice) != cudaSuccess) {
                err = "tree sync copy failed";
                return false;
            }
        }
        mtp_tree_rows_ = true;
        return true;
#else
        (void) path; (void) n_keep; return true;
#endif
    }

    // Keep the first n_keep entries of the accepted path (proposal-index
    // space, -1 = anchor) — the tree twin of commit(n_keep). Does NOT clear
    // mtp_tree_rows_: the gathered path residuals still serve the NextN
    // head's catch-up until the next window run overwrites them.
    bool tree_commit(const int32_t * path, int n_keep) {
#if LS_STRATA_ENGINE
        std::vector<int32_t> p((size_t) n_keep);
        for (int k = 0; k < n_keep; ++k) p[k] = path[k] < 0 ? 0 : path[k] + 1;
        return ver.commit_tree(p.data(), n_keep, err);
#else
        (void) path; (void) n_keep; die("no engine"); return false;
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

    // A new request: every position goes, as `strata serve` starts a fresh
    // conversation (session_zero, then the stream drains).
    bool reset() {
#if LS_STRATA_ENGINE
        strata::core::session_zero(ss, g, nullptr, cs);
        ss.ple_prev[0] = ss.ple_prev[1] = -1;
        return cudaStreamSynchronize(cs) == cudaSuccess;
#else
        die("no engine");
        return false;
#endif
    }

    bool is_eog(int32_t tok) const {
        return std::binary_search(eog_ids.begin(), eog_ids.end(), tok);
    }

    // The NextN head over the last window: its rows' final residuals are
    // still in the verifier, `next` holds the token after each row. Same
    // calls as generate.cpp's spec loop: prefill for rows the next window
    // overwrites, draft_long from the last committed row for proposals.
    bool mtp_prefill(int T, const int32_t * next, int64_t pos0) {
#if LS_STRATA_ENGINE
        if (!mtp_on) return true;
        // A tree-sourced tail pairs its rows with the gathered path
        // residuals, not the tree-node-indexed final_R_all().
        const float * R = (mtp_tree_rows_ && tree_R_ != nullptr)
                              ? tree_R_ : ver.final_R_all();
        if (!mtp.prefill(R, next, T, pos0, err)) {
            fprintf(stderr, "ls-worker-strata: mtp prefill: %s\n", err.c_str());
            return false;
        }
        return true;
#else
        (void) T; (void) next; (void) pos0;
        return true;
#endif
    }

    int mtp_propose(int T, const int32_t * next, int64_t pos0, int a, uint32_t K, uint32_t * out) {
#if LS_STRATA_ENGINE
        if (!mtp_on) return 0;
        std::vector<int32_t> drafts((size_t) max_t, 0);
        int n = 0;
        mtp.set_max_drafts((int) K);
        mtp.set_source_R((mtp_tree_rows_ && tree_R_ != nullptr) ? tree_R_ : nullptr);
        if (!mtp.draft_long(T, next, pos0, a, drafts.data(), err, nullptr, 0.0f, &n)) {
            fprintf(stderr, "ls-worker-strata: mtp draft: %s\n", err.c_str());
            return -1;
        }
        n = std::min<int>(n, (int) K);
        for (int i = 0; i < n; i++) out[i] = (uint32_t) drafts[(size_t) i];
        return n;
#else
        (void) T; (void) next; (void) pos0; (void) a; (void) K; (void) out;
        return 0;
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
    std::string model_path, native_path, ple_path, mtp_path, expert_profile, session, chan_in, chan_out, ready_file, report;
    int64_t expert_vram_mib = 0;
    std::vector<int32_t> eog_ids;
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
        else if (a == "--mtp")        mtp_path = need("--mtp");
        else if (a == "--expert-vram-mib") expert_vram_mib = atoll(need("--expert-vram-mib"));
        else if (a == "--expert-profile")  expert_profile = need("--expert-profile");
        else if (a == "--eog") {      // comma-separated ids that end a generation
            for (const char * p = need("--eog"); *p; ) {
                char * end = nullptr;
                const long v = strtol(p, &end, 10);
                if (end == p || v < 0) die("--eog takes comma-separated token ids");
                eog_ids.push_back((int32_t) v);
                p = *end == ',' ? end + 1 : end;
                if (*end != ',' && *end != '\0') die("--eog takes comma-separated token ids");
            }
        }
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

    if (last && eog_ids.empty())
        fprintf(stderr, "ls-worker-strata: no --eog: replies never mark an end of generation, so a door "
                        "stops only at max_tokens\n");
    LsStrata eng;
    std::sort(eog_ids.begin(), eog_ids.end());
    eng.eog_ids = eog_ids;
    if (!eng.open(model_path.c_str(),
                  native_path.empty() ? nullptr : native_path.c_str(),
                  ple_path.empty() ? nullptr : ple_path.c_str(),
                  mtp_path.c_str(), expert_vram_mib, expert_profile.c_str(),
                  lo, hi, first, last, parts, n_ctx, n_threads, main_gpu)) {
        if (!eng.err.empty())
            fprintf(stderr, "ls-worker-strata: engine open: %s\n", eng.err.c_str());
        die("engine open failed");
    }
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

    LsStrataServeOpts so;
    so.first = first; so.last = last;
    so.lo = lo; so.hi = hi;
    so.report = report; so.loaded_file = loaded_file;
    int rc = ls_strata_serve(eng, in, out, kv_out, kv_in, so);
    lsp1_channel_close(in);
    lsp1_channel_close(out);
    return rc;
}
