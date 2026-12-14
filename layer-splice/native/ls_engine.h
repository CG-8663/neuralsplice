/* ls_engine.h — backend contract for the generic LayerSplice worker.
 *
 * ls_worker_generic.c owns all LSP1 protocol machinery (mailbox open,
 * consume/produce, hop ping-pong, EOS/SEND_LOGITS/EXPORT_KV flags) and the
 * canonical CLI; an engine backend implements only the component math.
 * This is the matrix's "no engine duplicates IPC or scheduler logic" rule:
 * each adapter is one file implementing these four calls.
 *
 * Semantics (post-residual stream, mirrors worker_mlx.py):
 *   parts codes are the stage's composable cut-point within its owned
 *   layer range (any part of any layer/phase must be a
 *   first-class cut; a backend advertises which of these it serves):
 *     0=all           attn + mlp (+ MoE) — the whole block
 *     1=attn          h += self_attn(input_layernorm(h))   (owns KV)
 *     2=mlp           h += mlp(post_attention_layernorm(h))
 *     3=norm          output_norm + lm_head on every record
 *     4=shared_expert h += shared_expert(post_attention_layernorm(h))
 *                     (MoE models; routed experts stay with another stage)
 *     5=routed_experts h += routed_experts(post_attention_layernorm(h))
 *     6=embed         token ids -> hidden (--first only)
 *     7=lm_head       hidden -> logits/argmax (--last only)
 *   A backend that cannot serve a code fails ls_engine_open with a
 *   named error; the model dir's capability manifest (engine-specific,
 *   e.g. ls_ane.model's `cut_points` line) lists the served set.
 *   --first: input records are token ids [1,S] u32, embedded in-engine.
 *   otherwise: input records are hidden [1,S,D] fp32.
 *   --last (or parts=norm): output is argmax token id [1,1] u32, plus a
 *   trailing [1,1,V] fp16 logits record when flags & LSP1_SEND_LOGITS.
 *   otherwise: output is hidden [1,S,D] fp32.
 */
#ifndef LS_ENGINE_H
#define LS_ENGINE_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ls_engine ls_engine;

/* Model + owned range. parts: the cut-point codes above (0-7).
 * Returns NULL and sets *err on failure. lo==hi is legal only for
 * parts==3 (norm tail). */
ls_engine *ls_engine_open(const char *model_path, int lo, int hi, int parts,
                          bool first, bool last, int n_ctx,
                          const char **err);

/* Hidden size D, vocab V, and the owned layer count (needed before any
 * forward for channel caps and hop depth). */
uint32_t ls_engine_n_embd(const ls_engine *e);
uint32_t ls_engine_n_vocab(const ls_engine *e);
uint32_t ls_engine_n_owned(const ls_engine *e);

/* Optional tail vocabulary lookup. The worker defaults to no known EOG. */
bool ls_engine_is_eog(const ls_engine *e, uint32_t token);

/* One record's component pass.
 *   cursor: -1 runs the full owned range; 0..n_owned-1 runs that single
 *           layer (hop mode — worker issues one record per layer). For a
 *           last/norm stage the argmax+head path runs only on the tail
 *           forward (cursor < 0 or cursor == n_owned-1); earlier hops emit
 *           hidden like a non-last forward.
 *   in:  token ids [S] u32 (first) or hidden [S,D] fp32.
 *   out: hidden [S,D] fp32 (non-last), or argmax [1] u32 (last/norm).
 *        flags & LSP1_SEND_LOGITS on a last/norm input: also fill logits
 *        [V] fp32 at logits_out — the WORKER converts to fp16 (the wire
 *        dtype) before publish, so backends always compute in fp32.
 *   VERIFY runs one row at a time. Only the first row carries LSP1_VERIFY
 *   so a recurrent backend can retain the pre-record state.
 * Returns 0 ok, -1 error (err via ls_engine_last_error). */
int ls_engine_forward(ls_engine *e, int cursor, const void *in,
                      uint32_t n_rows, uint32_t flags, void *out,
                      float *logits_out);

/* Optional. Trim the latest VERIFY to absolute length keep. Return the
 * actual restored length (keep for native KV trim, or the pre-VERIFY
 * checkpoint for suffix replay). UINT32_MAX requests full reopen/replay.
 * The worker provides a weak fallback for engines without this hook. */
uint32_t ls_engine_rewind(ls_engine *e, uint32_t keep);

/* Optional. DRAFT {anchor, K} writes K proposal ids. Return 0 on success.
 * Return -1 when this engine has no matching draft head. The worker then
 * fails the request by name. A missing hook is unsupported, never a
 * self-draft of the target head. The worker supplies a weak -1 fallback. */
int ls_engine_draft(ls_engine *e, uint32_t anchor, uint32_t k, uint32_t *out);

/* Attention native-state record. ring_start and capacity are metadata,
 * not a copy length. Wire bytes are dense and unwrapped: live T only,
 * no capacity padding and no ring wrap inside the copy. dtype is BF16,
 * length Hkv * t_live * D * 2. A non-BF16 buffer is a named refusal,
 * not a cast or a relabel. which 0 = K, which 1 = V. Delta/conv is a
 * separate image, not this record. The backend must refuse a layer
 * outside its full model span, or a live length past its capacity.
 * The worker's lo==0 / parts=all check is not that check. */
typedef struct ls_kv_desc {
    uint32_t layer;
    uint32_t which;
    uint32_t dtype;
    uint32_t hkv;
    uint32_t t_live;
    uint32_t d;
    uint32_t pos;
    uint32_t ring_start;
    uint32_t capacity;
} ls_kv_desc;

/* Export: the worker sets layer and which. The engine fills the rest and,
 * when dst is NULL, returns the byte count without copying. A missing hook
 * returns 0. Import returns 0 after install, or -1 for a named refusal.
 * The worker validates every layer and END before the first import call. */
size_t ls_engine_kv_export(ls_engine *e, ls_kv_desc *desc,
                           void *dst, size_t dst_cap);
int ls_engine_kv_import(ls_engine *e, const ls_kv_desc *desc,
                        const void *src, size_t nbytes);

const char *ls_engine_last_error(const ls_engine *e);
void ls_engine_close(ls_engine *e);

/* Composable capability manifest: a NUL-terminated
 * "key=value" / "cap=<cut-point> <state>" line block the generic worker
 * prints verbatim on --capabilities. Cut-points use the matrix's
 * vocabulary: layer_range, embed, attn, mlp, shared_expert,
 * routed_experts, norm_tail, lm_head, kv_export, kv_import, draft,
 * verify, sample, hop, commit_trim. A state says what gates the cut:
 * supported, stub, requires-<patch>, or absent. */
const char *ls_engine_capabilities(void);

#ifdef __cplusplus
}
#endif
#endif /* LS_ENGINE_H */
