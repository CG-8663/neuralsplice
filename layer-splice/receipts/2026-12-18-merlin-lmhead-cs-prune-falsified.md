# Falsified: 2-stage Cauchy-Schwarz exact lm_head pruning (Merlin) on Qwen4-35B-A3B

**Date:** 2026-12-18 · **Lane:** wB1 · **Status:** FALSIFIED — do not retry on this model
**Artifacts:** `layer-splice/native/merlin_head.h` (#174), `merlin_build.{h,cpp}` (#180)

## Verdict

The Merlin plan (sketch the lm_head to ~30 MB, prune rows with a rigorous
Cauchy-Schwarz residual bound, exact-argmax the survivors) **cannot prune
Qwen4-35B-A3B's `output.weight` at any practical rank**, in either weight-space
or activation-space basis. Stage-2 exact-dot evaluations equal the full
vocabulary V=248,320 — zero rows eliminated.

## Why it fails (measured, not argued)

The bound per row is `UB_v = sketch_score_v + ||w_res_v|| · ||h_perp||`.
Pruning requires `UB_v < best_exact_score` for all but a handful of rows.
Two independent measurements kill it:

1. **W spectrum is flat.** Weight-space randomized-SVD capture of
   `output.weight` energy: 18.9% (r=32), 21.1% (r=64). `token_embd` Q8_0:
   3.9%. `||w_res|| ≈ 0.9·||w||` for every row.
2. **h is high effective rank.** Activation-space basis built from a real
   3090 decode dump (2,304 rows = 12 prompts x 192 positions, fp32
   pre-lm_head `I.xlast`, captured via `STRATA_Q4_ACT_DUMP`):

   | rank | h-energy capture (mean) | stage-2 evals (`--verify 32`) |
   |---|---|---|
   | 32  | 29.7% | — |
   | 64  | 38.4% | — |
   | 128 | 49.9% | **248,320 = all rows** |
   | 256 | 64.1% | — |

   Even at r=256, `||h_perp|| ≈ 0.6·||h||`. The residual bound stays
   ~0.5·||w||·||h|| while the argmax margin is ~0.01–0.05·||w||·||h||.
   Reaching ~90% capture extrapolates to r≈1024 → ~1 GB index, defeating
   the 350 MB→30 MB premise.

The pruner itself is verified correct — 32/32 exact argmax on the real GGUF
+ real dump — it simply has nothing to prune.

## Reproduce

```sh
# h-capture sweep (~30 s per rank, no index written)
./merlin_build --gguf <qwen4-35b-a3b-q4_k_m>.gguf --tensor output.weight \
  --activations h-dump.f32 --act-format f32 --rank {32,64,128,256} \
  --analyze --threads 16

# full index + exact-argmax verify on real h
./merlin_build --gguf <same>.gguf --tensor output.weight \
  --activations h-dump.f32 --act-format f32 --rank 128 \
  --verify 32 --out index.merlin1
# -> verify 32/32 exact, mean evals 248320.0
```

Dump contract: raw little-endian fp32/f16, row-major, one row per decode
position, stride = n_embd (2048), offset 0. wAX's `STRATA_Q4_ACT_DUMP`
(strata commit `919e802e8`) emits exactly this.

## Scope of the falsification

- Applies to **Cauchy-Schwarz residual-bound pruning of this lm_head** —
  weight- or activation-space sketch basis, any rank ≤256 tested.
- Does NOT falsify: approximate/top-k pruning without the 0-ULP guarantee,
  pruning a different (lower effective-rank) head, or non-CS bounds.
- The ≥2.5x decode target is unaffected: it comes from whole-step CUDA
  graphs + W=8..16 tree verify (#175/#176), which amortize the lm_head
  across all tree tokens in one pass — no pruning needed.

## What survives

`merlin_build --analyze` is a ~30 s/rank go/no-go probe: run it on any
model's GGUF + activation dump before investing in a pruning variant.
