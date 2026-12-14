# Engineering note: MTPLX native-MTP drafting for our non-trimmable hybrid problem

Source: `youssofal/MTPLX` @ `e7d3259` (Apache-2.0, mirror `~/src/pliny-archive/MTPLX.git`).
Context: our Qwen3.5/3.8 hybrid target (ArraysCache / GDN linear-attn) cannot run
external-draft spec decode — the second model's KV can't trim, and mlx-lm
0.32.1.dev's `speculative_generate_step` mis-shapes inputs for non-MTP drafts.
MTPLX's answer removes the second model entirely.

## The transferable design (3 pieces)

### 1. MTP-head drafting — proposals ride the SAME cache

`mtplx/a3b_mtp_batch.py` + `mtplx/batched_decode.py` (`_sample_mtp_k1_draft`,
`MTPK1RowCycle`): the model's own MTP head emits k proposals per step. Because the
drafter IS the target, there is exactly one KV/recurrent-state owner — no second
cache to trim, no second tokenizer, no vocab-compat check. Verification is one
batched target forward; the hybrid recurrent state is handled by the GDN commit
path, not by rollback of a foreign cache.

For NeuralSplice: an MTP-capable hybrid target needs its `draft-mtp` head wired
(ENGINE-MATRIX row 7 notes TensorFold has `draft/verify absent (MTP head unwired)`;
row 8 Strata has draft/verify). MTPLX is the reference for driving that head.

### 2. Adaptive draft-depth planner (the lever we were hand-rolling)

`mtplx/batching/mtp_group_planner.py`: per `(cohort_size_bucket, K)` pooled stats
`(drafted, accepted, slot_emitted, wall_ms)`; K ∈ {0,1,2,3} with K=0 = plain AR
decode; buckets {1,2,4,8,16} = concurrent batch size. Priors cap at 8 trials so a
cold cohort starts at the historically fastest depth; `explore_weight 0.03`
reserves a thin exploration slice; `MAX_POOLED_TRIALS=128` caps pooled memory;
**first-decode ticks are excluded from wall pricing** so prefill/compile tails
never bias depth selection.

This is exactly the measured-throughput depth chooser our causal-veto wants to
be — but online and per-request, not an offline logistic. Transfer: our
`decide_cost_veto` could live as a K∈{0..k} chooser priced by the same
`(drafted, accepted, wall_ms)` tuple the margin telemetry already carries.

### 3. IR-level buffer reuse — verify writes in place, provably

`mtplx/batching/qwen4_mtp_ir.py`: two use-def passes over the recorded Metal
graph (`ProgramIR`).
- `reuse_draft_banks`: drops a whole-bank copy only when it is the old bank's
  final read and the exact copy-then-scatter pattern is confirmed (barrier edge
  preserved) — never widens the writable set.
- `reuse_recurrent_state`: verification writes its private post-state directly
  into the final output when the temp has exactly one producer/consumer; the
  commit then reconstructs only rows that need it. This is how a non-trimmable
  recurrent-state model still rolls back rejected proposals: **rollback by
  reconstruction of needed rows, not by cache mutation.**

That last sentence is the core insight for us: on a hybrid whose cache can't
trim, don't trim — verify into private post-state and commit only the rows the
accepted prefix needs.

### 4. Bonus: vendored ArraysCache leak fix

`mtplx/arrays_cache_patch.py`: vendors mlx-lm PR #1642 (`FixedArraysCache`) —
stock `advance()` leaks one dead graph node + Metal buffer per layer per token
(death by buffer-count limit on long runs). Runtime capability probe, idempotent,
prefers upstream when fixed. Directly portable; upstream `mlx-lm` PR #1642 is the
canonical fix.

## Bottom line for our lanes

- Discovery: done (this PR).
- The MTP-head path is the only spec-decode shape that works on non-trimmable
  hybrid caches — TensorFold/Strata draft/verify unwiring is the known gap.
- The pooled depth planner replaces our hand-rolled veto thresholding with
  measured throughput selection; our margin telemetry supplies its inputs.
