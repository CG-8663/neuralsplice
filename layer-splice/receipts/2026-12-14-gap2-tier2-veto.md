# Gap-2 proof: Tier-2 margin-veto spec decode (CPU host)

Date: 2026-12-14. Lane: w7y. Author-Model: devin/swe-2.

## Setup

- Host: CPU-only 16-core shared box, severe external contention
  (load 50-200 across the window; ABBA + paired per-window ratios used).
- Target: `Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf` (18.6 GB MoE, 48
  layers, vocab 151936), `--threads 4`.
- Draft: `Qwen3-0.6B-Q8_0.gguf` (28 layers, same vocab), `--threads 2`,
  `--draft-op`.
- K=2 (`--n-draft 2`), verify_limit=3 — the worker's CPU cap: at 4 rows
  ggml repacks GEMV->GEMM which changes numerics, so 3 rows is the
  parity-preserving bound.
- ABBA: 4 eval prompts (22-40 ids) x 4 arms x 2 reps, 64 decode tokens,
  fresh worker per arm-run. Driver: `tools/abba_margin_veto.py`.

## Parity vs g13c monolith (strict 0-diff)

| arm | rep0 verdicts | rep1 verdicts |
|-----|---------------|---------------|
| specveto | exact x4 | exact x4 |
| specsplit | near_tie x4 | near_tie x4 |
| specsplit-ng | near_tie x4 | near_tie x4 |

specveto emitted bit-identical token streams to monolith decode on all
8 runs (`specveto_exact_all: true`). That result is vacuous as spec-path
evidence: the veto fired on 63/63 rounds of every prompt (`offered` 0),
so the arm ran pure monolith decode and the 0-diff outcome proves only
that the vetoed fallback is lossless — it never exercised a spec round.
Both static spec arms flipped a near-tie argmax on every prompt
(first-diff gap <= 0.5, ref_gap <= 0.3) and cascaded 47-61 downstream
diffs. The `near_tie` attribution is suspect: those arms ran with the
near-tie guard on (`tie_guarded` 2-12 per prompt), and the guard's
COMMIT trim was off by one row — every guarded round left a duplicate
KV row for `tokens[-1]`, which the serial re-feed then doubled. See
"Post-fix verification" below.

## Wall clock (paired ratio vs g13c in the same rep window)

| arm | median | geomean |
|-----|--------|---------|
| specveto | 1.01x | 0.96x |
| specsplit-ng | 0.60x | 0.69x |
| specsplit | 0.51x | 0.65x |

specveto is a statistical tie with monolith — by construction, since a
vetoed round runs the identical serial decode. The raw mean (1.9x) is
inflated by mono arms landing in host-load spikes; the paired median is
the honest statistic. Versus static spec decode the veto is ~1.7-2x
faster on the same windows.

## Structural finding (why the veto abstains)

In-window mono cost measured by forced-monolith probe rounds
(`--veto-probe-every 8`): 103.6 ms (calib-a) and 175.2 ms (calib-b) per
token. Verify+commit cost per spec round in mono units: alpha = 3.04
and 3.18. Max emission at K=2 is 3 tokens, so every round structurally
loses: verify rows run as serial-equivalent GEMV (the parity bound),
there is no cross-row amortization on CPU MoE.

- Labels: 119/119 spec rounds lose (structural mode).
- Learned gate: logistic over 8 pre-round features converges to
  constant abstention (b = +20.7, all weights ~0) — the correct
  decision on this host/pair. Predicted rescue: ~223 s/prompt vs
  running spec rounds blind.
- Nuance: 11/64 calib-a rounds did win their own round (verify dipped
  to 1.6-1.8 mono units in quiet moments) — but the winning factor is
  the host-load lottery on verify cost, which the acceptance features
  cannot predict. Abstention stays the optimal learnable policy.
- Draft acceptance on eval prompts: model draft 25-45%, n-gram 10-40%.

## Read

On this CPU-only pair, speculation cannot pay under strict-parity
verify. The Tier-2 conductor's learned decision is therefore correct:
decline every round. The deliverable wins are: strict 0-diff parity
(static spec flips tokens), ~1.7-2x wall-clock over static-heuristic
spec decode, and monolith-parity speed while the spec machinery stays
live. On GPU targets where batched verify amortizes (the
`cuda_verify_limit=4` path), the same gate keeps the rounds that do
pay; that is where net >1x is expected.

## Post-fix verification (2026-12-15, w7Y)

Two KV-bookkeeping bugs in `run_spec_pipeline` were found in review
(PR #71, lane wFP) and fixed:

1. **Near-tie guard COMMIT trim off-by-one.** `emit = amax[:m_eff]`
   keeps the KV row for `tokens[-1]`, but the serial re-feed that a
   guarded round falls into feeds the same token again. The trim now
   counts the guard: `s - 1 - m_eff + (tie_j is not None)`.
2. **Drafter missed the anchor ingest on veto/probe rounds.** When a
   round vetoed (or probed) with `pending is None`, the drafter never
   ingested `tokens[-1]` — the row the target's mono decode consumes —
   so the next `draft()` ran on stale context. The veto arm now feeds
   `drafter._ingest([tokens[-1]])` before the optional final commit.

Unit gate: `tests/unit/test_spec_pipeline.py` — a fake target with
llamacpp COMMIT semantics and KV-dependent argmax plus a fake drafter.
Serial parity, guard-fire parity, and drafter-context tests: 4/4.

Real-weights rerun (this host; the original Qwen3-30B pair is not on
disk, so the rerun uses `Inkling-2-Mini-AD-IQ1_M.gguf` — the same
inkling2_loop pair used for the loop/lookup receipts — as both target
and draft):

| run | arm | rounds | accepts | tie_guarded | verdict |
|-----|-----|--------|---------|-------------|---------|
| eval-a | specsplit-ng | 21 | 45/49 | 0 | exact |
| eval-b | specsplit-ng | 43 | 20/58 | 11 | exact |
| eval-c | specsplit-ng | 20 | 45/49 | 1 | exact |
| eval-d | specsplit-ng | 20 | 45/49 | 1 | exact |
| eval-a | specsplit (model draft) | 13 | 52/52 | 0 | exact |
| eval-a | specveto (probe every 4) | 63 | 0 | 0 | exact |

Post-fix, 13 guard firings across the n-gram arm produced zero token
diffs; the model-draft and veto/probe paths are also bit-exact. This
makes the pre-fix 47-61-diff cascades on the Qwen pair consistent with
bug 1 rather than an inherent batch-vs-serial hazard — the original
weights are unavailable on this host, so that attribution cannot be
re-run directly. Wall-clock numbers in this receipt were measured
pre-fix; the fix adds at most one ingest call per veto round.

## Files

- `2026-12-14-gap2-tier2-veto-abba.json` — merged ABBA report (per-run
  tok/s, parity_detail, spec counters)
- `2026-12-14-gap2-tier2-veto-rounds-{a,b}.jsonl` — per-round features,
  timings, probe flags used for training
- `2026-12-14-gap2-tier2-veto-artifact.json` — trained gate (feats, w,
  b, thr, calib stats)
- `2026-12-14-gap2-eval-prompts.json` — eval prompt ids
- Code: `layersplice/ls_bench.py` (specveto arm, MarginVeto, probe,
  near-tie guard), `tools/train_margin_veto.py`,
  `tools/abba_margin_veto.py`
