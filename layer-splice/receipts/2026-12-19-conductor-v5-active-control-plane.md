# Conductor v5: active ANE control plane — measured on mac-desktop

Date: 2026-12-19. Lane: w7W. Author-Model: devin/swe-2.

## Setup

- Host: mac-desktop (M1 Ultra), live interactive load (load1 7–16 across the
  window). Mirrored, interleaved arm ordering keeps comparisons valid; absolute
  numbers carry ambient noise.
- Model: `~/models/qwen35-2b-4bit` (Qwen3.5 2B 4-bit, head_dim 256), mlx-lm
  0.31.3 / MLX 0.32.4 in `~/.venvs/ns-conductor` (0.32.2 diverges on batched
  `exact_rows`; pinned to match the M6 receipts).
- Invocation per prompt:
  `horizon_bench.py --backend macos --model ~/models/qwen35-2b-4bit
   --text "$(cat prompt.txt)" --tokens 64 --pairs 4 --conductor`
- Arms: `plain` (1 tok/round), `fixed` (ngram drafter, width 3), `conductor`
  (policy tile scored on the ANE concurrently with GPU verify; decision applied
  at the next boundary).

## What the conductor does per boundary

One 256x256 fp16 policy tile (same resident-matvec contract as the banks,
prompt-built weights) is submitted while the GPU verifies the current span.
At the next boundary its score row picks:

- **width** in {0..4} — speculation depth. Capped at 4 because measured
  `exact_rows` cost is superlinear past ~5 rows on this host (8-row p50 37 ms
  vs ~18 ms at 4): widths above 4 never win wall-clock even at p=1 acceptance.
- **source** in {auto, bank, mlp, none} — which scorer may propose; `auto`
  arbitrates by live acceptance.
- **prefetch** in {0..2} — page rescoring launched ahead of demand (coda arm).
- **budget** — certified sparse-KV page budget per step (coda arm).

Benefit model: each live feature bin implies an accept probability p and scores
`scale * sum(p**k, k=1..w)` — concave, so interior widths beat both extremes.
Cost: an online-learned marginal row price. `observe_round` charges each
verify batch amortized per committed token
(`elapsed/((width+1)*step)`); `decide()` subtracts `width_cost * w`.

Commits always come from `verified()` on the target. The policy only ever
chooses proposals — a wrong answer wastes a round, it cannot move the stream.

## Results — copy prompt (repetitive manifest, drafter-friendly)

| arm | median tok/s | vs plain | vs fixed |
|-----|-------------|----------|----------|
| plain | 88.8 | 1.00 | 0.65 |
| fixed | 137.1 | 1.54 | 1.00 |
| conductor | **160.3** | **1.81** | **1.17** |

- Decisions: `auto@4` on 133/136 rounds (locks to the cap once acceptance
  evidence lands); `auto@3` 3.
- Acceptance: 46/52 offered accepted per run (89%).
- Learned `width_cost`: 0.36–0.69 across runs (tracks ambient batch price).

## Results — prose prompt (high-entropy narrative)

| arm | median tok/s | vs plain | vs fixed |
|-----|-------------|----------|----------|
| plain | 61.5 | 1.00 | 0.84 |
| fixed | 73.2 | 1.19 | 1.00 |
| conductor | 60.3 | 0.98 | 0.82 |

- Decisions: `auto@0` on 472/496 rounds — the conductor refuses speculation.
- But the drafter almost never proposed either (fixed offered 3 tokens in 64
  rounds): all three arms degenerated to serial decode, and the medians sit
  inside the ambient-noise band. The honest read is a three-way tie.

## Results — sparse-KV coda arm (32k context, 254 candidate pages)

`--coda 32768 --tokens 16 --pairs 3`. Mirrored cpu/coda arms run the recorded
schedule so `pages_output_ids_sha256` proves parity per schedule.

| arm | budget | keys rescored/query | hits | combined us/query |
|-----|--------|--------------------:|-----:|------------------:|
| coda (fixed 16) | 16 | 855 | 16/16 | ~9.7k |
| conductor | **4** | **110** | 16/16 | ~9.3k |

- The conductor cut certified rescoring **7.8x** (110 vs 855 keys) at equal
  hit rate and equal-or-better wall time, issued prefetch-1 on 16/16 steps,
  wasted 0 prefetches, and ledgered 244/254 pages as evictable.
- Digests: mirrored block `58b1f722…`, conducted block `705ebf90…` —
  identical across cpu/device within each schedule.

## Parity (hard gate)

- Identical `cache_sha256` across plain / ane / conductor per prompt:
  copy `3121c65a…`, prose `3086d385…`.
- `max_ulp = 0` on every raw row checked (64–71 rows per arm).
- Coda arm replays the recorded budget schedule on both cpu and device sides;
  `pages_output_ids_sha256` must match or the run aborts.

## Known limits (follow-up)

- **Absorbing refusal**: the accept EMA only updates on speculative rounds, so
  a workload that starts pessimistic never re-explores. A bounded probe
  (1 speculative round per N quiet rounds) would keep the prior fresh.
- Width cost is a single amortized row price; per-width latency curves would
  let the policy see the batch cliff directly instead of learning it as a
  blended average.
- Numbers are medians over 4 mirrored pairs on a live desktop — treated as
  ordering evidence, not absolute rates.

## Artifacts

- Raw arm JSONL + this receipt: `receipts/2026-12-19-conductor-v5-*.jsonl` (mac-desktop scratch mirror: `~/ns-conductor-w7w/scratch/final-{copy,prose}.jsonl`).
- Unit tests: `layer-splice/tests/unit/test_conductor.py` (14 tests: tile
  determinism, geometric benefit interior argmax, source steering, deadline
  miss/sleep, eviction ledger, learned cost bounds).
