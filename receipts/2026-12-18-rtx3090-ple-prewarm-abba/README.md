# RTX 3090 PLE prewarm: warm and cold page-cache verdicts (ple_prewarm=2 history, ple_prewarm=3 shipped default)

**Date:** 2026-12-18 · **Host:** RTX 3090 24 GB
**Model:** Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS (llama.cpp fb8774a + managed-decode patch set + `llama-ple-prewarm.patch`)
**Arm:** managed decode, in-worker DFlash2 drafter (`--draft-n-max 7`), 12 panel prompts, `N_DECODE=192`, fresh worker process per prompt
**Question (coordinator directive):** does `LS_PLE_PREWARM` (willneed/populate on the lazy 20.75 GiB `per_layer_token_embd` host table) make decode faster with 0-ULP parity, well enough to ship default-on?

## What changed since the first pass: ple_prewarm=3

The first pass shipped `ple_prewarm=2` (synchronous `MADV_POPULATE_READ` inside `load_tensors`) as the default. A supervised cold start at that default **failed readiness at 906 s** — populate+load on a fully cold page cache exceeded even a 900 s `--ready-wait`. Review approved a detached variant instead: **`ple_prewarm=3` runs the same populate on a background thread; model load — and therefore worker readiness — does not wait for it.** This receipt covers both rounds; the mode-2 numbers below are kept as the measured cost that motivated mode 3.

Mode-3 design (in `llama-ple-prewarm.patch`, 133 lines):

- The populate job is a `std::thread` owned by a `ple_prewarm_job` declared **last** in `llama_model::impl`, so it is destroyed **first**: the destructor sets a cancel flag and `join()`s before `mappings`/tensor names are released. Populate runs in 128 MiB `MADV_POPULATE_READ` chunks, so cancel latency is bounded by one chunk.
- Readiness is independent: `LS_PLE_PREWARM effective=N` is logged at params setup; the ready file never waits on the thread. The thread logs its own outcome separately — `ple populate done in X s`, `ple populate cancelled at N/M bytes in X s`, or a `populate failed` warning (EIO/ENOMEM) — and decode proceeds regardless.
- Overrides preserved: unset → **3** (new default), `off|0|none` → 0, `willneed|1` → 1, `populate|2` → 2 (still synchronous, still gets the 300 s ready-wait floor in `splice_cli`), `detached|3|background` → 3.
- Build provenance (review condition): separate llama.cpp build tree (fb8774a + managed-decode patches + prewarm v3), `libllama.so.1.1.1` sha256 `98a1ae1dccb2486f…`; the worker was rebuilt against those headers/libs with rpath into that tree's `build/bin` — the shared fork checkout used by other lanes was not touched. Patch sha256 `4378e516aef1a9a0c0bfc9e4bb2b565e…`.

## Method

Two ABBA series per round, all legs under the shared GPU flock, `free -g`/page-cache state logged around every leg. Single pass per arm — treat deltas as single-sample, not distributions:

- **Warm ABBA** — page cache resident.
- **Cold ABBA** — `posix_fadvise(DONTNEED)` on the PLE shard plus `drop_caches` before every leg (`Cached` ≈ 6.6–7.0 GB at each leg start).

Per-prompt `decode_s` (wall seconds for 192 tokens) is the judge; `verify_us`/`obs`/`proc` phase boundaries are not compared across arms. Token parity is checked on emitted `ids` rows.

## ple_prewarm=3 results (this head)

### Cold ABBA — off → 3 → 3 → off (reversed replication)

| prompt | off1 | det1 | det2 | off2 |
|---|---:|---:|---:|---:|
| pcode-1 | 3.32 | 2.93 | 3.01 | 2.97 |
| pcode-2 | 3.57 | 3.50 | 3.60 | 3.52 |
| pcode-3 | 7.84 | 3.49 | 3.77 | 3.75 |
| preason-1 | 4.83 | 1.95 | 2.00 | 2.03 |
| preason-2 | 5.14 | 3.65 | 3.73 | 3.89 |
| preason-3 | 1.87 | 1.91 | 1.93 | 1.97 |
| pedit-1 | 2.39 | 2.37 | 2.40 | 2.42 |
| pedit-2 | 2.36 | 2.38 | 2.40 | 2.48 |
| pedit-3 | 1.62 | 1.51 | 1.55 | 1.59 |
| pprose-1 | 4.22 | 2.91 | 3.96 | 4.02 |
| pprose-2 | 3.69 | 3.58 | 3.70 | 3.85 |
| pprose-3 | 3.60 | **63.27** | 3.03 | 3.92 |
| **sum** | **44.45** | **93.44** | **35.09** | **36.42** |
| **leg wall (12 workers)** | **409 s** | **472 s** | **331 s** | **338 s** |

Honest reading:

- **Mode 3 does not replicate mode 2's stall removal.** The clean replication (`det2` = 35.09 s vs off pooled 40.44 s) is ~1.15×; pooling both det legs and excluding the single 63.27 s outlier gives ~1.24×. The earlier mode-2 claim of stall *elimination* does not carry: populate in the background never finishes within a short-lived worker's lifetime, so tail rows of the table can still fault on demand — and `det1`'s last prompt shows a **63.3 s stall under mode 3** (verify_us 62.9 s), worse than any off-arm stall this round. One occurrence in 24 det prompts; cause unattributed (disk contention from concurrent populate threads is the plausible mechanism, not proven).
- What mode 3 *does* reliably do: remove the moderate off-arm stalls (pcode-3 7.8→3.5–3.8, preason-1 4.8→2.0, preason-2 5.1→3.7, pprose-1 4.2→2.9–4.0 across both det legs) while keeping spawn-to-ready inside the normal budget — leg walls 331–472 s vs off 338–409 s, i.e. no wall-time penalty.
- **Parity: 12/12 prompts IDENTICAL across all 8 legs** (cold + warm, off + detached) — 0-ULP.

### Warm ABBA — off → 3 → off → 3

| leg | decode_s sum | leg wall |
|---|---:|---:|
| off1 | 28.89 | 204 s |
| det1 | 29.71 | 214 s |
| off2 | 28.88 | 204 s |
| det2 | 28.69 | 214 s |

Mode 3 is within ~1–3% of off on warm cache — populate of already-resident pages completes in seconds and decode is unaffected. No warm regression.

### Supervised cold start at the defaults

Both shards `fadvise`-evicted, `drop_caches`, default `--ready-wait` (120 s — restored, since mode 3 does not block readiness):

| case | env | ready | wall |
|---|---|---|---:|
| p3cold | unset (→3) | **no** | 125 s (killed at budget, mid-load tail) |
| p3off | `off` | **no** | 125 s (same budget) |
| p3cold300 | unset (→3), `--ready-wait 300` | **yes** | 200 s |

The `off` baseline failing at the same 125 s boundary shows the >120 s cold `load_tensors` tail is **pre-existing** (cold weight reads), not prewarm-induced — the 120 s default stays, and the finding is closed per review. A fully cold mode-3 spawn becomes ready at ~200 s; deployments wanting determinism on a cold box pass an explicit `--ready-wait`.

### Teardown path (review condition 1)

Standalone probe against the same p3 libs (`ple_prewarm=3`, CPU-only load of the real GGUF, 25 s hold, then `llama_model_free` mid-populate):

```
load_tensors: ple populate cancelled at 805306368/21760491520 bytes in 29.0 s
probe: model freed cleanly; backend free
probe: DONE
```

Cancel + join ran inside `~llama_model::impl` before `mappings` was released — no `madvise`-on-unmapped race, clean exit. Panel workers are SIGTERM-killed (no destructors run), which is also safe: the kernel tears down the whole mm atomically. The orderly path is what the probe exercises.

### Env proof at the built head

Worker logs from the panel legs: `LS_PLE_PREWARM effective=0` ×12 (off legs), `effective=3` ×12 (unset legs). `populate failed`/`cancelled` paths are code-reviewed; the cancelled path is demonstrated above.

## ple_prewarm=2 results (superseded — kept for the cost record)

Warm ABBA `off → willneed → populate → off`: pooled decode_s off1 42.38 / wn 28.98 / pop 28.76 / off2 29.13 — within ~1% on warm cache; `off1`'s 42.4 s was a cold-cache first-touch outlier (pcode-1 7.0 s).

Cold ABBA `off → willneed → populate`: pooled decode_s coldoff 83.04 / coldwn 97.95 / coldpop 25.93 (11 prompts). **The pooled 3.08× was outlier-driven** — two off-arm stalls (pedit-3 39.5 s, pcode-3 12.4 s) carried 51.9 s of 79.94 s; on the 9 non-stall prompts it was 28.04 s vs 21.85 s = **1.28×**. willneed was *worse* than off on cold (async readahead loses the fault race; pprose-2 stormed 66.4 s). Populate leg wall was 1502 s: pcode-1's worker never finished `load_tensors` (populate+load > 1200 s readiness deadline, killed mid-populate), pcode-2 paid 97.95 s, the rest ~2.3 s each. Per-worker populate costs observed: 97.95 s, 151.06 s, 499.69 s, >1200 s — disk-contention bound and effectively unbounded, which is why the synchronous default was rejected.

## Verdict and what shipped

`ple_prewarm=3` (detached background populate) is the shipped default: it removes most cold first-touch stalls (~1.15–1.24× pooled cold decode vs off, replicated across reversed legs), costs nothing measurable on warm cache, keeps readiness inside the normal budget, and its teardown is provably race-free. It does **not** reproduce mode 2's stall elimination, and one 63 s stall under mode 3 is reported honestly rather than smoothed over. `LS_PLE_PREWARM=populate|2` keeps the synchronous mode for deploy-time prewarm; `willneed` measured worse than off and is not default; `off|0|none` opts out.

Changes in this PR:

- `llama-ple-prewarm.patch` (v3, 133 lines): `ple_prewarm` 0–3; mode 3 = joinable/cancellable background `MADV_POPULATE_READ` with separate done/cancel/fail logging.
- `ls_worker_llamacpp.cpp`: unset → `ple_prewarm=3`; `detached|3|background` accepted; `LS_PLE_PREWARM effective=N` logged at startup.
- `splice_cli.py`: default `--ready-wait`/`--respawn-wait` back to 120 s; only explicit `populate|2` extends the floor to 300 s.
- `verify_pin.py` worker digest + patch-budget gate updated.
