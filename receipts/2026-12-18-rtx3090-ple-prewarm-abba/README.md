# RTX 3090 PLE prewarm: warm and cold page-cache verdicts (ple_prewarm=2 history; ple_prewarm=3 available as opt-in, default stays off)

**Date:** 2026-12-18 · **Host:** RTX 3090 24 GB
**Model:** Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS (llama.cpp fb8774a + managed-decode patch set + `llama-ple-prewarm.patch`)
**Arm:** managed decode, in-worker DFlash2 drafter (`--draft-n-max 7`), 12 panel prompts, `N_DECODE=192`, fresh worker process per prompt
**Question (coordinator directive):** does `LS_PLE_PREWARM` (willneed/populate on the lazy 20.75 GiB `per_layer_token_embd` host table) make decode faster with 0-ULP parity, well enough to ship default-on?

## What changed since the first pass: ple_prewarm=3

The first pass shipped `ple_prewarm=2` (synchronous `MADV_POPULATE_READ` inside `load_tensors`) as the default. A supervised cold start at that default **failed readiness at 906 s** — populate+load on a fully cold page cache exceeded even a 900 s `--ready-wait`. Review approved a detached variant instead: **`ple_prewarm=3` runs the same populate on a background thread; model load — and therefore worker readiness — does not wait for it.** This receipt covers both rounds; the mode-2 numbers below are kept as the measured cost that motivated mode 3.

Mode-3 design (in `llama-ple-prewarm.patch`, 133 lines):

- The populate job is a `std::thread` owned by a `ple_prewarm_job` declared **last** in `llama_model::impl`, so it is destroyed **first**: the destructor sets a cancel flag and `join()`s before `mappings`/tensor names are released. Populate runs in 128 MiB `MADV_POPULATE_READ` chunks, so cancel latency is bounded by one chunk.
- Readiness is independent: `LS_PLE_PREWARM effective=N` is logged at params setup; the ready file never waits on the thread. The thread logs its own outcome separately — `ple populate done in X s`, `ple populate cancelled at N/M bytes in X s`, or a `populate failed` warning (EIO/ENOMEM) — and decode proceeds regardless.
- Overrides preserved: unset → **0** (off; the default), `off|0|none` → 0, `willneed|1` → 1, `populate|2` → 2 (synchronous, gets the 300 s ready-wait floor in `splice_cli`), `detached|3|background` → 3. Modes 2 and 3 are explicit opt-ins only — see the verdict.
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

Honest reading (reviewer-verified numbers):

- **Mode 3 does not replicate mode 2's stall removal, and the pooled result is negative.** Pooled decode_s: detached legs 64.27 s vs off legs 40.43 s = **0.63×** — driven by `det1`'s pprose-3 **63.27 s stall** (verify_us 62.9 s). The largest prompt across all 24 off prompt-runs is 7.84 s, so mode 3 added a stall class that off never showed. Cause unattributed; disk contention from concurrent populate threads is the plausible mechanism, not proven. One occurrence in 24 det prompts.
- Excluding pprose-3 from **every** leg (not just det1): detached 62.23 s over 22 prompt-runs vs off 73.35 s over 24 = **1.18×** — a modest gain that does not survive the outlier.
- Leg wall time: `det1` 472 s vs off 409/338 s (**+15% / +40%**) — the "no wall-time penalty" claim from the first pass was wrong; a populate thread running through the whole leg does cost wall time on at least some legs.
- What mode 3 does show consistently: the moderate off-arm stalls (pcode-3 7.8→3.5–3.8, preason-1 4.8→2.0, preason-2 5.1→3.7) improve on both det legs, and readiness stays inside the normal budget — but n=2 det legs that split 35 vs 93 s is not enough to ship a default.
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
| p3cold | unset (→3, old default), `--ready-wait 120` | **no** | 125 s (killed at budget, mid-load tail) |
| p3off | `off`, `--ready-wait 120` | **no** | 125 s (same budget) |
| p3cold300 | unset (→3), `--ready-wait 300` | **yes** | 200 s |
| p3off300 | `off`, `--ready-wait 300` | **yes** | **201 s** |

The `off` baseline failing at the same 125 s boundary shows the >120 s cold `load_tensors` tail is **pre-existing** (cold weight reads), not prewarm-induced — the 120 s default stays. The `off`-at-300 leg settles the remaining question: `off` also needs **201 s** vs mode 3's 200 s — the cold tail is entirely pre-existing and the background populate thread costs readiness **nothing** (well within noise). A fully cold spawn of either mode needs `--ready-wait` above the 120 s default on this box.

### Teardown path (review condition 1)

Standalone probe against the same p3 libs (`ple_prewarm=3`, CPU-only load of the real GGUF, 25 s hold, then `llama_model_free` mid-populate):

```
load_tensors: ple populate cancelled at 805306368/21760491520 bytes in 29.0 s
probe: model freed cleanly; backend free
probe: DONE
```

Cancel + join ran inside `~llama_model::impl` before `mappings` was released — no `madvise`-on-unmapped race, clean exit. Panel workers are SIGTERM-killed (no destructors run), which is also safe: the kernel tears down the whole mm atomically. The orderly path is what the probe exercises.

### Env proof at the built head

Worker rebuilt from this head against the p3 libs; `LS_PLE_PREWARM effective=N` captured at params setup (before model load) for each setting: unset → **0**, `off` → **0**, `detached` → **3**, `populate` → **2**. Panel-leg logs from the earlier round showed `effective=0` ×12 (off legs) and `effective=3` ×12 (unset legs under the since-reverted default). `populate failed`/`cancelled` paths are code-reviewed; the cancelled path is demonstrated above.

## ple_prewarm=2 results (superseded — kept for the cost record)

Warm ABBA `off → willneed → populate → off`: pooled decode_s off1 42.38 / wn 28.98 / pop 28.76 / off2 29.13 — within ~1% on warm cache; `off1`'s 42.4 s was a cold-cache first-touch outlier (pcode-1 7.0 s).

Cold ABBA `off → willneed → populate`: pooled decode_s coldoff 83.04 / coldwn 97.95 / coldpop 25.93 (11 prompts). **The pooled 3.08× was outlier-driven** — two off-arm stalls (pedit-3 39.5 s, pcode-3 12.4 s) carried 51.9 s of 79.94 s; on the 9 non-stall prompts it was 28.04 s vs 21.85 s = **1.28×**. willneed was *worse* than off on cold (async readahead loses the fault race; pprose-2 stormed 66.4 s). Populate leg wall was 1502 s: pcode-1's worker never finished `load_tensors` (populate+load > 1200 s readiness deadline, killed mid-populate), pcode-2 paid 97.95 s, the rest ~2.3 s each. Per-worker populate costs observed: 97.95 s, 151.06 s, 499.69 s, >1200 s — disk-contention bound and effectively unbounded, which is why the synchronous default was rejected.

## Verdict and what shipped

**Nothing is default-on.** The worker default is `ple_prewarm=0` (off). Mode 3 (detached background populate) is available as an explicit opt-in (`LS_PLE_PREWARM=detached|3|background`) for deployments that want it, but the evidence does not support a default: pooled cold decode was **0.63× vs off** (one 63.27 s stall class off never showed), the ex-outlier gain is only ~1.18×, leg wall ran +15–40% on the stalled leg, and n=2 detached legs is below the bar for a default. Mode 2 (synchronous populate) remains an explicit opt-in for deploy-time prewarm; `willneed` measured worse than off and is not recommended; `off|0|none` is the default and also the explicit opt-out.

Changes in this PR:

- `llama-ple-prewarm.patch` (v3, 133 lines): `ple_prewarm` 0–3; mode 3 = joinable/cancellable background `MADV_POPULATE_READ` with separate done/cancel/fail logging.
- `ls_worker_llamacpp.cpp`: unset → `ple_prewarm=0`; `detached|3|background` accepted as opt-in; `LS_PLE_PREWARM effective=N` logged at startup.
- `splice_cli.py`: default `--ready-wait`/`--respawn-wait` 120 s; only explicit `populate|2` extends the floor to 300 s.
- `verify_pin.py` worker digest + patch-budget gate updated.
