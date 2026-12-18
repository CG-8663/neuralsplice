# RTX 3090 managed-verify attribution: the ~13 ms/round gap and the econ-gate cold stall

**Date:** 2026-12-18 · **Lane:** wB1 · **Host:** jarvis-ml (RTX 3090 24 GB)
**Model:** Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS (llama.cpp fb8774a + w86 patches)
**Arm:** managed decode, in-worker DFlash2 drafter, `--draft-n-max 7 --draft-chain`, `--spec-k 7`, `verify_limit=8`, 12 panel prompts, `N_DECODE=192`
**Question (from w86, msg ~20:16):** live K=7 managed verify measured 36.8 ms/round at ~5.9 rows/round vs 23.5 ms/round in the W=6 verify-cost microbench — ~13 ms/round unexplained. Attribute per phase (draft, batch build, set_inputs/graph-reuse at changing row counts, decode submit, logits sync, ring snapshot/commit, argmax/accept) on K=7 chained and K=2, and quantify CUDA-graph re-warm when row counts change. Second question (w86 msg ~20:37): how much of the #178 B1 econ-gate stall (13–32 s legs, verify 100–200 ms/round) was slow first-touch vs warmup storms?

## Method

Env-gated wall timers (`LS_MPROF=1`, `std::chrono`) inside `ls_worker_llamacpp.cpp` only — w86's tree otherwise untouched; instrumentation lives in the wB1 worker copy at `~/scratch/wB1-cpuattr/native/ls-worker-llamacpp`. One `LS_MPROF` line per managed round:

`r S off acc emit trim sub rows draft batch proc obs logit(log1) pick vres v4 res com send c5`

- `draft` — `drafter->propose` wall (DFlash2 K autoregressive draft steps)
- `batch` — VERIFY flag/batch construction
- `proc` — `llama_process` wall (submit CPU: decode prep + set_inputs + graph-reuse check + launches; GPU work is async)
- `obs` — `drafter->observe` wall (`common_speculative_process`: draft-model ingest of committed rows; waits on target hidden-state taps → absorbs the target verify GPU execution)
- `logit`/`log1` — `llama_get_logits_ith` (log1 = first-row variant)
- `pick` — per-row argmax over n_vocab=248 320
- `vres` — sum of the verify-side phases above; `v4` = worker stats[4] verify_us (cross-check: agrees within ~0.1%)
- `res`/`com` — resolve/accept + ring snapshot/commit; `send` — reply send; `c5` — stats[5] commit_us

Plus `LS_GCAP` lines (env `LS_GPROF=1`) at every CUDA-graph capture inside `ggml_cuda_graph_launch_chunk`: key pointer, node count, host µs. And `LS_PROF` plain-decode timers unchanged.

Panels: `abba.py` arm-B-only driver (`mprof_run.py`), same 12 `panel-prompts.json` prompts and `prompt_ids` refs as the #178 receipt, `LS_ECON_OFF=1` so the econ gate cannot strangle drafting mid-leg (the gate-off state is what isolates verify cost; the econ-on cold leg is analyzed separately below).

## Headline (pcode-1 legs, instrumented)

| leg | config | rounds | S/round | verify_us/round | decode |
|---|---|---:|---:|---:|---|
| k7 (econ ON, cold PLE) | K=7 chained | 148 | 2.0 (collapsed from 6.6) | **428 ms mean** (p90 1.03 s, max 2.53 s) | 63.6 s @ 3.0 tok/s |
| k7e (econ OFF, warm PLE) | K=7 chained | 68 | 7.9 | **29.9 ms mean** (steady 29.8) | 2.31 s @ 83.1 tok/s |

## Finding 1 — steady-state verify_us decomposition (K=7 chained, warm)

Steady rounds (r>15, n=53), means:

| phase | ms/round | what it is |
|---|---:|---|
| `obs` (drafter->observe) | **26.3** | draft-model ingest; blocks on target hidden taps → the ~23.5 ms verify-cost-microbench GPU execution lands inside this window, plus ~2–3 ms draft forward |
| `proc` (llama_process submit) | **2.8** mean / 1.0 med / 1.3 p90 | batch build ~8 µs + decode prep + set_inputs + graph-reuse + cudaGraphLaunch host time for the S-row graph |
| `pick` (argmax × ~8 rows) | **0.66** | CPU argmax over 248 320 vocab per row |
| `batch`+`logit`+`res`+`com`+`send` | ~0.2 | VERIFY flags, logits fetch (~25 µs — GPU already done), resolve/commit ~27 µs, send ~0.13 ms |
| `draft` (propose, separate) | 3.7 | K=7 chained draft steps, outside verify_us |

`vres` = 29.75 ms ≈ `proc` 2.8 + `obs` 26.3 + `pick` 0.67 — closes to <0.5%.

**The ~13 ms/round gap vs the 23.5 ms microbench is therefore:** ~2.8 ms submit-path CPU (same class as the plain-decode ~0.5 ms CPU gap, bigger because the S-row graph build/set_inputs/launch is heavier) + ~0.7 ms argmax + the draft-ingest forward inside `obs` (~2–3 ms) + sync/launch overheads + microbench-vs-live row-mix differences. It is NOT missing GPU time — `logit` after `obs` costs ~25 µs, i.e. the verify GPU has already finished inside the `obs` window.

## Finding 2 — CUDA-graph re-warm at changing row counts: measured, small

Graph key = `cgraph->nodes[0]`; each distinct verify row count S gets its own ggml graph → its own CUDA graph. Per leg (68 rounds, S∈{1..8}):

- 26 `LS_GCAP` events total; the big ones are the ~6795-node verify graphs at **22–32 ms host each**, plus 691-node (~2.6–3.6 ms) and 59-node (~0.2 ms) graphs.
- The 6795-node graph captured **3× per leg** (~25 ms each) — graph-pool eviction / warmup resets, not per-S recapture: steady state reuses graphs; captures cluster on r=1, r=34, r=67 (proc spikes 23–31 ms on exactly those rounds).
- Total capture host time ≈ 0.29 s/leg ≈ **<0.5 ms/round amortized**; the captured graphs still execute their kernels, so GPU-side cost is unchanged.
- Prefill graphs (5480/6740 nodes, ~19 captures, 6–31 ms each) are one-time per worker, before round 1.

At W=16 (S up to 17) expect ≤17 warmups per worker lifetime ≈ ~0.5–1 s total host — amortizes away; not a per-round cost.

## Finding 3 — the econ-gate stall is PLE mmap first-touch, not graph warmup

The k7 econ-on leg is the controlled cold case: same prompt, same binary, minutes before k7e — only `LS_ECON_OFF` differs, and the PLE page cache was cold(er).

- `proc` ≈ `vres` ≈ **0.96–2.53 s/round for ~140 rounds** (bimodal ~1 s/~2 s), `obs` only ~9–30 ms → the time is inside `llama_process`, NOT the draft ingest and NOT captures (30 GCAPs totaling 0.36 s for the whole leg — **0.2% of the 63.4 s verify total**).
- Model layout: `per_layer_token_embd.weight` = **20 752 MiB**, the entire `CPU_Mapped` buffer — the PLE n-gram hash table (16 heads × ~10M rows × 128-dim, lazy mmap, `enabling prefetch`). All other weights are CUDA0-resident (13.37 GiB).
- Mechanism: every round's S tokens × 16 heads gather scattered rows from the 20.75 GiB mmap'd table. `llm_graph_input_qwen4exp_ple::set_input` computes the hash indices on host and fires `llama_prefetch` = `madvise(MADV_WILLNEED)` per row range; the gather itself (CPU backend split or zero-copy read) then touches cold pages → major faults inside `llama_process`. Decode keeps producing novel n-grams → new pages every round → the stall persists for the whole leg and only decays when content repeats (r141+ recovered to ~29 ms/round).
- Econ signature matches #178: verify_us 100–200 ms/round+ → gate cuts `cap` → S collapses 6.6→~1.0–1.7 (`drafted=22` vs 67 warm) → fewer drafts accepted per round → slower still. The gate is reading real verify cost; the cost is host-page-fault-bound, not GPU-bound.
- This also explains the k7 leg's **prefill 10.09 s vs 0.086 s** warm — prompt ingest touches the same table.

**First-touch vs warmup-storm split (w86's caution 1):** ~99.8% first-touch (page-cache), ~0.2% graph capture. There is no warmup *storm* — captures are rare and small; the storm is mmap faults.

## Finding 4 — K=2 panel + the mmap_mlock experiment (w86 request, msg ~21:05/21:15)

`LS_LOAD_MODE=mmap_mlock` (branch `wB1/ls-load-mode` @ `2ca377b`) sets `mparams.load_mode = LLAMA_LOAD_MODE_MMAP_MLOCK`; the worker logs `LS_LOAD_STATE VmLck:` after load. K=2 legs, w86's order unlocked → locked → locked → unlocked, 12 prompts each, fresh worker per prompt:

| leg | VmLck | verify ms/round | proc | obs | pick | vres |
|---|---:|---:|---:|---:|---:|---:|
| k2 unlock1 | 0 kB | 17.2 mean (preason-1 31.9) | 2.58 | 12.98 | 0.25 | 15.82 |
| k2 lock1 | **993 284 kB (~970 MiB)** | 14.8 | 1.50 | 13.01 | 0.22 | 14.73 |
| k2 lock2 | 993 284 kB | 14.8 | 1.46 | 13.05 | 0.21 | 14.73 |
| k2 unlock2 | 0 kB | 14.9 | 1.47 | 13.03 | 0.22 | 14.74 |

- **VmLck = ~970 MiB, not 20.75 GiB**: the llama fork's mmap+mlock covers only the non-lazy host tensors. `per_layer_token_embd.weight` — the 20 752 MiB PLE table that causes the stalls — is lazily-read and **excluded from the lock** (llama-model.cpp `can_prefetch` path). This confirms w86's probe hypothesis exactly: the flag cannot help because the stall source bypasses it.
- **No locked-vs-unlocked delta**: lock1/lock2/unlock2 are identical within noise (14.73–14.74 ms/round vres). Consistent with the lock not covering the PLE table.
- **First-leg effect**: unlock1 ran 15.82 ms/round vres vs 14.73 for all later legs — proc 2.58 vs ~1.47 ms — residual cold-page cost on the first pass over the panel; by leg 2 the page cache is warm and every leg is flat. Acceptance identical across legs (1186/2018 offered, ~58.8%; same rounds=1027 — deterministic).
- **Conclusion for the stall**: killing first-touch needs a prefetch/pre-touch of the PLE table at load (populate page cache or mlock the lazy tensor explicitly), not `load_mode` — the lazy path needs the fix, per w86's prediction.

K=2 steady verify ≈ **14.7 ms/round at S≈3 rows** (~4.9 ms/row) vs K=7 chained ≈ **40–43 ms/round at S≈8 rows** (~5.2 ms/row) — per-row verify cost is consistent across K; the round cost scales with rows.

## K=7 chained full panel (12 prompts, econ OFF, fresh worker each)

Steady-state (r>15) per-leg means; `proc` carries the per-prompt PLE first-touch cost (fresh worker + novel n-grams), `obs` stays ~25 ms:

| prompt | rounds | S | proc ms | obs ms | pick ms | vres ms | GCAP n/us |
|---|---:|---:|---:|---:|---:|---:|---|
| pcode-1 | 68 | 7.9 | 15.4 | 26.4 | 0.73 | 42.6 | 26/0.31 s |
| pcode-2 | 166 | 1.8 | 22.6 | 8.7 | 0.15 | 31.5 | 36/0.52 s |
| pcode-3 | 83 | 7.8 | **98.0** | 28.7 | 0.74 | **127.5** | 24/0.36 s |
| preason-1 | 76 | 4.4 | 39.7 | 14.6 | 0.49 | 54.9 | 28/0.32 s |
| preason-2 | 142 | 2.7 | 30.6 | 11.5 | 0.22 | 42.3 | 35/0.32 s |
| preason-3 | 45 | 7.8 | 18.2 | 24.6 | 0.87 | 43.8 | 24/0.38 s |
| pedit-1 | 56 | 7.8 | 16.3 | 25.9 | 0.72 | 43.0 | 25/0.28 s |
| pedit-2 | 56 | 7.9 | 15.9 | 25.2 | 0.66 | 41.8 | 26/0.40 s |
| pedit-3 | 36 | 8.0 | 14.4 | 27.7 | 0.69 | 42.9 | 22/0.28 s |
| pprose-1 | 96 | 7.7 | 14.8 | 25.5 | 0.68 | 41.0 | 24/0.31 s |
| pprose-2 | 88 | 7.8 | 12.4 | 26.5 | 0.83 | 39.8 | 24/0.31 s |
| pprose-3 | 86 | 7.7 | 13.8 | 25.1 | 0.74 | 39.7 | 24/0.30 s |

- Warm-cache legs sit at vres ≈ 40–43 ms/round (vs 29.9 ms on the earlier back-to-back k7e leg — that leg enjoyed a hot page cache from the preceding k7 run). `proc` 12–18 ms vs k7e's 2.8 ms is the residual first-touch/novel-ngram cost per fresh worker.
- pcode-3 (98 ms proc, 127.5 vres) and preason-1/2 (S collapse to 4.4/2.7, proc 30–40 ms) are the first-touch-heavy prompts — same signature as the #178 econ stalls, now without the gate (LS_ECON_OFF=1) so the full cost is visible.
- GCAP totals 0.28–0.52 s/leg vs verify totals 1.5–10.5 s → graph capture ≤ ~5% even on the worst leg; never the dominant term.

## Caveats / open items

- `proc` is `llama_process` wall — it bundles decode prep, `set_inputs` (incl. PLE hash+MADV_WILLNEED), graph-reuse check, split execution (CPU gather section), and launch host time. The PLE-fault attribution is by elimination + model-layout evidence + the mlock null result (the only host-side phase that scales with PLE coldness); a definitive sub-split needs timers inside `llama_context::decode`/`compute_splits` (w86's tree — flagged, not patched, to avoid colliding with his verify work). `/tmp/mprof-faults.log` has per-worker min/maj fault deltas for the panel window.
- Locked/unlocked interleave cannot fully separate lock effect from page-cache warmth (only the first leg is cold); the VmLck=970 MiB result independently proves the PLE table was never locked, so the null delta is expected rather than merely underpowered.
- K=7 locked legs not run (w86: K=7 only if time; K=2 set completed with time to spare but K=7 chained legs are ~2× the wall time and the K=2 result already falsified the mechanism).
- `obs` absorbing GPU verify means `verify_us` ≈ wall of (submit + GPU verify + draft ingest + argmax) — the GPU-vs-CPU split inside it is inferred from `logit≈25 µs` (GPU done before logits fetch) and the microbench cross-check, not directly timestamped.

## Reproduce

Worker: `~/scratch/wB1-cpuattr/native/ls-worker-llamacpp` (instrumented copy incl. `LS_LOAD_MODE`; `LS_MPROF=1 LS_GPROF=1 LS_ECON_OFF=1`, `B_ENV=LS_LOAD_MODE=mmap_mlock` for locked legs). Driver: `/tmp/mprof_run.py` on jarvis-ml (arm-B-only `abba.py`, `panel-prompts.json`, `VERIFY_ROWS=8`, `N_DECODE=192`). Queue: `/tmp/mprof_queue.sh` under `flock /tmp/opus-ns-3090.lock`. Analyzer: `/tmp/mprof_analyze.py`. Logs: `/tmp/mprof-k7full/`, `/tmp/mprof-k2{,-lock1,-lock2,-unlock2}/`, earlier `/tmp/mprof-k7/`, `/tmp/mprof-k7e/`. Branch for the env switch: `wB1/ls-load-mode` @ `2ca377b`.
