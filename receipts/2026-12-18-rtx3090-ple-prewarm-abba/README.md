# RTX 3090 PLE prewarm ABBA: warm and cold page-cache verdicts

**Date:** 2026-12-18 · **Host:** RTX 3090 24 GB
**Model:** Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS (llama.cpp fb8774a + managed-decode patch set + `llama-ple-prewarm.patch`)
**Arm:** managed decode, in-worker DFlash2 drafter (`--draft-n-max 7`), 12 panel prompts, `N_DECODE=192`, fresh worker process per prompt
**Question (coordinator directive):** does `LS_PLE_PREWARM` (willneed/populate on the lazy 20.75 GiB `per_layer_token_embd` host table) make decode faster with 0-ULP parity, well enough to ship default-on?

## Method

Two ABBA series, all legs under the shared GPU flock, `free -g`/page-cache state logged around every leg. One pass per arm — treat deltas as single-sample, not distributions:

- **Warm ABBA** — page cache already resident: `off → willneed → populate → off` (`off1/wn/pop/off2`).
- **Cold ABBA** — `posix_fadvise(DONTNEED)` on both model shards before every leg (evicted 21.76 GB in 21 calls; `Cached` dropped ~44.8 → ~7.2 GB each time): `off → willneed → populate` (`coldoff/coldwn/coldpop`).

Per-prompt `decode_s` (wall seconds for 192 tokens) is the judge per the verify lane's criteria; `verify_us`/`obs`/`proc` phase boundaries are not compared across arms (they shift under prewarm by construction). Token parity is checked on the emitted `ids` rows, not acceptance counts (draft acceptance legitimately varies run to run; the verified token stream must not).

## Warm ABBA — no steady-state difference

Pooled decode_s over 12 prompts:

| leg | env | decode_s sum | leg wall (12 workers) |
|---|---|---:|---:|
| off1 | — | 42.38 (first leg after idle; pcode-1 = 7.00 s first-touch outlier) | 212 s |
| wn | `willneed` | 28.98 | 193 s |
| pop | `populate` | 28.76 | 936 s |
| off2 | — | 29.13 | 193 s |

`wn`, `pop`, `off2` are within ~1% of each other on decode. The `pop` leg's wall time shows the price: its first worker paid **151.06 s** of `MADV_POPULATE_READ` at load (most of the 20.75 GiB table had never been demand-faulted, so "warm" legs still had it mostly cold on disk); later workers paid ~2.6 s each.

## Cold ABBA — populate removes the first-touch stalls

Each leg evicted the model shards first (`Cached` ≈ 7.2 GB at leg start). Per-prompt decode_s:

| prompt | coldoff | coldwn | coldpop |
|---|---:|---:|---:|
| pcode-1 | 3.10 | 3.11 | — (readiness error, see caveats) |
| pcode-2 | 3.52 | 3.51 | 2.81 |
| pcode-3 | 12.42 | 3.58 | 2.86 |
| pedit-1 | 2.47 | 2.41 | 1.92 |
| pedit-2 | 2.37 | 2.39 | 1.93 |
| pedit-3 | 39.48 | 1.57 | 1.22 |
| pprose-1 | 4.21 | 2.83 | 3.17 |
| pprose-2 | 3.77 | **66.42** | 2.97 |
| pprose-3 | 3.71 | 4.10 | 2.90 |
| preason-1 | 2.19 | 2.03 | 1.71 |
| preason-2 | 3.80 | 3.88 | 2.91 |
| preason-3 | 2.00 | 2.12 | 1.53 |
| **sum (12 / common-11)** | **83.04 / 79.94** | **97.95 / 94.84** | **25.93 / 25.93** |
| **leg wall** | **409 s** | **401 s** | **1502 s** |

Honest reading (single pass per arm):

- **The pooled 3.08× (79.94 → 25.93 s) is outlier-driven.** Two off-arm stalls — pedit-3 (39.48 s) and pcode-3 (12.42 s) — carry 51.9 s of the 79.94 s total. On the 9 non-stall prompts the comparison is **28.04 s (off) vs 21.85 s (populate) = 1.28×**. The real product claim is *cold stall removal*: worst prompt 39.5 → 1.2 s, and no prompt exceeds ~3.2 s under populate.
- **willneed is worse than off on cold cache** (94.84 vs 79.94 s): `MADV_WILLNEED` returns in 0.0–0.5 ms and the readahead loses the race to demand faults — pprose-2 alone stormed 66.4 s. Confirms the reviewer's prediction; willneed should not be the default.
- **populate leg wall 1502 s vs ~400 s** includes the first-worker populate (97.95 s) plus the pcode-1 readiness-timeout gap (below). Per-worker populate once the table is page-cache resident: **2.1–2.5 s**.

## Spawn-to-done latency per arm (fresh worker per prompt, 12 prompts)

| series | arm | leg wall | decode sum | populate cost inside |
|---|---|---:|---:|---|
| warm | off1 | 212 s | 42.38 | — |
| warm | willneed | 193 s | 28.98 | ~0 ms/worker |
| warm | populate | 936 s | 28.76 | 151.06 s first worker, ~2.6 s × 11 |
| warm | off2 | 193 s | 29.13 | — |
| cold | off | 409 s | 83.04 | — |
| cold | willneed | 401 s | 97.95 | ~0 ms/worker |
| cold | populate | 1502 s | 25.93 (11 prompts) | 97.95 s first worker, ~2.3 s × 10, + readiness gap |

Production note: a long-lived serving worker pays populate **once per process lifetime** (~98–151 s cold, ~2.5 s warm-cache) and then never pays a first-touch stall — the fresh-worker-per-prompt panel is the worst case for the prewarm tax and still comes out ahead on decode for every prompt.

## Parity — 0-ULP

Emitted token `ids` are byte-identical across arms:

- Cold ABBA: **11/11 common prompts IDENTICAL** across coldoff/coldwn/coldpop (pcode-1 absent only in coldpop — readiness error, below).
- Warm ABBA: **12/12 prompts IDENTICAL** across off1/wn/pop/off2.
- `VmLck` stays 0 under populate (page cache only, not mlock) — consistent with the earlier `mmap_mlock` null result: the lazy tensor bypasses locking but not `MADV_POPULATE_READ`.

## Caveats

- **pcode-1 readiness error (coldpop only):** the first worker's populate+load exceeded the 120 s-class readiness window on a fully cold cache; the request returned `worker readiness` and the worker process was observed still running afterward (orphaned, ~21 GB RSS, later completed populate). Fix shipped in this PR: `splice up` now scales `--ready-wait`/`--respawn-wait` to ≥300 s when the effective prewarm mode is populate (willneed/off unaffected; explicit `--ready-wait` still wins via `max()`). Deployments can also populate at boot or pass a longer window.
- willneed measured *worse* than off on cold cache — do not ship it as default.
- Page-cache residency is the mechanism; under memory pressure the table can be evicted again and the next cold worker pays the ~98–151 s populate (still cheaper than per-prompt fault storms for any worker that serves more than a couple of prompts).
- Single pass per arm; the non-stall 1.28× and the stall-removal claim should be replicated before being quoted as a distribution.

## Verdict and what shipped

`populate` is verified faster on cold decode (stall removal; 1.28× on non-stall prompts, 3.08× pooled) with 0-ULP token parity → **default-on**, per the coordinator's gate. `LS_PLE_PREWARM=willneed|1` remains for experiments, `=off|0|none` opts out, and the `#else` path warns on llama builds without `ple_prewarm` support. Changes in this PR:

- `ls_worker_llamacpp.cpp`: `mparams.ple_prewarm = 2` when `LS_PLE_PREWARM` is unset; logs `LS_PLE_PREWARM effective=N` at startup so the resolved mode is verifiable (`ple_prewarm=0` produces no fork log line).
- `splice_cli.py`: `--ready-wait`/`--respawn-wait` floor of 300 s when populate is the effective mode.
- Worker pin updated.
