# RTX 3090 PLE prewarm ABBA: warm and cold page-cache verdicts

**Date:** 2026-12-18 · **Host:** RTX 3090 24 GB
**Model:** Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS (llama.cpp fb8774a + managed-decode patch set + `llama-ple-prewarm.patch`)
**Arm:** managed decode, in-worker DFlash2 drafter (`--draft-n-max 7`), 12 panel prompts, `N_DECODE=192`, fresh worker process per prompt
**Question (coordinator directive):** does `LS_PLE_PREWARM` (willneed/populate on the lazy 20.75 GiB `per_layer_token_embd` host table) make decode faster with 0-ULP parity, well enough to ship default-on?

## Method

Two ABBA series, all legs under the shared GPU flock, `free -g`/page-cache state logged around every leg:

- **Warm ABBA** — page cache already resident: `off → willneed → populate → off` (`off1/wn/pop/off2`).
- **Cold ABBA** — `posix_fadvise(DONTNEED)` on both model shards before every leg (evicted 21.76 GB in 21 calls; `Cached` dropped ~44.8 → ~7.2 GB each time): `off → willneed → populate` (`coldoff/coldwn/coldpop`).

Per-prompt `decode_s` (wall seconds for 192 tokens) is the judge per the verify lane's criteria; `verify_us`/`obs`/`proc` phase boundaries are not compared across arms (they shift under prewarm by construction). Token parity is checked on the emitted `ids` rows, not acceptance counts (draft acceptance legitimately varies run to run; the verified token stream must not).

## Warm ABBA — no steady-state difference

Pooled decode_s over 12 prompts:

| leg | env | decode_s sum |
|---|---|---:|
| off1 | — | 42.38 (first leg after idle; pcode-1 = 7.00 s first-touch outlier) |
| wn | `willneed` | 28.98 |
| pop | `populate` | 28.76 |
| off2 | — | 29.13 |

`wn`, `pop`, `off2` are within ~1% of each other. On a warm page cache prewarm buys nothing — as expected, since the lazy table is already faulted in.

## Cold ABBA — populate is the only arm that works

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

- **populate: 3.08× faster than off** on the 11 common prompts (79.94 → 25.93 s), and faster than the *warm* pooled number — it faults the whole table up front instead of paying scattered demand faults.
- **willneed is worse than off on cold cache** (94.84 vs 79.94 s): `MADV_WILLNEED` returns in 0.0–0.5 ms and the readahead loses the race to demand faults — pprose-2 alone stormed 66.4 s. Confirms the reviewer's prediction; willneed should not be the default.
- Stall prompts all clean under populate: pedit-3 39.5 → 1.22 s, pcode-3 12.4 → 2.86 s, pprose-2 66.4 (willneed) → 2.97 s.

## Parity — 0-ULP

Emitted token `ids` are byte-identical across arms:

- Cold ABBA: **11/11 common prompts IDENTICAL** across coldoff/coldwn/coldpop (pcode-1 absent only in coldpop — readiness error, below).
- Warm ABBA: **12/12 prompts IDENTICAL** across off1/wn/pop/off2.
- `VmLck` stays 0 under populate (page cache only, not mlock) — consistent with the earlier `mmap_mlock` null result: the lazy tensor bypasses locking but not `MADV_POPULATE_READ`.

## Populate cost (the price side)

`ple_prewarm=2` timings logged per worker (`load_tensors: ple_prewarm=2 'per_layer_token_embd.weight' 21760487424 bytes in X ms`):

- Cold cache (first worker after eviction): **97.95 s** (~222 MB/s).
- Warm page cache (subsequent fresh workers, both ABBA series): **2.1–2.7 s** each.
- Warm-ABBA `pop` first worker paid **151.06 s** — most of the 20.75 GiB table was never demand-faulted by decode, so "warm" legs still had most of the table cold on disk.

So populate is a deploy-time/boot-time cost (~1.5–2.5 min cold, ~2.5 s per fresh worker once resident), not a per-request cost — matching the earlier smoke estimate of ~18 min at idle I/O priority under heavier contention.

## Caveats

- **pcode-1 readiness error (coldpop only):** the first worker's populate+load exceeded the driver's readiness window on a fully cold cache; the request returned `worker readiness` and the worker process was observed still running afterward (orphaned, ~21 GB RSS, later completed populate). Deployments should populate at boot/deploy time or allow a longer ready window before first request. This is the one real regression surface of default-on.
- willneed measured *worse* than off on cold cache — do not ship it as default.
- Page-cache residency is the mechanism; under memory pressure the table can be evicted again and the next cold worker pays the ~98 s populate (still cheaper than per-prompt fault storms).

## Verdict and what shipped

`populate` is verified faster (3.08× cold decode) with 0-ULP token parity → **default-on**, per the coordinator's gate. `LS_PLE_PREWARM=willneed|1` remains for experiments, `=off|0|none` opts out, and the `#else` path warns on llama builds without `ple_prewarm` support. Change: `ls_worker_llamacpp.cpp` defaults `mparams.ple_prewarm = 2` when `LS_PLE_PREWARM` is unset (env-gated escape preserved). Warm-cache steady state is unchanged (~29 s pooled, within noise).
