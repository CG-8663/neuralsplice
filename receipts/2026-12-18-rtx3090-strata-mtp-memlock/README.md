# RTX 3090: Strata Balanced plain against native MTP with the 10.7 GiB PLE table locked in RAM

Date 2026-12-18. Same card, pack, prompts, flags and watchdog as `../2026-12-18-rtx3090-strata-mtp-baseline`, run after `RLIMIT_MEMLOCK` was
raised to unlimited on the box (fresh session; `card.txt`). The engine now logs `PLE table: locked in RAM (10.7 GiB ...)` where the
earlier run logged that the lock failed. Frozen placement (`--usage-swaps 0 --usage-profile off`), reserve 6000, 12 prompts, 192 greedy tokens, one
process per run, plain then MTP on each prompt, 59.9-62.3% of experts on the card, watchdog peak 19.3-19.5 GiB total with a 1.8 GiB resident
neighbour. `summary.txt` is parsed from the engine logs in this directory.

## Result

| run (K = 2 unless noted) | plain tok/s (min / median / max) | MTP tok/s | MTP over plain | identical to plain |
|---|---:|---:|---:|---:|
| old build, memlock 7.8 GiB (the earlier receipt) | 24.7 (21.8 / 24.4 / 28.6) | 47.9 | 1.94x | 10/12 |
| old build, **memlock unlimited** | **86.3** (69.2 / 83.4 / 111.3) | 86.5 | **1.003x** | 10/12 |
| other build (BW kernels), fast mode, memlock unlimited | 81.1 (64.1 / 77.8 / 108.0) | 101.5 | 1.252x | 12/12 |
| same, K = 1 | 81.6 (64.1 / 77.9 / 109.3) | 99.3 | 1.217x | 12/12 |
| same, **EXACT** (bitwise) mode | 85.6 (68.7 / 83.0 / 110.6) | 91.7 | 1.072x | 12/12 |

## What it shows

1. **The lock was the baseline.** Plain decode went from 24.7 to 86.3 tok/s on the same build with only the limit changed    (3.5x). Plain still varies by prompt, 69 to 111 tok/s, in the same pattern in all three locked runs (about 65-70 on prompt 0, 107-111 on
   prompts 9-11, the three shortest prompts at 43-49 tokens), so that variation follows the prompts and is not a cache filling. The earlier run's
   "21 to 63 tok/s" climb inside one process, with a different shape, is what the drive reads looked like.
2. **The earlier 1.9x from MTP was a cold baseline.** On the old build with the table locked, MTP is 1.003x plain (86.5 against 86.3 tok/s), at the
   same 2.37 tokens per round it had before. The speculation did not get worse; the plain it was measured against got 3.5x faster.
3. **Mismatches survive the lock on the old build** (prompts 2 and 8, 10/12 identical both times), so they are not a cold-cache effect.
   The other build is identical on all 12 in both modes. The two builds are different source trees (the second is another lane's build with
   the `Q4LITE_BW_Q4` kernels and later changes), so this does not say which change removed the mismatch.
4. **On that build MTP is 1.25x plain in fast mode and 1.07x in bitwise-exact mode** (101.5 and 91.7 tok/s against plain at 81-86; the plain legs
   differ by up to 6% between runs; that spread is placement, 59.9% of experts on the card for the fast runs and 61.9% for the exact run, so the exact
   run had the *better* placement and still the slower MTP: the fast-against-exact gap is, if anything, understated). The fast mode is not bitwise by its own header comment; both gave 12/12
   identical token IDs here.
5. **Absolute speed:** Strata plain is 81-86 tok/s and its best MTP pooled figure is 101.5 tok/s on this card, against llama.cpp plain at 111.9
   (`../2026-12-17-rtx3090-abba-k2`, a different prompt set). The 236.68 tok/s figure is not reproduced.

## Process-level interleave (`interleave/`)

The runs above run plain before MTP on each prompt. To test whether that order matters now that the PLE table is locked, the other build
(fast mode, K = 2, same flags) was run as four processes in the order P M M P, where P has no `--mtp` (plain decode only) and M runs the
engine's panel (plain, then MTP, per prompt). All four logged `PLE table: locked in RAM`; the watchdog peak was 19.5-19.8 GiB total (kill at
20 GiB). `interleave/summary.txt` is parsed from the four logs.

| process (in order) | plain tok/s | MTP tok/s | identical |
|---|---:|---:|---:|
| P1 (plain only) | 77.37 | | |
| M1 | 81.99 | 104.25 | 12/12 |
| M2 | 81.79 | 104.16 | 12/12 |
| P2 (plain only) | 75.17 | | |

- **MTP is reproducible to 0.1%** across the two M processes (104.25 and 104.16 tok/s; 2.39 tokens per round both times).
- **The plain-only processes are slower than the plain legs inside the M processes** (76.3 against 81.9 tok/s mean, 7%), the same on both sides of the M
  pair, so it is not drift across the session. **The cause is placement**, found afterwards (`../2026-12-18-rtx3090-strata-placement-vs-speed`): P1 and P2 started with
  17.33 and 17.07 GiB of card memory free and put 56.9% and 55.4% of the experts on the card, M1 and M2 started with 17.83 GiB and put 59.9%, and plain speed follows that share at
  about 1.6 tok/s per point (r = 0.993 over eight processes). The earlier wording that the MTP pack or the experts pinned in RAM might explain it is withdrawn.
- **MTP over plain is therefore 1.27x**, against the plain legs run in the same process, where placement matches on both sides. The 1.37x against the plain-only processes
  compares different placements and **should not be quoted.** The 1.27x agrees with the 1.25x of the earlier run. With the table locked in RAM, plain no longer
  warms rows that MTP then reuses, which is why the plain-first order does not inflate the ratio here (an inference from the 1.25x / 1.27x agreement, not tested by a spec-first order).
- The run was delayed by two long-running filesystem scans from another lane on the same box (kswapd at 50%, GPU idle while an expert load stalled): one
  process took 33 minutes instead of 9. The delayed process's decode figures (M2) match the undelayed M1 (81.79 against 81.99 plain, 104.16 against
  104.25 MTP), so the delay shows no effect on them.

## Limits

The per-prompt order inside each process is plain then MTP; the process-level interleave above is P M M P, not a full ABBA with repeats. One card, one pack, one run per row, 12 prompts that
are not the llama.cpp panel's. 59.9-62.3% of experts on the card, so a pack that fits the card entirely would behave differently. The old and
other builds differ in more than one respect. The exact-mode run used the same flags and lock; it was queued behind other work and ran alone on the
card.
