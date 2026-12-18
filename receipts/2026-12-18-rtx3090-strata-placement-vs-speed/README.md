# RTX 3090: Strata plain-decode speed follows the share of experts on the card, which follows the VRAM free when the engine starts

Date 2026-12-18. No new GPU run: this reads the engine logs of the locked-table runs already in `../2026-12-18-rtx3090-strata-mtp-memlock` and
`../2026-12-18-rtx3090-strata-verify-kprof`. Each log states how many of the experts the engine put on the card ("N of M MiB of experts on the card (P %)")
and how much card memory was free before placement ("card free before X GiB"). `placement_table.py` extracts both, computes each process's pooled plain-decode
tok/s from the same log, fits, and prints `placement-table.txt`. The traced kprof runs are listed and excluded from the fit (the tracer slows decode about 1.3x).

## Result (`placement-table.txt`)

| process | experts on card | card free at start | plain tok/s |
|---|---:|---:|---:|
| interleave P2 | 55.4% | 17.07 GiB | 75.17 |
| interleave P1 | 56.9% | 17.33 GiB | 77.37 |
| four processes (BW fast K = 2, K = 1; interleave M1, M2) | 59.9% | 17.83 GiB | 81.1 to 82.0 |
| BW exact K = 2 | 61.9% | 18.18 GiB | 85.56 |
| old build K = 2 | 62.3% | 18.23 GiB | 86.26 |

- **Plain speed = -13.0 + 1.59 x (% of experts on card), r = 0.993** over eight untraced processes spanning 55.4 to 62.3%: about **1.6 tok/s (2%) per percentage point**.
- **% of experts on the card = -45.7 + 5.92 x (GiB free when the engine started), r = 1.000:** about **6 points per GiB**. All of these runs used the same
  `--vram-reserve-mib 6000`, so the card memory the engine saw free at start set the placement. **What set that figure is not established** (an earlier version of this
  README said other processes' VRAM; `../2026-12-18-rtx3090-strata-reserve-sweep` contradicts it: a plain-only and an MTP process started with 17.33 and 17.84 GiB free at the same
  1.8 GiB of card use).
- Both fits are over a narrow range (about 7 points, five distinct x values) and say nothing about what happens above 62.3%; the engine's own profile elsewhere reports 97.1% of
  routed expert reads served from the card at 67.7% of experts, so the curve must flatten before 100%.

## What it explains

1. **Differences between runs that looked like noise.** `../2026-12-18-rtx3090-strata-mtp-memlock` reported that plain-only processes ran 7% slower than the plain legs inside the
   MTP processes and left the cause open. It is placement: the plain-only processes started with 17.07 and 17.33 GiB free (55.4 and 56.9% of experts on the card) and the MTP processes with 17.83 GiB
   (59.9%). The ratio of MTP to the plain run **in the same process** (1.27x) has matching placement on both sides; the 1.37x against the plain-only processes does not and should not be quoted.
2. **Other lanes' plain baselines.** A 101.5 tok/s plain from a two-prompt run and an 81 to 86 tok/s plain from twelve prompts differ in prompts and in placement (the tree-16 profile reports 67.7% of experts on the card
   against 60% here). The fit put 67.7% at about 95 tok/s on these prompts. The later reserve sweep measured it directly: 90.6 tok/s at 65.8% and 102.0 at 71.8% (about 94 at 67.7% by interpolation), so the extrapolation held.
3. **Any Strata benchmark on this card must record the card memory free at start and the share of experts on the card.** A difference of 1 GiB in the free figure moves the placement 6 points and
   plain decode about 9 tok/s (11%), larger than most of the effects measured in these receipts, and it differs by about 0.5 GiB between plain-only and MTP processes, so plain-only and MTP
   figures must come from the same process. `../2026-12-18-rtx3090-strata-reserve-sweep` then moves the placement deliberately through the reserve (59.9, 65.8, 71.8%).

## What it does not show

- It does not show *why* more experts on the card is faster. The natural reading is that experts not on the card are read over PCIe from pinned host memory on each use, so fewer
  misses mean less of that, and a hit-rate by placement would confirm it; the logs of these runs do not print a hit rate. A `--profile` attempt on plain decode in the reserve sweep printed neither a profile
  section nor a hit rate (and slowed decode to 66 tok/s), so the MoE time against the on-card share was not measured.
- It does not separate the effect of placement from other differences between processes (build, process order); the old build and the BW builds fall on one line, which suggests builds matter less.
- One card, one pack, 12 prompts; placement here moved only through differences in the free figure the engine saw at start (reserve was constant).
