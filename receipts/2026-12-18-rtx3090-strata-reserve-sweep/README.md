# RTX 3090: Strata with more experts on the card (reserve 6000, 5000, 4000 MiB), plain against native MTP at matched placement

Date 2026-12-18. One controlled sweep approved for a ceiling of 22,500 MiB total card memory. RTX 3090 24 GB, Strata `strata-q4-lite` BW-kernel build, fast mode,
`RLIMIT_MEMLOCK` unlimited (PLE table locked), Balanced pack, native MTP pack, frozen placement (`--usage-swaps 0 --usage-profile off`), **one variable:**
`--vram-reserve-mib` (the card memory the engine keeps free after its expert cache; lower means more experts on the card). A 1 s watchdog on total card memory killed
the engine's PID at 22,400 MiB (it never fired); the start gate skipped any process that began with 4,000 MiB or more already on the card (none did). Each M process is the
engine's panel with MTP K = 2 on the 12 prompts x 192 greedy tokens, running plain and then MTP **in the same process, so placement matches on both sides.**
`summary.txt` is parsed from the logs here; `run.out` is the script's log; `peaks.txt` the 1 s samples.

## Result (`summary.txt`)

| process | reserve | experts on card | plain tok/s | MTP K=2 tok/s | MTP / plain | identical to plain | peak card MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| M6000 | 6000 | 59.9% | 81.85 | 104.07 | 1.271x | 12/12 | 19,521 |
| M5000 | 5000 | 65.8% | 90.60 | 115.37 | 1.273x | 12/12 | 20,519 |
| M4000 | 4000 | **71.8%** | **101.99** | **128.57** | 1.261x | 12/12 | 21,517 |
| M6000b (repeat of the first) | 6000 | 59.9% | 81.53 | 103.92 | 1.275x | 12/12 | 19,521 |

- **Every 1,000 MiB of reserve moved ~6 points of experts onto the card** (59.9, 65.8, 71.8) and raised plain decode by 8.75 then 11.4 tok/s (1.5 then 1.9 tok/s per point) and MTP by 11.3 then 13.2.
  The curve is not flattening by 71.8%: the second step is larger than the first.
- **The speculative ratio does not move with placement:** 1.271x, 1.273x, 1.261x, 1.275x. More experts on the card speed plain and MTP alike, by about 25% from 59.9% to 71.8%. It does not make speculation pay more.
- **Repeatable:** the repeat at reserve 6000 matches the first to 0.4% (plain 81.53 against 81.85, MTP 103.92 against 104.07).
- **Lossless on every point** by the engine's own comparison (12/12 each), peaks 19.5, 20.5 and 21.5 GiB against the 22.4 GiB kill line.
- **Absolute:** Strata plain reaches 102 tok/s and MTP 128.6 tok/s at 71.8% of experts on the card, against llama.cpp plain at 111.9 tok/s on this card (`../2026-12-17-rtx3090-abba-k2`; a different prompt set and a
  different engine and quant, so 1.15x is indicative and not a lossless speedup of one model).

## What was not obtained, and a correction

- **moe_routed time and the routed-hit rate were not measured.** `--profile` on a plain process printed no profile section and no hit-rate line, and slowed decode to 66 tok/s (`P4000.log`; the 68.7% in that log
  is a different placement, below). The other two profile points (P5000, P6000) were stopped. The engine's profile sections appear in tree mode in another lane's runs. So the mechanism behind the gain, that
  experts off the card are read over PCIe from pinned memory on each use, is **not measured here**; it is the natural reading and the speed gain fits it.
- **Correction to `../2026-12-18-rtx3090-strata-placement-vs-speed` and to messages sent about it:** I attributed the card memory free at the engine's start to what other processes held on the card. This sweep
  contradicts that as the whole story. `P4000` started with 17.33 GiB free and `M4000` with 17.84 GiB while the card held 1,810 and 1,808 MiB at the start; the plain-only processes of the earlier interleave also started with less free (17.07 and
  17.33 GiB) than the MTP processes (17.83 GiB). So the free-at-start figure differs by about 0.5 GiB between plain-only and MTP processes for a reason not established here (not a neighbour). What stands: the share of experts on the card
  follows that figure and the reserve at about 6 points per GiB, and plain speed follows the share. The cost per GiB therefore also differs between process types, and plain-only against MTP comparisons must be same-process, as the M processes are.

## Limits

One card, one pack, 12 prompts, one run per point (plus the repeat at 6000). Placement was moved by reserve only; nothing was tried below 4,000 MiB because the fit puts the peak at about 22.5 GiB there, at the ceiling.
The relation above 71.8% is not measured.
