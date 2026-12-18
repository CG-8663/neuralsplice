# RTX 3090: Strata Balanced, plain decode against native MTP, with frozen expert placement

Date 2026-12-18. RTX 3090 24 GB (sm_86), `strata-q4-lite` built for sm_86 (no `Q4LITE_BW_Q4` option in this tree), pack
`Qwen4-35B-A3B-Balanced.strata` (22.6 GB; the engine reports 18.20 GiB of experts), `Qwen4-35B-A3B-PLE-Q4.gguf` (`--ple-io ram`),
native MTP pack, `--vram-reserve-mib 6000`, `--usage-swaps 0 --usage-profile off` (placement frozen, unlike the first run, which
drifted), 12 prompts, 192 greedy tokens each, one process per K (K = 2 first, then K = 1, same box, same hour). The engine's own
panel runs plain decode and then native-MTP speculation on each prompt and compares the token IDs. The card was capped as
in every run here: watchdog at 20,000 MiB total, peak 18,773 MiB with a 1.8 GiB resident neighbour (`card.txt`). Raw logs are
`panel-k2.log` and `panel-k1.log`; `summary.txt` is the parsed table.

## Result (`summary.txt`)

| | plain tok/s (min / median / max) | MTP tok/s, pooled | MTP over plain, pooled | identical to plain |
|---|---:|---:|---:|---:|
| K = 2 | 21.8 / 24.4 / 28.6 (pooled 24.7) | 47.9 | 1.94x | **10 of 12** |
| K = 1 | 21.2 / 40.8 / 63.0 (pooled 39.4) | 74.2 | 1.88x | **10 of 12** |

- **Plain decode on this card is 21-63 tok/s, and it is not steady.** In the K = 1 process it rises from 21 to 63 tok/s over
  the twelve prompts. In the late prompts (7-11), where plain is 55-63 tok/s, MTP is 1.30-1.51x plain. The pooled 1.9x is
  therefore mostly MTP hiding a slow, cold baseline.
- **Not lossless.** Prompts 2 and 8 differ from plain at the same tokens (160 and 94) at both K = 1 and K = 2, so the mismatch is
  deterministic and not run-to-run noise. 10 of 12 are identical.
- **Absolute speed.** The best single MTP leg is 95.9 tok/s (K = 1, prompt 6). Pooled MTP is 47.9 (K = 2) and 74.2 tok/s (K = 1).
  llama.cpp plain on this card in `../2026-12-17-rtx3090-abba-k2` is 111.9 tok/s. The prompt sets differ, so the comparison is
  indicative: on this card, under this cap, Strata Balanced is slower than llama.cpp plain even with MTP.
- **The figure of 236.68 tok/s was not reproduced here.** Its pack, flags and expert placement are not in our receipts.

## Why plain decode drifts: the engine says so

The load log (`panel-k2.log`) reports 6,375 experts (12.37 GiB, 62.3%) on the card and the rest in pinned host memory, "nothing is read from
the drive". It also reports that the 10.7 GiB PLE table could not be locked in RAM: "this program may lock only 7.8 GiB
(RLIMIT_MEMLOCK) ... reading rows from the drive". `ulimit -l` on the box is 8,221,196 KB (7.84 GiB), below the table. So PLE rows are
read from the drive on first touch and held only in reclaimable page cache. That is the same mechanism measured in llama.cpp in
`../2026-12-17-rtx3090-first-touch-ple-rows` (a never-seen token costs 4-6 ms; a sequential read of a model shard on this box ran at
about 41 MB/s and did not stay cached). The rise from 21 to 63 tok/s inside one process fits a page cache filling with PLE rows; this
receipt did not test it by raising the limit or pre-reading the table. **Follow-up:** `../2026-12-18-rtx3090-strata-mtp-memlock` raised the limit and
re-ran: plain decode on the same build went from 24.7 to 86.3 tok/s and MTP over plain from 1.94x to 1.003x. Read the pooled ratios above through that.

## Limits

- **The panel runs plain first on each prompt, then MTP**, so MTP runs after plain has touched the same rows. That favours MTP, and the
  pooled ratios above are probably high. An interleaved plain / MTP / MTP / plain order is not what this panel does.
- One card, one pack (the only Strata pack on the box), one run per K, 12 prompts that are not the llama.cpp panel's.
- 62.3% of experts on the card under the 16 GiB-class cap; full residency is not possible with this 22.6 GB pack beside a neighbour.
- The mismatch on prompts 2 and 8 is reported as the engine's own comparison; it was not diagnosed here.

## What it changes

Stacking a Strata speculative path on a "+25% over 236 tok/s" is not supported on this box: plain is 21-63 tok/s here, MTP adds
1.3-1.5x over a warm plain, and two prompts are not identical. The nearest lever is environmental: a memlock limit above the PLE
table (a system setting, not changed from this account) would show whether the baseline settles near its 63 tok/s high-water mark.
