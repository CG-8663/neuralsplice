# RTX 3090: what a W-row VERIFY step costs, exact against stock kernels, W = 1..8

Date 2026-12-17. RTX 3090 24 GB (sm_86), llama.cpp `fb8774a7` + `llama-cuda-verify.patch` with the MUL_MAT_ID fix of
`../2026-12-17-rtx3090-mmid-width8`, `GSQ-RCO-IQ3_XXS` GGUF, `n_rs_seq` 7 (the worker's ring), CUDA graphs on. `verify-cost.cpp` is the
earlier 3090 receipt's probe with the maximum width made a variable (`WFP_MAXW`, default 4 as before): ms per W-row all-logit
decode of one sequence after a 255-token prefill, 48 timed batches per width, a warm pass first, deterministic token ids so
embedding rows are warm. `cost-split1.out` is the exact path (`LS_Q4_SPLIT_VERIFY=1`, the one the worker admits);
`cost-split0.out` is the stock batched kernels (`=0`), which are **not** bit-exact and cannot be used for lossless decode.
One run per setting, one card.

## Result

| W | exact, ms per batch | exact, ms per row | stock, ms per batch | stock, ms per row | exact / stock |
|---:|---:|---:|---:|---:|---:|
| 1 | 8.16 | 8.16 | 8.11 | 8.11 | 1.01 |
| 2 | 11.32 | 5.66 | 9.53 | 4.76 | 1.19 |
| 3 | 13.93 | 4.64 | 11.04 | 3.68 | 1.26 |
| 4 | 16.42 | 4.11 | 12.26 | 3.07 | 1.34 |
| 5 | 21.06 | 4.21 | 14.58 | 2.92 | 1.44 |
| 6 | 23.47 | 3.91 | 14.65 | 2.44 | 1.60 |
| 7 | 26.32 | 3.76 | 16.48 | 2.36 | 1.60 |
| 8 | 29.31 | 3.66 | 15.18 | 1.90 | 1.93 |

An extra row costs about **3.0 ms on the exact path** ((29.31 - 8.16) / 7) and about **1.0 ms on the stock kernels**
((15.18 - 8.11) / 7). The exactness premium at W = 8 is 14.1 ms per round, and it grows with W: the split path launches each row
separately, so it shares almost no weight reads across rows.

## What a round has to commit to pay

Speedup is tokens per round times the plain step (8.1 ms) over the round's cost (verify plus drafting; drafting measured at
2.5-3.0 ms per round in `../2026-12-17-rtx3090-abba-k7` and `-k2`). Tokens per round needed:

| | round cost | for 1.0x | for 2.5x |
|---|---:|---:|---:|
| W = 3 exact (K = 2) | 13.9 + 2.5 = 16.4 ms | 2.0 | 5.0 (more than 3 rows) |
| W = 8 exact (K = 7) | 29.3 + 3.0 = 32.3 ms | 4.0 | 9.9 (more than 8 rows) |
| W = 8 stock kernels, not exact | 15.2 + 3.0 = 18.2 ms | 2.2 | 5.6 |

Panel runs committed 2.09 tokens per round at K=2 (0.95x, matching the 2.0 needed here) and 2.30 at K=7 (0.51x, against 4.0 needed).
So with the exact path as it is, **2.5x is not reachable at W = 8 at any acceptance**: it needs more tokens per round than the round
has rows. Even with the stock kernels' cost, which is not exact, W = 8 would need 5.6 of 8 rows accepted per round, against 1.3
accepted drafts measured. Larger trees raise the row count the round can commit but the exact cost per row (3.0 ms) rises with them.
This does not say what a bit-exact batched kernel could cost; it says the target: cost per extra row from 3.0 ms toward 1.0 ms.

## A gap this probe does not explain

The live K=7 panel measured 36.8 ms of verify per round at 5.9 rows on average, where this probe gives 23.5 ms at W = 6 on the
exact path. About 13 ms per round in the worker is not in the kernels measured here. Candidates, none tested: novel
embedding rows read from disk (`../2026-12-17-rtx3090-first-touch-ple-rows`), per-round ring and snapshot work, drafter
feature extraction, and CUDA-graph re-warm when the row count changes (the worker's source says changing the row count
resets graph warm-up). The probe also uses deterministic ids so embedding rows are warm.

## Limits

One run per setting; 255-token prefix only (attention cost grows with prefix); the stock path is not exact and is shown only
as the cost an exact batched kernel would aim at, not as an option.
