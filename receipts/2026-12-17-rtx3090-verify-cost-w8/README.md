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

## Where the exact premium goes (`breakdown/`)

`breakdown/` re-runs the probe at one width per process (a 255-token prefill, 4 warm and 24 timed batches) with the CUPTI tracer
(`tools/cupti_kprof.cpp`) and groups kernels by family (`families.py`, output in `families.txt`). Kernel time per batch, CUPTI-traced,
including a share of the prefill (about 2.2 ms per batch of `mmq` in every column):

| | exact W=1 | exact W=8 | stock W=8 |
|---|---:|---:|---:|
| kernel time per batch | 11.55 ms | 31.29 ms | 17.00 ms |
| kernels per batch | 2,512 | 4,001 | 2,945 |

The 14.3 ms exact-minus-stock difference at W=8 is the sum of these (ms per batch, exact W=8 against stock W=8):

| family | exact W=1 | exact W=8 | stock W=8 | exact - stock |
|---|---:|---:|---:|---:|
| `mmvq IQ3_S ncols=1` (expert matmuls, one launch per row) | 1.17 | 8.25 | 0.00 | +8.25 |
| `mmvf` GEMV (f32/f16), 1,234 launches per batch | 0.59 | 4.08 | 0.02 | +4.07 |
| `mmvq Q8_0 ncols=8` | 0.00 | 2.78 | 1.13 | +1.65 |
| `mmvq Q6_K` / `Q5_K` / `t23` / `Q4_K` ncols=8 (dense, batched) | 0.00 | 4.19 | 0.00 | +4.19 |
| `mmvq IQ2_S` / `IQ3_XXS` / `IQ2_XXS` / `IQ2_XS` ncols=1 (expert matmuls) | 0.63 | 3.76 | 0.00 | +3.76 |
| `fattn_f16`, `quantize_q8_1`, `fattn_stream_k_fixup` | 0.69 | 1.35 | 0.22 | +1.13 |
| `mmq (batched)` | 2.26 | 2.27 | 8.38 | -6.11 |
| other | 1.22 | 1.34 | 3.90 | -2.56 |

The expert matmuls run per row on the exact path: IQ3_S takes 8.25 ms at W=8 against 1.17 ms at W=1 (7.1x for 8 rows), so
that is consistent with those launches sharing no weight reads across rows (tokens route to different experts, so even a batched
kernel can share only the experts two rows have in common); the split `mmvf` launches scale the same way (6.9x). The stock path
does the same work through batched `mmq`. The premium is spread across the expert kernels (+12.0 ms), the GEMV launches
(+4.1 ms), the dense batched kernels (+5.8 ms) and attention, quantization and fix-up kernels (+1.1 ms), minus what the stock path
spends in `mmq` and elsewhere (-8.7 ms); no single kernel accounts for it.

## An upper bound that does not depend on any verify kernel

Speedup is tokens per round times the plain step over the round's cost. If verifying the extra rows were free, so that a round cost
one plain step (8.13 ms) plus drafting (3.0 ms at K = 7, 2.5 ms at K = 2, measured in `../2026-12-17-rtx3090-abba-k7` and `-k2`):

| | tokens per round (measured) | speedup with free extra rows | tokens per round needed for 2.5x |
|---|---:|---:|---:|
| K = 7 | 2.295 | at most 1.68x | 3.4 |
| K = 2 | 2.092 | at most 1.60x | 3.3 |

So at the acceptance these panels measured (1.3 accepted drafts per round at K = 7), no verify kernel, however fast or exact, reaches
2.5x on this card: acceptance, and the drafter's own cost, bind before the verify path does. Making the exact verify as cheap as the
stock kernels (about 15 ms at W = 8) would lift a K = 7 round from 0.51x to about 1.0x at the measured acceptance, not to 2.5x. A tree
raises the tokens a round can commit only if it raises acceptance; that is not measured here.

## What a tree would need (derived arithmetic, not a measurement)

The planning estimate of tokens per round for linear chains and trees (a Sequoia-style dynamic program over per-position top-1/2/3
acceptance; not measured here) gives 2.20 tokens for a linear W = 8 chain at top-1 acceptance 0.55, close to the 2.295 measured at
K = 7, so its tree rows are used as the optimistic case. Round cost allowed for 2.5x is tokens per round times 8.13 ms over 2.5:

| drafter regime (top-1 / 2 / 3 acceptance) | tree | tokens per round | round cost allowed, drafting included |
|---|---|---:|---:|
| modest, as DFlash2 here (0.55 / 0.18 / 0.07) | W = 32 | 3.23 | 10.5 ms |
| good, MTP or EAGLE-class (0.68 / 0.16 / 0.06) | W = 16 | 3.69 | 12.0 ms |
| good | W = 24 | 4.04 | 13.1 ms |

Measured costs to compare: a one-row plain step is 8.1 ms, drafting is 2.5-3.0 ms per round, the exact W = 8 verify batch is 29.3 ms and
the stock-kernel one 15.2 ms. A W = 16 round that must fit 12 ms has about 9 ms for sixteen verify rows after drafting, barely more than
one row costs by itself. Under these estimates 2.5x is not reachable on this card by tree verification either, unless a drafter reaches
about 0.68 top-1 acceptance and a verify row costs far less than the 1.0 ms stock kernels charge. Neither is measured here.

## A gap this probe does not explain

The live K=7 panel measured 36.8 ms of verify per round at 5.9 rows on average, where this probe gives 23.5 ms at W = 6 on the
exact path. About 13 ms per round in the worker is not in the kernels measured here. Candidates, none tested: novel
embedding rows read from disk (`../2026-12-17-rtx3090-first-touch-ple-rows`), per-round ring and snapshot work, drafter
feature extraction, and CUDA-graph re-warm when the row count changes (the worker's source says changing the row count
resets graph warm-up). The probe also uses deterministic ids so embedding rows are warm.

## Limits

One run per setting; 255-token prefix only (attention cost grows with prefix); the stock path is not exact and is shown only
as the cost an exact batched kernel would aim at, not as an option.
