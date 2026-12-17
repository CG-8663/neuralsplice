# Strata on the RTX 5060 Ti: verify-window cost and native MTP speculation (Qwen4-35B-A3B Compact)

Engine: Strata `strata-q4-lite` 0.1.75.2 (the standalone engine the `.strata` builds run on), RTX 5060 Ti
16 GB, Compact build with the model's MTP sidecar and the PLE-Q4 table, all from the public
`strata-engine/Qwen4-35B-A3B-Strata` repository. Every routed expert is on the card
(`8189 of 8189 MiB of experts on the card (100.0 % of the experts)`, 0 drive reads). The three files' SHA-256 match
the repository's published `SHA256SUMS.txt` (Compact `57bd0ebb...a4829`, MTP `a88c15d2...bcbc2`,
PLE-Q4 `2d98fe1c...cda2c60`; `sha256sum -c` OK on all three).

## Files

- `bench-window.log`: `--bench-window 1,2,3,4,5,6,8 --reps 20` on the 74-token prompt `pcode-1`. The engine
  reports the plain decode step and the cost of a graph verify window of N tokens (greedy continuation,
  all accepted).
- `panel-k1.log`, `panel-k2.log`, `panel-k3.log`: `--prompts <12 id lists> --gen 192 --mtp <sidecar> --spec K`.
  The engine runs each prompt plain and then speculatively and compares the ids (`IDENTICAL`), with tok/s
  and acceptance per step. The 12 prompts are the held-out panel of
  `receipts/2026-12-16-5060ti-ngram-managed/reference.json` (4 kinds x 3).

Paths in the logs are replaced (`HOME`, `PACKS`); nothing else was edited.

## Results

Window cost (ms): plain 10.024, N=2 11.878, N=3 14.758, N=4 17.775, N=5 19.706, N=6 22.641, N=8 28.871.

| K | plain tok/s | spec tok/s | speedup | tokens/round | acceptance by step |
|---|---:|---:|---:|---:|---|
| 1 | 91.25 | 129.56 | 1.42x | 1.77 | 0.766 |
| 2 | 93.42 | 123.46 | 1.32x | 2.24 | 0.739 / 0.660 |
| 3 | 93.51 | 107.94 | 1.15x | 2.47 | 0.738 / 0.644 / 0.477 |

12/12 prompts identical at every K.

## Limits

- "Identical" is against Strata's own plain decode, not the llama.cpp stock reference: the two engines
  use different quantizations.
- This is Strata's own speculation. No NeuralSplice worker (`ls-worker-strata`) took part, so it is not
  a managed-decode receipt and does not change that table row.
- One card, one run per K, no repeat-order control (plain is re-measured inside each run: 91-94 tok/s).
- The window curve is an isolated microbenchmark; a speculation round costs ~1.7-1.8 ms more per drafted
  token than its window (see the paper section), which this directory does not decompose further.
