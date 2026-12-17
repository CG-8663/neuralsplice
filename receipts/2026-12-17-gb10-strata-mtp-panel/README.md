# Strata own-MTP speculation, K sweep, Qwen4-35B-A3B Compact on DGX Spark GB10

Matched ABBA panel: plain decode (A) vs `--mtp --spec K` (B), K in {1, 2, 3},
the same 12-prompt x 192-token decode panel per leg, four legs per K in
P1 M1 M2 P2 order. Every spec leg reports IDENTICAL token streams against the
plain decode of the same run; plain tok/s is pooled over all four legs.

- Hardware: NVIDIA GB10 (DGX Spark), CUDA cc 12.1, unified memory.
- Engine: `strata-q4-lite` (Strata q4_lite geometry), model
  `Qwen4-35B-A3B-Compact.strata` + `Qwen4-35B-A3B-PLE-Q4.gguf` +
  `Qwen4-35B-A3B-MTP.strata` drafter.
- No NeuralSplice worker took part: this is the engine's own MTP speculation,
  shown for completeness and labelled as such in `tab:engines`.

## Results (decode tok/s, prefill excluded)

| K | plain pooled | spec pooled (M1+M2) | speedup | parity |
|---|---|---|---|---|
| 1 | 64.40 | 91.14 | 1.42x | 24/24 prompt-legs IDENTICAL |
| 2 | 62.80 | 93.13 | 1.48x | 24/24 prompt-legs IDENTICAL |
| 3 | 65.03 | 90.41 | 1.39x | 24/24 prompt-legs IDENTICAL |

K=2 is the best verified setting on this host; deeper K loses to draft+verify
overhead as acceptance per step decays (K=3 step-3 acceptance 0.480).

## Reproduce

`inner-strata.sh` runs the whole sweep inside `window.sh` (exclusive GPU
flock, SGLang co-tenant parked). `strata-prompts.txt` is the prompt panel;
each `strata-panel-k*/{P1,P2,M1,M2}.txt` is one engine run's stdout.
`pool.py` recomputes `panel-summary.json` from the raw legs (`--check`
verifies the committed summary is not stale).
