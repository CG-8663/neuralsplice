# ngram-simple managed decode on RTX 5060 Ti (m1max-host, CUDA)

Managed decode with the `ngram-simple` self-speculative drafter (target's own
token history — zero draft-model memory) against the stock llama.cpp server on
the 16 GB consumer card, same IQ2X-mix Qwen4-35B target + panel where the Q8_0
DFlash2 draft measured a managed-decode loss (0.71x, receipt
`receipts/2026-12-16-5060ti-dflash2-managed-decode`).

## Result

| arm | tok/s | vs plain |
|---|---|---|
| stock llama-server (3 passes) | 100.36 | 1.00 |
| managed, metacontroller off | 101.53 | — |
| managed + ngram-simple, spec_k=3 | 107.37 | **1.057x** (1.070x vs stock) |

- Lossless: 84/84 legs raw-token-ID identical to the stock greedy reference.
- accept_len 0.193 pooled; per-prompt accept up to 63/65.
- tokens_per_round 1.193.
- The verify step is cheap on this card (~1.7 ms/row), so the ngram win is
  smaller than on the M1 Max (1.141x) — but it flips the same host/model/panel
  from a DFlash2 draft loss to a real gain, with no draft model to load.

Run: `panel.py`, PAIRS=2, arms order S0 S1 A1 B1 B2 A2 S2, stock build =
llama-v `build-cuda` (GGML_CUDA), `LS_CUDA_VERIFY=1`, GPU lock held.
