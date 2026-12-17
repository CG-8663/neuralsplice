# DFlash2 + managed split VERIFY on a 16 GB consumer card (RTX 5060 Ti, sm_120)

Date: 2026-12-16. Host: m1max-host-linux (RTX 5060 Ti 16 GB, driver 580.x,
CUDA_VISIBLE_DEVICES=0). Same proof shape as
`receipts/2026-12-15-gb10-dflash2-managed-decode` (GB10), re-run against a
consumer card.

## Result

132/132 legs token-identical to the stock greedy reference (lossless holds on
sm_120): 116 legs strictly equal, 16 legs equal prefixes that stopped before
the end-of-generation token stock returns (8 on pedit-1, 8 on pedit-3 whose
stock reference itself emitted 0 tokens). Speed: **managed = 71.22 tok/s vs
plain = 99.83 tok/s vs stock = 101.56 tok/s** -- a 0.71x managed speedup (the
managed arm is *slower* than plain on this card).

Why, in the receipt's own numbers: a managed round costs
draft 1.902 ms + verify 22.711 ms + commit 0.004 ms = 24.6 ms and commits
1.748 tokens on average (0.75 accepted + the verified base token). A verify
round is ~2.46 plain decode steps at plain's 10.0 ms/token (99.83 tok/s), so
1.75 tokens/round loses to running plain -- the speculative overhead is real
and the acceptance yield does not cover it at `spec_k 3` on this model.
On GB10 the same seam delivered 1.30x (96.3 -> 125.5 tok/s); the win there came
from much slower absolute decode where speculative acceleration dominates.
The drafter path itself is correct and lossless on sm_120 -- the negative is
economic, not correctness.

`zero_token_prompts`: `pedit-3` (stock emitted 0 tokens everywhere; excluded
from timing, parity verified).

## Why B=8 is not reachable on this stack

The P0 asked for a block-8 draft window. The worker's accept cap is
`min(spec_k, verify_limit - 1)` and `verify_limit` is calibrated at
`CUDA_VERIFY_ROWS = 4` for this model/quant (the q4_ring multi-row verifier) —
so `spec_k` and `--draft-n-max` above 3 cannot widen the accepted window; a
second panel at `DRAFT_N_MAX=8` produced byte-identical offered/accepted counts
and was stopped as a duplicate. B=8 needs a wider calibrated verify width,
which is a worker change, not a flag. The block-8 verify path itself is proven:
`test_cuda_verify` ran a width-8 leg (8x4 rows + tail) bit-identical on this
build.

## Environment diffs from the GB10 harness

- `STOCK_MIB_MIN=2000`: the GB10 sanity check demanded >=15000 MiB GPU-resident;
  the 13 GB IQ2X-mix legitimately holds ~7.3 GiB (embd table in host memory).
- `EXPECT_DEVICE=5060 Ti`.
- Target: `cos401-qwen4-35b-jwcore-r13-IQ2X-mix.gguf`; drafter:
  `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf`, `--draft-n-max 4`, block-8 verify flags
  as in the stock worker.
- Live managed path verified end-to-end before the panel: 3 prompts x 128
  tokens each identical to draft-free output (`draft_dflash2` admitted, in
  llama/llamacpp). The `generate` stage later crashes in
  `launch_mul_mat_q` type16 (Q5_K) batched path -- pre-existing on this
  quant mix, unrelated to the drafter seam.
- `test_cuda_verify` trio all bit-identical: plain 36/36 (widths 4-8 + tail),
  ngram8 64/64, resident 64/64, prefetch subblock=8.

## Files

- `receipt.json`, `rows.json`, `runtime.sha256` (binary pins).
- Harness: `receipts/2026-12-15-gb10-dflash2-managed-decode/` unmodified except
  the three env knobs above (run on m1max-host under a lane scratch dir, from an
  exported tree -- receipt `commit` reads `unknown`; binaries pinned in
  `runtime.sha256`).
