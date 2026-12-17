> SUPERSEDED — kept as failure history, conclusions corrected below.
> The GGML_FUSED_VERIFY tool behind "2534/2534 ndiff=0" had a ref-stride bug
> (contiguous ref buffer, ubatch row stride) — it compared unwritten memory.
> The fused kernel DID have a real bug at that stage: it indexed
> interleaved block_q8_Kx4 activations as contiguous block_q8_K.
> The "residual is attention" theory was also falsified: probe4's per-seq
> node bisect shows the merged decode graph fully bit-equal once the lhs
> is per-row quantized; the true residual was mixed-phase tokens in
> "1-token-per-seq" ubatches plus server-side prefill chunk truncation.
> See README.md for the final evidence.

# ASTRA-3b fused repack GEMV — in-context verification + residual isolation

Date: 2026-12-12 ~05:5x CST. Lane agent.

## In-context kernel verification (GGML_FUSED_VERIFY)

Verify mode runs the fused kernel AND stock per-row repack GEMV on the same
operands inside the live parallel-4 server, then memcmps every output element.

- Server: fused build, `--parallel 4 -c 4096 -t 4`, repack ON, stock FA.
- 4 concurrent distinct-prompt decode streams.
- Result: **2534/2534 calls ndiff=0** — 2209 calls nrows=4, 325 calls nrows=2.
- All flagged Q4_K repack MUL_MATs produce bit-identical output vs the serial
  (nrows=1) GEMV path they replace. Kernel exonerated in production context.

## A/B flip positions (64 tok, greedy, distinct prompts)

| config | flip positions vs serial |
|---|---|
| fused OFF (stock par4) | 27 / 205 / — / 68 |
| fused ON (par4) | 0 / 0 / 0 / 0 |
| fused ON + `--flash-attn off` | 0 / 0 / 0 / 0 |

## Interpretation

- Flag mechanism works: fused changed first-token numerics exactly when enabled.
- Residual divergence is in the **attention compute path**, not the fused GEMV:
  - FA on: `neq1=4` merged can't take serial's `neq1==1` split-KV path.
  - FA off: attention KQ/KQV mul_mats route through width-dependent
    standard-path batching (nrows=4) vs serial vec_dot.
- Fix shape: per-seq attention dispatch (per-row FA path selection or
  seq-sharded attention ops within merged decode). The mul_mat piece is done.

## Files

- `srv4-verify.log` — server log with 2534 FUSED_VERIFY lines.
- `srv4-nofa.log` — FA-off run.

## fperf.py — paired protocol (agent msg 06:47 corrections)

One monotonic group clock per rep; SSE chunk timestamps; warm block; 3 timed reps;
untouched binaries for stock arms. Raw arrays per timed leg in f3/manifest.json
(sha bc9c237f).

| arm | group walls (s) | p95_tok (ms) | ids vs serial |
|---|---|---|---|
| untouched stock np1 | 6.34 / 3.75 / 3.27 | 18–57 | ref |
| untouched stock np4 | 3.58 / 4.02 / 3.47 | 22–24 | IDENTICAL |
| patched FUSED=0    | 4.38 / 3.68 / 6.20 | 26–50 | IDENTICAL |
| fused np4          | 3.92 / 5.04 / 4.06 | 27–40 | IDENTICAL |
| seq-shard np4      | 5.62 / 11.97 / 7.37 | 42–157 | IDENTICAL |

- **1.47x withdrawn**: under one-clock pairing fused == untouched stock np4 wall
  within noise; per-token p95 marginally worse. Kernel microbench (1.9x on
  eligible GEMV) did not translate to server wall under this protocol.
- **Stock np4 divergence is RACY** under ub128/unified-KV: untouched np4
  IDENTICAL to serial on every panel across 9+ reps; falsify3's kill-switch
  diffs (13/20) not reproducible on re-run. fused parity is structural
  (proven-decode rows only; serial-shape ubatches otherwise) — robust to the
  prefill-merge arrival race stock remains exposed to.
- No natural EOS obtainable on this base model (greedy, 5 prompt families);
  stop=word finish path exercised identical on all legs.
