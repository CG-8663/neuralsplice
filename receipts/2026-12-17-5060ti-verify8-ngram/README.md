# Split-VERIFY ring widened to 8 rows on the RTX 5060 Ti: bit-exact, admits spec_k=7, ngram decode flat

Qwen4-35B-A3B `IQ2X-mix` GGUF (`qwen4exp`, 40 layers + NextN, vocab 248320),
llama.cpp `fb8774a7` + `llama-cuda-verify.patch`, CUDA sm_120a (RTX 5060 Ti,
15.9 GiB), linux-5060ti. Same 12-prompt multi-domain panel, 192 decode tokens,
greedy, `ngram-simple` in-worker drafter, Neural Reflex default on.

Two matched ABBA panels back to back under the GPU lock, identical stock
reference protocol (S0 verbose + S1/S2 timed stock llama-server passes):

| arm | worker | spec_k | verify_limit | managed tok/s | vs plain | vs stock | tok/round | accept_len | parity |
|-----|--------|--------|--------------|---------------|----------|----------|-----------|------------|--------|
| w8-k7 | `ls-worker-llamacpp.w8` (CUDA_VERIFY_ROWS=8) | 7 | 8 | 107.56 | 1.0581 | 1.0725 | 1.231 | 0.231 | 84/84 |
| w4-k3 | `ls-worker-llamacpp.w4` (CUDA_VERIFY_ROWS=4) | 3 | 4 | 107.12 | 1.0709 | 1.0962 | 1.193 | 0.193 | 84/84 |

Admission evidence (`w8-k7/B1-pcode-1.worker.log`): `Qwen4 split VERIFY
calibration rows=0 rollbacks=0 (0 = exact) -> on`, `verify_limit=8`,
`in-worker drafter admitted`. The w4 leg shows `verify_limit=4` on the same
calibration.

## Bit-exactness work that made width 8 admissible

Widening the ring past 4 rows initially broke bit-identity (48/140 rows on
`test_cuda_verify`). Two reduction-order divergences, both fixed in the patch:

- **mmvq dispatch**: the GENERIC parameter table drops from 4 warps at 1-4
  columns to 2 warps at 5-8, changing the K-reduction tree vs single-row
  decode. The split-into-`ncols_dst==1` path now applies under
  `ggml_cuda_splice_verify()` on every table (was GB10-only).
- **fused RMS-norm+RoPE** (`rope.cu`): the NEOX verify branch and the IMROP
  q4 branch widen `nchannels<=4` to `<=8`, keeping the scalar reduction tree.

After the fixes: `test_cuda_verify` on this model reports **140/140 rows
bit-identical** through width 8, and the worker calibration admits
`verify_limit=8` (`rows=0 rollbacks=0`).

## Honest result: the ring width is not the ngram bottleneck

Managed tok/s is flat between the two arms (107.56 vs 107.12, ~0.4%, inside
run-to-run noise; stock/plain drifted ~2-3% between the sequential panels).
Spec-k 7 does commit more per round (tokens_per_round 1.231 vs 1.193,
accept_len 0.231 vs 0.193) but the wider verify submit costs correspondingly
more per round (verify 11.47 vs ~11.1 ms/round). Pooled ngram managed decode
stays at the ~1.06-1.07x band measured at width 4
(`receipts/2026-12-16-5060ti-ngram-managed`).

The widening is infrastructure, not a speedup: it removes the 2-submit chain
per round at high K and is a precondition for drafters whose acceptance can
use 7 proposals (MTP heads, longer n-gram matches). On ngram-simple the
acceptance rate (~0.2-0.3) binds first.

Per-domain (w8-k7): coding 1.0906, prose 1.0523, reasoning 1.0513,
editing 1.0107. Per-prompt range 0.98-1.25; `pedit-3` decodes 0-1 tokens
(speedup 0 by construction).

## Runtime

- patch sha256 `16fef250…` at measurement time (see `run.log` META +
  `logs/runtime.sha256` on host); shipped patch is `8ff76718…` — the only
  delta is corrected `@@` hunk-header line counts in `mmvq.cu` (c2f8300),
  verified semantically identical by `git apply --check` on fb8774a7
- stock: `llama-v/build-cuda` llama-server (patched tree, split-verify env
  cleared — inert = stock greedy reference; 42/42 layers on CUDA0,
  ~6.9 GiB model buffer + 80 MiB KV)
- worker flags: `--layers 0:-1 --first --last --n-ctx 4096 --n-gpu-layers 99`
- `STOCK_MIB_MIN=6000` (this GGUF keeps its 11 GiB `per_layer_token_embd` on
  CPU_Mapped; GPU-resident is ~7 GiB, below the 15000 default tuned for
  larger quants)
