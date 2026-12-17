# PrismML managed decode, DFlash drafter, Qwen4-35B-A3B on DGX Spark GB10

Matched ABBA panel (#13295): stock PrismML `llama-server` reference legs
(S0/S1/S2) plus plain (A) and managed-decode (B) worker legs over the same
12-prompt x 192-token decode panel, `--spec-k 3`, DFlash2 drafter
`dflash2-Q8_0.gguf`. Order S0 S1 A1 B1 B2 A2 S2 (two ABBA pairs).

- Hardware: NVIDIA GB10 (DGX Spark), CUDA, unified memory.
- Stock engine: PrismML-Eng/llama.cpp branch `prism` @ `751851bf`
  (`llama-s`), model `Qwen4-35B-A3B-UD-Q4_K_M` (sha256 `d37d1909…`).
- Managed leg: `ls-worker-prismml` — `ls_worker_llamacpp` linked against
  the PrismML tree's `libllama.so.0` — driven by `splice-core`
  `--managed-decode` with the in-worker `draft-dflash` drafter.
- The PrismML tree does not carry `llama-cuda-verify.patch`, so the managed
  leg verifies single-row (`verify_limit=1`), the same limitation recorded
  in `receipts/2026-12-16-rtx3090-prismml-ptq10-managed`. Drafts are still
  offered, verified and rolled back through the managed path.
- The worker must link the PrismML `libllama`: the stock engines diverge
  numerically (11 of 12 reference prompts differ between the stock
  fb8774a7 and PrismML servers), so a worker on the patched llama-v build
  cannot be token-identical to the PrismML stock reference.
- Parity rule: raw token IDs equal to the first stock llama-server pass;
  every drive leg stops before the end-of-generation token stock returns.

## Results (decode tok/s, prefill excluded)

| leg | tok/s |
|---|---|
| stock PrismML llama-server (S, pooled) | 54.06 |
| plain worker (A, pooled) | 52.48 |
| managed decode (B, pooled) | 46.80 |

- Managed vs plain: **0.892x** — a loss, not a speedup.
- accept_len 0.791, tokens_per_round 1.791, spec_k=3: the DFlash2 drafter
  is rejected more often than accepted on this engine at single-row verify.
- min per-prompt speedup 0.605.
- Token parity: **84/84 legs IDENTICAL** (`token_parity` in `receipt.json`).

This is an honest falsification row: managed decode is lossless on PrismML
but slower than plain decode here, consistent with the RTX 3090 PrismML
receipt's "parity without a speed claim". The `tab:engines` row reports the
measured 0.89x rather than a marketing number.

## Reproduce

`run-prism-panel.sh` runs the panel inside `window.sh` (exclusive GPU
flock, SGLang co-tenant parked). `panel-prompts.json` is the prompt panel;
`panel-3286775/` holds `receipt.json`, `rows.json`, `meta.json`,
`reference.json`, and `runtime.sha256` pins the worker, stock server, and
`libllama`/`libggml` binaries used.
