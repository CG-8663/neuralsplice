# llama.cpp managed decode, DFlash2 drafter, Qwen4-35B-A3B on DGX Spark GB10

Matched ABBA panel (#13295): stock `llama-server` reference legs (S0/S1/S2)
plus plain (A) and managed-decode (B) worker legs over the same
12-prompt x 192-token decode panel, `--spec-k 3`, DFlash2 drafter
`dflash2-Q8_0.gguf`. Order S0 S1 A1 B1 B2 A2 A3 B3 B4 A4 S2 (four ABBA pairs).

- Hardware: NVIDIA GB10 (DGX Spark), CUDA, unified memory.
- Target: stock llama.cpp `fb8774a7` build (`llama-s`), model
  `Qwen4-35B-A3B-UD-Q4_K_M` (sha256 `d37d1909…`).
- Managed leg: NeuralSplice `ls-worker-llamacpp` at commit `f9c6fb5`,
  in-worker DFlash2 drafter, split VERIFY (`verify_limit=4`),
  `managed-decode` drive through `splice-core`.
- Parity rule: raw token IDs equal to the first stock llama-server pass;
  every drive leg stops before the end-of-generation token stock returns.

## Results (decode tok/s, prefill excluded)

| leg | tok/s |
|---|---|
| stock llama-server (S, pooled) | 53.38 |
| plain worker (A, pooled) | 52.93 |
| managed decode (B, pooled) | 72.46 |

- Managed vs plain: **1.369x** (min per-prompt speedup 1.117).
- Managed vs stock: 1.357x.
- Spec decode: accept_len 1.399, tokens_per_round 2.399, spec_k=3.
- Token parity: **132/132 legs IDENTICAL** (`token_parity` in `receipt.json`).

## Reproduce

`run-llamacpp-panel.sh` runs the panel inside `window.sh` (exclusive GPU
flock, SGLang co-tenant parked). `panel-prompts.json` is the prompt panel;
`panel-3190633/` holds `receipt.json`, `rows.json`, `meta.json`,
`reference.json`, the three stock server logs, and `runtime.sha256` pins the
worker, stock server, and `libllama`/`libggml` binaries used.
