# RTX 3090 PrismML PTQ1_0 managed decode (agent)

Live verification that `ls-worker-prismml` (ls_worker_llamacpp.cpp linked
against PrismML-Eng/llama.cpp branch `prism`) carries managed decode for
PTQ1_0 ternary weights on the RTX 3090 (sm_86).

## Measured (`managed-live.log`)

- 3 prompts × 64 token IDs each, all token-identical to the drafter-free
  serial reference through `LSP1_MANAGED` rounds on the door.
- ngram-simple drafter: prompt 1 offered 29 / accepted 26 drafts;
  prompts 0 and 2 offered 0 (ngram window found no repeats there).
- Verify executed single-row per round on this tree: the spec launches
  `--n-ctx 8192`, so the worker keeps `verify_limit = 1` (multi-row
  verify needs `llama-cuda-verify.patch`, which this tree does not
  carry). Drafts are still offered, verified and rolled back through the
  managed path — just one row at a time.

## Inputs

- Host: rtx3090-host (RTX 3090, sm_86, CUDA 12.0 + driver 595 headers;
  three `CU_MEM*` enums shimmed in the build tree only).
- Model: `Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0.gguf`
  (AtomicChat snapshot `500fdfc3…`, `model.sha256` here).
- PrismML tree: `PrismML-Eng/llama.cpp` branch `prism` @ `751851bf`
  (local only; CUDA-12.0 enum shim `M ggml/src/ggml-cuda/ggml-cuda.cu`).
- Worker: `ls-worker-prismml`, `ls_worker_llamacpp` @ neuralsplice
  `bd7b4fa4` built with `LLAMA_SRC`/`LLAMA_BUILD` = the tree above.
- Harness: `test_managed_live.py <gguf> --draft-spec ngram-simple`
  (native dev copy; tokenize via PrismML `llama-tokenize`).

## Scope

Lossless (token-exact) managed decode including real draft offers and
accepts. Not yet a speedup claim: single-row verify costs ~0.6-1.0 s per
round on this model (verify_us is microseconds in the log); multi-row
verify and a real draft model (Bonsai LoRA / MTP) are the next levers.
