# MEASURED — RTX 3090 same-host CUDA/CUDA ABBA (agent, window 23:40:12–23:48:09, ~8 min)

Engine: xkv_llama_tool (built vs rtx3090-host llama.cpp c1d0e7a00) + Qwen3-0.6B-Q8_0,
q8_0 KV, RLLR legs, N_GEN=24. Harness audit = PR #33 cmp_pair/tie_audit verbatim.
Reader adaptations (parse tolerant n_rot, new-format emit, stdout log-skip) live
in xkvrun on rtx3090-host only — documented here for upstream review, NOT in any PR.

## 16K prompt (16384 tokens)
- parity: 4/4 pairs tokens_equal=True
- remote_s: [11.738, 9.841] (mean 10.79) — prefill + fetch + re-emit + import + 24 decode
- local_s: [3.339, 2.343] (mean 2.84) — cold prefill + 24 decode
- state moved per remote leg: ~1.0 GB

## 48K prompt (49152 tokens)
- parity: 4/4 pairs tokens_equal=True
- remote_s: [144.803, 76.245] (mean 110.52)
- local_s: [8.476, 7.754] (mean 8.12)
- state moved per remote leg: ~3.0 GB

## Reading
Lossless gate HOLDS at both sizes (8/8 pairs bit-identical). Timing: on same-host
CUDA/CUDA the handoff is transfer-bound (1–3 GB state through Python re-emit +
loopback) while local 3090 prefill is already fast — so local wins the race here.
Disaggregation speedup appears when the prefill engine is much faster than the
local engine (PR #33's iGPU-local case, 7.16x) or prefill-dominated large models.
Next: phase timers (prefill/fetch/emit/import/decode split) + 27B numbers in a
fresh window; Qwen4 split-verify still needs Qwen4 weights.

## Services after window
qwen38-server restarted 23:48:09; :8091 415 (baseline), :4318 401 (baseline).
No :18092 listener or unit exists on rtx3090-host (pre-existing state, unchanged).
