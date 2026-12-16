# RTX 3090 XKV recon (2026-12-14, wG5) — window report

Task: Joshua #12612 P0 — 20-min RTX 3090 profiling window on jarvis-ml.
Outcome: services restored; measurement legs blocked on VRAM + weights.
No Remnic impact: remnic :4318 answered throughout (401 baseline, unchanged).

## Services (verified before/after)
- remnic :4318 — 401 baseline, never touched, unchanged after.
- extraction :8091 (qwen38-server.service, PID 1356, ~18 GB VRAM) — 415 baseline.
  Stopped 23:07:30, restarted after recon (overran the 20-min budget during
  toolchain bring-up — see below). Post-restart: :8091 415, :4318 401.

## What is READY on jarvis-ml (all CPU-side, services live)
- `xkv_llama_tool` built vs /opt/jarvis-ml/llama.cpp (c1d0e7a00 v0.3.0):
  export smoke OK on Qwen3.8-27B-UD-Q3_K_XL (64 tokens, state 159 MB).
- Harness import OK (`cmp_pair`, `tie_audit` from PR #33 script).
- Prompts: /tmp/wg5-p16k.u32 (16384), /tmp/wg5-p48k.u32 (49152), qwen3.8 cfg.
- Audit unit test: 6 passed.

## Blocker A (SOLVED): state-format drift
jarvis-ml llama.cpp c1d0e7a00 omits the (n_rot_k, n_rot_v) pair that
ggml_state.parse expected (verified byte-level: per-layer (ty=8,row=1088)
headers at stride 69644, file size exact). Fix: version-tolerant peek in
parse (new-format detected by small-int ty + sane row; old path intact).
FETCH_OK proven on Qwen3-0.6B (64 tokens, next=220).

## Blocker B (OPEN): VRAM with :8091 live
Free with extraction live: ~2.7 GB. 16K prefill node (UD-Q3_K_XL, q8 KV)
OOMs (cudaMalloc 597 MB fail). 16K/48K ABBA needs a fresh approved window
with :8091 paused (~10 min for RLLR at both sizes on this box).

## Blocker C (OPEN): split-verify needs Qwen4 weights
PR #31 is Qwen4-arch-specific (qwen4exp worker, Qwen4 LM head). No Qwen4
checkpoint on jarvis-ml (disk 97%); Qwen3.8 is architecturally invalid for
that patch. Needs weights staged + window.
