# Sabi Noema-1.5 LoopRes (R=2) — NeuralSplice door (wG5)

Date: 2026-12-17. Companion to omarchy-mlx#2563 (the native sidecar: vendored
driver, loader hooks, 12-test battery, synthetic parity receipt
receipts/2026-12-17-sabi-noema-loopres-synth/summary.json — router vs an
upstream-vLLM-transcription max abs diff 2.53e-06, fresh-session deterministic
greedy, A_FULL pass isolation).

## What NeuralSplice gets today

- **Monolith arm** (layersplice/worker_mlx.py, lo=0, hi=n_layers) on a
  model directory that bundles loopres_adapter/ once omarchy-mlx#2563 is
  applied to the serving venv: the worker's per-record forward drives the
  looped path through the sidecar's model.model.loopres hook.
- **Trim-safe rollback** (this PR): the worker's COMMIT/RESET arm resets the
  sidecar's per-pass state (loopres.reset()) after the per-layer trim.
  The pass-2 KV/GDN slots live outside the per-layer cache list, so without
  this hook a trimmed context could be decoded against stale pass-2 state.
  Resetting forces pass 2 to recompute from the trimmed position —
  lossless by recompute, never by stale read.
- **ENGINE-MATRIX row 21** with the honest seam map: monolith-only; no
  layer_range cuts inside the looped core (the bank routing spans
  L16..47 — there is no per-super-block wire seam to cut), prelude/coda
  seams unproven until someone receipts them.

## Not claimed

- No split/managed-decode parity for sabi-noema (draft/verify stays
  unadvertised for this family until a real receipt exists).
- No real-weights run (54 GB BF16 skipped by task constraint; the real
  adapter's shapes were verified from the HF safetensors header).
