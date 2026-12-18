# RTX 3090 plain-decode CPU attribution: where the ~530 µs/token gap lives

**Date:** 2026-12-18 · **Host:** RTX 3090 24 GB
**Model:** Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS (llama.cpp fb8774a + the managed-decode patch set, `--n-gpu-layers 99`)
**Arm:** plain greedy decode, `splice-core drive --n-decode 768`, 768 records, untraced-equivalent wall ~8.6–8.8 ms/token (114–117 tok/s)
**Question (from the verify-cost lane):** the steady-state per-token gap is ~1.4 ms GPU idle of which ~530 µs is CPU work with *no CUDA call*. What is it? Is splits=2 / host PLE the cause?

## Method

perf/CPU sampling is blocked (`perf_event_paranoid=4`), so attribution used env-gated wall timers (`ggml_time_us` / `std::chrono`) inserted at three levels, all **reverted after measurement** (the reference tree restored; `git diff` clean for `ggml-backend.cpp`, `llama-context.cpp` retains only the reference lane's own `q4_scope` work):

1. **Worker** (`ls_worker_llamacpp.cpp`, `LS_PROF=1`): `llama_process`, `llama_get_logits_ith`, `argmax_f32`, reply send, `llama_batch_ext_*` build.
2. **`llama_context::decode` / `process_ubatch` / `graph_compute`** (`LS_CTX_PROF=1`): prep (balloc/memory/sched_reserve/output_reserve), graph build-vs-reuse, `set_inputs`, `graph_compute` split into threadpool setup / `copy_experts.reset()` / `ggml_backend_sched_graph_compute_async`.
3. **`ggml_backend_sched_compute_splits` + `sched_graph_compute_async`** (`LS_CTX_PROF=1`): per-split event sync, input copies, `graph_compute_async`, per-backend-id breakdown, sched reset/alloc.

Counters are windowed (reset each dump) where noted; worker `LS_PROF` lines are cumulative over 768 records (early records include warmup, so treat worker-level numbers as upper bounds; ctx/split/gca windows give steady state).

## Per-token budget (steady decode, single-token submits)

| Phase | µs/token | Notes |
|---|---:|---|
| `llama_batch_ext_*` build (worker) | ~5 | clear + add_token + set_pos + set_output_logits |
| `decode()` prep (balloc→output_reserve) | ~52–70 | |
| graph build-vs-reuse check | ~52–67 | reuse path taken; real `build_graph` ≈ 0 in steady state |
| `set_inputs` | ~55–68 | |
| `compute_splits` CPU total | ~150–330 | see split below |
| ↳ CUDA `graph_compute_async` (be0) | ~93–216 | cudaGraphLaunch + any eager ops |
| ↳ input copies (`copy_input`/`prefetch`) | ~44–75 | the "~25 small input copies" the verify lane saw |
| ↳ CPU backend split (be1) | ~24–40 | **minority of calls only** |
| ↳ event sync / host_read_pending sync | ~2–10 | |
| sched `reset`/`alloc_graph` | ~0 | graph reuse confirmed |
| `graph_compute` prologue (threadpool, `set_n_threads`, `copy_experts.reset`) | ~3 | |
| **`llama_process` total (CPU submit)** | **~0.4–0.8 steady** (cumulative avg 1.3–1.7 incl. warmup) | |
| **`ctx->synchronize()` inside `llama_get_logits_ith`** | **~7.5–7.6 ms** | GPU kernels ~5.4 ms + idle ~1.4 ms + 1 MB logits D2H + sync |
| `argmax_f32` (n_vocab=248 320) | ~90 | `draft_pick` SSE2 top-2 |
| reply `lsp1_produce` send | ~46–80 | |

## Findings

1. **splits=2 / host-PLE gather: falsified for this config.** `avg_splits = 1.00` on every decode graph — the scheduler places each decode ubatch entirely on one backend. The CPU backend (be1) appears only on a minority of split calls at ~24–40 µs each. There is no per-token host expert gather in the plain decode path.

2. **The ~530 µs "no CUDA call" CPU is aggregate submit-path CPU, not one missing call.** It is the sum of: decode prep (~55 µs) + `set_inputs` (~60 µs) + reuse/build check (~55 µs) + `compute_splits` non-launch CPU (copies ~50–75 µs, sync ~2–10 µs, prologue ~3 µs) + worker-side batch build (~5 µs) + `argmax` (~90 µs) + send (~60 µs) ≈ **~350–550 µs of CPU between the last kernel of step N and the first kernel of step N+1**, during which the GPU is idle. This matches the CUPTI gap anatomy (1 MB logits D2H inside `synchronize()`, then CPU work, then ~93–216 µs cudaGraphLaunch before the next kernel).

3. **`llama_get_logits_ith` = `ctx->synchronize()` + pointer math.** The 7.5 ms "pick" time is almost entirely GPU wait; `argmax_f32` itself is ~90 µs. The 1 MB logits D2H (`ggml_backend_tensor_get_async` issued inside `decode()`) completes inside that synchronize. GPU-side argmax would remove the D2H + ~90 µs CPU scan but does not touch the ~1.4 ms GPU idle itself.

4. **Ceiling check agrees with the ~1.26×.** CPU-exposed time is ~0.4–0.8 ms submit + ~0.15 ms pick/send ≈ 0.5–1.0 ms/token against ~5.4–6.8 ms GPU busy+idle. Removing *all* of it caps at ~1.15–1.26×. The CUDA-graph lever alone cannot reach 2.5×; the win is amortizing GPU time across W tree rows (the verify-kernel and strata lanes). Note for that path: at W=16 verify rows per round, the ~0.5–1 ms CPU submit amortizes to ~30–60 µs/token — tree verify also absorbs this overhead.

## Caveats

- Window-1 ctx averages include graph warmup; steady-state split windows (calls 1025–1536) are the quoted ranges. Worker `LS_PROF` is cumulative — its per-rec averages are upper bounds.
- One instrumented run showed `batch=892 µs/rec` — a timer bug (`_bp0` not reset per loop iteration, quadratic overcount on multi-iteration submits). Corrected: **~5 µs/iter**, 769 iterations.
- `n_splits=1` is specific to this worker config (`--n-gpu-layers 99`, this GGUF, plain decode). VERIFY-width and draft-mtp submits may split differently; not measured here.
- Revert verified: `git diff` on both files shows only the reference lane's own changes; libs rebuilt clean.

## Reproduce

Instrumentation was env-gated (`LS_PROF=1`, `LS_CTX_PROF=1`) and reverted; the patches are not committed. To reproduce, re-apply timers at the sites named above or use the `libkprof.so`/`kprof_gaps.py` for the GPU side. Drive: `splice-core drive --session <s> --prompt-ids pcode-1 --n-decode 768 --chans "drv2a:u32:1x2048;b2drv:u32:1x262144" --metacontroller off`.
