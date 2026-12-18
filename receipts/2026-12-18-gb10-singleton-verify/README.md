# GB10 singleton verify: LS_CUDA_SINGLETON_VERIFY A/B (2026-12-18)

Profile-first CUDA speedup pass on the Spark GB10 (sm_121a), NeuralSplice
managed decode of Qwen4-35B-A3B-UD-Q4_K_M with the in-worker DFlash2 drafter.

## Lever

`LS_CUDA_SINGLETON_VERIFY=1` (exact match, read once at first use) extends the
existing GB10 verify path in `llama-aldrise.patch`:

- `splice_aldrise::singleton_rows` fires when splice-Q4 mode is on, the device
  is `GGML_CUDA_CC_GB10`, `dst->ne[2]` (verify rows) is 2..32, and `src0` is
  Q4_K or Q6_K with single-token src1/dst layout.
- In `ggml-cuda.cu` the gate diverts qualifying `MUL_MAT_ID` ops to
  `ggml_cuda_mul_mat_vec_q` instead of the batched `mul_mat_q` expert path.
- In `mmvq.cu` `singleton` lifts the `MMVQ_MAX_BATCH_SIZE` assert for the
  ids path and forces `verify_rows`, i.e. the per-slot vector-dot reduce
  order instead of the batched expert kernel's reduction order.
- `splice-weight-cache.h` adds `posix_fadvise(DONTNEED)` on the weight fd
  (page-cache hygiene; no compute effect).

Both panels ran neuralsplice `5ec5b53` with `llama-aldrise.patch` sha256
`3db8c58f…` and `llama-cuda-verify.patch` sha256 `ab28e3b0…` — byte-identical
patch inputs in both arms (see `runtime_sha256` in each `meta.json`); the only
difference is `managed_env` on the managed worker.

## Parity (0-ULP)

- `test_cuda_verify` on `cos401-qwen4-35b-jwcore-r13-Q4_K_M.gguf`,
  `LS_Q4_SPLIT_VERIFY=1`: **140/140 rows bit-identical** (248,320 logits/row)
  with the env unset AND with `=1` — run twice standalone and twice under
  nsys (`verify-parity-extract.txt`; full logs on the host under `/tmp`).
  Two earlier iterations on a stale build/env printed `0/140`; they are kept
  in the extract for honesty — the failing rows were all `width=8` verify
  rows, i.e. exactly the path this lever reroutes.
- Panel token parity: **132/132 drive legs identical** to the stock
  llama-server reference in BOTH panels; `reference.json` is sha-identical
  across panels (`1288de08…`), so stock token IDs also matched across the
  two windows.

## nsys kernel-time A/B (test_cuda_verify workload)

`nsys profile` of the verify-heavy decode, cuda_gpu_kern_sum totals
(`nsys-kernels-off.txt` / `nsys-kernels-on.txt`):

- Sum of all `mul_mat*` kernel time: **1507.9 ms → 1275.6 ms (-15.4%)**
- `mul_mat_q<type 12, batch 8, fusion>` (Q4_K MoE verify experts):
  177.9 → 137.7 ms (-22.6%)
- Top `mul_mat_vec_q<type 12, ncols 1, ids>` verify kernel:
  306.5 → 280.3 ms
- `mul_mat_q<type 14, batch 8>`: 70.9 → 50.5 ms; `mul_mat_q<type 12, batch 8,
  no fusion>`: 59.3 → 42.2 ms
- New `mul_mat_vec_q<type 12, batch 8, …, ids>` instances appear on-arm
  (14.1 ms) — the diverted expert rows landing on the vec-dot path.

Raw reports: `/tmp/wAY-vfy-{off,on}.nsys-rep` on the host (reproducible;
~8.7 MB each, not committed).

## Matched ABBA panel (managed decode tok/s)

Two independent panels, identical harness (`harness/abba.py`,
`window-wai.sh`, `inner-aldrise.sh`), 12 prompts x 192 decode tokens,
SPEC_K=3, PAIRS=4, leg order S0 S1 A1 B1 B2 A2 A3 B3 B4 A4 S2, greedy.
A = plain llama.cpp decode, B = NeuralSplice managed decode.

| arm | panel dir | managed_env | managed tok/s | speedup vs plain | verify ms/round | draft ms/round | accept_len | min prompt speedup |
|-----|-----------|-------------|---------------|------------------|-----------------|----------------|------------|--------------------|
| off | panel-off (148109, 05:45Z) | {} | 48.77 | 1.2749 | 41.872 | 6.195 | 1.350 | 0.8863 |
| on  | panel-on  (226256, 06:56Z) | LS_CUDA_SINGLETON_VERIFY=1 | 54.35 | 1.3721 | 37.785 | 5.807 | 1.377 | 1.0476 |

- Managed decode **+11.4%** tok/s on; managed/plain speedup 1.2749 → 1.3721.
- Verify time per round **-9.8%** (41.87 → 37.79 ms), draft -6.3%;
  ms/round total -9.3% while tokens/round rose slightly (2.35 → 2.377),
  consistent with the nsys kernel delta.
- Caveats: the arms ran ~71 min apart in separate GPU windows; absolute
  stock/plain tok/s drifted between windows (stock 50.65 vs 36.42, S2 leg
  49.8 vs 29.0 — co-tenant GPU memory pressure). The matched signal is
  within-window managed-vs-plain plus the verify-ms/round column, both of
  which moved the same direction as nsys.
- Offered/accepted/round counts differ slightly between arms (~1.6%)
  despite identical output tokens — draft-schedule nondeterminism, not a
  parity issue (all 132 legs match stock IDs in both panels).

Per-prompt, per-leg and domain breakdowns: `panel-{off,on}/rows.json` and
`receipt.json`. Harness journals: `harness/panel-{off,on}.log`.

## Reproduce

On the GB10 host (`gn100-7f30`): fresh llama.cpp `fb8774a` build with
`llama-cuda-verify.patch` + `llama-aldrise.patch` applied (see
`docs/BENCHMARKS.md` verify section and `AGENTS.md` Blackwell
verification), then `bash harness/window-wai.sh <secs> bash
harness/inner-aldrise.sh` with `B_ENV=LS_CUDA_SINGLETON_VERIFY=1` for the
treatment arm. `window-wai.sh` holds `/tmp/spark-gpu.lock`, gates on
MemAvailable and GPU busyness, and restores state on exit.
