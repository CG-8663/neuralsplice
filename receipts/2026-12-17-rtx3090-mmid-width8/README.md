# RTX 3090 (sm_86): the width-7 and width-8 split-VERIFY exactness failure, root cause and fix

Date: 2026-12-17. One NVIDIA GeForce RTX 3090 24 GB (cc 8.6), CUDA 12.0 toolkit, llama.cpp `fb8774a7` +
`llama-cuda-verify.patch`, Qwen4-35B-A3B `GSQ-RCO-IQ3_XXS` GGUF (`qwen4exp`, vocab 248320), main at `1306cce`.
Origin: an external RTX 3090 run of main at `5a3ee06` reported NS managed decode at 115.95 tok/s against 116.45 plain,
with width-7 and width-8 verification failing the exactness check and a serial fallback.

## Result

| | before | after |
|---|---|---|
| `test_cuda_verify` rows bit-identical (widths 2-8, prefixes 48/90/128/255, every one of 248320 logits) | **80/140** | **140/140** |
| `test_cuda_verify --resident` (widths through 9) | 84/176 | **176/176** |
| ring rollbacks of 0-7 rows after a width-8 VERIFY (`--resident`, `n_rs_seq` 7) | 0/32 | **32/32** |
| worker calibration | `rows=30 rollbacks=-1 -> off, snapshot path`, `verify_limit=1` | `rows=0 rollbacks=0 -> on`, **`verify_limit=8`** |
| live managed gate, K=7 chained (`test_managed_live.py`) | not run | **PASS**: 3 prompts x 128 raw IDs, plus `drive` and the HTTP door, identical to the drafter-free serial worker |

Every failing row before the fix is width 7 (7 rows) or width 8 (8 rows), at each of the four prefixes
(`exact/summary.txt`, `pre-fix2`). Widths 2-6 were already exact. The worker line before the fix is the one the
external report described: the ring is switched off, the worker verifies one row at a time and keeps the
snapshot path, so every round still drafts, snapshots the recurrent state and replays on rejection.

## Root cause

`MUL_MAT_ID` (the 256-expert MoE matmuls) takes MMVQ only up to a per-type column cap, `get_mmvq_mmid_max_batch`:

- Pascal, Volta, Ada and Blackwell return the full `MMVQ_MAX_BATCH_SIZE` (8).
- Turing and Ampere return a table: `Q3_K` 5, `IQ3_S` 6, `IQ3_XXS`, `IQ2_S`, `Q2_K`, `MXFP4` 7.

Beyond its cap a type goes to MMQ, which reduces K in a different order from the single-row decode. #154 widened the
ring to 8 rows and validated it on an sm_120a card, where the cap never applies, so it never exercised this path.
The earlier 3090 receipt stopped at width 4, below every cap. On this model width 7 exceeds the `IQ3_S` cap and width
8 exceeds the `IQ3_XXS` cap.

The cap exists because the batched MoE kernel's `__launch_bounds__` is `cap x warp`. Verify rows do not use that
kernel: under `ggml_cuda_splice_q4()` they run as single-column launches (`verify_rows` in
`ggml_cuda_mul_mat_vec_q`). The cap therefore says nothing about them.

## Fix

One decision in one place: `get_mmvq_mmid_max_batch` returns `MMVQ_MAX_BATCH_SIZE` while `ggml_cuda_splice_q4()` is
set. Its three callers (`ggml_cuda_mul_mat_id`, `ggml_cuda_mul_mat_id_needs_sync`, and the assert in
`ggml_cuda_mul_mat_vec_q`) all go through it, so none needs its own edit. The mode is set only for Qwen4 batches of
2-9 rows in verify, so prefill and ordinary decode keep the stock caps. The committed patch was applied to a pristine
`fb8774a7` tree and all 19 touched files compared byte-for-byte with the tree that was built and measured.

`test_cuda_verify --resident` also had a stale ring depth. It created its context with `n_rs_seq = 3`, but the rollback
probe has tried trims of 0-7 rows since #154, so a trim deeper than the ring was refused (28 of 32 "refused" on a
build whose rows were already exact). It now uses `CUDA_VERIFY_ROWS - 1`, the worker's depth. The first before/after
pair in `exact/summary.txt` (`pre-fix`, `post-fix`) used the stale harness and shows that artifact; `pre-fix2` and
`post-fix2` are the corrected pair and the ones to quote.

## x-ray, as ordered before the patch (`xray/`)

`cuobjdump -xelf all` on the patched `libggml-cuda.so` (sm_86) gives 153 per-TU cubins; all 800 `mul_mat_vec_q`
instantiations are in one. `cuda-xray analyze --arch sm_86` on the IQ3_XXS plain variants (`iq3xxs-w1-4.json` at 128
threads, `iq3xxs-w5-8.json` at 64) and `coreglass xray` over both:

| columns | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| threads per block | 128 | 128 | 128 | 128 | 64 | 64 | 64 | 64 |
| registers | 56 | 89 | 102 | 112 | 127 | 139 | 148 | 154 |
| blocks per SM | 9 | 5 | 4 | 4 | 8 | 6 | 6 | 6 |
| theoretical occupancy | 75% | 41.7% | 33.3% | 33.3% | 33.3% | 25% | 25% | 25% |
| spills | none | none | none | none | none | none | none | none |

What it settles: the MMVQ kernels the verify path uses compile as intended (4 warps at 1-4 columns, 2 at 5-8, the
warp-count drop the split path was written for) and none spills. The failure is not a kernel or SASS defect. It is
a dispatch decision: which kernel a row reaches. SASS cannot show that, which is why the exactness probe and the
source decide it. `coreglass xray` flags the 139-154 register variants as an occupancy risk on sm_86; those are the
batched 5-8 column kernels that verify rows do not launch (they run the 1-column kernel at 75%).

## First-token latency (the other reported symptom): measured so far, not fixed here

- The load-time calibration is a startup cost, not a per-request one: 2.9 s before the fix (it stops after the
  rows fail) and 7.2 s after (widths 2-8 plus 7 rollback depths, on a throwaway context), each a single run
  measured while a CPU build was running on the same box (`worker/admit-*.txt`), so treat both as upper bounds.
  It is paid before the worker reports ready, and the fix makes it about 4 s longer for a worker that now passes.
- The first managed round on a fresh worker was slow in the live gate: `verify_us` for prompt 0 was 85.9 s against
  2.2 and 2.6 s for prompts 1 and 2 (`worker/managed-live.txt`). That is a one-time cost on a fresh worker, not a
  steady-state one. Its cause was not isolated (a cold first read of the model files is the likely candidate, and a
  CPU build was running at the time); the earlier receipt's "first managed leg is the slowest" may be the same thing.
- A request without a session lease resets the worker's KV (`door.zig`, unmanaged branch), while stock
  `llama-server` keeps its prompt cache. `ttft/probe.out` prices that: a warmed 4096-token prefill costs about
  1.10 s on this card (about 0.27 ms per token), and resuming from a cached prefix costs 48-78 ms for one token.
  A reported +309 ms equals about 1,150 uncached prompt tokens. A full 4K re-prefill would add about 1.0 s, so
  the reset explains the +309 ms only if the prompt was near 1.1-1.2K tokens or partly cached. The reporter's
  prompt length is not known to this receipt.

So the latency symptom is attributed to two candidates, none proven for the reported number. It is not fixed by
this change and nothing here claims it is.

## Not claimed

No speedup is claimed. This change makes widths 7 and 8 exact on Ampere, admits `verify_limit=8` and removes the
serial fallback. The 5060 Ti receipt (`2026-12-17-5060ti-verify8-ngram`) found that widening the ring is
infrastructure rather than a speedup, and the 3090 plain step is 8.2 ms against a 2.7 ms byte floor, so a managed
speedup needs more than a width. A warmed interleaved ABBA (full warmup, B A A B x3) on this card comes in a separate
change.

## Files

- `exact/summary.txt`: per-run result lines, failing rows by prefix and width, peak card memory (15,147 MiB total with
  a 0.7 GiB resident neighbour; the run was capped and watched at 20,000 MiB).
- `worker/admit-pre.txt`, `admit-post.txt`: the worker's own calibration verdict and `verify_limit`, with seconds
  since spawn; `worker/admit_probe.py` produced them. `worker/managed-live.txt`: the live gate.
- `xray/`: the two `cuda-xray-analyze/1` receipts and the `coreglass xray` output.
- `ttft/ttft_probe.cpp`, `ttft/probe.out`: the prefill-cost probe (warmed; pseudo-random token IDs, timing only).
