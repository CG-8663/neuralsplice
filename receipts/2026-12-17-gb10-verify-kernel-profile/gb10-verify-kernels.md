# GB10 (sm_121a) NeuralSplice verify-kernel static profile — ns-gb10-panel, 2026-12-17

Target: `llama-v/build-ls/bin/libggml-cuda.so.1` (llama.cpp fb8774a7 + layer-splice
llama-cuda-verify.patch), 153 embedded cubins, all `sm_121a`. Tools: cuobjdump/nvdisasm
CUDA 13. Host: DGX Spark GB10.

## What the patch actually changes

`llama-cuda-verify.patch` adds no new kernels. It adds a `verify_cols` template bool to
`mul_mat_vec_q` / `mul_mat_vec_q_moe` (mmvq.cu): when set, `ncols_cfg = 1`, so
`calc_nwarps`/`calc_rows_per_block` size the block for a single column, and each verify
column runs as its own `blockIdx.z` plane with `ids`, `vy`, `dst` offset by
`blockIdx.z * stride`. Weight fragments (`vx`) stay shared across planes through L1/L2.
Commit is host-side (`commit_us` in splice-core drive output); the DFlash2 drafter is a
separate Q8_0 GGUF whose forward uses the stock `mul_mat_vec_q` family.

## Resource usage — mul_mat_vec_q Q4_K (ggml_type 12), ncols_dst=4, sm_121a

| variant (last bool = verify_cols) | REG | STACK | SHARED | CONSTANT |
|---|---|---|---|---|
| plain  `Li4ELb0ELb0ELb0ELb0` | 80 | 0 | 4096 | 1088 |
| verify `Li4ELb0ELb0ELb0ELb1` | 64 | 0 | 2560 | 1088 |

Q8_0 (ggml_type 8, draft model dominant type), ncols_dst=4:

| variant | REG | SHARED |
|---|---|---|
| plain  | 56 | 4096 |
| verify | 48 | 2560 |

Verify variants use strictly fewer registers and less shared memory (single-column warp
sizing), so occupancy is equal or better than the plain multi-column launch.

## SASS instruction mix — Q4_K ncols_dst=4 (nvdisasm -c, cubin 45)

| opcode group | verify (400 instr) | plain (584 instr) |
|---|---|---|
| FFMA/FADD/FMUL (FP32 math) | 60 | 120 |
| HADD2/HFMA2 (FP16 math) | 15 | 17 |
| IDP.4A.S8.S8 (IMMA) | 32 | 48 |
| SHFL.BFLY (warp reduce) | 20 | 40 |
| LDS/STS (shared) | 16 | 32 |
| LDG.E/U16 (global) | 30 | 36 |
| LDCU (uniform load) | 17 | 13 |
| LOP3/SHF/IMAD/IADD (int) | ~60 | ~95 |

Per launch the verify kernel is ~32% smaller; each of the 4 verify columns is a separate
z-plane re-reading weights (served by L1/L2) instead of holding 4 column accumulators in
one block. Net effect per managed round: 4 x ~400-instr z-slices vs 1 x 584-instr launch —
more total issue slots but far fewer registers per CTA and shared-memory footprint, which
is the intended trade for exact per-column reduction order (bit-identical to greedy).

## Pending

- nsys timeline of a managed-decode round (verify/draft/commit GPU-time split) — queued
  behind the ABBA panel windows on /tmp/spark-gpu.lock.
