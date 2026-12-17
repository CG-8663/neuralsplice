# CUPTI kernel-time breakdown of Qwen4-35B-A3B decode and managed verify (RTX 5060 Ti)

Date 2026-12-17. RTX 5060 Ti 16 GB (sm_120a), llama.cpp `fb8774a7` + `llama-cuda-verify.patch`
(CUDA build), model `cos401-qwen4-35b-jwcore-r13-IQ2X-mix` (IQ2_XXS/IQ1_S experts, Q5_K head,
key_length 256, head_count_kv 2), `ngram-simple` drafter, SPEC_K=3, one prompt (`pcode-1`, 192
decode tokens), CUDA graphs on (the llama.cpp default).

## Method

`tools/cupti_kprof.cpp` is an `LD_PRELOAD` CUPTI activity tracer: it records every kernel's
GPU start/end time and aggregates by kernel name (plus registers and grid). It only counts
kernels that start after the worker's `--ready-file` appears, so model load, the split-VERIFY
calibration and the drafter admission probes are excluded; what remains is prefill + decode
(plain, arm A) or prefill + managed rounds (arm B). `tools/kprof_report.py` groups the mangled
kernel names into families (ggml quant types decoded). Raw per-process aggregates are in `raw/`.
Each arm is two worker runs (a warm-up leg and a measured leg).

Same run, panel result (7/7 legs token-identical to stock): plain 96.56 tok/s, managed
112.08 tok/s (**1.161x** plain, 1.125x stock; accept_len 0.425). One coding prompt only: this is
a profiling run, not a pooled speedup claim.

### A plain decode (2 worker runs; 755661 kernels, 2715.7 ms GPU kernel time, 3382.0 ms summed window, 80% GPU-busy)

| kernel family | share | time (ms) | launches | us/launch | regs |
|---|---:|---:|---:|---:|---:|
| mmvq IQ2_XXS ncols=1 | 35.9% | 975.73 | 110007 | 8.9 | 130 |
| mmvq IQ1_S ncols=1 | 17.2% | 468.20 | 24652 | 19.0 | 114 |
| mmvq Q5_K ncols=1 | 9.4% | 255.11 | 309 | 825.6 | 46 |
| quantize_q8_1 | 6.8% | 183.88 | 146866 | 1.3 | 24 |
| other | 5.7% | 155.92 | 142416 | 1.1 | 255 |
| rms_norm | 4.3% | 116.58 | 66367 | 1.8 | 40 |
| mmvf (GEMV f32/f16) | 3.7% | 101.21 | 25000 | 4.0 | 44 |
| unary/glu | 3.4% | 92.45 | 95322 | 1.0 | 24 |
| delta-net (gated_delta_net) | 2.4% | 64.87 | 9304 | 7.0 | 254 |
| softmax/topk | 1.9% | 51.18 | 24752 | 2.1 | 51 |
| bin_bcast (add/mul) | 1.8% | 49.85 | 46632 | 1.1 | 20 |
| copy/concat | 1.5% | 41.02 | 25433 | 1.6 | 48 |
| fattn_f16 D=256 ncols=1 | 1.3% | 36.42 | 3082 | 11.8 | 254 |
| mmq (batched) | 1.3% | 35.53 | 981 | 36.2 | 255 |
| mmvq Q8_0 ncols=1 | 0.7% | 18.86 | 6163 | 3.1 | 56 |
| ssm | 0.7% | 18.23 | 9304 | 2.0 | 40 |

### B managed split-VERIFY (ngram-simple, K=3) (2 worker runs; 613666 kernels, 2250.7 ms GPU kernel time, 2767.0 ms summed window, 81% GPU-busy)

| kernel family | share | time (ms) | launches | us/launch | regs |
|---|---:|---:|---:|---:|---:|
| mmvq IQ2_XXS ncols=1 | 30.7% | 690.34 | 78037 | 8.8 | 130 |
| mmvq IQ1_S ncols=1 | 19.2% | 431.07 | 18960 | 22.7 | 114 |
| mmvq Q5_K ncols=1 | 8.1% | 181.56 | 220 | 825.3 | 46 |
| quantize_q8_1 | 6.5% | 145.31 | 113319 | 1.3 | 24 |
| other | 5.1% | 115.39 | 108079 | 1.1 | 64 |
| mmvq IQ2_XXS ncols=4 | 5.0% | 111.64 | 7308 | 15.3 | 107 |
| mmvf (GEMV f32/f16) | 3.8% | 86.12 | 23614 | 3.6 | 44 |
| rms_norm | 3.7% | 82.28 | 50726 | 1.6 | 40 |
| unary/glu | 3.2% | 71.61 | 73504 | 1.0 | 24 |
| moe_id/get_rows | 2.7% | 60.26 | 34136 | 1.8 | 40 |
| delta-net (gated_delta_net) | 2.6% | 57.43 | 7110 | 8.1 | 79 |
| bin_bcast (add/mul) | 1.8% | 40.01 | 36666 | 1.1 | 20 |
| copy/concat | 1.7% | 39.10 | 19459 | 2.0 | 48 |
| softmax/topk | 1.7% | 39.03 | 18408 | 2.1 | 51 |
| fattn_f16 D=256 ncols=1 | 1.4% | 30.66 | 2922 | 10.5 | 254 |
| mmvq Q5_K ncols=4 | 0.7% | 16.85 | 18 | 936.2 | 87 |


## Findings

1. **Attention is ~1.4% of GPU time.** The kernel is `flash_attn_ext_f16<256,256,1,8>` (254 regs,
   10-12 us/launch), not the `vec` kernel; with `flash_attn_stream_k_fixup` it is under 1.6%.
   The 213-255-register / 16.67% occupancy cliff the x-ray flagged (see
   `../2026-12-17-cuda-xray-fattn-sm120/`) is real on paper and irrelevant to wall time: no fattn
   patch can move this by more than ~1%. Closes that question with a measurement.
2. **mmvq (quantized GEMV) is 62-65% of kernel time.** Largest single entries: the IQ2_XXS expert
   GEMV (36% plain / 31% managed, 8.9 us/launch), the IQ1_S expert GEMV (17% / 19%, 19-23
   us/launch) and the Q5_K lm_head (9% / 8%: one 825 us launch per token; 936 us for 4 rows in the
   managed round, so the 4-row batch costs 1.13x one row).
3. **Managed verify rounds batch the heavy GEMVs.** Arm B launches 19% fewer kernels
   (613,666 vs 755,661 over the same 384 generated tokens, prefill included) because the 4-row
   `mmvq IQ2_XXS ncols=4` (15.3 us) and `Q5_K ncols=4` replace repeated ncols=1 launches.
4. **GPU is idle ~20% of the window in both arms (80-81% busy), with CUDA graphs on.** ~1,970
   kernel launches per generated token, ~72% of them averaging under 2 us (`quantize_q8_1` 146,866 launches,
   `rms_norm`, `unary/glu`, `bin_bcast`, `copy`). Disabling graphs (`GGML_CUDA_DISABLE_GRAPHS=1`,
   same panel) drops plain decode 96.56 -> 75.28 tok/s (-22%) and stock 99.64 -> 79.67, so graphs
   are already working; what is left is per-node gap time and the tiny kernels themselves.

## What this does and does not show

- Shows: where the GPU time goes, and that no attention work can matter on this model.
- Does not show: achieved memory bandwidth per kernel (CUPTI activity records have no byte
  counts), so "mmvq is below peak bandwidth" is **not** established here.
- A change to mmvq's reduction order would not be bit-identical to stock llama.cpp and could flip
  greedy tokens, so mmvq tuning is not a free lossless win; fusing the ~1,970 small launches per
  token is numerically neutral and is the exactness-safe direction (worth at most ~20% of the
  window, realistically less).
