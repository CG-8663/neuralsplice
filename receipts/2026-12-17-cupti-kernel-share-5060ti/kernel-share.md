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

