### A plain decode (2 worker runs; 726963 kernels, 2527.4 ms GPU kernel time, 4308.6 ms summed window, 59% GPU-busy)

| kernel family | share | time (ms) | launches | us/launch | regs |
|---|---:|---:|---:|---:|---:|
| mmvq IQ3_S ncols=1 | 13.7% | 345.16 | 14708 | 23.5 | 63 |
| mmvq Q8_0 ncols=1 | 13.1% | 330.72 | 73596 | 4.5 | 64 |
| other | 9.0% | 228.15 | 144071 | 1.6 | 228 |
| mmvf (GEMV f32/f16) | 7.1% | 178.23 | 47696 | 3.7 | 48 |
| mmvq Q6_K ncols=1 | 7.0% | 176.84 | 3069 | 57.6 | 56 |
| mmvq Q5_K ncols=1 | 6.5% | 165.23 | 11341 | 14.6 | 47 |
| quantize_q8_1 | 6.2% | 157.46 | 124189 | 1.3 | 16 |
| rms_norm | 4.9% | 124.25 | 66474 | 1.9 | 40 |
| unary/glu | 4.3% | 109.61 | 95832 | 1.1 | 26 |
| mmvq t23 ncols=1 | 3.5% | 87.86 | 6132 | 14.3 | 88 |
| mmvq IQ2_S ncols=1 | 3.1% | 77.57 | 3989 | 19.4 | 120 |
| bin_bcast (add/mul) | 2.7% | 67.28 | 46828 | 1.4 | 20 |
| softmax/topk | 2.6% | 64.68 | 15528 | 4.2 | 47 |
| mmq (batched) | 2.5% | 62.37 | 1609 | 38.8 | 255 |
| mmvq Q4_K ncols=1 | 2.4% | 60.15 | 4297 | 14.0 | 62 |
| copy/concat | 2.0% | 50.23 | 25480 | 2.0 | 40 |

### B managed split-VERIFY (DFlash2 drafter, K=7, verify width 8) (2 worker runs; 547568 kernels, 3910.9 ms GPU kernel time, 4962.7 ms summed window, 79% GPU-busy)

| kernel family | share | time (ms) | launches | us/launch | regs |
|---|---:|---:|---:|---:|---:|
| mmvq IQ3_S ncols=1 | 26.8% | 1049.31 | 6223 | 168.6 | 63 |
| mmvf (GEMV f32/f16) | 12.6% | 494.41 | 154048 | 3.2 | 54 |
| mmvq Q8_0 ncols=8 | 11.4% | 446.56 | 41910 | 10.7 | 114 |
| mmvq Q6_K ncols=8 | 8.8% | 345.33 | 1367 | 252.6 | 114 |
| mmvq IQ2_S ncols=1 | 4.7% | 183.20 | 1683 | 108.9 | 120 |
| mmvq Q5_K ncols=8 | 4.3% | 168.00 | 4590 | 36.6 | 96 |
| other | 3.4% | 134.16 | 67456 | 2.0 | 89 |
| mmvq IQ3_XXS ncols=1 | 3.4% | 134.05 | 907 | 147.8 | 63 |
| mmvq t23 ncols=8 | 2.7% | 106.06 | 2482 | 42.7 | 191 |
| quantize_q8_1 | 2.3% | 91.41 | 64662 | 1.4 | 16 |
| mmvq IQ2_XS ncols=1 | 2.1% | 82.80 | 648 | 127.8 | 136 |
| mmvq IQ2_XXS ncols=1 | 2.1% | 80.96 | 777 | 104.2 | 126 |
| fattn_f16 D=256 ncols=1 | 1.8% | 70.27 | 9983 | 7.0 | 196 |
| mmvq Q4_K ncols=8 | 1.7% | 65.71 | 1739 | 37.8 | 96 |
| bin_bcast (add/mul) | 1.6% | 64.09 | 42788 | 1.5 | 22 |
| unary/glu | 1.6% | 63.72 | 45717 | 1.4 | 26 |

