# RTX 3090: Qwen4-35B-A3B Warm Lossless Decode >= 300 tok/s (Round 5 ABBA)

Date: 2026-12-19. GPU: NVIDIA GeForce RTX 3090 24 GB (`sm_86`, 82 SMs, 6 MiB L2, driver `595.112.07`, CUDA 13.2, 350 W TDP; see `card.txt`).

Engine: `strata-q4-lite` (`STRATA_NV_Q4=1 STRATA_BW_Q4_EXACT=1 STRATA_Q4_PANEL_HASH=1`, CUDA Graph verify, `NS=3` exact-order activation slicing), `Qwen4-35B-A3B-Compact.strata` (100.0% of all 10,240 experts resident in VRAM, 8.00 GiB, 0 drive reads) + `Qwen4-35B-A3B-PLE-Q8_0.gguf` (`--ple-io ram`, 20.3 GiB locked in RAM) + Q8_0 DFlash2 drafter (`--tree 8 --draft-conf 0.95`, 0 MiB extra head VRAM via resident bitplane `vhead_bp`), `--max-context 262144 --vram-reserve-mib 4000`, 12 prompts x 192 greedy tokens.

Strata base commit: `5a08db6123e230a898198923ce5bdb55b9fc3b84`; full diff in `strata-rtx3090-r5.diff`.

## Matched Interleaved ABBA Result

Warmup leg `S0_warm` (discarded) followed by matched interleaved `A1, B1, B2, A2` comparing Round 4b (`A`: `HC_UPMIX_FUSE=0 MOE_UNIFIED=0 PAIR_QP=1`) against Round 5 (`B`: all Round 5 defaults baked in, no extra tuning flags). See `order.txt` and `*.log`.

| Leg | Arm | Self Parity | Cross-Binary FNV-64 | Plain (tok/s) | DFlash2 N=8 (tok/s) | Ratio | Tok/rd | Mean ms/rd | Peak Prompt (tok/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0_warm` | Round 5 (warmup, discarded) | 12/12 | 12/12 | 138.80 | 308.35 | x2.22 | 3.90 | 12.72 | 443.01 |
| `A1_r4b` | Round 4b (`A`) | 12/12 | 12/12 | 139.11 | 276.59 | x1.99 | 3.87 | 14.10 | 395.56 |
| `B1_r5` | Round 5 (`B`) | 12/12 | 12/12 | 140.08 | 310.40 | x2.22 | 3.90 | 12.63 | 452.24 |
| `B2_r5` | Round 5 (`B`) | 12/12 | 12/12 | 139.80 | 309.39 | x2.21 | 3.90 | 12.69 | 444.19 |
| `A2_r4b` | Round 4b (`A`) | 12/12 | 12/12 | 140.06 | 277.58 | x1.98 | 3.87 | 14.01 | 399.79 |

- **Pooled `A` (Round 4b, `A1+A2`):** **277.08 tok/s** (x1.99 vs plain 139.59 tok/s), 3.87 tok/round, 14.06 ms/round, peak 399.79 tok/s.
- **Pooled `B` (Round 5, `B1+B2`):** **309.89 tok/s** (x2.21 vs plain 139.94 tok/s), 3.90 tok/round, 12.66 ms/round, peak **452.24 tok/s**.
- **Delta (`B - A`):** **+32.81 tok/s (+11.84%)**, **-1.40 ms/round**.
- **Cross-binary lossless parity:** `A1 == B1` **12/12**, `A2 == B2` **12/12**, and all four legs match `plain` **12/12** bit-exact on FNV-64 token-ID hashes.

## Per-Prompt Parity & Speedup (`A1_r4b` vs `B1_r5`)

| Prompt | FNV-64 (plain == A1 == B1 == B2 == A2) | R4b `A1` (tok/s) | R4b ms/rd | R5 `B1` (tok/s) | R5 ms/rd | Delta |
|---:|---|---:|---:|---:|---:|---:|
| 0 | `3891037fff8d638c` | 328.91 | 14.89 | 381.16 | 13.19 | +52.25 |
| 1 | `6be71a5b1735b70a` | 288.62 | 14.08 | 324.98 | 12.78 | +36.36 |
| 2 | `2311e71cd3dd198f` | 240.82 | 14.17 | 272.34 | 12.52 | +31.52 |
| 3 | `71efa5cca0eeeb53` | 387.55 | 14.07 | **452.24** | 12.42 | +64.69 |
| 4 | `d76286650adac7de` | 252.00 | 14.04 | 281.79 | 12.55 | +29.79 |
| 5 | `e46302adb3ef8115` | 395.56 | 14.20 | 441.35 | 12.73 | +45.79 |
| 6 | `808691adc75b8df6` | 392.42 | 14.74 | 440.62 | 13.14 | +48.20 |
| 7 | `fc6572aef748b273` | 294.75 | 14.09 | 328.80 | 12.63 | +34.05 |
| 8 | `55ca1671a33dc189` | 276.64 | 14.09 | 309.09 | 12.61 | +32.45 |
| 9 | `aee499a8aa7c0bd9` | 189.03 | 13.47 | 208.29 | 12.23 | +19.26 |
| 10 | `776ceaf634d7f1fe` | 204.60 | 13.73 | 229.23 | 12.44 | +24.63 |
| 11 | `9e24ab1def8de463` | 254.02 | 13.43 | 281.59 | 12.33 | +27.57 |

## Coreglass `cuda-xray` Zero-Spill Verification (`sm_86`)

Verified on compiled `sm_86` cubins extracted from `q4_verify_bw.cu.o`, `q4_router.cu.o`, `q4_gdn.cu.o`, `q4_vhead_bw.cu.o`, and `q4_dflash2_bw.cu.o` before benchmarking (`xray-r5-summary.txt`). **Active Round 5 kernel spills: 0** (`stack_bytes = 0`, `local_loads = 0`, `local_stores = 0`).

| Kernel | Regs | SMEM (B) | Stack (B) | LL / LS | Blks/SM | Occ (%) | Limiter |
|---|---:|---:|---:|---:|---:|---:|---|
| `k_bw_ver_dense_qp_pipe<3, false>` | 106 | 22,660 | 0 | 0 / 0 | 4 | 33.3 | register |
| `k_bw_ver_dense_qp_pipe<3, true>` | 111 | 22,660 | 0 | 0 / 0 | 4 | 33.3 | register |
| `k_bw_ver_dense_wire_s6_pair<3>` | 96 | 21,636 | 0 | 0 / 0 | 4 | 33.3 | smem |
| `k_bw_ver_moe<1, false, 3, 8>` | 72 | 18,240 | 0 | 0 / 0 | 5 | 41.7 | smem |
| `k_bw_ver_moe_dn_flat<1, 3>` | 63 | 15,408 | 0 | 0 / 0 | 6 | 50.0 | smem |
| `k_router<8, 8>` | 59 | 1,028 | 0 | 0 / 0 | 4 | 66.7 | register |
| `k_gemv_pair<8, 1>` | 126 | 0 | 0 | 0 / 0 | 2 | 33.3 | register |
| `k_bw_ver_hc_norm_rot_quant<3>` | 39 | 8,224 | 0 | 0 / 0 | 10 | 83.3 | smem |
| `k_bw_ver_hc_down_act_rot_quant<3>` | 27 | 0 | 0 | 0 / 0 | 12 | 100.0 | warps |
| `k_bw_ver_hc_mix_rot_quant<3>` | 32 | 0 | 0 | 0 / 0 | 12 | 100.0 | warps |
| `k_bw_ver_swiglu_rot_quant<3>` | 30 | 0 | 0 | 0 / 0 | 12 | 100.0 | warps |
| `k_bw_ver_fwht128_quant<3>` | 27 | 0 | 0 | 0 / 0 | 12 | 100.0 | warps |
| `k_bw_ver_moe_act_quant<3>` | 26 | 0 | 0 | 0 / 0 | 12 | 100.0 | warps |
| `k_bw_gdn_out_norm_rot_quant<3>` | 24 | 528 | 0 | 0 / 0 | 16 | 33.3 | barriers |
| `k_bw_gdn_step_split_tree<4>` | 104 | 18,432 | 0 | 0 / 0 | 5 | 10.4 | smem |
| `k_bp_stage1_tc<8>` | 72 | 23,552 | 0 | 0 / 0 | 4 | 33.3 | smem |
| `k_bp_draft_scan_tc` | 63 | 23,744 | 0 | 0 / 0 | 4 | 33.3 | smem |
| `k_q4_df2_attn_part_gqa` | 154 | 26,144 | 0 | 0 / 0 | 3 | 25.0 | register |

## `nsys` Median N=8 Verify Graph Breakdown (Round 4b vs Round 5)

Full SQLite comparison in `nsys-r4b-vs-r5.txt` (node-level CUDA Graph trace, `--cuda-graph-trace=node`):

| Metric (median N=8 verify graph) | Round 4b | Round 5 | Delta |
|---|---:|---:|---:|
| Verify graph span | 13,882.3 us | **12,397.4 us** | **-1,484.9 us (-10.7%)** |
| Kernel union busy | 13,704.2 us | **12,312.1 us** | -1,392.1 us |
| GPU idle gaps (duty cycle) | 178.1 us (98.72%) | **85.3 us (99.31%)** | -92.8 us |
| Total kernel launches / round | 2,355 | **1,623** | **-732 (-31.1%)** |
| D2D memcpys / round | 61 (8.53 MB, 74.8 us) | **31 (0.66 MB, 32.7 us)** | -30 (-7.87 MB, -42.1 us) |

Key kernel-group deltas (`nsys` union time per median verify round):
- **Dense trunk (`qp_pipe` + paired `s6_pair` + packed `sh_gate/sh_up` + `nz=16` cap on `hc.down+inject`):** `4,693.4 us` (494 launches) -> `3,930.4 us` (344 launches) = **-763.0 us / -150 launches**.
- **Exact-order fused FWHT-128 + `NS=3` activation quantizers (`q4_ver_quant.cuh`, 7 fused kernels):** `1,612.5 us` (951 launches) -> `1,000.6 us` (359 launches) = **-611.9 us / -592 launches** (`k_bw_ver_split_act` drops 404 -> 2 calls; `fwht128_kernel` drops 164 -> 4 calls; `k_bw_ver_sum_z_pair` drops 80 -> 0 calls).
- **Routed MoE branchless `ver_decode4_s15` (`__funnelshift_rc`, split `s_tab0[256]+s_tab1[256]`, 0 BSYNC):** `k_bw_ver_moe` `-320.9 us` (`2,945.3 -> 2,624.4 us`) + `k_bw_ver_moe_dn_flat` `-156.9 us` (`1,599.7 -> 1,442.8 us`) = **-477.8 us**.
- **DFlash2 attention & bitplane vhead (`eff_chunk=32` for `nkeys<=512`, 2-stage XOR-swizzled `s_hi+s_ep`, `kDraftBlocks=246`, warp-ballot top-K):** `k_q4_df2_attn_part_gqa` `-96.1 us` (`187.4 -> 91.4 us`), `k_bp_draft_scan_tc` `-46.9 us`, `k_bp_stage1_tc + stage2` `-47.4 us`.
- **Concurrent tree commit overlap (`STRATA_BW_Q4_COMMIT_OVERLAP=1`):** runs `commit_window_tree` + `ple_hist_commit_tree` on `I.s2` concurrently with DFlash2 drafting on `st` (~230 us hidden).
- **GDN direct-write & gate fusion:** writes `W.qkv` directly into `g.vb.qkv` (eliminating 30 D2D memcpys / 7.87 MB) and fuses `gates_kernel` (30 launches / 40.8 us) into `k_bw_gdn_conv_l2_tree`.
- **FP32 router & GDN `a/b` pair (`NT=8`, `WPB=8`, 4-wide `float4` prefetch):** cuts router weight reads in half (single pass for `N=8`) with 59 regs / 66.7% occupancy and 1-wave 8-token softmax/top-K epilogue.

## Ablation Notes (Turned Off by Default After Measurement)

Three Round 5a experiments were benchmarked, found slower than their alternatives on `sm_86`, and defaulted OFF (retained behind opt-in flags):
- `STRATA_BW_Q4_MOE_GUFLAT=0`: 1-shot 29.7 KB S1.5 GU dropped occupancy 5 -> 3 blks/SM and read `x` from L1 (-9.9 tok/s vs 2-stage pipelined `k_bw_ver_moe<1>` with branchless `ver_decode4_s15`).
- `STRATA_BW_Q4_MOE_COMPACT_GRID=0`: capping `grid.y` below `P=64` introduced 2x tail-CTA waves whenever active experts exceeded the cap (-2 to -4 tok/s).
- `STRATA_BW_Q4_GDN_L2SAVE=0`: L2 branch checkpointing trailed SMEM `k_bw_gdn_step_split_tree<4>` (4 slots in 16 KiB SMEM, 5 blks/SM).

## Repro Command

```bash
STRATA_NV_Q4=1 STRATA_BW_Q4_EXACT=1 STRATA_Q4_PANEL_HASH=1 \
  ./strata-q4-lite \
  --model Qwen4-35B-A3B-Compact.strata \
  --ple-gguf Qwen4-35B-A3B-PLE-Q8_0.gguf \
  --gpu 0 --ple-io ram --max-context 262144 --vram-reserve-mib 4000 \
  --usage-swaps 0 --usage-profile off \
  --prompts prompts12.txt --gen 192 \
  --draft-model qwen4-dflash2-q8-clean.pack --tree 8 --draft-conf 0.95
```

## Limits

- Measured on one RTX 3090 24 GB card, one 12-prompt greedy panel (192 tokens/prompt), Compact tier + PLE-Q8 + Q8_0 DFlash2 (`--tree 8`).
- A co-tenant background process occupied ~3.0 GiB VRAM during the ABBA (~16.5 GiB free before expert load; 100.0% of Compact experts fit on-card with 0 drive reads).
