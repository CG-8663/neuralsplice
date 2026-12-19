# RTX 3090: k_s8_nt unroll-4 ABBA — NEUTRAL

Date 2026-12-18. RTX 3090 24 GB (sm_86). Warm interleaved ABBA of the `k_s8_nt` unroll-4 variant
(`build-q4l-u4`) against the `build-q4l` baseline, engine `strata-q4-lite` in EXACT mode
(`STRATA_NV_Q4/STRATA_BW_Q4=1`), Balanced pack + PLE-Q4 (`--ple-io ram`), DFlash2 drafter N=16,
`--vram-reserve-mib 6000`, 12 prompts x 48 greedy tokens. Leg order off1, on1, on2, off2
(`*.log`).

## Result

| leg | binary | plain tok/s | dflash2 N=16 tok/s | x plain | identical |
|---|---|---:|---:|---:|---:|
| off1 | build-q4l    | 99.83 | 67.01 | 0.67 | 12/12 |
| on1  | build-q4l-u4 | 101.53 | 67.92 | 0.67 | 12/12 |
| on2  | build-q4l-u4 | 99.24 | 66.99 | 0.68 | 12/12 |
| off2 | build-q4l    | 101.09 | 66.75 | 0.66 | 12/12 |

Pooled: off 66.88 vs on 67.46 tok/s = **+0.9%**, inside the leg-to-leg band (66.75-67.92). Per-round
verify time is unchanged (~29 ms/round both arms). All four legs 12/12 token-identical — the unroll
is bit-exact but buys nothing on this kernel at this shape.

## Reading

`k_s8_nt` is not the dense-verify bottleneck: the earlier kprof census put it at ~4.7 ms/round inside a
~29 ms verify round, and quadrupling its unroll moves the round by <1%. The remaining verify time sits
in `k_hc_nd`/`k_hc_up_mix` (hc_pre), `gemv_sk` (gdn/attn) and the `k_s8_split` family — consistent with
the nsys census in `../2026-12-18-rtx3090-strata236-baseline`.

## Limits

- One card, one pack (Balanced — the only full pack that fits beside the PLE table under the cap),
  one ABBA, 48 tokens/prompt.
- The dflash2 arm is slower than plain on this config (x0.67); that is the known specmoeoff-off
  placement ceiling, not what this ABBA measured. The comparison is on-vs-off inside the same arm.
