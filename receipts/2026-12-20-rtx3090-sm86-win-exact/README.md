# RTX 3090 SM86 exact-verify speed recovery (v1.0.2 follow-up)

Context: `56689bb` (v1.0.1) defaulted `STRATA_BW_Q4_WIN_TC_EXACT` off to restore
100% greedy parity on the 3090 (Wiktor retest: 12,264/12,264). The side effect
was warm short-panel managed decode dropping 222 -> 118.2 tok/s. Exact mode had
collateral-disabled two things the fast path relied on: the deduplicated grouped
MoE kernels in verify windows, and the Wide-32/64 linear-suffix verify path.

`layer-splice/native/strata-q4-sm86-win-exact.patch` (applies after
`strata-q4-parity.patch` on the pinned Strata `5a08db61`) turns both back on
for exact mode only:

1. `q4_engine.cu` — exact verify windows take the grouped MoE kernels
   (`grouped_gu`/`grouped_dn`) at every N instead of the per-pair `k_gemv`
   launches that re-decode each expert slab once per token pair. The header of
   `q4_moe.cu` claims these are bit-identical; the harness below proves it on
   SM86 hardware.
2. `q4_engine.cu` — `moe_routed` gets an `exact_win` flag that keeps exact
   windows off the `grouped_tc_*` tensor-core arm at N >= 32 (`opt.moe_tc`
   defaults on for CUDA; TC MoE is lossy off Blackwell). Without this guard,
   enabling wide windows would have silently broken parity.
3. `q4_bw.hpp` — `wide_win_on` returns `sub_lossless_on` (default on) when
   `p.exact`, re-enabling the Wide-32/64 linear-suffix verify path. Every op in
   an N = 17..64 exact window runs the same per-row kernels as N <= 16 (dense
   `gemv_s8_split`/`gemv_sk`, `fused_router_wide` tiles the N <= 16 router
   kernel, `vhead_bp` head, GDN/attn verify at sized `max_ver_n_`).

## Kernel-level evidence (`q4_win_grouped_test`, new in `engine/tests/q4lite/`)

Synthetic Section-4 slab region, 8 experts covering the Compact code pairs,
D = 2048 / I = 512 / top_k = 8, on the RTX 3090 (SM86, CUDA 12.0). Compares
`moe_gu`/`moe_dn` (per-pair) vs `grouped_gu`/`grouped_dn` bit for bit, then
times both chains:

```
N= 1  gu+dn pairwise   0.040 ms   grouped   0.035 ms    1.15x   bits: gu same dn same
N= 2  gu+dn pairwise   0.059 ms   grouped   0.074 ms    0.80x   bits: gu same dn same
N= 4  gu+dn pairwise   0.103 ms   grouped   0.102 ms    1.01x   bits: gu same dn same
N= 8  gu+dn pairwise   0.189 ms   grouped   0.172 ms    1.10x   bits: gu same dn same
N=16  gu+dn pairwise   0.359 ms   grouped   0.321 ms    1.12x   bits: gu same dn same
N=32  gu+dn pairwise   0.690 ms   grouped   0.579 ms    1.19x   bits: gu same dn same
N=64  gu+dn pairwise   1.369 ms   grouped   1.069 ms    1.28x   bits: gu same dn same
PASS: grouped == per-pair bit for bit at every N
```

Build/run: `cmake -S engine/src/q4lite/kexp_tests -B build-q4k -DQ4K_CUDA=ON
-DQ4K_CUDA_ARCH=86 && cmake --build build-q4k --target q4_win_grouped_test`.

## Not yet verified

End-to-end warm short-panel tok/s and the 12,264/12,264 parity sweep need the
full Compact model + worker — the retest on the reference host covers that.
The MoE-stage win here is bounded (~1.3x at N=64 on synthetic slabs); the
larger expected effect is amortization: N=32/64 windows cut the number of
verify rounds per accepted token.
