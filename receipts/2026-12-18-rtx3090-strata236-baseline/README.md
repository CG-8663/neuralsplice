# RTX 3090: Wiktor-literal Strata Q8-PLE / 256K ctx / native-MTP baseline reproduction

Date 2026-12-18. RTX 3090 24 GB (sm_86), `strata-q4-lite` from `build-q4l` (q4lite sm_86 tree, no Engine-B
`Q4LITE_BW_Q4`), five legs on the shared `/tmp/opus-ns-3090.lock`, 12 prompts x 192 greedy tokens, the engine's own
plain-vs-spec panel with token-ID comparison. `RLIMIT_MEMLOCK` unlimited so the PLE table locks in RAM.
`--max-context 262144 --ple-io ram --vram-reserve-mib 4000 --usage-swaps 0 --usage-profile off`.
Raw logs `*.log`, parsed tails `*.grep`, launch order `order.txt`.

Assets: `Qwen4-35B-A3B-Compact.strata` (11.5 GB) and `Qwen4-35B-A3B-PLE-Q8_0.gguf` (21.8 GB, sha256-verified against
the pack's `SHA256SUMS`) in lane scratch; `Qwen4-35B-A3B-Balanced.strata` (22.6 GB), `PLE-Q4.gguf` (11.5 GB) and
`Qwen4-35B-A3B-MTP.strata` (375 MB) from the shared model directory on the bench host.

## Result (SUMMARY lines)

| leg | pack | PLE | spec K | plain tok/s | spec tok/s | x | tok/round | identical |
|---|---|---|---:|---:|---:|---:|---:|---:|
| cq8s2  | Compact  | Q8_0 | 2 | 83.08 | **127.00** | 1.53 | 2.33 | 12/12 |
| bq8s2  | Balanced | Q8_0 | 2 | 66.02 | 76.53 | 1.16 | 2.37 | 12/12 |
| cq4s2  | Compact  | IQ4_NL | 2 | 83.38 | 128.61 | 1.54 | 2.30 | 12/12 |
| cq8s3  | Compact  | Q8_0 | 3 | 81.38 | 119.12 | 1.46 | 2.59 | 12/12 |
| cq8s2b | Compact  | Q8_0 | 2 | 85.05 | **131.40** | 1.54 | 2.33 | 12/12 |

Every leg: 12/12 prompts token-identical to plain decode (lossless), zero drive reads of experts.

## What the legs show

- **236.68 tok/s is not reproduced.** Best measured native-MTP warm decode on this card is 131.40 tok/s
  (cq8s2b; the two Compact+Q8+K2 legs bracket 127.0-131.4, ~3% run-to-run). Plain decode is 81-85 tok/s.
  Wiktor's flags/pack/residency for the 236.68 figure are not in our receipts; under every configuration we
  can build on a 24 GB card the number is ~1.8x away.
- **Pack choice dominates.** Compact holds 8189/8189 MiB of experts on the card (100%); Balanced holds
  12966/18640 MiB (64%) with 5.54 GiB of experts in pinned host RAM and its prefill chunk already cut
  1024 -> 256 for memory. That residency gap, not the PLE table, is why Balanced is ~20% slower plain and
  gains far less from MTP (verify 28-35 ms/round vs 17-20 ms/round on Compact).
- **PLE precision is free.** Q8_0 vs IQ4_NL PLE tables (20.3 vs 10.7 GiB locked) change decode by <1.3% —
  PLE lookups are ~0.7 ms/call (~4%) of the verify window either way.
- **K=2 beats K=3.** spec K=3 accepts more tokens/round (2.59 vs 2.33) but each round costs more; pooled
  119.12 vs 127.00-131.40 tok/s. Matches the independent spec sweep on this card (K=2 optimum, acceptance step3 ~0.50 collapses).

## Cross-engine context (indicative, not matched)

- llama.cpp plain on this card: 111.9 tok/s (`../2026-12-17-rtx3090-abba-k2`, different model/prompts).
- Betelgeuse plain: ~119.5 tok/s (`scratch/main/neuralsplice-3090-2p5x-breakthrough-plan.md`).
- Strata Compact+Q8 native MTP here: 127-131 tok/s — above llama.cpp plain, below the 236.68 claim and far
  below the 300 tok/s NeuralSplice target. A GGUF of this exact model does not exist on the box, so
  a same-model stock llama.cpp leg is not possible; the comparison stays indicative.

## Bottleneck targets (verify window, cq8s2 `--profile`)

Per verify round the engine reports ~16.4 ms total (`spec profile` in `cq8s2.log`):

| stage | ms/call | share |
|---|---:|---:|
| moe_routed | 4.18 | 25.6% |
| hc_pre | 3.57 | 21.8% |
| gdn | 3.55 | 21.7% |
| router_shared | 1.99 | 12.1% |
| attn | 1.34 | 8.2% |
| final_head | 0.84 | 5.1% |
| ple | 0.71 | 4.3% |

Plain decode is ~12 ms/token (83 tok/s). To beat 236.68 tok/s the verify round must roughly halve; the dense
stages (hc_pre + gdn + attn + router_shared ~ 10.4 ms/call, ~64%) are the target surface, with moe_routed
the largest single line.

## nsys CUDA census (same config, `--trace=cuda,nvtx`, 12 prompts)

Trace: `nsys/cq8s2.{qdstrm,nsys-rep,sqlite}` retained on the bench host
(9.60M kernel events, 553 MB sqlite; engine log `nsys-cq8s2.log` — under the profiler plain drops to 66.7 and
spec to 109.2 tok/s, 12/12 still identical). Wall 91.6 s, GPU kernel-busy 36.3 s + 0.7 s memcpy ≈ **40%
duty cycle** — the decode is launch/latency bound, not bandwidth bound.

Top kernels by total GPU time (whole run; decode dominates wall time):

| kernel | launches | total ms | avg us | regs/thread |
|---|---:|---:|---:|---:|
| `k_gemv<0,0,0>` (expert GEMV) | 131,562 | 3,771 | 28.7 | 64 |
| `k_hc_nd` (hc_pre down-mix) | 186,867 | 3,590 | 19.2 | **145** |
| `k_gemv<1,0,0>` | 131,562 | 2,705 | 20.6 | 61 |
| `gemv_sk_kernel<6,1>` (attn/gdn) | 138,420 | 2,462 | 17.8 | 39 |
| `k_s8_split<2,8,1>` | 99,239 | 2,376 | 23.9 | 48 |
| `gemv_sk_kernel<6,4>` | 58,920 | 1,725 | 29.3 | 40 |
| `k_router` | 131,560 | 1,487 | 11.3 | 54 |
| `k_hc_up_mix_r` | 186,867 | 1,386 | 7.4 | — |
| `k_s8_split<4,8,1>` / `<2,8,3>` / `<4,8,3>` | 173,746 | 3,271 | 15-31 | 48-56 |

That's ~3.87M kernel launches and ~4.8M runtime API calls for 12 prompts x (192 plain + ~90 spec rounds) —
on the order of ~1,000 launches per decoded token across 40 layers. Two consequences:

1. **Fusion/launch overhead is the biggest single lever.** At ~9 us average kernel duration the GPU idles
   between launches; the upstream `wide_lfuse_16` guard lift (8 -> 16 tokens/window, ~-80 launches/window) and
   `fuse_inject` N<=8 -> 16 are aimed exactly here.
2. **`k_hc_nd` at 145 registers/thread** is the register-pressure hotspot (occupancy-capped); `k_gemv` at
   61-64 regs is next. These are the kernels the Ampere verify work targets.

Bottleneck ranking for >236 tok/s: (a) cut launch count via fusion, (b) hc_pre/gdn dense-verify kernels
(reg + ILP), (c) moe_routed expert GEMV batching. PLE lookup (`ple` ~0.7-1.0 ms/call) is not the lever.

## Limits

- One card, one hour, 12 prompts; the two K=2 Compact legs give the run-to-run band (127.0 / 131.4).
- The Balanced leg ran third with a warm page cache like the others; its deficit is residency, not cold-start.
- The nsys run is the same config under `--trace=cuda,nvtx`; absolute tok/s under the profiler is lower
  (109.2 spec) and is reported only for parity, not as a baseline number.
- Kernel totals cover the whole trace (prefill + plain + spec); per-stage ms/call above comes from the
  engine's own `--profile` counters, which are the per-round authority.
