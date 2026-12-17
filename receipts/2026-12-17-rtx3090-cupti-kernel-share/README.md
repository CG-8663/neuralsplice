# CUPTI kernel-time breakdown of Qwen4-35B-A3B plain and managed decode on the RTX 3090

Date 2026-12-17. RTX 3090 24 GB (sm_86, driver 595.112.07, CUDA 12.0 toolkit / CUPTI 2022.4.1), llama.cpp `fb8774a7` +
`llama-cuda-verify.patch` with the MUL_MAT_ID fix of `../2026-12-17-rtx3090-mmid-width8`, `GSQ-RCO-IQ3_XXS` GGUF,
DFlash2 drafter `dflash2-Q8_0.gguf`, K=7, `verify_limit=8`, CUDA graphs on (llama.cpp default), one prompt
(`pcode-1`, 192 decode tokens). Same method as `../2026-12-17-cupti-kernel-share-5060ti`: `tools/cupti_kprof.cpp`
preloaded into the worker, counting only kernels that start after the worker's ready file appears, so load,
calibration and drafter admission are excluded. Each arm is two worker runs (a warm-up leg and a measured leg),
driven by the panel's own `run_one`. This receipt is the 3090's answer to where the time goes before any
graph-capture or kernel work; it makes no speed claim.

`kernel-share.md` is `tools/kprof_report.py` over `raw/` (pooled over the two legs of each arm).

## What it measures

| | plain decode (A) | managed K=7 (B) |
|---|---:|---:|
| GPU busy, share of the first-to-last-kernel window | 58.4% / 58.9% (warm / measured) | 79.9% / 77.8% |
| kernels per committed token | 1,674 / 2,112 | 1,404 / 1,448 |
| GPU kernel time per committed token | 5.82 / 7.34 ms | 10.09 / 10.28 ms |
| window per committed token | 9.97 / 12.47 ms | 12.64 / 13.21 ms |
| GPU kernel time per verify round (68 rounds) | | 28.5 / 29.0 ms |

The two plain legs differ by 26% in kernel count for the same 192 tokens and the cause is not isolated, so ranges
are given. The tracer itself costs time: the traced plain legs decoded at 10.3-10.8 ms per token against 8.78 ms
untraced in `../2026-12-17-rtx3090-abba-k7`.

## What follows from it

1. **Plain decode leaves the card idle 41-42% of the time** on this stack (about 1.7-2.1 thousand launches per
   token, 4.2-5.1 ms of idle per token while traced). Removing every idle gap would shorten a traced plain step
   by at most 1/0.59 = 1.7x, and less once the tracer's own cost is excluded. Whole-step graph capture can only
   remove idle time; it cannot reach 2.5x of a plain step on these numbers, and whether it recovers most of the gap
   depends on what the idle time is. CUPTI shows kernels only: how much of it is the host-resident per-layer
   embedding, the graph split it forces, launch overhead or the harness handshake is **not** decomposed here.
2. **Plain decode's kernel time is 5.8-7.3 ms per token.** The planning estimate of a 2.7 ms DRAM floor (about 2 GB
   read per token at the card's bandwidth) is an estimate, not measured here. Registers and per-launch times of
   the biggest families are in `kernel-share.md`; none of that is attributed to a cause here.
3. **Managed decode does more GPU work per committed token, not less: 10.1-10.3 ms against 5.8-7.3 ms, 1.4-1.75x.**
   The single-column MMVQ launches that carry a verify batch average 168.6 us for IQ3_S against 23.5 us in plain
   decode (7.2x per launch; one launch covers every verify row), consistent with `../2026-12-17-rtx3090-abba-k7`
   finding each exact verify row costs about 70% of a plain step. A graph cannot remove that work. Idle time is
   already smaller in B (20-22%) because a round amortises the host work over about 2.8 committed tokens.

So for the 3090 the work has two separable parts that this receipt supports measuring independently: idle time in
the plain step (graph capture, bounded as above) and kernel time per verify row (batched kernels that stay
bit-exact). Neither is claimed here.

## Limits

One prompt, one model file, two runs per arm, one card. The drafter's own kernels are in B and are not separated
(its Q8_0 `ncols=8` launches are in the table). `kernel-share.md` labels `mmvq t23` for a type the report does not
name. Pooled shares mix the warm and measured legs.

## Tool changes

`tools/cupti_kprof.cpp` gains an optional `KPROF_COMM=<prefix>`: attach only to a process whose name starts with it.
A harness that gives the worker and its GPU-less driver one environment otherwise lets the driver overwrite the
worker's output with an empty one (the first attempt here wrote four empty files for that reason).
`tools/kprof_report.py` takes an optional second argument naming the managed arm; its default is unchanged.
