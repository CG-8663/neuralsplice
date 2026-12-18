# RTX 3090: grouping MoE verify by expert (WIN_GROUP) is 15% slower, and tree-16 verify is bound by PCIe traffic for the experts that do not fit on the card

Date 2026-12-18. RTX 3090 24 GB (sm_86, PCIe Gen4 x16), Strata `strata-q4-lite` @ `919e802e` as built for the Ampere verify work, Qwen4-35B-A3B Balanced pack,
DFlash2 drafter, `STRATA_BW_Q4=1 STRATA_BW_Q4_EXACT=1`. Two measurements, both on the shipped EXACT path:

1. A warmed, process-interleaved ABBA of `STRATA_BW_Q4_WIN_GROUP` (off = shipped default, 1 = group the routed-expert pass by expert) on tree-16 verify.
2. The PCIe receive rate during plain decode and during tree-16 decode, from NVML (`nvidia-smi dmon -s t`). Nsight Compute is refused on this host
   (`ERR_NVGPUCTRPERM`: no permission for GPU performance counters), so no per-kernel counter exists.

## Result 1: WIN_GROUP=1 is slower and not more exact

Setup (`wg-abba.sh`): one process per leg; each prints plain decode and tree-16 decode for the same 12 prompts x 96 tokens, so every leg has its own same-process plain
reference. Placement frozen (`--usage-swaps 0 --usage-profile off`), page cache read once before the first leg, one discarded warm-up leg (S0), a 22,400 MiB watchdog on the
whole card (peak 20,953 MiB at reserve 4000). Order at reserve 4000: S0(A) B A A B. `legs/` holds the engine log of every leg, `abba-status.txt` the one-line summaries.

| reserve 4000 MiB, 73.9% of the experts on the card | tree-16 tok/s | same-process plain tok/s | tokens/round | tree vs plain tokens |
|---|---:|---:|---:|---|
| A off, S0 (discarded) | 60.46 | 104.02 | 2.51 | 12/12 IDENTICAL |
| B `WIN_GROUP=1` | 51.50 | 104.33 | 2.51 | 12/12 IDENTICAL |
| A off | 60.55 | 103.99 | 2.51 | 12/12 IDENTICAL |
| A off | 60.69 | 104.59 | 2.51 | 12/12 IDENTICAL |
| B `WIN_GROUP=1` | 51.36 | 104.13 | 2.51 | 12/12 IDENTICAL |

A (two scored legs) 60.62 tok/s, B 51.43 tok/s: **B/A = 0.85**. The plain reference is flat across legs (104.0 to 104.6), so the difference is in the tree
verify itself. Tokens per round are 2.51 in every leg, as expected when both arms are exact. Exactness here is token-level only (tree tokens equal plain tokens, 12 of 12
in each leg); no logit dump was compared, so this receipt does not claim bit-exactness.

Reserve 3500 MiB is in `legs/` and `abba-status.txt` but is **not a clean ABBA**: another process on the card grew from 1,814 to 2,547 MiB between legs, so the
placement moved (77.0% of the experts on the card in the first two legs, 72.5% in the last two), and one A leg ran slow throughout (plain 70.6 tok/s against 96 to 109 in the
others; peak 22,186 MiB, close to the watchdog). Tree-16 there: B 52.59 and 50.90, A 40.93 (the slow leg) and 52.92. Nothing in those legs supports a gain from `WIN_GROUP=1`;
nothing in them is a measurement of a difference either.

## Result 2: PCIe traffic during decode

Setup (`pcie.sh`, `rates.py`): reserve 4000, frozen placement, `WIN_GROUP` off, one prompt (74 tokens) x 1024 generated tokens, NVML sampled once a second. Leg P is plain
decode only; leg T runs plain decode and then tree-16 decode in one process. The window of each phase is taken from the engine's own timing line (`ts` stamps each line when it
arrives, 1 s resolution), the mean is over the samples present in the window (dmon sometimes skips a second). Output: `rates.txt`; raw samples in `pcie/dmon-*.txt`.

| phase | duration | mean PCIe receive | peak 1 s sample | received in the window | per token / per round |
|---|---:|---:|---:|---:|---:|
| plain decode (leg P) | 12.09 s (84.6 tok/s) | 11.3 GB/s | 13.0 GB/s | ~136 GB | ~133 MB / token |
| plain decode (leg T) | 11.29 s (90.6 tok/s) | 9.5 GB/s | 12.2 GB/s | ~107 GB | ~104 MB / token |
| tree-16 decode (leg T) | 19.78 s, 359 rounds, 55.1 ms/round, 2.85 tokens/round | 15.8 GB/s | 23.6 GB/s | ~312 GB | ~870 MB / round |

The Gen4 x16 link is about 24 to 25 GB/s in practice; the tree-16 peak sample (23.6 GB/s) is at that ceiling, and a 870 MB round at that rate needs 36 ms of the 55 ms round.
Plain decode already receives 9.5 to 11.3 GB/s, so roughly half the link, while it is running at 85 to 91 tok/s.

## What this does and does not show

- 2,674 of the 10,240 routed experts (3.9 GiB) sit in pinned host memory at this reserve (`legs/*.log`: "2674 in pinned host memory"), and the source allocates them with
  `cudaHostAlloc(..., Mapped)` (tier code) and addresses them through the per-expert slab-pointer table. The receive rate is what that design predicts if the kernels read host
  experts in place. This is an inference from source plus the rate; no per-kernel counter confirms it, and the receive rate also includes any other host-to-device copy in the window.
- Taken together with the per-kernel time split in `../2026-12-18-rtx3090-strata-verify-kprof/` (the routed-expert GEMV is the largest family in a verify round), the
  tree-16 round time on this card is set mostly by host-expert bytes over PCIe, not by kernel launch gaps and not by resident-weight bandwidth. The 21 ms routed-expert share of a
  verify round measured elsewhere contains those stalls.
- In EXACT mode on sm_86 the expert-deduplicated tensor-core verify kernel is never launched: it is gated on `win_tc_on()` (FAST-only below sm_120) and on all experts being
  resident (`experts_host == 0`); neither holds here. With the default off, the routed-expert pass runs one GEMV block per (token, expert) pair.
- Why `WIN_GROUP=1` is slower was not measured. It groups tokens by expert but did not reduce host-expert bytes enough to pay for its extra route/launch work in these runs.
- Tree-16 EXACT is below plain decode on this pack (60.6 vs 104.0 tok/s, 2.51 tokens/round on the 12 prompts), so no claim of a tree speedup on this card follows from this receipt.

## Limits

One engine build; 12 prompts x 96 tokens for the ABBA, one prompt x 1024 tokens for PCIe; two scored legs per arm; token-level exactness only; the reserve-3500 legs are
unmatched; the PCIe numbers are 1 s NVML samples (MB/s as dmon prints them), not per-kernel; the distinct number of host experts per round was not measured here.
