# RTX 3090: WIN_GROUP is 15% slower; tree-16 verify moves 0.2 to 0.9 GB of host-expert bytes per round over PCIe; distinct host experts per round are about half the host pairs

Date 2026-12-18. RTX 3090 24 GB (sm_86, PCIe Gen4 x16), Strata `strata-q4-lite` @ `919e802e` as built for the Ampere verify work, Qwen4-35B-A3B Balanced pack,
DFlash2 drafter, `STRATA_BW_Q4=1 STRATA_BW_Q4_EXACT=1`, `--tree 16 --draft-conf 0.35`. Every run is on the shipped EXACT path; every leg printed 12/12 prompts
IDENTICAL (tree-16 tokens equal plain tokens, token level only; no logit dump was compared, so nothing here claims bit-exactness). Nsight Compute is refused on this
host (`ERR_NVGPUCTRPERM`: no permission for GPU performance counters), so there is no per-kernel PCIe counter; PCIe numbers are NVML (`nvidia-smi dmon -s t`, 1 s samples).

Two placements appear and must not be mixed up. **Frozen** (`--usage-swaps 0 --usage-profile off`): 73.9% of the experts on the card and no runtime promotion; used so
every leg of an A/B has identical placement. **Usage tracking** (`--usage-swaps 64 --usage-profile off`): what the engine does by default, it promotes the experts the prompt
uses; 96.1% of routed-expert picks hit the card (90.0% in the first round, 99.8% at the end of a leg).

## 1. WIN_GROUP=1 is slower (frozen placement)

`wg-abba.sh`: one process per leg; each prints plain and tree-16 decode for the same 12 prompts x 96 tokens, so every leg has a same-process plain reference. Page cache read
once before the first leg, one discarded warm-up leg (S0), a 22,400 MiB watchdog on the whole card (peak 20,953 MiB). Order at reserve 4000: S0(A) B A A B (A = default
off, B = `STRATA_BW_Q4_WIN_GROUP=1`). Logs in `legs/`, one-line summaries in `abba-status.txt`.

| leg | tree-16 tok/s | same-process plain tok/s | tokens/round |
|---|---:|---:|---:|
| A, S0 (discarded) | 60.46 | 104.02 | 2.51 |
| B | 51.50 | 104.33 | 2.51 |
| A | 60.55 | 103.99 | 2.51 |
| A | 60.69 | 104.59 | 2.51 |
| B | 51.36 | 104.13 | 2.51 |

A (scored legs) 60.62, B 51.43 tok/s: **B/A = 0.85**. The plain reference is flat, so the difference is in the verify itself; tokens per round are equal in all legs.
Reserve 3500 MiB (legs L06 to L09) is **not a clean ABBA**: another process on the card grew from 1,814 to 2,547 MiB between legs, so placement moved (77.0% then 72.5% of the
experts on the card) and one A leg ran slow throughout (plain 70.6 tok/s against 96 to 109 elsewhere; peak 22,186 MiB). Tree-16 there: B 52.59 and 50.90, A 40.93 (slow leg) and
52.92. Those legs show no gain for B and do not measure a difference. Why B is slower was not measured.

## 2. Usage tracking against frozen placement (the shipped default is the faster one)

`panel.sh`, order F U U F, same 12 prompts x 96 tokens, reserve 4000, `panel/` holds logs and dmon samples, `panel-rates.txt` the pooled PCIe rates (`rates_panel.py`).

| leg | tree-16 tok/s | same-process plain tok/s | PCIe receive, tree-16 windows pooled over 455 rounds | PCIe receive, plain decode |
|---|---:|---:|---:|---:|
| F | 60.61 | 104.41 | 12.6 GB/s mean, 520 MB per round | 10.0 GB/s, 95 MB per token |
| U | 73.12 | 104.53 | 6.2 GB/s mean, 214 MB per round | 6.5 GB/s, 61 MB per token |
| U | 73.57 | 103.43 | 9.2 GB/s mean, 314 MB per round | 7.0 GB/s, 67 MB per token |
| F | 58.61 | 98.11 | 13.2 GB/s mean, 564 MB per round | 10.1 GB/s, 103 MB per token |

Usage tracking is 21 to 25% faster than frozen placement and receives 40 to 60% fewer bytes per round. Tree-16 is still 0.70x of plain (2.51 tokens/round; break-even needs
a round of 24.0 ms, a U round is 34.2 ms, an F round 41.4 ms). The U legs differ from each other by 100 MB per round; two legs do not say why. The plain-decode windows of the last leg cover 11 of 12 prompts (one timing line was not matched), which
only changes the token count behind its per-token figure.

## 3. Single long prompt (frozen), peak against the link

`pcie.sh`, `rates.py`, `pcie/`: one 74-token prompt x 1024 generated tokens.

| phase | duration | mean PCIe receive | peak 1 s sample | per token / per round |
|---|---:|---:|---:|---:|
| plain decode (leg P) | 12.09 s | 11.3 GB/s | 13.0 GB/s | ~133 MB / token |
| plain decode (leg T) | 11.29 s | 9.5 GB/s | 12.2 GB/s | ~104 MB / token |
| tree-16 decode (leg T) | 19.78 s, 359 rounds, 55.1 ms/round, 2.85 tokens/round | 15.8 GB/s | 23.6 GB/s | ~870 MB / round |

That prompt is host-heavier than the 12-prompt panel (870 against 520 to 564 MB per round at the same placement). Its peak sample, 23.6 GB/s, is at the practical Gen4 x16 ceiling
(about 24 to 25 GB/s); the panel means (6 to 13 GB/s) are not.

## 4. Pairs against distinct host experts per verify round (frozen)

`count.sh`, `route_count_patch.py`, `count/`: a counting-only kernel, added to a private copy of the engine next to the routed-expert pass, so it is recorded inside the CUDA graphs and
counts every replay. Per layer call it counts the (token, expert) pairs, those that hit host-resident experts (pinned host memory), and the distinct experts among them. The first
version, which ran on the host, only saw the first eager window per width; its numbers (one round, N=16: 16.7 host pairs, 8.0 distinct per layer) are not used. Timing is
unchanged by the counter (tree-16 60.54 tok/s, same as the uninstrumented 60.6).

| verify width | layer calls | pairs/layer | host pairs/layer | distinct experts/layer | distinct host experts/layer | host pairs / distinct host |
|---|---:|---:|---:|---:|---:|---:|
| N=8 (406 rounds) | 16,240 | 64 | 5.53 (8.6%) | 31.4 | 3.00 | 1.85 |
| N=16 (49 rounds) | 1,960 | 128 | 12.69 (9.9%) | 50.6 | 5.74 | 2.21 |
| all N>=2 (455 rounds) | 18,200 | | 8.9% of pairs | | | 1.92 (114,734 host pairs, 59,903 distinct) |

One token reads 8 experts per layer; a 16-row verify touches 50.6. Host experts average 1.51 MiB (3.93 GiB over 2,674). Per round that is 252 host pairs (about 380 MB if every pair
were read separately) against 132 distinct host experts (about 198 MB). The PCIe receive measured on the same placement is 520 to 564 MB per round, 1.4 to 1.5 times the
per-pair figure, so reading is not deduplicated and something adds bytes beyond one read per pair (transfer granularity, other host traffic, or both; not separated here). Plain
decode is not counted (the plain path does not go through this counter in these runs).

## What this supports and does not

- The routed-expert pass reads host-resident experts in place over PCIe (`cudaHostAlloc` mapped memory addressed through the slab table). This is an inference from source, the
  receive rate and the pair counts; no per-kernel counter confirms it. In EXACT mode on sm_86 the expert-deduplicated tensor-core verify kernel is never launched (`win_tc_on()` is FAST-only
  below sm_120 and the kernel needs every expert resident); with the default `WIN_GROUP` off the pass runs one GEMV block per (token, expert) pair.
- Reading each distinct host expert once per round would cut the pair reads by about 1.9x on this prompt set; whether that is bytes saved on the wire was not measured.
- A bound that does not depend on the above: the CUPTI per-kernel attribution of this build (Strata repo, receipt `2026-12-18-rtx3090-verify-kprof`, tree-16 EXACT, 79 verify rounds, reserve 6500 with usage tracking on, not copied
  into this repository) gives ~39.3 ms of kernel time per verify round, of which 21.4 ms is the routed-expert family. With that family at zero cost a round is at least 17.9 ms (traced; 13.8 ms
  if the tracer inflates times 1.3x, the factor measured for a different tracer run), and at 2.51 tokens/round and 9.57 ms per plain token the speedup over plain decode is at most 1.34x (1.74x).
  Tree-16 at 2.51 tokens/round cannot reach 2.5x on this card by MoE work alone. Launch gaps would only lower these bounds. That attribution is another author's receipt: I quote it, I did not rerun it.
- Tree-16 EXACT is below plain on this pack in every measurement here (0.49x to 0.71x).

## Limits

One engine build; 12 prompts x 96 tokens (ABBA, panel, counts), one prompt x 1024 (PCIe); two scored legs per arm in the ABBA; token-level exactness only; reserve-3500 legs unmatched;
PCIe numbers are 1 s NVML samples of the whole card, not per kernel; the counter runs only on the frozen placement; plain-decode pair counts not taken; the counts come from a private
instrumented copy whose patch is `route_count_patch.py` (the log prefix there was renamed from an internal tag for this receipt).
