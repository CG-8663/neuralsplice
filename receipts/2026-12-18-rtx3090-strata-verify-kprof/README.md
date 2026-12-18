# RTX 3090: where Strata's verify round spends its GPU time (CUPTI, plain against MTP K=1 and K=2)

Date 2026-12-18. RTX 3090 24 GB, Strata `strata-q4-lite` BW-kernel build, fast mode, `RLIMIT_MEMLOCK` unlimited (PLE table locked), Balanced pack, native MTP pack,
frozen placement, `--vram-reserve-mib 6500` (500 MiB above the earlier runs so the tracer fits under the 20,000 MiB watchdog; peak 19,371 MiB total). Three prompts
(the first three of the 12-prompt panel) x 192 greedy tokens. `tools/cupti_kprof.cpp` (LD_PRELOAD, attached to the engine process only) in three processes: **P** plain
decode only, **M1** native MTP K=1 and **M2** K=2 (each runs plain, then MTP, per prompt). Every kernel launched in a process is counted, including model load
and prefill, which are the same in P and M, so **M minus P is the speculative phase.** One run per process. The tracer slows execution: traced
verify rounds took 25-34 ms against pooled 18.3 ms (K=1) and 23.2 ms (K=2) untraced in `../2026-12-18-rtx3090-strata-mtp-memlock`, so absolute times here are
about 1.3-1.4x high (different prompt subset and a larger reserve as well); shares are the use.

## What CUPTI could not give

Strata's kernels come back from CUPTI with unusable names (binary garbage), so kernels are grouped by **launch signature** (registers per thread, block size, shared
memory). A signature is not a kernel name: two kernels can share one and one kernel can appear under two (for example a row-count template). Any role below is an
inference from launch counts and scaling and is labelled as one. `kprof-*.json` hold the per-name aggregates with the names replaced by `x`; `signature_diff.py`
regenerates `signature-diff.txt` from them.

## Result (`signature-diff.txt`)

| speculative phase, per round | K=1 (2 rows) | K=2 (3 rows) |
|---|---:|---:|
| GPU kernel time | 25.6 ms | 31.8 ms |
| kernels launched | 1,436 | 1,516 |

One extra row adds **6.2 ms** of kernel time per round (traced).

One signature dominates, **(32 regs, 256 threads, no shared memory)**, with about two launches per layer:

| rows | time (traced) | launches | per launch | share of the phase |
|---|---:|---:|---:|---:|
| 1 (plain decode, per token; upper bound) | 6.19 ms | 79.8 | 77.5 us | |
| 2 (K=1, per round) | 12.50 ms | 85.9 | 145 us | 49% |
| 3 (K=2, per round) | 16.15 ms | 91.9 | 176 us | 51% |

The launch count is nearly constant while the time per launch rises from 77.5 to 145 us (1.9x) and then another 21%: the work inside each launch scales with the number of rows. It
accounts for +3.65 ms of the +6.2 ms per extra row from 2 to 3 rows (59%). Nothing else is above 12% of a round: the next four signatures are 3.75, 2.77, 1.24
and 1.10 ms per round at K = 2. The first (143 launches) is probably the K=2 variant of the K=1 signature (74 regs, 128 threads, 32 B smem; 103 launches, 2.93 ms),
which would make it a row-count template and not new work; this is a guess from the position in the table, not something the tracer shows.

## Reading it

**Inference, not measured:** if the dominant signature is the routed-expert GEMV (about two launches per layer, memory-bound, 40% of plain kernel time) and rows route
independently, the distinct experts read per layer go 8, 15.8, 23.4 for 1, 2, 3 rows (ratios 1 : 1.98 : 2.93). The measured ratios are 1 : 2.02 : 2.61, close and a little lower,
which fits partial overlap between adjacent rows. On that reading the marginal row cost of a chain is expert-weight traffic and not an inefficient kernel, and a better
batched kernel cannot remove it unless rows share experts. That is why the prefix-sharing tree rows of another lane's tree-16 runs can differ: heavily overlapping rows
read far fewer distinct experts, and the round cost they report (about 38 ms for 16 rows, an implied 1.6 ms per extra row) is below what independent routing would give. This
receipt measures chains of 2 and 3 rows only.

## Limits

Three prompts, one process per leg, one run. Traced times about 1.4x high. Signatures, not names. The plain process counts its three prefills and the model load, so the
1-row figure is an upper bound. The reserve was 6500 MiB, so slightly fewer experts were on the card than in the 6000 MiB runs; shares of GPU time, not absolute speeds, are the use here.
