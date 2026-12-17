# CUPTI kernel-time breakdown and idle-time decomposition of Qwen4-35B-A3B decode on the RTX 3090

Date 2026-12-17. RTX 3090 24 GB (sm_86, driver 595.112.07, CUDA 12.0 toolkit / CUPTI 2022.4.1), llama.cpp `fb8774a7` +
`llama-cuda-verify.patch` with the MUL_MAT_ID fix of `../2026-12-17-rtx3090-mmid-width8`, `GSQ-RCO-IQ3_XXS` GGUF,
DFlash2 drafter `dflash2-Q8_0.gguf`, K=7, `verify_limit=8`, CUDA graphs on (llama.cpp default), one prompt
(`pcode-1`, 192 decode tokens). Same method as `../2026-12-17-cupti-kernel-share-5060ti`: `tools/cupti_kprof.cpp`
preloaded into the worker, counting only kernels that start after the worker's ready file appears, so load,
calibration and drafter admission are excluded. Each arm is two worker runs (a warm-up leg and a measured leg),
driven by the panel's own `run_one`. This receipt is the 3090's answer to where the time goes before any
graph-capture or kernel work; it makes no speed claim.

`kernel-share.md` is `tools/kprof_report.py` over `raw/` (pooled over the two legs of each arm). `idle-gaps.txt` is
`tools/kprof_gaps.py` over a separate traced plain leg (the full event trace is 39 MB and not committed).

## Correction made inside this receipt

The first pass of this receipt (and the PR text and a message that quoted it) gave plain decode as 58-59% GPU-busy and
bounded a plain step at 1.7x. That figure used the first-to-last-kernel window of each leg, which includes the first
request's one-time setup and prompt prefill (244 ms of a 1,513 ms trace). Over steady decode only, plain decode is
**79.3% busy and 20.7% idle**, which bounds the gain from removing every idle microsecond at 1/0.793 = **1.26x**.
The table below keeps both views.

## Kernel time (`raw/`, `kernel-share.md`)

| | plain decode (A) | managed K=7 (B) |
|---|---:|---:|
| GPU busy, first-to-last-kernel window (includes first-request setup) | 58.4% / 58.9% | 79.9% / 77.8% |
| kernels per committed token | 1,674 / 2,112 | 1,404 / 1,448 |
| GPU kernel time per committed token | 5.82 / 7.34 ms | 10.09 / 10.28 ms |
| GPU kernel time per verify round (68 rounds) | | 28.5 / 29.0 ms |

Legs are warm-up / measured. The two plain legs differ by 26% in kernel count for the same 192 tokens and the cause is
not isolated, so ranges are given. The tracer costs time: traced plain legs decoded at 10.3-10.8 ms per token against
8.78 ms untraced in `../2026-12-17-rtx3090-abba-k7`. The kernel-count and kernel-time rows still come from the
pooled windows; the steady-state decode below (6.84 ms per token, 5.43 ms of kernels, 1,620 kernels) is a different
leg with the first request removed, and its kernel time is slightly below the 5.8-7.3 ms range.

## Where the idle time goes (`idle-gaps.txt`, plain decode, one traced leg)

The trace is split at the end of the last one-time call. Before it is the first request (setup and prefill, 244 ms);
after it is steady decode (300,341 kernels, about 185 tokens).

| steady plain decode | per token |
|---|---:|
| window | 6.84 ms |
| kernel time | 5.43 ms (79.3%) |
| idle | 1.41 ms (20.7%) |
| idle in **one gap per token** of 50 us or more (187 gaps, mean 1.27 ms, median 1.05 ms) | 1.28 ms |
| idle in the other 276,218 gaps (between dependent kernels and graph nodes) | 0.13 ms |

So graph-boundary and kernel-to-kernel latency is negligible (0.13 ms per token). The idle is one host hand-off per
token. The host events around a median-length gap (listed in `idle-gaps.txt`) are:

1. the previous token's last kernel ends and a 993,280-byte copy returns the logits (the 248,320-entry vocabulary) to the host;
2. about **530 us with no CUDA call at all**: CPU-side work between the logits copy and the next token's inputs;
3. about 110 us of about 25 small host-to-device copies (token, positions, masks) and syncs;
4. a `cudaGraphLaunch` whose host call takes 396 us before the first kernel of the next step starts (a second launch
   follows; 7.6 launches per token in all, median 413 us each, 3.77 ms of host time per token inside the call).

What is not known: what the 530 us of CPU time consists of. The argmax over 248,320 logits, batch construction and
llama.cpp's per-step graph bookkeeping are the candidates; this trace has no CPU samples. And whether the 396 us launch
latency shrinks with a smaller or pre-armed graph is not tested.

## Setup paid by the first request on a fresh worker (`idle-gaps.txt`, first lines)

Before steady decode the trace holds about 122 ms of one-time CUDA calls (`cudaFuncSetAttribute` 62.5 ms, occupancy
queries 25.0 ms, `cudaGraphInstantiate` 18.7 ms, `cudaFuncGetAttributes` 15.9 ms) inside a first request that took 244 ms
including prefill of the prompt. The worker has no startup warm-up decode (`ls_worker_llamacpp.cpp` mentions
"graph warmup" only in a comment about changing the row count), while stock `llama-server` runs one. In
`../2026-12-17-rtx3090-abba-k7/rows.json` the ingest time of the plain legs (`prefill_s`, no startup calibration) averaged
0.54 s against 0.15 s for the managed legs, whose calibration decodes warm the kernels first. That is consistent with a
first-request cost the worker could pay before reporting ready. It is a lead, not a measured cause of the reported
first-token latency; nothing here changes the worker.

## What follows from it

1. **Whole-step graph capture is not where the plain step's time is.** llama.cpp already launches the step as CUDA
   graphs; the idle that remains is one host hand-off per token (1.28 ms of a 6.84 ms traced step) plus 0.13 ms
   elsewhere. Removing all idle bounds the step at 1.26x, and a larger graph would not remove the 530 us of CPU work or
   the launch latency. The remaining time is 5.43 ms of kernels for 1,620 launches.
2. **Managed decode does more GPU work per committed token, not less: 10.1-10.3 ms against 5.8-7.3 ms, 1.4-1.75x.**
   The single-column MMVQ launches that carry a verify batch average 168.6 us for IQ3_S against 23.5 us in plain
   decode (7.2x per launch; one launch covers every verify row), consistent with `../2026-12-17-rtx3090-abba-k7`
   finding each exact verify row costs about 70% of a plain step.
3. So the plain step's levers on this card are kernel time (5.43 ms) and the per-token host hand-off (1.28 ms); the
   verify path's lever is kernel time per row. None is claimed here.

## Limits

One prompt, one model file, two runs per arm, one card. The idle decomposition is one traced plain leg. The drafter's own
kernels are in B and not separated. `kernel-share.md` labels `mmvq t23` for a type the report does not name. CUPTI
timestamps cost time (about 20%), so absolute per-token times are inflated against the untraced 8.78 ms.

## Tool changes

`tools/cupti_kprof.cpp`: optional `KPROF_COMM=<prefix>` attaches only to a matching process (a harness that gives the worker
and its GPU-less driver one environment otherwise lets the driver overwrite the worker's output with an empty one; the first
attempt here wrote four empty files for that reason); optional `KPROF_TRACE=<tsv>` appends every kernel, runtime call,
memcpy and synchronization event after the gate. `tools/kprof_report.py` takes an optional second argument naming the
managed arm. New `tools/kprof_gaps.py` splits a trace into first-request setup and steady decode and decomposes the idle time.
