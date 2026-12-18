# RTX 3090: first touch of a token's per-layer-embedding row costs time, and the table does not stay in the page cache

Date: 2026-12-17. RTX 3090 24 GB, llama.cpp `fb8774a7` + `llama-cuda-verify.patch`, Qwen4-35B-A3B `GSQ-RCO-IQ3_XXS` GGUF.
The worker log shows `per_layer_token_embd.weight (size = 20752 MiB) lazy read enabled` and `enabling prefetch`: the table
is not loaded to the card; a token's row (about 88 KB) is read from the file when the token is first used. 13,373 MiB of
the model is on the card, 970 MiB is host-mapped, and the model files sit on a local ext4 disk.

## Why it was measured

In both warmed ABBA runs (`../2026-12-17-rtx3090-abba-k7`, `../2026-12-17-rtx3090-abba-k2`) the first managed leg is far
slower than every later one, and almost all of the loss is two prompts, `preason-1` and `preason-2`: 13.8 s and 32.4 s at K=7,
13.1 s and 17.1 s at K=2, against 1.5-4 s in the next leg, with verify at 100-200 ms per round against 17-40 ms. Plain
decode never touches a token it did not generate; managed verify also evaluates draft tokens that are then rejected.

## Probe (`ple_probe.cpp`, `probe.out`)

Decode steps with random token ids (never-seen with high probability), then the same ids again, then a fresh random set; the
stock-equivalent kernels, one card, timing only. Two warm-up passes first.

| | width 1 (single token), per step | width 8, per step |
|---|---:|---:|
| novel ids, first time | median 14.0 / 12.0 ms | median 32.2 / 32.0 ms |
| the same ids, second time | median 7.95 / 7.93 ms | median 13.7 / 13.8 ms |
| first warm-up pass of the process (48 steps) | mean 715 ms, max 3,986 ms | mean 48 ms, max 348 ms |

A novel token costs 4-6 ms more than a repeated one at width 1, and a novel 8-row step costs about 18 ms more than a repeated
one (about 2.3 ms per novel row). The first pass of a fresh process was far slower again (715 ms per step on average at
width 1).

## Is the page cache holding the table?

A sequential read of the second model shard (21.8 GB) at idle I/O priority took 8 min 49 s, about 41 MB/s, and raised the
box's page cache by about 1 GB (52 to 53 GB of 62 GB, 1-2 GB free, other tenants running). A cached file would have read in
seconds. So the shard was being read from disk, and it was not being retained.

## What this supports, and what it does not

Measured: first-touch rows cost 2-6 ms each in a warm process; the first steps of a fresh process cost hundreds of ms; the
shard reads from disk at tens of MB/s under idle priority and does not stay cached. Inferred, not shown: that the
first-managed-leg stalls are first-touch reads of rows for rejected draft tokens (the same two prompts stall in two runs
an hour apart, and later legs on the same prompts are fast, as a filled cache would give), and that the 100-200 ms verify
rounds are cold reads queuing on a loaded disk. It was not tested with the table pinned or pre-read (this lane did not use
root or change cache settings, and the pre-read above did not stay resident), so the cause is a strong lead and not an
established one.

For the benchmarks: a warmed ABBA hides this after the first managed leg, because later legs reuse rows the first one
touched. In real use each new prompt brings new draft tokens, so managed verify pays this on tokens plain decode never
reads. It also bears on the reported first-token latency of a fresh worker, though not on a number from that report.

## Not done

Pinning or pre-reading the table to remove the effect; measuring a first request with and without it; any change to the
worker. One card, one file, one probe.
