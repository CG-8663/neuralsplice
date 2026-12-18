# RTX 3090: first-touch cost of a token's per-layer-embedding row with `load_mode=mmap+mlock`, llama.cpp

Date 2026-12-18, after `RLIMIT_MEMLOCK` was raised to unlimited on the box (a fresh session reports `ulimit -l: unlimited`; first line of
`probe.out`). Same probe as `../2026-12-17-rtx3090-first-touch-ple-rows` (`ple_probe.cpp`; random token ids, then the same ids again),
now with `PLE_MLOCK=1` selecting `LLAMA_LOAD_MODE_MMAP_MLOCK` against the default load. Same card, model and build; width 1 and 8, 48 steps per
row, two warm-up passes, medians in ms.

| | width 1 novel | width 1 repeated | width 8 novel | width 8 repeated |
|---|---:|---:|---:|---:|
| default (`load_mode=mmap`) | 12.83 / 11.72 | 7.79 / 7.84 | 27.30 / 27.80 | 13.53 / 13.48 |
| `mmap+mlock` | 10.12 / 10.82 | 7.86 / 7.87 | 27.89 / 27.80 | 13.59 / 13.58 |

Two sets of novel ids per cell. Model load took 5.2 s with the lock mode and 5.0-5.2 s without; both logs show the same
`CPU_Mapped model buffer size = 20752.42 MiB` (`load-lines.txt`).

## What this shows, and what it does not

Measured: with the lock mode selected and the limit raised, a never-seen token still costs 2.3-3.0 ms more than a repeated one at width 1
(3.9-5.0 ms without the lock mode) and about 14 ms more per 8-row step (about 1.7 ms per novel row, the same with and without it). The
width-1 penalty is somewhat smaller with the lock mode; the width-8 one is unchanged.

**Not measured: whether the table was actually locked.** `VmLck` was not read, and the logs do not say. Equal load times and an identical mapped
buffer in both runs do not settle it. Two readings follow, and this probe cannot tell them apart:

- the lock did not cover the lazily-read table, and the cost is first-touch reads from page cache or disk;
- the table was locked, and the cost is CPU-side work done the first time each row is used.

The `LS_LOAD_STATE VmLck` line that the worker's `LS_LOAD_MODE=mmap_mlock` switch logs (a separate branch) reads the lock directly and decides it.
It has since been read, in `receipts/2026-12-18-rtx3090-managed-verify-attribution` (another lane's receipt, same card): `VmLck` was about 970 MiB
on the locked legs and 0 without, and the managed panels showed no locked/unlocked difference. So the 20.75 GiB lazily-read table is **excluded from
llama.cpp's lock** (only the 970 MiB host-mapped part was locked), which is the first reading above. The persisting cost here is therefore first-touch
reads of an unlocked table, and the fix is to pre-touch or prefetch that tensor at load, not a load-mode flag.

Also observed: the first warm-up pass of a fresh process, 715 ms per step on average on 2026-12-17, was 17.9 ms (width 1) today; the page cache
was warm. That fits a cold-cache effect and not a permanent cost, but the cache state was not controlled either day.

## Limits

One card, one file, one probe, two novel id sets per cell, deterministic order of runs (default then lock mode) in one session.
