# XKV serialization profile: where the time goes before the wire (2026-12-17)

Question: the two-host bridge has never beaten both standalone hosts. The wire-ceiling table
(`tools/cost_table.py`) says a 64K-token Qwen3-32B state (16.0 GiB) takes 13.9 s on 10GbE. Is the wire the
bottleneck?

Answer: no. The per-byte CPU work around the wire is, and one stage of it was removable.

## 1. What the earlier real-pair receipts already showed

`2026-12-14-agent-real-pair-qualification.md`, Qwen3-0.6B f16 KV, CUDA prefill host to a Mac decode host, ~2.5GbE:

| Context | KV on wire | pfast | export | wire | import | export rate |
|---|---|---|---|---|---|---|
| 4K | 469.8 MB | 0.42 s | 1.175 s | 1.739 s | 0.32 s | 400 MB/s |
| 16K | 1879.2 MB | 1.71 s | 4.97 s | 6.41 s | 4.22 s | 378 MB/s |
| 48K (loopback) | 5.5 GB | 11.72 s | 14.35 s | 1.37 s | 3.09 s | 383 MB/s |

"export" is the engine's state dump plus `parse` (`node.client_split` adds `export_ms` and `parse_ms`). It runs at a
constant ~380-400 MB/s whatever the context size: a per-byte cost, not a fixed one, and 3x below a 10GbE link.

## 2. Profile (this session)

`tools/serdes_bench.py` times every stage between a llama.cpp sequence-state blob and decoded KV on the far side, CPU
only, on a synthetic f16 state of a real shape. 64K tokens, 8 KV heads, head_dim 128, 2 layers, 537.7 MB, both V layouts.
Host: aarch64 Linux, GB10-class, numpy 2.5.5, memcpy 24 GB/s, crc32 7 GB/s.

* `parse` was 225-247 MB/s on the first run. cProfile (x86, shared container) put 99% of it in
  `numpy.ascontiguousarray`, the transpose copy of K and V.
* On the shared x86 container the same K copy runs at 2.9 GB/s in isolation and at ~50 MB/s inside `parse`. The
  difference is that `parse` keeps every output alive, so each copy writes **freshly mapped memory**. At 64K tokens
  one layer tensor is 134 MB,
  above glibc's mmap ceiling, so every call maps new pages and pays a fault per 4 KiB. Measured fresh-memory write
  rate on the prefill host: ~240 MB/s (57 MB/s in the shared x86 container) against GB/s when reusing a buffer.
* Framing + CRC is not a problem: 3.8-6.8 GB/s.

## 3. Change

`ggml_state.parse` returns transposed **views** of the blob for f16/bf16/f32 K and V. `wire.Writer` already copies one
chunk (a few MB, recycled by the allocator) at a time with `np.ascontiguousarray`, so the only copy left is chunk-sized
and cache-resident. `emit` of an unchanged view is the original bytes; `emit` of a fresh tensor does one copy instead
of three (`astype` and `tobytes` are gone). Q8_0 is unchanged. Output bytes are unchanged.

## 4. Result, A-B-B-A, same host, same session (raw per-run values; cold = first call)

`parse`, cold MB/s per run, old (origin/main) then new:

| V layout | old, run 1 / run 4 | new, run 2 / run 3 |
|---|---|---|
| normal | 2304 / 312 | 29494 / 29300 |
| transposed | 1352 / 122 | 29706 / 28623 |

`parse` is **28.6-29.7 GB/s in every new run** (it allocates nothing large, so memory pressure cannot touch it); the
old code ranged 122-2304 MB/s on the same host depending on what its neighbours were doing. That is 13x-240x.

`emit`, `wire_read` (receive decode) and the socket round trip are **not shown to change**: per-run values overlap
(emit cold, normal V: old 1379 / 604, new 1530 / 814; transposed V: old 912 / 618, new 913 / 128 MB/s). The host had
~1 GB free beside other tenants, and a single run varied up to 7x. The allocation tests below prove `emit` makes fewer
copies; this receipt does not claim a speedup for it. The receive path (`Reader` slot allocation, `wire_read`) and the
engine's own export/import are untouched and are the next costs.

Raw runs: `abba-prefill-host.jsonl`.

## 5. Tests

`tests/unit/test_ggml_state_copies.py` (34 tests, fail-first: 28 passed on the old code, the 6 allocation tests failed):

* parse returns the canonical `[h, s, d]` layout and emit matches an independently packed blob, f16 and bf16, both V
  layouts, token counts that are not a multiple of any tile (7, 300, 1025);
* emit still converts a tensor whose dtype differs from its encoding;
* `parse` peaks below 10% of the blob in `tracemalloc` (was 100%); `emit_parts` of a parsed state below 10% (was 50%);
  `emit_parts` of a fresh tensor below 1.5x one tensor (was 2x);
* wire frames of a parsed state equal the frames of an eager copy, byte for byte.

Full `xkv-bridge` suite: 354 passed, 3 skipped.

## 6. What this means for beating both standalone hosts

With A the prefill host and B the decode host: `T_split = P_A + X + D_B`.
Beating standalone A needs `D_B + X < D_A` (B out-decodes A by more than the transfer costs); beating standalone B
needs `P_A + X < P_B`. So the pair must be compute-rich for A and bandwidth-rich for B, and X must be small.

* On the 2.5GbE receipts, export + import (9.2 s at 16K) already exceeded the wire (6.4 s), and the wire shrinks 4x on
  10GbE and 40x on 100GbE while per-byte CPU work does not. So X stops being wire-bound as the link gets faster.
  This change removes the `parse` part of "export"; the engine's own state dump was never timed apart from it.
* Negotiated link rates (not measured throughput): the GB10 has two 100GbE-capable ports; the Mac host's wired port is
  10GBase-T.   A GB10-to-Mac pair is therefore capped near 1.1 GB/s of payload: 13.9 s for the 16.0 GiB state above, before any
  serialization.
* `2026-12-13-p15-32b-gb10-studio-crossover-negative.json` already shows the structural limit for a pair whose decode
  host decodes slower than the prefill host: no transfer cost can fix that. Pair selection comes before tuning.

Not done here: a matched two-host ABBA with `tokens_equal=true`. It needs a decode host that out-decodes the prefill
host on the same GGUF, the receive path and engine import measured, and room for the state file.
