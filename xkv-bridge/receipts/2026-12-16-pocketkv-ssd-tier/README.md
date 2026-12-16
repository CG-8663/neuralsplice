# PocketKV's SSD tier, lifted into the resident prefix

Source: [karankulshrestha/pocketkv](https://github.com/karankulshrestha/pocketkv) at `b929754`
(Apache-2.0). Paths below are in that tree.

## What PocketKV does

- **Layout.** One record holds K and V of one 16-token block of one layer and one request,
  `[2, Hkv, 16, D]` in BF16: 16 KiB on Qwen2.5-1.5B. The record sits at
  `((layer * B + request) * max_blocks + block) * record_bytes` and must be a multiple of
  4 KiB (`pocketkv/store/ssd_kv.py:1-9`, `:42`).
- **I/O.** The file opens with `O_RDWR | O_CREAT | O_DIRECT | O_NOFOLLOW` (`ssd_kv.py:55`).
  Writes go through a 4 KiB-aligned host buffer. Reads go into aligned, pinned staging slots
  with `os.preadv` on 16 demand and 8 prefetch threads. An optional pybind11 reader uses
  liburing (`store/uring.cpp`); Windows uses overlapped I/O.
- **Residency.** Prefill runs one layer at a time. The first 4 blocks, the last 4 full blocks
  and the partial block stay in VRAM; the rest goes to the SSD (`store/engine.py`, `prefill`).
  A shared GPU LRU of `quota_tokens / 16` slots per layer and request holds fetched blocks.
  A prefetch never evicts a resident block (`store/cache.hpp`, `SlotCache`).
- **Selection.** Each full block keeps its per-channel min and max key (Quest). A decode step
  attends the top 128 blocks per layer by an upper-bound score (`index/quest.py:18-20`,
  `store/engine.py:181`).
- **Prefetch.** `1A` and `2M` predict a later layer's top blocks from an earlier residual and
  read up to 8 of them ahead. Each layer still attends its own selection, so a wrong guess
  costs only I/O (`store/engine.py:172-209`). `auto` turns the guess off when decode steps
  do not get 2% faster (`store/adaptive.py`).

## Where PocketKV stops being exact

1. **SSD against VRAM: always exact.** The bytes go to disk and back unchanged. The offload
   path gathers the selected blocks in ascending order (`store/engine.py:182`), which is the
   order the VRAM path uses (`index/quest.py:87-95`). Prefetch changes when bytes arrive,
   never which bytes attention reads. This is what the 48 of 48 tokens and equal logit bits in
   `analysis/results/wsl-verification.json` compare. The reference, `vram`, also runs sparse
   attention (`store/bench.py:178`: "output differs from sparse VRAM reference").
2. **Sparse against dense: exact only up to 2,191 cached tokens.** `candidate_range` gives
   `lo = 4` and `hi = n // 16 - 4`, so there are `n // 16 - 8` candidate blocks. While that is
   at most 128, every candidate is attended, in order, and the token set equals dense
   attention. From 2,192 cached tokens, Quest attends at most 128 candidates and can change
   the output. At the 15,696-token benchmark prompt, 128 of 973 candidate blocks (13.2%)
   are attended in the first decode step. The offload engine refuses dense attention
   (`store/engine.py:34`), and the PocketKV README says "Switching to dense attention can
   change the answer."

## What NeuralSplice took, and why

| | PocketKV | xkv-bridge before | xkv-bridge now |
|---|---|---|---|
| Tiered data | KV blocks of a live decode | none: the shared prefix stays in memory between requests | the shared prefix, on NVMe |
| Unit | 16-token block per layer and request | one snapshot | one record per layer (K and V), 1 MiB pages |
| Selection | Quest top 128: lossy past 2,191 tokens | none | none |
| Integrity | none | SHA-256 over layout, IDs and encoded KV | that digest, plus CRC-32 per record |
| I/O | `O_DIRECT`, aligned buffers, `preadv` threads or io_uring | memory copy | `O_DIRECT`, aligned buffers, `pwrite`/`preadv` |
| Read-ahead | predicted blocks of a later layer | none | layers in order, started only on a digest hit |
| Encodings | BF16, Qwen2 | f32, f16, bf16, f8e4m3, q8_0, mlx_affine | the same, byte for byte |
| File | named; the API removes it on exit | none | unlinked at open; it ends with the process |

NeuralSplice's engines attend densely, so a decode step reads every KV byte. Moving cold
blocks of a live decode to disk makes every step read them back: one restore of the 448 MiB
test prefix took 0.55 s on the GB10 host below. An exact block offload would need a selection
that keeps every block, which PocketKV has only up to 2,191 tokens. The KV that is cold
without changing any output is the decode node's resident prefix between requests, so the
storage layer went there:

- `xkv/ssd_kv.py`: `BlockStore` (aligned 1 MiB pages in an unlinked `O_DIRECT` file,
  free-page reuse, runs of pages in one call, CRC-32 per record), `PrefixSpill` and
  `SpilledLayers` (layers read on demand or `depth` layers ahead).
- `xkv/wire.py`: a prefix hit starts the read-ahead when the descriptor arrives, so the
  prefix reads from disk while the tail crosses the network. Each layer is read once.
- `xkv/node.py`: `fetch(..., prefix_spill=)` keeps the published snapshot on disk and frees
  the pages of the one it replaces.
- `xkv/service.py`: `--prefix-spill DIR`.

## Measurements

`tools/bench_ssd_kv.py` builds a 28-layer, 2-head, 128-dim BF16 prefix of 16,384 tokens
(Qwen2.5-1.5B geometry, 469,762,048 bytes). Each restore copies every layer into new arrays,
as the wire reader does on a hit, and its SHA-256 matches the source. Times are medians of 3.
Both hosts carried other work during the run; their load averages are in the JSON.

| Host | Path | Write s | Restore s | Restore with read-ahead s | Page-cache pages after reads |
|---|---|---|---|---|---|
| GB10, ext4 NVMe (load 32) | memory (before) | | 0.319 | | |
| | `O_DIRECT` | 0.351 | 0.657 | 0.548 | 0 |
| | buffered | 32.875 | 0.498 | 0.360 | 114,688 (448 MiB) |
| x86 container, ZFS 2.4.4 (load 240) | memory (before) | | 4.092 | | |
| | `O_DIRECT` | 4.380 | 4.637 | 5.030 | 0 (not measurable on ZFS) |
| | buffered | 1.666 | 4.110 | 5.373 | 0 (not measurable on ZFS) |

- Every restore of every path was byte-identical (`all_exact: true` in both files).
- On ext4, `O_DIRECT` left no page of the file in the page cache. Buffered I/O left 114,688
  pages, the whole file. The buffered write took 32.9 s against 0.35 s direct; that host
  had about 7 GB of memory free, so dirty-page throttling is the likely cause.
- ZFS keeps file data in its ARC, not the page cache, so `mincore` shows 0 there for both
  paths. The x86 host was CPU-bound: the memory copy alone took 4.1 s.

Raw data: [gb10-ext4-nvme-16k.json](gb10-ext4-nvme-16k.json), [x86-zfs-16k.json](x86-zfs-16k.json).

## Tests

- `tests/unit/test_ssd_kv.py`: byte round trips at page edges, page reuse, a changed page
  fails its CRC-32, short transfers, every encoding back byte for byte, read-ahead bounded by
  `depth` with each layer read once, release frees every page, a failed spill frees its pages.
- `tests/unit/test_prefix_residency_e2e.py`: at 16,384, 32,768 and 65,536 tokens over
  loopback sockets, a hit from disk streams only the tail and assembles byte-identically to a
  fresh full handoff; a replaced prefix frees its pages; a page that fails its CRC-32 drops
  the snapshot and frees its pages, and the next request reseeds it; a full disk keeps the
  prefix in memory and the request succeeds.
- `tests/unit/test_service.py`: both prefix-reuse service tests also run with `--prefix-spill`.

## Not in this change

- PocketKV's io_uring reader. Reads use positional syscalls on Python threads, which is
  PocketKV's default Linux backend.
- More than one resident prefix. The service still keeps one snapshot.
- Shrinking the file. A new prefix lands before the old one is freed, so the file peaks at
  two snapshots and stays at that size.
- A spill straight from the received arrays. The reader still copies the prefix once in
  memory before the spill.
- A model decode from a spilled prefix. The tests use the positional loopback engine.
- A measured gain from read-ahead under a real network tail. The benchmark copies only.
