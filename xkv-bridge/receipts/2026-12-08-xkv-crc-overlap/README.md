# XKV transport with CRC-32 beside the socket, before and after, loopback (2026-12-08)

Before this change, each side of `xkv.transport` ran CRC-32 and the socket on one thread in turn. Now the sender computes frame CRCs on a pool of 4 threads while a separate thread writes finished frames in order. The receiver checks chunk CRCs on a pool of 4 threads while the next chunks arrive. zlib and socket calls release the GIL, so the threads run at the same time.

| Host | XKV before | XKV after | Speedup | Raw socket | zlib CRC-32, one thread |
|---|---|---|---|---|---|
| DGX Spark (GB10 Grace CPU, aarch64) | 2.42 GiB/s | 4.42 GiB/s | 1.8x | 3.3 to 4.7 GiB/s | 4.9 to 6.1 GiB/s |
| 16-inch M1 Max MacBook Pro (Linux) | 1.64 GiB/s | 2.67 GiB/s | 1.6x | 5.7 to 7.2 GiB/s | 2.9 to 3.0 GiB/s |

Each cell is the median of three runs, before and after in alternating order. Each run is itself the median of 5 transfers of a 512 MiB stream (`spark/` and `m1-max/`, one JSON per run). The before code is `main` at `63a8581`. Both hosts are now above the 10GbE TCP ceiling of 1.15 GiB/s (`costmodel.LINKS`) and below the 100GbE ceiling of 11.5 GiB/s.

| Host | Run | Before | After |
|---|---|---|---|
| DGX Spark | XKV, each run's median | 2.58, 2.42, 2.40 GiB/s | 4.42, 4.28, 5.17 GiB/s |
| DGX Spark | serial convert-then-send, each run's median | 634, 642, 687 ms | 531, 607, 543 ms |
| 16-inch M1 Max | XKV, each run's median | 1.64, 1.63, 1.66 GiB/s | 3.16, 2.67, 2.66 GiB/s |
| 16-inch M1 Max | serial convert-then-send, each run's median | 804, 820, 803 ms | 673, 678, 715 ms |

The pipelined run does not change (455 to 529 ms before, 447 to 565 ms after, both hosts): there the f32 to bf16 conversion of each layer, not the transfer, sets the time.

A third host, an x86 LXC container (AMD EPYC 7443P), was too loaded to give a usable number: load average 87 to 96 on 24 cores, and XKV runs from 0.17 to 1.05 GiB/s for the same code. Its runs are not used.

## Setup

| Item | Identity |
|---|---|
| Stream | Llama-3.1-8B shape (32 layers, 8 KV heads, D 128), 4096 tokens, bf16, 1024-token chunks: 536,898,002 bytes |
| Spark | Linux 7.0.0-1019-nvidia, 20 cores, load average 1.1 when the runs started; Python 3.12 venv with numpy, read-only use |
| 16-inch M1 Max | Linux 7.3.0-2-20261110.1-lab, load average 2.4 when the runs started; system Python 3.14 with numpy |
| Code | before: `main` at `63a8581`; after: this branch. `CRC_THREADS = 4` |

## Command

```sh
# before/ and after/ each hold an xkv-bridge tree; one round runs before, then after
for r in 1 2 3; do for side in before after; do
  PYTHONPATH=$side/xkv-bridge python $side/xkv-bridge/tools/transport_bench.py loopback > $side-$r.json
done; done
```
