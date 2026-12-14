# XKV over TCP loopback, layer-pipelined, CPU (2026-12-08)

Stream: Llama-3.1-8B shape (32 layers, 8 KV heads, D 128), 4096 tokens, bf16, 1024-token chunks, 536,898,002 bytes. The receiver runs in a second process and acknowledges after it holds the whole sequence. Every time runs from the first sent byte to that acknowledgement. Each run was repeated 5 times; the table gives medians.

| Run | Median | Rate |
|---|---|---|
| raw socket (the stream's bytes, read and discarded) | 0.216 s | 2.32 GiB/s |
| XKV `send` / `receive`, ready layers | 0.622 s | 0.80 GiB/s (best 0.94) |
| serial: convert all 32 layers f32 → bf16, then send | 1.924 s | |
| pipelined: convert layer l + 1 while layer l is on the wire | 1.429 s | |
| `costmodel.simulate` for the pipelined run, from its measured per-layer convert times and the measured XKV rate | 1.402 s | |

Pipelining hides the conversion behind the transfer: 0.50 s less than serial, within 2% of the cost model's prediction.

## Against the 10GbE and 100GbE ceilings

| Link (`costmodel.LINKS`) | Wire ceiling | XKV software rate / ceiling | Transfer at ceiling | Decoder wait after the producer ends, pipelined | Same, serial |
|---|---|---|---|---|---|
| 10GbE TCP, MTU 9000 | 1.15 GiB/s | 0.70 | 0.434 s | 0.014 s | 0.434 s |
| 100GbE TCP, MTU 9000 | 11.5 GiB/s | 0.07 | 0.043 s | 0.001 s | 0.043 s |

The wait columns use the measured 0.040 s per layer of producer work and the link's ceiling, so they show the schedule, not this host's software rate. No physical 10GbE or 100GbE link was used; both rows compare loopback software throughput with wire ceilings.

The pre-registered bar, a loopback rate above the 10GbE ceiling, failed: 0.80 against 1.15 GiB/s. Each side runs in one Python thread and computes zlib CRC-32 over every byte (3.2 GiB/s here). The sender passes each chunk to `sendmsg` as one buffer per head, and the receiver reads each head straight into the layer's final array, so neither side copies in Python. The host was oversubscribed during the run (load average 96 on 24 cores), and receiver-only throughput moved between 0.10 and 1.25 GiB/s across repeats with CRC removed, so this host cannot resolve smaller CPU costs.

## Inputs

| Item | Identity |
|---|---|
| Host | AMD EPYC 7443P, 24 cores, Linux 7.0.14 (LXC), load average 96 at start |
| Python | 3.11.15, numpy 2.4.6, zlib 1.3.2 |
| Command | `PYTHONPATH=xkv-bridge python xkv-bridge/tools/transport_bench.py loopback > bench.json` |

`bench.json` is that run's output, with every repeat's time under `seconds`.
