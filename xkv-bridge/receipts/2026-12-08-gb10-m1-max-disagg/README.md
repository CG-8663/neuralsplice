# Disaggregated prefill with real engines over a real LAN: DGX Spark CUDA prefill, 16-inch M1 Max CPU decode (2026-12-08)

The Spark prefills with llama.cpp on its GB10 GPU and streams the KV cache over XKV to a 16-inch M1 Max MacBook Pro (Linux) across the LAN. The Mac loads the cache into its own llama.cpp and decodes. Against the Mac prefilling the same prompt itself, the remote path wins at every measured prompt length, from 63 to 16,383 tokens. 63 tokens is the shortest length measured, so the sweep does not locate the crossover below it.

| Prompt tokens | TTFT remote | TTFT local | Ready remote | Ready local | Ready speedup | KV stream | Token-exact runs |
|---|---|---|---|---|---|---|---|
| 63 | 21 ms | 163 ms | 59 ms | 184 ms | 3.1x | 7 ms | 3/3 |
| 127 | 28 ms | 300 ms | 78 ms | 320 ms | 4.1x | 14 ms | 3/3 |
| 255 | 40 ms | 636 ms | 115 ms | 657 ms | 5.7x | 25 ms | 3/3 |
| 511 | 59 ms | 1293 ms | 181 ms | 1344 ms | 7.4x | 51 ms | 3/3 |
| 1023 | 107 ms | 2798 ms | 321 ms | 2823 ms | 8.8x | 101 ms | 0/3 |
| 2047 | 214 ms | 6479 ms | 618 ms | 6507 ms | 10.5x | 202 ms | 0/3 |
| 4095 | 414 ms | 15865 ms | 1182 ms | 15898 ms | 13.4x | 401 ms | 3/3 |
| 8191 | 858 ms | 53468 ms | 2367 ms | 53529 ms | 22.6x | 800 ms | 0/3 |
| 16383 | 1952 ms | 140484 ms | 4958 ms | 140684 ms | 28.4x | 1599 ms | 3/3 |

Medians of 3 runs per length, remote and local in alternating order, all times on the Mac's wall clock from the request. **TTFT** is the moment the first token is known: the XKV descriptor, which carries the Spark's first sampled token, arrives, or the local prefill ends. **Ready** is the moment the Mac has produced its own first token: the second token of the reply. Remote ready includes every Mac-side stage: the ggml-state emit, the state hand-off to the engine process, the import, and the first decode step. Both are wall clock minus the decode steps that come after the token. **KV stream** runs from the descriptor to the last KV byte.

The local baseline is CPU-bound and moves with the Mac's load. A first sweep at 07:30Z measured local ready 1 to 22% lower (131.5 s at 16,383 tokens). It is not used here because its remote ready left out the state hand-off.

## Token parity

18 of 27 runs give the same 32 tokens from the transferred cache as from the Mac's own prefill. Both engines are deterministic, so each length either matches in all 3 runs or in none. Every mismatch is at a near-tie, below the pre-registered 0.5-logit defect bar:

| Prompt tokens | First differing token | Remote: token, top-1 minus top-2 logit | Local: token, margin |
|---|---|---|---|
| 1023 | 20 | 11, 0.143 | 389, 0.102 |
| 2047 | 20 | 11, 0.0145 | 389, 0.0091 |
| 8191 | 1 | 8514, 0.220 | 3233, 0.052 |

The cache arrives byte for byte, as in milestones 1 and 2. The two runs differ because the Spark's CUDA kernels and the Mac's CPU kernels compute the prefill with different rounding.

## Where the remote time goes (16,383 tokens, medians)

| Stage | Time |
|---|---|
| Spark CUDA prefill and first-token sample | 1.34 s (12,193 tokens/s) |
| Spark `llama_state_seq_get_data` and state write | 0.31 s |
| Spark ggml-state parse to XKV tensors | 0.13 s |
| XKV stream, 469.8 MB at 2.35 Gbit/s (the link's TCP ceiling) | 1.60 s |
| Mac ggml-state emit | 0.12 s |
| Mac state hand-off to the engine process (`/dev/shm` write) | 0.07 s |
| Mac `llama_state_seq_set_data` (import) | 1.15 s |
| Mac first decode step | 0.07 s |

The local baseline is CPU-bound. llama.cpp on the Mac's CPU prefills Qwen2.5-1.5B Q8_0 at 420.5 tokens/s for 512 tokens (`logs/llama-bench-mac-pp512.txt`, 6 threads, recorded at 11:31Z), and slower for long prompts as attention grows.

## Projection to 10GbE and 100GbE

`tools/xkv_disagg.py project` replaces the measured KV stream with a faster link's transfer and keeps every other stage at its measured median. A transfer takes the longer of the wire ceiling and XKV's measured software rate on the Mac: 0.55 GiB/s median over loopback (`m1-max-loopback.json`, 5 repeats, Mac load 8 to 10 from other work).

| Prompt tokens | Stream MB | Transfer at 10GbE or 100GbE | Ready remote, 10GbE | Ready remote, 100GbE | Ready local |
|---|---|---|---|---|---|
| 1023 | 29.3 | 50 ms | 270 ms | 270 ms | 2823 ms |
| 4095 | 117.4 | 199 ms | 980 ms | 980 ms | 15898 ms |
| 16383 | 469.8 | 798 ms | 4156 ms | 4156 ms | 140684 ms |

At both speeds XKV's software rate, not the wire, sets the transfer time, so 10GbE and 100GbE project the same. The projected remote path also wins at every measured length. This is a projection; no 10GbE or 100GbE link was used.

## Setup

| Item | Identity |
|---|---|
| Prefill node | DGX Spark, NVIDIA GB10, driver 580.178.04, Linux 7.0.0-1019-nvidia; llama.cpp `a4e5552dbbb8` CUDA build (Release, `GGML_NATIVE=ON`), all layers on the GPU, micro-batch 2048 |
| Decode node | 16-inch M1 Max MacBook Pro, Linux 7.3.0, CPU only; llama.cpp `a4e5552dbbb8` CPU build, 6 threads, micro-batch 512 |
| Link | LAN, 2.5GbE at the Mac (MTU 1500). `iperf3`, 10 s each way: Spark to Mac 2.35 Gbit/s received, 0 retransmits; Mac to Spark 2.35 Gbit/s, 0 retransmits (`logs/iperf3-*.txt`, recorded at 11:31Z). This is the 2.5GbE TCP ceiling in `costmodel.LINKS` |
| Model | `Qwen/Qwen2.5-1.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775` (28 layers, 2 KV heads, D 128). One Q8_0 GGUF on both hosts: bf16 GGUF from `convert_hf_to_gguf.py`, then `llama-quantize` to F16, then Q8_0; sha256 `f8fe8f66211a06f53b7cdc24da21ade3b79683e43482e98a914c593869942ac9` |
| Cache | f16 K and V, flash attention on, no Hadamard rotation (f16 caches are never rotated) |
| Prompts | Qwen chat template of "Summarize the following text in three sentences." plus the first tokens of llama.cpp's `docs/*.md` (`a4e5552`), cut to each length (`prompts.npz`) |
| Decode | 32 greedy tokens per run, the first from the prefill node |

Weights are Q8_0 because the Mac's CPU has no BF16 instructions.

## Commands

```sh
# Spark (GPU owner lock held)
XKV_NGL=99 XKV_NCTX=16640 XKV_NUBATCH=2048 PYTHONPATH=xkv-bridge \
  python xkv-bridge/tools/xkv_disagg.py prefill-node ./xkv_llama_tool qwen25-15b-q8_0.gguf config.json 47620
# Mac
XKV_NCTX=16640 XKV_THREADS=6 XKV_NUBATCH=512 PYTHONPATH=xkv-bridge \
  python3 xkv-bridge/tools/xkv_disagg.py decode-node ./xkv_llama_tool qwen25-15b-q8_0.gguf config.json \
  SPARK_ADDRESS 47620 prompts.npz 3 32 > sweep.json
PYTHONPATH=xkv-bridge python3 xkv-bridge/tools/transport_bench.py loopback > m1-max-loopback.json
PYTHONPATH=xkv-bridge python xkv-bridge/tools/xkv_disagg.py project sweep.json config.json 0.5486165513420171 > projection.json
iperf3 -c MAC_ADDRESS -t 10 > logs/iperf3-spark-to-mac.txt     # Spark; iperf3 -s on the Mac
iperf3 -c MAC_ADDRESS -t 10 -R > logs/iperf3-mac-to-spark.txt
llama-bench -m qwen25-15b-q8_0.gguf -t 6 -p 512 -n 0 -r 3 > logs/llama-bench-mac-pp512.txt   # Mac
```

`xkv_llama_tool` is built from `tools/xkv_llama_tool.cpp` against each host's `libllama` (see `../2026-12-07-smollm2-llama-mlx/README.md`). The sweep ran on 2026-12-08 from 11:11Z to 11:25Z.
