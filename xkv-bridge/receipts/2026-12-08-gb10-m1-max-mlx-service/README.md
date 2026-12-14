# Decode service, llama.cpp CUDA prefill to MLX GPU decode over a real LAN (2026-12-08)

A decode service (`xkv/service.py`) on a 16-inch M1 Max MacBook Pro (Linux) runs MLX on the Mac's GPU. Each request is a `POST /v1/decode`. For a remote request, a DGX Spark prefills the prompt with llama.cpp CUDA and streams the KV cache over XKV across the LAN, and MLX decodes from it. For a local request, MLX prefills the prompt itself on the same GPU. The remote path wins at every measured prompt length, from 62 to 16,382 tokens. 62 tokens is the shortest length measured, so the sweep does not locate the crossover below it. All 27 runs decode the same 32 tokens on both paths.

| Prompt tokens | TTFT remote | TTFT local | Ready remote | Ready local | Ready speedup | KV stream | Token-exact runs |
|---|---|---|---|---|---|---|---|
| 62 | 73 ms | 164 ms | 259 ms | 297 ms | 1.1x | 33 ms | 3/3 |
| 126 | 93 ms | 478 ms | 550 ms | 614 ms | 1.1x | 65 ms | 3/3 |
| 254 | 134 ms | 595 ms | 419 ms | 731 ms | 1.7x | 131 ms | 3/3 |
| 510 | 210 ms | 1306 ms | 630 ms | 1439 ms | 2.3x | 259 ms | 3/3 |
| 1022 | 385 ms | 2296 ms | 1070 ms | 2430 ms | 2.3x | 517 ms | 3/3 |
| 2046 | 762 ms | 4455 ms | 1991 ms | 4593 ms | 2.3x | 1029 ms | 3/3 |
| 4094 | 1513 ms | 9814 ms | 3963 ms | 9973 ms | 2.5x | 2055 ms | 3/3 |
| 8190 | 2997 ms | 25325 ms | 7717 ms | 25621 ms | 3.3x | 4108 ms | 3/3 |
| 16382 | 6525 ms | 72004 ms | 16157 ms | 72285 ms | 4.5x | 8214 ms | 3/3 |

Medians of 3 runs per length, remote and local in alternating order, all times on the service's wall clock from the request (`timings` in the reply, defined in `../../README.md`). **TTFT** is the moment the first token is known: the XKV descriptor, which carries the Spark's first sampled token, arrives, or MLX's prefill ends. **Ready** is MLX's own first token, the second token of the reply. **KV stream** runs from the descriptor to the last KV byte. The sweep client ran on the Mac; the HTTP round trip added 1.2 ms per request (median of all 54 requests, 0.6 to 33 ms; 2.2 ms median on the 27 remote ones).

## Token parity

27 of 27 runs give the same 32 tokens from the KV that llama.cpp computed on the Spark's GPU as from MLX's own prefill on the Mac's GPU. Both engines use the same f16 weights and an f16 KV cache. The smallest top-1 minus top-2 logit margin behind any token in the sweep is 0.375, so no token sat at a near-tie.

## Where the remote time goes (16,382 tokens, medians)

| Stage | Time |
|---|---|
| Spark CUDA prefill and first-token sample | 4.00 s (4,098 tokens/s) |
| Spark `llama_state_seq_get_data` and state write | 1.55 s |
| Spark ggml-state parse to XKV tensors | 0.27 s |
| XKV stream, 2,415.7 MB at 2.35 Gbit/s (the link's TCP ceiling) | 8.21 s |
| Mac XKV tensors into an MLX `KVCache` (f16) | 1.12 s |
| Mac first MLX decode step | 0.23 s |

The local baseline is MLX prefill on the Mac's GPU in 512-token chunks: 228 tokens/s at 16,382 tokens, against 417 to 459 tokens/s from 1,022 to 4,094 tokens, as attention grows. A single prefill call of 64 to 1,024 tokens takes 0.31 to 2.52 s, and decoding takes 132 to 149 ms per token (`mlx-pilot.txt`, 12:26Z, before the sweep). Prefill and decode on this GPU stay well under the lab's 20 s limit per GPU submit.

## Projection to 10GbE and 100GbE

`tools/xkv_disagg.py project` replaces the measured KV stream with a faster link's transfer and keeps every other stage at its measured median. A transfer takes the longer of the wire ceiling and XKV's software rate on this Mac: 0.55 GiB/s over loopback (`../2026-12-08-gb10-m1-max-disagg/m1-max-loopback.json`, the CPU-side receive path that the service also uses).

| Prompt tokens | Stream MB | Transfer at 10GbE or 100GbE | Ready remote, 10GbE | Ready remote, 100GbE | Ready local |
|---|---|---|---|---|---|
| 1022 | 150.7 | 256 ms | 808 ms | 808 ms | 2430 ms |
| 4094 | 603.7 | 1025 ms | 2933 ms | 2933 ms | 9973 ms |
| 16382 | 2415.7 | 4101 ms | 12044 ms | 12044 ms | 72285 ms |

XKV's software rate sets the transfer at both speeds. This is a projection; no 10GbE or 100GbE link was used.

## Setup

| Item | Identity |
|---|---|
| Prefill node | DGX Spark, NVIDIA GB10, driver 580.178.04, Linux 7.0.0-1019-nvidia; llama.cpp `a4e5552dbbb8` CUDA build, all layers on the GPU, micro-batch 2048, f16 cache, flash attention on |
| Decode service | 16-inch M1 Max MacBook Pro, Linux 7.3.0-2-20261110.1-lab; MLX on the GPU through the omarchy-mlx lab stack (`mlx` 0.32.4.dev202612052121+6d50a472c, `mlx-lm` 0.1.dev1+gf8160ea4b); weights and KV in float16; local prefill step 512 |
| Link | LAN, 2.5GbE at the Mac; `iperf3` 2.35 Gbit/s each way (`../2026-12-08-gb10-m1-max-disagg/logs/`) |
| Model | `Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554` (36 layers, 8 KV heads, head_dim 128). Spark: f16 GGUF from `convert_hf_to_gguf.py --outtype f16` at llama.cpp `a4e5552`, sha256 `d77a7f4175de48c1389bd5d9f77c9527c23ed07d9c8ac417c0a9558878d4fc0c`. Mac: the same safetensors, cast to float16 |
| Prompts | Qwen3 chat template of "Summarize the following text in three sentences." plus the first tokens of llama.cpp's `docs/*.md` (`a4e5552`), 62 to 16,382 tokens (`prompts.npz`, sha256 `8e90f4ec5c8fe093f17f482801b22020e7cdf01e233dde99714248782d414358`) |
| Decode | 32 greedy tokens per request, the first from the prefill node on remote requests |

The prefill node ran in a Spark GPU window from 17:33Z; the sweep ran 17:35Z to 17:47Z, inside one lab GPU ticket on the Mac.

## Commands

```sh
# Spark
XKV_NGL=99 XKV_NCTX=16640 XKV_NUBATCH=2048 PYTHONPATH=xkv-bridge \
  python xkv-bridge/tools/xkv_disagg.py prefill-node ./xkv_llama_tool qwen3-4b-f16.gguf qwen3-4b/config.json 47620
# Mac: the service, then the sweep against it
PYTHONPATH=xkv-bridge python -m xkv.service 47630 mlx qwen3-4b float16 512
PYTHONPATH=xkv-bridge python xkv-bridge/tools/xkv_disagg.py service-sweep http://127.0.0.1:47630 \
  SPARK_ADDRESS:47620 prompts.npz 3 32 > sweep.json
PYTHONPATH=xkv-bridge python xkv-bridge/tools/xkv_disagg.py project sweep.json config.json 0.5486165513420171 > projection.json
```
