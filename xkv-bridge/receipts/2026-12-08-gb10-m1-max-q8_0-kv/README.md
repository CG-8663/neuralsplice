# Q8_0 KV over 2.5GbE: DGX Spark llama.cpp CUDA prefill to MLX decode on a 16-inch M1 Max (2026-12-08)

The prefill node sends llama.cpp's own `q8_0` cache blocks over XKV unchanged, and the decode service turns them into its float16 MLX cache on the GPU. At 16,382 tokens the decode node is ready 5.0 s sooner than with the f16 cache: 10.99 s instead of 15.99 s. The 2.5GbE stream carries 1.28 GB instead of 2.42 GB. The tokens match the Mac's own prefill at 1,022 and 4,094 tokens; at 16,382 tokens they leave it at token 11.

| Prompt tokens | f16 KV, ready | q8_0 KV, ready | Mac's own prefill, ready | f16 stream | q8_0 stream | f16 / q8_0 bytes | Token-exact runs, f16 / q8_0 |
|---|---|---|---|---|---|---|---|
| 1,022 | 1.07 s | 0.76 s | 2.41 s | 0.52 s | 0.28 s | 150.7 / 80.1 MB | 3 / 3 |
| 4,094 | 3.80 s | 2.59 s | 9.88 s | 2.06 s | 1.10 s | 603.7 / 320.7 MB | 3 / 3 |
| 16,382 | 15.99 s | 10.99 s | 71.16 s | 8.21 s | 4.36 s | 2,415.7 / 1,283.4 MB | 3 / 0 |

Each cell is the median of 3 runs (`sweep.json`, `summary.rows`). In every repeat the three paths ran in a rotated order, so each path took each slot once. Ready is the decode node's first own token (token 1), on its own clock from the request; stream is the time from the descriptor to the last KV byte. The prefill node also gets its first token sooner with the q8_0 cache: 5.63 s instead of 6.44 s at 16,382 tokens (`q8_0_ttft_s`, `f16_ttft_s`).

At 16,382 tokens the decode service also builds its cache in about half the time: 0.54 to 0.71 s for q8_0 against 1.10 to 1.19 s for f16 (`load_s` of each run). The q8_0 cache crosses to the GPU as int8 codes and f16 scales and is expanded there.

## Tokens

At 1,022 and 4,094 tokens all 32 tokens of every run equal the Mac's own prefill, for both caches. At 16,382 tokens the f16 runs match, and all three q8_0 runs give the same 32 tokens, which leave the local output at token 11. There the Mac's own prefill picks token 5257 with a top-1 margin of 3.81 logits, and the q8_0 path picks 8514 with a margin of 0.44 (`margins` of each run). That is not a near-tie in the reference. The q8_0 cache changes what the model computes: llama.cpp runs the whole prefill against its quantized cache, so the cached values drift from the f16 trajectory layer by layer (`../2026-12-08-q8_0-cache-drift/`). The decode node adds no error of its own: it turns each block into exactly `d·q` rounded once to float16 (SPEC, lossless-translations table; `tests/unit/test_mlx_decode.py`).

## Setup

| Item | Identity |
|---|---|
| Prefill nodes | DGX Spark, NVIDIA GB10, driver 580.178.04, Linux 7.0.0-1019-nvidia; llama.cpp `a4e5552dbbb8` CUDA build (Release, `GGML_NATIVE=ON`), all layers on the GPU, micro-batch 2048, flash attention on. Two nodes, one per cache type, both up for the whole sweep. The q8_0 node runs with `LLAMA_ATTN_ROT_DISABLE=1`, so its blocks are unrotated |
| Decode service | 16-inch M1 Max MacBook Pro, Linux 7.3.0-2-20261110.1-lab; MLX on the GPU through the omarchy-mlx lab stack (`mlx` 0.32.4.dev202612052121+6d50a472c, `mlx-lm` 0.1.dev1+gf8160ea4b); weights and KV cache in float16; local prefill step 512 |
| Link | LAN, 2.5GbE at the Mac; `iperf3` 2.35 Gbit/s each way (`../2026-12-08-gb10-m1-max-disagg/logs/`) |
| Model | `Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554` (36 layers, 8 KV heads, head_dim 128). Spark: f16 GGUF from `convert_hf_to_gguf.py --outtype f16` at llama.cpp `a4e5552`, sha256 `d77a7f4175de48c1389bd5d9f77c9527c23ed07d9c8ac417c0a9558878d4fc0c`. Mac: the same safetensors, cast to float16 |
| Prompts | the 1,022, 4,094 and 16,382-token prompts of `../2026-12-08-gb10-m1-max-mlx-service/prompts.npz` (`prompts.npz` here) |
| Decode | 32 greedy tokens per request, the first from the prefill node on remote requests |

The prefill nodes ran in a Spark GPU window from 21:29Z; the sweep ran 21:37Z to 21:46Z, inside one lab GPU ticket on the Mac.

## Commands

```sh
# Spark
XKV_NGL=99 XKV_NCTX=16640 XKV_NUBATCH=2048 PYTHONPATH=xkv-bridge \
  python xkv-bridge/tools/xkv_disagg.py prefill-node ./xkv_llama_tool qwen3-4b-f16.gguf qwen3-4b/config.json 47620 f16
LLAMA_ATTN_ROT_DISABLE=1 XKV_NGL=99 XKV_NCTX=16640 XKV_NUBATCH=2048 PYTHONPATH=xkv-bridge \
  python xkv-bridge/tools/xkv_disagg.py prefill-node ./xkv_llama_tool qwen3-4b-f16.gguf qwen3-4b/config.json 47621 q8_0
# Mac: the service, then the sweep against both nodes
PYTHONPATH=xkv-bridge python -m xkv.service 47630 mlx qwen3-4b float16 512
PYTHONPATH=xkv-bridge python xkv-bridge/tools/xkv_disagg.py service-sweep http://127.0.0.1:47630 \
  f16=SPARK_ADDRESS:47620,q8_0=SPARK_ADDRESS:47621 prompts.npz 3 32 > sweep.json
```
