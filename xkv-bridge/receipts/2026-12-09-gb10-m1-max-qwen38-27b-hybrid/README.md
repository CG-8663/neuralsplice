# Qwen3.8-27B over XKV: DGX Spark CUDA prefill, 16-inch M1 Max MLX decode (2026-12-09)

Qwen3.8-27B is a 64-layer hybrid: 48 gated delta-net layers and 16 full-attention layers. The DGX Spark prefilled each prompt with llama.cpp and streamed the full-attention KV and the 48 recurrent states over XKV to a 16-inch M1 Max MacBook Pro (Linux). The Mac decoded with MLX. Compared with the Mac prefilling the prompt itself, the Mac was ready 20x sooner at 1,023 tokens and 29x sooner at 4,095. At 16,383 tokens the Mac cannot prefill the prompt itself: MLX runs out of device memory. Over XKV the Mac had its own first token after 20.5 s with q8_0 KV and 23.0 s with f16 KV.

| Prompt tokens | Mac's own prefill, ready | q8_0 KV, ready | f16 KV, ready | q8_0 / f16 stream | q8_0 / f16 bytes |
|---|---|---|---|---|---|
| 1,023 | 39.79 s | 1.99 s (20x) | 2.12 s (19x) | 0.66 / 0.77 s | 192.5 / 223.9 MB |
| 4,095 | 160.59 s | 5.52 s (29x) | 6.03 s (27x) | 1.02 / 1.45 s | 299.5 / 425.3 MB |
| 16,383 | out of device memory | 20.52 s | 22.97 s | 2.48 / 4.18 s | 727.4 / 1,230.7 MB |

Medians of 3 runs, the paths in rotated order (`sweep.json`, `summary.rows`; the 16,383-token row from `sweep-16k-remote.json`, `summary`). Ready is the decode node's first own token (token 1), on its own clock from the request; stream is the time from the descriptor to the last byte, over 2.5GbE. The x factors are local ready over remote ready. Of each stream, 156.9 MB is the recurrent state: per linear-attention layer a 3 x 10,240 conv window and a 48 x 128 x 128 delta-rule state, float32. The KV of the 16 full-attention layers is 65,536 bytes per token in f16 and 34,816 in q8_0.

The Spark prefilled at 1,060 to 1,090 tokens/s at 1,023 and 4,095 tokens (937 to 953 ms and 3.78 to 3.85 s over both paths) and at 925 to 1,012 tokens/s at 16,383 (16.18 to 17.71 s). Exporting the state after prefill took 0.47 s with the q8_0 cache and 0.80 to 0.84 s with the f16 cache at 16,383 tokens. The Mac's own prefill ran at about 26 tokens/s. The Mac decoded at 123 ms per token at 1,023 tokens, 140 ms at 4,095 and 217 to 249 ms at 16,383, the same on every path.

## Tokens

The f16 and q8_0 paths gave the same 32 tokens in all 9 runs. At 1,023 and 4,095 tokens they differ from the Mac's own run at token 8 and token 21, in every repeat. The two sides hold different weights: Q4_K_M on the Spark and MLX affine 4-bit on the Mac. At the 1,023-token split, the Mac's own top two logits were 0.016 apart. The Qwen3.5-9B receipt (`../2026-12-09-gb10-m1-max-qwen35-9b-hybrid/`) used Q8_0 on the Spark and was token-exact in 27 of 27 runs.

## 16,383 tokens

The Mac's own 16,383-token prefill failed with `[omarchy] vkAllocateMemory failed: VK_ERROR_OUT_OF_DEVICE_MEMORY (request=10485760 bytes; active=16547782656 ...)` (`logs/m1-max-service-16k-local-oom.log`), and that sweep stopped. A second run, from 09:18Z (`sweep-16k-remote.json`, `remote_only.py`, `logs/m1-max-service-16k-remote.log`), sent only remote requests to a fresh service and fresh nodes with the same models and settings: one warm-up per path at 1,023 tokens, then 3 repeats per path at 16,383 tokens in rotated order. It has no local run to compare tokens with.

## Setup

| Item | Identity |
|---|---|
| Prefill nodes | DGX Spark, NVIDIA GB10, driver 580.178.04, Linux 7.0.0-1019-nvidia; llama.cpp `a4e5552dbbb8` CUDA build (Release, `GGML_NATIVE=ON`), all layers on the GPU, micro-batch 2048, flash attention on. Two nodes, up for the whole sweep: f16 KV, and q8_0 KV with llama.cpp's default Hadamard rotation |
| Decode service | 16-inch M1 Max MacBook Pro, Linux 7.3.0-2-20261110.1-lab; MLX on the GPU through the omarchy-mlx lab stack; KV cache float16, delta-rule state float32; local prefill step 512 |
| Link | LAN, 2.5GbE at the Mac |
| Model | Qwen3.8-27B (`config.json`: 64 layers, 16 key heads and 48 value heads of 128 in the linear-attention layers, 4 KV heads of 256 in the full-attention layers). Spark: `Qwen3.8-27B-Q4_K_M.gguf`, 18,973,870,432 bytes, sha256 `31629f53165ab6a7dad8c9847dcfd1fdf55829dac1e6e748f4a68581b0033d34`. Mac: `mlx-community/Qwen3.8-27B-4bit@b935172e4bb5dcd0543774a34748fb92422e3027` |
| Prompts | Qwen3.8 chat template of "Summarize the following text in three sentences." plus the first tokens of llama.cpp's `docs/*.md`, 1,023 and 4,095 tokens (`prompts.npz`), and 1,023 and 16,383 tokens (`prompts-16k.npz`) |
| Decode | 32 greedy tokens per request, the first from the prefill node on remote requests |

The probe before the sweep (`logs/m1-max-probe.log`) loaded the MLX model in 7.3 s with 0 GPU timeouts.

## Commands

```sh
# Spark: one node per path
XKV_NGL=99 XKV_NCTX=16640 XKV_NUBATCH=2048 PYTHONPATH=xkv-bridge \
  python xkv-bridge/tools/xkv_disagg.py prefill-node ./xkv_llama_tool Qwen3.8-27B-Q4_K_M.gguf config.json 47660 f16
XKV_NGL=99 XKV_NCTX=16640 XKV_NUBATCH=2048 PYTHONPATH=xkv-bridge \
  python xkv-bridge/tools/xkv_disagg.py prefill-node ./xkv_llama_tool Qwen3.8-27B-Q4_K_M.gguf config.json 47661 q8_0
# Mac: the service, then the sweep against both nodes
PYTHONPATH=xkv-bridge python -m xkv.service 47650 mlx qwen38-27b-4bit float16 512
PYTHONPATH=xkv-bridge python xkv-bridge/tools/xkv_disagg.py service-sweep http://127.0.0.1:47650 \
  f16=SPARK_ADDRESS:47660,q8_0=SPARK_ADDRESS:47661 prompts.npz 3 32 > sweep.json
PYTHONPATH=xkv-bridge python xkv-bridge/receipts/2026-12-09-gb10-m1-max-qwen38-27b-hybrid/remote_only.py http://127.0.0.1:47650 \
  f16=SPARK_ADDRESS:47660,q8_0=SPARK_ADDRESS:47661 prompts-16k.npz n16383 3 32 > sweep-16k-remote.json
```
