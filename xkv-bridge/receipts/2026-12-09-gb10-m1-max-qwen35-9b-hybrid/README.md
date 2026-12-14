# A hybrid model over 2.5GbE: Qwen3.5-9B, DGX Spark llama.cpp CUDA prefill to MLX decode on a 16-inch M1 Max (2026-12-09)

Qwen3.5-9B keeps KV in only 8 of its 32 layers. The other 24 are gated delta-net layers, whose whole history is a fixed-size recurrent state. XKV sends that state next to the KV, so the stream grows with the prompt only through 8 layers. At 16,383 tokens the decode node on the Mac has its own first token after 6.77 s with q8_0 KV, against 223.95 s with its own prefill: 33 times sooner. Every one of the 27 remote runs gives the same 32 tokens as the Mac's own prefill.

| Prompt tokens | Mac's own prefill, ready | q8_0 KV, ready | f16 KV, ready | q8_0 unrotated, ready | q8_0 / f16 stream | q8_0 / f16 bytes | Token-exact, f16 / q8_0 / unrotated |
|---|---|---|---|---|---|---|---|
| 1,023 | 13.82 s | 0.75 s (18x) | 0.82 s (17x) | 0.76 s | 0.25 / 0.30 s | 70.5 / 86.2 MB | 3 / 3 / 3 |
| 4,095 | 54.26 s | 1.84 s (29x) | 2.18 s (25x) | 1.84 s | 0.42 / 0.64 s | 124.0 / 186.9 MB | 3 / 3 / 3 |
| 16,383 | 223.95 s | 6.77 s (33x) | 8.00 s (28x) | 6.83 s | 1.15 / 2.01 s | 338.0 / 589.6 MB | 3 / 3 / 3 |

Each cell is the median of 3 runs (`sweep.json`, `summary.rows`). In every repeat the four paths ran in a rotated order, so each path took each slot once. Ready is the decode node's first own token (token 1), on its own clock from the request; stream is the time from the descriptor to the last byte. The x factors are local ready over remote ready. The Spark's first token reaches the Mac sooner still: 5.29 s at 16,383 tokens against 223.8 s (`q8_0_ttft_s`, `local_ttft_s`).

Of each stream, 52.7 MB is the recurrent state: per linear-attention layer a 3 x 8,192 conv window and a 32 x 128 x 128 delta-rule state, float32. That part does not grow with the prompt. The KV of the 8 full-attention layers is 32,768 bytes per token in f16 and 17,408 in q8_0. A dense Qwen3-4B stream at 16,382 tokens was 2,415.7 MB in f16 (`../2026-12-08-gb10-m1-max-q8_0-kv/`).

## Tokens

All 27 remote runs, 9 per path, equal the Mac's own 32 greedy tokens at all three lengths. The two engines run different weights: the Spark prefills the Q8_0 GGUF and the Mac decodes the 4-bit MLX conversion, so a run's KV and state come from a slightly different model than the one that decodes them. The rotated q8_0 path (llama.cpp's default, un-rotated on the Mac's GPU) and the unrotated one give the same tokens and almost the same ready time here.

The state translation itself is checked on Qwen3.5-0.8B with float32 MLX on the CPU (`parity-qwen35-0.8b.json`, `tests/cross_engine/hybrid_parity.py`). llama.cpp's conv and delta-rule states, parsed by XKV, differ from MLX's own by at most 0.74% and 1.23% (worst layer, max error over max value). XKV's decode equals MLX's own prefill for 13 tokens and llama.cpp's own decode for 13 tokens; at token 13 all three engines sit on a near-tie, a top-1 margin of 0.006 logits in MLX and 0.007 in llama.cpp.

## Setup

| Item | Identity |
|---|---|
| Prefill nodes | DGX Spark, NVIDIA GB10, driver 580.178.04, Linux 7.0.0-1019-nvidia; llama.cpp `a4e5552dbbb8` CUDA build (Release, `GGML_NATIVE=ON`), all layers on the GPU, micro-batch 2048, flash attention on. Three nodes, one per path, up for the whole sweep: f16 KV, q8_0 KV with llama.cpp's default Hadamard rotation (K 256, V 64), and q8_0 KV with `LLAMA_ATTN_ROT_DISABLE=1` |
| Decode service | 16-inch M1 Max MacBook Pro, Linux 7.3.0-2-20261110.1-lab; MLX on the GPU through the omarchy-mlx lab stack (`mlx` 0.32.4.dev202612052121+6d50a472c, `mlx-lm` 0.1.dev1+gf8160ea4b); KV cache float16, delta-rule state float32; local prefill step 512 |
| Link | LAN, 2.5GbE at the Mac; `iperf3` 2.35 Gbit/s each way (`../2026-12-08-gb10-m1-max-disagg/logs/`) |
| Model | Qwen3.5-9B (32 layers: 24 linear attention with 16 key heads and 32 value heads of 128, 8 full attention with 4 KV heads of 256). Spark: `unsloth/Qwen3.5-9B-GGUF` `Qwen3.5-9B-Q8_0.gguf`, sha256 `809626574d0cb43d4becfa56169980da2bb448f2299270f7be443cb89d0a6ae4`. Mac: `mlx-community/Qwen3.5-9B-4bit@8b2b98c00a6b4d291155e4890773ca8f769aee53` |
| Prompts | Qwen3.5 chat template of "Summarize the following text in three sentences." plus the first tokens of llama.cpp's `docs/*.md`, 1,023, 4,095 and 16,383 tokens (`prompts.npz`) |
| Decode | 32 greedy tokens per request, the first from the prefill node on remote requests |

The prefill nodes ran in a Spark GPU window from 01:18Z; the sweep ran 01:25Z to 01:45Z, inside one lab GPU ticket on the Mac.

## Commands

```sh
# Spark: one node per path
XKV_NGL=99 XKV_NCTX=16640 XKV_NUBATCH=2048 PYTHONPATH=xkv-bridge \
  python xkv-bridge/tools/xkv_disagg.py prefill-node ./xkv_llama_tool Qwen3.5-9B-Q8_0.gguf qwen35-9b/config.json 47640 f16
XKV_NGL=99 XKV_NCTX=16640 XKV_NUBATCH=2048 PYTHONPATH=xkv-bridge \
  python xkv-bridge/tools/xkv_disagg.py prefill-node ./xkv_llama_tool Qwen3.5-9B-Q8_0.gguf qwen35-9b/config.json 47641 q8_0
LLAMA_ATTN_ROT_DISABLE=1 XKV_NGL=99 XKV_NCTX=16640 XKV_NUBATCH=2048 PYTHONPATH=xkv-bridge \
  python xkv-bridge/tools/xkv_disagg.py prefill-node ./xkv_llama_tool Qwen3.5-9B-Q8_0.gguf qwen35-9b/config.json 47642 q8_0
# Mac: the service, then the sweep against all three nodes
PYTHONPATH=xkv-bridge python -m xkv.service 47650 mlx qwen35-9b-4bit float16 512
PYTHONPATH=xkv-bridge python xkv-bridge/tools/xkv_disagg.py service-sweep http://127.0.0.1:47650 \
  f16=SPARK_ADDRESS:47640,q8_0=SPARK_ADDRESS:47641,q8_0_unrot=SPARK_ADDRESS:47642 prompts.npz 3 32 > sweep.json
# state parity on Qwen3.5-0.8B, CPU
PYTHONPATH=xkv-bridge:xkv-bridge/tests/cross_engine python xkv-bridge/tests/cross_engine/hybrid_parity.py \
  qwen35-08b Qwen3.5-0.8B-BF16.gguf ./xkv_llama_tool 1000 24 > parity-qwen35-0.8b.json
```
