# Lossless Q8_0 passthrough, llama.cpp → MLX, Qwen2.5-0.5B-Instruct, CPU (2026-12-08)

Result: llama.cpp's Q8_0 KV blocks move into an MLX `QuantizedKVCache` (affine 8-bit, group 32, f32 scales) with no value changed. MLX dequantizes every passed block to ggml's `d · q` bit for bit, for all 24 layers, K and V (P1). The passed cache converts back to Q8_0 and re-emits llama.cpp's sequence state byte for byte (P3). With llama.cpp's Hadamard rotation on, the passthrough is refused (P4).

MLX decoding greedily from the passed cache gives the same 24 tokens as both engines' f32 runs. llama.cpp decoding from the same blocks leaves that path at token 9 (P2), a near-tie in every engine:

| Run (same 47-token prompt) | Token 9 | Top-1 minus top-2 logit at token 9 |
|---|---|---|
| MLX native, f32 KV | 374 | 0.048 |
| llama.cpp native, f32 KV | 374 | 0.051 |
| MLX on llama.cpp's passed Q8_0 blocks | 374 | 0.161 |
| llama.cpp native, Q8_0 KV, no rotation (the passed blocks) | 25963 | 0.043 |
| llama.cpp native, Q8_0 KV, Hadamard 64 (default) | 25963 | 0.102 |

The cache is identical in both engines (P1), so the split at token 9 comes from how each engine computes attention over Q8_0 blocks, not from the translation. The mechanism inside llama.cpp's Q8_0 attention was not isolated.

| Gate | Result |
|---|---|
| P1 every passed block dequantizes to ggml's `d · q`, bit for bit | yes, 48 tensors |
| P2 MLX tokens from the passed cache = llama.cpp's own Q8_0 tokens | no, first difference at token 9 (table above) |
| P2 MLX tokens from the passed cache = f32 reference of both engines | yes, 24 of 24 |
| P3 Q8_0 → MLX affine → Q8_0 re-emits the state | byte-identical, 307,988 bytes |
| P4 rotated export (`n_rot` 64, 64) refused for passthrough | yes |

`parity.json` repeats milestone 1's two-way run on this model. f32 and f16 caches keep parity in both directions for 24 tokens, and the parser re-emits every state byte for byte:

| llama.cpp KV | Hadamard (K, V) | llama→MLX = MLX native | MLX→llama = llama native | max rel. error K / V vs MLX native | state bytes |
|---|---|---|---|---|---|
| f32 | 0, 0 | yes | yes | 4.6e-3 / 4.9e-3 | 1,156,244 |
| f16 | 0, 0 | yes | yes | 4.7e-3 / 4.9e-3 | 578,708 |
| q8_0 | 64, 64 | no (token 9) | no (token 9) | 1.1e-1 / 2.8e-1 | 307,988 |

Qwen2 caches K in HF order, so the head-dim control of milestone 1 has nothing to undo here (`control_eq_mlx_native` is true).

## Inputs

| Item | Identity |
|---|---|
| Model | `Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775`, `model.safetensors` sha256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe` (bf16; 24 layers, 14 heads, 2 KV heads, D 64, θ 1000000) |
| GGUF | `convert_hf_to_gguf.py --outtype f32` at llama.cpp `aa16847d7c49`, sha256 `1a6ffb79992764af7e2d8884d49ceaf597597b92908c6e5345fa8dbdeb4c3978`. bf16 → f32 is exact, so both engines hold identical weights. The Qwen2 converter applies no Q/K permutation. |
| Prompt | Qwen chat template of "Explain in three sentences why the sky looks blue during the day and red at sunset.", 47 tokens (`tokenize_prompt.py`), `prompt.u32` sha256 `1857c875b118a9a144b67887b9991e84aafa9d5c1dca03262d65b464d5f46582` |
| llama.cpp | `aa16847d7c49c1094d076dc8e1cdd2413b485a98`, CPU build (`GGML_NATIVE=ON`), flash attention on, 8 threads; passthrough export with `LLAMA_ATTN_ROT_DISABLE=1` |
| MLX | mlx 0.32.3 (CPU wheel), mlx-lm 0.32.2, model cast to float32 |
| Host | AMD EPYC 7443P, 24 cores, Linux x86-64 |

## Commands

Build llama.cpp and `xkv_llama_tool` as in `../2026-12-07-smollm2-llama-mlx/README.md`, then:

```sh
python llama.cpp/convert_hf_to_gguf.py qwen25-05b --outtype f32 --outfile qwen25-05b-f32.gguf
python xkv-bridge/receipts/2026-12-08-qwen25-q8_0-passthrough/tokenize_prompt.py qwen25-05b prompt.u32
PYTHONPATH=xkv-bridge python xkv-bridge/tests/cross_engine/q8_passthrough.py \
  qwen25-05b qwen25-05b-f32.gguf ./xkv_llama_tool prompt.u32 run 24 > q8_passthrough.json
PYTHONPATH=xkv-bridge python xkv-bridge/tests/cross_engine/parity.py \
  qwen25-05b qwen25-05b-f32.gguf ./xkv_llama_tool prompt.u32 run 24 > parity.json
```

`q8_passthrough.json` and `parity.json` are those runs' output.
