# The large q8_0 KV error is llama.cpp's forward pass, not XKV (2026-12-08)

The parity run on Qwen2.5-0.5B (`../2026-12-08-qwen25-q8_0-passthrough/parity.json`) shows q8_0 K and V up to 0.11 and 0.28 relative error against MLX's f32 KV. A rotated cache goes through XKV's Hadamard un-rotation, so that number could point at XKV. It does not. `q8_drift.json` compares five sources with MLX's native f32 KV for the same 47-token prompt:

| Source | K max / max | V max / max | K rms / rms, worst layer | V rms / rms, worst layer | K rms, layer 0 | V rms, layer 0 |
|---|---|---|---|---|---|---|
| llama.cpp f32 cache | 0.0046 | 0.0049 | 0.0016 | 0.0033 | 0.0000 | 0.0000 |
| llama.cpp q8_0, no rotation (XKV only dequantizes) | 0.2705 | 0.5333 | 0.1252 | 0.2987 | 0.007673 | 0.008071 |
| llama.cpp q8_0, Hadamard 64 (XKV un-rotates) | 0.1128 | 0.2839 | 0.0770 | 0.1891 | 0.004438 | 0.005063 |
| MLX's KV through XKV's Q8_0 encode and decode | 0.0041 | 0.0040 | 0.0108 | 0.0090 | 0.007673 | 0.008071 |
| the same with XKV's Hadamard-64 rotation and un-rotation | 0.0048 | 0.0059 | 0.0055 | 0.0055 | 0.004438 | 0.005063 |

- Without rotation the error is larger, and there XKV does no un-rotation; its Q8_0 values are bit-exact (milestone 2, P1).
- Layer 0 depends only on the embeddings. There llama.cpp's q8_0 cache and XKV's simulation of the same quantization agree to the printed digits, with and without rotation. Turning rotation off does not remove the large drift, so un-rotation does not cause it. This check compares error against MLX, not the two decoded tensors directly, so it does not prove the un-rotation bit-exact.
- From layer 1 the llama.cpp error rises above the quantization floor, up to K 0.125 and V 0.299 without rotation (`rms_over_rms_by_layer`). Each later layer is computed from quantized K and V, so the cached values drift from the f32 trajectory. With rotation the worst layer drops to K 0.077 and V 0.189, about 37% less.

Token effect: llama.cpp's own q8_0 decode and decoding from the bridged cache flip the same near-tie at token 9 (0.05 logits in f32, `../2026-12-08-qwen25-q8_0-passthrough/README.md`).

## Inputs and command

Model `Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775`, f32 GGUF sha256 `1a6ffb79992764af7e2d8884d49ceaf597597b92908c6e5345fa8dbdeb4c3978` (as in the passthrough receipt), the same `prompt.u32`, llama.cpp `aa16847d7c49` CPU, mlx 0.32.3 CPU.

```sh
PYTHONPATH=xkv-bridge:xkv-bridge/tests/cross_engine python xkv-bridge/tests/cross_engine/q8_drift.py \
  qwen25-05b qwen25-05b-f32.gguf ./xkv_llama_tool prompt.u32 run > q8_drift.json
```
