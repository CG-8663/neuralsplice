# llama.cpp ↔ XKV ↔ MLX token parity, SmolLM2-135M-Instruct, CPU (2026-12-07)

Result: for every llama.cpp KV type (f32, f16, q8_0), MLX decoding from llama.cpp's translated KV gives the same 24 greedy tokens as MLX's own prefill. llama.cpp decoding from MLX's re-encoded KV gives the same tokens as llama.cpp's own prefill. The control translation that skips the head-dim un-permutation loses parity on every type.

| llama.cpp KV | Hadamard (K, V) | llama→MLX = MLX native | MLX→llama = llama native | control = MLX native | max rel. error K / V vs MLX native | control K error | state bytes |
|---|---|---|---|---|---|---|---|
| f32 | 0, 0 | yes | yes | no | 6.6e-4 / 1.0e-3 | 1.44 | 2,167,076 |
| f16 | 0, 0 | yes | yes | no | 6.6e-4 / 1.1e-3 | 1.44 | 1,084,196 |
| q8_0 | 64, 64 | yes | yes | no | 1.3e-2 / 2.5e-2 | 1.44 | 576,596 |

The f32 KV error is the difference between two engines computing 30 layers in float32, not a translation error. A llama.cpp state round-trips through the parser byte for byte (`emit_roundtrip_bytes_equal`), and llama.cpp's and MLX's native greedy tokens are identical. The q8_0 error is Q8_0 quantization after llama.cpp's Hadamard rotation, which the translation removes.

## Inputs

| Item | Identity |
|---|---|
| Model | `HuggingFaceTB/SmolLM2-135M-Instruct@12fd25f77366fa6b3b4b768ec3050bf629380bac`, `model.safetensors` sha256 `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c` (bf16; 30 layers, 9 heads, 3 KV heads, D 64, θ 100000) |
| GGUF | `convert_hf_to_gguf.py --outtype f32` at llama.cpp `aa16847d7c49`, sha256 `db8686bfb54b511f3c72c7dd8f2d60f7c9ad16048bc52b5041012a5a404630a9`. bf16 → f32 is exact, so both engines hold identical weights. |
| Prompt | chat template of "Explain in three sentences why the sky looks blue during the day and red at sunset.", 47 tokens, `prompt.u32` sha256 `fd699f6bca8d7a725086d6312d3b9e4495def3b6950a92eb0d048fd6c5c7eebe` |
| llama.cpp | `aa16847d7c49c1094d076dc8e1cdd2413b485a98`, CPU build (`GGML_NATIVE=ON`), flash attention on, 8 threads; tool `tools/xkv_llama_tool.cpp` |
| MLX | mlx 0.32.3 (CPU wheel), mlx-lm 0.32.2, model cast to float32 |
| Host | AMD EPYC 7443P, 24 cores, Linux x86-64 |

## Commands

```sh
cmake -S llama.cpp -B llama.cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF
cmake --build llama.cpp/build --target llama
python llama.cpp/convert_hf_to_gguf.py smollm2-135m --outtype f32 --outfile smollm2-135m-f32.gguf
g++ -O2 -std=c++17 -Wno-deprecated-declarations -Illama.cpp/include -Illama.cpp/ggml/include \
  xkv-bridge/tools/xkv_llama_tool.cpp -Lllama.cpp/build/bin -lllama -lggml -lggml-base \
  -Wl,-rpath,$PWD/llama.cpp/build/bin -o xkv_llama_tool
PYTHONPATH=xkv-bridge python xkv-bridge/tests/cross_engine/parity.py \
  smollm2-135m smollm2-135m-f32.gguf ./xkv_llama_tool prompt.u32 run 24 > parity.json
```

`parity.json` is that run's output.
