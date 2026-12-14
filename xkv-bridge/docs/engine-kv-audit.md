# Engine KV-cache audit (2026-12-07)

How each local engine stores one sequence's KV cache, with the source line behind each fact. XKV's canonical form and its translators (`SPEC.md`) follow from this table.

| | llama.cpp | MLX / mlx-lm (oMLX pages the same caches) | vLLM | Strata |
|---|---|---|---|---|
| Pinned | `ggml-org/llama.cpp@aa16847d7c49` | `mlx 0.32.3`, `mlx-lm 0.32.2` (PyPI) | `vllm-project/vllm@716091df5f0e` | `Niko1221/Strata@7f7dda380ce3` |
| Layout | per layer: K rows `[cells, H_kv·D]`; V the same, or transposed `[H_kv·D, cells]` without flash attention | per layer `[B, H_kv, S, D]`, grown in steps of 256 | paged `[blocks, H_kv, block, 2·D]`, K and V concatenated on the last axis; default block 64 | main path: not in source headers (docs only) |
| K stored | post-RoPE | post-RoPE | post-RoPE | not found |
| RoPE (Llama) | interleaved pairs (NORM) over permuted Q/K rows | split-half (`rope_traditional=False`) | split-half (`is_neox_style=True`) | not found |
| Cached K head-dim order | `ggml_llama_permuted` for converters that call `LlamaModel.permute` | `hf` | `hf` | — |
| KV types | f32, f16, bf16, q8_0, q4_0, … | model dtype, or affine 4/8-bit (`QuantizedKVCache`, group 64) | auto, f16, bf16, fp8 (E4M3, per-tensor scale), more | int8 (default), q4_0, k8v4; Inkling fp8 per position and head |
| Rotation before storing | Walsh–Hadamard on K and V when the type is quantized | none | none | Hadamard before 4-bit (docs) |
| Export API | `llama_state_seq_get_data` / `_set_data` | `cache.state`, `save_prompt_cache` | KV connector: `save_kv_layer`, `start_load_kv` (per-layer paged tensors) | none found |

## llama.cpp (aa16847d7c49, 2026-12-07)

**Sequence state bytes.** `llama_context::state_seq_get_data` writes `io_magic = 0xaf143cd8` (u32) and `seq_id` (i32) first (`src/llama-context.cpp:3887`, `3902-3912`). Then `llama_kv_cache::state_write` writes the rest (`src/llama-kv-cache.cpp:2367-2437`):

- `n_stream` and, per stream, `cell_count`;
- per cell: `pos`, `n_seq_id`, an optional ext record, and the seq ids (`state_write_meta`, `:2517-2548`);
- `v_trans`, `n_layer`, `n_rot_k`, `n_rot_v` (`state_write_data`, `:2550-2559`);
- per layer: K type (i32), row bytes (u64), and the rows. Then V the same way, or, with `v_trans`, the type, element bytes, and `n_embd_v_gqa`, followed by elements row by row across cells (`:2561-2650`).

`state_read_data` refuses a state whose `v_trans`, `n_rot_k`, or `n_rot_v` differs from the target context (`:2870-2883`). `v_trans` is `!flash_attn` (`src/llama-model.cpp:3225`). The cell ext record exists only for M-RoPE and PLE models (`src/llama-kv-cache.cpp:2140-2143`). Type ids: f32 0, f16 1, q4_0 2, q8_0 8, bf16 30 (`ggml/include/ggml.h:219-249`).

**Q/K permutation.** `LlamaModel.permute` reshapes each head to `(2, D/2)` and swaps the axes (`conversion/llama.py:177-182`). `undo_permute = True` applies it to `q_proj` and `k_proj` (`:35`, `:198-207`, `:273-275`). Other converters with the same `permute`: bailingmoe, deci, deepseek, kimivl, llada, magevl, plus callers in arctic, chameleon, granite, internlm, llava, minicpm, olmo, plamo. The graph then rotates adjacent pairs. The cached K is the HF K under the fixed per-head permutation `k_ggml[2j+h] = k_hf[h·D/2+j]`, which commutes with RoPE.

**Hadamard rotation of quantized caches.** When the K type is quantized, the head dim is a multiple of 64, and neither `LLAMA_ATTN_ROT_DISABLE` nor `llama_model_set_attn_rot` turns it off, `n_rot_k` starts at 64 and doubles while it divides the head dim; `n_rot_v` is 64 (`src/llama-kv-cache.cpp:305-345`). The matrix is the orthonormal Walsh–Hadamard matrix, `res^2 == I` (`:21-59`). The graph multiplies Q, K, and V after RoPE in chunks of `n` along the head dim before storing them (`src/llama-graph.cpp:3527-3533`, `src/llama-impl.h:57-75`), and rotates the attention output back (`:3576-3577`). A llama.cpp Q8_0 cache therefore holds `Q8_0(H·k)`, not `Q8_0(k)`.

**Q8_0.** `block_q8_0 { ggml_half d; int8_t qs[32]; }`. gguf-py's numpy reference is "bit-exact same results as reference implementation in ggml-quants.c" (`gguf-py/gguf/quants.py:380-395`). XKV's encoder matches it byte for byte (`tests/unit/test_codecs.py`).

## MLX and mlx-lm (mlx 0.32.3, mlx-lm 0.32.2)

`KVCache.state = (keys, values, offset)` with keys `[B, H_kv, S_alloc, D]` and `step = 256`. `QuantizedKVCache` stores `(wq, scales, biases)` from `mx.quantize` for K and for V, with `group_size = 64` and `bits = 8` by default, and scales in the activation dtype (`mlx_lm/models/cache.py:251-417` in the installed 0.32.2). Llama-family models build RoPE with `initialize_rope(..., args.rope_traditional)`, default `False`, which is split-half (`mlx_lm/models/llama.py:31, 66-69`). Weights load in checkpoint order, so cached K is in `hf` order.

**Measured `mx.dequantize` arithmetic** (CPU, MLX 0.32.3): the result is `round(round(s·q) + b)`, each step rounded to the scale dtype. This holds for f32, f16, and bf16 scales, at 4 and 8 bits and groups of 32 and 64. A fused multiply-add and a single final rounding both disagree. XKV decodes `mlx_affine` with exactly this arithmetic (`tests/unit/test_mlx_engine.py`).

## oMLX (jundot/omlx 3cd3ec7c1d8f)

oMLX does not have its own dense KV layout. It pages mlx-lm cache objects (`KVCache`, `RotatingKVCache`, `QuantizedKVCache`, and its own `TurboQuantKVCache`, `Affine4KVCache`, `Affine8KVCache`) into 256-token blocks (`omlx/cache/paged_ssd_cache.py:87-88`, `174-247`). In SSD-only mode a block's KV lives on disk, not in GPU memory (`omlx/cache/paged_cache.py:129-149`). `save_block` flattens each layer's state into named tensors (`__nstate__`, `__affine8__`, `__turboquant__` markers) and writes safetensors atomically (`paged_ssd_cache.py:3342-3360`, `3517-3547`, `3700-3820`). The file metadata carries:

- `omlx_cache_format_version` (`"3"`; readable versions are `2`, `3`, `5`, and pooling);
- `block_hash`, `token_count`, `num_layers`, `model_name`, `block_size`;
- `cache_signature`, `payload_layout`, and per-layer cache types and meta states (`paged_ssd_cache.py:168-187`, `3850-3875`).

A block hash is SHA-256 over the model name, the parent hash (or `b"omlx-root"`), and the token ids (`omlx/cache/paged_cache.py:84-125`). Cluster prompt snapshots call mlx-lm's own `save_prompt_cache` / `load_prompt_cache` (`omlx/cluster/prompt_snapshot_cache.py:1-12, 69-84`). For plain `KVCache` and `QuantizedKVCache` layers, the MLX adapter therefore applies to oMLX unchanged. TurboQuant layers need their own codec.

## vLLM (716091df5f0e)

The logical page shape is `[L, B, H, N, C]`, and physical layouts are stride permutations (`vllm/v1/kv_cache_layout.py:17-29`; `NHD`/`HND` aliases at `vllm/config/cache.py:26-28`). The default block size is 64 (`vllm/config/cache.py:176`). The FlashAttention and FlashInfer backends hold `kv_cache` as `[num_blocks, num_kv_heads, block_size, 2·head_size]` (`vllm/v1/attention/backends/flash_attn.py:1351-1352`) and split it with `kv_cache.transpose(1, 2).split(head_size, dim=-1)` into K and V `[num_blocks, block_size, H_kv, D]` (`:1407`; `flashinfer.py` about 2604 and 3332). `do_kv_cache_update` calls `reshape_and_cache_flash(key, value, key_cache, value_cache, slot_mapping, kv_cache_dtype, layer._k_scale, layer._v_scale)` (`flash_attn.py:1595-1609`). The kernel puts token slot `s` in block `s / block_size` at offset `s % block_size` and skips negative slots (`csrc/cache_kernels.cu:353-365`). Its fp8 scale is one value or one per head (`kv_scale_stride`, `:373-405`). It stores `fp8(x / scale)` with `__NV_SATFINITE` and reads `fp8 · scale` (`csrc/quantization/w8a8/fp8/nvidia/quant_utils.cuh:45-46, 226, 270`).

- Llama applies `rotary_emb` to Q and K before attention, so cached K is post-RoPE (`vllm/model_executor/models/llama.py:228-232`), with `is_neox_style = True` (`:243-250`).
- Any `fp8*` cache dtype maps to `FP8_PER_TENSOR` (`vllm/v1/kv_cache_interface.py:112-139`); FlashAttention accepts `fp8` and `fp8_e4m3`, not `e5m2` (`flash_attn.py:416-421`).
- KV connectors receive per-layer paged tensors through `save_kv_layer` and `start_load_kv`/`wait_for_layer_load` (`vllm/distributed/kv_transfer/kv_connector/v1/base.py:418-468`). LMCache's on-wire format lives outside the vLLM tree.
- `xkv/engines/vllm_paged.py` reads (`gather`) and writes (`scatter`) one sequence through a block table on a numpy view of a layer, in either physical order. `tests/unit/test_vllm_paged.py` writes the layer with vLLM's own view and slot arithmetic in torch, then checks both directions for f16, bf16, and fp8 with per-tensor and per-head scales.

## Strata (7f7dda380ce3)

The default Flash-Next path documents `--kv int8` (default), `q4_0` ("Hadamard then 4-bit"), `k8v4`, and host streaming (`docs/DETAILS.md:244-258`). Inkling-2 documents fp16, fp8 E4M3 with one scale per position and head, and int8 with per-64 scales (`docs/INKLING_KV.md:1-20`). The tensor layout, RoPE convention, and dequant formulas for these paths are not in the opened headers. The hy4 path is an MLA latent cache (`kv_cmpr` rows plus a separate `k_pe`), with f16, f32, or Q8_0 latent rows (`engine/include/strata/hy4flash_gguf/kv_cache.hpp:9-40`). XKV v1 does not carry MLA latent caches. A Strata adapter needs the kernel sources first.

## E4M3FN

PyTorch `Float8_e4m3fn` has a sign bit, 4 exponent bits, and 3 mantissa bits with bias 7. It has no infinity, NaN is `x & 0x7F == 0x7F`, the largest finite value is `0x7E`, and the smallest normal is `0x08` (`torch/headeronly/util/Float8_e4m3fn.h:267-274, 526-536` at `pytorch@51bafeb7`). The largest finite value is 448. A plain torch cast turns values above 448 into NaN; vLLM's cache write saturates them to ±448. XKV's encoder saturates like vLLM, round-trips every finite code, and equals torch's cast of the clamped input on 65,915 values: random magnitudes, every finite code, and every midpoint between adjacent positive codes (`tests/unit/test_codecs.py`).
