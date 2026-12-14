# Target engine: Merlin (Rust + Metal, Apple Silicon)

[existential-birds/merlin](https://github.com/existential-birds/merlin), Apache-2.0.
Text-only LLM engine in Rust over Metal for macOS Apple Silicon.

## Why it fits

- **Fast decode on our target models.** Measured on M4 Max (546 GB/s): Qwen3.5-4B
  4-bit at 161.5-166.6 tok/s vs 145.4 for pipelined `mlx-vlm`; Inkling-2-Mini-4bit
  at 98-103 tok/s vs 46.2 (`2.12x`). Loads MLX `affine`/`mixed-4-8`/`nvfp4`/`mxfp8`
  safetensors checkpoints directly — our converted model dirs work as-is.
- **Server surface already OpenAI-shaped.** `merlin-server` (axum) exposes
  `/v1/chat/completions` and `/v1/logprobs` — the two calls a Spec-Fabric
  verify/draft endpoint needs.
- **Scope limit:** macOS + Metal only, single-stream focus. It is a decode-side
  and same-host engine, not a Linux/CUDA prefill node.

## Spec-Fabric

- **Verify target:** same HTTP adapter shape as the llama.cpp LAN driver —
  greedy verify via `/v1/chat/completions` + `/v1/logprobs`. Candidate pairing:
  small-VRAM draft (llama.cpp/ANE) → Merlin verify on the Mac, where its 2x
  decode advantage on Inkling-2/Qwen3.5 turns directly into more accepted
  tokens per second.
- **Draft target:** also viable (fast single-stream), but its models are the
  same large checkpoints as the verify side; asymmetric drafting gains more
  from a cheap drafter elsewhere.
- Token parity gate applies unchanged: Merlin publishes `256/256` exact greedy
  parity vs the FP32 mlx-vlm oracle at `kv=F32`, so it can sit behind the
  "same tokens first" check.

## XKV-Bridge

- **Gap: no KV state export/import API upstream.** Merlin's cache lives in
  Rust-side Metal buffers (per-layer KV plus Gated-DeltaNet recurrent state);
  there is no `state_seq_get_data`/`save_prompt_cache` equivalent. A remote
  CUDA/Vulkan prefill cannot stream KV into it today.
- **Adapter work if wanted:** upstream endpoint for state export/import +
  an XKV canonical section for GDN recurrent state (the hybrid models carry
  `[layers, heads, D, D]` state alongside KV). Until that exists, treat Merlin
  as a **self-prefill decode engine**: on the same Mac its own prefill is fast
  (36 ms/32 tok after the zero-spill MMA work), so the bridge matters less
  than for llama.cpp-CPU decode nodes.
- **Status:** Spec-Fabric HTTP adapter — planned (new driver mirroring
  `drivers/llama_lan.py`). XKV decode target — watching (blocked on upstream
  state API).
