# OECP-1.0 Normative Specification

[Standard overview](README.md) · [Engine Compatibility Map](ENGINE-COMPATIBILITY.md) · [Adoption Guide & Conformance](ADOPTION-GUIDE.md)

- **Protocol Name:** Open Engine Composition Protocol (`OECP`)
- **Version:** `1.0` (`OECP_ABI_VERSION = 1`, wire magic `"OECP"`)
- **Status:** Draft Proposal for Upstream Engine Adoption
- **Requirement Keywords:** `MUST`, `MUST NOT`, `SHOULD`, `MAY` follow RFC 2119.

---

## 1. Scope and Terminology

OECP-1 defines the contract between a **Coordinator** (any orchestrator, router, speculative-decoding controller, disaggregation manager, or evaluation harness) and an **Engine** (any LLM or multimodal inference runtime).

### Key Terms

- **Session (`sid`):** An isolated sequence-execution context inside an engine bound to one loaded model and a caller-scoped state history (KV cache, recurrent state, and optional stateful sampling processors).
- **Position (`pos`):** Zero-based logical token index in a session's sequence. After prefilling $N$ tokens, the session's live length is $N$ and the next token is evaluated at `pos = N`.
- **Verify Width (`W`):** The number of candidate tokens evaluated in a single `verify_batch` call (`[anchor, draft_0, ..., draft_{W-2}]`).
- **Exactness Contract:** Machine-readable claims declared per loaded model specifying when composed execution matches serial, cold, single-stream execution of the same engine and weights.
- **State Topology:** Per-layer classification of sequence memory (`full_attn`, `sliding_attn`, `mla_latent`, `gdn_recurrent`, `ssm_mamba`, `short_conv`).
- **Carrier Layout:** Exact tensor layout used when activation tensors cross a Level 3 component boundary (flat residual, split `(value, residual)` pair, or multi-stream hyper-connection state).

---

## 2. Canonical Error Model

Every OECP-1 binding (HTTP, binary UDS/SHM, and C ABI) uses the same integer status codes and stable symbolic names. An engine `MUST NOT` silently degrade an unsupported operation into a weaker one; it `MUST` return the corresponding error code.

| Code | Name | Meaning |
|---:|---|---|
| `0` | `OECP_OK` | Operation succeeded. |
| `1` | `OECP_ERR_UNSUPPORTED` | Operation, tier, or flag is not supported for this engine or loaded model. |
| `2` | `OECP_ERR_INVALID_ARG` | Malformed request, unknown model/session, invalid shape, or out-of-bounds parameter. |
| `3` | `OECP_ERR_VOCAB_MISMATCH` | Caller `vocab_fingerprint` disagrees with the loaded model's tokenizer. |
| `4` | `OECP_ERR_EXACTNESS_LIMIT` | Requested verify width exceeds `greedy_batched_exact_max_width` without `ALLOW_INEXACT_VERIFY`. |
| `5` | `OECP_ERR_ROLLBACK_RANGE` | Requested `keep_pos` cannot be restored exactly (exceeds ring depth, lacks checkpoint, or crosses non-replayable imported state). |
| `6` | `OECP_ERR_STATE_FORMAT` | Incompatible KV/state descriptor (RoPE style, head geometry, dim order, Hadamard block, quantization codec, or layer map mismatch). |
| `7` | `OECP_ERR_INTEGRITY` | CRC-32 / SHA-256 digest mismatch, bad magic, sequence gap, or truncated frame. |
| `8` | `OECP_ERR_CARRIER_MISMATCH` | Level 3 activation carrier layout or width does not match the peer stage's declared layout. |
| `9` | `OECP_ERR_CAPACITY` | Context length, slot limit, memory admission budget, or frame size budget exceeded. |
| `10` | `OECP_ERR_BUSY` | Session or single-flight engine resource is currently busy; safe to retry. |
| `11` | `OECP_ERR_INTERNAL` | Engine runtime or device fault; session state is undefined and `MUST` be reset or closed. |

HTTP control-plane errors return an appropriate HTTP status (`400`, `404`, `409`, `422`, `501`, `503`) with JSON body `{"error": {"code": <int>, "name": "OECP_ERR_...", "message": "..."}}`.

---

## 3. Level 0 — Discovery, Identity, and Exactness Contract

Level 0 is **mandatory** for all OECP-1 engines.

### 3.1 Capability Discovery (`GET /.well-known/oecp`)

An HTTP-capable engine `MUST` serve `GET /.well-known/oecp` (and `SHOULD` alias `GET /v1/oecp/capabilities` for deployments behind `/v1` reverse proxies). In-process C ABI engines expose the identical document via `oecp_get_capabilities_json()`.

Capabilities `MUST` describe the **currently loaded model(s) and active runtime configuration**, never a static compile-time wish list.

```json
{
  "oecp_version": "1.0",
  "engine": {
    "name": "llama.cpp",
    "version": "b5412",
    "build_id": "cuda-sm120-2026-12-17",
    "pid": 48210
  },
  "supported_levels": [0, 1, 2],
  "transports": {
    "http": {"base_url": "http://127.0.0.1:8080"},
    "uds_bin": {"path": "/run/user/1000/oecp-llama-48210.sock"},
    "shm_spsc": {"supported": true, "version": 1},
    "bulk_state": ["posix_shm", "cuda_ipc", "cxl_shm", "xkv1_tcp"]
  },
  "hardware": {
    "accelerator_kind": "cuda",
    "device_name": "NVIDIA RTX 5090",
    "arch_id": "sm_120",
    "memory_total_bytes": 34359738368,
    "memory_available_bytes": 21474836480,
    "unified_memory": false
  },
  "models": [
    {
      "model_id": "qwen3-14b-q4_k_m",
      "architecture": "qwen3",
      "n_layers": 40,
      "hidden_size": 5120,
      "n_head": 40,
      "n_head_kv": 8,
      "head_dim_k": 128,
      "head_dim_v": 128,
      "max_context": 32768,
      "weight_quant": "Q4_K_M",
      "parallelism": {
        "tp_size": 2,
        "vendors": ["nvidia"],
        "exactness_scope": "engine"
      },
      "tokenizer": {
        "vocab_size": 151936,
        "eos_token_ids": [151643, 151645],
        "vocab_fingerprint": "0x7c3b9f12a4e810d5",
        "probe_version": 1,
        "probe_token_ids": [1829, 4491, 90211, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
      },
      "state_topology": {
        "kind": "dense_kv",
        "kv_layers": [0, 1, 2, 3],
        "recurrent_layers": [],
        "mla_layers": [],
        "kv_dtype": "f16",
        "rope_style": "split_half",
        "rope_theta": 1000000.0,
        "dim_order": "hf",
        "hadamard_k": 0,
        "hadamard_v": 0
      },
      "exactness": {
        "reference_mode": true,
        "greedy_batched_exact_max_width": 4,
        "rollback_exact": true,
        "rollback_strategy": "native_truncate",
        "rollback_max_depth": -1,
        "kv_import_exact": true,
        "concurrency_exact": true,
        "calibration": "startup_self_test_passed"
      },
      "features": {
        "prefill": "supported",
        "verify_batch": "supported",
        "verify_sampled": "supported",
        "verify_prefix_early_stop": "supported",
        "commit_rewind": "supported",
        "checkpoint": "supported",
        "draft": "supported",
        "managed_round": "supported",
        "native_drafters": ["ngram", "draft_model", "dflash2", "mtp"],
        "step_metrics_tap": "supported",
        "state_export": "supported",
        "state_import": "supported",
        "prefix_hash_dedup": "supported",
        "layer_span": "absent",
        "sublayer_parts": [],
        "tap_layers": "absent",
        "carrier_layout": "none"
      }
    }
  ]
}
```

*(For brevity `kv_layers` above shows an abbreviated list; conforming engines `MUST` emit the complete layer index list or compact range `{"range": [0, 40]}`.)*

#### Optional per-model tensor parallelism

`models[i].parallelism` describes the active tensor-parallel (TP) group **inside
one engine**. Omission means unknown, not single-rank. If present, it `MUST` be
an object with all three fields:

| Field | Contract |
|---|---|
| `tp_size` | Positive JSON integer, excluding booleans. Number of ranks per replica, not replica count or visible device count. `1` explicitly means no TP. |
| `vendors` | Array of 1 to `tp_size` distinct, nonempty, trimmed vendor strings (case-insensitive uniqueness). List each participating hardware vendor once, not once per rank. |
| `exactness_scope` | `engine` limits existing `exactness` claims to reference mode on this active group. `unverified` means no group-level parity has been established. |

T0.1 `MUST` reject a malformed descriptor, including `null`. A coordinator
`MUST NOT` infer parity with a different group, a single-rank run or another
engine. Changing rank count, placement or reduction order requires fresh
calibration. This is discovery metadata only: it grants no verify width, state
transfer, layer cut or collective operation. Engines `MAY` mirror the same
object on the matching `/v1/models` entry for discovery clients.

### 3.2 Canonical Tokenizer Fingerprint (`vocab_fingerprint`)

Cross-engine drafting and KV handoff require identical token-ID spaces. Every L0 engine `MUST` compute `vocab_fingerprint` using the fixed OECP-1 probe string:

```text
OECP_VOCAB_PROBE_V1 = "oecp tokenizer probe 0123456789 Αθήνα 東京 🚀\n\t"
```

1. Tokenize `OECP_VOCAB_PROBE_V1` with `add_special_tokens = false` to produce `probe_token_ids` (`uint32[]`).
2. Compute `SHA-256` over the little-endian byte stream: `u32(vocab_size) || u32(len(eos)) || sorted_eos (u32[]) || u32(len(probe)) || probe_token_ids (u32[])`.
3. Encode the first 8 bytes as little-endian unsigned 64-bit hex (`0x...`).

Two engines `MUST NOT` pair for speculative decoding or KV handoff unless both `vocab_size` and `vocab_fingerprint` match identically.

### 3.3 Reference Determinism Mode

Every L0 engine `MUST` support a **reference mode** on its standard generation and OECP-1 execution surfaces:

- `temperature = 0` (greedy deterministic argmax with consistent tie-breaking: lowest token ID wins ties; reserved/out-of-vocab IDs masked identically to normal decode),
- `no_drafts = true` (disables all internal speculation: MTP, DFlash2, n-gram, draft models),
- `cold_cache = true` (bypasses any cross-request prefix cache),
- `return_token_ids = true` (returns raw `uint32` output token IDs directly without detokenize/re-tokenize round-tripping).

Reference mode is the ground truth against which all exactness claims (`drafted == plain`, `restored == cold`, `batched == solo`) are verified.

### 3.4 Standardized Telemetry (`GET /v1/oecp/stats`)

Every L0 engine `MUST` expose `GET /v1/oecp/stats` returning live counters:

```json
{
  "oecp_version": "1.0",
  "mode": "native",
  "spec_decode_active": true,
  "requests_total": 42,
  "prefill_tokens_total": 68400,
  "decode_tokens_total": 14210,
  "spec": {
    "rounds": 4100,
    "offered": 16400,
    "accepted": 10110,
    "verify_rows": 20500,
    "draft_us_total": 1480000,
    "verify_us_total": 11920000,
    "commit_us_total": 195000
  },
  "cache": {
    "prefix_hits": 27,
    "prefix_tokens_reused": 41200,
    "state_exports": 4,
    "state_imports": 0
  }
}
```

Engines `MUST` report `spec.offered = 0` and `spec_decode_active = false` whenever speculation is inactive. Proxying without running speculation `MUST NOT` report synthetic counters.

---

## 4. Level 1 — Token Execution, Batched Verify, and Transactional Rollback

Level 1 gives a Coordinator deterministic, low-latency control over token ingestion, batched verification, exact state rollback, external drafting, and single-RTT managed rounds.

### 4.1 Session Lifecycle

- **`session_open(model_id, max_ctx, vocab_fingerprint, flags) -> sid`**
  - Validates `vocab_fingerprint` (fails with `OECP_ERR_VOCAB_MISMATCH` on mismatch).
  - Allocates sequence state for up to `max_ctx` tokens.
  - Supports `FLAG_COLD` (no prefix cache reuse) and `FLAG_ENABLE_METRICS_TAP` (populate `OecpStepMetrics` on each step).
- **`session_reset(sid)`**
  - Clears all sequence KV, recurrent/GDN/SSM/conv states, checkpoints, and stateful sampler history back to `pos = 0` while keeping weights and buffers resident across requests.
- **`session_close(sid)`**
  - Releases all sequence memory and checkpoints.

### 4.2 Core Operations

#### 1. `prefill(sid, tokens[], pos0, flags) -> PrefillResult`

Evaluates prompt tokens `tokens[0..N-1]` starting at `pos0` (must equal current session `pos`). Advances session length to `pos0 + N`. Returns:

- `next_token` (`u32`): greedy argmax token following `tokens[N-1]`,
- `eog` (`bool`): whether `next_token` is an end-of-generation token,
- `prefill_us` (`u64`),
- optional `metrics` (`OecpStepMetrics`) and optional `topk` logprobs when requested.

#### 2. `verify_batch(sid, tokens[0..W-1], flags, topk_n) -> VerifyResult`

Evaluates `W >= 1` tokens `[anchor, draft_0, ..., draft_{W-2}]` causally at positions `[pos, pos + W)`. Advances tentative session length to `pos + M`, where `M <= W` is the number of rows actually evaluated.

- **Exactness Enforcement:** If `W > greedy_batched_exact_max_width` and `FLAG_ALLOW_INEXACT_VERIFY` is NOT set, the engine `MUST` either:
  1. chunk internally at width `<= greedy_batched_exact_max_width` (recommended), OR
  2. return `OECP_ERR_EXACTNESS_LIMIT`.
- **Reserved-ID Mask Parity:** Greedy argmax in `verify_batch` `MUST` apply the exact same reserved-token / suppression mask as single-token decode.
- **Flags:**
  - `FLAG_VERIFY_PREFIX` (optional): for serial (`W=1`) or chunked execution, the engine `MAY` stop immediately after the chunk containing the first position `i` where `argmax[i] != tokens[i+1]`. Returned `rows_evaluated = M` reflects actual KV advancement.
  - `FLAG_VERIFY_SAMPLED` (optional): for lossless non-greedy speculative decoding (Leviathan/Chen rejection sampling), returns `f64` target logprobs for each candidate token and top-k / residual sampling distribution (compatible with SF1 committed distributions).
  - `FLAG_WANT_PIECES` (optional): inline raw UTF-8 vocabulary bytes alongside token IDs (up to 64 bytes/token) to avoid detokenizer round trips.
- **Returns:**
  - `argmax_ids[0..M-1]` (`u32[]`): target greedy token following each evaluated row `0..M-1`,
  - `eog_ordinal` (`u16`): 1-based index of the first EOG token in `argmax_ids`, or `0` if none,
  - `verify_us` (`u64`),
  - optional `metrics[0..M-1]` (`OecpStepMetrics`),
  - optional `sampled_logprobs_f64[]` / `topk[]` when `FLAG_VERIFY_SAMPLED` or `topk_n > 0`.

#### 3. `commit_rewind(sid, keep_pos)` and Checkpoints

Atomically rewinds the session's logical position from `pos` back to `keep_pos <= pos`.

- **Atomicity Invariant:** After `commit_rewind(sid, keep_pos)` returns `OECP_OK`, **every stateful component** of the session—dense/sliding KV caches, GDN conv/delta matrices, SSM/Mamba hidden states, MLA caches, and any stateful logit processors (such as thinking-budget trackers)—`MUST` match the exact state at `keep_pos`.
- **No Silent Under-Trim:** If the engine cannot restore `keep_pos` exactly (for example, a hybrid model with `rollback_strategy = "window_only"` asked to rewind past the last uncommitted window, or a `ring_snapshot` model asked to rewind deeper than `rollback_max_depth`, or a `checkpoint_replay` model asked to rewind past imported non-replayable KV), the engine `MUST` return `OECP_ERR_ROLLBACK_RANGE` without mutating state.
- **Explicit Checkpoints (optional `features.checkpoint`):**
  - `checkpoint_create(sid) -> ckpt_id`: captures an explicit lightweight snapshot at current `pos` (for hybrid GDN/SSM engines, refcounted or materialized per-layer recurrent state).
  - `checkpoint_restore(sid, ckpt_id)`: restores session to the exact `pos` and state of `ckpt_id`.
  - `checkpoint_drop(sid, ckpt_id)`: frees snapshot memory.

> **Rollback Strategy Declaration (`exactness.rollback_strategy`):**
> - `native_truncate`: O(1) arbitrary position truncation (dense/sliding attention KV).
> - `ring_snapshot`: O(1) rollback up to `rollback_max_depth` positions via per-step recurrent snapshots.
> - `checkpoint_replay`: single pre-verify snapshot + exact replay of retained prefix tokens.
> - `window_only`: rollback supported only within the immediately preceding uncommitted verify window.

#### 4. `draft(sid, anchor, k, flags, prior?) -> DraftResult` *(optional, for drafter engines)*

Ingests `anchor` (and optional `prior` when `FLAG_DRAFT_PAIR` is set, eliminating an extra ingest RTT after full acceptance), runs up to `k` autoregressive draft steps inside the drafter, and returns:

- `draft_ids[0..m-1]` (`u32[]`, `1 <= m <= k`; `m < k` allowed when `FLAG_DRAFT_ADAPTIVE` is set),
- optional `selected_logprobs_f64[0..m-1]` and renormalized `topk` tables when `FLAG_DRAFT_SAMPLED` is set (required for lossless non-greedy verification),
- `draft_us` (`u64`).

After `draft`, the drafter's session holds `anchor` plus `draft_ids[0..m-2]`. For `j < m` accepted tokens, the Coordinator realigns the drafter with `commit_rewind(sid, pos - (m - 1 - j))`.

#### 5. `managed_round(sid, anchor, max_k, flags) -> ManagedRoundResult` *(optional, for in-process drafters)*

Executes one complete speculative round inside the target engine using its native in-process drafter (MTP/NextN head, DFlash2 with hidden-state taps, n-gram/PLD lookup, or LoRA self-speculation) under Coordinator control:

1. If `max_k == 0` or `FLAG_DISABLE_SPEC` is set, the engine executes a single plain decode step on `anchor` (`offered = 0, accepted = 0, verify_rows = 1`).
2. Otherwise, the engine proposes `0 <= offered <= max_k` tokens (clamped to `greedy_batched_exact_max_width - 1` when lossless batched verify applies), verifies `[anchor, proposals...]`, and rolls back rejected suffix rows internally.
3. Returns:
   - `emitted_tokens[0..accepted]` (`u32[]`, length `accepted + 1`: accepted proposals followed by the target's own next/bonus token),
   - `eog_ordinal` (`u16`),
   - `offered` (`u32`), `accepted` (`u32`), `verify_rows` (`u32`),
   - `draft_us` (`u64`), `verify_us` (`u64`), `commit_us` (`u64`),
   - optional `metrics` (`OecpStepMetrics`).

**Hard Protocol Invariants (enforced by Coordinator):**
- `offered <= max_k`
- `accepted <= offered`
- `len(emitted_tokens) == accepted + 1`

Any reply violating these invariants `MUST` be rejected with `OECP_ERR_INTERNAL`.

### 4.3 Zero-Allocation Telemetry Tap (`OecpStepMetrics`)

Every `verify_batch` and `managed_round` call `MAY` return a fixed 32-byte telemetry struct enabling external microsecond controllers (such as Neural Reflex or Neural Conductor) to monitor uncertainty, coherence drift, and latency jitter without transferring `[V]` logit vectors:

```c
typedef struct oecp_step_metrics {
    float    logit_margin;    /* top1_logit - top2_logit at emitted position; NaN if unavailable */
    float    top1_prob;       /* softmax probability of top-1 token [0,1]; NaN if unavailable */
    float    entropy_nats;    /* top-k or full distribution entropy in nats; NaN if unavailable */
    uint32_t reserved_flags;  /* bit0=margin_valid, bit1=prob_valid, bit2=entropy_valid */
    uint64_t kv_bytes_used;   /* live session KV + recurrent state bytes */
    uint32_t decode_us;       /* step compute latency in microseconds */
    uint32_t padding;         /* zero */
} oecp_step_metrics_t;        /* 32 bytes exact */
```

---

## 5. Level 2 — Canonical KV and Hybrid Recurrent State Transfer

Level 2 enables lossless cross-engine prefill/decode disaggregation, shared RAM/SSD prefix caches, and heterogeneous cluster state mobility.

### 5.1 Canonical State Descriptor (`OecpStateDescriptor`)

Before transferring any tensor bytes, the sender emits a self-describing JSON descriptor (`state_describe(sid)`):

```json
{
  "oecp_state_version": 1,
  "model_id": "qwen3.5-27b",
  "vocab_fingerprint": "0x7c3b9f12a4e810d5",
  "pos0": 0,
  "n_tokens": 4096,
  "next_token": 6307,
  "prefix_hash": "sha256:9a4f...",
  "tail_offset_tokens": 3072,
  "rope": {
    "style": "split_half",
    "theta": 1000000.0,
    "scaling_factor": 1.0,
    "k_is_post_rope": true
  },
  "default_kv_format": {
    "encoding": "f16",
    "dim_order": "hf",
    "hadamard_block": 0,
    "group_size": 0,
    "bits": 0,
    "scale_dtype": "",
    "rounding_mode": "ieee"
  },
  "layers": [
    {
      "layer": 0,
      "kind": "recurrent_gdn",
      "head_order": "hf",
      "states": [
        {"name": "conv",  "shape": [3, 8192],      "encoding": "f32"},
        {"name": "delta", "shape": [32, 128, 128], "encoding": "f32"}
      ]
    },
    {
      "layer": 3,
      "kind": "kv_attn",
      "n_head_kv": 8,
      "head_dim_k": 128,
      "head_dim_v": 128,
      "k_format": null,
      "v_format": null
    }
  ]
}
```

#### Layer Kinds Supported in OECP-1

1. **`kv_attn`:** Standard or grouped-query attention. Canonical logical shape is `[H_kv, T, D]` (heads first, token positions `[tail_offset_tokens, n_tokens)` second, head dimension last). `k_format` / `v_format` override `default_kv_format` per layer for mixed-precision KV caches without uniform upcasting.
2. **`mla_latent`:** Multi-Head Latent Attention (DeepSeek-V3/V4, hybrid MLA engines). Carries compressed latent tensor `kv_cmpr [T, D_c]` and decoupled RoPE key `k_pe [T, D_rope]` with explicit per-tensor encodings (`f32`, `f16`, `bf16`, `q8_0`, `f8e4m3_sat448`).
3. **`recurrent_gdn` / `ssm_mamba` / `short_conv`:** Fixed-size per-layer recurrent state whose size does not grow with `n_tokens` (`conv [kernel-1, C]`, `delta [H_v, D_v, D_k]`, `ssm [H, D_state, D_head]`, optional auxiliary rolling windows). `head_order` explicitly distinguishes `hf` vs `tiled_by_k` (such as `llama.cpp` GDN head tiling) so translation is lossless.

#### Canonical Encodings & Honest Quantization Rule

| Encoding | Layout & Semantics |
|---|---|
| `f32`, `f16`, `bf16` | IEEE little-endian (or upper 16 bits of f32 for `bf16`), contiguous `[H_kv, T, D]`. |
| `f8e4m3_sat448` | `H_kv` float32 scales (per-tensor or per-head) followed by E4M3FN codes saturated at `±448` (matching CUDA/vLLM `__NV_SATFINITE`). |
| `q8_0` | GGML `block_q8_0` (`f16 d`, `i8 qs[32]`) over `[H_kv, T, D/32]`. |
| `mlx_affine` | Packed `wq u32 [H_kv, T, D*bits/32]` + `scales` + `biases` (`group_size`, `bits`, `scale_dtype`, `rounding_mode`: `two_step_round` vs `fma`). |
| `rht_int8` / `rht_int16` | Row-wise randomized Hadamard integer codec for recurrent GDN states with versioned sign seed (`seed`, power-of-two width). |

**Honest Quantization Rule:**
- Blockwise quantized tensors (`q8_0`, `mlx_affine`) retain their source `dim_order` (`hf` vs `ggml_llama_permuted`) and `hadamard_block` (`0`, `64`, `128`) on the wire so lossless pass-through avoids double-quantization.
- If an engine uses an internal quantization format or rounding kernel (e.g., proprietary TurboQuant or hardware-specific FMA) not representable bit-for-bit in the table above, it `MUST` either dequantize to `f16`/`bf16`/`f32` on export or refuse with `OECP_ERR_STATE_FORMAT`—never mislabel.

### 5.2 Two-Segment Prefix Deduplication

If the sender supplies `prefix_hash` and `tail_offset_tokens > 0`:
- On a **receiver prefix-cache hit** (matching `(model_id, vocab_fingerprint, prefix_hash, rope, layer_formats)`), chunks `MUST` tile `[tail_offset_tokens, n_tokens)` exactly; recurrent `STATE` frames still carry the final state at `n_tokens`.
- On a **miss**, the receiver requests full coverage `[0, n_tokens)`.
- Only a fully validated, CRC-clean stream publishes an entry into the receiver's prefix cache.

### 5.3 Operations & Transport Bindings

- **`state_describe(sid, layer_range?) -> OecpStateDescriptor`**
- **`state_export(sid, layer_range, token_range, target_binding) -> ExportResult`**
  - Engines `SHOULD` support pipelined layer-by-layer streaming as prefill finishes each layer, overlapping compute and transfer.
- **`state_import(sid, descriptor, source_binding) -> ImportResult`**
  - Receiver `MUST` validate descriptor compatibility, frame sequence numbers, CRC-32 checksums, and exact `[tail_offset, n_tokens)` coverage **before** committing state into `sid`.
  - Sets `sid` position to `pos0 + n_tokens`; the Coordinator feeds `descriptor.next_token` at `pos0 + n_tokens` without recomputing the last prompt token.

#### Bulk State Bindings

1. **Zero-Copy Local Handle (`OecpTensorHandle`):** DLPack-aligned descriptor carrying `(memory_kind, handle_bytes, byte_offset, byte_len, dtype, ndim, shape[], strides[], sync_fence)` where `memory_kind` is one of `posix_shm`, `linux_memfd`, `linux_dmabuf`, `macos_iosurface`, `cuda_ipc`, `hip_ipc`, or `cxl_shm`. Eliminates host copies when two engines share a machine, unified memory, or a fabric-attached memory pool.
2. **Non-Coherent Shared-Memory Fabric (`cxl_shm` — CXL / TB5 RDMA):** Shared-memory window mapped across distinct hosts over Compute Express Link (CXL) memory pools or Thunderbolt 5 (TB5) RDMA transports that do not guarantee hardware cache coherence across nodes. Inspired by **TraCT** ([arXiv:2612.13607](https://arxiv.org/abs/2612.13607), which demonstrated 2.6x lower average TTFT, 3.0x lower P99 TTFT, and 1.9x higher goodput than LMCache on shared KV pools), any `cxl_shm` implementation `MUST` satisfy three safety invariants:
   - **Pointer-free offset directory:** All directory headers, prefix-hash index buckets, and tensor chunk locators inside the shared window `MUST` store base-relative 64-bit byte offsets (`uint64_t`) rather than host virtual addresses, so peers with independent virtual address spaces map and traverse the pool safely.
   - **Two-tiered inter-node lock:** Synchronization separates a fast node-local lock (for intra-host readers/writers) from a coarse fabric-level lease/lock (for cross-node metadata mutation and slot reclamation), keeping cross-interconnect atomic traffic off the hot read path.
   - **Software visibility barrier:** Because hardware cache coherence is not assumed across nodes, writers `MUST` flush/write back dirty cache lines (`clwb` / `dc cvac` + fabric commit fence) for both tensor payload and directory metadata before releasing the publish epoch, and readers `MUST` invalidate stale local cache lines before reading newly published offsets or chunks.
3. **Framed Stream (`XKV1`-Compatible over TCP / UDS / RoCEv2 RDMA):** 24-byte little-endian frame header (`magic "XKV1"`, `type`, `flags`, `seq`, `crc32`, `payload_len`) carrying `DESCRIPTOR`, optional `TOKENS`, interleaved `CHUNK` (16-byte layer/tensor/range header + bytes) and `STATE` (8-byte layer/kind header + bytes), terminated by empty `END`. Fully backward-compatible with `xkv-bridge` (`xkv-bridge/SPEC.md`).

---

## 6. Level 3 — Composable Component and Feature-Tap Hooks *(Optional)*

Level 3 is **strictly optional** and granularly advertised. Engines that compile monolithic graphs (e.g., CUDA-graph or bare-metal assembly runtimes) can achieve full L0 + L1 + L2 compliance without implementing any Level 3 hook.

### 6.1 Granular Component Capabilities

An engine advertises each Level 3 hook independently in `features`:

| Hook | Input → Output | Purpose |
|---|---|---|
| `layer_span` (`[lo, hi)`) | `hidden` (or `tokens` if `lo==0`) → `hidden` (or `logits`/`argmax` if `hi==n_layers`) | Contiguous multi-engine or multi-device pipeline splitting. |
| `sublayer_parts` | `embed`, `attn_mixer`, `mlp`, `shared_expert`, `routed_experts`, `norm_tail`, `lm_head`, `sampler` | Sub-layer heterogeneous routing (e.g., GPU attention + CPU/NPU FFN or split MoE experts). |
| `tap_layers` (`int[]`) | Captured post-layer activations written to caller/shared buffer during `prefill` / `verify_batch` | Decoupled DFlash2, EAGLE, MTP, or ANE drafters consuming target hidden states without engine forks. |
| `prefill_projection_offload` | Callback / handle lending linear projections during prefill | Heterogeneous prefill offload (e.g., ANE/NPU linear projections assisting GPU attention). |
| `expert_prefetch_hint` | `[n_layers, top_n]` hot expert ID table | OS/runtime residency hints (`madvise(MADV_WILLNEED)` or VRAM `ExpertCache` pinning) for MoE engines. |
| `positioned_sampler` | Callback `(logits_row, row_id, abs_pos) -> token_id` with `snapshot_state()` / `restore_state()` | Preserves stateful logit processors (thinking budgets, repetition trackers) across verified speculative batches. |

### 6.2 Explicit Carrier Layouts

Because inference engines represent residual streams differently to preserve fused `add + RMSNorm` bit-exactness, every Level 3 stage `MUST` declare its `carrier_layout` and reject mismatches with `OECP_ERR_CARRIER_MISMATCH`:

| `carrier_layout` | Tensor Shape | Semantics |
|---|---|---|
| `residual_flat` | `[1, S, D]` | Materialized post-residual hidden tensor `h` (e.g., `llama.cpp`, `omarchy-mlx`, `mlx-serve`, `TensorFold`). |
| `residual_split_pair` | `[1, S, D]`, `[2, S, D]`, or `[3, S, D]` | `shape[0]=1`: fresh stream; `shape[0]=2`: `[value; residual]` pending fused add+norm; `shape[0]=3`: `[value; 0; 0]` written residual (exact vLLM/SGLang parity). |
| `hyper_connection` | `[1, S, hc*D + D + hc]` | Multi-stream gated residual carrier `[R | bo | inj]` (exact Qwen4-exp / Strata parity). |
| `concat_attn_carrier` | `[1, S, D_attn + D]` | Attention output concatenated with residual carrier when `D_attn != D`. |

---

## 7. Transport Bindings

### 7.1 Local C99 ABI (`oecp.h`)

All structs passed by pointer open with `uint32_t size` (set to `sizeof(...)`) and grow only at the end, ensuring forward/backward ABI stability without recompiling peers. Slices cross as `(ptr, len)` (UTF-8, never NUL-dependent). Memory is freed by its allocator.

```c
#ifndef OECP_H
#define OECP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OECP_ABI_VERSION 1u

typedef enum oecp_status {
    OECP_OK                   = 0,
    OECP_ERR_UNSUPPORTED      = 1,
    OECP_ERR_INVALID_ARG      = 2,
    OECP_ERR_VOCAB_MISMATCH   = 3,
    OECP_ERR_EXACTNESS_LIMIT  = 4,
    OECP_ERR_ROLLBACK_RANGE   = 5,
    OECP_ERR_STATE_FORMAT     = 6,
    OECP_ERR_INTEGRITY        = 7,
    OECP_ERR_CARRIER_MISMATCH = 8,
    OECP_ERR_CAPACITY         = 9,
    OECP_ERR_BUSY             = 10,
    OECP_ERR_INTERNAL         = 11
} oecp_status_t;

typedef struct oecp_engine  oecp_engine_t;
typedef struct oecp_session oecp_session_t;

typedef struct oecp_str {
    const char *ptr;
    size_t      len;
} oecp_str_t;

typedef struct oecp_step_metrics {
    float    logit_margin;
    float    top1_prob;
    float    entropy_nats;
    uint32_t valid_flags;    /* bit0=margin, bit1=prob, bit2=entropy */
    uint64_t kv_bytes_used;
    uint32_t decode_us;
    uint32_t reserved;
} oecp_step_metrics_t;

typedef struct oecp_verify_req {
    uint32_t        size;
    const uint32_t *tokens;
    uint32_t        n_tokens;
    uint32_t        flags;   /* bit0=PREFIX, bit1=SAMPLED, bit2=ALLOW_INEXACT, bit3=WANT_METRICS */
    uint8_t         topk_n;
} oecp_verify_req_t;

typedef struct oecp_verify_resp {
    uint32_t             size;
    uint32_t            *argmax_ids;      /* caller buffer, cap >= n_tokens */
    uint32_t             rows_evaluated;  /* M <= n_tokens */
    uint16_t             eog_ordinal;     /* 1-based, 0 = none */
    uint16_t             reserved;
    uint64_t             verify_us;
    oecp_step_metrics_t *metrics;         /* optional caller buffer, cap >= n_tokens */
} oecp_verify_resp_t;

typedef struct oecp_managed_req {
    uint32_t size;
    uint32_t anchor_token;
    uint32_t max_k;
    uint32_t flags;          /* bit0=DISABLE_SPEC, bit1=DRAFT_PENALTY, bit2=WANT_METRICS */
} oecp_managed_req_t;

typedef struct oecp_managed_resp {
    uint32_t            size;
    uint32_t           *emitted_tokens;   /* caller buffer, cap >= max_k + 1 */
    uint32_t            n_emitted;        /* MUST equal accepted + 1 */
    uint32_t            offered;          /* MUST be <= max_k */
    uint32_t            accepted;         /* MUST be <= offered */
    uint32_t            verify_rows;
    uint16_t            eog_ordinal;
    uint16_t            reserved;
    uint64_t            draft_us;
    uint64_t            verify_us;
    uint64_t            commit_us;
    oecp_step_metrics_t metrics;
} oecp_managed_resp_t;

/* L0 */
oecp_status_t oecp_get_capabilities_json(const oecp_engine_t *eng, char *buf, size_t cap, size_t *out_len);

/* L1 */
oecp_status_t oecp_session_open(oecp_engine_t *eng, oecp_str_t model_id, uint32_t max_ctx,
                                uint64_t vocab_fp, uint32_t flags, oecp_session_t **out_sid);
oecp_status_t oecp_session_reset(oecp_session_t *sid);
void          oecp_session_close(oecp_session_t *sid);
oecp_status_t oecp_prefill(oecp_session_t *sid, const uint32_t *tokens, uint32_t n_tokens,
                           uint32_t pos0, uint32_t flags, uint32_t *out_next_token,
                           oecp_step_metrics_t *out_metrics);
oecp_status_t oecp_verify_batch(oecp_session_t *sid, const oecp_verify_req_t *req,
                                oecp_verify_resp_t *resp);
oecp_status_t oecp_commit_rewind(oecp_session_t *sid, uint32_t keep_pos);
oecp_status_t oecp_managed_round(oecp_session_t *sid, const oecp_managed_req_t *req,
                                 oecp_managed_resp_t *resp);

#ifdef __cplusplus
}
#endif
#endif /* OECP_H */
```

### 7.2 Local Binary Data Plane (UDS Binary Framing & SPSC Shared Memory)

For cross-process local composition without HTTP/JSON serialization overhead, OECP-1 defines two local binary transports:

1. **Unix Domain Socket (`uds_bin`) — Simplest Cross-Process Path (<50 µs RTT):**
   - Length-prefixed little-endian 24-byte frame header:
     `magic "OECP" (u32) | version=1 (u16) | opcode (u16) | req_id (u64) | status_or_flags (u32) | payload_len (u32)`.
   - Maximum control/token-step frame payload: `64 KiB` (larger payloads rejected with `OECP_ERR_CAPACITY`).
   - Supports `SCM_RIGHTS` file-descriptor passing for `memfd` / `dma-buf` zero-copy Level 2/3 buffers!
2. **SPSC Shared-Memory Mailbox (`shm_spsc`) — Ultra-Low-Latency Path (<5 µs RTT):**
   - Direct evolution of NeuralSplice's proven `LSP1` layout (`layer-splice/ABI.md`):
     - Cache-line-isolated `write_seq` (offset 64) and `read_seq` (offset 128) atomic `u32` doorbells.
     - Mandatory C11 `__ATOMIC_RELEASE` stores and `__ATOMIC_ACQUIRE` loads (essential on ARM64 to prevent torn payload reads).
     - Bounded userspace spin (recommended `20 µs`) followed by OS wait (`FUTEX_WAIT` without `FUTEX_PRIVATE_FLAG` on Linux; `__ulock_wait(UL_COMPARE_AND_WAIT_SHARED)` on macOS).
     - Payload starts at page offset `4096`, carrying either compact binary L1 opcodes or contiguous Level 3 activation tensors (`[B, S, D]`).
   - Existing `LSP1` workers map cleanly onto the `shm_spsc` profile with zero added latency.

---

## 8. Security and Safety Invariants

1. **Local-first default:** Binary UDS sockets (`0600` permissions) and shared-memory directories `MUST` be user-private by default. HTTP OECP endpoints `SHOULD` bind `127.0.0.1` unless explicitly configured for a trusted cluster fabric.
2. **Hard bounds before allocation:** Every frame parser `MUST` validate `magic`, `version`, `payload_len <= max_allowed`, and integrity digests before allocating buffers or mutating session state.
3. **No cross-request state leakage:** A session reset (`session_reset`) or worker crash `MUST` never leak prior prompt KV or recurrent state into a subsequent request; Coordinators `MUST` unlink stale SHM files before session creation.
4. **No silent approximation:** Every deviation from exactness (narrower KV precision, uncalibrated batched verify, unsupported carrier layout) `MUST` either be explicitly opted into by the Coordinator or fail closed with a named `OECP_ERR_*` code.
