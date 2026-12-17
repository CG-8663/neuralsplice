# OECP-1 Maintainer Adoption Guide & Conformance Suite

[Standard overview](README.md) · [Normative Specification](SPEC.md) · [Engine Compatibility Map](ENGINE-COMPATIBILITY.md)

This guide shows an inference engine maintainer how to ship OECP-1 directly in `main` in small, independently useful PRs—starting with **Level 0 in under 150 lines of code**—and how to prove full compliance and lossless parity with one CI command (`oecp-verify`).

---

## 1. Incremental PR roadmap for upstream `main`

Do not try to implement Levels 0–3 in a single mega-PR. Each level is a small, clean, zero-regression PR that stands on its own:

1. **PR 1 — Level 0 (~80–150 LOC):** Add `GET /.well-known/oecp`, `GET /v1/oecp/stats`, `vocab_fingerprint`, and reference determinism flags (`no_drafts`, `cold_cache`, `return_token_ids`). Immediately unlocks zero-config discovery, accurate topology planning, and standardized CI health checks.
2. **PR 2 — Level 1 (~180–350 LOC):** Add a local `uds_bin` (or `shm_spsc` / `oecp.h`) session handler exposing `prefill`, `verify_batch`, `commit_rewind`, and—if the engine has an in-process drafter—`managed_round`. Immediately unlocks lossless cross-engine speculative decoding and external microsecond steering (Neural Reflex / Neural Conductor) with zero standalone serving overhead.
3. **PR 3 — Level 2 (~150–350 LOC):** Expose `state_describe`, `state_export`, and `state_import` using `OecpStateDescriptor` + local zero-copy handles or `XKV1` streaming. Immediately unlocks heterogeneous prefill/decode disaggregation and shared prefix caches.
4. **PR 4 — Level 3 (optional, ~150–450 LOC):** Only if your engine naturally supports layer spans, hidden-state feature taps (DFlash2/EAGLE/MTP), or projection/expert offload hooks.

---

## 2. Ship Level 0 in an afternoon (<150 LOC)

### 2.1 Minimal Python / FastAPI sketch (`oMLX`, `vLLM`, `SGLang`, `omarchy-mlx`)

```python
import hashlib
import struct
from fastapi import APIRouter

OECP_VOCAB_PROBE_V1 = "oecp tokenizer probe 0123456789 Αθήνα 東京 🚀\n\t"

def compute_vocab_fingerprint(vocab_size: int, eos_ids: list[int], tokenizer) -> tuple[str, list[int]]:
    probe_ids = [int(t) for t in tokenizer.encode(OECP_VOCAB_PROBE_V1, add_special_tokens=False)]
    eos_sorted = sorted(int(e) for e in eos_ids)
    buf = bytearray()
    buf += struct.pack("<II", vocab_size, len(eos_sorted))
    buf += struct.pack(f"<{len(eos_sorted)}I", *eos_sorted)
    buf += struct.pack("<I", len(probe_ids))
    buf += struct.pack(f"<{len(probe_ids)}I", *probe_ids)
    digest_u64 = int.from_bytes(hashlib.sha256(buf).digest()[:8], "little")
    return f"0x{digest_u64:016x}", probe_ids

def make_oecp_router(engine_state) -> APIRouter:
    router = APIRouter()

    @router.get("/.well-known/oecp")
    @router.get("/v1/oecp/capabilities")
    def oecp_capabilities():
        return {
            "oecp_version": "1.0",
            "engine": engine_state.engine_identity(),
            "supported_levels": engine_state.oecp_levels(),  # e.g. [0] or [0, 1]
            "transports": engine_state.oecp_transports(),
            "hardware": engine_state.hardware_summary(),
            "models": [m.oecp_model_descriptor() for m in engine_state.loaded_models()],
        }

    @router.get("/v1/oecp/stats")
    def oecp_stats():
        return engine_state.oecp_stats_snapshot()

    return router
```

### 2.2 Minimal C / C++ / Zig sketch (`llama.cpp`, `PrismML`, `Strata`, `TensorFold`, `mlx-serve`, `ROCm/plasm`)

1. Vendor the single dependency-free header `oecp.h` (`SPEC.md` §7.1).
2. At model load, compute `vocab_fingerprint` once with `OECP_VOCAB_PROBE_V1`.
3. If your engine supports batched verification, run a 1-prompt startup self-calibration comparing `W=2, 4, 8` against `W=1` serial decode; record the largest exact `W` in `exactness.greedy_batched_exact_max_width` (if untested or divergent, honestly emit `1`).
4. Register `GET /.well-known/oecp` and `GET /v1/oecp/stats` alongside your existing `/health` and `/props` routes.

---

## 3. Ship Level 1 cleanly (~180–350 LOC)

### 3.1 Choose the right L1 entry mode for your engine

| Your engine's architecture | Recommended L1 operations to implement first |
|---|---|
| **Has an in-process drafter** (MTP/NextN, DFlash/DFlash2, n-gram, LoRA self-spec: `llama.cpp`, `Strata`, `TensorFold`, `mlx-serve`, `oMLX`, `ROCm/plasm`, `MTPLX`) | `session_*` + `prefill` + **`managed_round`** + `commit_rewind` (1 RTT per round; zero foreign-cache trimming). |
| **Target verifier for external drafters** (`llama.cpp`, `TensorFold`, `vLLM`, `SGLang`, `mlx-serve`, `omarchy-mlx`) | `session_*` + `prefill` + **`verify_batch`** + **`commit_rewind`** (optional `checkpoint_*` for hybrid GDN/SSM). |
| **Dedicated drafter engine** (small GPU, CPU, ANE/NPU: `omarchy-ane`, small `llama.cpp`/`mlx`) | `session_*` + `prefill` + **`draft`** + **`commit_rewind`**. |

### 3.2 Five pitfalls already solved for you (do not re-hit them)

Every item below came from real production bugs across the 10 engines we audited:

1. **Always apply the reserved-token / suppression mask in `verify_batch`.** A raw `argmax(logits)` over padded vocabulary rows can commit special or out-of-vocab IDs that the normal sampler masks out.
2. **Never silently under-trim hybrid recurrent state.** On GDN/SSM/conv models (Qwen3.5/3.8/4, LFM2, DeepSeek-V4), calling dense KV `trim()` without restoring conv + recurrent matrices leaves state corrupted. Use `checkpoint_replay` (snapshot before verify + replay accepted prefix), a verified `ring_snapshot`, or return `OECP_ERR_ROLLBACK_RANGE` explicitly.
3. **Checkpoint stateful logit processors too.** Processors such as thinking-budget counters or repetition trackers must snapshot before a verify batch and rewind on rejection (`snapshot_state()` / `restore_state()`), or fall back explicitly to `max_k = 0`.
4. **Enforce release/acquire memory ordering on SHM doorbells.** On ARM64 (Apple Silicon, Grace/GB10), plain stores/loads on `write_seq`/`read_seq` tear under userspace spin loops. Always use C11 `__ATOMIC_RELEASE` / `__ATOMIC_ACQUIRE`, and spin bounded (20 µs) before `futex` / `__ulock_wait`.
5. **Calibrate batched verify per backend and quantization.** Batched CUDA MMVQ, FlashAttention, Vulkan, and ternary `PTQ1_0` kernels can change floating-point reduction order vs single-row decode. Run startup self-calibration and report `greedy_batched_exact_max_width` truthfully; never let uncalibrated batched verify silently flip greedy tokens.

---

## 4. The `oecp-verify` Conformance & Lossless Parity Suite

Any engine can prove OECP-1 compliance and lossless parity in CI with one command:

```sh
oecp-verify \
  --endpoint http://127.0.0.1:8080 \
  --model qwen3-14b-q4_k_m \
  --level L1 \
  --prompts standard-panel-v1 \
  --steps 128 \
  --receipt out/oecp-conformance-v1.json
```

For cross-engine Level 2 parity (for example, prefill on Engine A, decode on Engine B):

```sh
oecp-verify \
  --endpoint http://127.0.0.1:8080 \
  --peer-endpoint http://127.0.0.1:8085 \
  --model qwen3.5-27b \
  --level L2 \
  --steps 128 \
  --receipt out/oecp-l2-cross-engine.json
```

### 4.1 Normative test matrix

| Suite | Test ID | What it checks | Pass Criterion |
|---|---|---|---|
| **L0** | `T0.1` | Schema & live metadata | `/.well-known/oecp` and `/v1/oecp/stats` match JSON schema; all layer indices covered; no placeholder counts. |
| **L0** | `T0.2` | Tokenizer fingerprint | `vocab_fingerprint` matches independent recomputation of `OECP_VOCAB_PROBE_V1`. |
| **L0** | `T0.3` | Reference determinism | Two consecutive `cold_cache=true, no_drafts=true, temperature=0` runs over non-degenerate prose/code prompts produce **100% identical raw token IDs** (full 128-token sequence). |
| **L0** | `T0.4` | Fail-closed refusal | Calling every unadvertised feature returns `OECP_ERR_UNSUPPORTED` (zero silent degradation). |
| **L1** | `T1.1` | Batched-vs-serial verify calibration | For every width $W \in \{1, 2, 4, \dots, W_{\max}\}$ up to advertised `greedy_batched_exact_max_width`, `verify_batch` argmax IDs match `W=1` serial decode **100%** across the prompt panel. Requesting $W_{\max}+1$ without `ALLOW_INEXACT` either chunks cleanly or returns `OECP_ERR_EXACTNESS_LIMIT`. |
| **L1** | `T1.2` | Transactional rollback (dense + hybrid) | Prefill prefix $P$, evaluate speculative suffix $A$, `commit_rewind(|P|)`, evaluate distinct suffix $B$, decode 128 tokens → **100% token-ID match** against a cold session running $P + B$ directly. Out-of-range rewind returns `OECP_ERR_ROLLBACK_RANGE`. |
| **L1** | `T1.3` | Managed round invariants | Across full 128–256 token generations: `offered <= max_k`, `accepted <= offered`, `len(emitted) == accepted + 1`, `max_k=0` matches plain decode, and full-sequence raw token IDs match `T0.3` reference **100%**. |
| **L1** | `T1.4` | Sampled lossless distribution *(if `verify_sampled`)* | Verifies f64 committed draft logprob cross-check and Leviathan/Chen residual acceptance math on synthetic and live distributions. |
| **L1** | `T1.5` | Local binary RTT budget | Measures empty/1-token round-trip framing overhead (`< 15 µs` target on `shm_spsc`, `< 100 µs` target on `uds_bin`). |
| **L2** | `T2.1` | Self-roundtrip KV + recurrent state | Cold prefill → `state_export` → fresh session `state_import` → decode 128 tokens → **100% token-ID match** against uninterrupted cold session (covering both attention KV and hybrid GDN/SSM/MLA state). |
| **L2** | `T2.2` | Prefix-hash deduplication | Two-segment transfer (`prefix_hash` + `tail_offset_tokens > 0`) hits cache, transfers only the tail, and produces **100% identical token IDs**. |
| **L2** | `T2.3` | Corruption & format mismatch rejection | Mutated CRC-32, truncated stream, missing tile coverage, wrong `rope.style`, wrong `dim_order`, or mismatched `vocab_fingerprint` → rejected with `OECP_ERR_INTEGRITY` / `OECP_ERR_STATE_FORMAT` / `OECP_ERR_VOCAB_MISMATCH` before installing state. |
| **L2** | `T2.4` | Cross-engine parity *(2-peer mode)* | Prefill on Engine A → canonical translate/import on Engine B → verifies top-1 agreement and bounded logit/KL divergence (explicitly separating same-backend exactness from cross-backend bf16 tie-breaks). |
| **L3** | `T3.1` | Layer-span split parity | `0:K` + `K:N` split matches same-backend `0:N` monolith **100%** across two prompt orders. |
| **L3** | `T3.2` | Carrier mismatch refusal | Sending a mismatched carrier (`residual_split_pair` to a `residual_flat` stage) fails with `OECP_ERR_CARRIER_MISMATCH`. |
| **L3** | `T3.3` | Feature tap accuracy | Captured `tap_layers[]` activations match monolithic hidden states within `max_ulp <= 4` (fp32) or exact native bits. |

### 4.2 Conformance receipt (`oecp-conformance-v1.json`)

Every `oecp-verify` run emits a machine-readable receipt suitable for CI gating and release artifacts:

```json
{
  "schema": "oecp-conformance-v1",
  "oecp_version": "1.0",
  "engine": {"name": "mlx-serve", "version": "0.9.4", "build_id": "metal-arm64"},
  "model_id": "qwen3.5-27b-4bit",
  "vocab_fingerprint": "0x7c3b9f12a4e810d5",
  "certified_levels": [0, 1, 2],
  "exactness_verified": {
    "greedy_batched_exact_max_width": 4,
    "rollback_exact": true,
    "kv_import_exact": true,
    "managed_round_parity": "384/384",
    "managed_offered": 142,
    "managed_accepted": 109
  },
  "tests": {
    "T0.1": "pass", "T0.2": "pass", "T0.3": "pass", "T0.4": "pass",
    "T1.1": "pass", "T1.2": "pass", "T1.3": "pass", "T1.5": "pass",
    "T2.1": "pass", "T2.2": "pass", "T2.3": "pass"
  },
  "verdict": "PASS"
}
```

---

## 5. How NeuralSplice layers on any OECP-1 engine with zero patches

Once an engine ships OECP-1 in `main`, no custom adapter, patch file, or manual capability matrix row is required:

1. **Zero-config discovery (`L0`):** `splice discover` / `splice up` probes `GET /.well-known/oecp` on loopback and LAN endpoints, reads exact hardware, model geometry, `vocab_fingerprint`, `state_topology`, and `exactness` bounds directly from the engine, and verifies `oecp-verify` invariants automatically.
2. **Automatic managed decode & steering (`L1`):** NeuralSplice connects over the engine's declared `uds_bin` or `shm_spsc` transport:
   - If the engine advertises `managed_round`, Neural Reflex steers `max_k` in microseconds per step using `OecpStepMetrics` (`logit_margin`, `entropy_nats`, `verify_us`) while keeping the engine's native MTP/DFlash2/n-gram drafter in-process.
   - If a faster compatible drafter (matching `vocab_fingerprint`) is present on another accelerator or host, NeuralSplice pairs `draft` on the drafter with `verify_batch` + `commit_rewind` on the target—automatically honoring `greedy_batched_exact_max_width` and never falling back to silent approximation.
   - If standalone execution beats every composed route on the startup trial, NeuralSplice yields the port cleanly (zero-regret floor).
3. **Automatic prefill/decode disaggregation (`L2`):** When a second GPU or machine offers faster prefill than the decode host, NeuralSplice queries `state_describe` on both engines, checks lossless compatibility + link transfer cost via `xkv-bridge`, and streams `state_export` → `state_import` layer by layer with prefix-hash deduplication.
4. **Automatic component routing (`L3`):** Where engines advertise optional L3 hooks (`layer_span`, `tap_layers`, `prefill_projection_offload`, `expert_prefetch_hint`), NeuralSplice's planner composes them while enforcing `carrier_layout` compatibility at session open.
