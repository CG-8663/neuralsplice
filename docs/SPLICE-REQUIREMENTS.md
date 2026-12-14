# NeuralSplice Master Requirements & Architecture Document

**Status:** Active North Star Specification.
These are release requirements, not claims of current performance or support.

**Last Updated:** 2026-12-12

---

## 1. Mission & Non-Negotiable Product Invariants

Build a **genuine, press-worthy cross-engine, cross-hardware local AI inference breakthrough** that sits transparently on top of existing inference engines and unlocks speedups and model capacities no single engine can achieve alone.

1. **Universal Engine & Model Coverage:**
   - Sit above all major inference engines (`omarchy-mlx`, `mlx-lm`, `mlx-serve`, `oMLX`, `llama.cpp`, `ik_llama.cpp`, `Ollama`, `vLLM`, `SGLang`, `TensorFold`, `Strata`, `Phosphene`, `emmy`, `sushi`, `ALDRISE`/`Flux` roadmap) without requiring upstream engines to merge custom patches at whole-phase/speculative boundaries, and with clean drop-in patches where mid-layer cuts apply.
   - Support **every modern model family** (`Llama`, `Qwen2/3/3.5/4 MoE`, `DeepSeek V3/V4/MLA`, `GLM-4/5.3/5.3-Flash`, `Kimi K2.5/K3`, `MiniMax`, `Gemma`, `Mistral`, `Inkling-2`, `Seed-OSS`, `Step`) with automatic capability discovery and graceful fallback for exotic architectures.
2. **Hard Zero-Regret Floor:**
   - **NEVER slower than the fastest native standalone engine** (including native `llama-server --spec-type`) on any model or hardware.
   - Where cross-engine composition wins, compose automatically; where standalone wins, passthrough with zero measurable tax while preserving clean NeuralSplice observability and control.
3. **Zero-Flag Single-Command UX (`splice serve`):**
   - OpenAI-compatible HTTP/SSE server that auto-profiles local/LAN engines, weights, KV bridges, and hardware capabilities at startup and selects the winning execution plan with zero manual flags.

---

## 2. Core Composition Pillars

1. **`xkv-bridge` (Cross-Engine KV & Hybrid Recurrent-State Translation):**
   - Losslessly translate KV caches (`bf16`, `fp8 e4m3fn`, `Q8_0 <-> MLX affine-8`) and hybrid recurrent states (Gated Delta-Net conv + delta states) across heterogeneous engines (`llama.cpp` CUDA/GGML <-> `mlx-lm`/`omarchy-mlx` Metal/Vulkan <-> `vLLM`) with GPU Walsh-Hadamard un-rotation.
   - **Live routing requirement:** `composer` `Router.complete()` / `splice serve` MUST route live `xkv.service` + `prefill_node` endpoints end-to-end (no false executor-gap refusals).
   - See the [performance roadmap](ROADMAP.md) for unverified acceleration targets.
2. **`layer-splice` (`lsp1` Shared-Memory Tensor Bus + Multi-Arch Partial Graphs):**
   - Cross-OS C99 SPSC mailbox (`linux futex` + macOS `__ulock_wait`/`__ulock_wake`) passing arbitrary hidden states, KV slices, and control signals.
   - Multi-architecture partial-graph execution hooks + `MAP_SHARED` / unified-memory zero-copy weight sharing (`wshare`) where engines support mmap, never silently duplicating 27B+ weights.
3. **`spec-fabric` (Lossless Cross-Engine Speculative Decoding):**
   - Binary SF1 protocol with SHA-256 integrity, bounded replay watermark, formally verified rollback invariants (`formal/SpecFabricRollback.tla`), supporting both greedy and sampled verification, and delivering **verified real-hardware wins over native standalone decoding** (not HTTP proxy slowdowns).
4. **Dual-Quant Prefill/Decode Phase Splitting:**
   - Support pairing compute-optimal FP4/4-bit Tensor Core weights for prefill with bandwidth-optimal sub-4-bit trellis/QTIP/EXL3/IQ2 weights for decode (`ALDRISE`/`Flux` pattern) through NeuralSplice's phase-boundary router.

---

## 3. Two-Tier Metacontroller Architecture

### Neural Reflex (Tier 1) — Zig controller on the host CPU
Runs inside `splice-core` (Zig `ReleaseFast`). Required behavior:
- **Pillar A (Telemetry Tap — `telemetry.zig`):** Full `8/8` live `MetaFeatures` populated on EVERY traced/steered step (including logit margin, top-k entropy, residual norm/delta, rolling acceptance, step latency, tail jitter, repetition ring — NEVER zeroing logit gaps when `--watchdog` is off).
- **Pillar B (Lossless Steering — `metacontroller.zig`):** Deterministic heuristic + learned `SPLM` MLP steering speculative depth `K`, draft-vs-monolith fallback, prefetch, and failover with verified full-sequence token parity.
- **Pillar C (Reactive Coherence Watchdog — `coherence.zig`):** O(1) detection of repetition loops, degenerate collapse, and entropy spikes -> `disable_spec_shortcut`, `escalate_precision`, `adjust_sampling`, `rollback_anchor(n)` with exact `trimKv` and accurate post-rollback trace/stats accounting.
- **Pillar D (RSI-3 Trace + Trainer + 3-Lock SHA-256 Gate — `trace.zig`, `splm.zig`):** Lock-free 4096-entry SPSC trace ring, aligned train/serve feature indexing (no lagged-`k` mismatch, regularized training), and 3-lock SHA-256 promotion gate.
- **Pillar E (Neural Reflex online mode):** Non-contextual per-pull discounted UCB with a throughput-normalized exploration bonus. Drift detection triggers retries. Eligibility and safety constraints use live features outside the score. No regret bound is claimed.
- **Pillar F (Live Per-Component Engine Profiler & Router — `component_profiler.zig`, `component_router.zig`):** Startup micro-profiler + continuous per-layer latency/jitter tracking + live stateless component routing (FFN, MoE shared/routed experts, prefill vs decode, draft head, sampler — beyond single `.dense_ffn` failover) + `SwapGate` / `xkv-bridge` for stateful attention boundaries without quadratic `O(T^2)` KV replay.

**Current scope:** Online mode uses feedback and measured costs, not the
trained SPLM. Neither a profitable depth on one workload nor the direct
startup probe guarantees a floor for later requests. CPU MoE workers can
[request prefetch](../layer-splice/ABI.md); per-expert placement and speedups
are not established by the [planner tests](../layer-splice/receipts/2026-12-13-hot-expert-heat.md).

### Neural Conductor (Tier 2) — experimental ANE/NPU controller

**Shipped:** `--tier2-shm` enables a seqlock mailbox. Neural Reflex polls it without
waiting and ignores stale or incomplete snapshots. `disable_spec` and
`recommended_phase_route == fallback_monolith` veto speculation.
The [live M1 Max run](../layer-splice/receipts/2026-12-13-public-abba.json)
recorded two vetoes with 192/192 matching tokens, not a speedup. The
[shipped 64-step H13 replay](../layer-splice/receipts/2026-12-13-conductor-v2.json)
caught 24/24 simulated and 5/7 real events early, with 0/27 clean-request
alarms. The two repetition leads were two and three tokens. The same
checkpoint ran in 326.50 µs median on ANE vs 859.24 µs with four OpenBLAS
threads. This is model inference, not end-to-end text generation.

Native llama also supports proposal-only repeat penalties, a buffered
watchdog rollback floor, and scalar full-logit target selection in place of
compact verification. None changes the requested greedy target distribution.

See the [Phase 2 roadmap](ROADMAP.md) for unshipped actions and latency budgets.

## 4. Verification & Release Bar (Non-Negotiable)

Nothing is marked production-ready until ALL of the following pass on a fresh clone of remote `HEAD`:
1. **Zero P0/P1 Crashes or Broken Seams:**
   - `zig build test -Doptimize=ReleaseFast` passes **5/5 consecutive runs** with `0` segfaults/UAFs.
   - All Python suites (`composer`, `layer-splice`, `spec-fabric`, `xkv-bridge`, `tools`, `formal` TLA+) pass cleanly — including non-GPU/non-ANE hosts (clean skip, zero collection `RuntimeError`).
   - All tests exercise **real public entrypoints** (`Router.complete()`, `splice serve`, real workers, real multi-token latency) — zero private-method test masks (`_run()`) or constant-time mock sleeps hiding `O(T^2)` replay.
2. **Full-Sequence Verified Parity:**
   - Every parity receipt verifies **full generated sequences** (100% of 128–256 tokens, NOT only first-64 prefixes) on non-degenerate real prompts (inspected prose/code, never repeating counter loops).
3. **Genuine Live Hardware Speedups:**
   - `xkv-bridge` live end-to-end through `splice serve` (`Router.complete()`).
   - Neural Reflex (`OnlineBandit` + `SPLM` with 8/8 live features) beating static/heuristic on real hardware where speculation pays AND delivering zero-regret passthrough where standalone wins.
   - Neural Conductor verified running live on real Apple Silicon ANE hardware (`/dev/accel/accel0`, M1/M2/M6 ANE) with measured idle ANE latency within the [roadmap budget](ROADMAP.md), zero GPU contention (`0%` GPU compute/memory added), and measured proactive spiral-detection lead time against the [lead-time target](ROADMAP.md) + EMNLP Eq. 4 MoE scaling + strategic phase routing decisions.
4. **100% Claim-to-Evidence Alignment:**
   - Every headline in `README.md`, `ENGINE-MATRIX.md`, `CAPABILITY-COVERAGE.md`, and `spec-fabric/README.md` matches live verified receipts and code paths — zero overstated engine counts, zero misclassified engine rows, zero hidden monolith comparisons.
