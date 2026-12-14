# Apples-to-Apples Baseline: `llama.cpp --model-draft` vs Splice HTTP-verify (P1 audit #6)

**Date:** 2026-12-14
**Host:** NVIDIA GB10 (aarch64), `llama-server` build 1198 (`fb8774a79`)
**Question:** The dogfood greedy soaks put Splice's HTTP-verify speculative path at ~0.27x of baseline. Is that a Splice problem, or is speculative decoding inherently unprofitable on this draft/target pair?

## Setup

Same models, same quant, greedy on every leg:

- **Baseline** `:8091` — `llama-server -m "$TARGET" -ngl 999 -fa on` (same Qwen3.8-27B Q4_K_M fine-tune as the splice soak).
- **Native spec** `:8192` — same server binary, `--spec-type draft-simple --spec-draft-model Qwen3.8-2B-Q4_K_M.gguf --spec-draft-n-max 4`. Draft depth 4 matches the splice door's window. `draft-simple` had to be pinned: this build auto-selected `draft-mtp` from model metadata and aborted (`speculative.cpp:1979` MTP row-width assert).
- **Splice** — dogfood soak `greedy4` (`specfabric-httpverify-8292` mode, draft HTTP :8292 -> verify HTTP :8091), receipt `dogfood-greedy4-*`: geomean **0.272x**.

## Results (greedy `temperature: 0`, `cache_prompt: false`)

| prompt | baseline :8091 | native :8192 | speedup |
|---|---|---|---|
| TCP vs UDP (n=~110) | 11.47–12.44 tok/s | 19.56–19.74 tok/s | **1.63x** |
| linked-list fn (n=~32, warmup-dominated) | 12.41 tok/s | 14.29 tok/s | 1.15x |
| 800-word essay (n=512) | 12.38 tok/s | 14.94 tok/s | **1.21x** |

Native draft stats (essay run): **acceptance 0.336** (213/634), mean accepted length 2.34 — a genuinely weak draft, consistent with the splice door's observed ~0.5 acceptance ceiling for this pair.

## Decomposition: where the HTTP-verify 0.272x goes

Per-window leg costs, measured directly on the same endpoints the door uses:

| leg | cost |
|---|---|
| draft :8292 (5 tokens, warm) | ~60 ms |
| verify :8091 (`cache_prompt: true`, ~1.2K-token context) | ~450 ms |
| verify :8091 (`cache_prompt: false`, same context) | ~2100 ms — re-scores linearly at ~1.3 ms/token |
| SF1 framing + door serialization | remainder (~200–300 ms) |

The door *does* send `cache_prompt: true`, so verify is ~450 ms of round-trip + tail-scoring + generation, not the naive 2.1 s. Still, per window the path pays ~0.5–0.8 s of serialized leg latency and collects only ~2.3 accepted tokens (acceptance 0.336) → **ceiling ~4 tok/s, measured ~3 tok/s**. The receipts confirm the flat-overhead signature: splice tok/s is 2.8–3.3 on every item regardless of generation length.

Two compounding facts make HTTP verify unwinnable on this pair:

1. Even at **perfect** acceptance, `(depth+1) tokens / ~0.55 s ≈ 9 tok/s < 12.4 tok/s` baseline.
2. The weak draft (0.336 acceptance) means most windows discard most of what they paid for.

## Conclusion

Speculative decoding on this exact pair is **net-positive in llama.cpp: ~1.2–1.6x** even with only ~34% acceptance. Splice's measured 0.272x is therefore **implementation overhead, not the technique** — serialized per-window HTTP legs with a sub-token-per-round-trip yield, where `draft-simple` shares the process, KV, and batching.

Implication for the audit's P0#2 (one real-prompt heterogeneous speedup): the in-process / GPU-resident batched verify path (spec-fabric M5, PR #11) is the only viable route; HTTP verify cannot clear the bar at any reasonable acceptance rate.
