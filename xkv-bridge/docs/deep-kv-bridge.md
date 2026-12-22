# Frozen-trunk rank-64 KVBridge (deep_kv_read)

Spec for the adapter `xkv/deep_kv.py` implements. It exists so a drafter on a
**looped** or **elastic-depth** trunk can use the trunk's deep-layer KV without
ever writing it.

## Why

A looped trunk re-runs physical layers `[loop_start, loop_end)` for
`loop_count` passes; llama.cpp-style caches expand slots, not weights, so the
expanded index of physical layer `j`'s pass `p` is `j + p·B` where
`B = loop_end − loop_start`. The deep layers a draft head most needs are shared
physical layers: a draft write into one lands in trunk-owned cache and the next
pass reads it as trunk state — every later pass is poisoned. An elastic-depth
model is the degenerate case (`loop_count ≤ 1`, expanded ≡ physical): the same
read-only rule still applies because the trunk resumes from that cache.

## Contract

1. **Frozen trunk.** Trunk K/V are inputs only. `read` returns new arrays the
   drafter owns; trunk buffers are never modified and never aliased for
   mutation. `write`/`append` refuse unconditionally (`FrozenTrunkError`). A
   drafter's own KV lives in its private cache — outside this adapter's scope.
2. **Rank-64 projection.** K and V each carry a factor pair `P [src_dim, rank]`,
   `Q [rank, dst_dim]` (spec rank `SPEC_RANK = 64`), applied per head on the
   last axis: `K' = K @ (P @ Q)`. A side whose spaces already agree uses the
   identity (no factors). Refused at construction: rank `> min(src, dst)`,
   non-2-D or non-finite factors, a `src_dim` that disagrees with the declared
   trunk head dims — so a mismatched checkpoint fails before decode, not during.
3. **Expanded → physical.** `physical_layer(expanded)` resolves the trunk layer
   that computed the expanded layer's KV: identity outside/below the loop
   block, `loop_start + (e − loop_start) % B` inside it, `e − (count−1)·B`
   above it. Reads must resolve first — expanded indexing aliases pass-0
   slots. Out-of-range expanded layers are refused.
4. **Determinism.** No clocks, no global state; same inputs → same outputs.
   The composer-side feature path (`hccomposer.hybrid_drafter`,
   `KVLayerAccess.SHARED_READ` + `assert_draft_write`) mirrors this contract:
   ownership is decided there, the byte-level read happens here.

## Non-goals

- No drafter-side KV writes anywhere: draft KV lives in the drafter's own
  cache, outside the trunk's. The bridge owns reads only.
- No cross-pass trunk writes either — pass `p`'s KV is trunk state; the adapter
  exposes it read-only regardless of which pass produced it.
- 16 GiB host budget: the bridge adds `rank · (src + dst)` parameters per side
  (rank 64 × 128 × 2 ≈ 64 KiB in f32) — negligible; nothing here allocates
  trunk-scale buffers.
