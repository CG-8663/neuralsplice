# Astra #4: published slot map, miss fencing, equal-byte spill replay

## What landed

`native/splice-core/src/expert_heat.zig` (+ `src/heat_replay.zig`, build.zig):

- `TierPlan.resolve` / `resolveGather` — the published logical-ID -> slot map a
  fast-path consumer consults per routed pick. O(1). `Resolution = hit(slot) |
  miss(slot)`: a miss names the slow-tier slot holding the TRUE expert — the
  fence point. No substitution, no dropped picks, no gather reorder.
  `resolveGather` writes one Resolution per routed id in router order.
- `replay()` — equal-byte residency-policy replay over a routed trace.
  One serialized DMA channel (PCIe/eGPU-class link) carries demand fetches and
  prefetches; every policy gets `fast_slots` resident experts/layer plus
  `transition_slots` in-flight swaps/layer (the double-buffered layer).
  Miss-fencing on the link: a demand joins an in-flight transfer for its
  remainder and jumps ahead of queued (unstarted) prefetches.
- Policies: `natural` (identity, no replans), `static_freq` (deployment-baked
  hottest-fit, no link cost), `ema` (ExpertHeatProfiler + hysteresis planner +
  prefetch transitions, pending per layer, undesired prefetch cancelled on
  replan), `oracle` (Belady: demand promotion when a resident's next use is
  later than the incoming's, lookahead prefetch gated the same way; an upper
  bound for any online policy under the same link).
- `SimStats` telemetry: hits / joins / misses, prefetch issued/landed/hidden/
  cancelled/wasted, transitions, demand promotions, replans, demand vs
  prefetch bytes, exposed_fetch_ns, wall_ns, queue depth, invariant_breaks.
- `splice-heat-replay` CLI: synthetic `--events/--seed` traces (TraceSpec,
  deterministic per-layer hot sets + optional mid-trace rotation) or a real
  `--trace` file (`layer e0 e1 ... eK` per line); emits JSON for receipts.
  `ForcedPrefetch` input replays a recorded prefetch schedule verbatim.

## Verification (zig build test, zig 0.17.0, x86_64-linux)

17/17 expert_heat tests; `zig build test` green on repeat runs (two transient
e2e/profiler flakes seen once reproduce identically at base 6acc384 —
environment, not this change).

- Map/fence: resolve==slotOf/tierOf agreement; router order preserved;
  miss carries the true slow slot; pinned plan stays stable across replans.
- Bit-exact: permuted residency gathers the same weight bytes in router order;
  score-weighted sum identical to the unpermuted reference.
- Fence: demand-join waits only the in-flight remainder (99995 of 100000 ns),
  cold miss pays the serialized fetch, joins never substitute.
- Capacity: resident count <= fast_slots asserted per event; queue-bound
  prefetch back-pressures; invariant_breaks == 0 in every run.
- Policy sanity: oracle <= ema <= ... <= natural on misses/wall; oracle also
  wins across a mid-trace drift.

## Telemetry (splice-heat-replay --events 2400, Qwen4-shape: 40L x 256E, top-8,
96/256 resident, 6 MiB expert, 32 GB/s link — spilled 16-24 GB GPU shape)

| Policy | hit_rate | misses | prefetch bytes | control ops | wall_ns |
|---|---:|---:|---:|---:|---:|
| natural | 0.3915 | 11683 | 0 | 0 | 2678242500 |
| static_freq | 0.9999 | 1 | 0 | 0 | 487867500 |
| ema | 0.8318 | 3229 | 3024000000 | 837 | 1428900000 |
| oracle | 0.9926 | 143 | 12252000000 | 204 | 655200000 |

Derived: oracle removes 75.54% of natural wall; EMA removes 46.65%.
Kill-test bound survives on this trace shape (both > 35%).

Pitfalls folded in after the first table (Main, 2026-12-14):

- **vllm#74081**: map writes are control ops charged `control_ns` (0.40 ms,
  the measured UVA/pinned-mapped update) on an isolated path — never enqueued
  on the bulk DMA channel (74 ms stall shape). Per-op charge asserted in tests;
  op counts legitimately vary with residency trajectory.
- **Ferry arXiv:2612.14885 + WiSP arXiv:2606.21868**: policy prefetch issues
  only inside the measured DMA-idle window (`w_ema`, seeded at step_ns,
  sampled per demand byte, decayed while the link is demand-busy) —
  floor(W/T_e) >= 1 or the issue is refused (`prefetch_window_rejects`).
  Prefetch issue also runs AFTER the event's own demand bytes (kills the
  intra-step collision artifact). EMA converges even under saturation via
  selective admission: a demanded *desired* expert promotes on the fetch
  already exposed (a map write, not bandwidth); a non-desired miss bypasses.
  Result: EMA prefetch volume fell 2606 -> 504 issued, demand wait stolen by
  in-flight prefetch is measured at 1.0 ms (was unpriced), and EMA still
  removes ~half of natural wall — honestly.
- **arXiv:2612.10247 (B60)**: the miss-fence completion word must live in
  device memory mapped to host + acquire fence (~10 us RTT) — the B60 lacks
  host-memory atomics; keep the uncore clock up. Design constraint on the
  future consumer, noted at `Resolution`.
- Out of scope here: WiSP's dynamic expert/KV split (no KV modeled) and
  Bevy/SpecMD scheduling variants (Belady already bounds them).

Honest ordering on a stable skew: static == oracle >> ema >> natural —
matches the plan's "static hottest-fit or EMA wins on stable code": EMA pays
convergence warmup + 15.6 GB prefetch traffic + 1703 wasted prefetch fetches
under churn; static is baked free. On a drifting trace oracle and EMA track;
static does not (see drift test).

## Scope / notes

- The published map is in-process (TierPlan). The lsp1 `LSP1_EXPERT_PLAN`
  message still carries only the hot prefix (perm[0..slots]) — widening the
  wire to the full map is a consumer-driven ABI change and is deferred until
  a GPU pinning consumer exists.
- No worker/GPU wiring in this change; the plan orders replay before wiring
  one double-buffered layer.
- Real traces from the 13,432/28,542-token RTX 5060 Ti receipts replay via
  `splice-heat-replay --trace`.
- Lossless-only scope holds: no lossy admission policies (AdapMoE/HOBBIT/
  Prefetch-Steered-Routing/SERE/Lynx/BASE) modeled or planned.
