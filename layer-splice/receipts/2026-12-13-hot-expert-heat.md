# NeuralSplice: hot-expert placement simulation in Neural Reflex

## What landed

`src/expert_heat.zig` (+ `metacontroller.zig` wiring, build.zig test entry):

- `ExpertHeatProfiler` — online per-layer expert routing-heat profiler.
  EMA over observed routed expert ids (`heat[e] <- (1-a)*heat[e] + a`,
  alpha default 0.05, ~60-step convergence). No offline calibration;
  O(n_experts) per layer-step. Live routing overhead was not measured.
- `HotExpertPlanner`/`TierPlan` — lossless expert-to-tier permutation.
  Plan = index maps only: `perm[layer][slot] -> logical expert` gives
  residency order (slots < `fast_slots[l]` = fast tier), `inverse` is the
  router-index remap. These are proposed slots, not pinned memory.
  Weight files/checkpoints stay untouched;
  per-layer `fast_slots` lets the same planner express heterogeneous
  VRAM/RAM and multi-node budgets.
- Anti-thrash hysteresis (`shouldEmit`): first plan emits once heat has
  flowed; afterwards requires `min_steps_between` updates AND a
  >= `min_gain` relative captured-heat improvement of the candidate over
  the ACTIVE plan re-scored on current heat (`capturedNow`) — a routing
  distribution shift that leaves total mass flat still replans; a small
  wobble does not. Fast-slot layout change always replans.
- `MetaController` integration: `Config.{moe_layers,moe_experts,
  heat_alpha}`, `observeExpertRouting(layer, ids)`, `replanExpertTiers(
  fast_slots)`, `expertSlot(layer, e)` (identity when unplanned), and
  `stats.{heat_updates, heat_plans_emitted, hot_hit_ema}`.

## Verification (zig build test, zig 0.17.1, x86_64-linux)

The initial run reported 10 new tests green and 25/25 build steps.
The merged source also includes a checkpoint round-trip test.

- EMA convergence (routed -> ~1, unrouted -> ~0), drift tracking,
  deterministic topK order.
- Planner bijection (`perm[inverse[e]] == e`), hottest == fast tier.
- Lossless remap parity-by-construction: residency permutation applied
  to tagged weights; every logical expert gathers its identical weight.
- Hysteresis: wobble suppressed, real shift + budget change replan.
- A synthetic fixture checks that the planner ranks hot experts ahead
  of cold ones. It does not measure latency.
- MetaController wiring: profiler->plan->remap round trip, hit-rate EMA
  under active plan, steering decisions untouched, dims=0 no-op path.

## Scope / notes

- The [CPU llama.cpp worker](../ABI.md) now reports real routed IDs and
  consumes the plan as `MADV_WILLNEED` hints when `--hot-experts` is set.
  The OS controls residency. Neither a successful hint nor a router
  decision establishes a throughput gain.
- The gather test checks that the permutation preserves the selected
  weights. It does not measure generated-token parity.
