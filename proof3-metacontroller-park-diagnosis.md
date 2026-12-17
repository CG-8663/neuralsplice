# Proof 3 blocker: online metacontroller parks speculation — diagnosis + fix plan
Lane: agent · 2026-12-15 · code: splice-core/src/metacontroller.zig @ main b02523c

## Symptom
mean_k 0.06–0.11 (~90% k=0) on Spark GB10 frozen5 Qwen3-32B+1.7B; 7.5–9.6 tok/s
vs 19.2 fixed-k native. Parity 24/24 bit-exact — outputs are correct; only the
k-selection policy is broken.

## Root cause (from code, not hardware — one verification item flagged below)
A self-reinforcing park loop in `decideOnline`'s shared_gpu path:

1. `decideOnline` (metacontroller.zig:1238): with `shared_gpu && has_drafter`,
   `low_yield` = round_count>=4 AND expensive AND mean_accepted_len<1 AND
   accept_rate_fast<0.25 → park k=0; likewise `full_reject_streak>=3`.
2. `tap.round_count` counts ALL rounds (tap.observeRound at :813), including
   monolith rounds — parking *matures* the very trigger that parks.
3. On the first spec round the code itself notes "A first rejection seeds both
   EMAs at their worst" (:1309). With a cold drafter KV (fresh-process handoff)
   early rounds reject on a 32B target; EMAs seed pessimistically.
4. Parked probes are rare and starving: probe_interval 8 → 16 → … → 64
   (:778/:790/:803). One spec step per 10–16 = mean_k 0.06–0.11. Matches.
5. Self-reinforcement: while parked, drafter KV goes stale/evicted → the rare
   probe rejects again → interval doubles again. Native fixed-k never gates on
   these EMAs — it drafts every step with warm drafter KV, which is exactly why
   it sustains 19.2 tok/s. The controller is measuring a degraded drafter that
   its own parking created.
6. Reward poisoning compounds it: `observe(act, tok_s)` (:858) prices spec
   arms with one-time sync/anchor costs inside round_wall_ms; early bad rounds
   define the arm mean UCB compares against (GAMMA=0.9 per pull).

## Fix plan (all lossless — verify keeps outputs bit-exact; only k-policy changes)
A. Keep the drafter warm across k=0 rounds (no KV drop/staleness while parked).
   Verif item: confirm in door/worker where drafter KV lives across parks.
B. Gate low_yield/collapse on *speculative* rounds (base_samples), not
   tap.round_count — parking must not mature its own trigger.
C. Seed priors from a native-spec warmup: N fixed-k steps at prompt start
   initialize accept/latency EMAs from the known-good regime (the 19.2 run)
   instead of worst-case-cold.
D. Probe at base_k (the paying batch shape), not k=1 — "K=1 hits say nothing
   about descendants" is already a code comment; probes should honor it.
E. Cap probe_interval at 8 for the drafter path and stop doubling while
   probes are cold-start-limited rather than acceptance-limited.
F. Reward spec arms on marginal tok/s after the first probe of a stint, or
   hold a floor exploration radius for arms with base_samples<8.

## Validation (GB10, device owner)
- Telemetry: per-branch park-hit counters (low_yield vs collapse vs cold),
  acceptance EMAs per round, drafter-KV warmth at probe, probe_interval path.
- ABBA: fixed native-k vs patched online; success = mean_k >= ~base_k,
  >= 19.2 tok/s sustained, raw IDs bit-exact vs serial (G4-style gate).
- Existing guards keep: Tier-2 veto stays authoritative on decisions.
