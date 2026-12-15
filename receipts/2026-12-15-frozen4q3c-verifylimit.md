# frozen4q3c: door-overhead root cause + tier2 overrides (RTX 5090)

Date: 2026-12-15 ~02:20-02:45 UTC. Lane: wAY (Devin/SWE-2). Follow-up to
`2026-12-15-frozen4q3-tier2-neural-conductor.md` (the 87.5 tok/s negative).

## Root cause of the 42% door-route loss

`ls-worker-llamacpp` admits batched CUDA VERIFY (`CUDA_VERIFY_ROWS=4`) only
when `n_ctx <= 2048` (`ls_worker_llamacpp.cpp` admission gate, alongside
`n_gpu_layers > n_layers`, full offload, dense non-MoE, no snap_state).
The frozen4q3 bench ran `--n-ctx 8192`, so `verify_limit` fell back to 1:
every spec round verified its K proposals as single-row serial passes.
Worker logs: `verify_limit=1` on all four frozen4q3 legs, `verify_limit=4`
on all four frozen4q3c legs (same binary, same models — only ctx changed).

This is not per-token JSON/socket overhead and not draft-reset IPC: the
door route at verify_limit=4 is *faster* than both native arms.

## frozen4q3c ABBA (ctx 2048, everything else identical)

Same harness (`frozen4q3.py` -> `frozen4q3c.py`, only `--n-ctx`/`--ctx-size`
8192->2048), same frozen3 prompt set, 24 domains x 2 reps, 128 max tokens,
temp 0, `cache_prompt=false`. Legs: natorig spec t1 t2 t2 t1 spec natorig.
Rows: `2026-12-15-frozen4q3c-rows.jsonl` (192 rows, token ids recorded).

Median tok/s (n=48/arm):

| arm | median | mean |
|-----|--------|------|
| natorig (native greedy) | 149.7 | 149.6 |
| spec (native draft-simple) | 138.8 | 140.5 |
| t1 (door + metacontroller online) | **164.3** | 167.3 |
| t2 (t1 + tier2 h13 advisory, cpu backend) | 160.8 | 163.2 |

Per-leg medians: t1 162.9 / 164.3; t2 162.8 / 159.8.

- Door route is **+9.8% over native greedy** and **+18.4% over native spec
  decode** at this pair/ctx — the metacontroller's k=0 monolith steps
  (41/73 on early legs) plus batched verify make splice the fastest arm.
- Parity: 20/24 (domain,rep) groups have identical token ids across all
  four arms; the 4 exceptions are the known door convention (one fewer
  trailing token: 124 vs 125, 108 vs 109) — same disclosure as the
  frozen4q3 run, not divergence.
- Spec engaged: accept_rate ~0.70.

## Tier-2 fired real overrides this run

`/v1/splice/stats` metacontroller block on t2 rows: `tier2_polls` grew to
1358+, `tier2_stale` ~44, **`tier2_overrides` reached 9** (leg3) — the h13
advisory emitted causal overrides (disable_spec -> monolith_direct) on the
live 14B+4B trajectory. In frozen4q3 (verify_limit=1) the same package
polled 46x with zero overrides; the serial-verify regime apparently kept
features below threshold. t2 vs t1 wall clock is within noise
(160.8 vs 164.3 median; per-leg 162.8/159.8 vs 162.9/164.3) — overrides
are cheap because a vetoed round falls back to the same fast monolith
path the controller already uses ~56% of steps.

## Honest caveats

- ctx 2048 vs 8192: native arms are essentially ctx-insensitive at these
  sequence lengths (short prompts, 128-token decode), but the comparison
  is not bit-identical conditions to frozen4q3. The frozen4q3c native
  medians (149.7/138.8) match frozen4q3's (149.4/137.7) within noise,
  so the ctx change did not move the baselines.
- t2's 9 overrides did not produce a measurable t2-vs-t1 delta; the win
  condition for Proof 3 is t1's +9.8% over native, with tier2 proven
  live (overrides > 0) rather than t2>t1.
- The `n_ctx <= 2048` gate is the thing to fix for a real PR: either
  widen it (calibration probes {48,255} are ctx-independent; the bound
  looks conservative) or auto-clamp specsplit ctx. Not done in the VM
  window — worker rebuild + bit-parity re-verification needed.

## Files

- `2026-12-15-frozen4q3c-rows.jsonl` — 192 rows with token ids + stats.
- `2026-12-15-frozen4q3c-manifest.json` — legs, arm commands, env pins.
- Harness: `/tmp/nsbench/frozen4q3c.py` on the (now torn-down) VM;
  diff vs `frozen4q3.py` is the two ctx literals only.
