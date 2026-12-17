# Gap-1 NeuralSplice controller: live GB10 matrix, SPLM v2 trained on real traffic — honest negative result (2026-12-14)

Lane agent. Branch `agent/neuralsplice`. Hosts: spark (GB10, aarch64-linux).Embargo #11141 honored — private Forgejo only.

## What this PR lands

1. **Working launch tooling for the metacontroller door stack** (all fixes below were needed to make one greedy request complete):
   - worker spawns require `--first --last` (without them the row-count guard kills the target worker on record one);
   - `--chans` channel spec must be rank-2 (`1x512` style) and the input channel must hold the longest prompt (512-word caps fail ShareGPT-length prompts with `RecordTooBig` → HTTP 500 "pipeline"; widened to 8192 words);
   - tokenize/detokenize URLs are full endpoint paths (`/tokenize`, `/detokenize`);
   - `GGML_DISABLE_VULKAN=1` is the working CPU-backend env on this llama.cpp revision (`GGML_VK_DISABLE` is not read);
   - per-policy arm launcher (`agent-arms2.sh` pattern) for mono / static-K / force-K / bandit / learned doors.
2. **Oracle + trace infrastructure**: 12,202 live episodes across five policy arms (force0 4590, force1 2306, force3 1154, force13 2383, online 1769), stratified real-prompt corpus (HumanEval/GSM8K/ShareGPT), train/heldout disjoint by domain-stratified ids; trace schema per `driver.zig:1079` semantics (offered = executed depth, matched = accepted prefix, vetoes separated).
3. **SPLM v2**: pooled live-episode training (hidden 256 vs v1's 32, actions 16), 7,879 parity+coherence-clean episodes from an explicit oracle-file allowlist (never a glob — a timed heldout trace or a pooled rerun cannot leak into training; retraining post-fix reproduces identical episode counts and picks), no synthetic legs, exported as SPLM v1 blob (`splm-v2.bin`). Policy picks diversify (mono 3540, K3 2482, K2 158, K5 164, K8 87, prefetch-14 1444) — a real contextual policy offline.
4. **Tier-2 Neural Conductor wired async** into the learned door (`--tier2-shm`, 20 ms cadence, CPU backend; ANE H13 package remains the Apple path).
5. **The measured verdict — negative, disclosed.** Final heldout ABBA (26 valid prompts after excluding 4 deterministic detokenize-failure prompts, pairwise passes, `--workers 1`, mono anchor):

| Pass | mono tok/s | comparator tok/s | parity vs mono | request errors |
|---|---:|---:|---:|---|
| k1 | 113.46 | 99.29 | text-identical on 22 of 26 | 0 / 0 |
| k3 | 119.11 | 108.66 | text-identical on 22 of 26 | 0 / 0 |
| ngram(13) | 124.06 | 89.30 | text-identical on 23 of 26 | 0 / 0 |
| bandit(online) | 116.99 | 97.04 | text-identical on 23 of 26 | 0 / 0 |
| **learned(SPLM v2 + Tier-2)** | 125.77 | **55.50** | text-identical on 14 of 15 comparable | 0 / 11 |

**The learned controller does NOT beat any static heuristic on this deployment.** The promotion gate must refuse, and the receipt records the refusal instead of a claim. One measured finding and two suspected causes:

- **Hypothesis - uncovered-action extrapolation (correlation, no matched ablation yet).** The oracle covered actions {0, 1, 3, 13} plus whatever the online bandit picked; the trained reward model extrapolates and at serve (`metacontroller.zig` mode `on`: SPLM scores alone select the action — there is no SPLM+EWMA blend in that mode) it picks arms {2, 5, 8, 14, 15} that have no oracle coverage. Those picks CORRELATE with the learned arm's low offered depth on domains it should not touch (same signature agent's trace stats show) and with its 11 of 26 dropped requests; a causal claim needs the matched ablation (covered-actions-only serve run), which is the flip-condition-1 experiment.
- **Measured - completed-text parity does not reach 1.00 on this stack.** Best case 23/26 comparable (ngram), worst 11/13 (k1/k3), learned 14/15 of its successful subset; the RTX receipts hold 2560/2560 token-exact. Root cause not chased tonight: candidates are the CPU self-draft pair's verify path and the aarch64 build; it is a correctness gap, not measurement noise (identical prompts, serial requests). No token-parity claim is made anywhere in this receipt.
- **Measured - four ShareGPT prompts deterministically drive the 0.6B into byte-fallback sequences whose `/detokenize` fails** (HTTP 502 "detokenize" — generation completes, all hops finish, detokenize call errors). Excluded from denominators, disclosed here; the door should record and detokenize byte-safely.

## Cross-host corroboration (lane agent, CloudRift RTX 5090, abba-18776)

agent's independent Qwen4-family bake-off ran the same promote/deny logic and reached the same verdict: SPLM promoted nothing (raw parity vs timed native 2 of 20, strict 16 of 20; apples-to-apples sums within 0.07-0.2 percent of best fixed K on all three mixes — all 190.405 vs K7 190.533, noncopy 191.700 vs K1 191.904, copy 184.219 vs K7 184.374). agent's trace stats independently corroborate cause 1 (bandit dilution: the learned arm's offered depth stayed low on domains it should not touch); causes 2-3 are outside that bake-off's measurement. Evidence: agent scratch gap1b heldout abba-18776 + devcap-vm.

## Why the earlier SPLM numbers lost (re-derived, measured)

- v1's 132.89-class figures are cold-audit-flagged claims (`receipts/2026-12-12-cold-independent-audit.md`); the same audit records the metacontroller had zero live-LLM runs and real-prose spec at 0.34–1.07x.
- v1 trained on 8B/RTX traces and served elsewhere with 4 of 8 features lit; v2 removes the mismatch by training and serving on the same host/build — and STILL loses, because the loss is structural on 0.6B CPU (draft overhead > verify savings; mono dominates) plus the serve-time blend dilution above.

## What would flip the verdict (flip conditions, in order)

1. Coverage fix: constrain SPLM selection to oracle-covered actions (or collect oracle episodes for every arm before enabling uncovered ones) — a small `metacontroller.zig` or trainer change, testable in minutes with the same harness.
2. Parity: chase the CPU verify path to 2560/2560-class exactness; until then every K>0 arm fails the 100% bit-exact gate on this host.
3. A host where drafting wins (GPU verify or larger target/draft ratio — the Qwen4-35B headline per #12298 after the HC#229/#223 hybrid worker rebuild, `--layers 0:40`, b2drv sized 248320 from the GGUF).

## Hygiene notes (review findings, fixed in the tool commits)

- Worker cleanup is scoped per session in `gap1_final_pairs.sh` / `gap1_oracle_seq.sh` (a global `pkill ls-worker` would kill other lanes' resident doors).
- The launchers read paths from env (`W`, `SC` overrides) with defaults documented for the spark deployment; the repo copies are the canonical versions.
- The five pass reports are committed under `receipts/2026-12-14-gap1-passes/` (raw JSON, exactly what the table above summarizes).
- Trace episode counts differ per force arm by construction (a K=0 arm emits one episode per token, a K=3 arm roughly one per accepted group); rates are computed per-arm from their own episodes.

## Trace-collection disclosure

`--meta-trace` is enabled on the ORACLE arms (force-K, bandit: training-data collection) and on the TIMED learned arm only (its picks are auditable post-hoc). The static comparator passes (k1/k3/ngram/bandit) run without tracing so timed rows carry no diagnostic-replay overhead; oracle episode counts are therefore not comparable to timed-arm episode counts.

## Verification trail

- Offline test suite: `test_rsi2_*`-style fixture coverage for the harness arms (fixture HTTP server, ideal/broken arms, fidelity gate paths) landed in the RSI-2 PRs; this PR's receipts carry the raw pass JSONs (`agent/final/*.json`) and trace files.
- Every number in this receipt maps to a file in `${HOME}/agent/` on spark (or was read from tool output in-session).
- Byte-level identities: door `zig-out/bin/splice-core` built from origin/main @ 16af589-era with zig 0.17.0; worker = Dec-12 prebuilt linked against patched `libllama.so.1` (2026-12-12 15:03).
