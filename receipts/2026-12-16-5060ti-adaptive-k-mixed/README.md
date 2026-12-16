# Adaptive draft depth on a mixed panel, RTX 5060 Ti

Date: 2026-12-16. Host: a 16-inch M1 Max MacBook Pro on Linux (kernel 7.3.0-6-2-egpu-ARCH) with an
RTX 5060 Ti 16 GB (sm_120) as an eGPU.
Target Qwen3-4B Q4_K_M, draft Qwen3-0.6B Q8_0, both on the card (`--shared-gpu`).
llama.cpp `fb8774a7` with `layer-splice/native/llama-cuda-verify.patch`; `test_cuda_verify`
on the target: 36/36 rows bit-identical. Hashes of the run-3 binaries: `runtime-run3.sha256`.

Every leg is a fresh `splice-core serve` door with its own target and draft workers. Each
prompt is one greedy `/v1/completions` call (`prompt_token_ids`, 192 tokens at most). Rate =
emitted tokens / HTTP wall seconds, prefill included, pooled over the leg's calls. Arm order
is ABBA (forward, then reversed). Every call's IDs are compared with the plain arm's IDs for
the same prompt. Learned arms keep their `--mc-state` file across legs, like a long-running
door; each leg restarts the door, so every learned leg also starts from a restored state.
`python3 check.py` recomputes every number below from `runs/*/rows.json` and exits 1 on any
ID mismatch. It exits 0: all 1,628 calls in the 38 runs, development and traced runs included,
returned plain greedy decoding's IDs for their prompt.

Runs 1-3 and checks 1-2 were built from this branch before it was rebased on main: `3223fd7`
is the commit "conductor: an adaptive draft-depth policy that learns per box" and `58d690f`
is "conductor: adaptive prices every depth and copy depth once; default with a draft model";
check 3 ran them rebased on `8630cfe`, which brought in main's changes to `driver.zig`,
`door.zig` and `build.zig`; the later rebases brought in only Strata and paper files.
The review fixes after it ("adaptive re-prices stale depths ...") were checked by unit tests
only: they re-run one depth in 256 speculative rounds and skip depths a reply cannot carry.

Arms: `plain` (spec-k 0, no controller), `k3` (static K=3, no controller), `on` (the default
policy before this change), `online` (the existing Neural Reflex bandit), `adaptive` (this
change). Learned arms ran with `--spec-k 3 --meta-max-k 3`; `adaptive:serve` ran with
`splice serve`'s own defaults (`--spec-k 4`, no depth cap) against static `k4`.

## Held-out result (run 3, commit 3223fd7, panel `panel-eval3.json`)

Classes come from a plain-vs-K=3 screen run before any learned arm saw the panel
(`runs/screen-eval3`): high = K=3 beats plain by more than 15%, low = K=3 loses to plain.

| tok/s | pooled | high (5 prompts) | low (3 prompts) | IDs = plain |
|---|---:|---:|---:|---:|
| plain | 114.77 | 114.64 | 115.05 | 32/32 |
| static K=3 | 131.54 | 162.83 | 93.76 | 32/32 |
| on | 150.27 | 174.40 | 116.48 | 32/32 |
| online | 150.81 | 164.39 | 128.54 | 32/32 |
| **adaptive** | **165.97** | **195.92** | 125.67 | 32/32 |

Adaptive: 1.262x static K=3, 1.446x plain, 1.10x `online`, 1.10x `on`. All four adaptive
legs (164.71-168.74) ran faster than every K=3 leg (131.37-131.70) and every `online` leg
(149.26-152.53). On high-acceptance prompts it is 1.20x K=3; on low ones, where K=3 falls
to 0.81x plain, it is 1.09x plain.

Restart (`runs/run3-restart`): from an empty state directory, the cold leg ran 168.54 tok/s
and the restarted leg, which loaded the first leg's state, 168.65. Both legs 8/8 equal to plain.

## Final commit (58d690f), paired with 3223fd7 on the same (now spent) panel

`runs/check2-*`, one ABBA block, both builds in the same run:

| tok/s | pooled | high | low | IDs = plain |
|---|---:|---:|---:|---:|
| plain | 114.28 | 114.02 | 114.84 | 16/16 |
| static K=3 | 128.24 | 158.61 | 91.50 | 16/16 |
| adaptive, 3223fd7 | 165.05 | 194.34 | 125.40 | 16/16 |
| adaptive, final | 163.81 | 194.40 | 123.17 | 16/16 |
| static K=4 (serve default) | 95.61 | 124.84 | 64.12 | 16/16 |
| adaptive, serve defaults (K=4, no cap) | 165.19 | 191.23 | 128.49 | 16/16 |

The final commit adds what the uncapped default needs: with no depth cap, 3223fd7 extrapolated
the cost of depths it had not run, and a cold box kept drafting where a VERIFY past the
target's four-row batch runs in chunks (`runs/dev6-serve-defaults`: 130.84 tok/s, low class
94.42, below plain). The final commit runs each depth once per box instead (165.19 tok/s,
1.73x static K=4, low class 128.49), and sizes prompt-continuation drafts on their own
acceptance. After rebasing on main (`8630cfe`), `runs/check3-rebased-eval3`: adaptive 167.09,
K=3 124.57, plain 113.65 tok/s, 16/16 calls equal plain IDs per arm.

## How the panels were spent

Each confirmatory run was registered before it ran (private lab notebook), and a panel a
policy was tuned on was never used again as held-out evidence.

1. Calibration panel (`panel-cal.json`) only, `runs/dev1-*`, `runs/dev2-*`: dropped the
   drafter-confidence cut (`dev2-cal-no-confidence-cut`: 155.14 vs 153.09 with it) and showed
   the steered path costs nothing at fixed K=3 (`dev2-cal-steered-k3`: 147.32 vs 146.80).
2. Run 1, `panel-eval.json` and `panel-high.json`: adaptive beat K=3 (140.66 vs 116.15) but
   trailed `online` (143.17) and lost 2.2% to K=3 on pure high-acceptance prompts. **Failed.**
   Traces (`runs/diag-coherence-clamp`) showed both learned policies parking repetitive
   output (lists, limericks) on the coherence clamp, where K=3 wins.
3. Run 2, `panel-eval2.json`: adaptive beat K=3 (137.11 vs 129.80) but its high class was
   0.966x K=3, under the 0.97 floor. **Failed.** Its legs fell from 146.29 to 124.13 tok/s:
   a three-draft round cost learned during a host-load spike (34.1 ms against 20.65-21.69 ms
   steady, `runs/diag-stale-cost`) was never re-priced while parked, so the restarted door
   kept productive requests parked (`runs/run2-restart`: 146.20 cold, 117.72 restarted).
4. Run 3, `panel-eval3.json`: the table above. **Passed** every registered bar.

## Not checked

Other cards and models (the GB10 pair of #100/#109 was not rerun), sampling, concurrent
requests, prompts longer than these, and the no-drafter (history lookup) path under
`adaptive`, which `splice serve` does not select by default. Other tenants loaded the host's
CPUs throughout (load average 14-28); its GPU was otherwise idle.

## Files

- `p3_abba.py`: the harness (one door per leg, ABBA, ID comparison).
- `panel-*.json`: every panel and screen, chat-templated text.
- `runs/<name>/`: `rows.json` (every call's IDs and wall time), `summary.json`, `stats.json`
  (each leg's door counters); traced diagnostic legs keep `*.trace.jsonl` (a trace adds a
  parity probe each round, so traced legs are not timing evidence).
- `check.py`: recomputes the tables and the ID comparison.
