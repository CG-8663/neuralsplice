# Default-on bar for managed Qwen4 split VERIFY, and a replay pre-screen

Lane agent, 2026-12-15. Analysis only: no hardware run, no change to the worker default.

## The bar

Split VERIFY in `ls-worker-llamacpp` (`LS_Q4_SPLIT_VERIFY=1`) stays opt-in until a hardware
held-out panel on the target card meets all three:

1. every prompt-leg token-identical to stock `llama-server` (not negotiable);
2. held-out pooled speedup over plain >= 1.05x;
3. every held-out prompt >= 0.97x plain.

The prompt floor replaces #31's every-prompt-above-plain rule. It bounds the cost on prompts
where lookup finds almost nothing to draft at 3%, and lets the large pooled wins ship.

## Why the old rule could not pass

`receipts/2026-12-14-rtx5060ti-qwen4-split-verify` preregistered every prompt above plain on
held-out prompts and missed it: pooled 1.055x, coding 0.989x, reasoning 0.983x, three prompts
below plain. Replaying those exact token streams through that receipt's `gate_sim.py` with
the shipped gate (n=5, no coherence clamp, K<=3) shows the floor is a fixed per-round cost, not
a tuning problem. Each draft round pays about 3.5 ms to switch the batch shape and the ring
adds about 0.8% to plain tokens. A prompt with a few rounds and few accepted tokens cannot win
that back.

## Pre-screen: `tools/verify_default_bar.py`

Replays the dev (panel v3) and held-out streams with a card's measured costs and checks the
bar on the held-out panel. Exit status 0 means a pass in replay. `gate_sim.py` matched hardware
round counts on the 5060 Ti and ran about 2% optimistic on wall time. A replay pass is
therefore necessary, not sufficient, and a pass within 2% of the floor is not a prediction.

Verify cost scaled from the RTX 5060 Ti IQ2X-mix microbench (`--ver`, 2,3,4-row ms; one row
9.2 ms; switch 3.5 ms):

| scale | 4-row / 1-row | `--ver` | held-out pooled | worst prompt | bar |
|---|---|---|---|---|---|
| 1.0 (5060 Ti) | 2.34 | `13.600,17.000,21.500` | 1.073 | hreason-2 0.966 | FAIL |
| 0.9 | 2.20 | `13.160,16.220,20.270` | 1.086 | hcode-1 0.970 (0.9699) | FAIL |
| 0.8 | 2.07 | `12.720,15.440,19.040` | 1.101 | hreason-2 0.974 | PASS |
| 0.7 | 1.94 | `12.280,14.660,17.810` | 1.123 | hreason-2 0.978 | PASS |
| 0.6 | 1.80 | `11.840,13.880,16.580` | 1.140 | hreason-2 0.982 | PASS |
| 0.5 | 1.67 | `11.400,13.100,15.350` | 1.165 | hreason-2 0.982 | PASS |

Reading: on these streams the worst prompt stays under 0.99 at every scale, so even a card
whose VERIFY costs half the 5060 Ti's overhead sits inside the 2% replay error of the floor.
The pooled bar is easy; the prompt floor decides.

## Limits

- These are the 5060 Ti IQ2X-mix greedy streams. A Q4_K_M target emits different tokens, so
  its lookup matches differ. For a new card, record the held-out rows in the same format
  (`ids` per prompt, as in `heldout-rows.json`) and pass them with `--heldout REF ROWS`
  together with that card's `--mono`, `--ver` and `--switch`.
- Replay does not check token identity. Only the hardware panel does.
- The flip itself, if a hardware held-out panel passes, is a separate change: drop
  `LS_Q4_SPLIT_VERIFY` from the admission condition (keeping the calibration gate) and make
  `LS_Q4_SPLIT_VERIFY=0` the opt-out.

## Reproduce

```bash
python3 tools/verify_default_bar.py                               # 5060 Ti costs: FAIL, exit 1
python3 tools/verify_default_bar.py --ver 11.400,13.100,15.350    # half overhead: PASS, exit 0
python3 -m pytest -q tools/test_verify_default_bar.py
```
