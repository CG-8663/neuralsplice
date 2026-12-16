# Tier-2 margin veto, wall-clock ABBA on a DGX Spark GB10: Qwen3-14B target, Qwen3-1.7B draft

Result on four held-out prompts, four repeats each, every run token-identical to plain decode (48 of 48):

| Arm | tok/s | over plain |
|---|---|---|
| plain decode | 23.88 | |
| static speculation, K=3, model draft | 34.06 | **1.43x** |
| the same behind the learned margin veto | 32.75 | **1.37x** |

Speculation with a small draft is a lossless 1.37x to 1.43x on this card. The learned veto is the slower of
the two speculative arms: 0.96x of static, and below static in each of the four repeats. It does not earn a
default here.

This is the 14B run of a panel registered for a Qwen3-32B target. The 32B target could not load: a 24.8 GB
server was started on the host during the session and left 25 GB of memory. `panel32.sh` is the same panel for
the 32B and has not run.

Before `receipts/2026-12-16-gb10-dense-verify` no dense target was admitted to four-row VERIFY on GB10, and
static speculation on this 14B ran at 0.49x plain.

## Setup

- Hardware: NVIDIA GB10 (DGX Spark), CUDA cc 12.1, unified memory, full offload of target and draft on the
  same card. Other tenants stayed loaded (an sglang server and three llama.cpp servers); their request load
  was not controlled. The card read 0 % utilization at the start of each stage.
- Target: a Qwen3-14B Q4_K_M fine-tune, 40 layers. Draft: Qwen3-1.7B Q4_K_M, 28 layers, same 151936-token
  vocabulary. sha256 of both, of the worker, the backend libraries and every script as run: `runtime.sha256`
  (`$R` is the run directory). `run.sh` and `when-free.sh` are committed with one later edit, a literal home
  path in the busy check written as `$HOME`.
- Code: this branch as it stood on main `169de82` (worker source sha256 `db95deb8a6e18316...`). The branch was
  later rebased over a change to the Qwen4 admission lines of the worker, which this dense panel does not
  reach. Backend: clean llama.cpp `fb8774a7` + `layer-splice/native/llama-cuda-verify.patch`,
  CUDA arch 121. Every worker of the second ABBA half logged `CUDA full-logit calibration passed`,
  `verify_limit=4` (`admission-abba-b.txt`; the first half's worker logs were overwritten by the second, which
  reuses the session names).
- Harness: `layersplice/ls_bench.py` through `tools/abba_margin_veto.py`, one fresh process and model load per
  run. Greedy, 96 tokens, target context 2048, K=3. Arms: `g13c` (the worker decodes one token per step),
  `specsplit` (three drafts from the draft model every round, one four-row VERIFY), `specveto` (the same, each
  round first scored by the margin veto; a vetoed round is one plain step).
- Prompts: `prompts.json`, chat-templated and tokenized by a stock llama-server (`tok_prompts.py`). Four
  calibration prompts train the veto; four other prompts (coding, reasoning, editing, summarization) are the
  panel. The target opens each answer with an empty thinking block (four tokens) and then answers.
- Order (`panel14.sh`, 07:19:55Z to 07:31:13Z, `panel14.out`): draft probes on one calibration prompt, the
  draft pick, calibration, training, then two ABBA halves of two repeats each, arm order reversed on the
  second repeat of a half. The `uniq -c` block under each PROBE line of `panel14.out` counts lines of every
  earlier probe log left in the temp directory, the failing sessions before the fix included; it is not this
  panel's admission evidence.

## Numbers (`out14/summary.json`)

`summarize.py` writes it from the 48 run reports under `out14/abba-a` and `out14/abba-b`
(`python3 summarize.py out14 --check` confirms it). Speed per arm is the decode tokens of all its runs over the
decode seconds of all its runs. `tools/abba_margin_veto.py`'s own summary is not used and not kept: it reports
the upper of two values as a median.

| Prompt | plain tok/s | static | veto | static over plain | veto over plain |
|---|---|---|---|---|---|
| ev-code | 22.73 | 35.49 | 33.14 | 1.56 | 1.46 |
| ev-reason | 24.25 | 31.99 | 33.76 | 1.32 | 1.39 |
| ev-edit | 24.35 | 30.75 | 26.21 | 1.26 | 1.08 |
| ev-sum | 24.29 | 39.22 | 41.36 | 1.62 | 1.70 |

Per repeat, static over plain: 1.49, 1.41, 1.40, 1.40. Veto over plain: 1.46, 1.37, 1.29, 1.37. Veto over
static: 0.98, 0.98, 0.92, 0.98.

Counters over 16 runs per arm: static accepted 1008 of 1572 drafts in 524 rounds; veto accepted 976 of 1548
in 564 rounds and vetoed 48 of them. 88 rounds per arm hit the near-tie guard (the fragile token is decoded
alone).

Draft pick on the calibration prompt `cal-code`: the 4B draft ran 22.97 tok/s against 24.53 plain (0.94x), the
1.7B draft 30.16 against 24.66 (1.22x). The rule takes the faster one.

Veto (`out14/veto.json`, trained by `tools/train_margin_veto.py --label probe` on 131 logged rounds of the four
calibration prompts): 34 % of those rounds cost more than plain steps would have; the fitted gate vetoes 13 %
of them.

## Gates

Registered in the lab notebook before the first GPU run.

| Gate | Result |
|---|---|
| 1. Every speculative run has plain decode's tokens | pass, 32 of 32 (and the 16 plain runs agree with each other) |
| 2. Workers log `verify_limit=4` | pass on the 24 logged runs |
| 3. Veto over plain above 1.00 pooled and on at least 3 of 4 prompts | pass, 1.37x, 4 of 4 |
| 4. Veto at or above static | **fail**, 0.96x |

Amendments logged before the runs they affect, none of which changed an arm, a prompt or a gate: the target
(32B to 14B, memory), the draft (the registered rule picked the 1.7B), the worker (rebuilt with the two
dense-verify changes), and the summary rule above.

## What this does not show

- A 27B to 35B dense target. Not run, see the top.
- Identity to a stock llama-server. The reference here is the same worker's plain decode.
- A gain from the learned veto. On this pair most rounds pay (64 % of drafts accepted), and the veto's
  wrong calls cost more than its right ones save.

## A learned veto on the lookup path, replayed offline (`lookup_veto_replay.py`)

A second negative. The script replays the no-drafter lookup controller on greedy streams committed in
`receipts/2026-12-14-rtx5060ti-qwen4-split-verify` with that receipt's measured step costs, and fits a
per-round veto on other committed streams. Estimated speed over plain on the held-out streams: the shipped
price gate 1.071 pooled (worst prompt 0.966), the learned veto on top of it 1.071 (0.961), an oracle that
knows each round's outcome 1.119 (0.995). The learned veto did not beat the gate that ships. This is a cost
model replay, not a timing.

## Reproduce

```sh
bash run.sh prep          # tokenizes prompts.json on CPU
bash when-free.sh 5400 bash panel14.sh
python3 summarize.py out14 --check
```
