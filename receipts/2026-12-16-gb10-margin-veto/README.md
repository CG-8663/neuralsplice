# Tier-2 margin veto, wall-clock ABBA on a DGX Spark GB10: Qwen3-32B and Qwen3-14B targets, Qwen3-1.7B draft

Result on four held-out prompts, four repeats each. Every run is token-identical to plain decode (48 of 48 per
target).

| Target | plain tok/s | static speculation, K=3 | behind the learned margin veto |
|---|---|---|---|
| Qwen3-32B Q4_K_M | 10.19 | 18.70, **1.84x** | 14.20, **1.39x** |
| Qwen3-14B Q4_K_M fine-tune | 23.88 | 34.06, **1.43x** | 32.75, **1.37x** |

Speculation with a small draft on the same card is a lossless 1.84x on the 32B and 1.43x on the 14B. The
learned veto is the slower speculative arm on both: 0.76x of static on the 32B and 0.96x on the 14B, below
static in every repeat. It does not earn a default.

Before `receipts/2026-12-16-gb10-dense-verify` no dense target was admitted to four-row VERIFY on GB10, and
static speculation ran at 0.38x plain on this 32B and 0.49x on this 14B.

## Setup

- Hardware: NVIDIA GB10 (DGX Spark), CUDA cc 12.1, unified memory, full offload of target and draft on the
  same card. Other tenants stayed loaded (an sglang server and three llama.cpp servers); their request load
  was not controlled. The card read 0 % utilization at the start of each stage.
- Targets: Qwen3-32B Q4_K_M (64 layers) and a Qwen3-14B Q4_K_M fine-tune (40 layers). Draft: Qwen3-1.7B
  Q4_K_M, 28 layers, same 151936-token vocabulary. sha256 of the models, the worker, the backend libraries and
  every script as run: `runtime-32b.sha256` and `runtime.sha256` (14B). `$R` is the run directory. `run.sh`
  and `when-free.sh` carry one edit made between the two panels, a literal home path in the busy check written
  as `$HOME`; the 32B panel ran the committed form.
- Code: this repository as it stood on main `169de82` plus the two dense-verify changes (worker source sha256
  `db95deb8a6e18316...`). Backend: clean llama.cpp `fb8774a7` + `layer-splice/native/llama-cuda-verify.patch`,
  CUDA arch 121. Every worker of the second ABBA half of each panel logged
  `CUDA full-logit calibration passed`, `verify_limit=4` (`admission-abba-b-32b.txt`, `admission-abba-b.txt`;
  the first half's worker logs were overwritten by the second, which reuses the session names).
- Harness: `layersplice/ls_bench.py` through `tools/abba_margin_veto.py`, one fresh process and model load per
  run. Greedy, 96 tokens, target context 2048, K=3. Arms: `g13c` (the worker decodes one token per step),
  `specsplit` (three drafts from the draft model every round, one four-row VERIFY), `specveto` (the same, each
  round first scored by the margin veto; a vetoed round is one plain step).
- Prompts: `prompts.json`, chat-templated and tokenized by a stock llama-server (`tok_prompts.py`). Four
  calibration prompts train the veto; four other prompts (coding, reasoning, editing, summarization) are the
  panel. The 32B writes its thinking block for all 96 tokens. The 14B opens with an empty thinking block (four
  tokens) and then answers.
- Order of each panel (`panel32.sh`, 09:07:47Z to 09:42:11Z, `panel32.out`; `panel14.sh`, 07:19:55Z to
  07:31:13Z, `panel14.out`): draft probes on one calibration prompt, the draft pick, calibration, training,
  then two ABBA halves of two repeats each, arm order reversed on the second repeat of a half. The `uniq -c`
  block under each PROBE line counts lines of every earlier probe log left in the temp directory, the failing
  sessions before the fix included; it is not a panel's admission evidence.
- Memory: the 32B panel started with 27 GB free (its gate was 24 GB), beside 54 GB and 25 GB servers, and ran
  under `choom -n 1000` so that an out-of-memory kill would take the benchmark and not a server. Two earlier 32B
  windows were cut short when another tenant took memory; nothing from them is used.

## Numbers (`out32/summary.json`, `out14/summary.json`)

`summarize.py` writes each from the 48 run reports under `abba-a` and `abba-b`
(`python3 summarize.py out32 --check` confirms it). Speed per arm is the decode tokens of all its runs over the
decode seconds of all its runs. `tools/abba_margin_veto.py`'s own summary is not used and not kept: it reports
the upper of two values as a median.

Qwen3-32B:

| Prompt | plain tok/s | static | veto | static over plain | veto over plain |
|---|---|---|---|---|---|
| ev-code | 10.44 | 20.95 | 13.79 | 2.01 | 1.32 |
| ev-reason | 9.90 | 19.02 | 10.77 | 1.92 | 1.09 |
| ev-edit | 10.40 | 21.75 | 20.10 | 2.09 | 1.93 |
| ev-sum | 10.04 | 14.80 | 15.02 | 1.47 | 1.50 |

Per repeat, static over plain: 1.82, 1.75, 1.91, 1.87. Veto over plain: 1.36, 1.35, 1.59, 1.29. Veto over
static: 0.75, 0.77, 0.83, 0.69. Static accepted 1056 of 1428 drafts in 476 rounds. Veto accepted 692 of 984 in
832 rounds and vetoed 504 of them. Near-tie guard: 100 rounds static, 68 veto.

Qwen3-14B:

| Prompt | plain tok/s | static | veto | static over plain | veto over plain |
|---|---|---|---|---|---|
| ev-code | 22.73 | 35.49 | 33.14 | 1.56 | 1.46 |
| ev-reason | 24.25 | 31.99 | 33.76 | 1.32 | 1.39 |
| ev-edit | 24.35 | 30.75 | 26.21 | 1.26 | 1.08 |
| ev-sum | 24.29 | 39.22 | 41.36 | 1.62 | 1.70 |

Per repeat, static over plain: 1.49, 1.41, 1.40, 1.40. Veto over plain: 1.46, 1.37, 1.29, 1.37. Veto over
static: 0.98, 0.98, 0.92, 0.98. Static accepted 1008 of 1572 drafts in 524 rounds. Veto accepted 976 of 1548 in
564 rounds and vetoed 48 of them. Near-tie guard: 88 rounds per arm.

Draft pick on the calibration prompt `cal-code` (the rule takes the faster static run):

| Target | 4B draft, static over plain | 1.7B draft, static over plain |
|---|---|---|
| Qwen3-32B | 13.12 vs 10.55 tok/s (1.24x) | 18.57 vs 10.56 (1.76x) |
| Qwen3-14B | 22.97 vs 24.53 (0.94x) | 30.16 vs 24.66 (1.22x) |

Veto (`out32/veto.json`, `out14/veto.json`, trained by `tools/train_margin_veto.py --label probe` on the logged
rounds of the four calibration prompts): on the 32B, 135 rounds, 35 % cost more than plain steps would have,
and the fitted gate vetoes 4 % of them; on the panel it vetoed 61 % of its rounds. On the 14B, 131 rounds, 34 %
cost more, the gate vetoes 13 % of them and 9 % on the panel.

## Gates

Registered in the lab notebook before the first GPU run.

| Gate | Qwen3-32B | Qwen3-14B |
|---|---|---|
| 1. Every speculative run has plain decode's tokens | pass, 32 of 32 | pass, 32 of 32 |
| 2. Workers log `verify_limit=4` | pass on the 24 logged runs | pass on the 24 logged runs |
| 3. Veto over plain above 1.00 pooled and on at least 3 of 4 prompts | pass, 1.39x, 4 of 4 | pass, 1.37x, 4 of 4 |
| 4. Veto at or above static | **fail**, 0.76x | **fail**, 0.96x |

The 16 plain runs of each panel agree with each other. Amendments logged before the runs they affect, none of
which changed an arm, a prompt or a gate: the 14B panel was added while the 32B could not load beside a server
that arrived on the host; the registered rule picked the 1.7B draft; the worker was rebuilt with the two
dense-verify changes; the summary rule above; the 32B memory gate went from 30 GB to 24 GB with the
out-of-memory priority above.

## What this does not show

- Identity to a stock llama-server. The reference is the same worker's plain decode.
- A gain from the learned veto. Most rounds pay on these pairs (74 % of drafts accepted on the 32B, 64 % on the
  14B). On the 32B the gate trained on four prompts vetoed most rounds of four other prompts.
- The serving path. These are `ls_bench` runs of the worker protocol, not `splice serve` with the online
  controller.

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
MIN_GB=24 choom -n 1000 -- bash when-free.sh 10800 bash panel32.sh
python3 summarize.py out32 --check && python3 summarize.py out14 --check
```
