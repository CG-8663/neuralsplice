# Managed decode with the DFlash2 drafter, unseen 12-prompt panel, Qwen4-35B-A3B Q4_K_M on DGX Spark GB10

Result: **every leg returned stock llama-server's token IDs (132 of 132)**, with no `LS_*` flag set. Managed decode
ran **75.98 tok/s** against **63.95 tok/s** for the plain worker in the same ABBA (**1.188x**) and **67.36 tok/s** for
stock llama-server (**1.128x**). The host had an uncontrolled co-tenant for the whole run, and two of the four pairs
show it. The 1.6x target was not reached. One creative-prose prompt is slower with the drafter than without.

`receipt.json` is the pinned receipt. Everything below is read from it, from `rows.json` or from `dev/`.

## Setup

- Hardware: NVIDIA GB10 (DGX Spark, host `gn100-7f30`), unified memory, full offload 42/42.
- Target: `Swift-Qwen4-35B-A3B-g31-Q4_K_M.gguf` (36 GB, `general.name` "Swift Qwen4 G31 Merged", a merge of
  Qwen4-35B-A3B, not the base model), sha256 `397f98f0...3af0`.
- Drafter: `dflash2-Q8_0.gguf`, the public Qwen4-35B-A3B DFlash2 drafter (`general.name` "RadixArk Dflash2",
  base model `Qwen/Qwen4-35B-A3B`, `dflash.block_size` 8, target layers 20/24/28/32/36, 431 MB), sha256
  `1e439e77...704a`. It was already on the host from the stock-server run in
  `receipts/2026-12-15-dflash2-qwen4-spark.md`; nothing was downloaded for this receipt.
- Code: this branch at `b856c29`, tree clean. llama.cpp `fb8774a7` + `layer-splice/native/llama-cuda-verify.patch`
  with `llama-common`; a second clean `fb8774a7` tree for stock `llama-server`. Hashes of every runtime binary:
  `runtime.sha256`. Build: `build.sh`.
- Panel: `panel-prompts.json`, 12 new prompts (3 coding, 3 reasoning, 3 editing, 3 prose), committed in `3ee9299`
  before the drafter or any code path had run on them. Greedy, chat template, up to 192 tokens, stop at end of
  generation.
- Arms (`abba.py`):
  - **S** stock `llama-server`, one token per step. `S0` (verbose, for the loader's device lines) is the reference
    and is not timed; `S1` and `S2` are the stock speed.
  - **A** `ls-worker-llamacpp` with no drafter, `splice-core drive --metacontroller off`.
  - **B** the same worker binary with `--draft-spec draft-dflash2 --draft-model dflash2-Q8_0.gguf`,
    `splice-core drive --managed-decode --spec-k 3`.
  - Order `S0 S1 A1 B1 B2 A2 A3 B3 B4 A4 S2`, all 12 prompts per leg, a fresh worker per prompt.
- The driver requires, per leg: the GB10 with 42/42 layers offloaded; on B the worker's own lines
  `Qwen4 split VERIFY calibration rows=0 rollbacks=0 (0 = exact) -> on`, `verify_limit=4` and
  `in-worker drafter admitted`; on A none of them and `verify_limit=1`; and the reference's token IDs.

## Gates

| Gate | Result |
|---|---|
| `test_cuda_verify` plain / `--ngram8` / `--resident` on this target | 36/36, 176/176, 176/176 rows + 16/16 rollbacks bit-identical (`exact*.log`) |
| `test_managed_live.py`, no flag set: drafter-free serial worker vs MANAGED, K = 0, plain, rollback, `drive`, door | PASS, 3 prompts x 128 raw IDs (`managed-live.log`) |
| Every panel leg equals the stock greedy reference | **132/132** (`rows.json` vs `reference.json`). Two prompts end before 192 tokens (pedit-3, pprose-3); there a `drive` leg stops before the end-of-generation token that stock returns |
| Admission probe: target logits bitwise identical with the drafter attached | passed at every worker start; the driver requires the line on each B leg (one leg's lines: `worker-lines.log`) |

`exact*.log` have the loader's `create_tensor` and `llama_graph_n_input_tensors` lines removed, and `$HOME` stands
for the home directory in every log; nothing else was edited.
`run.log` is `run.sh`'s output for the whole run, with its `ENV ... =unset` line first.

## Numbers

Pooled over the panel (tokens over decode seconds):

| | tok/s |
|---|---:|
| Stock llama-server (S1, S2) | 67.36 |
| Plain worker (A, 4 legs) | 63.95 |
| Managed decode, DFlash2 (B, 4 legs) | 75.98 |

Managed over plain **1.188x**. Managed over stock **1.128x**. Plain over stock 0.949x.

Acceptance: 5136 of 10740 offered tokens, 3932 rounds, **1.31 accepted per round**, 2.31 target tokens per round.
Per round: draft 3.77 ms, VERIFY 26.27 ms, COMMIT 0.002 ms.

| Leg | S0 | S1 | A1 | B1 | B2 | A2 | A3 | B3 | B4 | A4 | S2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tok/s | 69.79 | 67.01 | 63.82 | 84.05 | 74.79 | 65.81 | 60.35 | 65.23 | 83.03 | 66.15 | 67.72 |

Pairs (B/A): 1.317, 1.136, 1.081, 1.255.

| Domain | Plain tok/s | Managed tok/s | Managed/plain | Accepted/offered | Accepted per round |
|---|---:|---:|---:|---:|---:|
| coding | 63.79 | 72.58 | 1.138 | 1300/2692 | 1.31 |
| reasoning | 64.29 | 89.26 | 1.388 | 1468/2320 | 1.78 |
| editing | 65.22 | 75.97 | 1.165 | 1312/2656 | 1.38 |
| prose | 62.51 | 68.77 | 1.100 | 1056/3072 | 0.90 |

| Prompt | Tokens | Stock tok/s | Plain tok/s | Managed tok/s | Managed/plain | Median leg B/A | Accepted per round |
|---|---:|---:|---:|---:|---:|---:|---:|
| pcode-1 | 192 | 68.09 | 60.49 | 83.61 | 1.382 | 1.389 | 1.55 |
| pcode-2 | 192 | 68.58 | 68.28 | 82.38 | 1.206 | 1.294 | 1.45 |
| pcode-3 | 192 | 68.98 | 63.10 | 58.03 | 0.920 | 1.035 | 1.01 |
| preason-1 | 192 | 61.10 | 65.23 | 111.39 | 1.708 | 1.693 | 2.41 |
| preason-2 | 192 | 67.69 | 60.89 | 64.15 | 1.054 | 1.019 | 1.05 |
| preason-3 | 192 | 67.83 | 67.07 | 110.57 | 1.648 | 1.703 | 2.35 |
| pedit-1 | 192 | 67.22 | 65.24 | 81.87 | 1.255 | 1.246 | 1.55 |
| pedit-2 | 192 | 67.86 | 67.31 | 76.88 | 1.142 | 1.204 | 1.25 |
| pedit-3 | 183 | 67.71 | 63.15 | 69.83 | 1.106 | 1.132 | 1.38 |
| pprose-1 | 192 | 67.58 | 60.83 | 60.33 | 0.992 | 0.912 | 0.69 |
| pprose-2 | 192 | 68.24 | 63.44 | 72.30 | 1.140 | 1.063 | 1.01 |
| pprose-3 | 174 | 68.33 | 63.42 | 76.42 | 1.205 | 1.135 | 1.07 |

"Managed/plain" is the preregistered figure: seconds of the four A legs over seconds of the four B legs. "Median leg
B/A" is the median B leg over the median A leg, added after the run because single legs were hit by the co-tenant
(below); it is secondary.

## Reading

- **The host was not quiet, and it moved both arms.** An SGLang server (`jev-latest`), a reranker and a 2B draft
  server belonging to other work stayed up; the SGLang scheduler was at 90-100% of a core each of the four times it
  was sampled. Single legs fell to 36-52 tok/s in both arms (pcode-3 in B3: 35.9; pcode-1 in A1: 49.5; pprose-1 in
  A3: 47.3). Leg B3 ran 65.23 tok/s where B1 and B4 ran 84.05 and 83.03 on identical work: the drafter is
  deterministic and every B leg has the same offered and accepted counts. The stock legs ran first and last and the
  A and B legs between them: plain ran 0.949x stock here, where it ran 1.04x and 1.08x stock in the two tuning runs.
  So 1.188x is the same-session figure, and 1.128x compares a mid-session arm with stock legs at the ends. The two
  pairs whose B legs were not hit read 1.317x and 1.255x.
- **It is not a win on every prompt.** pprose-1 (a 120-word descriptive paragraph) accepts 0.69 tokens per round and
  is slower with the drafter on the median leg (0.912x); its pooled 0.992x is flattered by a contended A leg.
  pcode-3 pools at 0.920x because of the one contended B leg; its median is 1.035x. preason-2 and pprose-2 gain
  under 7% on the median leg.
- **Where the time goes.** Tuning trace on the held-out set, one resident worker (`dev/rounds-q8.json`,
  `rounds.py --stats`): a managed round with K = 0, 1, 2, 3 costs 15.0, 22.8, 26.2, 27.8 ms (draft + VERIFY) and
  yields 1.00, 1.76, 2.27, 2.55 tokens. Against plain decode at 14.3 ms per token a K = 3 round breaks even at
  about 1.9 tokens; pprose-1 gets 1.69.
- **A wider VERIFY would not have helped here.** In that trace 73% of rounds accept the first proposal, 49% two and
  33% all three. On its steady prompts a VERIFY row costs about 3 ms (hcode-1: 17.9, 20.8, 24.0 ms at K = 1, 2, 3,
  `dev/rounds-q8.out`). At that decay a fourth proposal would survive in about a fifth of rounds: about 14 ms per
  extra token, no better than plain decode. The limit on this target is the drafter's acceptance, not K = 3.
- **Without the 4-row submit the drafter is a loss.** Same trace with `LS_Q4_SPLIT_VERIFY=0`
  (`dev/rounds-nosplit.json`), taken after the panel on the same shared host: IDs still identical, 20.4 ms per token
  at K = 3 and 36.9 ms at K = 0 (per-prompt K = 0 means range 21-52 ms), against 10.9 and 15.0 with it. That is why
  the worker now asks for split VERIFY by itself when a drafter is attached.

## Tuning runs (held-out set, before the panel)

The drafter, K and the target were chosen on `receipts/2026-12-14-rtx5060ti-qwen4-split-verify/heldout-prompts.json`,
the set #82 used. One ABBA pair each (`S0 S1 A1 B1 S2`), flag set by hand on the pre-default build `2029aef`. The
same co-tenants were up; the plain legs were steadier (68.7-71.5 tok/s on 15 of 16 prompt-legs):

| Target | Legs equal to stock | Stock tok/s | Plain tok/s | Managed tok/s | Managed/plain | Slowest prompt |
|---|---:|---:|---:|---:|---:|---:|
| Swift Q4_K_M (`dev/heldout-swift`) | 40/40 | 66.80 | 69.30 | 90.37 | 1.304 | 1.100 |
| cos401 r13 Q4_K_M (`dev/heldout-cos401`) | 40/40 | 65.59 | 70.61 | 91.61 | 1.298 | 1.078 |

On the same host, the same cos401 target and the same prompts, #82 measured 0.996x with history lookup as the drafter
(128-token cap there, 192 here).

- The gufo Q4_K_M conversion of the same drafter accepts the same (`dev/rounds-gufo.json`: 508 rounds against 502
  for the same tokens). Q8_0 kept.
- `draft-mtp` on the target's own NextN head is **refused** on GB10: the admission probe finds the target's logits
  changed with it attached (`dev/rounds-mtp-refused.out`). PR #88 predicted this for CUDA. Not used.

## Reproduce

On a GB10 with the two GGUFs and 42 GB available: zig 0.17.1 (`../2026-12-15-gb10-q4km-heldout-split-verify/zig-fetch.sh`,
with its `R` edited), `build.sh`, then `run.sh` with no `LS_*` variable set. `abba.py --summarize DIR` rebuilds
`receipt.json` from `rows.json`, `reference.json` and `meta.json`; `receipt.json` here was rebuilt at the PR head,
which added `median_leg_speedup` and `legs_tok_s` and changed no other field.

## Not checked

- No quiet-host run of this panel. The per-pair spread (1.08x to 1.32x) is host noise, not a property of the method.
- One host, one session, one target on the panel. The RTX 5060 Ti, where a 4-row VERIFY costs 2.3x a plain step
  instead of 1.6x, was not run.
- The base Qwen4-35B-A3B as the target. Both targets on this host are merges or fine-tunes, and the drafter was
  trained on the base model's hidden states. Whether the base model accepts more is not measured.
- Sampling. Every leg is greedy.
- A policy that stops drafting when acceptance is low. The door drafts with K = 3 except after two rounds with
  nothing accepted, which is what lets pprose-1 lose.
