# Managed decode with the DFlash2 drafter, unseen 12-prompt panel, Qwen4-35B-A3B Q4_K_M on DGX Spark GB10

Result: **every leg of two full runs returned stock llama-server's token IDs (264 of 264)**, with no `LS_*` flag set.
The speed is a modest gain, measured on a host shared with a co-tenant that was not under this run's control:

| Run | Managed tok/s | Plain worker tok/s | Managed/plain | Stock llama-server tok/s | Managed/stock |
|---|---:|---:|---:|---:|---:|
| 1, first look at the panel | 75.98 | 63.95 | **1.188x** | 67.36 | **1.128x** |
| 2, same panel at the PR head, heavier co-tenant load | 64.33 | 59.42 | **1.083x** | 67.99 | **0.946x** |

The 1.6x target was not reached. Reasoning prompts gain the most (1.31x to 1.39x pooled per run); one creative-prose
prompt is slower with the drafter than without in both runs. On the older held-out set the same path measured 1.30x.

`receipt.json` (run 1) and `rerun/receipt.json` (run 2) are the pinned receipts. Every figure below is read from
them, from the `rows.json` beside each, or from `dev/`.

## Setup

- Hardware: NVIDIA GB10 (DGX Spark, host `gn100-7f30`), unified memory, full offload 42/42.
- Target: `Swift-Qwen4-35B-A3B-g31-Q4_K_M.gguf` (36 GB, `general.name` "Swift Qwen4 G31 Merged", a merge of
  Qwen4-35B-A3B, not the base model), sha256 `397f98f0...3af0`.
- Drafter: `dflash2-Q8_0.gguf`, the public Qwen4-35B-A3B DFlash2 drafter (`general.name` "RadixArk Dflash2",
  base model `Qwen/Qwen4-35B-A3B`, `dflash.block_size` 8, target layers 20/24/28/32/36, 431 MB), sha256
  `1e439e77...704a`. It was already on the host from the stock-server run in
  `receipts/2026-12-15-dflash2-qwen4-spark.md`; nothing was downloaded for this receipt.
- Code: llama.cpp `fb8774a7` + `layer-splice/native/llama-cuda-verify.patch` with `llama-common`; a second clean
  `fb8774a7` tree for stock `llama-server`. Build: `build.sh`. Tree clean in both runs.
  - Run 1 ran at `b856c29`, this branch before it was rebased: #88 merged into main while the run was going. The
    rebase changed the worker source in one place, main's capability advertisement (`"draft":false,"verify":false`).
    Binary hashes: `runtime.sha256`.
  - Run 2 ran at `74966e9`, a commit of this PR on main `85eed4c`. Binary hashes: `rerun/runtime.sha256`. Main
    was merged in once more after it (#7, #92, #81, #93); those do not touch the worker, the verify patch,
    `ls_managed.h` or the door's managed loop (`driver.zig`).
- Panel: `panel-prompts.json`, 12 new prompts (3 coding, 3 reasoning, 3 editing, 3 prose), committed before the
  drafter or any code path had run on them (`b971afb` here, `3ee9299` before the rebase). Greedy, chat template, up
  to 192 tokens, stop at end of generation. Run 2 is a repeat: the panel was no longer unseen, and nothing was
  tuned between the runs.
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

## Gates (both runs)

| Gate | Result |
|---|---|
| `test_cuda_verify` plain / `--ngram8` / `--resident` on this target | 36/36, 176/176, 176/176 rows + 16/16 rollbacks bit-identical (`exact*.log`; run 2 in `rerun/run.log`) |
| `test_managed_live.py`, no flag set: drafter-free serial worker vs MANAGED, K = 0, plain, rollback, `drive`, door | PASS, 3 prompts x 128 raw IDs (`managed-live.log`, `rerun/run.log`) |
| Every panel leg equals the stock greedy reference | **132/132 and 132/132** (`rows.json` vs `reference.json`; the two references are identical). Two prompts end before 192 tokens (pedit-3, pprose-3); there a `drive` leg stops before the end-of-generation token that stock returns |
| Admission probe: target logits bitwise identical with the drafter attached | passed at every worker start; the driver requires the line on each B leg (one leg's lines: `worker-lines.log`) |

`exact*.log` have the loader's `create_tensor` and `llama_graph_n_input_tensors` lines removed, and `$HOME` stands
for the home directory in every log; nothing else was edited. `run.log` is `run.sh`'s output for a whole run, with
its `ENV ... =unset` line first.

## Numbers

Pooled is tokens over decode seconds. "Managed/plain" is seconds of the four A legs over seconds of the four B legs,
the figure fixed in `abba.py` before the runs.

| | Run 1 | Run 2 |
|---|---:|---:|
| Stock llama-server (S1, S2) tok/s | 67.36 | 67.99 |
| Plain worker (A) tok/s | 63.95 | 59.42 |
| Managed decode, DFlash2 (B) tok/s | 75.98 | 64.33 |
| Managed/plain | 1.188 | 1.083 |
| Managed/stock | 1.128 | 0.946 |
| Plain/stock | 0.949 | 0.874 |
| Pairs B/A | 1.317, 1.136, 1.081, 1.255 | 1.146, 1.083, 0.985, 1.139 |
| VERIFY ms per round | 26.27 | 31.05 |
| Draft ms per round | 3.77 | 4.33 |

Acceptance is the same in both runs, because the drafter is deterministic: 5136 of 10740 offered tokens, 3932
rounds, **1.31 accepted per round**, 2.31 target tokens per round.

| Leg tok/s | S0 | S1 | A1 | B1 | B2 | A2 | A3 | B3 | B4 | A4 | S2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Run 1 | 69.79 | 67.01 | 63.82 | 84.05 | 74.79 | 65.81 | 60.35 | 65.23 | 83.03 | 66.15 | 67.72 |
| Run 2 | 67.00 | 67.77 | 55.41 | 63.48 | 70.16 | 64.76 | 55.63 | 54.77 | 71.88 | 63.09 | 68.21 |

| Domain | Run 1 plain | Run 1 managed | Run 1 managed/plain | Run 2 plain | Run 2 managed | Run 2 managed/plain | Accepted per round |
|---|---:|---:|---:|---:|---:|---:|---:|
| coding | 63.79 | 72.58 | 1.138 | 57.51 | 62.98 | 1.095 | 1.31 |
| reasoning | 64.29 | 89.26 | 1.388 | 61.54 | 80.84 | 1.314 | 1.78 |
| editing | 65.22 | 75.97 | 1.165 | 57.12 | 64.31 | 1.126 | 1.38 |
| prose | 62.51 | 68.77 | 1.100 | 61.88 | 54.14 | 0.875 | 0.90 |

Secondary, added after the runs (`fastest_leg` in each receipt): the same pooled figures over each prompt's fastest
leg per arm. A co-tenant only ever slows a leg, so this is the least disturbed view of each arm; it is not the
preregistered figure.

| Fastest leg per prompt | Stock tok/s | Plain tok/s | Managed tok/s | Managed/plain | Managed/stock |
|---|---:|---:|---:|---:|---:|
| Run 1 | 68.86 | 69.72 | 84.47 | 1.212 | 1.227 |
| Run 2 | 69.02 | 69.79 | 79.42 | 1.138 | 1.151 |

| Prompt | Tokens | Accepted per round | Run 1 managed/plain | Run 1 fastest leg | Run 2 managed/plain | Run 2 fastest leg |
|---|---:|---:|---:|---:|---:|---:|
| pcode-1 | 192 | 1.55 | 1.382 | 1.310 | 0.995 | 1.313 |
| pcode-2 | 192 | 1.45 | 1.206 | 1.284 | 1.207 | 1.140 |
| pcode-3 | 192 | 1.01 | 0.920 | 1.070 | 1.101 | 1.064 |
| preason-1 | 192 | 2.41 | 1.708 | 1.750 | 1.575 | 1.451 |
| preason-2 | 192 | 1.05 | 1.054 | 1.075 | 0.973 | 1.055 |
| preason-3 | 192 | 2.35 | 1.648 | 1.736 | 1.600 | 1.437 |
| pedit-1 | 192 | 1.55 | 1.255 | 1.282 | 0.912 | 1.028 |
| pedit-2 | 192 | 1.25 | 1.142 | 1.173 | 1.298 | 1.133 |
| pedit-3 | 183 | 1.38 | 1.106 | 1.212 | 1.232 | 1.278 |
| pprose-1 | 192 | 0.69 | 0.992 | 0.937 | 0.667 | 0.902 |
| pprose-2 | 192 | 1.01 | 1.140 | 1.066 | 0.928 | 1.053 |
| pprose-3 | 174 | 1.07 | 1.205 | 1.117 | 1.199 | 1.049 |

## Reading

- **The host decided as much as the method did.** An SGLang server (`jev-latest`), a reranker and a 2B draft server
  belonging to other work stayed up; the SGLang scheduler was at 90-100% of a core every time it was sampled, and
  its GPU allocation grew from 49 GB before run 1 to 59 GB during run 2. The stock legs ran first and last and held
  67-68 tok/s in both runs. The A and B legs ran between them and did not: 5 prompt-legs under 50 tok/s in run 1,
  10 in run 2, in both arms (run 2: pprose-1 at 22.9 in B3, pedit-2 at 39.2 in A3). Leg B3 ran 65.23 tok/s in run 1
  where B1 and B4 ran 84.05 and 83.03 on identical work. So "managed/stock" compares a disturbed arm with undisturbed
  stock legs and reads low; "managed/plain" is the same-session comparison. Run 2's 0.946x against stock is that
  effect, not a slowdown of the method: its plain worker also ran 0.874x stock.
- **The least disturbed view puts the gain on this panel at about 1.2x.** Run 1's fastest legs give 1.212x, with
  plain and stock agreeing (69.7 and 68.9 tok/s), which the pooled figures do not. Run 2's give 1.138x: its B legs
  were disturbed on more prompts (preason-1's fastest B leg ran 101.9 tok/s against 123.2 in run 1 on the same
  tokens and the same accepted proposals).
- **It is not a win on every prompt.** pprose-1 (a 120-word descriptive paragraph) accepts 0.69 tokens per round and
  is slower with the drafter in every view of both runs (fastest leg 0.937x and 0.902x). pcode-3, preason-2,
  pprose-2 and pprose-3 gain 5% to 12% on their fastest legs.
- **Where the time goes.** Tuning trace on the held-out set, one resident worker (`dev/rounds-q8.json`,
  `rounds.py --stats`): a managed round with K = 0, 1, 2, 3 costs 15.0, 22.8, 26.2, 27.8 ms (draft + VERIFY) and
  yields 1.00, 1.76, 2.27, 2.55 tokens. Against plain decode at 14.3 ms per token a K = 3 round breaks even at
  about 1.9 tokens; pprose-1 gets 1.69.
- **A wider VERIFY would not have helped here.** In that trace 73% of rounds accept the first proposal, 49% two and
  33% all three. On its steady prompts a VERIFY row costs about 3 ms (hcode-1: 17.9, 20.8, 24.0 ms at K = 1, 2, 3,
  `dev/rounds-q8.out`). At that decay a fourth proposal would survive in about a fifth of rounds: about 14 ms per
  extra token, no better than plain decode. The limit on this target is the drafter's acceptance, not K = 3.
- **Without the 4-row submit the drafter is a loss.** Same trace with `LS_Q4_SPLIT_VERIFY=0`
  (`dev/rounds-nosplit.json`), taken after run 1 on the same shared host: IDs still identical, 20.4 ms per token at
  K = 3 and 36.9 ms at K = 0 (per-prompt K = 0 means range 21-52 ms), against 10.9 and 15.0 with it. That is why the
  worker now asks for split VERIFY by itself when a drafter is attached.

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
`receipt.json` from `rows.json`, `reference.json` and `meta.json`. The receipts here were rebuilt at the PR head,
which added `median_leg_speedup`, `fastest_leg_speedup`, `fastest_leg` and `legs_tok_s` and changed no other field.
`rows.json` and `reference.json` were rewritten one row per line; the data is the same.

## Not checked

- No quiet-host run of this panel. Both runs shared the GPU, and run-to-run spread (1.08x to 1.19x pooled) is the
  host, not the method: the token streams and acceptance counts of the two runs are identical.
- One host and one target on the panel. The RTX 5060 Ti, where a 4-row VERIFY costs 2.3x a plain step instead of
  1.6x, was not run.
- The base Qwen4-35B-A3B as the target. Both targets on this host are merges or fine-tunes, and the drafter was
  trained on the base model's hidden states. Whether the base model accepts more is not measured.
- Sampling. Every leg is greedy.
- A policy that stops drafting when acceptance is low. The door drafts with K = 3 except after two rounds with
  nothing accepted, which is what lets pprose-1 lose.
