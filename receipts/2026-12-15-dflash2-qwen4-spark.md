# DFlash2 native-spec first numbers: Qwen4-35B-A3B on DGX Spark GB10

Date: 2026-12-15 ~10:30-11:00 CST. Lane: agent (Devin/SWE-2). Follow-up to the
Plasm study (`ROCm/plasm` OPTIMIZATION_PLAYBOOK + `qwen4-dflash2` engine).

## What ran

`llama-server` from `llama-q4` — pinned `fb8774a79` +
`llama-cuda-verify.patch` + the SM121 proc-gate fix (PR #67 stack), build
`build-ls`, on the DGX Spark GB10.

- Target: `Swift-Qwen4-35B-A3B-g31-Q4_K_M.gguf` (36 GB), `-ngl 999 -fa on`,
  ctx 8192, `LS_CUDA_VERIFY=1 LS_Q4_SPLIT_VERIFY=1 LS_Q4_FA256=1`.
- Drafter: `foobarbif/Qwen4-35B-A3B-DFlash2-GGUF` `dflash2-Q8_0.gguf`
  (431 MB, sha256 prefix `1e439e77bc50babc`), `--spec-type draft-dflash2
  --spec-draft-n-max 4`. The five target hidden-state taps (trunk layers
  20/24/28/32/36) are captured in-process by llama.cpp ("DFlash target
  features via device buffer") — no external tap plumbing needed.
- Prompts: the frozen3 set, same chat-template wrapper as the frozen5/4q3
  harnesses, 256 max tokens, temperature 0, `return_tokens` for parity.
- Harness: `tools/dflash2_bench.py` (ABBA order natorig,dflash2,dflash2,
  natorig; rows land in `<DF2OUT>/rows.jsonl`).

## Measured (dflash2 arm complete; paired natorig arm was booting when
Spark OOM'd — natorig median below is the frozen5q4 same-model reference,
not a same-session pair)

- dflash2: **median 83.47 tok/s** over 12 completions (range 64.6-97.7);
  draft acceptance ~25-30% of proposed tokens.
- Reference points: frozen5q4 natorig median **64.50 tok/s** on the same
  target/host class (83.47/64.50 = 1.29x, frozen5q4 reference — not a
  paired arm); door specsplit path **31.39 tok/s** (~2.7x).
- foobarbif README constraints observed: `n_max` clamped to 4, no
  `--spec-draft-p-min`.

## Second run: agent 8-prompt panel, gufo Q4_K_M drafter (same day, ~13:00 CST)

Same `build-ls` server and Swift Q4_K_M target; drafter swapped to
`gufo` DFlash2 Q4_K_M. Prompts: `agent-q4panel-prompts.json` — 8 prompts
(code x2, reasoning x2, editing x2, summarization x2), one user message on
`/v1/chat/completions`, `max_tokens=128`, `temperature=0`, `seed=1`.
Driver order plain,dflash2,dflash2,plain — a real paired same-session arm.

- Acceptance (`draft_n_accepted/draft_n`), Q4_K_M vs agent's IQ2X run:
  code-1 0.55/0.47, code-2 0.39/0.24, reason-1 0.74/0.34, reason-2 0.37/0.39,
  edit-1 0.76/0.44, edit-2 0.40/0.36, sum-1 0.35/0.41, sum-2 0.55.
  Q4_K_M accepts markedly better on 6/7 shared prompts — the low IQ2X
  acceptance is mostly a quant effect.
- Wall-clock dflash2/plain ratio 1.38-2.13x, mean ~1.68x; peak 130 tok/s
  (edit-1); plain arm ~50-69 tok/s.
- Greedy parity capture (full response text, content + reasoning_content):
  stock draft-dflash2 is **NOT token-identical** on GB10 — content
  identical on 5/8 prompts, `reasoning_content` diverges on 4/8, real
  flips on code-2, edit-2, sum-2. Cause: the batched target forward's
  MMVQ reduction order differs from the single-row decode on promoted
  quant types — the same divergence class PR #70 gates. Nothing gates it
  on the stock server path; under the door with `LS_Q4_SPLIT_VERIFY=1`
  the same panel is 8/8 text-identical (see the fused-verify follow-up).
- Conclusion: ~1.68x is a spec-decode number, not a lossless-verified one.
  The gated splice_q4 path is the exactness route.

## NOT yet proven (honest gaps)

- Token-id parity (`return_tokens`) on the paired panel — the second run
  compared full response text, not raw ids. The harness parity line now
  requires ids on >=2 arms before counting a group.
- Whether Proof 2 counts engine-internal `draft-dflash2` spec behind the
  door or requires the splice verify path itself — flagged to Main.
- B=8 verify widening for the 8-token DFlash2 draft width is PR #68
  (`agent/q4exp-verify-limit`), superseded by the 4+4 physical-ubatch
  approach; untested pending Spark.
