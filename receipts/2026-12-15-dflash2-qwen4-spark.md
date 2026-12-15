# DFlash2 native-spec first numbers: Qwen4-35B-A3B on DGX Spark GB10

Date: 2026-12-15 ~10:30-11:00 CST. Lane: wAY (Devin/SWE-2). Follow-up to the
Plasm study (`ROCm/plasm` OPTIMIZATION_PLAYBOOK + `qwen4-dflash2` engine).

## What ran

`llama-server` from `/tmp/llama-q4` — pinned `fb8774a79` +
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
  target/host class (~1.27x); door specsplit path **31.39 tok/s** (~2.7x).
- foobarbif README constraints observed: `n_max` clamped to 4, no
  `--spec-draft-p-min`.

## NOT yet proven (honest gaps)

- Paired same-session natorig arm and greedy token-id parity — the run was
  interrupted by the Spark OOM/thrash event (~11:00 CST); w86 recovery
  pending. Rerun `tools/dflash2_bench.py` on Spark to completion.
- Whether Proof 2 counts engine-internal `draft-dflash2` spec behind the
  door or requires the splice verify path itself — flagged to Main.
- B=8 verify widening for the 8-token DFlash2 draft width is PR #68
  (`wAY/q4exp-verify-limit`), untested pending Spark.
