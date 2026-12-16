# Managed decode with DFlash2 on the base Qwen4-35B-A3B, 12-prompt panel, DGX Spark GB10, co-tenant SGLang stopped

Result: **every leg returned stock llama-server's token IDs (84 of 84 in each panel)**, with no `LS_*` flag set, and
the default managed path ran **1.373x the plain worker and 1.342x stock llama-server**, pooled over two ABBA pairs.

| Panel (`run-plain/receipt.json`) | tok/s |
|---|---:|
| Stock llama-server (S1, S2) | 53.46 |
| Plain worker, no drafter (A1, A2) | 52.26 |
| Managed decode, DFlash2, default (B1, B2) | **71.76** |
| Managed/plain, pooled | **1.373** (pairs 1.365, 1.381) |
| Managed/stock, pooled | **1.342** |
| Managed/plain over each prompt's fastest leg | 1.354 (stock 55.94, plain 55.00, managed 74.48) |
| Slowest prompt, managed/plain | 1.048 (pcode-3) |

#94 measured 1.08x to 1.19x on a merged target with SGLang up. Two things changed: the target is the base model the
drafter was trained on (accepted per round 1.43 here against 1.31 on the merge), and SGLang was stopped for the
window. The plain worker here runs as fast as stock (0.98x); in #94 it ran 0.87x to 0.95x.

## Setup

- Hardware: NVIDIA GB10 (DGX Spark), unified memory, full offload 42/42.
- Target: Qwen4-35B-A3B `UD-Q4_K_M`, two GGUF shards (`model.sha256`), the base model, copied from the host's model
  disk to NVMe before the runs.
- Drafter: `dflash2-Q8_0.gguf`, the public Qwen4-35B-A3B DFlash2 drafter of #94, sha256 `1e439e77...704a`.
- Code: llama.cpp `fb8774a7` + `layer-splice/native/llama-cuda-verify.patch` (with #95's dense split) and
  `llama-common`; a clean `fb8774a7` tree for stock `llama-server`. Binary hashes: `runtime.sha256`. The runs were
  made at `f9c6fb5`, this branch before its rebase onto main; the rebase brought #77, #97, #99 to #105,
  which change the OpenAI door (`door.zig`, `engine_door.zig`, `ls_tokenizer.cpp`), serve, tools and receipts, and
  not the worker, the verify patch, `ls_managed.h` or `driver.zig`, the loop the panel drives.
- Panel: `../2026-12-15-gb10-dflash2-managed-decode/panel-prompts.json`, the 12 prompts of #94 (3 coding, 3
  reasoning, 3 editing, 3 prose). Greedy, chat template, up to 192 tokens, stop at end of generation. The panel was
  not used to choose any constant of the door (`replay.py`, `tuning-prose.json` and the held-out set were).
- Arms (`panel.py` over `../2026-12-15-gb10-dflash2-managed-decode/abba.py`), order `S0 S1 A1 B1 B2 A2 S2`, a
  fresh worker per prompt:
  - **S** stock `llama-server`. `S0` is the reference and is not timed.
  - **A** `ls-worker-llamacpp` with no drafter, `splice-core drive --metacontroller off`.
  - **B** the same binary with the DFlash2 drafter, `splice-core drive --managed-decode --spec-k 4`: the door's
    default ceiling, and its reflex deciding each round whether to draft.
- Per leg the driver requires the GB10 with 42/42 layers offloaded; on B the worker's own
  `Qwen4 split VERIFY calibration rows=0 rollbacks=0 (0 = exact) -> on`, `verify_limit=4` and
  `in-worker drafter admitted`; on A none of those and `verify_limit=1`; and the reference's token IDs.
- Host: `window.sh` held the exclusive GPU lock, stopped the co-tenant SGLang container for the window
  (11:22:54Z to 12:08:45Z, `run.log`) and brought it back through `sglang-start.sh`. Three llama.cpp servers of other
  work stayed loaded (a reranker, a 2B draft server and a 27B chat server); `residents.log` samples them every 5 s.
  The reranker was busy in 28 samples, 16 of them during the main panel; the 1-minute load average ran 6.5 to 8.5
  on 20 cores from other CPU work. The card read 0 % utilization before the window.

## Gates

| Gate | Result |
|---|---|
| `test_cuda_verify` plain / `--ngram8` / `--resident` on this target | 36/36, 176/176, 176/176 rows + 16/16 rollbacks bit-identical (`exact*.log`) |
| `test_managed_live.py`, K = 7 with `--draft-chain`: drafter-free serial worker vs MANAGED, K = 0, plain, rollback, `drive`, door | PASS, 3 prompts x 128 raw IDs (`managed-live.log`) |
| Every panel leg equals the stock greedy reference | **84/84** (`run-plain`) and **84/84** (`run-fixed`). pedit-3 ends at 186 or 187 tokens: a `drive` leg stops before the end-of-generation token that stock returns |
| Admission: target logits bitwise identical with the drafter attached | required on every B leg by the driver |

`exact*.log` have the loader's `create_tensor` and `llama_graph_n_input_tensors` lines removed; `$HOME` and `$R` (the
run directory) stand for local paths in every file here. Nothing else was edited.

## Numbers

Pooled is tokens over decode seconds; managed/plain is the seconds of the A legs over the seconds of the B legs, as
fixed in `abba.py`. Acceptance: 2688 of 5556 offered proposals in 1886 rounds, 1.43 accepted and 2.43 target tokens
per round. Leg tok/s: S0 53.61, S1 52.59, A1 52.91, B1 72.21, B2 71.32, A2 51.62, S2 54.35.

| Domain | Plain tok/s | Managed tok/s | Managed/plain | Accepted per round |
|---|---:|---:|---:|---:|
| coding | 50.49 | 69.18 | 1.370 | 1.41 |
| reasoning | 55.02 | 81.08 | 1.473 | 1.88 |
| editing | 53.23 | 77.78 | 1.461 | 1.59 |
| prose | 50.58 | 62.17 | 1.229 | 1.00 |

| Prompt | Tokens | Accepted per round | Stock tok/s | Plain tok/s | Managed tok/s | Managed/plain | Fastest leg |
|---|---:|---:|---:|---:|---:|---:|---:|
| pcode-1 | 192 | 1.45 | 55.03 | 44.02 | 73.93 | 1.679 | 1.371 |
| pcode-2 | 192 | 1.65 | 55.07 | 54.22 | 80.54 | 1.485 | 1.486 |
| pcode-3 | 192 | 1.17 | 55.49 | 54.78 | 57.39 | 1.048 | 1.205 |
| preason-1 | 192 | 2.18 | 55.46 | 54.97 | 76.95 | 1.400 | 1.770 |
| preason-2 | 192 | 1.39 | 55.65 | 54.94 | 72.11 | 1.313 | 1.324 |
| preason-3 | 192 | 2.24 | 46.79 | 55.17 | 98.61 | 1.787 | 1.803 |
| pedit-1 | 192 | 1.94 | 48.11 | 54.39 | 87.85 | 1.615 | 1.620 |
| pedit-2 | 192 | 1.33 | 56.16 | 55.09 | 70.67 | 1.283 | 1.291 |
| pedit-3 | 186 | 1.58 | 47.36 | 50.37 | 76.69 | 1.522 | 1.397 |
| pprose-1 | 192 | 0.95 | 56.52 | 43.46 | 61.69 | 1.419 | 1.125 |
| pprose-2 | 192 | 0.99 | 56.48 | 54.83 | 61.41 | 1.120 | 1.127 |
| pprose-3 | 192 | 1.05 | 56.42 | 55.35 | 63.46 | 1.147 | 1.146 |

Every prompt gains in every view; the prose prompt that lost with the drafter in #94 (pprose-1) gains 1.13x on its
fastest legs. The plain arm was disturbed on two prompts (pcode-1 and pprose-1 pooled at about 44 tok/s against about 55
for the others), which is why the fastest-leg figure, 1.354x, is the one to quote for the method.

### The reflex against a fixed ceiling (`run-fixed`)

The same panel with arm A replaced by the managed worker with `LS_MANAGED_REFLEX=0` (draft at the ceiling every
round): managed default 71.81 tok/s against fixed 71.69, **1.002x** (pairs 0.954, 1.049). On this panel the drafter
pays on every prompt, so the reflex should change little, and it drafted in almost the same rounds: over both legs,
1848 of 1900 rounds drafted against 1870 of 1882 at the fixed ceiling, 2674 against 2692 accepted proposals. The
one prompt where it skipped more is pedit-2 (150 of 178 rounds drafted against 162 of 164, 0.98x on time). One
prompt reads 0.71x (pprose-3) with the same rounds in both arms (186 and 184, 182 drafted each): its two B legs took
8.23 s together where its A legs took 5.85 s, and the same B arm ran it in 6.05 s in `run-plain`. That is the host,
not a different decision.

### Fixed K on the panel (`run-plain/sweep*`, one resident worker, IDs checked against the reference)

| K | Rounds | ms per round (draft + VERIFY) | Tokens per round | tok/s |
|---:|---:|---:|---:|---:|
| 0 | 2286 | 18.18 | 1.00 | 55.0 |
| 3 | 940 | 31.75 | 2.43 | 76.6 |
| 4 | 897 | 35.84 | 2.55 | 71.1 |
| 6 | 853 | 37.51 | 2.68 | 71.4 |
| 8 | 844 | 37.04 | 2.71 | 73.1 |

K = 3 is the fastest fixed width on this panel (1.39x K = 0); the door's default ceiling of 4 gives up about 7 %
of that. Beyond K = 3 a proposal survives in under 30 % of rounds and the VERIFY block costs more than it returns.

## An earlier window that did not finish

`window.sh` ran this panel once before, at 10:44Z, while about 10 GB of another job's file pages sat under writeback
to a network share. Leg B2 took 80 s to start its first prompt and its second timed out in the drive, so the panel
stopped; nothing from it is used. Its exact and live steps passed (36/36, 176/176, 176/176, 16/16; 3 x 128 IDs).

## Reproduce

On a GB10 with the two target shards and the drafter: zig 0.17.1, `../2026-12-15-gb10-dflash2-managed-decode/build.sh`
with `R` set, then `R=<run dir> DRAFT=<dflash2-Q8_0.gguf> window.sh 600 bash run.sh` (steps `exact live panel fixed
sweep`). `R=<run dir> panel.py --summarize DIR` rebuilds `receipt.json` from `rows.json`, `reference.json` and
`meta.json`.

## Not checked

- A host with nothing else on the card. SGLang was stopped; three llama.cpp servers and other CPU work were not.
- More than two pairs. The run-to-run spread on this host is a few percent (pairs 1.365 and 1.381).
- Sampling. Every leg is greedy.
- Other GPUs with this target. The RTX 5060 Ti runs of the same drafter are #101.
