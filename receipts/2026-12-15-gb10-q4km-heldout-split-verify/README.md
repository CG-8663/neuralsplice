# Managed Qwen4 split VERIFY, held-out panel, Q4_K_M on DGX Spark GB10

Result: **the default-on bar fails.** Every leg matched stock llama-server's greedy tokens (72/72; see Gates), and the exactness
trio passed, but pooled held-out speed is **0.996x** plain (bar 1.05x) and three prompts are under 0.97x. Split VERIFY
stays opt-in.

## Setup

- Hardware: NVIDIA GB10 (DGX Spark), CUDA cc 12.1, unified memory, full offload 42/42. Inside the patch's admission
  range (`ggml_cuda_splice_q4_v1` is exported for cc in [Blackwell, Rubin)).
- Model: `cos401-qwen4-35b-jwcore-r13-Q4_K_M.gguf`, sha256 in `model.sha256`.
- Code: neuralsplice main `c57d0b8`. Verify tree: clean llama.cpp `fb8774a7` + `layer-splice/native/llama-cuda-verify.patch`
  only (the AGENTS.md "Blackwell verification" recipe), CUDA arch 121. `ls-worker-llamacpp` and `test_cuda_verify` from
  `make`, splice-core `zig build -Doptimize=ReleaseFast` with zig 0.17.1. Reference: a separate clean `fb8774a7`
  `llama-server`. Build: `build.sh` (+ `zig-fetch.sh`); hashes of every runtime binary: `runtime.sha256` (`$R` is the
  run directory).
- Prompts: the held-out set of `receipts/2026-12-14-rtx5060ti-qwen4-split-verify/heldout-prompts.json`, unchanged.
  Greedy, chat template, up to 128 tokens, `--stop-on-eog`.
- Arms, same worker and splice-core binaries: **A** `--metacontroller off`, flag unset (today's default; worker logs
  `verify_limit=1`, no calibration). **B** `--metacontroller online --meta-max-k 3` with `LS_Q4_SPLIT_VERIFY=1` (worker
  logs `calibration rows=0 rollbacks=0 -> on`, `verify_limit=4`). **C** plain decode with the flag set, one leg.
  Order C1 A1 B1 B2 A2 A3 B3 B4 A4, all 8 prompts per leg. The driver (`abba.py`) asserts the device, the CUDA0
  buffers, each arm's admission line, and token identity to the stock reference on every leg.
- Preregistered in the lab notebook before the run, with two logged amendments that changed no gate, arm or prompt:
  zig 0.17.0 on the host was replaced by the pinned 0.17.1, and the reference server got `-lv 4` because stock
  fb8774a7 does not log its device and offload lines at default verbosity (the driver's GPU check needs them).

## Gates

| Gate | Result |
|---|---|
| `test_cuda_verify` plain / `--ngram8` / `--resident` | 36/36, 176/176, 176/176 + 16/16 rollbacks (`exact*.log`) |
| Every leg matches the stock greedy reference | 72/72 (`heldout-rows.json` vs `heldout-reference.json`): 36 exactly; 36 equal up to stock's trailing end-of-generation token 248046, which stock returns and the driver stops before (hedit-1, hedit-2, hsum-1, hsum-2) |
| Held-out pooled >= 1.05x | **0.996x** |
| Every held-out prompt >= 0.97x | **fails**: hcode-1 0.953, hcode-2 0.936, hsum-2 0.889 |

## Numbers (`summary.json`)

`summary.json` is written by `summarize.py` from `heldout-rows.json`, `heldout-reference.json`, `costs.log` and
`model.sha256` (`python3 summarize.py --check` confirms it). The SUMMARY line `abba.py` prints at the end of a run is
not used: `abba.py` is committed exactly as it ran, and its summary metadata strings were left over from the RTX 5060 Ti
driver it was adapted from.

Pairs (B/A): 1.039, 0.907, 1.022, 1.027. Plain 67.20 tok/s, split VERIFY 66.92 tok/s.

| Prompt | B/A | accepted/offered (B, 4 legs) |
|---|---|---|
| hcode-1 | 0.953 | 4/36 |
| hcode-2 | 0.936 | 36/48 |
| hreason-1 | 0.990 | 28/60 |
| hreason-2 | 0.974 | 0/24 |
| hedit-1 | 1.093 | 24/48 |
| hedit-2 | 1.387 | 140/156 |
| hsum-1 | 0.982 | 44/72 |
| hsum-2 | 0.889 | 28/60 |

Domains: coding 0.944, reasoning 0.982, editing 1.226, summarization 0.929.

Costs (`costs.log`, `verify-cost`, worker-matched: n_ctx 4096, 4 outputs per sequence, throwaway calibration; two
passes in reversed order), ms: plain step 13.70 / 13.64; split W1 13.73 / 13.70; W2 16.74 / 17.46; W3 31.23 / 21.67
(the first pass is an outlier); W4 21.51 / 21.58; 4,1 cycle 42.23 / 39.26. A 4-row VERIFY costs about 1.58x a plain
step here (2.3x on the RTX 5060 Ti), and the ring costs plain decode about 0.2% in the microbench.

## Reading

- This does not turn on noise. Pair 2 has two slow B legs (hcode-2 51.1 and hsum-2 42.1 tok/s against about 70 in
  the other legs) and A legs also dip (57-61 tok/s), so the host was not quiet. hcode-2 and hsum-2 miss the 0.97x bar
  only because of those pair-2 legs; hcode-1 loses in all four B legs. Without pair 2 the panel is still under the
  bar: pooled 1.029x, with hcode-1 0.956 and hreason-1 0.957 under 0.97x.
- The limit is drafting, not the kernel: verify is cheap on GB10, but history lookup offers little on most held-out
  prompts (hreason-2 accepted 0 of 24; hcode-1 4 of 36). Only hedit-2, which repeats its input, wins big.
- Replay cross-check with neuralsplice#77's `tools/verify_default_bar.py` and these costs (`--mono 13.67 --ver
  17.10,21.67,21.55`, switch 4.04-7.02 ms, ring tax 0.2-0.8%): held-out pooled 1.018-1.039x, FAIL in every setting.
  Hardware landed under the replay, consistent with its stated optimism.
- C1 vs A1 (adjacent legs): 0.971x. Per-prompt C/A ranges from 0.83 to 1.05, which is noise at one C leg; the
  microbench (0.2%) is the better ring-cost estimate.

## Host conditions

Shared host. For the run, Remnic's core llama-server, josh-voice and the 2B draft server were stopped (by lane agent) to
free memory; an sglang container (`jev-latest`) and a reranker stayed up. Their request load was not controlled.

## Reproduce

`zig-fetch.sh`, `build.sh`, then `run.sh` (exactness, costs, panel) on a GB10 with at least 36 GB available;
`panel-only.sh` reruns only the panel; `summarize.py` rebuilds `summary.json`. Scripts expect the run directory at
`$HOME/scratch/agent-q4ho` and the model under `$HOME/models/gguf`.

## Not checked

- No other GB10 or second session; the per-prompt numbers carry this one session's host noise.
- Drafting with a model drafter (DFlash2) is not part of the managed worker and was not measured here.
