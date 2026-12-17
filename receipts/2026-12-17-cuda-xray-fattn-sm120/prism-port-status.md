# PrismML llama-cuda-verify port: status, 2026-12-17 (incomplete; exactness gate refused)

Goal: a PrismML (PTQ1_0 `prism` branch) multi-x row for the NeuralSplice
multi-engine table: managed split VERIFY on an RTX 5060 Ti.

## What was built

- A 3-file adaptation of `llama-cuda-verify.patch` (`common.cuh`, `fattn.cu`,
  `ggml-cuda.cu`): fattn per-row partition, splice_mode plumbing, proc-address
  hooks. `bias_is_indexed` dropped (the prism tree has no indexed-bias
  concept). The Q4 `mmq-few.cu` hunks were skipped (dead for PTQ1_0).
- A 5-line `qwen4` pre-tokenizer entry (the prism tree knew the qwen4 arch but
  not its vocab pre-type, so it refused to load the Qwen4 model at all).
- Full CUDA builds: sm_86 (RTX 3090 host) and sm_120 (RTX 5060 Ti).
- A PrismML-linked `ls-worker-llamacpp` (verified by `ldd`: prism libs,
  CUDA0 device, 42/42 layers offloaded).

## What the panel showed (RTX 5060 Ti, 1 prompt, ngram-simple drafter)

- The stock prism CUDA server and the plain worker leg run clean on CUDA0.
- The managed leg's own startup calibration reported
  `Qwen4 split VERIFY calibration rows=18 rollbacks=-1 (0 = exact) -> off`:
  18 widened-batch logit rows differ from the single-row result, so the worker
  declined the split path. The exactness guard worked as designed; no managed
  speedup is claimed or measured.

## Why the port is incomplete (measured, not estimated)

`llama-cuda-verify.patch` spans 19 files; this port covers 3. Against the
prism tree, `git apply --check` of the remainder fails in 7 more files:
`ggml-cuda/mmvq.cu` (the batched-row GEMV kernels), `src/llama-context.cpp`
(the `LS_Q4_SPLIT_VERIFY` read and the n_outputs_all/physical-batch rule),
`src/llama-graph.{cpp,h}`, `src/llama-memory-recurrent.{cpp,h}` (the
recurrent-state rollback ring) and `src/models/delta-net-base.cpp`. Qwen4 is a
hybrid delta-net model, so ring rollback is on the exactness path. The fork
has diverged in exactly those files.

## State of the table cell

PrismML stays "parity proven, speed not measured" until those 7 files are
ported and the calibration reports `rows=0 rollbacks=0`. A correction to the
earlier hand-off note that called the 3-file adaptation a complete port: it
is not.
