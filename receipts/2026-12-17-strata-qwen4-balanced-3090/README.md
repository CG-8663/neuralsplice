# Strata on the RTX 3090: verify-window cost (Qwen4-35B-A3B Balanced). Native MTP not measured.

Engine: Strata `strata-q4-lite` 0.1.75.2, built from the public fork at commit `338552fa4` for `sm_86`
(CUDA 12.0.140, GCC 12 as the host compiler, vendored zstd). Card: RTX 3090, 24 GB, driver-side free memory
21,891 MiB at start (another resident process held about 1.9 GiB). Model: the Balanced build with the MTP sidecar
and the PLE-Q4 table, all from the public `strata-engine/Qwen4-35B-A3B-Strata` repository. The three files'
SHA-256 match the repository's published `SHA256SUMS.txt` (`sha256sum -c` OK on all three; Balanced is
22,636,199,936 bytes, the published size).

## Files

- `bench-window.log`: `--bench-window 1,2,3,4,5,6,8 --reps 20` on the 74-token prompt `pcode-1`, exit code 0.
  This is the measurement the paper pins (`STRATAWIN3090`).
- `panel-k1-ABORTED.log`: the first native-MTP panel (`--spec 1`, 12 prompts), stopped by hand after 8 of the 12
  prompts. It is kept as evidence for the limit below. It is not pinned and its tok/s are not a result.

Paths in the logs are replaced (`$WORK`, `$PACKS`, `$HOME`); nothing else was edited.

## Result

Experts on the card: 17,414 of 18,640 MiB (91.8 %), the rest in pinned RAM (841 of 10,240 experts); the engine's
usage tracker reports 0 drive reads of experts. Trunk 2.77 GiB, experts 18.20 GiB.

Window cost (ms): plain 8.170, N=2 10.850, N=3 12.561, N=4 14.810, N=5 16.165, N=6 17.855, N=8 22.480
(N=1 "not available" in this engine; the plain step is the N=1 figure).

In plain steps: 1.33 / 1.54 / 1.81 / 1.98 / 2.19 / 2.75 for N = 2..8. The paper section derives the line and its
residual from the pinned log. Against the all-resident Compact build on the 5060 Ti
(`../2026-12-17-strata-qwen4-compact-5060ti/`): the 3090 plain step is shorter (8.17 against 10.02 ms) and the
window curve has a similar shape. Two things differ at once (card and build, with 91.8 % against 100 % of the
experts resident), so this is a second data point, not a replication and not an isolated comparison.

## Limits

- **No MTP speedup is reported for this card.** In the aborted panel the plain-decode baseline ran at 5.8 to
  15.8 tok/s per prompt, while this engine's window run gives a plain step of 8.17 ms (about 122 tok/s). The
  speculative leg ran at about 141 tok/s on the prompts it reached. A ratio of those two would be 10 to 20 times
  and would be a measurement artifact, not a speedup, so the run was stopped.
- Cause of the slow baseline: not proven. The logs show the 10.7 GiB PLE table could not be locked in RAM
  (`RLIMIT_MEMLOCK` allows 7.8 GiB) and its rows are read from the drive through the page cache. The engine runs
  each prompt plain first and then speculatively over the same token ids, so the plain leg would pay cold reads
  that the speculative leg then finds warm. That fits the numbers but was not tested. A re-run that reads the PLE
  table into the page cache first would test it.
- One card, one run of the window benchmark, 20 windows per width. The window curve is an isolated
  microbenchmark with greedy continuation of one prompt.
- This is Strata's own engine. No NeuralSplice worker took part: there is no managed-decode figure from this
  card, and the engines table is unchanged.
