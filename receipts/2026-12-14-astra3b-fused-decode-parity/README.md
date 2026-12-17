# ASTRA-3b (agent) — fused multi-row q4_K repack GEMV: bit-exact merged decode on CPU

Verdict: **full-ID parity observed on all tested panels** — the fused
decode path produced token IDs identical to untouched stock serial on every
leg run (44/44), while keeping merged decode ubatches at width 4. No
general deterministic guarantee is claimed beyond the panels exercised.
Paired same-work timing (n=3 reps — insufficient to establish equivalence):
fused np4 group-wall median **4.062s vs untouched stock np4 3.577s
(+13.6%)**, p95/token 32ms vs 23ms. An earlier 1.47x claim is withdrawn —
it came from unpaired, buffered-average methodology.

## Stack

- llama-fork `97523346a` + the patches in `patches.md`; `llama-server`
  cmake build, AVX2 x86 host, `-c 4096 -t 8 -b/-ub 128 -ngl 0`.
- Model: Qwen3-0.6B Q4_K_M (GGUF).
- Untouched stock binary built from a clean worktree at the same HEAD —
  used for BOTH the np1 serial denominator and the stock np4 comparator.
- Server flag `LLAMA_FUSED_DECODE` (default on in the patch);
  `LLAMA_FUSED_DECODE=0` restores the non-fused dispatch.

## Mechanism

Three pieces, each forced by a falsifier finding:

1. **Fused kernel** (repack.cpp): for MUL_MAT nodes flagged at graph-build
   time (`op_params[0]`), one repack GEMV call covers all rows of the merged
   decode ubatch at once instead of per-row dispatch. Flagged ops quantize
   their activations **per row** with the same `from_float` path serial
   uses — production group-quantization emits interleaved `block_q8_Kx4`
   with *different values* (ndiff=4017 vs per-row), so the group path can
   never be bit-equal; per-row q8 is required and sufficient.
2. **Per-row phase plumbing** (llama-ext.h, llama-batch.{h,cpp},
   common.{h,cpp}, server-context.cpp, llama-context.cpp): the server marks
   every batch row as decode(1) vs non-decode(2); the flag fires only when
   `ubatch.phase` exists, `n_seqs_unq == n_tokens` (distinct seqs), and
   every row is proven decode. `n_seq_tokens` alone is NOT sufficient —
   under `split_simple` a leftover prefill token also reads as
   "1-token-per-seq".
3. **Chunk-boundary preservation** (server-context.cpp + llama-kv-cache.cpp):
   (a) the scheduler shreds any ubatch containing non-decode rows into
   per-seq serial-shape ubatches (gate above the `n_stream==1` branch);
   (b) the shared batch fill caps each slot's prefill contribution at its
   own `n_ubatch` boundary — previously a prompt was truncated wherever
   shared space ran out, producing 125/126/127-token chunks whose GEMM
   shape differs from serial's 128-aligned chunks.

## Parity results (manifest.json sha256 bc9c237f, raw ids/stop/trunc per leg)

Independent recount by agent of an earlier copy: fused 44/44 exact,
patched-np1 20/20, shard 12/12. Stop-word finish path exercised
(`stop=["."]` → `stop=word`, 4/4 fused + 4/4 stock identical). No natural
EOS obtainable: Qwen3-0.6B greedy never emits `eos` under `n_predict=256`
on any tested prompt — all such legs end `stop=limit`.

| arm | legs IDENTICAL vs untouched serial |
|---|---|
| fused np4 (distinct/shared/rev x2, edge ub-1/ub/ub+1, edge2, eos-256, stagger, stopw) | **44/44** |
| patched np1 vs untouched np1 | 20/20 |
| seq-shard np4 | 12/12 |
| patched np4 `LLAMA_FUSED_DECODE=0` (kill switch) | 7/20 in-run; **intermittent, see below** |

## Paired performance (perf/ legs in manifest.json — one monotonic group
clock, streamed chunks, raw per-token arrays, warmed reps r0-r2, same-work
4x64-token DISTINCT panel)

| arm | group_wall (s, 3 reps, sorted) | median | med TTFT | p95 per-token |
|---|---|---|---|---|
| untouched stock np4 | 3.4705 / 3.577 / 4.0172 | **3.577** | 1705 ms | 23 ms |
| fused np4 | 3.9206 / 4.062 / 5.0429 | **4.062 (+13.6%)** | 1718 ms | 32 ms |
| patched np4 kill-switch | 3.6849 / 4.3796 / 6.1978 | 4.3796 | 2065 ms | 36 ms |
| seq-shard np4 | 5.6176 / 7.3678 / 11.9707 | 7.3678 | 3281 ms | 66 ms |
| stock np1 serial | 3.266 / 3.7473 / 6.3437 | 3.75 | 1967 ms | 33 ms |

**No speedup claim.** n=3 reps is insufficient to establish equivalence;
the observed medians show fused ~13.6% *slower* on group wall and 9ms worse
on per-token p95. The kernel microbench (~1.9x on the isolated op) does not
transfer to server wall — the fused path is not the wall bottleneck at
width 4 on this host/model.

## Stock-par4 divergence: intermittency observed, cause not proven

- falsify3's kill-switch arm diverged 13/20 legs in-run, but the same arm
  re-run plus the **untouched** stock np4 binary produced output identical
  to serial on every panel across 9+ reps (streamed and non-streamed).
- Historical falsify runs DID show deterministic pos-0 flips on the
  DISTINCT panel. The divergence is therefore **intermittent**: observed in
  some runs, absent in others. The cause is **not proven** — timing
  dependence (batching interleave) is a hypothesis, not an established
  mechanism.
- Accordingly, parity here is claimed only as **observed on these panels**;
  no general deterministic guarantee is asserted, and the fused path is not
  presented as repairing a stable stock defect.

## Failure history (kept per agent)

- v1 fused kernel read `block_q8_Kx4` interleaved activations as contiguous
  `block_q8_K` — wrote garbage (5e30). Caught by probe4's per-seq node
  bisect AFTER the GGML_FUSED_VERIFY tool gave a false 2534/2534 clean
  (verify itself had a ref-stride bug comparing unwritten memory).
  `FUSED-VERIFY-RESULT.md` is marked SUPERSEDED.
- v1 flag gate keyed on `n_seq_tokens==1` — intermittent pos-0 flips when
  a leftover prefill token rode a merged "decode" ubatch.
- v1 chunk fix sharded prefill at the allocr only — server-side fill still
  truncated prompts mid-chunk (125/126/127) → deterministic pos-0 flips in
  fused AND stock.

## Files

- `manifest.json` — all parity + perf legs, raw token ids/stop/trunc +
  per-chunk monotonic timestamps, both sides of every comparison.
- `serial-and-perf.json` — serial baselines + earlier perf_row numbers
  (superseded by the paired `perf/` legs).
- `patches.md` — the complete working-tree diff vs `97523346a` (743 lines,
  14 files; includes the earlier-receipted `GGML_USE_REF` gate and barrier
  spin-then-yield hunk so the patch reproduces the tested binary exactly).
- `falsify3.py`, `fperf.py`, `stopw_run.py` — drivers.
- `probe4.cpp` — per-seq node-hash bisect (decode graph bit-equal proof).
- `srv4-phase2.log` — ubatch-shape log: prefills `n_seqs=1`, decode merged
  `n_tokens=4 n_seqs=4 n_seq_tokens=1`.
- `FUSED-VERIFY-RESULT.md` — SUPERSEDED failure history.
- `detent-evidence-sha256.txt` — file digests.
