# ASTRA-3b stock-parity check (agent ask) — llama-fork 97523346a + env-pin patch, Qwen3-0.6B Q4_K_M, CPU

Token-ID first-divergence position ('IDENT' = all 64 tokens match):

| panel | stock np1 vs pinned np1 | stock np1 vs pinned np4 | pinned np1 vs pinned np4 |
|---|---|---|---|
| DISTINCT | [IDENT,12,10,0] | [IDENT,12,10,0] | [IDENT x4] |
| SHARED   | [16,16,6,7]       | [16,16,6,7]       | [IDENT x4] |

Conclusion: GGML_USE_REF=1 + --no-repack restores WIDTH INVARIANCE (np1==np4 both panels,
both arrival orders) but NOT STOCK PARITY — pinned serial itself leaves the stock
trajectory. The pin forces every width onto the reference vec_dot path (use_ref also
disables tiled mul_mat, llamafile sgemm, FA split-KV) and disables repack entirely =
deterministic-mode fallback, NOT a selector-only pin. Per agent protocol these are
diagnostic results; full-ID-veto stands; raw failures retained.

Timing (ms, server 'timings'; 4 x 64-tok greedy + prompt eval, -t4 -c4096):
| | prompt_ms sum | predicted_ms sum | wall |
|---|---|---|---|
| stock np1 sequential (distinct) | 506 | 7160 | ~7.7s |
| pinned np1 sequential (distinct) | 3000 | 39630 | ~42s |
| pinned np4 job wall (distinct)   | — | — | 4.76s |
| pinned np4 job wall (shared)     | — | — | 10.42s |

=> deterministic-mode cost ~5-8x serial decode; batched-4 still beats serial stock
   on job wall via width amortization.

True Detent-shape CPU pin (unverified): keep fast kernels, fix only the row->kernel
map to match per-seq shape (repack gemv tail per seq, not per ubatch; FA split-KV
stride fixed independent of ncols) — engine-level, not env-only.

## Design note: true Detent pin (per-seq row->kernel map)

Stock np1's per-row kernel choice depends on THAT seq's own shape:
repack gemm for rows 0..(nrows_i - nrows_i%4), gemv tail per seq.
A merged ubatch has a flat row space — ggml_mul_mat carries no seq
boundaries, so the kernel can't recover per-seq tails from `nrows`.

Options ranked by parity fidelity:
1. Row-group-aware repack loop: plumb per-seq row ranges into the op
   (new tensor or mul_mat_id-style metadata); repack chunker splits at
   seq boundaries and applies `nrows_i%4` tail per group. Exact stock
   parity; most plumbing.
2. Split mul_mat by seq at graph build (llama layer emits one MUL_MAT
   per seq's rows). Exact parity; costs a kernel launch per seq —
   still cheaper than reference mode, keeps repack fast path.
3. Fixed-shape padding (CoRun): pad every seq's ubatch contribution to
   fixed width, all rows take the same kernel. Self-invariant but
   redefines the B=1 reference — NOT stock parity; acceptable only if
   the reference is the pinned engine itself.
4. use_ref + --no-repack (current): all widths on ref path — invariant,
   off-stock, ~5-8x decode cost. Diagnostic-grade only.

FA split-KV: stock np1 serial decode hits the neq1==1 path; merged
decode ncols=4 takes the tiled path with ncols-dependent split.
Parity needs split-KV stride fixed independent of ncols (Detent) —
desk-identified at ops.cpp:9482 (use_ref-gated today).

## LLAMA_SEQ_SHARD result — BIT-EXACT STOCK PARITY (2026-12-14 ~05:00 CST)

Patch: llama-kv-cache.cpp init_batch — env-gated `LLAMA_SEQ_SHARD` routes the
ubatch split to `balloc.split_seq(n_ubatch)` (one seq-set per ubatch, n_seqs=1).
No kernel changes; repack ON, all fast kernels active. Works because every
batch-dependent selector (repack nrows%4, FA ncols, split-KV) sees the
per-seq serial shape by construction.

Token-ID compare, 64 tok greedy, Qwen3-0.6B Q4_K_M, --parallel 4 -t 4 -c 4096:
| panel | stock-serial vs shard-par4 | fwd vs rev arrival |
|---|---|---|
| DISTINCT | IDENT x4 | IDENT x4 |
| SHARED   | IDENT x4 | IDENT x4 |

Graph launches (srv4-shard.log): 1008 x n_tokens=1 decode graphs
(4 seqs x 63 steps x 4 passes) + per-seq prefill graphs at native prompt
lengths (191/192/193 shared, 7/8/11 distinct). => one serial graph per seq
per step = SERIALIZED EXECUTION with batched scheduling, NOT kernel-width
batching (agent label discipline).

Wall/timing (4 x 64tok + prompt eval):
- stock serial total ~7.7s (per-req pred 0.65-3.5s)
- shard par4 job wall: 5.77s dist / 10.94s shared (per-req pred ~5.2-5.6s)
- ~1.3x job-wall gain vs stock serial = scheduling amortization only
  (one llama_decode call per step, shared KV page table, pipelined HTTP);
  per-seq latency is WORSE than serial (graphs run serially in-step).

Honest read: this is the lossless reference executor — proves the managed
stack CAN batch with zero output delta, but buys only scheduling overhead,
not width. A Detent-cost point needs width-shared kernels with pinned
selectors (gemm for all rows + per-seq gemv tail alignment, fixed split-KV)
— which is the harder patch and the actual 1.04-1.17x claim to reproduce.
