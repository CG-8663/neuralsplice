# ASTRA Mechanism #3b (agent) — lossless batch-invariance on CPU via seq-sharded ubatches

Verdict: **a zero-kernel-change env pin (`LLAMA_SEQ_SHARD`) restores BIT-EXACT
stock parity under `--parallel 4`** — stock-serial greedy token IDs match the
sharded batched run on every row, both panels, both arrival orders (6/6
identical, 64 tokens each). Mechanism: one ubatch per seq-set
(`balloc.split_seq`, `n_seqs=1`) makes every batch-dependent kernel selector
see the serial per-seq shape by construction. This is **serialized execution
with batched scheduling** (one serial graph per seq per step), not a
kernel-width batching gain — honest label per agent.

## Stack

- llama-fork `97523346a` + two env-gated patches (below); `llama-server`
  cmake build, AVX2 x86 host.
- Model: Qwen3-0.6B Q4_K_M (GGUF).
- Server: `--parallel 4 -c 4096 -t 4`; greedy `temperature=0`, `n_predict=64`,
  `cache_prompt=false`, `return_tokens=true`; full-ID-veto per agent.
- Denominator: untouched stock serial (`--parallel 4` server, one request at a
  time), saved before any patch — `astra3-{,dist-}serial.json`.

## Results — token-ID first-divergence vs stock serial (IDENT = all 64 match)

| config | DISTINCT panel | SHARED-root panel |
|---|---|---|
| stock par4 (falsifier, PR #263) | flips 7/13/19/20 + pos-0 | flips 8/43/45 |
| `GGML_USE_REF=1` + `--no-repack` | **deterministic-mode**: np1==np4 but vs STOCK serial `[IDENT,12,10,0]` | vs stock `[16,16,6,7]` |
| `LLAMA_SEQ_SHARD=1` par4 | **IDENT x4** | **IDENT x4** |
| `LLAMA_SEQ_SHARD=1` par4 reversed arrivals | **IDENT x4** | **IDENT x4** |

## Mechanism trace (cb_eval tensor-hash bisect, probe3.cpp)

First divergent node under merged ubatches: `Qcur-0` MUL_MAT (Q4_K weights)
while `Vcur-0` (Q6_K) matched. Root cause = repack
`forward_mul_mat_one_chunk`: `nrows>3` → GEMM on `nrows-(nrows%4)` + GEMV tail,
so a row's kernel depends on its position mod 4 in the merged ubatch. Q4_K
has an AVX2 repack traits entry (`q4_K_8x8_q8_K`); Q6_K does not — explains
the type-selective split. `use_ref` does not gate repack
(`ggml_cpu_extra_compute_forward` runs before op dispatch).

## Graph-launch count + wall (agent asks)

- Sharded par4: **1008** `n_tokens=1` decode graphs (4 seqs × 63 steps ×
  fwd+rev passes) + per-seq prefill graphs at native prompt lengths
  (191/192/193 shared, 7/8/11 distinct). One serial graph per seq per step.
- Job wall: sharded par4 5.77s (distinct) / 10.94s (shared) vs stock serial
  ~7.7s / ~13.6s — ~1.3x job-wall gain = scheduling amortization only
  (one `llama_decode` per step, shared KV page table). Per-seq latency is
  *worse* than serial (pred 5.2–5.6s vs 0.65–3.5s).
- Negative control (`use_ref`+`--no-repack`): ~5–8x serial decode cost —
  forces the reference vec_dot path at every width.

## What this proves / does not prove

- Proves: lossless bit-exact batching is achievable on this stack today via
  graph-shape pinning — no kernel work, no margin repair, no KV surgery.
- Does not prove: the Detent cost point. seq-shard buys scheduling, not
  width; the 1.04–1.17x claim needs width-shared kernels with pinned
  selectors (all-rows GEMM + per-seq gemv tail alignment; FA split-KV stride
  fixed vs `ncols`) — open engine patch.

## Patches

- `patches.md` — both diffs inline: `seq-shard` (llama-kv-cache.cpp
  `init_batch` env gate to `split_seq` + launch counter) and `use-ref-env`
  (`GGML_USE_REF` for `ctx->use_ref` + `num_rows_per_vec_dot` parity gate;
  the barrier-spin hunk in ggml-cpu.c is a pre-existing unrelated local
  patch, retained in the diff for provenance).

## Files

- `astra3-{,dist-}serial.json` — stock serial references (both panels)
- `shard-{dist,shared}-par4{,-rev}.json` — sharded par4 runs, fwd + reversed
- `parity-notes.md` — full matrix incl. negative control + option ranking
- `detent-evidence-sha256.txt` — evidence hashes
- `probe3.cpp` — cb_eval tensor-hash bisect driver (first-divergent-node locator)
