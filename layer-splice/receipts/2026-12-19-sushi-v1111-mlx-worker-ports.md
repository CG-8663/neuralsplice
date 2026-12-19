# Sushi v1.11.1 cross-port — MLX lsp1 worker (Workbook #136 / #14837)

Source: `beamivalice/sushi` tag `v1.11.1` (MIT), commits inspected on omp-studio-local.

| Sushi item | Neuralsplice landing |
|------------|---------------------|
| fused 131k-class greedy lm_head (`fast6/8_dense.greedyArgmax`) | `layersplice/mlx_sushi_ports.greedy_lm_head_ids` + `worker_mlx._greedy_top` — single argmax graph for decode/verify; full Metal G1 kernel remains sushi-native |
| MTP `draftBatch` zero-copy compaction (#1294) | `is_contiguous_range` + `mtp_draft_batch_hidden` (unit-tested); wired for future in-worker MTP batching |
| M5 NAX prefill / non-NAX decode crossover | `nax_min_m_for_bits`, `prefer_nax_matmul`, `metal_matmul_phase` around `worker_mlx` forwards; `NS_MLX_FORCE_SIMD_MATMUL` override |

**Tests:** `pytest layer-splice/tests/unit/test_mlx_sushi_ports.py`  
**Bench (no weights):** `python -m layersplice.mlx_sushi_ports` or import `bench_*` helpers.

**Not ported here:** Zig/Metal kernels, EXL3 STQ weights, sushi scheduler — those stay on `ls-worker-sushi`.
