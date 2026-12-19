# Sushi v1.11.1 cross-port — MLX lsp1 worker

Source: `beamivalice/sushi` tag `v1.11.1` (MIT).

| Sushi item | Neuralsplice landing |
|------------|---------------------|
| fused 131k-class greedy lm_head (`fast6/8_dense.greedyArgmax`) | `layersplice/mlx_sushi_ports.greedy_lm_head_ids` + `worker_mlx._greedy_top` — single argmax graph for decode/verify; full Metal G1 kernel remains sushi-native |
| MTP `draftBatch` zero-copy compaction (#1294) | `is_contiguous_range` and `mtp_draft_batch_hidden` are tested helpers. The worker does not yet use them for MTP batching. |
| M5 NAX prefill / non-NAX decode crossover | `nax_min_m_for_bits` and `prefer_nax_matmul` describe the upstream thresholds only. MLX selects its own kernels; the worker does not override dispatch. |

**Tests:** `pytest layer-splice/tests/unit/test_mlx_sushi_ports.py`  
**Bench (no weights):** `python -m layersplice.mlx_sushi_ports` or import `bench_*` helpers.

**Not ported here:** Zig/Metal kernels, EXL3 STQ weights, sushi scheduler — those stay on `ls-worker-sushi`.
