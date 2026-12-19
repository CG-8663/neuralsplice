# Downshift KV (omarchy-mlx) ↔ Neural Conductor

Prototype in [omarchy-mlx](https://github.com/joshuaswarren/omarchy-mlx): `omarchy_mlx/downshift_kv.py` (broker ticket withheld from public docs by the launch-hygiene gate).

- **Storage:** unified slab + 3-plane affine pages (q / scales / biases).
- **Tiering:** INT8 warm blocks; `downshift_block` retiers to INT4 in the **same span** (zero realloc).
- **Conductor:** call `kv_tier_footprint(n_layers, n_tokens, n_kv_heads, head_dim, fine_block_fraction=…)` when estimating whether KV still fits `vram_all` before spill to `vram_ram` / host (`host_profile.py`).

Serve path: stage `DownshiftCache.dense_view(layer)` into fused SDPA like `AllotropeCache` (mlx-serve / XKV-Bridge).
