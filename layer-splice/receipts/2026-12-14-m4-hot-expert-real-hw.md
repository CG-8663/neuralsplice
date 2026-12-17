# Astra #4 on real hardware: MoE expert cache ABBA on RTX 5060 Ti + Arc B60

Mechanism #4 (hot MoE expert residency + DMA fetch on miss) measured on real
hardware — the first non-simulated data point for the mechanism.

## Environment

- Host: m1max-host — 16-inch M1 Max (aarch64, 10 P-cores, 62 GiB RAM). GPUs attach
  over Thunderbolt-class PCIe: fetch latency is materially worse than x16
  servers — this is the regime mechanism #4 targets.
- GPU: Vulkan1 = NVIDIA GeForce RTX 5060 Ti (16,311 MiB, idle at start).
  Secondary: Vulkan0 = Intel Arc Pro B60 (24,480 MiB).
- Model: `qwen4-35b-q4km/cos401-qwen4-35b-jwcore-r13-Q4_K_M.gguf` (32 GiB
  Q4_K_M). Host-resident side under `-cmoe`: 41 MoE layers, 256 experts,
  top-8, **18.6 GiB of expert weights** — genuine spill over 16 GB VRAM.
- Engine: llama.cpp `build-vulkan-b60` (fb8774a7, build 232) on branch
  `agent/layersplice-partial`; `--moe-cache-mib` is the shipped CRF-classed LRU
  cache (classed lists, CRF decay, cpu-share bypass knob). Arm E adds my pin
  patch (`m4-pin.patch`, +107/-13 in `llama-moe-cache.cpp`).
- Run: `scratch/m4-abba/abba.py` on m1max-host — ABBA rotation, temp=0, seed=0,
  `cache_prompt:false`, n_predict=128, ids captured per arm for parity.

## Decode tok/s (n_predict=128, server `predicted_per_second`)

| arm | placement | code rep0 | code rep1 | prose rep0 | prose rep1 |
|---|---|---|---|---|---|
| A `cpu` | `-cmoe`, experts host-resident, CPU-computed | 9.47 | — | 11.17 | — |
| A `cpu` (2nd) | same | 12.66 | — | 12.06 | — |
| B `lru1` | `-cmoe --moe-cache-mib 10240` (cold) | 9.50 | 14.96 | 12.47 | **19.79** |
| B `lru2` | same (cold again) | 10.08 | 14.26 | 12.53 | **19.20** |
| C `cs25` | + `--moe-cache-cpu-share 0.25` | 7.68 | 10.59 | 9.35 | 12.24 |
| C `cs50` | + `--moe-cache-cpu-share 0.50` | 7.89 | 12.47 | 10.10 | 13.17 |
| D `b60` | `-cmoe --moe-cache-mib 16384` on Arc B60 | 1.69 | 4.32 | 2.22 | 4.32 |
| E `pin` | B + pin patch + 4000-slot warm-start | 13.58 | 14.70 | 16.45 | 9.10 |

Means: cpu **11.34**, lru rep0 (cold) **11.15**, lru rep1 (warm) **17.05**.

## Findings

1. **The mechanism class wins on real hardware**: warm LRU cache = 17.05 tok/s
   vs CPU-resident experts = 11.34 tok/s → **+50% decode wall speedup**
   (prose rep1: 19.8 vs 11.2 = **1.77×**). Cold rep0 ≈ baseline — the cache
   pays its fill on demand first.

2. **cpu-share bypass loses on this link**: routing 25-50% of misses to CPU
   compute (the shipped Ferry-style bypass) measured 7.7-13.2 — strictly worse
   than fetch-all. On Thunderbolt PCIe the CPU path (~90-105 ms/tok of expert
   compute) costs more than the DMA fetch. `--moe-cache-cpu-share 0` (the
   default) is the right setting here; bypass is for saturated-x16 hosts.

3. **Warm-start pins work (patch verified in log)**: 4,000 pinned experts =
   7.3 GiB uploaded once at init (`preloaded 2000 ... 3890.62 MiB` + `2000 ...
   3375.00 MiB`); rep0 improves 11.15 → 13.58/16.45 (**+22-48%** over cold).
   But pins locked ~71% of the bank: under prompt drift the free pool can't
   adapt and rep1 prose collapses to 9.10. Pin capacity must stay small or
   adaptively released — the static-fit-only approach is wrong at steady state.

4. **Sim-vs-real correction (important)**: on the REAL routed trace
   (`lru1.mct`, 21,840 layer-events), shipped CRF-LRU hits **89-97%** per
   layer while static top-100 pinning would hit only **43-78%** — the Zig
   sim's stable-Zipf assumption was falsified: real routing drifts enough
   that recency+frequency tracking beats static placement outright. The
   honest residual win for #4 on this shape = warm-start + miss-tail work,
   not steady-state replacement. (Sim PR #253's static==oracle equality on
   stable skew does NOT transfer to this trace.)

5. **B60 arm is informational only**: 1.69-4.32 tok/s — ~4.6× slower than
   the 5060 Ti on the same model/host. Needs link/backend diagnosis before
   any mechanism verdict; not a fair arm vs arm A (no B60 cpu baseline taken).

## Parity

- `code` prompt: cpu vs lru ids — **128/128 identical** (first_diff=None).
- `prose` prompt: one flip at index 26 (`6000` → `2973`), then the sequence
  re-syncs; 55/128 positions differ downstream. Residency is byte-exact
  (weights copied verbatim by `tensor_set_async`); the flip is a
  Vulkan-vs-CPU kernel ULP divergence at a near-tied argmax, not weight
  substitution. Ferry-style wrong-expert service would not re-sync.

## Pitfall mapping (from dispatch)

- `slot_map` copies are the tiny H2D control writes of vllm#74081: in this
  impl they ride the same backend stream as the expert fills inside the
  scheduler copy callback (`llama_moe_cache::copy` → `upload_fills`), so a
  miss burst queues the next layer's slot-map write behind bulk DMA — the
  74 ms stall class. The sim's `control_ns`-off-channel model (PR #253)
  prices exactly this.
- Trace capture: `LLAMA_MOE_CACHE_TRACE` writes MCT1 (header + per-lookup
  `{il, n_used, n_ids, ids[]}`) — ingests into the Zig replay harness and
  drives the pins profile (`pins.txt`, top-100/layer by count).

## Artifacts (apple-silicon-lab, agent/m4-abba-20261214/)

`abba.json` (all ids+timings), `cshare.json`, `pins.json`, `lru1.mct`
(982,512 B real trace), `pins.txt` (4,002 pins), `m4-pin.patch` (the
llama-moe-cache diff, 197 lines), `m4-pinverify.log` (preload proof),
`abba-run.log`. Serve logs stay with the run (`m4-abba/serve-*.log`), not in this repo.

## Not done / limits

- bs=1 decode only; Ferry's bs=8 admission collapse not exercised (single
  slot `id_slot:0`, one prompt at a time).
- No B60 cpu-baseline arm — B60 numbers are context, not a verdict.
- Pin patch is local to m1max-host's `agent/layersplice-partial` tree; not proposed
  upstream. Its steady-state regression under drift is measured, not
  hypothesized.
