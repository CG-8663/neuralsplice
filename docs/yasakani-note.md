# Engineering note: YASAKANI — RotG4 KV + in-engine speculation on one GPU

[YASAKANI](https://github.com/yasakani-dev/yasakani) (Apache-2.0) is a
single-GPU C++/CUDA inference engine for Qwen3.8-27B and Qwen4-35B-A3B
(Inkling-2 Mini and Gemma 4 31B experimentally). It serves an
OpenAI-compatible API on `127.0.0.1:8765` plus an Anthropic-compatible
surface, and upstream ships the project **source-only for our purposes**:
Windows DLLs exist upstream but NeuralSplice never fetches or executes
prebuilt binaries — the install path is the Apache-2.0 source tree
(BUILDING.md: Linux CUDA sm_70/86/89/120/120a, experimental HIP
gfx1100/gfx1200/gfx1151, Vulkan).

## What it carries that matters here

### 1. RotG4 — 4-bit rotated-block KV as the *only* KV format
KV lives in a 4-bit rotated-block layout end to end; attention reads
dequantize on the fly (BF16 on sm_80+, ephemeral FP8 scratch on sm_90+).
There is no dense-KV fallback and no KV export surface — the format is a
capacity strategy, not an interchange format. Our kv_export/kv_import
cuts are therefore absent by design, same shape as TensorFold.

### 2. CUDA VMM dynamic KV — opt-in page mapping
`YSKN_Q4_DYNAMIC_KV=1` (+ the `yskn_q4_kv_control` ioctl surface) maps
RotG4 KV pages on demand through the CUDA virtual-memory API so CUDA
Graph virtual addresses stay stable while physical pages come and go.
This is a documented opt-in, never a probed state — the composer records
it as metadata so consumers see the knob without pretending we observed
it on the wire.

### 3. In-engine speculation — Q8 DFlash2 tree-8 / specx wide-copy
A Q8-quantized DFlash2 drafter proposes a depth-8 token tree on Qwen4
packs; other packs use the specx wide-copy path. `/health` exposes
`draft_accept_rate` as live telemetry — the same self-draft shape as
SoloSpec and MTPLX, so there is no external draft seam and stacking
SpecFabric on top would double-speculate.

## Routing (what this PR wires)

- **Discovery**: `yasakani` engine family watching `:8765`; identity is
  the `/health` schema (`loaded`/`version`/`model`/`requests_total`/
  `cached_tokens_total`/`draft_accept_rate`) with the `/v1/models`
  entry shape (`vision` bool + `context_length`/`extraction` markers) as
  fallback — never the port alone. `/health` answers `503 loading`
  until the model is resident, and the same schema keeps fingerprinting
  through it.
- **Capabilities**: `hccomposer.yasakani.probe_capabilities` merges
  probed fields (version, model, `draft_accept_rate`, `cached_tokens`,
  `max_context`, conv_cache, parallel, vision) with documented engine
  metadata (`kv_format=rotg4`, `kv_format_bits=4`, `dynamic_vmm_kv`,
  api surface, backends, `spec_mechanisms`). Probed facts and upstream
  documentation stay in separate fields, never merged.
- **Delegation**: the probe attaches a `delegation` block —
  `delegate_speculation` (double-speculation guard, enforced by
  `Router._executor_gap` exactly like the TensorFold gate),
  `preserve_prefix_cache` (session stickiness while the host-RAM
  conversation cache is live), and `respect_dynamic_kv` (advisory: KV
  growth goes through the VMM opt-in, not external KV management).
- **Door layer**: `servesSelfDraft` additionally folds on `yasakani` /
  `.yskn` pack names so the native metacontroller stands down its own
  draft arms when a yasakani endpoint is in front.
- **Registry/manifests**: `layersplice.adapters["yasakani"]` is
  manifest-only (an HTTP endpoint, not a spawnable LSP1 worker);
  spec-fabric carries a `planned` EngineDescriptor whose gap names the
  missing LSP1 wire; ENGINE-MATRIX row 21 documents the full surface;
  `validate_capabilities` row 21 is a `none_probe` (no adapter file).
- **Onboarding**: `recommend.py` catalog + `onboard` pairs on
  nvidia-cuda and amd-vulkan; install is a manual source build
  (`yasakani serve` binds `127.0.0.1:8765`), never a binary download.

## Not claimed

No live probe receipt exists yet (no yasakani build in the fleet), so
nothing here is a measured fact about a running endpoint — the probe
paths are unit-tested against recorded schema fixtures, and the matrix
row stays `experimental`/`OPEN` until a real `/health` reply and a
managed-decode receipt land.
