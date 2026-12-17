# Target engine: Basalt (C++/CUDA, NVIDIA Blackwell)

[jesdga95/basalt](https://github.com/jesdga95/basalt), MIT, audited at tag
`v0.8.0` (`bb70ebe`). Local LLM engine in C++17/CUDA 13 with a Python `serve`
layer — **not** a Rust engine as the intake brief described; the audit checked
the real tree. Models: Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash, Qwen3.8-27B,
Qwen4/3.6-35B-A3B, Hy4-flash, Inkling 2 Mini, ERNIE-5.5-Flash, Gemma 4,
GLM-5.3-Flash.

## Scope limit

- **Main kernels are Blackwell-only**: sm_120 (x64) or sm_121 (GB10/DGX Spark,
  RTX Spark laptops, Arm64). The peer-tier kernels have two optional builds,
  `PEER_ADA` (sm_89) and `PEER_AMPERE` (sm_86 and sm_80), both default OFF
  (`CMakeLists.txt:35-36`); they let a non-Blackwell card serve as the expert
  tier, not run the engine. No CPU/AMD/Intel/Metal path in-tree —
  `src/kernels` is `cuda/` + `cpu/` (host-side expert pool only).
  Vulkan/Metal/RadV: none.
- Linux x86-64 AVX2 or Windows; CUDA 13 toolkit, driver R580+.

## Seams for managed decode

The engine's public C++ interface is `basalt::model::ModelSession`
(`include/basalt/model/adapter.hpp`), and the seams a native splice adapter
needs are declared on it — **draft/verify/KV are native, not HTTP**. They are
per-model overrides, not uniform: see "Seams differ by model" below. `basalt serve` does
NOT expose draft control over HTTP; the seam is library linkage (static libs
`model`, `dense`, `core`, `models` in `cmake/model_libs.cmake`,
`cmake/core_libs.cmake`).

- **Draft**: `draft_begin(anchor, pos, n)` → `draft_end(ids, conf, max_n, n,
  need)` returns draft token ids + acceptance confidence. Sources: the pack's
  own block drafter (`Drafter::Block`), the MTP layer chain, or the
  `spec/` cost-model controller choosing between them per round. External
  drafts work too — see below.
- **Verify (teacher-forced, the seam that matters)**: `decode_window(const
  DecodeRequest&)` takes an arbitrary token window `{tokens, n_tokens, pos}`
  and returns `row_tokens` (the pick after each row) and optional `logits` at
  the last row. External draft ids in rows 1..n-1 run as a linear window: feed
  `[anchor, d1..dk]` and compare each row's pick with the next draft; the
  accepted prefix is the caller's to compute. `tree_accepted` (accepted draft
  count, with `row_tokens` holding the accepted tokens then the bonus token) is
  filled only when the session verifies its **own** drafted tree: the dense
  session gates it on `has_tree_ && tree_accepted != nullptr && 2 <= T <=
  n_nodes && tokens[0] == the tree's first token`
  (`src/dense/session_decode.cpp:13`), so it is not available for external
  drafts. Per-position logit access for exact comparisons: `copy_logits(row)`,
  `row_logprobs`, `resample_row` (re-draw a rejected row under masks/bias).
- **KV/state**: `kv_back(positions)`/`kv_trim(positions)` (pooled-arena
  back/trim); `save_cells` / `restore_cells` / `cells_source` (zero-copy
  readers for export — maps directly onto our `kv_export_records` shape);
  `copy_cells_from` (D2D fork of an in-engine session); `set_history(tokens)`;
  `session_kv_map/unmap` (elastic KV). `running_state` checkpoint hooks exist.
- **Batching**: `decode_batch`/`decode_kept`/`round_begin` — multi-session
  window decode with per-session kept-row counts; `draft_batch` drafts peers
  in one pass. Expert-side: `expert_map`, `kv_by_card`, `off_card_expert_share`
  for placement telemetry.

## Seams differ by model

`draft_begin`, `draft_end` and `copy_cells_from` are virtuals whose base-class
defaults refuse with `NotImplemented` (`adapter.hpp`: `draft_begin` at 337,
`draft_end` at 355, `copy_cells_from` at 408). Which sessions override them,
read from the v0.8.0 tree:

| Seam | Sessions that override it |
|---|---|
| `draft_begin` + `draft_end` | dense, deepseek41, ernie55, gemma4, glm5next, hy4flash, inkling2 |
| `draft_end` only | qwen4exp (`serve/session.hpp`); its `draft_begin` is the refusing default |
| `copy_cells_from` | qwen4exp only (`serve/session.cpp`) |
| none of the three in its own directory | qwen35 |

So "native draft/verify/KV" is a per-model fact: an adapter for a given model
has to check that model's row, and cell forking exists for one family.

## Missing seams / honest gaps

1. **No Rust/C ABI and no installed-header story** — `include/basalt/**` is a
   source-tree include dir; a consumer builds the static libs from the
   CMake tree. An adapter is a C++ translation unit, not a dlopen'd `.so`
   with a `C` API. Wrapping cost: one thin `extern "C"` shim TU is enough —
   the `ModelSession` surface is stable-typed (POD request structs).
2. **`cudaStream_t` in signatures** (`draft_chain`, `session_*` state API) —
   a CUDA-linked adapter, so our adapter process must link CUDA, not just
   speak sockets. Fine for a door-process (matches splice-engine-door), but
   rules out a thin Python FFI path without a C shim.
3. **Serve HTTP hides the knobs** — `serve/` has no endpoint for draft
   control, token-id windows, or KV export. Do NOT wire `basalt serve` behind
   our HTTP composer as a managed engine — that would be the proxy pattern
   A managed-decode claim without a receipt forbids this. Managed means embedding the C++ interface.
4. **Elastic-KV/QSA/GDN state layout is model-internal** — `cells_source`
   gives opaque readers; for XKV canonical sections we'd want per-layer dtype/
   stride documentation or a small header describing the KV cell layout
   (Qwen3.8/Qwen4exp carry QSA KV + GDN recurrence + indexer tails). Doable
   but needs an export-map doc.
5. **Spec decode acceptance is engine-side** — the `spec/Controller` picks
   k per round; our fabric's own acceptance/cost model would either reuse it
   (read-only: acceptance priors are learned per session) or bypass it by
   driving `decode_window` directly with external drafts.

## Recommendation

**Yes to a native adapter, no to proxying.** Basalt v0.8.0 is the first
audited engine whose *public* interface is already shaped like our backends'
(`kv_export_records`, `kv_import`, `kv_trim` ≈ `cells_source`/`restore_cells`/
`kv_trim`; `draft_begin`/`decode_window` ≈ our draft/verify pair). The fit is
a door-process adapter: link `model`+`dense`+`core`+`models` statics, expose
`ModelSession` over our engine ABI, drive teacher-forced verify via
`DecodeRequest.tokens` — zero HTTP, zero behavior faking.

Build prerequisite on the adapter host: CUDA 13 toolchain + a Blackwell GPU.
That makes basalt our first **sm_120-native** managed engine candidate —
wiring it on an RTX 5060 Ti (sm_120) host is the natural first target.
