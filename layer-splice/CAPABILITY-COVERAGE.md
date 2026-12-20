# Engine capability coverage (machine-generated)

Regenerate with `tools/validate_capabilities.py --md CAPABILITY-COVERAGE.md` — the framing below is part of the generator, do not hand-edit.

Rows are adapter probes (including the conformance fixture, excluding unimplemented matrix rows) (22 rows), **not** verified engines. The honest split:

- **Live-verified** — engine families exercised end-to-end on real hardware and wired into the standing dogfood surface with committed evidence: llama.cpp. This is a capability-coverage axis, **not** the ENGINE-MATRIX Tier-1 column — the matrix reserves Tier-1 for the five engines under the live smoke workflow (`tools/tier1_smoke.py`).
- **Experimental / adapter-exists** — the adapter exists and its manifest validates; parity evidence is a one-off receipt at best, a manifest declaration at worst.

## How to read the columns

- **Manifest** — canonical cut-points the adapter declares (schema in this file's docstring); a declared cut is a promise the validator enforces, not proof of a working path.
- **Probe** — `live`: the validator invoked the adapter's capability surface on this host (no model load, no inference). `static`: manifest extraction from adapter source — deterministic, but nothing was executed. `none`: no adapter file found — a coverage fact, not a failure.
- **Refusal-verified** — every canonical cut the adapter does not serve is marked `absent` or rejected explicitly, so a plan requesting it fails loudly instead of silently degrading.
- **Parity** — `receipted`: the ENGINE-MATRIX row names a receipt artifact — evidence of one comparison (Strata: teacher-forced replay), **not** continuous CI. `unreceipted`: manifest-declared only.

## Live-verified families (1 rows / 1 adapters)

| # | Engine | Adapter | Manifest | Probe | Refusal-verified | Parity |
|---|--------|---------|----------|-------|------------------|--------|
| 5 | llama.cpp | `native/ls_worker_llamacpp.cpp` | 13/13 cuts declared | static | yes | receipted |

## Experimental / adapter-exists (21 rows)

| # | Engine | Adapter | Manifest | Probe | Refusal-verified | Parity |
|---|--------|---------|----------|-------|------------------|--------|
| 1 | omarchy-mlx | `layersplice/worker_mlx.py` | 12/13 cuts declared | static | yes | unreceipted |
| 2 | mlx / mlx-lm | `layersplice/worker_mlx.py` | 12/13 cuts declared | static | yes | unreceipted |
| 3 | oMLX | `layersplice/worker_mlx.py` | 12/13 cuts declared | static | yes | unreceipted |
| 4 | mlx-serve | `native/mlx-serve-ls.patch` | 13/13 cuts declared | static | yes | receipted |
| 6 | ik_llama.cpp | `native/ls_worker_llamacpp.cpp (+ik-ls-partial.patch)` | 13/13 cuts declared | static | yes | receipted |
| 7 | TensorFold | `native/backends/ls_tensorfold.zig` | 13/13 cuts declared | static | yes | unreceipted |
| 8 | Strata | `native/ls_worker_strata.cpp` | 13/13 cuts declared | static | yes | receipted |
| 9 | omarchy-ane | `native/backends/ls_ane.c` | 13/13 cuts declared | live | yes | unreceipted |
| 10 | sandrune | `native/ls_worker_llamacpp.cpp (+sandrune patch)` | 13/13 cuts declared | static | yes | receipted |
| 11 | vLLM | `layersplice/ls_worker_gpu.py + vllm_backend` | 13/13 cuts declared | live | yes | unreceipted |
| 12 | SGLang | `layersplice/ls_worker_gpu.py + sglang_backend` | 13/13 cuts declared | live | yes | receipted |
| 13 | Ollama | `native/ls_worker_llamacpp.cpp (+ollama-ls-partial.patch)` | 13/13 cuts declared | static | yes | receipted |
| 14 | splash | `native/backends/ls_splash.cpp` | 13/13 cuts declared | static | yes | receipted |
| 15 | nanoattention | `native/backends/ls_nano.zig` | 13/13 cuts declared | static | yes | unreceipted |
| 16 | Phosphene | `layersplice/worker_phosphene.py` | 13/13 cuts declared | static | yes | receipted |
| 17 | emmy | `layersplice/ls_worker_gpu.py + emmy_backend` | 13/13 cuts declared | live | yes | receipted |
| 18 | sushi | `native/sushi-ls.patch` | 13/13 cuts declared | static | yes | unreceipted |
| 19 | mtplx | `layersplice/adapters.py(mtplx)` | adapter not yet in tree | none | n/a | unreceipted |
| 20 | solospec | `external SGLang+SoloSpec patch (composer discovery 'solospec')` | adapter not yet in tree | none | n/a | unreceipted |
| 21 | yasakani | `external HTTP engine (composer discovery 'yasakani')` | adapter not yet in tree | none | n/a | unreceipted |
| — | lsp1-conformance-stub | `native/ls_engine_stub.c` | 13/13 cuts declared | live | yes | unreceipted |

## What this document does NOT claim

- A `receipted` row is not continuously verified — receipts are one-off artifacts; several are small-model, short-window runs.
- llama.cpp-family split patches (`ls_worker_llamacpp` + patches, incl. Ollama and sandrune rows) are Qwen3-arch gated today.
- `live` probe means the capability surface answered, not that inference ran or parity holds.
- Expert cut-points (`shared_expert`, `routed_experts`) are pure components — a ring without `attn`/`mlp` carriers cannot reproduce monolith math (see ENGINE-MATRIX row notes).
