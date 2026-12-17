# oecp — OECP-1 reference implementation

Level-0 discovery adapter and conformance CLI for the
[OECP-1 standard](../docs/standard/README.md) (`docs/standard/SPEC.md`).

Pure Python 3.11+, standard library only.

## `oecp-adapter`

An HTTP shim that fronts any OpenAI-compatible engine (llama.cpp,
Strata serve, mlx-serve, SGLang, ...) and adds the OECP-1 L0 surface:

- `GET /.well-known/oecp` — capabilities document (SPEC.md §3.1)
- `GET /v1/oecp/capabilities` — alias
- `GET /v1/oecp/stats` — live counters (SPEC.md §3.4)

Everything else is proxied to the upstream unchanged. Any other
`/v1/oecp/*` or `/.well-known/oecp*` path returns a structured
`OECP_ERR_UNSUPPORTED` refusal — the shim never silently degrades, and it
never advertises L1/L2 capability it does not implement
(`supported_levels` is always `[0]`).

The tokenizer fingerprint (`OECP_VOCAB_PROBE_V1`, SPEC.md §3.2) is
computed from the engine's own `/tokenize` endpoint when present, from a
local GGUF's metadata when `--gguf` is given, or from explicit
`--vocab-size` / `--eos-ids` / `--probe-ids` declarations.

```sh
pip install -e ./oecp
oecp-adapter --upstream http://127.0.0.1:8080 --engine llama.cpp \
    --gguf /path/to/model.gguf --listen 127.0.0.1:8641
```

## `oecp-verify`

Single-command conformance check. Runs the T0.x exactness tests over
HTTP and emits an `oecp-conformance-v1` receipt (SPEC.md §4 /
ADOPTION-GUIDE §4):

- **T0.1** capabilities + stats schema and live metadata
- **T0.2** tokenizer fingerprint consistency (recomputed from advertised
  fields; cross-checked against live `/tokenize` when the upstream has one)
- **T0.3** reference determinism: two cold greedy runs must match —
  raw token IDs preferred (`/completion` with `return_tokens`), text
  comparison disclosed in the receipt when that is all the engine offers
- **T0.4** fail-closed refusal of unadvertised OECP operations
- **T1.1–T1.5** registered and reported `SKIP` — OECP-1.0 defines L1 over
  the C ABI and binary UDS/SHM planes, which this CLI cannot drive yet

```sh
oecp-verify --endpoint http://127.0.0.1:8641 --steps 64 \
    --receipt conformance.json
```

Exit code is `0` on pass, `1` on any failure.

## Tests

```sh
cd oecp && python3 -m pytest -q
```
