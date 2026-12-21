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

## Reference Bindings

- **`oecp/c/` (`oecp.h`, `oecp.c`, `oecp_shm.h`, `oecp_shm.c`)** — strict ISO C99
  ABI header and reference implementation defining all 12 `OECP_OK`/`OECP_ERR_*`
  status codes, size-prefixed L0/L1 structs, UDS 24-byte header framing, and
  `0600` POSIX `cxl_shm` zero-copy shared-memory regions (`make -C oecp/c test`).
- **`oecp.errors`** — canonical `OecpStatus` (`0..11`) and `OecpError` wired across
  HTTP (`oecp-adapter`), `uds_bin`, and `cxl_shm`.
- **`oecp.uds_bin`** — binary `AF_UNIX` `SOCK_STREAM` server/client (`0600` mode,
  64 KiB payload cap, `SCM_RIGHTS` FD passing, live discovery via `discover.py`).
- **`oecp.cxl_shm`** — zero-copy `0600` POSIX `mmap` transport with pointer-free
  64-byte cache-line-aligned offsets, two-tiered locking, and software visibility
  barriers (bit-for-bit interoperable with `oecp/c/oecp_shm.c`).

## Tests

```sh
cd oecp && python3 -m pytest -q
make -C oecp/c test
```
