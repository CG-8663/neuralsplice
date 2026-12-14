# The engine bus

One minimal uniform surface (`engines.base.EngineAdapter`), one
registry (`engines.registry`) keyed by (engine, role, transport).
Every engine we run or watch slots into the same bus; the roster and
each entry's wire status live as data in `registry.py` — that file is
the source of truth, this document only fixes the design rules.

## Roles and where their wire lives

- draft, verify: SpecFabric (this package) — SF1 framing, SF1 sockets,
  /completion + logprobs HTTP.
- prefill, decode: xkv-bridge — the XKV tensor and paged-KV wire, the
  decode-node HTTP service. The same registry names resolve there.

## Single-machine loopback and shm

Same-host pairs run the SF1 socket over loopback (measured overhead
~0.1 ms per frame). Shared memory pays off where payloads are tensor-
sized — that is the XKV prefill handoff, owned by xkv-bridge. Spec
Fabric token frames stay on the loopback socket by design; a shm
transport here would duplicate that with no measurable win at
64 KB/step budgets.

## Flipping an entry from planned to live

The registry entry is data. An entry flips to `"live"` when a real
round trip against a real fleet endpoint produces a receipt (propose +
verify with committed top-k, lossless gate run). No code change, no
new surface — that is the whole point of the bus.
