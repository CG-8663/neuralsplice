# SpecFabric LAN benchmark harness (M3 runbook)

`drivers/bench_lan.py` runs the full fabric over real network hops and writes a JSON
receipt. Any pair of llama.cpp HTTP endpoints works; the SF1 session runs between
`DraftClient` and `VerifyServer` on the driving host.

## Run one pair

```
PYTHONPATH=src python3 -m specfabric.drivers.bench_lan \
  --draft-url http://DRAFT_HOST:PORT --verify-url http://VERIFY_HOST:PORT \
  --n-tokens 48 --depth 4 --label lan-pair \
  --out bench-lan-pair.json
```

The receipt records baseline/composed tok/s, speedup, parity, and the horizon.

## Evidence limits

The historical `bench-m3-*.json` files in `receipts/quarantined/` contain
degenerate output. They establish neither usable parity nor speedup. Inspect
full generated sequences against the same target before citing a run.

## Structural note for every pair through llama-server HTTP

Greedy verify costs k+1 scoring calls per step (one forward each), which equals the
baseline's forwards — composed cannot beat baseline until the target engine exposes
per-prompt-position logits (vLLM `prompt_logprobs` parity). That llama.cpp PR is the
M3 unlock; until it lands, the harness proves parity and measures the transport cost
honestly.

Use the host GPU reservation protocol. Never attach to another running server.
