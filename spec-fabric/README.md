# spec-fabric

Cross-engine asymmetric speculative decoding: a token + committed-logprob
wire protocol (SF1) that lets a small drafting engine and a large verify
engine run on different silicon, different vendors, and different
machines without KV-cache coupling. The distribution guarantee below
assumes the draft samples from the same distribution it commits.

Targets: (a) Linux Apple ANE drafting for mlx-omarchy Vulkan verify on
one SoC; (b) small-VRAM dGPU drafting over 1/10/100GbE for large-UMA
Apple Silicon verify.

## Why the wire carries what it carries

Leviathan/Chen rejection sampling composes to EXACTLY the target
distribution for ANY draft distribution q, provided the verifier knows
q at each drafted position. Cross-engine, the draft's full distribution
is unavailable (that is the point of a <64 KB/step wire), so the draft
COMMITS a distribution instead: its renormalized top-k table. Truncation
moves the acceptance rate, never the output distribution — losslessness
is a property of the protocol, not of draft quality.

| element | wire form | why |
|---|---|---|
| frame header | 32 B: magic, version, flags, step id, len, SHA-256 tag | integrity, replay safety |
| draft tokens | u32[] | the speculation |
| committed q | per position: u8 k, k x (u32 id, f32 log q) | the acceptance/residual algebra |
| selected logprob | f64 log q(token) | exact accept ratio input |
| vocab fingerprint | u32 size + u64 hash | tokenizer drift = session refusal |
| verdict | n_accept u8, bonus u32, resample u32, f64 log p | one round trip per step |
| prompt handshake | u32[] | the verifier scores from tokens, never KV state |

Greedy mode carries no probabilities at all: the verdict is token ids
in, token ids out, and parity is exact when the engines' argmaxes agree.

## Exactly-once (step-id dedup)

The verifier applies each `step_id` at most once per session (TLA+
`DedupBug` property): a retransmitted frame is answered with its
original verdict, byte-for-byte, and the session context is not
re-extended. The replay window holds 4096 verdicts; a step id at or
below the applied watermark but outside the window refuses the session
(protocol error — restart with a fresh prompt frame), so no retry can
ever double-apply. Client reconnects start a new session anyway: the
prompt frame re-establishes context.

Budget: a depth-8, top-64 step is ~1.5 KB — two orders under the 64 KB
protocol ceiling, which the codec enforces by refusing larger frames.

## Module boundaries (hard)

`spec-fabric` is self-contained: stdlib only, no imports from
`xkv-bridge/` or `composer/`, no engine-specific code outside
`adapters.py` and `drivers/`. The layering is:

```
protocol.py    SF1 frames, blocks, verdicts        (no I/O)
sampling.py    exact greedy + rejection sampling   (pure, injected RNG)
transport.py   framed TCP/Unix endpoints           (no protocol semantics)
adapters.py    engine contracts + implementations  (typed DraftEngine/VerifyEngine)
verify_server.py  session layer                    (composes the above)
front_door.py  OpenAI-compatible front door        (composes the above + composer wire)
drivers/       real deployments (llama.cpp LAN, ANE+Vulkan)
```

`DraftEngine` and `VerifyEngine` are `typing.Protocol` contracts; every
test, driver, and server runs against the same session code path.

## Determinism

* All verification randomness is an injected uniform stream; tests seed
  it, so every run is replayable.
* No test sleeps: server binds are awaited, clients connect after the
  bind returns, and latency claims are proven on a virtual-clock event
  queue (`tests/test_transport.py`).
* The exactness claims are proven three ways: greedy token-exact parity
  against the target's own stream; analytic accept/residual algebra
  checked against a 200k-draw seeded run; delta-commitment exactness.

## Run

```
# reference engines over the real wire (no engines needed)
PYTHONPATH=src python3 -m specfabric.drivers.ane_vulkan --reference-ok --steps 8

# llama.cpp draft + verify over LAN (two servers, one model family)
PYTHONPATH=src python3 -m specfabric.drivers.llama_lan \
  --draft-url http://DRAFT:8081 --target-url http://VERIFY:8082 \
  --steps 16 --mode greedy

# same two roles against ONE llama-server (wire exercised end to end)
PYTHONPATH=src python3 -m specfabric.drivers.llama_lan \
  --draft-url http://127.0.0.1:8081 --target-url http://127.0.0.1:8081

# the unified front door (M3): one OpenAI-compatible port
PYTHONPATH=src python3 -m specfabric.drivers.front_door \
  --config front-door.json --bind 0.0.0.0 --port 8000

# front-door.json pins the composer router and/or static spec legs; the
# "engines" list is the allowlist for request-level spec_legs overrides —
# a request can never point the door at an engine it did not configure:
# {"router": "http://h:p", "engines": ["http://draft:p", "http://verify:p"],
#  "spec": {"draft_url": "...", "verify_url": "...", "eos_token": 151645}}
#
# eos_token is the TARGET model's stop id, not the family's default —
# a fine-tune with its own eos (e.g. <|im_end|>) keeps generating past it
# and fails the parity gate on a reference that stops correctly.

PYTHONPATH=src python3 -m unittest discover -s tests
```

## Milestone 1 status

Done: SF1 codec + invariants, exact sampling core, framed TCP/Unix
transport, session layer, deterministic test suite (29 tests), reference
driver runs over real sockets, llama.cpp HTTP adapters (greedy), the
ANE-draft and mlx-omarchy-verify driver surfaces.

Open: live llama-server LAN run (driver ready, needs two deployed
servers); omarchy-ane serving endpoint (the adapter refuses loudly
rather than faking it — see `drivers/ane_vulkan.py`); sampled-mode HTTP
verify needs an engine that returns full distributions or token-id
top-k (greedy HTTP verify is exact today).
