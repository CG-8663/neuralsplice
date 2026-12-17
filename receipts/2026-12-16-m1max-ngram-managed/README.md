# ngram-simple managed decode on Apple M1 Max (m1max-host, aurora-Vulkan)

Managed decode with the `ngram-simple` self-speculative drafter (target's own
token history — zero draft-model memory) against the stock llama.cpp server.
Same IQ2X-mix Qwen4-35B target and panel where the Q8_0 DFlash2 draft model
measured a managed-decode loss.

## Result

| arm | tok/s | vs plain |
|---|---|---|
| stock llama-server (3 passes) | 27.15 | 1.00 |
| managed, metacontroller off | 27.08 | — |
| managed + ngram-simple, spec_k=3 | 30.90 | **1.141x** |

- Lossless: 84/84 legs raw-token-ID identical to the stock greedy reference.
- accept_len 0.277 pooled; per-prompt accept ranges 0 → 1.00 (prose-3 102/102).
- tokens_per_round 1.277.
- Compare: the DFlash2-Q8_0 draft on this target measured ~0.84x (its logits
  do not track IQ2X); ngram drafts what the target itself emitted, so its
  accept rate is target-matched by construction.

## Harness note

`receipts/2026-12-15-gb10-dflash2-managed-decode/abba.py` accepts
`DRAFTER_FLAGS` (default dflash2+model) and `DRAFTER_NAME`; `drafter_sha256`
is null when no draft model file exists (this run).

Run: `panel.py` against `panel-prompts.json` (12 prompts, sha256
`6cc229ef…a2558`, pinned in `receipt.json`), PAIRS=2, arms order
S0 S1 A1 B1 B2 A2 S2, m1max-host `m1-gpu.lock` held.
