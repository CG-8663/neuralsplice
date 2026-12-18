# RTX 3090: warmed interleaved ABBA of managed decode at K=2, lossless and 0.95x plain in steady state

Date: 2026-12-17. Same card, model, drafter, panel, protocol and tree as `../2026-12-17-rtx3090-abba-k7` (read its README for the
setup; only `SPEC_K=2` and `--draft-n-max 2` differ, the worker still admits `verify_limit=8`). K=2 is where the earlier 3090
receipt (`../2026-12-16-rtx3090-qwen4-dflash2-managed`) found its best point.

## Result: lossless, and slower than plain decode

| | tok/s | vs plain |
|---|---:|---:|
| plain worker (A, 6 legs x 12 prompts) | **111.93** | 1.000 |
| managed K=2 (B, 6 legs x 12 prompts) | **85.54** | **0.764** |
| managed without the first leg B1 (B2-B6) | 106.40 | **0.951** |
| managed, each prompt's fastest leg vs plain's fastest | 111.58 | 0.951 |
| the first managed leg B1 alone | 43.20 | 0.386 |

Token parity: **180/180 legs** raw-token-identical to the first stock llama-server pass. Pairs 2-6 are 0.920-0.961 each; pair 1
is 0.397 (see below). Steady state (B2-B6, 2.85 verify rows per round): 16.9 ms of verify and 2.5 ms of drafting per round for
2.09 committed tokens, 9.3 ms per token against 8.93 ms plain. Best prompts: `preason-3` 1.19x, `pedit-1` 1.03x; worst
steady prompts `pprose-1` 0.77x, `pprose-2` 0.84x. Stock llama-server: S1 110.5 tok/s, S2 101.6 (the plain worker is 1.01x S1).

## What differs from the earlier K=2 result

The 12-16 receipt measured 1.034x at K=2 on this same 12-prompt panel (2 pairs) and 1.060x on 8 held-out prompts. This run's
steady 0.951x is lower: 2.09 tokens per round against 2.18, and 16.9 ms of verify against 15.0 ms. The build differs by the
8-row ring and everything #154 widened (`n_rs_seq` 7 against 3), by the MUL_MAT_ID fix, and by other main changes; this
receipt does not isolate which of them, if any, costs a round at K=2. Run-to-run variation on a loaded box is also not
excluded: the load average was 6-8 with other tenants (`card.txt`). It should not be read as the earlier result being wrong
or this one being a regression; it is one more warmed ABBA that did not reproduce 1.03x.

## The first managed leg

B1 (43.2 tok/s) is dominated by two prompts: `preason-1` took 13.1 s and `preason-2` 17.1 s, against 1.5 s and 2.1 s in B2, with
verify at 150 and 107 ms per round against about 17. `pcode-3` was also slow (3.7 s against 1.9 s); the other nine prompts of
B1 are 5-30% slower than B2. The K=7 run stalled on the same two prompts in its first managed leg (13.8 s and 32.4 s) and
had a few other slower legs of a different pattern (B2, B3: 4.6-5.7 s). The repeat on the same two prompts in two runs an
hour apart makes host noise unlikely and points to a first-encounter effect; no plain leg stalled in either run. See
`../2026-12-17-rtx3090-first-touch-ple-rows` for a measurement that bears on the cause; the pooled 0.764 includes the
stall, 0.951 excludes it.

## Limits

K=2 on one panel and one card. Single run of 180 legs. The K=7 and K=2 runs used different stock-pass load conditions (K=7's
S2 fell to 63.9 tok/s); only the plain-worker comparison is used here.
