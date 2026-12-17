# SPEC_K sweep on M1 Max Vulkan ngram-simple: K is not a lever (falsified)

Follow-up to README.md in this directory. Question: does a deeper managed
round (SPEC_K beyond 3) raise the decode win enough to beat plain
end-to-end on a single request?

Method: the same 1-leg discriminator panel (pcode-1, 192 decode, S/A/B/S2,
flock, Asahi Vulkan ICD) at SPEC_K = 4, 6, 8, ready-gated startup, on the
Apple M1 Max under Linux (the README's host).

| SPEC_K | plain tok/s | managed tok/s | speedup | accept_len | tok/round |
|--------|-------------|---------------|---------|------------|-----------|
| 3 (README) | 27.29 | 30.74 | 1.126x | 0.291 | 1.291 |
| 4 | 27.34 | 30.75 | 1.125x | 0.291 | 1.291 |
| 6 | 27.31 | 30.72 | 1.125x | 0.291 | 1.291 |
| 8 | 27.23 | 30.77 | 1.130x | 0.291 | 1.291 |

All fifteen legs token-identical to their stock references (5/5 each).

Conclusion: accept_len and tokens_per_round are identical at every K —
the ngram drafter's proposals rarely exceed ~1.3 tokens per round on this
workload, so a deeper ceiling changes nothing. The decode win is bounded
by drafter hit rate (~0.29), not by round depth; raising SPEC_K on
Vulkan is falsified as a tuning lever. Closing the end-to-end gap for
single requests needs a better drafter (a second resident model does not
fit the M1 Max at 42/42 layers) or first-round handling, not K.
