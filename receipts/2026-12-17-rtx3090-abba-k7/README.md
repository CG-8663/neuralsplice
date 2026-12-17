# RTX 3090: warmed interleaved ABBA of managed decode at K=7 (verify width 8), lossless and 0.50x plain

Date: 2026-12-17. One NVIDIA GeForce RTX 3090 24 GB (cc 8.6, driver 595.112.07, CUDA 12.0 toolkit), Qwen4-35B-A3B
`GSQ-RCO-IQ3_XXS` GGUF, llama.cpp `fb8774a7` + `llama-cuda-verify.patch` with the MUL_MAT_ID fix of
`../2026-12-17-rtx3090-mmid-width8`, DFlash2 drafter `dflash2-Q8_0.gguf` (sha256 `1e439e77...704a`, the same file as
#94/#106), neuralsplice main at `1306cce` plus the changes of #175. Main moved to `fec20e2` after the run; its
changes to the pinned sources were comment-only. This is the run that fix makes possible: before it, this
configuration failed calibration and ran one row at a time.

## Result: lossless, and slower than plain decode

| | tok/s | vs plain |
|---|---:|---:|
| plain worker (A, 6 legs x 12 prompts) | **113.90** | 1.000 |
| managed K=7, DFlash2, verify_limit 8 (B, 6 legs x 12 prompts) | **57.48** | **0.505** |
| managed, without the first (cold) leg B1 | 69.11 | 0.607 |
| managed, last three legs B4-B6 | 74.41 | 0.653 |
| managed, each prompt's fastest leg vs plain's fastest | 82.76 | 0.706 |
| best single prompt (`preason-3`, accept_len 3.24) | | 0.993 |

Token parity: **180/180 legs** raw-token-identical to the first stock llama-server pass (`receipt.json`
`token_parity`). Every managed leg shows `calibration rows=0 rollbacks=0 -> on`, `verify_limit=8`, drafter admitted
(`worker-admission.txt`); every plain leg `verify_limit=1`. Managed decode is lossless at width 8 on this card and
it does not pay.

## Protocol

`panel.py` over `abba.py` (the #94/#106 driver), 12 prompts (4 domains), 192 decode tokens, greedy. Order:
stock llama-server S0 and S1 (warm-up and reference), a warm-up managed and plain leg, then
`B1 A1 A2 B2 B3 A3 A4 B4 B5 A5 A6 B6` (three B A A B blocks, set with the new `ORDER` variable of `abba.py`; the
default order is unchanged), then stock S2. Each leg starts a fresh worker and times decode after the worker
reports ready. The card held a 1.8 GiB resident neighbour; it peaked at 18,300 MiB total, under the 20,000 MiB
watchdog (`card.txt`). `meta.json` records the run; its `commit` is a local snapshot of the tree, not a repository
commit.

## Why it loses: the cost of an exact verify row

Pooled over the 6 managed legs (5,786 rounds): 5.91 verify rows per round, **6.23 ms per verify row**, 3.0 ms of
drafting per round, 2.295 tokens committed per round. That is 17.4 ms per committed token against 8.78 ms for a
plain step. A verify row costs about 70% of a whole plain step: the patch makes every row run the single-row
kernels so it is bit-exact, which shares almost no weight reads across the rows. For a round of this width to
break even it would need about 4.6 committed tokens per round; the panel committed 2.3. The earlier 3090 receipt
measured the same shape at width 4 (16.4 ms against 8.2 ms for one row) and found its optimum at K=2 (1.06x on
held-out prompts); this run is the K=7 end of that curve, which the exactness fix makes reachable.

So on this card exactness at width 8 is necessary but is not what limits speed. The lever is the cost per verify
row, not the ring width.

## What this run does not show

- **The first managed leg is cold, and the cause is not isolated.** B1 ran at 31.2 tok/s with 62.7 ms of verify per
  round, against 28-35 ms for B2-B6 on the same prompts; the plain legs did not move (112.9-115.3 tok/s). Stock
  llama-server had already read the model twice. This is the same "first managed leg is slowest" the 12-16
  receipt left unattributed. The pooled 0.505 includes it; 0.607 excludes it.
- **Stock is not a clean reference here.** Stock llama-server ran 111.2 tok/s in S1 but 63.9 in S2, and the box's
  load average was 6-8 with other tenants (`card.txt`), so the pooled stock figure (81.1) in `receipt.json` and its
  `speedup_vs_stock` (0.71) should not be quoted. Against S1 the plain worker is 1.02x stock. The plain worker's own
  legs were steady, which is why the comparison above is against plain.
- **K=7 only.** K=2 and K=3, where the earlier receipt found its best points, are not rerun here.
- Ingest time (`prefill_s` in `rows.json`, short panel prompts) was 0.54 s on average in plain legs against 0.15 s
  in managed legs. That is not explained and says nothing about the reported first-token latency of long prompts.
- One card, one model file, one drafter, 12 prompts.

## Files

`receipt.json`, `meta.json`, `rows.json` (every leg, token IDs included), `panel.out.txt`, `worker-admission.txt`,
`card.txt`.
