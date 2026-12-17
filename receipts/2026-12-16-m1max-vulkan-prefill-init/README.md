# M1 Max Vulkan: prefill_s measured worker init — fixed ready-gated startup

## Claim

The 0.84x "managed slower than plain" figure from the 2026-12-16 M1 Max Vulkan
panel was a harness artifact: `run_one` spawned `ls-worker-llamacpp` and launched
`splice-core drive` immediately, never waiting on `--ready-file`. The drive's
first produce lands in the channel and `prefill_s` (driver `t0..t1`) therefore
includes the worker's remaining init: model load plus the Qwen4 split-VERIFY
calibration context, probe forwards and drafter admission (~33 s warm on the
M1 Max for arm B vs ~5 s for arm A). Decode itself was never slower.

## Fix

1. Worker (`layer-splice/native/ls_worker_llamacpp.cpp`): the ready file is now
   written after model load, calibration and drafter admission but BEFORE the
   `lsp1_channel_open` calls (those channel files are created by the drive
   process, so ready could not be written after them — gating on the old
   ready position deadlocks for 300 s and the worker dies with
   "channel open failed").
2. Harness (`receipts/2026-12-15-gb10-dflash2-managed-decode/abba.py`,
   `receipts/2026-12-15-gb10-q4km-heldout-split-verify/abba.py`): `run_one`
   waits up to 1200 s for the ready file (and fails fast if the worker exits)
   before launching `drive`. `panel.py` inherits this via `base.run_one`.

## Measurement (Apple M1 Max under Linux, Vulkan/Asahi ICD, GPU lock held)

cos401-qwen4-35b-jwcore-r13-IQ2X-mix, drafter ngram-simple, SPEC_K=3,
1 prompt (pcode-1, 192 decode), legs S0,S1,A,B,S2, all five token streams
identical to the stock reference (5/5).

| leg | prefill_s before | prefill_s after | decode_s | tok/s |
|-----|------------------|-----------------|----------|-------|
| A (plain)   | 7.07  | 1.81 | 7.04  | 27.29 |
| B (managed) | 34.72 | 3.00 | 6.25  | 30.74 |

worker init to ready, warm cache, measured live: A ~5 s, B 33.09 s.
B hop-0 ingest compute 1794 ms vs A 1805 ms — ingest identical; the delta
was init, not compute.

Decode pooled: managed 30.74 tok/s vs plain 27.29 tok/s = 1.126x (1.132x vs
stock), accept_len 0.291, tokens_per_round 1.291 — unchanged by the fix, as
expected: the artifact lived entirely in the prefill window.

## Correction (review fix, second measurement)

The first fix wrote the ready file before the in-worker drafter was built
and admitted, so with a real draft model the draft-model load and both
admission probes would still have leaked into `prefill_s`, and the door's
`/v1/splice/ready` would have said ready too early. The verify-limit
calibration and the drafter build/admission now run before the ready
write (still before the channel opens). The ngram-simple numbers above
are from the intermediate binary and are upper bounds for arm B; the
corrected binary measures B prefill_s at 1.804 s on the same panel (A 1.830 s),
parity and decode unchanged (5/5 legs, managed 30.72 vs plain 27.30 tok/s = 1.125x).
(see `panel-readywait2.log`).

## Notes

- End-to-end wall (prefill+decode) for a single 192-token request is now
  A 8.84 s vs B 9.25 s: the remaining B prefill cost is the first managed
  round's verify landing inside the prefill window, not init.
- The real startup cost is still worth a follow-up: the split-VERIFY
  calibration builds a second full context per worker start. Lazy or cached
  calibration would cut the 33 s B-worker start.
