# Send-buffer staging (B=16) + dual-ring adaptive backpressure

`xkv.transport.send` now gathers finished frames into one contiguous staged
buffer per batch before the write. The packing is `stage_batches`: at most
`STAGE_FRAMES` = 16 frames and `STAGE_BYTES` = 1 MiB per batch, order
preserving, a frame larger than the byte capacity staged alone. Two bounded
rings pace the pipeline (framed frames awaiting staging, staged buffers
awaiting the wire), and the staged batch's byte capacity follows the wire: a
send the socket had to split halves it toward a 64 KiB floor and a clean
one-call send doubles it back. Bytes on the wire are identical to the
unstaged stream, frame for frame.

## Measured

Stream: the `transport_bench` Llama-3.1-8B shape (32 layers, 8 KV heads,
D 128, 4096 tokens, bf16, 512 MiB), sender only, a counting socket that
accepts every byte (`bench_stage.py calls`).

| stream | frames | send calls per-frame (batch of 1) | send calls staged B=16 |
|---|---|---|---|
| 32 KiB chunks (16-token chunks) | 16387 | 16387 | 6375 |
| 2 MiB chunks (1024-token chunks) | 259 | 259 | 258 |

On the small-chunk stream staging cut send calls 2.6x even with a socket that
drains instantly: the stager flushes a partial batch whenever the framed ring
runs dry, so coalescing is latency-first and batches only fill toward 16
frames when production runs ahead of the wire. On the 2 MiB-chunk stream
every chunk frame already exceeds the 1 MiB staging capacity, so each stages
alone — one call per frame, unchanged.

Loopback round-trips of the 512 MiB stream (2 MiB chunks, real socketpair,
receiver CRC-verifying): pre-change code 20.73 s median / 16.48 s best over
five runs; staged code 17.11 s median / 13.10 s best, second batch 20.54 s
median — overlapping the baseline inside the shared container's run-to-run
noise. The loopback is bound by the receiver's CRC and array work, and the
staged path adds one linear byte copy per batch. Treat the call counts above
as the deterministic signal and the loopback seconds as host-noise-bound.

Byte identity is pinned by tests: `test_staged_sending_costs_one_call_per_
batch_with_identical_bytes` asserts the counting socket received exactly the
unstaged reference bytes in both arms, and the planner tests assert the
batches concatenate to the stream's bytes.

## Tests

`python3 -m pytest` in `xkv-bridge`: 359 passed, 3 skipped — including the
new planner, call-count, byte-identity, congestion-shrink and adaptive-floor
tests, and every pre-existing transport test unchanged (the stalled-producer
pacing test now also pins the flush-when-idle policy: a partial batch reaches
the wire while the producer still holds the next layer).
