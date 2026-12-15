# nanoattention behind the generic hooks: live raw-ID parity (engine closeout Plan 6/10)

**Date:** 2026-12-15
**Branch head:** `a4296513c816d83d139cb7e4ccd6df63331042e1` (engine `a246cc0`, receipt `41ca66d`, contract `99f5805`, behavioral DRAFT test `bdbbc20`, patch budget `a429651`; the commit after them rewrites only this receipt)
**Status of this head:** partly rerun. The nine single-engine tests passed at this head's content (`gate-single-engine.txt`). The other seven were not rerun at this head; for them the evidence is the full run on the pre-rebase content (`gate-quiet.txt`). That split is Main's ruling of 05:19 CST: review and merge on the single-engine evidence, and state the dual-engine memory requirement rather than wait for it.
**Host:** Mac Studio, Apple M1 Ultra, 128 GB unified memory, macOS 26.6.2, arm64
**Question:** Driven through the shared generic hooks and the real SHM worker, does the nanoattention engine reproduce its own public driver's greedy token ids without loss, across partial forward, DRAFT, rewind and KV transfer?

**Answer:** Yes for everything this fixture can exercise. At this head: **9 passed, 0 skipped** among the nine single-engine tests (390.57 s). On the pre-rebase content: **15 passed, 1 skipped** in one full run (1005.40 s), the skip being the EOS finish path. Two contract paths are refused by name on this model and therefore have no positive hardware evidence here (the BF16 wire KV handoff, and the generic residual-only MoE chain).

## What was rerun at this head, and what was not

Each loaded engine copies its 22.6 GB checkpoint into GPU buffers that cannot be swapped (see Memory), so a test that holds two engines at once was budgeted about 55 GB reclaimable to run without displacing other processes. During this window the Mac Studio had 4 to 14 GB reclaimable most of the time, and three attempts at the full gate were each stopped by the runner's own ceiling within 24 to 78 seconds, before the first test completed. Per Main's ruling the gate was split.

Two corrections to those numbers, found by reading the driver afterwards and recorded so nobody plans hardware on the wrong figure. **55 GB is a budget, not a measured minimum:** it is what no displacement costs under the one-engine measurement, and the full gate did complete once at 33 GB reclaimable under absolute ceilings. **One of the seven tests holds four engines, not two:** the MoE test's wire part starts all four stage workers at once, each opening the full model, and it passed in that full run, which the 22.6 GB-per-engine figure does not explain. So the figure is a measurement for one engine, and the multi-engine peak was never measured.

- **Rerun at this head: nine tests that hold one loaded model at a time**, selected by name (full span, the rewind matrix, the five KV tests, EOS finish, truncation finish). Launched with 37 GB reclaimable and 13.4 GB of swap used, under a 1.5 GB swap-growth cap, from the committed tree: nine repo files and five upstream files hash-compared, worker and objects clean-rebuilt from those sources. Result: 9 passed in 390.57 s, no stop. Raw output: `gate-single-engine.txt`.
- **Not rerun at this head:** the other seven (adjacent split, the MoE test with its wire part, the wire DRAFT matrix, the ingest-order test, lifecycle, and the two engine-level DRAFT tests, which the name filter dropped although they hold one instance). For these the evidence is the full run on the pre-rebase content.

What differs between the two contents, measured with `git diff --stat` over the files the gate exercises:

- **Mailbox** (`lsp1.c`, from main): saturating arithmetic on corrupt shape words, and `LSP1_SHM_DIR` honored on every OS (the macOS default path is unchanged). No change to frame shape, flags or timeouts.
- **Backend** (`ls_nano.zig`, contract commit): the KV descriptor mirror renamed to the header's names (same layout; a unit test compares it field for field with `ls_engine.h`), the dtype and flag literals replaced by constants pinned to `lsp1.h`, and the capability text reworded to the validator's states.
- **Patch**: a four-line header naming its base. The diff body is byte-identical to the full run's.
- **Makefile and the backend's fake device** (`test_nano.zig`): the nanoattention rules, and the same rename in the test device.
- **Unchanged:** the driver, the live test file, the shared header and the generic worker.

None of that is assumed to leave a hardware result unchanged; the single-engine tests above are the measurement.

## Build under test

| item | single-engine run (branch head) | full run (pre-rebase content) |
|---|---|---|
| upstream | `justrach/nanoattention` at `956bd7b95c8520f17ded64b7c5632caeb3248497` plus `layer-splice/native/nano-ls-partial.patch`, 733 lines, sha256 `bfaab6781c48d17f3455a925a49afdf317f9675d4b4902e48c316dc32fdbe8ca` | same pin plus the same diff without its four-line header, 729 lines, sha256 `84cbed95ceabc444dae21ee3557aa9547897534e3b5c67a5444e0c51f30b8972` |
| toolchain | Zig 0.17.0 (aarch64-macos); library built `zig build nano-ls -Doptimize=ReleaseFast` | same |
| `libnano_ls.a` | sha256 `d48e80f80024504869671c4970f74dd7fc700d953694b2c9444910d153cf6068` | the same file |
| `ls-worker-nanoattention` | sha256 `e6c97f6dc5bd6dc947e5a866cc5eedf818e79ab6f07bc70f17e9eb170dca56c6` | sha256 `7f6b181daec3144bdec2b659d21fa1695a0b108bf3c4a07d3002a447c35a1a3b` |
| `ls_nano.o` | sha256 `6ff3cbd6a39bb64a508f02affbad00fe76305eb78bb3f62e22a7bc4f95c9f593` | sha256 `b72492fecc438d58f6806027b45c8fbc83962931b556400426e3906cca4f6e79` |
| `lsp1.o` | sha256 `6619f22bdebf01e25dd28b148673886c31d37be194a63e6f52ccb6294b9d0393` | not captured |
| `ls_worker_generic.o` | sha256 `e17a8e958b84b4642364a1e319fabf6dc7f1c6454ed2475f7d15a1017a1597a7` | not captured |
| model | `flint-int4` (`FlintForCausalLM`): 49 layers (0–1 dense FFN, 2–48 MoE with 256 routed + 1 shared expert), hidden 2048, vocab 150144, INT4 checkpoint 22,568,912,600 bytes in 5 shards, native FP32 K/V |
| decoding | context 512, greedy argmax |

The five patched upstream files on the host were hash-compared with the patch result before the run.

## Reference (the model's public driver)

`flint generate <model> --tokens <prompt ids> --max-tokens 32 --context 512`

- prompt ids (13): `630,53610,68052,14497,61387,1236,269,2851,12458,9328,471,34611,13`
- reply ids (32): `450,53610,68052,14497,61387,1236,269,2851,12458,9328,471,34611,13,450,53610,68052,14497,61387,1236,269,15751,375,1286,2851,12458,9328,471,34611,6,38298,13,450`
- sha256 of the comma-joined reply ids: `15a75769a9cb520ba71e5563b1e68c080cef81973e3dc78a723147b7dbe64acf`
- stop reason at 32 tokens: `max-tokens` (this reply does not reach an EOS id; the 160-token case is under EOS finish below)

## Per-test result

Raw output and provenance: the full run in `receipts/2026-12-15-nanoattention-engine-live/gate-quiet.txt` and `provenance.txt`; the single-engine run at the branch head in `gate-single-engine.txt`.

**Rerun at the branch head:** tests 1, 6, 8, 9, 10, 11, 12, 13, 14. **Not rerun at the head (pre-rebase evidence only):** 2, 3, 4, 5, 7, 15, 16.

| # | test | result | what it proves |
|---|---|---|---|
| 1 | `test_partial_full_span_ids_match_nano_run_json` | pass | engine-level full span (all 49 layers) equals the public driver's ids |
| 2 | `test_partial_adjacent_span_split_ids_exact` | pass | a plain layer-span cut (0:24 then 24:49) equals the public driver's ids |
| 3 | `test_partial_moe_shared_routed_part_cuts` | pass | per-layer composition (attention → routed experts → shared expert → norm) on one instance: each MoE layer's residual equals the intact MLP bit for bit, ids equal the public reply, dense layers refused by name, the generic residual-only chain refused by name |
| 4 | `test_partial_serial_draft_k1_k3_k8_pos_history` | pass | DRAFT at K=1/3/8: every proposal equals the greedy chain, positions advance by K, rewind restores exactly |
| 5 | `test_partial_draft_before_first_verify` | pass | a cold DRAFT before any forward equals the chain |
| 6 | `test_rewind_transactional_acceptance_matrix_and_ring_wrap` | pass | rewind to full, partial and zero keeps, including the window edge: the continuation equals the unwound chain and the public reference |
| 7 | `test_wire_full_commit_reset_three_orders_exact` | pass | through the real SHM worker: three ingest orders agree and reproduce all 32 public tokens |
| 8 | `test_kv_export_descriptor_bytes_exact_bf16_boundary` | pass | the descriptor path refuses FP32 K/V by name; the raw export's descriptors and byte counts are exact and stable, including at the window edge |
| 9 | `test_kv_import_fresh_process_exact_round_trip` | pass | export in one process, import in a fresh process: the continuation equals the generated tokens |
| 10 | `test_kv_refusal_rollback_truncation_stale_window_dtype` | pass | eight scenarios: truncated blob, short bytes, ring shift, KV-head count mismatch, stale position, window − 1, window + 1, dtype flip: each refused by name, the partial install rolled back, prior state intact |
| 11 | `test_kv_payload_corruption_has_no_checksum_contract` | pass | with no checksum on the wire, a corrupted payload is either refused or installed bit for bit (re-export equals the installed image) |
| 12 | `test_kv_descriptor_layout_and_validation` | pass | the upstream checkout's own descriptor unit tests (layout, exact lengths, ring order) |
| 13 | `test_live_eos_finish_counts` | **pass at the head; skip in the full run** | EOS finish through the worker: ids equal the public reply and the stop token, finish count exact, on the run whose 160-token reference reached a stop token; see below |
| 14 | `test_live_verify_truncation_counts` | pass | a truncation-limited run through the worker reproduces the public driver's 12 ids and its count |
| 15 | `test_live_draft_acceptance_matrix_k13_8` | pass | wire DRAFT at K=1/3/8 with forced acceptance 0, K/2, K, 0: cold draft, every proposal segment against the greedy continuation, post-draft tail, two RESETs |
| 16 | `test_lifecycle_reset_cancel_interleave_handoff_counters` | pass | three RESETs (hop counter returns to 1), a cancelled in-flight reply then RESET re-verifies exactly, two interleaved sessions each reproduce their own public reply, handoff refused by name |

## EOS finish (test 13): passed at this head, skipped in the full run; the difference is not explained

The public driver stops only when the model emits one of its EOS ids (`150001, 150003, 150005, 150018`); it has no forced stop. The test builds its own 160-token reference with the public driver and skips, rather than passing vacuously, when that reply ends at the limit.

- **Full run (pre-rebase content):** the reference ended at the limit, so the worker's EOS path (`END_OF_SESSION` instead of `SEND_LOGITS`, with exact finish counts) was not exercised. Recorded as a skip, not a pass.
- **Single-engine run (branch head):** the reference reached a stop token, and the worker's EOS path was exercised: its ids equal the public reply, the last id is the stop token, and the finish count is exact.

Same model, prompt and arguments in both runs, and a different stop reason. Two candidate causes, not separated here: the public driver binary (`zig-out/bin/flint`, built once by hand and never hashed) may have been rebuilt between the runs, or its 160-token greedy reply is not stable from run to run. A back-to-back double run was prepared to tell those apart and was not run: Main held the Mac Studio off limits at 06:17 CST.

What that means for this receipt: every parity claim is against references of 32 tokens or fewer, and those reproduced the same reply (sha256 `15a75769a9cb520ba71e5563b1e68c080cef81973e3dc78a723147b7dbe64acf`) in every run. The public driver's stability beyond that length is not established. Test 13's pass is evidence for the EOS path on the run it passed in, not for a stable fixture. Truncation finish (test 14) is verified in both runs.

## Refused by name, therefore not positively verified here

- **BF16 wire KV handoff.** The generic worker exports dense unwrapped native BF16 only; on this FP32-native model it dies with `kv export unsupported: KV export: only dense unwrapped native BF16 is supported (dtype 3)`. The refusal is verified; the BF16 export → fresh process → import → continue path has no hardware evidence in this receipt (its continuation relation is asserted in the test for a BF16 model).
- **Generic residual-only MoE chain.** The wire carries only the residual, not the pre-MLP norm or the routed sum, so a routed/shared chain through the generic worker is refused before any mutation. The split itself is proven engine-level (test 3) with direct handoffs.
- **MoE split configuration.** The routed/shared stages run only under the exact kernel set they mirror (default row tiles, no prepared, affine, fixed or parallel variants). Anything else refuses by name.
- **Raw FP32 K/V transfer** is a test-only ABI beside the descriptor path.

## Not claimed

One model, one prompt pair, one host, greedy decoding only. Nothing here is a performance claim: no speedup is asserted for DRAFT, the MoE split, or KV transfer.

## Open engine finding (found by this harness, not caused by the patch)

In the KV import scenario, a reference model opened **in the same process** as the import model produced a degenerate greedy chain (a repeated-id loop), and the import continuation matched that wrong chain. With the reference tokens produced by a separate process, the fresh-process import is exact (test 9). The exported K/V was checked complete and stable first (positions 0–22 byte-identical across 23- and 24-step exports). Not root-caused. The harness never opens a reference model in the import's process.

## Memory

A loaded nanoattention engine is not only a memory map. The shim's `Buffer.upload` copies every tensor into a Metal buffer (`src/metal.zig`), so each engine instance holds a private copy of the checkpoint in shared GPU storage: about 22.6 GB for `flint-int4`, and it cannot be swapped. Only about 185 MB of an instance shows as anonymous pages. An earlier version of this receipt counted only those and called an instance a 185 MB mmap. That was wrong.

What that means for hosting this gate: budget about 23 GB per concurrent engine instance. The gate holds one instance in the single-span engine-level tests and two in the split and wire tests. The full run above was launched with 33 GB reclaimable (free plus file-backed pages) and 13.5 GB of swap used and stayed under the runner's 26 GB ceiling, but its swap peak was not recorded, so it is not evidence that the gate ran without displacing other processes' pages. Three later launches with 13 to 28 GB reclaimable each raised swap used by 3.5 to 6.3 GB within 24 to 78 seconds, before the first test completed, and swap fell again once the job was stopped. The runner requires 55 GB reclaimable for a full-gate run and 30 GB for a single-engine run, and stops the job if swap used grows more than 1.5 GB above its value at launch.

## Runner

The full run above used a lease and absolute ceilings: launch only with at least 30 GB reclaimable (free plus file-backed pages), and kill the job if swap used exceeds 26 GB, the swap file exceeds 28 GB, or reclaimable memory falls below 2 GB. Those numbers were set on the wrong belief that the job itself needed under 1 GB (see Memory). The single-engine run at the branch head used the rule that belief should have produced, at one engine's scale: launch only with at least 30 GB reclaimable, and stop the job if swap used grows more than 1.5 GB above its value at launch, if the swap file grows more than 1.5 GB, or if reclaimable memory falls below 2 GB. A full-gate launch requires 55 GB, enough for two engine instances without displacing anyone. Several attempts in between, with 13 to 28 GB reclaimable, were each stopped by the ceiling in force at the time and are not evidence either way.

The quiet run names no tests. The per-test names in the table come from the collection order of the committed file and the position of the single skip in its progress line (13th of 16), which is `test_live_eos_finish_counts`. A verbose rerun for per-test names, on the pre-rebase content, was stopped by the 26 GB ceiling at 156 s; the cause was the job's own model load (see Memory). Its output is in `provenance.txt` for visibility and is not evidence either way. The single-engine run was quiet too; its nine names come from `pytest --collect-only -q` with the same selection expression and are listed in `gate-single-engine.txt`.

## Reproduce

```
export NANO_SRC=<nanoattention at the pin, patch applied, ReleaseFast library built>
export MODEL=<flint-int4>
make -C layer-splice/native ls-worker-nanoattention NANO_SRC="$NANO_SRC"
pytest -v -rs layer-splice/tests/test_nano_lsp1_live.py
```

Without `NANO_SRC` the file skips with that reason; a set-but-invalid `NANO_SRC` fails.
