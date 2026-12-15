# nanoattention behind the generic hooks: live raw-ID parity (engine closeout Plan 6/10)

**Date:** 2026-12-15
**Engine commit:** `a246cc04241e6f5b34dea2803799023de62e8221`; contract commit `99f58053de9d4520ab67ac42800b2b345a0bbcea` (the commit after them rewrites only this receipt)
**Status of this head:** draft. The full run below was taken before the branch was rebased onto main and before the contract commit; the rerun at this exact head is owed (see "What changed since the run").
**Host:** Mac Studio, Apple M1 Ultra, 128 GB unified memory, macOS 26.6.2, arm64
**Question:** Driven through the shared generic hooks and the real SHM worker, does the nanoattention engine reproduce its own public driver's greedy token ids without loss, across partial forward, DRAFT, rewind and KV transfer?

**Answer:** Yes for everything this fixture can exercise: **15 passed, 1 skipped** in one full run (1005.40 s). The skip is the EOS finish path and is **not verified**. Two contract paths are refused by name on this model and therefore have no positive hardware evidence here (the BF16 wire KV handoff, and the generic residual-only MoE chain).

## What changed since the run, and why a rerun is still owed

The run below was taken at the engine commit's pre-rebase content, on base `20f5254`. Since then:

- **Mailbox** (`lsp1.c`, `lsp1.h`, from main): saturating arithmetic on corrupt shape words, and `LSP1_SHM_DIR` honored on every OS (the macOS default path is unchanged). No change to frame shape, flags or timeouts.
- **Backend** (`ls_nano.zig`, contract commit): the KV descriptor mirror renamed to the header's names (same layout; a unit test now compares it field for field with `ls_engine.h`), the dtype and flag literals replaced by constants pinned to `lsp1.h`, and the capability text reworded to the validator's states.
- **Patch**: a four-line header naming its base. The diff body is byte-identical to the run's (compared against the pre-rebase commit).
- **Driver and live test file**: byte-identical to the run's.

None of that is expected to move a hardware result, and none of it is assumed to. The gate is being rerun at this head on the same host from the committed tree (nine repo files and five upstream files hash-compared, worker clean-rebuilt from those sources). That rerun has been stopped more than once by its own memory ceiling while other lanes' work pushed the Studio's swap up, and it restarts only in a quiet window. Until its result replaces this section, the per-test table below is evidence for the pre-rebase content only.

## Build under test

| item | value |
|---|---|
| upstream | `justrach/nanoattention` at `956bd7b95c8520f17ded64b7c5632caeb3248497` plus `layer-splice/native/nano-ls-partial.patch` (729 lines, sha256 `84cbed95ceabc444dae21ee3557aa9547897534e3b5c67a5444e0c51f30b8972`) |
| toolchain | Zig 0.17.0 (aarch64-macos); library built `zig build nano-ls -Doptimize=ReleaseFast` |
| `libnano_ls.a` | sha256 `d48e80f80024504869671c4970f74dd7fc700d953694b2c9444910d153cf6068` |
| `ls-worker-nanoattention` | sha256 `7f6b181daec3144bdec2b659d21fa1695a0b108bf3c4a07d3002a447c35a1a3b` |
| `ls_nano.o` | sha256 `b72492fecc438d58f6806027b45c8fbc83962931b556400426e3906cca4f6e79` |
| model | `flint-int4` (`FlintForCausalLM`): 49 layers (0–1 dense FFN, 2–48 MoE with 256 routed + 1 shared expert), hidden 2048, vocab 150144, INT4 checkpoint 22,568,912,600 bytes in 5 shards, native FP32 K/V |
| decoding | context 512, greedy argmax |

The five patched upstream files on the host were hash-compared with the patch result before the run.

## Reference (the model's public driver)

`flint generate <model> --tokens <prompt ids> --max-tokens 32 --context 512`

- prompt ids (13): `630,53610,68052,14497,61387,1236,269,2851,12458,9328,471,34611,13`
- reply ids (32): `450,53610,68052,14497,61387,1236,269,2851,12458,9328,471,34611,13,450,53610,68052,14497,61387,1236,269,15751,375,1286,2851,12458,9328,471,34611,6,38298,13,450`
- sha256 of the comma-joined reply ids: `15a75769a9cb520ba71e5563b1e68c080cef81973e3dc78a723147b7dbe64acf`
- stop reason: `max-tokens` (the reply never emits an EOS id under greedy decoding)

## Per-test result

Raw output and provenance: `receipts/2026-12-15-nanoattention-engine-live/gate-quiet.txt` and `receipts/2026-12-15-nanoattention-engine-live/provenance.txt`.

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
| 13 | `test_live_eos_finish_counts` | **skip** | see below |
| 14 | `test_live_verify_truncation_counts` | pass | a truncation-limited run through the worker reproduces the public driver's 12 ids and its count |
| 15 | `test_live_draft_acceptance_matrix_k13_8` | pass | wire DRAFT at K=1/3/8 with forced acceptance 0, K/2, K, 0: cold draft, every proposal segment against the greedy continuation, post-draft tail, two RESETs |
| 16 | `test_lifecycle_reset_cancel_interleave_handoff_counters` | pass | three RESETs (hop counter returns to 1), a cancelled in-flight reply then RESET re-verifies exactly, two interleaved sessions each reproduce their own public reply, handoff refused by name |

## The skip is not a pass: EOS finish (test 13)

The public driver stops only when the model emits one of its EOS ids (`150001, 150003, 150005, 150018`); it has no forced stop. This prompt's greedy reply never does, so the worker's EOS path (`END_OF_SESSION` instead of `SEND_LOGITS`, with exact finish counts) was **not exercised on hardware**. The test skips with that reason rather than passing vacuously; it runs as soon as a fixture prompt that really reaches EOS is supplied. Truncation finish (test 14) is verified.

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

The checkpoint is memory-mapped: one engine instance adds about 185 MB of anonymous memory through this backend (132 MB through the public driver), and a single-instance run does not move swap. Numbers from a 0.2 s `vm_stat` sampler around one load each; they are context for hosts sharing the machine, not a benchmark.

## Runner

The run above used a lease and absolute ceilings, chosen so they need no attribution: launch only with at least 30 GB reclaimable (free plus file-backed pages), and kill the job if swap used exceeds 26 GB, the swap file exceeds 28 GB, or reclaimable memory falls below 2 GB. The rerun at this head uses tighter swap ceilings for a box whose swap file is smaller and busier: launch with at least 20 GB reclaimable, and only when swap used is under 13 GB and stable for two minutes; kill if swap used exceeds 16 GB, the swap file exceeds 18 GB, or reclaimable memory falls below 2 GB. The job's own footprint is under 1 GB anonymous (see Memory), so these ceilings stop it for the box's sake, not its own.

The quiet run names no tests. The per-test names in the table come from the collection order of the committed file and the position of the single skip in its progress line (13th of 16), which is `test_live_eos_finish_counts`. A verbose rerun for per-test names, on the pre-rebase content, was stopped by the 26 GB ceiling at 156 s when another lane's parallel build pushed swap past it; its output is in `provenance.txt` for visibility and is not evidence either way.

## Reproduce

```
export NANO_SRC=<nanoattention at the pin, patch applied, ReleaseFast library built>
export MODEL=<flint-int4>
make -C layer-splice/native ls-worker-nanoattention LS_BACKEND=ls_nano.o NANO_SRC="$NANO_SRC"
pytest -v -rs layer-splice/tests/test_nano_lsp1_live.py
```

Without `NANO_SRC` the file skips with that reason; a set-but-invalid `NANO_SRC` fails.
