# Post-launch backlog

Open findings from the final review. Line numbers refer to the reviewed snapshot, before the engine-door fixes.

## S1 (Security, Privacy & Release Readiness)
- **P1/P2:** `layer-splice/native/splice-core/src/engine_door.zig`: default `ServeConfig.listen` to `"127.0.0.1"` (like `door.zig:28`); strip `\r`/`\n` in `accessLineBody` to prevent log injection; bound `FrameRelay.feed_buf` if upstream SSE omits `\n\n`.
- **P1/P2:** `layer-splice/layersplice/splice_cli.py:765,780,785,799`: avoid predictable `/tmp/splice-{session}-*.log` symlink clobber in world-writable `/tmp`, and reject `/` or `..` in `--session` before `shutil.rmtree(shm_dir)`.
- **P2:** `composer/src/hccomposer/relay.py:94`: return `LimitedServer` instead of bare `ThreadingHTTPServer`.
- **P2:** `tools/cr-fast-stage.sh:91,95,110-111`: avoid predictable `/tmp/ldd.out`, pass `HF_TOKEN` via stdin/config instead of `curl` argv, quote `\$SRC_ARG`.
- **P2:** Clean benign leftover lab harness banner (first line) in `xkv-bridge/receipts/2026-12-09-gb10-m1-max-qwen38-27b-hybrid/logs/m1-max-probe.log:1` and generic local hostname comments in `composer/src/hccomposer/service.py:60` / `composer/tests/test_service.py`.

## S2 (Correctness, Concurrency & Memory Safety)
- **P1:** `layer-splice/layersplice/engines/sglang_backend.py:411`: `_req_slots` uses bare `torch.int64` instead of `self._torch.int64` (`NameError` on `kv_export_records()`/`kv_import()`).
- **P1:** `layer-splice/layersplice/auto_router.py:350-360,448-456`: `probe_engines()` marks `mlx-lm`/`omarchy-mlx`/`omlx`/`phosphene` `spawnable: True` on Linux without `mlx`, and `decide()` doesn't filter MLX workers out for `p.fmt == "gguf"`.
- **P1:** `spec-fabric/src/specfabric/front_door.py:524`: `on_tokens` calls `engine_detokenize(legs.tok_url, emitted)` over full `emitted` list on every batch (`O(T^2)` HTTP payload/detokenize on long generations).
- **P1:** `spec-fabric/src/specfabric/adapters.py:437-440,472-477`: `MlxVerifyGreedy._trim()` calls `_reset_cache()` whenever any layer is non-trimmable (`O(T^2)` full re-prefill on hybrid/sliding-window models).
- **P1:** `layer-splice/native/splice-core/src/tier2_bridge.zig:180-202`: `Tier2Bridge.open` mmaps `SHM_BYTES` without verifying `fstat(fd).st_size >= SHM_BYTES` (`SIGBUS` risk on truncated file / create race).
- **P2:** `layer-splice/native/splice-core/src/trace.zig:151,165,175-176`: non-wrapping `u32` arithmetic overflows after `2^32` events; `pending_drop` swapped to `0` when `t == h`.
- **P2:** `layer-splice/native/splice-core/src/mailbox.zig:262,297-303` & `layer-splice/native/lsp1.c:368-380`: `n *= d` over 3 `u32` dims can overflow `u64` in `peek()` on corrupt SHM; `LSP1_SHM_DIR` override ignored on Linux.
- **P2:** `layer-splice/native/splice-core/src/coherence.zig:228`: `@as(u64, 1) << @intCast(w)` panics if `WatchParams.accept_window >= 64`.
- **P2:** `layer-splice/layersplice/worker_mlx.py:32`: lazy-import `mlx.core` inside `main()` like `worker_phosphene.py` for 80/80 CPU-only import safety.
- **P2:** `composer/src/hccomposer/hybrid_drafter.py:46-50,119-121`: `@property def trigger_threshold(self, max_drafts=4)` signature bug; `allocate_rng_slots` advances by `count^2` instead of `count`.
- **P2:** `spec-fabric/native/sf1_verify.cpp:438,458`: guard `B_GENERATE` before `B_PROMPT` (`last_idx = -1` UB).
- **P2:** `layer-splice/native/ls_worker_llamacpp.cpp:962`: check `lsp1_produce` return value for `SEND_LOGITS` fp16 payload.

## S3 (Benchmark & Measurement Integrity)
- **P2:** `docs/BENCHMARKS.md:212`: rejected-control `online` prose aggregate `129.8346` printed as `129.84` instead of `129.83`.
- **P2:** Commit held-out runner script (`heldout.py`/`heldrun.py`) under `layer-splice/tools/` for turnkey third-party re-execution.
- **P2:** `tools/real_prose_abba.py:61-62`: fail closed or flag estimated token count instead of silent `len(text) // 4` fallback if server omits `usage.completion_tokens`.

## S4 (Empirical Breakthrough & Press-Worthiness)
- **P1:** Bridge `splice up` quickstart to headline speculative decode with prebuilt binaries or 1-command single-GPU speculative quickstart.
- **P1:** Extend exact batched verification beyond Blackwell (`sm_120`) and dense `Qwen3` (`4B`/`14B` -> `Llama`, `Qwen3.5`, RTX 4090/Metal/Vulkan) and win pooled on Apple Silicon + non-copy prompts (`146.77` vs `147.27` on 5090).
- **P1:** Land end-to-end two-host `xkv-bridge` win beating BOTH standalone hosts over 10GbE/100GbE and fix `27B` hybrid `0/12` parity failure.
- **P2:** Earn the learned-controller win empirically (`SPLM` beating plain/heuristics online; live non-replay Tier-2 ANE `Neural Conductor` beating period+rejection rules).
- **P2:** Root-cause `5060 Ti` Xid 32 noted at `docs/BENCHMARKS.md:155-161`.

## S5 (Architecture, Novelty & Paper Defensibility)
- **P1:** Fix Seam 2 (`kv`) doc contradiction in `docs/EXTENDING.md:81-104` (remove nonexistent `matched_gguf.py` layout-list instruction; update snippet to real `EncodedTensor` + `xkv.wire.Writer/Reader` contract; add engine registry in `xkv/service.py`).
- **P1:** Document/add plugin hook for Seam 4 (`tier2`) in `docs/EXTENDING.md:124-135` (`Tier2Worker` / `--model-module` matching `infer_snapshot`).
- **P1:** Align Zig version hint in `tools/splice_verify_pr.py:90` (`0.17.0` -> `0.17.1`) and clarify `--metacontroller on` vs `online` hook in `docs/EXTENDING.md:106-114`.
- **P2:** Rename pre-rebrand internal namespaces before OSDI/MLSys paper artifact submission (`formal/lean/Hcf*.lean` -> `NeuralSplice.*`, `hccomposer`/`hc-composer` legacy labels, `metacontroller.zig:140` mislabeling Tier-1 `KVPolicy` as Neural Conductor).
- **P2:** Expand `docs/prior-art-survey-2026-12-07.md` with explicit side-by-side comparisons against LayerSkip, Mixture-of-Depths (MoD), llm-d, and Allotrope for paper Related Work.
