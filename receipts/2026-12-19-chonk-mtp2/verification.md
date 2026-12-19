# NemoChonk MTP-2: CPU and protocol verification

Base: `joshuaswarren/neuralsplice@30cb6e6bf41637e4b8fb610f9b13602ff00b12c1`. Host: Linux x86-64.

This run did not load weights, link a GPU worker, or measure PCIe overlap, throughput or VRAM use.
It does not qualify a backend for `draft_verify`.

## Inputs

1. [llama.cpp 80ca635e](https://github.com/ggml-org/llama.cpp/tree/80ca635e13fe0baadbb82861e5937b0400ce7ba2).
2. [V3sr/chonk.cpp, MIT, v1.1 patch](https://github.com/V3sr/chonk.cpp/blob/5459f38dbd5105e81a12c5896e9b68b7ffcb3a2f/release_bundle/chonk-v1.1.patch).
   SHA-256: `df74719a70ef1d2e8987af7cdba0a7bc1a9aab2a3f20da606bbd1c9446cbd1ba`.
   Use only this patch from the bundle, not the v2 patches.
3. `layer-splice/native/llama-chonk-mtp2.patch` from this change.

Before the change, `coreglass xray --summary --top 2` read the existing RTX 3090 profile
`receipts/2026-12-17-rtx3090-mmid-width8/xray/iq3xxs-w1-4.json`.
It reported no spills for `mul_mat_vec_q`. It was not a NemoChonk run.

## Results

| Check | Result |
| --- | --- |
| Apply the overlay with `patch -p1 --fuzz=0` | All seven files passed |
| `g++ -std=c++17 -fsyntax-only` on `ggml-backend.cpp`, `llama-context.cpp`, `llama-moe-cache.cpp` | Passed |
| Worker and `test_cuda_verify.cpp` with `-Wall -Wextra -Werror -fsyntax-only` | Passed without common, with common, and with common plus Chonk |
| Chonk ClassLRU and Vulkan prefix planner | Passed repeated hits, duplicate routes, cross-layer eviction, overflow refusal and bank hazards |
| Chonk CPU GDP3, one 128 by 64 head | 5/5 two-row and three-row outcomes matched serial state, output and continuation. Rejected tails failed the wrong-slot control. |
| Native managed, economics, draft selection, Strata and Strata Q4 | All five executables passed. LSP1 covered K=0, 1, 2, rejected EOG and statistics. |
| Zig 0.17.1 driver, filter `managed` | 4/4 passed, including absent acknowledgement and inconsistent counts |
| Python 3.12.13, pytest 9.2.0, NumPy 2.5.5 | 217 passed, 10 subtests passed, 1 skip: `test_find_repo_native_binary` needs `ls-tokenizer` |
| Real `splice-core` HTTP door with Strata test workers | Three requests matched the reference chain. Four temperature calls, stream termination and greedy recovery passed. |
| `test_splice_core_door_contract.py` | 2/2 passed |

The CPU checks used pinned headers, the affected engine translation units and the upstream CPU function definitions.
The GDP test uses the Chonk patch's scalar kernel and llama.cpp's `ggml_vec_dot_f32`, not a substitute algorithm.
The Strata workers test protocol behavior only. Counter fixtures test refusal rules only.

## Reproduce

Use an existing `LLAMA_SRC` checkout at the pin above. Apply the upstream v1.1 patch first.
Run these commands from the NeuralSplice root with Zig 0.17.1 on `PATH`.

```sh
patch -d "$LLAMA_SRC" -p1 --fuzz=0 < layer-splice/native/llama-chonk-mtp2.patch
export PYTHONPATH="$PWD/layer-splice:$PWD/composer/src"
make -C layer-splice/native LLAMA_SRC="$LLAMA_SRC" all test-chonk-cache test-chonk-gdp \
    test_managed test_econ_gate test_draft_pick test_strata_worker test_strata_q4_worker
(cd layer-splice/native && ./test_managed && ./test_econ_gate && ./test_draft_pick && \
    ./test_strata_worker && ./test_strata_q4_worker)
python3 -m pytest -q -rs layer-splice/tests/unit/{test_chonk_counters,test_managed_supervisor,\
test_managed_auto_arm,test_rsi_per_machine,test_splice_cli,test_auto_router,test_mailbox,\
test_strata_q4_managed}.py composer/tests/test_service.py
(
    cd layer-splice/native/splice-core
    zig build -j3
    tmp=$(mktemp -d)
    zig translate-c -lc ../lsp1.h > "$tmp/lsp1.zig"
    zig translate-c -lc ../../tier2-ane/include/tier2_shm.h > "$tmp/tier2_shm.zig"
    zig test -j2 -lc --test-filter managed ../../tier2-ane/tier2_ane/seqlock.c \
        --dep lsp1 --dep tier2_shm -Mroot=src/driver.zig -Mlsp1="$tmp/lsp1.zig" -Mtier2_shm="$tmp/tier2_shm.zig"
)
(cd layer-splice/native && python3 test_strata_managed_door.py splice-core/zig-out/bin/splice-core)
SPLICE_CORE_BIN="$PWD/layer-splice/native/splice-core/zig-out/bin/splice-core" \
    python3 -m pytest -q layer-splice/tests/unit/test_splice_core_door_contract.py
```

## Live gate (not run here)

Use a shared CUDA build on an RTX 5060 Ti or RTX 3090. Use a shared Vulkan build on an Arc Pro B60.
Build `llama-common` and `llama-tokenize` in `LLAMA_BUILD`. Set `TARGET` to the trunk GGUF and `MTP` to its draft GGUF.
Choose a cache budget after you reserve space for the trunk, draft, KV and compute buffers. The example uses 4096 MiB.

```sh
cd layer-splice/native
export LLAMA_BUILD
make -B LLAMA_SRC="$LLAMA_SRC" LLAMA_BUILD="$LLAMA_BUILD" ls-worker-llamacpp
python3 test_managed_live.py "$TARGET" --draft-spec draft-mtp --draft-model "$MTP" \
    --n-gpu-layers 99 --n-ctx 2048 --k 2 --raw -- --chonk-cache-mib 4096
```

The serial control keeps the cache and disables early fills and rollback. The managed run must issue early fills.
Both runs must show cache hits, GPU misses, uploads and zero CPU misses. Require both accepted and rejected proposals.
Compare raw IDs after resets, K=0 and watchdog rewinds, through `drive` and HTTP. A counter does not prove overlap.
Use a device timeline to measure concurrent transfers and compute before making a speed claim.

To select this path explicitly: `splice up "$TARGET" --draft-model "$MTP" --chonk-cache-mib 4096`.
