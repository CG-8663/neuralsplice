#!/usr/bin/env bash
# GB10 DFlash2 managed-decode panel, build half (DGX Spark).
# verify tree: clean llama.cpp fb8774a7 + this checkout's llama-cuda-verify.patch, with llama-common
#   (the in-worker drafter links llama.cpp's speculators) and llama-tokenize.
# stock tree: clean fb8774a7, llama-server only, for the greedy reference and the stock speed arm.
# zig 0.17.1 comes from receipts/2026-12-15-gb10-q4km-heldout-split-verify/zig-fetch.sh (R edited).
set -euo pipefail
R=${R:-$HOME/scratch/fable-ns-proof2}
rev=fb8774a79f7138415cb6d48d5fc85c632bfcdc0f
jobs=${JOBS:-6}
native=$R/ns/layer-splice/native
export PATH=$R/zig-0.17.1:/usr/local/cuda/bin:$PATH
mkdir -p "$R/logs"

avail_gb() { awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo; }
[ "$(avail_gb)" -ge 20 ] || { echo "BUILD_REFUSED MemAvailable=$(avail_gb)GB < 20"; exit 3; }

for t in llama-v llama-s; do
    [ -d "$R/$t" ] || git clone -q --no-checkout "$HOME/llama.cpp" "$R/$t"
    git -C "$R/$t" checkout -q --detach "$rev"
    [ "$(git -C "$R/$t" rev-parse HEAD)" = "$rev" ]
done
if ! git -C "$R/llama-v" apply --reverse --check "$native/llama-cuda-verify.patch" 2>/dev/null; then
    [ -z "$(git -C "$R/llama-v" status --porcelain --untracked-files=no)" ] || { echo VERIFY_TREE_DIRTY; exit 1; }
    git -C "$R/llama-v" apply "$native/llama-cuda-verify.patch"
fi
[ -z "$(git -C "$R/llama-s" status --porcelain --untracked-files=no)" ] || { echo STOCK_TREE_DIRTY; exit 1; }

common=(-G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 -DCMAKE_BUILD_TYPE=Release -DGGML_CCACHE=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF)
cmake -S "$R/llama-v" -B "$R/llama-v/build-ls" "${common[@]}" > "$R/logs/cfg-v.log" 2>&1
nice -n 10 cmake --build "$R/llama-v/build-ls" --target llama llama-common llama-tokenize -j "$jobs" > "$R/logs/build-v.log" 2>&1 || { tail -30 "$R/logs/build-v.log"; echo BUILD_FAILED; exit 1; }
cmake -S "$R/llama-s" -B "$R/llama-s/build" "${common[@]}" > "$R/logs/cfg-s.log" 2>&1
nice -n 10 cmake --build "$R/llama-s/build" --target llama-server -j "$jobs" > "$R/logs/build-s.log" 2>&1 || { tail -30 "$R/logs/build-s.log"; echo BUILD_FAILED; exit 1; }

make -C "$native" LLAMA_SRC="$R/llama-v" LLAMA_BUILD="$R/llama-v/build-ls" liblsp1.so ls-worker-llamacpp test_cuda_verify > "$R/logs/make.log" 2>&1 || { tail -30 "$R/logs/make.log"; echo BUILD_FAILED; exit 1; }
(cd "$native/splice-core" && test "$(zig version)" = 0.17.1 && nice -n 10 zig build -Doptimize=ReleaseFast) > "$R/logs/zig.log" 2>&1 || { tail -20 "$R/logs/zig.log"; echo BUILD_FAILED; exit 1; }

# The worker must have been built with the drafter seam, or every managed leg would refuse.
strings "$native/ls-worker-llamacpp" | grep -q 'in-worker drafter admitted' || { echo WORKER_HAS_NO_DRAFTER_SEAM; exit 1; }
(cd "$R" && sha256sum ns/layer-splice/native/llama-cuda-verify.patch llama-v/build-ls/bin/libllama.so \
    llama-v/build-ls/bin/libllama-common.so llama-v/build-ls/bin/libggml-cuda.so llama-v/build-ls/bin/llama-tokenize \
    ns/layer-splice/native/ls-worker-llamacpp ns/layer-splice/native/test_cuda_verify \
    ns/layer-splice/native/splice-core/zig-out/bin/splice-core llama-s/build/bin/llama-server) | tee "$R/logs/runtime.sha256"
echo BUILD_DONE
