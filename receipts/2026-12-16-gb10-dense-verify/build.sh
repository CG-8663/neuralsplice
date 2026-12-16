#!/usr/bin/env bash
# GB10 verify tree for this lane: clean llama.cpp fb8774a7 + this tree's llama-cuda-verify.patch, then the worker
# and test_cuda_verify. Same flags as receipts/2026-12-15-gb10-q4km-heldout-split-verify/build.sh.
# usage: build.sh tree|build
set -euo pipefail
R=$HOME/scratch/fable-ns-proof3
V=$R/llama-v
native=$R/layer-splice/native
export PATH=/usr/local/cuda/bin:$PATH
mkdir -p "$R/logs"
case "${1:?stage}" in
tree)
    [ -d "$V" ] || git clone -q --no-checkout "$HOME/llama.cpp" "$V"
    git -C "$V" checkout -q --detach fb8774a79f7138415cb6d48d5fc85c632bfcdc0f
    [ -z "$(git -C "$V" status --porcelain --untracked-files=no)" ] || { echo TREE_DIRTY; exit 1; }
    git -C "$V" apply --check "$native/llama-cuda-verify.patch"
    git -C "$V" apply "$native/llama-cuda-verify.patch"
    git -C "$V" status --short | wc -l ;;
build)
    [ "$(awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo)" -ge 20 ] || { echo BUILD_REFUSED; exit 3; }
    cmake -S "$V" -B "$V/build-gb10" -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CCACHE=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF > "$R/logs/cfg-v.log" 2>&1
    nice -n 10 cmake --build "$V/build-gb10" --target llama -j "${JOBS:-8}" > "$R/logs/build-v.log" 2>&1 \
        || { tail -30 "$R/logs/build-v.log"; echo BUILD_FAILED; exit 1; }
    make -C "$native" LLAMA_SRC="$V" LLAMA_BUILD="$V/build-gb10" ls-worker-llamacpp test_cuda_verify > "$R/logs/make.log" 2>&1 \
        || { tail -30 "$R/logs/make.log"; echo BUILD_FAILED; exit 1; }
    git -C "$V" diff > "$R/logs/llama-cuda-verify.as-built.patch"
    sha256sum "$R/logs/llama-cuda-verify.as-built.patch" "$V/build-gb10/bin/libllama.so" "$V/build-gb10/bin/libggml-cuda.so" \
        "$native/ls-worker-llamacpp" "$native/test_cuda_verify" | tee "$R/logs/runtime.sha256"
    echo BUILD_DONE ;;
esac
