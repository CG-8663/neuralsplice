#!/usr/bin/env bash
# rtx3090-host RTX 3090 (sm_86): clean llama.cpp fb8774a7 + this branch's llama-cuda-verify.patch, worker, probes, splice-core.
# Stock llama-server: agent's clean fb8774a build (stock-bin), pinned by sha256 below.
set -euo pipefail
[[ $(hostname) == rtx3090-host ]]
R=$HOME/scratch/opus-ns-3090-apple
W=$HOME/scratch/agent-ampere
rev=fb8774a79f7138415cb6d48d5fc85c632bfcdc0f
native=$R/ns/layer-splice/native
export PATH=$W/zig-x86_64-linux-0.17.1:$PATH
mkdir -p "$R/logs"
free_gb() { df -BG --output=avail / | tail -1 | tr -dc 0-9; }
[ "$(free_gb)" -ge 5 ] || { echo "BUILD_REFUSED root $(free_gb)G < 5G"; exit 3; }
[ -d "$R/llama-v" ] || git clone -q --no-checkout "$W/llama" "$R/llama-v"
git -C "$R/llama-v" checkout -q --detach "$rev"
if ! git -C "$R/llama-v" apply --reverse --check "$native/llama-cuda-verify.patch" 2>/dev/null; then
    [ -z "$(git -C "$R/llama-v" status --porcelain --untracked-files=no)" ] || { echo VERIFY_TREE_DIRTY; exit 1; }
    git -C "$R/llama-v" apply "$native/llama-cuda-verify.patch"
fi
cmake -S "$R/llama-v" -B "$R/llama-v/build" -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CCACHE=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DGGML_CUDA_NCCL=OFF > "$R/logs/cfg-v.log" 2>&1
nice -n 12 ionice -c3 cmake --build "$R/llama-v/build" --target llama llama-common llama-tokenize -j "${JOBS:-12}" > "$R/logs/build-v.log" 2>&1 \
    || { tail -30 "$R/logs/build-v.log"; echo BUILD_FAILED; exit 1; }
B=$R/llama-v/build
make -C "$native" LLAMA_SRC="$R/llama-v" LLAMA_BUILD="$B" liblsp1.so ls-worker-llamacpp test_cuda_verify > "$R/logs/make.log" 2>&1 \
    || { tail -30 "$R/logs/make.log"; echo BUILD_FAILED; exit 1; }
g++ -O2 -std=c++17 -I"$native" -I"$R/llama-v/include" -I"$R/llama-v/ggml/include" "$R/verify-cost.cpp" -o "$R/verify-cost" \
    -L"$B/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$B/bin"
(cd "$native/splice-core" && test "$(zig version)" = 0.17.1 && nice -n 10 zig build -Doptimize=ReleaseFast) > "$R/logs/zig.log" 2>&1 \
    || { tail -20 "$R/logs/zig.log"; echo ZIG_FAILED; exit 1; }
grep -aq "in-worker drafter admitted" "$native/ls-worker-llamacpp" || { echo WORKER_HAS_NO_DRAFTER_SEAM; exit 1; }
(cd "$R" && sha256sum ns/layer-splice/native/llama-cuda-verify.patch llama-v/build/bin/libllama.so llama-v/build/bin/libllama-common.so \
    llama-v/build/bin/libggml-cuda.so llama-v/build/bin/llama-tokenize ns/layer-splice/native/ls-worker-llamacpp \
    ns/layer-splice/native/test_cuda_verify verify-cost ns/layer-splice/native/splice-core/zig-out/bin/splice-core \
    "$W/stock-bin/llama-server") | tee "$R/logs/runtime.sha256"
echo "BUILD_DONE root_free=$(free_gb)G"
