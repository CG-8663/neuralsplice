#!/usr/bin/env bash
# m1max-host M1 Max: clean llama.cpp fb8774a7 + llama-cuda-verify.patch, Vulkan backend, plus the exactness and cost probes.
# The CUDA hunks of the patch are not compiled here; the llama-side ring/split code is.
set -euo pipefail
R=$HOME/scratch/opus-ns-3090-apple
rev=fb8774a79f7138415cb6d48d5fc85c632bfcdc0f
native=$R/ns/layer-splice/native
mkdir -p "$R/logs"
free_gb() { df -BG --output=avail "$HOME" | tail -1 | tr -dc 0-9; }
[ "$(free_gb)" -ge 16 ] || { echo "BUILD_REFUSED disk $(free_gb)G < 16G"; exit 3; }

for t in llama-v llama-s; do
    [ -d "$R/$t" ] || git clone -q --no-checkout "$HOME/src/llama.cpp" "$R/$t"
    git -C "$R/$t" checkout -q --detach "$rev"
    [ "$(git -C "$R/$t" rev-parse HEAD)" = "$rev" ]
done
if ! git -C "$R/llama-v" apply --reverse --check "$native/llama-cuda-verify.patch" 2>/dev/null; then
    [ -z "$(git -C "$R/llama-v" status --porcelain --untracked-files=no)" ] || { echo VERIFY_TREE_DIRTY; exit 1; }
    git -C "$R/llama-v" apply "$native/llama-cuda-verify.patch"
fi
[ -z "$(git -C "$R/llama-s" status --porcelain --untracked-files=no)" ] || { echo STOCK_TREE_DIRTY; exit 1; }

common=(-G Ninja -DGGML_VULKAN=ON -DGGML_CUDA=OFF -DCMAKE_BUILD_TYPE=Release -DGGML_CCACHE=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF)
cmake -S "$R/llama-v" -B "$R/llama-v/build-vk" "${common[@]}" > "$R/logs/cfg-v.log" 2>&1
nice -n 10 cmake --build "$R/llama-v/build-vk" --target llama llama-common llama-tokenize -j "${JOBS:-6}" > "$R/logs/build-v.log" 2>&1 || { tail -30 "$R/logs/build-v.log"; echo BUILD_FAILED; exit 1; }
[ "$(free_gb)" -ge 15 ] || { echo "DISK_FLOOR $(free_gb)G after verify tree"; exit 3; }
cmake -S "$R/llama-s" -B "$R/llama-s/build-vk" "${common[@]}" > "$R/logs/cfg-s.log" 2>&1
nice -n 10 cmake --build "$R/llama-s/build-vk" --target llama-server -j "${JOBS:-6}" > "$R/logs/build-s.log" 2>&1 || { tail -30 "$R/logs/build-s.log"; echo BUILD_FAILED; exit 1; }

B=$R/llama-v/build-vk
make -C "$native" LLAMA_SRC="$R/llama-v" LLAMA_BUILD="$B" liblsp1.so ls-worker-llamacpp test_cuda_verify > "$R/logs/make.log" 2>&1 || { tail -30 "$R/logs/make.log"; echo BUILD_FAILED; exit 1; }
g++ -O2 -std=c++17 -I"$native" -I"$R/llama-v/include" -I"$R/llama-v/ggml/include" "$R/verify-cost.cpp" -o "$R/verify-cost" \
    -L"$B/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$B/bin"
(cd "$native/splice-core" && nice -n 10 zig build -Doptimize=ReleaseFast) > "$R/logs/zig.log" 2>&1 || { tail -20 "$R/logs/zig.log"; echo ZIG_FAILED; }
grep -aq "in-worker drafter admitted" "$native/ls-worker-llamacpp" || { echo WORKER_HAS_NO_DRAFTER_SEAM; exit 1; }
(cd "$R" && sha256sum ns/layer-splice/native/llama-cuda-verify.patch llama-v/build-vk/bin/libllama.so \
    llama-v/build-vk/bin/libggml-vulkan.so ns/layer-splice/native/ls-worker-llamacpp ns/layer-splice/native/test_cuda_verify \
    verify-cost llama-s/build-vk/bin/llama-server) | tee "$R/logs/runtime.sha256"
echo "BUILD_DONE free=$(free_gb)G"
