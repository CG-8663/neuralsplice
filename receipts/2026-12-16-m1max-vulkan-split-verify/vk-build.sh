#!/usr/bin/env bash
# m1max-host M1 Max: clean llama.cpp fb8774a7 + llama-cuda-verify.patch (Vulkan) and a clean stock tree, the worker, the probes
# and splice-core. Everything builds in RAM (/dev/shm): the disk was under its 15G floor, and this lane adds nothing to it.
set -euo pipefail
R=${R:-/dev/shm/opus-ns-apple-vfy}
rev=fb8774a79f7138415cb6d48d5fc85c632bfcdc0f
N=$R/ns/layer-splice/native
D=$R/ns/receipts/2026-12-16-m1max-vulkan-split-verify
export ZIG_GLOBAL_CACHE_DIR=$R/zig-cache ZIG_LOCAL_CACHE_DIR=$R/zig-local
mkdir -p "$R/logs"
shm_mb() { df -BM --output=avail /dev/shm | tail -1 | tr -dc 0-9; }
disk_mb() { df -BM --output=avail "$HOME" | tail -1 | tr -dc 0-9; }
# a patched tree with its build is 626M, the stock tree 691M (measured on m1max-host)
[ "$(shm_mb)" -ge 1000 ] || { echo "REFUSED /dev/shm $(shm_mb)M"; exit 3; }
disk0=$(disk_mb)

for t in llama-v llama-s; do
    if [ ! -d "$R/$t" ]; then
        mkdir -p "$R/$t"
        git -C "$HOME/src/llama.cpp" archive "$rev" | tar -x -C "$R/$t"
    fi
done
if [ ! -f "$R/llama-v/.ns-patched" ]; then
    (cd "$R/llama-v" && git apply --check "$N/llama-cuda-verify.patch" && git apply "$N/llama-cuda-verify.patch")
    sha256sum "$N/llama-cuda-verify.patch" > "$R/llama-v/.ns-patched"
fi

common=(-G Ninja -DGGML_VULKAN=ON -DGGML_CUDA=OFF -DCMAKE_BUILD_TYPE=Release -DGGML_CCACHE=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF)
cmake -S "$R/llama-v" -B "$R/llama-v/build" "${common[@]}" > "$R/logs/cfg-v.log" 2>&1
nice -n 10 cmake --build "$R/llama-v/build" --target llama llama-common llama-tokenize -j "${JOBS:-6}" > "$R/logs/build-v.log" 2>&1 || { tail -30 "$R/logs/build-v.log"; echo BUILD_FAILED; exit 1; }
cmake -S "$R/llama-s" -B "$R/llama-s/build" "${common[@]}" > "$R/logs/cfg-s.log" 2>&1
nice -n 10 cmake --build "$R/llama-s/build" --target llama-server -j "${JOBS:-6}" > "$R/logs/build-s.log" 2>&1 || { tail -30 "$R/logs/build-s.log"; echo BUILD_FAILED; exit 1; }

B=$R/llama-v/build
make -C "$N" LLAMA_SRC="$R/llama-v" LLAMA_BUILD="$B" liblsp1.so ls-worker-llamacpp test_cuda_verify > "$R/logs/make.log" 2>&1 || { tail -30 "$R/logs/make.log"; echo BUILD_FAILED; exit 1; }
for t in vk-dense-probe vk-rowdiff vk-mmv-cols ../2026-12-16-m1max-vulkan-verify-exactness/verify-cost; do
    g++ -O2 -std=c++17 -I"$N" -I"$R/llama-v/include" -I"$R/llama-v/ggml/include" "$D/$t.cpp" -o "$R/$(basename "$t")" \
        -L"$B/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$B/bin"
done
(cd "$N/splice-core" && nice -n 10 zig build -Doptimize=ReleaseFast) > "$R/logs/zig.log" 2>&1 || { tail -20 "$R/logs/zig.log"; echo ZIG_FAILED; exit 1; }
grep -aq "ggml_vk_splice_q4_v1" "$B/bin/libggml-vulkan.so" || { echo NO_VULKAN_SPLIT; exit 1; }
(cd "$R" && sha256sum ns/layer-splice/native/llama-cuda-verify.patch llama-v/build/bin/libllama.so llama-v/build/bin/libggml-vulkan.so \
    ns/layer-splice/native/ls-worker-llamacpp ns/layer-splice/native/test_cuda_verify vk-dense-probe vk-rowdiff vk-mmv-cols verify-cost \
    ns/layer-splice/native/splice-core/zig-out/bin/splice-core llama-s/build/bin/llama-server) | tee "$R/logs/runtime.sha256"
[ $((disk0 - $(disk_mb))) -lt 200 ] || echo "WARNING disk dropped $((disk0 - $(disk_mb)))M during the build"
echo "BUILD_DONE shm_free=$(shm_mb)M disk_free=$(disk_mb)M"
