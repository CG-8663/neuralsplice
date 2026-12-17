#!/usr/bin/env bash
# GB10 held-out panel, build half. Spark only, after Main frees memory.
# verify tree: clean llama.cpp fb8774a7 + neuralsplice main's llama-cuda-verify.patch (AGENTS.md recipe).
# stock tree: clean fb8774a7, llama-server only, for the greedy references.
set -euo pipefail
R=$HOME/scratch/agent-q4ho
rev=fb8774a79f7138415cb6d48d5fc85c632bfcdc0f
jobs=${JOBS:-6}
ns=$R/ns
native=$ns/layer-splice/native
export PATH=$R/zig-0.17.1:/usr/local/cuda/bin:$PATH   # pinned zig 0.17.1 from zig-fetch.sh
mkdir -p "$R/logs"

avail_gb() { awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo; }
[ "$(avail_gb)" -ge 20 ] || { echo "BUILD_REFUSED MemAvailable=$(avail_gb)GB < 20"; exit 3; }

for t in llama-v llama-s; do
    [ -d "$R/$t" ] || git clone -q --no-checkout "$HOME/llama.cpp" "$R/$t"
    git -C "$R/$t" checkout -q --detach "$rev"
    [ "$(git -C "$R/$t" rev-parse HEAD)" = "$rev" ]
    [ -z "$(git -C "$R/$t" status --porcelain --untracked-files=no)" ] || [ "$t" = llama-v ]
done
if ! git -C "$R/llama-v" apply --reverse --check "$native/llama-cuda-verify.patch" 2>/dev/null; then
    [ -z "$(git -C "$R/llama-v" status --porcelain --untracked-files=no)" ] || { echo "VERIFY_TREE_DIRTY"; exit 1; }
    git -C "$R/llama-v" apply --check "$native/llama-cuda-verify.patch"
    git -C "$R/llama-v" apply "$native/llama-cuda-verify.patch"
fi
[ -z "$(git -C "$R/llama-s" status --porcelain --untracked-files=no)" ] || { echo "STOCK_TREE_DIRTY"; exit 1; }

common=(-G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 -DCMAKE_BUILD_TYPE=Release -DGGML_CCACHE=OFF -DLLAMA_OPENSSL=OFF)
cmake -S "$R/llama-v" -B "$R/llama-v/build-ls" "${common[@]}" -DLLAMA_BUILD_TESTS=OFF > "$R/logs/cfg-v.log" 2>&1
nice -n 10 cmake --build "$R/llama-v/build-ls" --target llama -j "$jobs" > "$R/logs/build-v.log" 2>&1 || { tail -30 "$R/logs/build-v.log"; echo BUILD_FAILED; exit 1; }
cmake -S "$R/llama-s" -B "$R/llama-s/build" "${common[@]}" -DLLAMA_BUILD_TESTS=OFF > "$R/logs/cfg-s.log" 2>&1
nice -n 10 cmake --build "$R/llama-s/build" --target llama-server -j "$jobs" > "$R/logs/build-s.log" 2>&1 || { tail -30 "$R/logs/build-s.log"; echo BUILD_FAILED; exit 1; }

make -C "$native" LLAMA_SRC="$R/llama-v" LLAMA_BUILD="$R/llama-v/build-ls" ls-worker-llamacpp test_cuda_verify > "$R/logs/make.log" 2>&1 || { tail -30 "$R/logs/make.log"; echo BUILD_FAILED; exit 1; }
g++ -O2 -std=c++17 -I"$R/llama-v/include" -I"$R/llama-v/ggml/include" -I"$native" -o "$R/verify-cost" "$R/verify-cost.cpp" \
    -L"$R/llama-v/build-ls/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$R/llama-v/build-ls/bin"
(cd "$native/splice-core" && test "$(zig version)" = 0.17.1 && nice -n 10 zig build -Doptimize=ReleaseFast) > "$R/logs/zig.log" 2>&1 || { tail -20 "$R/logs/zig.log"; echo BUILD_FAILED; exit 1; }

sha256sum "$native/llama-cuda-verify.patch" "$R/llama-v/build-ls/bin/libllama.so" "$R/llama-v/build-ls/bin/libggml-cuda.so" \
    "$native/ls-worker-llamacpp" "$native/test_cuda_verify" "$native/splice-core/zig-out/bin/splice-core" \
    "$R/llama-s/build/bin/llama-server" "$R/verify-cost" | tee "$R/logs/runtime.sha256"
echo BUILD_DONE
