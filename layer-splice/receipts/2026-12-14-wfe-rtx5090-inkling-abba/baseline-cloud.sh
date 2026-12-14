#!/usr/bin/env bash
set -euo pipefail
umask 077
cd /tmp/nsbench
[[ $(uname -sm) == 'Linux x86_64' ]]
[[ $(nvidia-smi --query-gpu=name --format=csv,noheader) == 'NVIDIA GeForce RTX 5090' ]]
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
export PATH=/usr/local/cuda/bin:$PATH
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
mkdir -m 700 models results
exec 9>.run.lock
flock -n 9
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv | tee results/device.csv
cat /proc/sys/kernel/random/boot_id | tee results/boot_id
uname -smr | tee results/uname.txt
nvcc --version | tee results/nvcc.txt
fetch() {
    local url=$1 file=$2 hash=$3
    curl -fsSL --retry 2 --connect-timeout 12 --max-time 2200 "$url" -o "$file.part"
    printf '%s  %s\n' "$hash" "$file.part" | sha256sum -c
    mv -- "$file.part" "$file"
}
qwen=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_XXS
ink=https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1
q1=Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
q2=Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf
i1=Inkling-2-Mini-UD-Q4_K_XL.gguf
fetch "$qwen/$q1" "models/$q1" baf836c679dd4613b4a91948a70e9aa7ca7ce4f5195083f9e46b60b6c0cd9f30 & p1=$!
fetch "$qwen/$q2" "models/$q2" 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4 & p2=$!
fetch "$ink/$i1" "models/$i1" e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3 & p3=$!
if ! command -v cmake || ! command -v ninja; then
    sudo apt-get -qq update
    sudo DEBIAN_FRONTEND=noninteractive apt-get -qy install cmake ninja-build
fi
tar -xzf hc-src.tgz
rev=fb8774a79f7138415cb6d48d5fc85c632bfcdc0f
git init -q llama
git -C llama fetch --no-tags --depth=1 https://github.com/ggml-org/llama.cpp.git "$rev"
git -C llama switch --detach FETCH_HEAD
[[ $(git -C llama rev-parse HEAD) == "$rev" ]]
printf '%s\n' "$rev" > results/llama-revision.txt
native=$PWD/layer-splice/native
git -C llama apply --check "$native/llama-cuda-verify.patch"
git -C llama apply "$native/llama-cuda-verify.patch"
git -C llama apply "$PWD/moe-row-pin.patch"
cmake -G Ninja -S llama -B verify-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120-real \
    -DGGML_CUDA=ON -DGGML_CUDA_NCCL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF -DGGML_CCACHE=OFF > results/configure.log 2>&1
cmake --build verify-build --target llama -j 7 > results/build.log 2>&1 || { tail -45 results/build.log; exit 1; }
make -C "$native" LLAMA_SRC="$PWD/llama" LLAMA_BUILD="$PWD/verify-build" test_cuda_verify
sha256sum "$native/test_cuda_verify" verify-build/bin/libggml-cuda.so hc-src.tgz | tee results/runtime.sha256
printf 'CALIBRATOR_READY\n'
wait "$p1"
wait "$p2"
wait "$p3"
printf "MODELS_READY\\n"
