#!/usr/bin/env bash
set -euo pipefail
umask 077
cd /tmp/nsbench
export PATH=/usr/local/cuda/bin:$PATH
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH=$PWD/verify-build/bin
[[ $(cat results/moe-baseline.rc) == BASELINE_RC=1 ]]
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
sha256sum moe-row-pin.patch test_cuda_moe_rows.cpp "$LD_LIBRARY_PATH/libggml-cuda.so" > results/moe-baseline.sha256
# Preserve the verified baseline DSO for A/B diagnostics, not a benchmark control.
cp "$LD_LIBRARY_PATH/libggml-cuda.so" /tmp/nsbench/libggml-cuda-baseline.so
git -C llama apply --check "$PWD/moe-row-pin.patch"
git -C llama apply "$PWD/moe-row-pin.patch"
git -C llama diff --check
printf 'BUILDING_MOE_PIN\n'
cmake --build verify-build --target llama -j 7 > results/moe-build.log 2>&1 || { tail -50 results/moe-build.log; exit 1; }
sha256sum "$LD_LIBRARY_PATH/libggml-cuda.so" test_cuda_moe_rows > results/moe-pin.sha256
check_probe() {
    local name=$1 envarg=$2 expected=$3 rc=0
    env "$envarg" timeout -k 5 60 ./test_cuda_moe_rows > "results/moe-$name.log" 2>&1 || rc=$?
    cat "results/moe-$name.log"
    printf 'MOE_PROBE %s rc=%s\n' "$name" "$rc" | tee -a results/moe-verdicts.txt
    [[ $rc == "$expected" ]]
}
check_probe default -uLS_CUDA_VERIFY 0
check_probe optout LS_CUDA_VERIFY=0 1
diff -u <(grep '^MUL_MAT_ID ' results/moe-baseline.log) <(grep '^MUL_MAT_ID ' results/moe-optout.log)
native=$PWD/layer-splice/native
make -C "$native" LLAMA_SRC="$PWD/llama" LLAMA_BUILD="$PWD/verify-build" test_cuda_verify
qwen=models/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
ink=models/Inkling-2-Mini-UD-Q4_K_XL.gguf
[[ -s $qwen && -s $ink ]]
for name in qwen4 inkling; do
    [[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
    model=$qwen
    [[ $name != inkling ]] || model=$ink
    start=$(date +%s)
    rc=0
    log="results/moe-$name.log"
    env -u LS_CUDA_VERIFY timeout -k 10 600 "$native/test_cuda_verify" "$model" > "$log" 2>&1 || rc=$?
    printf 'MOE_FULL_LOGITS %s rc=%s elapsed_s=%s\n' "$name" "$rc" "$(( $(date +%s) - start ))" | tee -a results/moe-verdicts.txt
    grep -E 'offloaded [0-9]+/|rows bit-identical|CUDA error|error loading model' "$log" | tail -10 || :
    if [[ $rc != 0 ]] || ! grep -Eq '^36/36 rows bit-identical' "$log"; then
        printf 'ABBA_NOT_ADMITTED %s\n' "$name" | tee -a results/moe-verdicts.txt
    fi
    if grep -Eiq 'illegal memory access|GPU has fallen|CUDA error' "$log"; then exit 3; fi
done
printf 'MOE_CALIBRATIONS_DONE\n'
