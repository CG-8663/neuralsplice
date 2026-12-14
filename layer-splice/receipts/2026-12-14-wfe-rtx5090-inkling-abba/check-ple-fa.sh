#!/usr/bin/env bash
set -euo pipefail
umask 077
cd /tmp/nsbench
export PATH=/usr/local/cuda/bin:$PATH CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH=$PWD/verify-build/bin
[[ $(cat results/ple-fa-base.rc) == PROBES_BASELINE_RC=1 ]]
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
sha256sum ple-fa-pin.patch test_cuda_ple_fattn.cpp "$LD_LIBRARY_PATH/libggml-cuda.so" > results/ple-fa-baseline.sha256
git -C llama apply --check "$PWD/ple-fa-pin.patch"
git -C llama apply "$PWD/ple-fa-pin.patch"
git -C llama diff --check
cmake --build verify-build --target llama -j 7 > results/ple-fa-build.log 2>&1 || { tail -60 results/ple-fa-build.log; exit 1; }
sha256sum "$LD_LIBRARY_PATH/libggml-cuda.so" test_cuda_ple_fattn > results/ple-fa-pin.sha256
probe() {
    local name=$1 envarg=$2 rc=0
    env "$envarg" timeout -k 5 60 ./test_cuda_ple_fattn > "results/ple-fa-$name.log" 2>&1 || rc=$?
    cat "results/ple-fa-$name.log"
    printf 'PLE_FA_PROBES %s rc=%s\n' "$name" "$rc" | tee -a results/ple-fa-verdicts.txt
    (( rc <= 1 ))
}
probe candidate -uLS_CUDA_VERIFY
probe optout LS_CUDA_VERIFY=0
# Indexed and BF16 operators were never pinned in the old verifier. Plain FA already was.
if ! diff -u <(grep '^ROW_PROBE op=\(PLE_BF16\|INDEXED_FA\)' results/ple-fa-base.log) <(grep '^ROW_PROBE op=\(PLE_BF16\|INDEXED_FA\)' results/ple-fa-optout.log); then
    printf 'Opt-out changed affected operation counts versus baseline\n' >&2
    exit 3
fi
native=$PWD/layer-splice/native
make -C "$native" LLAMA_SRC="$PWD/llama" LLAMA_BUILD="$PWD/verify-build" test_cuda_verify
for name in qwen4 inkling; do
    [[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
    model=models/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
    [[ $name != inkling ]] || model=models/Inkling-2-Mini-UD-Q4_K_XL.gguf
    start=$(date +%s)
    rc=0
    log="results/ple-fa-$name.log"
    env -u LS_CUDA_VERIFY timeout -k 10 600 "$native/test_cuda_verify" "$model" > "$log" 2>&1 || rc=$?
    printf 'PLE_FA_FULL_LOGITS %s rc=%s elapsed_s=%s\n' "$name" "$rc" "$(( $(date +%s) - start ))" | tee -a results/ple-fa-verdicts.txt
    grep -E 'offloaded [0-9]+/|rows bit-identical|CUDA error|error loading model' "$log" | tail -10 || :
    if [[ $rc != 0 ]] || ! grep -Eq '^36/36 rows bit-identical' "$log"; then
        printf 'ABBA_NOT_ADMITTED %s\n' "$name" | tee -a results/ple-fa-verdicts.txt
    else
        printf 'FULL_LOGIT_ADMISSION %s\n' "$name" | tee -a results/ple-fa-verdicts.txt
    fi
    if grep -Eiq 'illegal memory access|GPU has fallen|CUDA error' "$log"; then exit 3; fi
done
printf 'PLE_FA_CALIBRATIONS_DONE\n'
