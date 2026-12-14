#!/usr/bin/env bash
set -euo pipefail
umask 077
cd /tmp/nsbench
export PATH=/usr/local/cuda/bin:$PATH CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH=$PWD/verify-build/bin
[[ $(cat results/relative-rope-base.rc) == RELATIVE_ROPE_RC=1 ]]
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
sha256sum relative-rope-pin.patch probe-relative-rope.cpp "$LD_LIBRARY_PATH/libggml-cuda.so" > results/relative-rope-baseline.sha256
git -C llama apply --check "$PWD/relative-rope-pin.patch"
git -C llama apply "$PWD/relative-rope-pin.patch"
git -C llama diff --check
cmake --build verify-build --target llama -j 7 > results/relative-rope-build.log 2>&1 || { tail -60 results/relative-rope-build.log; exit 1; }
sha256sum "$LD_LIBRARY_PATH/libggml-cuda.so" probe-relative-rope > results/relative-rope-pin.sha256
probe() {
    local name=$1 envarg=$2 rc=0
    env "$envarg" timeout -k 5 60 ./probe-relative-rope > "results/relative-rope-$name.log" 2>&1 || rc=$?
    cat "results/relative-rope-$name.log"
    printf 'RELATIVE_ROPE_PROBES %s rc=%s\n' "$name" "$rc" | tee -a results/relative-rope-verdicts.txt
    (( rc <= 1 ))
}
probe candidate -uLS_CUDA_VERIFY
probe optout LS_CUDA_VERIFY=0
# Indexed and BF16 operators were never pinned in the old verifier. Plain FA already was.
if ! diff -u <(grep '^ROW_PROBE op=\(INKLING_RELATIVE_F32\|QWEN_IMROPE_256\)' results/relative-rope-base.log) <(grep '^ROW_PROBE op=\(INKLING_RELATIVE_F32\|QWEN_IMROPE_256\)' results/relative-rope-optout.log); then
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
    log="results/relative-rope-$name.log"
    env -u LS_CUDA_VERIFY timeout -k 10 600 "$native/test_cuda_verify" "$model" > "$log" 2>&1 || rc=$?
    printf 'RELATIVE_ROPE_FULL_LOGITS %s rc=%s elapsed_s=%s\n' "$name" "$rc" "$(( $(date +%s) - start ))" | tee -a results/relative-rope-verdicts.txt
    grep -E 'offloaded [0-9]+/|rows bit-identical|CUDA error|error loading model' "$log" | tail -10 || :
    if [[ $rc != 0 ]] || ! grep -Eq '^36/36 rows bit-identical' "$log"; then
        printf 'ABBA_NOT_ADMITTED %s\n' "$name" | tee -a results/relative-rope-verdicts.txt
    else
        printf 'FULL_LOGIT_ADMISSION %s\n' "$name" | tee -a results/relative-rope-verdicts.txt
    fi
    if grep -Eiq 'illegal memory access|GPU has fallen|CUDA error' "$log"; then exit 3; fi
done
printf 'RELATIVE_ROPE_CALIBRATIONS_DONE\n'
