#!/usr/bin/env bash
# Exactness of batched CUDA VERIFY on this GB10 build: every logit of every batched row against serial decode.
# usage: exact.sh dense|q4
set -uo pipefail
R=$HOME/scratch/fable-ns-proof3
T=$R/layer-splice/native/test_cuda_verify
log=$R/logs
export CUDA_VISIBLE_DEVICES=0
head -1 /tmp/yukon-gpu.owner | grep -qx fable-ns-proof3 || { echo "REFUSED pool lock is not ours"; exit 3; }
[ -z "$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v -E "sglang|$HOME/llama.cpp/build/bin/llama-server|fable-ns-proof3")" ] || { echo "REFUSED foreign GPU job"; exit 3; }
[ "$(awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo)" -ge 30 ] || { echo "REFUSED MemAvailable < 30 GB"; exit 3; }
case "${1:?which}" in
dense)
    for m in qwen3-14b qwen3-32b; do
        timeout 900 "$T" "$HOME/models/spark-bench/$m.Q4_K_M.gguf" > "$log/exact-$m.log" 2>&1; rc=$?
        echo "EXACT $m rc=$rc"; grep -E 'bit-identical|GGML_ASSERT' "$log/exact-$m.log" | head -3; grep -c '^FAIL' "$log/exact-$m.log"
    done ;;
q4)
    m=$HOME/models/gguf/cos401-qwen4-35b-jwcore-r13-Q4_K_M.gguf
    for mode in "" --ngram8 --resident; do
        # shellcheck disable=SC2086
        LS_Q4_SPLIT_VERIFY=1 timeout 1200 "$T" "$m" $mode > "$log/exact-q4${mode}.log" 2>&1; rc=$?
        echo "EXACT q4 ${mode:-plain} rc=$rc"; grep -E 'bit-identical|GGML_ASSERT' "$log/exact-q4${mode}.log" | head -3
    done ;;
esac
