#!/usr/bin/env bash
# m1max-host M1 Max: test_managed_live.py at the given K values (the managed worker vs the drafter-free serial worker, raw IDs).
#   vk-live.sh "3 --draft-n-max 3" "7 --draft-n-max 7 --draft-chain"   (K, then the worker flags)
set -uo pipefail
R=${R:-/dev/shm/opus-ns-apple-vfy}
M=${MODEL:-$HOME/models/b60/cos401-qwen4-35b-jwcore-r13-IQ2X-mix.gguf}
D=${DRAFT:-$HOME/models/Qwen4-35B-A3B-Dflash2/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf}
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json LLAMA_BUILD=$R/llama-v/build
O=$R/out/live-$(date -u +%Y%m%dT%H%M%SZ); mkdir -p "$O"
exec 9>m1-gpu.lock; flock -w 900 9 || { echo LOCK_TIMEOUT; exit 4; }
cd "$R/ns/layer-splice/native" || exit 1
for v in "$@"; do
    set -- $v; k=$1; shift
    timeout 1500 python3 test_managed_live.py "$M" --draft-spec draft-dflash2 --draft-model "$D" --n-gpu-layers 99 \
        --n-ctx 4096 --k "$k" --n "${N:-128}" -- "$@" > "$O/k$k.log" 2>&1
    echo "K=$k rc=$?"; grep -a -E '^prompt|^drive|^door|^PASS|AssertionError' "$O/k$k.log" | tail -6
done
echo "OUT=$O"
