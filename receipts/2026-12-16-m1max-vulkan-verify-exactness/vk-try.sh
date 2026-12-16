#!/usr/bin/env bash
# vk-try.sh MODEL [ENV=V ...]: one exactness probe on the M1 Max under the GPU lock; prints the verdict and first FAIL lines.
set -uo pipefail
R=$HOME/scratch/opus-ns-3090-apple
model=$1; shift
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
exec 9>/tmp/m1-gpu.lock; flock -w 600 9 || { echo LOCK_TIMEOUT; exit 4; }
log=$R/out/try-$(date -u +%H%M%S).log
env "$@" timeout 900 "$R/ns/layer-splice/native/test_cuda_verify" "$model" ${MODE:-} > "$log" 2>&1; echo "rc=$?" >> "$log"
echo "$(basename "$model") $* ${MODE:-}: $(grep -a 'bit-identical' "$log" | tr '\n' ' ') $(grep -a -c '^FAIL' "$log") FAIL"
grep -a '^FAIL' "$log" | head -3
