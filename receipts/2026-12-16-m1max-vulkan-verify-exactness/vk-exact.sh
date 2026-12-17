#!/usr/bin/env bash
# M1 Max Vulkan: Qwen4 batched VERIFY exactness (every logit vs serial) and W-row cost. One GPU lock for the whole run.
# m1max-host is shared: refuse without headroom, and kill our own probe if the host stalls on memory (PSI full avg10 > 50 for 30 s).
set -uo pipefail
R=$HOME/scratch/opus-ns-3090-apple
M=${MODEL:-$HOME/models/b60/cos401-qwen4-35b-jwcore-r13-IQ2X-mix.gguf}
O=$R/out/exact-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$O"
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
avail_gb() { awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo; }
[ "$(avail_gb)" -ge "${MIN_AVAIL_GB:-36}" ] || { echo "REFUSED MemAvailable=$(avail_gb)G"; exit 3; }
exec 9>m1-gpu.lock
flock -w 900 9 || { echo LOCK_TIMEOUT; exit 4; }
{ date -u +%FT%TZ; uname -r; cat /proc/sys/kernel/random/boot_id; ls -l "$M"; free -g | sed -n 2,3p; cat /proc/pressure/memory
  for f in /dev/dri/renderD*; do echo "$f holders: $(fuser "$f" 2>/dev/null)"; done; } > "$O/pre.txt" 2>&1

guarded() {  # guarded LOG cmd...: run cmd, kill it if memory pressure stays high
    local log=$1; shift
    "$@" > "$log.tmp" 2>&1 &
    local pid=$! hot=0
    while kill -0 $pid 2>/dev/null; do
        sleep 5
        local full; full=$(awk '/^full/ {split($2,a,"="); printf "%d", a[2]}' /proc/pressure/memory)
        if [ "$full" -gt 50 ]; then hot=$((hot+1)); else hot=0; fi
        if [ $hot -ge 6 ]; then echo "PSI_KILL full_avg10=$full" >> "$log.tmp"; kill -KILL $pid; fi
    done
    wait $pid; local rc=$?
    mv "$log.tmp" "$log"; echo "rc=$rc" >> "$log"
}
N=$R/ns/layer-splice/native
for mode in plain --resident; do
    a=(); [ "$mode" = plain ] || a=("$mode")
    log=$O/exact-${mode#--}.log
    guarded "$log" "$N/test_cuda_verify" "$M" "${a[@]}"
    grep -a -e "bit-identical" -e "^FAIL" -e "rc=" -e PSI_KILL -e "ggml_vulkan: 0" "$log" | head -40
done
guarded "$O/cost.log" "$R/verify-cost" "$M"
grep -a -e VERIFY_COST -e rc= -e PSI_KILL "$O/cost.log"
{ date -u +%FT%TZ; free -g | sed -n 2,3p; cat /proc/pressure/memory; } >> "$O/pre.txt"
echo "OUT=$O"
