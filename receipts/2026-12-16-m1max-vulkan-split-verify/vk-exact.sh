#!/usr/bin/env bash
# m1max-host M1 Max: every logit of batched rows vs serial decode, stock dispatch (control) vs the Vulkan split VERIFY mode.
#   dense Qwen3-0.6B: vk-dense-probe (--off = control); Qwen4: test_cuda_verify --resident --kv-blocks, LS_Q4_SPLIT_VERIFY unset/1.
# One GPU lock for the whole run, the Apple ICD only (the B60 eGPU is never opened). m1max-host is shared: refuse without
# headroom and kill our own probe if the host stalls on memory (PSI full avg10 > 50 for 30 s).
set -uo pipefail
R=${R:-/dev/shm/opus-ns-apple-vfy}
Q4=${Q4:-$HOME/models/b60/cos401-qwen4-35b-jwcore-r13-IQ2X-mix.gguf}
Q3=${Q3:-$HOME/models/Qwen3-0.6B-Q8_0.gguf}
O=$R/out/exact-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$O"
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
unset LS_Q4_SPLIT_VERIFY
avail_gb() { awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo; }
[ "$(avail_gb)" -ge "${MIN_AVAIL_GB:-30}" ] || { echo "REFUSED MemAvailable=$(avail_gb)G"; exit 3; }
exec 9>m1-gpu.lock
flock -w 900 9 || { echo LOCK_TIMEOUT; exit 4; }
{ date -u +%FT%TZ; uname -r; cat /proc/sys/kernel/random/boot_id; ls -l "$Q4" "$Q3"; free -g | sed -n 2,3p; cat /proc/pressure/memory
  df -h / /dev/shm | tail -2; for f in /dev/dri/renderD*; do echo "$f holders: $(fuser "$f" 2>/dev/null)"; done; } > "$O/pre.txt" 2>&1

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
show() { grep -a -e "bit-identical" -e "^FAIL" -e "rc=" -e PSI_KILL -e "ggml_vulkan: 0" -e VERIFY_COST -e "^device" -e " n=2 " "$1" | head -"${2:-30}"; }
N=$R/ns/layer-splice/native
for arm in ${ARMS:-q3-off q3-split q4-stock q4-split}; do
    log=$O/$arm.log
    case $arm in
        q3-off)   guarded "$log" timeout 1800 "$R/vk-dense-probe" "$Q3" --off ;;
        q3-split) guarded "$log" timeout 1800 "$R/vk-dense-probe" "$Q3" ;;
        q4-stock) guarded "$log" timeout 3600 "$N/test_cuda_verify" "$Q4" --resident --kv-blocks ;;
        q4-split) guarded "$log" timeout 3600 env LS_Q4_SPLIT_VERIFY=1 "$N/test_cuda_verify" "$Q4" --resident --kv-blocks ;;
        mmv-cols) guarded "$log" timeout 1800 "$R/vk-mmv-cols" ;;
        # ms per W-row decode at the worker's n_rs_seq = 3, stock dispatch vs the split mode
        cost-stock) guarded "$log" timeout 1800 "$R/verify-cost" "$Q4" 3 ;;
        cost-split) guarded "$log" timeout 1800 env LS_Q4_SPLIT_VERIFY=1 "$R/verify-cost" "$Q4" 3 ;;
    esac
    echo "== $arm"; show "$log"
done
{ date -u +%FT%TZ; free -g | sed -n 2,3p; cat /proc/pressure/memory; } >> "$O/pre.txt"
echo "OUT=$O"
