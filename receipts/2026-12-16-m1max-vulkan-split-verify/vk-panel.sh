#!/usr/bin/env bash
# m1max-host M1 Max (Vulkan): live managed gate (K=7, chained VERIFY blocks), then a panel ABBA (S0 S1, ABBA pairs, S2) with the
# public DFlash2 drafter: S = stock llama-server, A = plain worker, B = managed worker. Every leg must return S's IDs.
# Apple ICD only (the B60 eGPU is never opened), one GPU lock for the whole run, refuse without memory headroom.
set -uo pipefail
[[ $(hostname) == m1max-host-linux ]] || exit 9
export R=${R:-/dev/shm/opus-ns-apple-vfy}
export MODEL=${MODEL:-$HOME/models/b60/cos401-qwen4-35b-jwcore-r13-IQ2X-mix.gguf}
export DRAFT=${DRAFT:-$HOME/models/Qwen4-35B-A3B-Dflash2/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf}
export EXPECT_DEVICE="Apple M1 Max" STOCK_MIB_MIN=${STOCK_MIB_MIN:-6000} PAIRS=${PAIRS:-2} SPEC_K=${SPEC_K:-3}
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json LLAMA_BUILD=$R/llama-v/build
N=$R/ns/layer-splice/native
O=$R/out/panel-$(date -u +%Y%m%dT%H%M%SZ); mkdir -p "$O"
avail_gb() { awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo; }
[ "$(avail_gb)" -ge "${MIN_AVAIL_GB:-30}" ] || { echo "REFUSED MemAvailable=$(avail_gb)G"; exit 3; }
exec 9>m1-gpu.lock; flock -w 900 9 || { echo LOCK_TIMEOUT; exit 4; }
{ date -u +%FT%TZ; cat /proc/sys/kernel/random/boot_id; uptime; free -g | sed -n 2,3p; df -h / /dev/shm | tail -2
  sha256sum "$MODEL" "$DRAFT"; env | grep -E '^(PANEL|SPEC_K|PAIRS|N_DECODE|B_WORKER|A_MODE)=' ; } > "$O/pre.txt" 2>&1
if [[ ${SKIP_LIVE:-0} != 1 ]]; then
    (cd "$N" && timeout 3000 python3 test_managed_live.py "$MODEL" --draft-spec draft-dflash2 --draft-model "$DRAFT" \
        --n-gpu-layers 99 --n-ctx 4096 --k 7 --n 128 -- --draft-n-max 7 --draft-chain) > "$O/managed-live.log" 2>&1; rc=$?
    echo "LIVE rc=$rc"; grep -a -E '^prompt|^drive|^door|^PASS|calibration|verify_limit|Error|assert' "$O/managed-live.log" | tail -12
    [ $rc -eq 0 ] || { tail -30 "$O/managed-live.log"; echo STOPPED; exit 1; }
fi
[[ ${SKIP_PANEL:-0} == 1 ]] && { echo "OUT=$O"; exit 0; }
python3 "$R/ns/receipts/2026-12-16-gb10-dflash2-base-quiet/panel.py" > "$O/panel.out" 2>&1; rc=$?
echo "PANEL rc=$rc"; grep -a -e '^RECEIPT' -e '^REFERENCE' -e Error -e AssertionError "$O/panel.out" | tail -5
mv "$(ls -dt "$R"/panel-*/ | head -1)" "$O/run" 2>/dev/null
{ date -u +%FT%TZ; free -g | sed -n 2,3p; } >> "$O/pre.txt"
echo "OUT=$O"
