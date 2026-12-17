#!/usr/bin/env bash
# wFY sandrune v0.4.0 leg 2 on m4-max-16: run both bench pairs with the Apple GPU pinned.
# No vulkaninfo here, so device proof comes from llama-bench --list-devices (saved before the legs).
set -euo pipefail
# lab exec runs as root: use the same explicit working path as stage-m4.sh.
W=${WFY_WORK:-/var/tmp/wfy-sandrune-040}
ASAHIIcd=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
cd "$W"

{
  echo "utc=$(date -u +%FT%TZ) load=$(cut -d' ' -f1-3 /proc/loadavg) boot_id=$(cat /proc/sys/kernel/random/boot_id)"
  echo "gpu_temps=$(for h in /sys/class/hwmon/hwmon*/temp1_input; do cat "$h" 2>/dev/null; done | tr '\n' ' ')"
} > logs/guard.txt 2>&1 || true

export VK_DRIVER_FILES=$ASAHIIcd
export VK_LOADER_DEBUG=error,warn
run_pair() {
  local n=$1
  ./src/tools/sandrune/sandrune bench --compare-stock model/Bonsai-27B-Q1_0.gguf > "logs/bench-pair$1.log" 2>&1
  echo "pair$1 bench_rc=$? utc=$(date -u +%T)"
  grep -E 'tg128|pp512|ERROR|not found|No devices|vkCreate' "logs/bench-pair$1.log" | cut -c1-150 | head -n 8
}
run_pair 1
run_pair 2
echo "ALL-PAIRS-DONE $(date -u +%FT%TZ)"
