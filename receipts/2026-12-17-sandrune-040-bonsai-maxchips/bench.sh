#!/usr/bin/env bash
# agent sandrune v0.4.0 leg 1 on m1max-host-linux: run bench --compare-stock twice, with the Apple GPU pinned.
# Usage: bench.sh <pair-number>   (writes logs/bench-pair<N>.log and logs/guard-pair<N>.txt)
set -euo pipefail
W=$HOME/scratch/agent-sandrune-040
N=${1:?pair number}
ASAHIIcd=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
cd "$W"

# Cleanliness guard, recorded before the legs: who else is on the Apple GPU and the eGPU.
{
  echo "utc=$(date -u +%FT%TZ) load=$(cut -d' ' -f1-3 /proc/loadavg)"
  nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>/dev/null | sed 's/^/nvidia /'
  echo "apple_renderD128_openers=$(fuser /dev/dri/renderD128 2>/dev/null | wc -w)"
  fuser -v /dev/dri/renderD128 2>&1 | awk 'NR>1{print $1, $2}' | sort -u | head -n 8
} > "logs/guard-pair$N.txt" 2>&1 || true
cat "logs/guard-pair$N.txt" | cut -c1-120

export VK_DRIVER_FILES=$ASAHIIcd   # loader sees the Apple GPU only; the tool copies os.environ
export VK_LOADER_DEBUG=error,warn
./src/tools/sandrune/sandrune bench --compare-stock model/Bonsai-27B-Q1_0.gguf > "logs/bench-pair$N.log" 2>&1
rc=$?
echo "bench_rc=$rc utc_end=$(date -u +%FT%TZ)" | tee -a "logs/bench-pair$N.log"
grep -E '^--- SANDRUNE|tg128|pp512|tg64 |load time|deviceName|Apple|Mesa|ERROR' "logs/bench-pair$N.log" | cut -c1-170 | head -n 24
exit $rc
