#!/usr/bin/env bash
# agent sequential oracle sweep under the RAM guard: one door at a time.
set -uo pipefail
D=${WROOT:-$HOME/agent}
PY=${PY:-$HOME/.local/venvs/splice/bin/python}
ABBA=${ABBA:-$HOME/agent/real_prose_abba.py}
mkdir -p "$D/oracle" "$D/traces"

sweep_one () {  # name port mode k extra
  local name=$1 port=$2 mode=$3 k=$4 extra=$5
  echo "=== $name door up $(date +%H:%M:%S)"
  nohup ${HOME}/agent-arms2.sh arm "$name" "$port" "$mode" "$k" "$extra" \
    >> "$D/logs/arm-$name.log" 2>&1 &
  local door=$!
  sleep 12
  curl -s --max-time 90 -X POST "http://127.0.0.1:$port/v1/completions" \
    -H "Content-Type: application/json" \
    -d '{"prompt":"warmup","max_tokens":8,"temperature":0}' > /dev/null
  echo "=== $name sweep $(date +%H:%M:%S)"
  "$PY" "$ABBA" --corpus "$D/corpus-oracle.jsonl" \
    --arm "$name=http://127.0.0.1:$port" --ref "$name" \
    --n 24 --out "$D/oracle/$name.json" 2>&1 | tail -1
  echo "=== $name done rc=$? $(date +%H:%M:%S)"
  kill "$door" 2>/dev/null
  pkill -f "[s]plice-core serve --session gap1_$name" 2>/dev/null
  # scope worker kills to this arm's session (no global worker pkill)
  pkill -f "[l]s-worker-llamacpp.*gap1_$name" 2>/dev/null
  sleep 2
}

sweep_one force0 8421 on 4 "weights=$D/splm/force-0.bin trace=1"
sweep_one force1 8422 on 4 "weights=$D/splm/force-1.bin trace=1"
sweep_one force3 8423 on 4 "weights=$D/splm/force-3.bin trace=1"
sweep_one force13 8424 on 4 "weights=$D/splm/force-13.bin trace=1"
sweep_one online 8425 online 2 "state=$D/state/online.json trace=1"
echo "SEQ-ORACLE-DONE $(date +%H:%M:%S)"
