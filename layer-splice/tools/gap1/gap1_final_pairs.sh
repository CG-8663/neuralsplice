#!/usr/bin/env bash
# agent final pairwise ABBA under the RAM guard: mono anchor + one comparator
# per pass (2 doors = 4 workers resident max). Heldout split only.
set -uo pipefail
D=${WROOT:-$HOME/agent}
PY=${PY:-$HOME/.local/venvs/splice/bin/python}
ABBA=${ABBA:-$HOME/agent/real_prose_abba.py}
N=${N:-30}
mkdir -p "$D/final"

pass () {  # name port  (mono is always arm A for the parity anchor)
  local name=$1 port=$2
  echo "=== pass mono+$name $(date +%H:%M:%S)"
  nohup "${LAUNCHER:-$HOME/agent-arms2.sh}" arm mono 8411 off 0 >> "$D/logs/arm-mono.log" 2>&1 &
  local d1=$!
  local extra=""; local mode=off; local k=0
  case "$name" in
    learned) mode=on;  k=4; extra="weights=$D/splm/splm-v2.bin trace=1 tier2=$D/tier2-gap1.sock" ;;
    ngram)   mode=on;  k=4; extra="weights=$D/splm/force-13.bin" ;;
    bandit)  mode=online; k=2; extra="state=$D/state/final-bandit.json" ;;
    k1)      mode=off; k=1 ;;
    k3)      mode=off; k=3 ;;
  esac
  nohup "${LAUNCHER:-$HOME/agent-arms2.sh}" arm "$name" "$port" "$mode" "$k" "$extra" \
    >> "$D/logs/arm-$name.log" 2>&1 &
  local d2=$!
  local t2=""
  if [ "$name" = "learned" ]; then
    sleep 10
    ( cd "$D/src/tier2-ane" && OMP_NUM_THREADS=2 nohup "$PY" -m tier2_ane.worker \
      --shm "$D/tier2-gap1.sock" --pkg artifacts/h13 --backend cpu \
      --cadence-ms 20 >> "$D/logs/tier2-worker.log" 2>&1 & echo $! > "$D/tier2.pid" )
    sleep 3
    t2=$(cat "$D/tier2.pid" 2>/dev/null || true)
    echo "tier2 worker pid=$t2"
  fi
  sleep 2
  curl -s --max-time 90 -X POST http://127.0.0.1:8411/v1/completions -H "Content-Type: application/json" -d '{"prompt":"warm","max_tokens":4,"temperature":0}' > /dev/null
  curl -s --max-time 90 -X POST "http://127.0.0.1:$port/v1/completions" -H "Content-Type: application/json" -d '{"prompt":"warm","max_tokens":4,"temperature":0}' > /dev/null
  "$PY" "$ABBA" --corpus "$D/corpus-final.jsonl" \
    --arm mono=http://127.0.0.1:8411 --arm "$name=http://127.0.0.1:$port" \
    --ref mono --n "$N" --out "$D/final/$name.json" 2>&1 | tail -1
  echo "=== pass $name rc=$? done $(date +%H:%M:%S)"
  [ -n "${t2:-}" ] && kill "$t2" 2>/dev/null
  kill "$d1" "$d2" 2>/dev/null
  pkill -f "[s]plice-core serve --session gap1_mono" 2>/dev/null
  pkill -f "[s]plice-core serve --session gap1_$name" 2>/dev/null
  # scope worker kills to THIS pass's sessions: a global worker pkill
  # would take down other lanes' resident doors (review finding, agent)
  pkill -f "[l]s-worker-llamacpp.*gap1_mono" 2>/dev/null
  pkill -f "[l]s-worker-llamacpp.*gap1_$name" 2>/dev/null
  sleep 3
}

pass k1 8412
pass k3 8413
pass ngram 8424
pass bandit 8425
pass learned 8426
echo "FINAL-PAIRS-DONE $(date +%H:%M:%S)"
