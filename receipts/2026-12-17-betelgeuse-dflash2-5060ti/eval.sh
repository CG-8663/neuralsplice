#!/bin/bash
set -u
exec > >(tee -a /tmp/bel-5060-eval.log) 2>&1
echo "=== bel-5060 eval start $(date -Is) ==="
BIN=$HOME/betelgeuse-src/build/bin/bel-server
TARGET=$MODELS/qwen4-35b-q4km/cos401-qwen4-35b-jwcore-r13-Q4_K_M.gguf
DRAFT=$MODELS/betelgeuse/Qwen4-35B-A3B-DFlash2-MXFP4.gguf
OUT=$HOME/bel-5060-out; mkdir -p "$OUT"
PORT=8095
PROMPT='Write a Python module that implements a small HTTP server with routing, JSON request parsing, and graceful shutdown. Include docstrings.'

bench() {
  local label=$1; shift
  echo "=== launch $label $(date -Is) ==="
  "$BIN" -m "$TARGET" "$@" --port $PORT --host 127.0.0.1 -c 8192 --temp 0 >"$OUT/$label.log" 2>&1 &
  local pid=$!
  local ok=0 i
  for i in $(seq 1 300); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then ok=1; break; fi
    if ! kill -0 $pid 2>/dev/null; then echo "$label: server died"; break; fi
    sleep 2
  done
  echo "$label health=$ok after ${i}x2s"
  [ $ok = 1 ] || { tail -20 "$OUT/$label.log"; kill $pid 2>/dev/null; wait $pid 2>/dev/null; return 1; }
  curl -s "http://127.0.0.1:$PORT/v1/completions" -H 'Content-Type: application/json' \
    -d "{\"prompt\":\"$PROMPT\",\"max_tokens\":48,\"temperature\":0}" >"$OUT/$label-warm.json"
  curl -s "http://127.0.0.1:$PORT/v1/completions" -H 'Content-Type: application/json' \
    -d "{\"prompt\":\"$PROMPT\",\"max_tokens\":256,\"temperature\":0}" >"$OUT/$label-run.json"
  python3 - "$OUT/$label-run.json" <<'PY'
import json,sys
try:
    d=json.load(open(sys.argv[1])); t=d.get('timings') or {}
    print('TIMINGS', json.dumps(t))
    print('TEXT', repr(((d.get('choices') or [{}])[0].get('text') or '')[:150]))
except Exception as e:
    print('PARSE-ERR', e, open(sys.argv[1]).read()[:400])
PY
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  sleep 3
}

bench plain
bench specseq -md "$DRAFT" --spec-type draft-dflash2 -ngld all -ctkd bf16 -ctvd bf16 --spec-draft-adaptive --spec-verify sequential
echo "=== bel-5060 eval done $(date -Is) ==="
