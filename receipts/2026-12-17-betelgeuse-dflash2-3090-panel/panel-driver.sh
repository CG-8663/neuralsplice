#!/bin/bash
# 13773 leg-2: 3090 multi-prompt panel audit (Betelgeuse DFlash2 sequential
# vs plain, Qwen4-35B-A3B GSQ-RCO IQ3_XXS CPU-expert regime).
# ABBA: P[1-6] S[1-6] S[7-12] P[7-12]. Greedy, 256 tokens, byte-compare per prompt.
set -u
LOG=/tmp/agent-panel-driver.log
exec > >(tee -a "$LOG") 2>&1
echo "=== agent panel start $(date -Is) ==="
cleanup() {
  echo "=== cleanup: restarting qwen38-server.service $(date -Is) ==="
  sudo systemctl start qwen38-server.service || true
  sleep 3
  systemctl is-active qwen38-server.service || true
}
trap cleanup EXIT
trap 'echo "SIG - exiting"; exit 143' TERM INT HUP

# tenancy guards (same rule as bench-dflash2-3090.sh)
if tmux ls 2>/dev/null | grep -qE '^voice-run|^run2'; then
  echo "REFUSE: voice tmux live"; exit 1
fi
if pgrep -af 'gen_paraphrases|train_sft|train_dpo|accelerate|torchrun' >/dev/null; then
  echo "REFUSE: training proc"; exit 1
fi

BIN=$BEL/bin/bel-server
M1=$MODELS/qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
M2=$MODELS/qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf
DRAFT=$BEL/Qwen4-35B-A3B-DFlash2-MXFP4.gguf
PORT=8095
OUT=/tmp/agent-panel-out; mkdir -p "$OUT"
cp /tmp/agent-panel-prompts.json "$OUT/prompts.json"
MAXTOK=256

boot() { # label, extra args...
  local label="$1"; shift
  "$BIN" -m "$M1" --ple "$M2" "$@" --port $PORT --host 127.0.0.1 -c 8192 --temp 0 \
    >"$OUT/$label-server.log" 2>&1 &
  SRV=$!
  for i in $(seq 1 240); do
    curl -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
    kill -0 $SRV 2>/dev/null || break
    sleep 2
  done
  echo "boot $label health after ${i}x2s pid=$SRV"
  curl -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null || { echo "boot $label FAILED"; return 1; }
}

kill_srv() { kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; sleep 2; }

run_prompts() { # label lo hi  (prompt indices, 0-based)
  python3 - "$1" "$PORT" "$MAXTOK" "$OUT" "$2" "$3" <<'PY'
import json,sys,time,urllib.request
label,port,maxtok,out,lo,hi = sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4],int(sys.argv[5]),int(sys.argv[6])
prompts=json.load(open(f"{out}/prompts.json"))
for p in prompts[lo:hi]:
    body=json.dumps({"prompt":p["prompt"],"max_tokens":maxtok,"temperature":0,"cache_prompt":False}).encode()
    t0=time.time()
    req=urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions",data=body,headers={"Content-Type":"application/json"})
    d=json.load(urllib.request.urlopen(req,timeout=600))
    rec={"prompt_id":p["id"],"wall_s":round(time.time()-t0,3),
         "text":d["choices"][0]["text"],"timings":d.get("timings") or {},
         "load1":open("/proc/loadavg").read().split()[0]}
    json.dump(rec,open(f"{out}/{label}-{p['id']}.json","w"))
    t=rec["timings"]
    print(f"{label} {p['id']}: pred/s={t.get('predicted_per_second')} draft_n={t.get('draft_n')} acc={t.get('draft_n_accepted')}")
PY
}

# warm 48-token on a fixed throwaway prompt after each boot
warm() {
  curl -s -m 120 "http://127.0.0.1:$PORT/v1/completions" -H 'Content-Type: application/json' \
    -d '{"prompt":"List five prime numbers.","max_tokens":48,"temperature":0}' >"$OUT/$1-warm.json" || echo "warm $1 curl failed"
}

sudo systemctl stop qwen38-server.service 2>/dev/null; sleep 3

boot plain-a
warm plain-a
run_prompts plain-a 0 6
kill_srv

boot spec -md "$DRAFT" --spec-type draft-dflash2 -ngld all \
  -ctkd bf16 -ctvd bf16 --spec-draft-adaptive --spec-verify sequential
warm spec
run_prompts spec 0 6
run_prompts spec 6 12
kill_srv

boot plain-b
warm plain-b
run_prompts plain-b 6 12
kill_srv

echo "=== agent panel done $(date -Is) ==="
