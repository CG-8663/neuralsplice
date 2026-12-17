#!/usr/bin/env bash
# agent NeuralSplice arms v2: per-policy splice-core serve doors on spark.
# Usage: arms2.sh tok | arms2.sh arm NAME PORT MODE SPECKVOCAB EXTRA
# MODE: off (fixed spec-k) | on (SPLM/heuristic) | online (bandit)
# EXTRA examples:
#   weights=${HOME}/agent/splm/force-k3.bin trace=1
#   state=${HOME}/agent/state/online.json trace=1
#   weights=...v2.bin trace=1 tier2=${HOME}/agent/tier2.sock
set -uo pipefail
export GGML_DISABLE_VULKAN=1
export OMP_NUM_THREADS=4
export LS_DEBUG=1
W=${W:-${HOME}/src/ls-worker-spark/ls-worker-llamacpp}
SC=${SC:-${HOME}/agent/src/native/splice-core/zig-out/bin/splice-core}
GGUF=${GGUF:-${HOME}/models/gguf/Qwen3-0.6B-Q4_0.gguf}
LAYERS=${LAYERS:-0:28}
VOCAB=${VOCAB:-151936}
D=${WROOT:-$HOME/agent}
mkdir -p "$D/traces" "$D/state" "$D/logs" "$D/splm"

NAME=$2; PORT=$3; MODE=$4; K=$5; EXTRA=${6:-}
S="gap1_${NAME}_$(date +%H%M%S)"
WEIGHTS=""; STATE=""; TIER2=""; TRACE=""
for kv in $EXTRA; do
  case "$kv" in
    weights=*) WEIGHTS="${kv#weights=}" ;;
    state=*)   STATE="${kv#state=}" ;;
    tier2=*)   TIER2="${kv#tier2=}" ;;
    trace=*)   TRACE="${kv#trace=}" ;;
  esac
done
ARGS=(--session "$S"
  --chans "drv2a:u32:1x512;b2drv:fp32:1x$VOCAB;d2w:u32:1x512;w2d:u32:1x512"
  --in drv2a --out b2drv --drafter d2w:w2d --draft-op
  --listen "127.0.0.1:$PORT"
  --tokenize-url http://127.0.0.1:8499/tokenize
  --detokenize-url http://127.0.0.1:8499/detokenize
  --n-ctx 2048 --timeout 120
  --spec-k "$K" --meta-max-k 12 --metacontroller "$MODE"
  --spawn "$W --model $GGUF --first --last --session $S --layers $LAYERS --chan-in drv2a --chan-out b2drv"
  --spawn "$W --model $GGUF --first --last --session $S --layers $LAYERS --chan-in d2w --chan-out w2d")
[ -n "$WEIGHTS" ] && ARGS+=("--meta-weights" "$WEIGHTS")
[ -n "$STATE" ] && ARGS+=("--mc-state" "$STATE")
[ -n "$TRACE" ] && ARGS+=("--meta-trace" "$D/traces/$NAME.jsonl")
[ -n "$TIER2" ] && ARGS+=("--tier2-shm" "$TIER2")
exec "$SC" serve "${ARGS[@]}"
