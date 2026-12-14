#!/usr/bin/env bash
# Three sequential sweeps on the same prompts. These are timings, not an ABBA verdict.
# SPARK/STUDIO: SSH aliases; *_IP: trusted link addresses. Use absolute remote paths.
set -euo pipefail
: "${SPARK:?prefill SSH alias}" "${STUDIO:?decode SSH alias}" "${SPARK_IP:?prefill IP}" "${STUDIO_IP:?decode IP}"
: "${GGUF:?prefill GGUF}" "${CFGJSON:?model config}" "${MLXMODEL:?decode model}" "${HF_DIR:?tokenizer directory}"
LENGTHS=${LENGTHS:-"8192 16384"}
NGEN=${NGEN:-256}
REPEAT=${REPEAT:-1}
KV_TYPE=${KV_TYPE:-f16}
NCTX=${NCTX:-40960}
PREPORT=${PREPORT:-8471}
DPORT=${DPORT:-8472}
SPORT=${SPORT:-8473}
OUT=${OUT:-$(mktemp -d)}
PREFILL_REPO=${PREFILL_REPO:-$HOME/NeuralSplice}
DECODE_REPO=${DECODE_REPO:-$HOME/NeuralSplice}
LLAMA_SRC=${LLAMA_SRC:-$HOME/src/llama.cpp}
LLAMA_BUILD=${LLAMA_BUILD:-$LLAMA_SRC/build-cuda-qwen4/bin}
SPARK_PY=${SPARK_PY:-python3}
STUDIO_PY=${STUDIO_PY:-python3}
CORPUS_SRC=${CORPUS_SRC:-$HOME/corpus/sharegpt.jsonl}
read -ra lengths <<< "$LENGTHS"
mkdir -p "$OUT"

remote() {
    local host=$1 cmd
    shift
    printf -v cmd '%q ' "$@"
    ssh -o BatchMode=yes -o ConnectTimeout=10 -- "$host" "$cmd"
}
# Each remote supervisor owns exactly one child. Closing stdin ends that service,
# including on an SSH disconnect. Never match unrelated processes by name.
server() {
    local host=$1 py=$2
    shift 2
    remote "$host" "$py" -c '
import subprocess, sys
with subprocess.Popen(sys.argv[1:], stdin=subprocess.DEVNULL) as child:
    try:
        sys.stdin.read()
    finally:
        child.terminate()
' "$@"
}
wait_http() {
    for _ in {1..84}; do
        remote "$1" curl -fsS -m3 "http://127.0.0.1:$2/$3" >/dev/null && return
        sleep 5
    done
    echo "Readiness timed out: $1:$2/$3" >&2
    return 1
}
pre=$(remote "$SPARK" mktemp -d /tmp/xkv.XXXXXXXX)
dec=$(remote "$STUDIO" mktemp -d /tmp/xkv.XXXXXXXX)
tool=$PREFILL_REPO/xkv-bridge/tools/xkv_llama_tool
if ! remote "$SPARK" test -x "$tool"; then
    remote "$SPARK" g++ -O2 -std=c++17 "$tool.cpp" -o "$tool" \
        "-I$LLAMA_SRC/include" "-I$LLAMA_SRC/src" "-I$LLAMA_SRC/ggml/include" \
        "-L$LLAMA_BUILD" -lllama "-Wl,-rpath,$LLAMA_BUILD"
fi
disagg=(env "PYTHONPATH=$DECODE_REPO/xkv-bridge" "$STUDIO_PY" "$DECODE_REPO/xkv-bridge/tools/xkv_disagg.py")
remote "$STUDIO" "${disagg[@]}" prompts "$HF_DIR" "$CORPUS_SRC" "$dec/prompts.npz" "${lengths[@]}"
scp -q -- "$STUDIO:$dec/prompts.npz" "$OUT/xkv27b-prompts.npz"
scp -q -- "$OUT/xkv27b-prompts.npz" "$SPARK:$pre/prompts.npz"

# The left side owns the write end of the pipe for the duration of the sweep.
# Send all benchmark output to files or stderr, not to the supervisor's stdin.
bridge() {
    for _ in {1..60}; do
        if remote "$SPARK" ss -H -tln "sport = :$PREPORT" | grep -q .; then break; fi
        sleep 5
    done
    remote "$SPARK" ss -H -tln "sport = :$PREPORT" | grep -q .
    wait_http "$STUDIO" "$DPORT" v1/health
    remote "$STUDIO" "${disagg[@]}" service-sweep "http://127.0.0.1:$DPORT" "remote=$SPARK_IP:$PREPORT" \
        "$dec/prompts.npz" "$REPEAT" "$NGEN" | tee "$OUT/bridge-sweep.json" >&2
}
bridge | server "$STUDIO" "$STUDIO_PY" env "PYTHONPATH=$DECODE_REPO/xkv-bridge" "$STUDIO_PY" \
    -m xkv.service "$DPORT" mlx "$MLXMODEL" float16 512 --allow-prefill "$SPARK_IP:$PREPORT" | \
    server "$SPARK" "$SPARK_PY" env "LD_LIBRARY_PATH=$LLAMA_BUILD" XKV_NGL=99 "XKV_NCTX=$NCTX" XKV_NUBATCH=2048 \
    "PYTHONPATH=$PREFILL_REPO/xkv-bridge" "$SPARK_PY" "$PREFILL_REPO/xkv-bridge/tools/xkv_disagg.py" \
    prefill-node "$tool" "$GGUF" "$CFGJSON" "$PREPORT" "$KV_TYPE" --bind "$SPARK_IP" --allow "$STUDIO_IP"

baseline() {
    local host=$1 py=$2 repo=$3 work=$4 port=$5 health=$6 name=$7
    wait_http "$host" "$port" "$health"
    remote "$host" "$py" "$repo/tools/xkv_standalone_time.py" --base "http://127.0.0.1:$port" \
        --npz "$work/prompts.npz" --n-gen "$NGEN" --out "$work/baseline.json" >&2
    scp -q -- "$host:$work/baseline.json" "$OUT/$name-standalone.json"
}
baseline "$SPARK" "$SPARK_PY" "$PREFILL_REPO" "$pre" "$SPORT" health spark | \
    server "$SPARK" "$SPARK_PY" env "LD_LIBRARY_PATH=$LLAMA_BUILD" "$LLAMA_BUILD/llama-server" \
    -m "$GGUF" -ngl 99 -c "$NCTX" --parallel 1 --no-cache-prompt --host 127.0.0.1 --port "$SPORT"
baseline "$STUDIO" "$STUDIO_PY" "$DECODE_REPO" "$dec" "$DPORT" v1/models studio | \
    server "$STUDIO" "$STUDIO_PY" "$STUDIO_PY" -m mlx_lm.server --model "$MLXMODEL" --port "$DPORT"
echo "Results: $OUT; remote prompt files: $SPARK:$pre and $STUDIO:$dec"
