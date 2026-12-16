#!/usr/bin/env bash
# Tier-2 margin veto, wall-clock ABBA on the DGX Spark GB10: Qwen3-32B Q4_K_M target, Qwen3-4B draft.
# usage: run.sh prep|probe|calib|train|abba   (each stage is one bounded GPU window; prep uses no GPU)
# Preregistered in the private notebook before the first GPU stage. Stops on the first failed precondition.
set -uo pipefail
K=$HOME/scratch/fable-ns-proof3            # this kit, copied from the lane host
W=$HOME/scratch/wFP-q4ho                   # lane wFP's verified build: main c57d0b8 worker on fb8774a7 + llama-cuda-verify.patch
WORKER=$K/layer-splice/native/ls-worker-llamacpp   # this lane's build: main patch + the GB10 dense split (build.sh)
STOCK=$W/llama-s/build/bin/llama-server    # unpatched fb8774a7, used only to apply the chat template and tokenize on CPU
TARGET=${TARGET:-$HOME/models/spark-bench/qwen3-32b.Q4_K_M.gguf}
TARGET_LAYERS=${TARGET_LAYERS:-64}
DRAFT=${DRAFT:-$HOME/models/gguf/qwen3-4b-2507/Qwen3-4B-Instruct-2507-Q4_K_M.gguf}
DRAFT_LAYERS=${DRAFT_LAYERS:-36}   # the 1.7B candidate has 28
TAG=${TAG:-}                        # names a second probe so it does not overwrite the first
OUT=${OUT:-$K/out}
MIN_GB=${MIN_GB:-30}                 # the 32B target and a draft need about 23 GB of free unified memory
N_TOKENS=96
N_DRAFT=3
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$K/layer-splice LS_ENGINE=llamacpp
mkdir -p "$OUT"

avail_gb() { awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo; }
foreign() { nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v -E "sglang|$HOME/llama.cpp/build/bin/llama-server|fable-ns-proof3" || true; }
gpu_window() {
    # Another lane's benchmark on the card voids both runs; the pool lock must name this lane.
    [ -z "$(foreign)" ] || { echo "REFUSED foreign GPU job: $(foreign)"; exit 3; }
    head -1 /tmp/yukon-gpu.owner | grep -qx fable-ns-proof3 || { echo "REFUSED pool lock is not ours: $(head -1 /tmp/yukon-gpu.owner)"; exit 3; }
    [ "$(avail_gb)" -ge "$MIN_GB" ] || { echo "REFUSED MemAvailable=$(avail_gb)GB < $MIN_GB"; exit 3; }
    nvidia-smi --query-gpu=name,utilization.gpu --format=csv,noheader
}
bench() {  # bench NAME ARM IDS_FILE [extra ls_bench flags]
    local name=$1 arm=$2 ids=$3; shift 3
    python3 "$K/layer-splice/layersplice/ls_bench.py" --model "$TARGET" --gguf-layers $TARGET_LAYERS --gguf-vocab 151936 \
        --target-bin "$WORKER" --target-threads 8 --target-ctx 2048 --target-gpu-layers 99 \
        --prompt-tokens "$(python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" "$ids")" \
        --prompt-ids-file "$ids" --n-tokens $N_TOKENS --arms "$arm" --session "p3$name$arm" --send-logits \
        --draft-model "$DRAFT" --draft-layers $DRAFT_LAYERS --draft-threads 4 --draft-bin "$WORKER" --draft-gpu-layers 99 \
        --n-draft $N_DRAFT --draft-op --out "$OUT/$name-$arm.json" "$@" > "$OUT/$name-$arm.log" 2>&1
}

case "${1:?stage}" in
prep)   # CPU only: record identities, template and tokenize the prompts with the draft model's tokenizer
    sha256sum "$WORKER" "$K/llama-v/build-gb10/bin/libllama.so" "$K/llama-v/build-gb10/bin/libggml-cuda.so" \
        "$K/prompts.json" "$K/layer-splice/layersplice/ls_bench.py" "$K/layer-splice/tools/abba_margin_veto.py" \
        "$K/layer-splice/tools/train_margin_veto.py" | tee "$OUT/runtime.sha256"
    [ -s "$OUT/model.sha256" ] || sha256sum "$TARGET" "$DRAFT" | tee "$OUT/model.sha256"
    CUDA_VISIBLE_DEVICES= "$STOCK" -m "$DRAFT" -ngl 0 --port 18477 --no-warmup > "$OUT/tokenizer.log" 2>&1 &
    tok=$!
    python3 "$K/tok_prompts.py" 18477 "$K/prompts.json" "$OUT"; rc=$?
    kill $tok; wait $tok 2>/dev/null
    echo "PREP rc=$rc"; exit $rc ;;
probe)  # one plain and one static-spec run: is batched VERIFY admitted, and how long is a run?
    gpu_window
    for arm in g13c specsplit; do
        t0=$(date +%s); bench probe$TAG $arm "$OUT/ids-cal-code.json"; echo "PROBE$TAG $arm rc=$? wall=$(( $(date +%s) - t0 ))s"
    done
    grep -h "verify_limit\|calibration\|offloaded" /tmp/ls-tgt-*p3probe$TAG*.log /tmp/ls-draft-*p3probe$TAG*.log 2>/dev/null | sort | uniq -c
    python3 "$K/show.py" "$OUT/probe$TAG-g13c.json" "$OUT/probe$TAG-specsplit.json" ;;
calib)  # round log for the trainer: the veto arm with a gate that never vetoes, a mono probe every 8 rounds
    gpu_window
    python3 -c "import json; json.dump({'version': 1, 'type': 'margin-veto-logreg', 'feats': ['has_hist','ema_match','streak_rej','streak_acc','last_match_frac','last_gap_mean','last_gap_min','veto_run'], 'w': [0.0]*8, 'b': -1e9, 'thr': 0.0}, open('$OUT/veto-never.json','w'))"
    for p in cal-code cal-reason cal-edit cal-sum; do
        rm -f "$OUT/rounds-$p.jsonl"
        bench $p specveto "$OUT/ids-$p.json" --veto-file "$OUT/veto-never.json" --veto-log "$OUT/rounds-$p.jsonl" --veto-probe-every 8
        echo "CALIB $p rc=$? rounds=$(wc -l < "$OUT/rounds-$p.jsonl" 2>/dev/null)"
    done ;;
train)  # no GPU
    python3 "$K/layer-splice/tools/train_margin_veto.py" --rounds "$OUT"/rounds-cal-*.jsonl --label probe --out "$OUT/veto.json"
    echo "TRAIN rc=$?"; sha256sum "$OUT/veto.json" ;;
abba)   # 4 held-out prompts x 3 arms x 2 reps, arm order reversed on the second rep
    gpu_window
    python3 "$K/merge_ids.py" "$OUT" ev-code ev-reason ev-edit ev-sum > "$OUT/eval-ids.json"
    python3 "$K/layer-splice/tools/abba_margin_veto.py" --model "$TARGET" --gguf-layers $TARGET_LAYERS --gguf-vocab 151936 \
        --target-bin "$WORKER" --target-threads 8 --target-ctx 2048 --target-gpu-layers 99 \
        --draft-model "$DRAFT" --draft-layers $DRAFT_LAYERS --draft-threads 4 --draft-gpu-layers 99 --draft-op --n-draft $N_DRAFT \
        --n-tokens $N_TOKENS --veto-file "$OUT/veto.json" --veto-log --prompts "$OUT/eval-ids.json" --reps 2 \
        --arms g13c,specsplit,specveto --out-dir "$OUT/${ABBA_DIR:-abba}"
    echo "ABBA rc=$?" ;;
esac
