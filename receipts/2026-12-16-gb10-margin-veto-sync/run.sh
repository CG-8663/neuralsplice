#!/usr/bin/env bash
# The #100 margin-veto panel again, on the Qwen3-32B target with the Qwen3-1.7B draft that #100 picked, after the
# fix that keeps the drafter on the committed stream through plain steps. Same prompts, arms, K, token count,
# calibration, trainer and ABBA order as ../2026-12-16-gb10-margin-veto/run.sh; only the code under test changed.
#   run.sh prep|calib|train|abba     (prep uses no GPU; run the GPU stages inside one exclusive window)
set -uo pipefail
R=${R:?set R to the run directory (ns/ is this checkout)}
K=$R/ns                                    # this checkout on the host
old=$K/receipts/2026-12-16-gb10-margin-veto
WORKER=$K/layer-splice/native/ls-worker-llamacpp      # main's worker on fb8774a7 + llama-cuda-verify.patch
LLAMA=${LLAMA:?set LLAMA to the bin/ of llama.cpp fb8774a7 + llama-cuda-verify.patch}
STOCK=${STOCK:?set STOCK to an unpatched fb8774a7 llama-server}   # CPU tokenizer only
TARGET=$HOME/models/spark-bench/qwen3-32b.Q4_K_M.gguf
TARGET_LAYERS=64
DRAFT=$HOME/models/gguf/split-harness/Qwen3-1.7B-Q4_K_M.gguf
DRAFT_LAYERS=28
OUT=${OUT:-$R/out32}
MIN_GB=${MIN_GB:-30}
N_TOKENS=96
N_DRAFT=3
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$K/layer-splice LS_ENGINE=llamacpp
mkdir -p "$OUT"

avail_gb() { awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo; }
foreign() { nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v -E "sglang|$HOME/llama.cpp/build/bin/llama-server" || true; }
gpu_window() {
    # Another benchmark on the card voids both; the exclusive window must be held (window.sh writes its holder).
    [ -z "$(foreign)" ] || { echo "REFUSED foreign GPU job: $(foreign)"; exit 3; }
    [ "$(head -1 /tmp/spark-gpu.lock)" != free ] || { echo "REFUSED /tmp/spark-gpu.lock is not held"; exit 3; }
    [ "$(avail_gb)" -ge "$MIN_GB" ] || { echo "REFUSED MemAvailable=$(avail_gb)GB < $MIN_GB"; exit 3; }
    nvidia-smi --query-gpu=name,utilization.gpu --format=csv,noheader
}
bench() {  # bench NAME ARM IDS_FILE [extra ls_bench flags]
    local name=$1 arm=$2 ids=$3; shift 3
    python3 "$K/layer-splice/layersplice/ls_bench.py" --model "$TARGET" --gguf-layers $TARGET_LAYERS --gguf-vocab 151936 \
        --target-bin "$WORKER" --target-threads 8 --target-ctx 2048 --target-gpu-layers 99 \
        --prompt-tokens "$(python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" "$ids")" \
        --prompt-ids-file "$ids" --n-tokens $N_TOKENS --arms "$arm" --session "o3$name$arm" --send-logits \
        --draft-model "$DRAFT" --draft-layers $DRAFT_LAYERS --draft-threads 4 --draft-bin "$WORKER" --draft-gpu-layers 99 \
        --n-draft $N_DRAFT --draft-op --out "$OUT/$name-$arm.json" "$@" > "$OUT/$name-$arm.log" 2>&1
}

case "${1:?stage}" in
sha)    # identities of what runs: the worker, its llama build, the scripts
    (cd "$R" && sha256sum "$WORKER" "$LLAMA/libllama.so" "$LLAMA/libggml-cuda.so" "$old/prompts.json" \
        "$K/layer-splice/layersplice/ls_bench.py" "$K/layer-splice/tools/abba_margin_veto.py" \
        "$K/layer-splice/tools/train_margin_veto.py" | sed "s#$R/##; s#$HOME/##") | tee "$OUT/runtime.sha256" ;;
prep)   # CPU only: identities, then the prompts templated and tokenized by a stock llama-server
    bash "$0" sha
    [ -s "$OUT/model.sha256" ] || (cd "$HOME/models" && sha256sum spark-bench/qwen3-32b.Q4_K_M.gguf \
        gguf/split-harness/Qwen3-1.7B-Q4_K_M.gguf) | tee "$OUT/model.sha256"
    CUDA_VISIBLE_DEVICES= "$STOCK" -m "$DRAFT" -ngl 0 --port 18478 --no-warmup > "$OUT/tokenizer.log" 2>&1 &
    tok=$!
    python3 "$old/tok_prompts.py" 18478 "$old/prompts.json" "$OUT"; rc=$?
    kill $tok; wait $tok 2>/dev/null
    echo "PREP rc=$rc"; exit $rc ;;
calib)  # the veto arm with a gate that never vetoes, a plain probe step every 8 rounds
    gpu_window
    python3 -c "import json; json.dump({'version': 1, 'type': 'margin-veto-logreg', 'feats': ['has_hist','ema_match','streak_rej','streak_acc','last_match_frac','last_gap_mean','last_gap_min','veto_run'], 'w': [0.0]*8, 'b': -1e9, 'thr': 0.0}, open('$OUT/veto-never.json','w'))"
    for p in cal-code cal-reason cal-edit cal-sum; do
        rm -f "$OUT/rounds-$p.jsonl"
        bench $p specveto "$OUT/ids-$p.json" --veto-file "$OUT/veto-never.json" --veto-log "$OUT/rounds-$p.jsonl" --veto-probe-every 8
        echo "CALIB $p rc=$? rounds=$(wc -l < "$OUT/rounds-$p.jsonl" 2>/dev/null)"
        # A worker that kept verify_limit=1 verifies each draft alone: its rounds would teach the gate to veto all.
        grep -h "verify_limit" "/tmp/ls-tgt-specveto-o3${p}specveto.log" | tee -a "$OUT/admission-calib.txt"
        grep -q "verify_limit=4" "/tmp/ls-tgt-specveto-o3${p}specveto.log" || { echo "ADMIT_FAILED $p"; exit 5; }
    done ;;
train)  # no GPU
    python3 "$K/layer-splice/tools/train_margin_veto.py" --rounds "$OUT"/rounds-cal-*.jsonl --label probe --out "$OUT/veto.json"
    echo "TRAIN rc=$?"; sha256sum "$OUT/veto.json" ;;
abba)   # 4 held-out prompts x 3 arms x 2 reps, arm order reversed on the second rep
    gpu_window
    python3 "$old/merge_ids.py" "$OUT" ev-code ev-reason ev-edit ev-sum > "$OUT/eval-ids.json"
    python3 "$K/layer-splice/tools/abba_margin_veto.py" --model "$TARGET" --gguf-layers $TARGET_LAYERS --gguf-vocab 151936 \
        --target-bin "$WORKER" --target-threads 8 --target-ctx 2048 --target-gpu-layers 99 \
        --draft-model "$DRAFT" --draft-layers $DRAFT_LAYERS --draft-threads 4 --draft-gpu-layers 99 --draft-op --n-draft $N_DRAFT \
        --n-tokens $N_TOKENS --veto-file "$OUT/veto.json" --veto-log --prompts "$OUT/eval-ids.json" --reps 2 \
        --arms g13c,specsplit,specveto --out-dir "$OUT/${ABBA_DIR:-abba}"
    echo "ABBA rc=$?" ;;
panel)  # every GPU stage, in the order #100 ran them
    for s in calib train; do bash "$0" $s || exit 5; done
    ABBA_DIR=abba-a bash "$0" abba && ABBA_DIR=abba-b bash "$0" abba
    python3 "$old/summarize.py" "$OUT" ;;
esac
