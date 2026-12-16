#!/usr/bin/env bash
# GB10 DFlash2 managed decode on the matched base target, run half. Call it through window.sh.
#   run.sh [exact] [live] [ref] [trace] [survey] [panel]     default: exact live panel
# exact: test_cuda_verify trio on this target (the #94 run.sh step, unchanged)
# live:  test_managed_live.py at the widest draft (K = 7, two chained VERIFY blocks)
# ref:   stock greedy reference for the held-out tuning set
# trace: per-round cost and acceptance on the held-out set. TRACE="N_MAX:K,K,..;N_MAX:K,.." (tuning only);
#        DRAFT_SPEC picks the drafter types, TAG names the output (rounds-nN_MAX$TAG.json)
# survey: survey.py, the drafter's accept length at every held-out position (tuning only)
# panel: panel.py (stock llama-server vs plain worker vs managed worker, ABBA)
set -u
R=${R:-$HOME/scratch/fable-ns-proof2-v2}
old=$R/ns/receipts/2026-12-15-gb10-dflash2-managed-decode
here=$R/ns/receipts/2026-12-16-gb10-dflash2-base-quiet
native=$R/ns/layer-splice/native
export R CUDA_VISIBLE_DEVICES=0 LLAMA_BUILD=$R/llama-v/build-ls
export MODEL=${MODEL:-$R/models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}
export DRAFT=${DRAFT:-$HOME/scratch/wAY-q4/dflash2-Q8_0.gguf}
log=$R/logs
dev=$R/dev
mkdir -p "$dev"
heldout=$R/ns/receipts/2026-12-14-rtx5060ti-qwen4-split-verify/heldout-prompts.json
(cd "$R" && sha256sum -c logs/runtime.sha256 > /dev/null) || { echo RUNTIME_CHANGED; exit 1; }
for step in ${*:-exact live panel}; do
    case $step in
    exact)
        bash "$old/run.sh" exact || { echo STOPPED; exit 1; } ;;
    live)
        (cd "$native" && timeout 3000 python3 test_managed_live.py "$MODEL" --draft-spec draft-dflash2 --draft-model "$DRAFT" \
            --n-gpu-layers 99 --n-ctx 4096 --k 7 --n 128 -- --draft-n-max 7) > "$log/managed-live.log" 2>&1; rc=$?
        echo "LIVE rc=$rc"; grep -E '^prompt|^drive|^door|^PASS|Error|assert' "$log/managed-live.log" | tail -12
        [ $rc -eq 0 ] || { tail -30 "$log/managed-live.log"; echo STOPPED; exit 1; } ;;
    ref)
        python3 "$here/panel.py" --reference "$heldout" "$dev/heldout-reference.json" || { echo STOPPED; exit 1; } ;;
    trace)
        for spec in $(echo "${TRACE:-7:7,6,5,4,3,2,1,0;4:3}" | tr ';' ' '); do
            n=${spec%%:*}
            f=$dev/rounds-n$n${TAG-}
            WORKER_FLAGS="--draft-n-max $n" python3 "$old/rounds.py" "$dev/heldout-reference.json" "$f.json" \
                $(echo "${spec#*:}" | tr ',' ' ') > "$f.out" 2>&1; rc=$?
            echo "TRACE n_max=$n rc=$rc"; tail -3 "$f.out"
            [ $rc -eq 0 ] || { echo STOPPED; exit 1; }
            python3 "$old/rounds.py" --stats "$f.json" > "$f.stats.json"
        done ;;
    survey)
        WORKER_FLAGS="--draft-n-max ${SURVEY_N_MAX:-7}" python3 "$here/survey.py" "$dev/heldout-reference.json" "$dev/survey.json" \
            > "$dev/survey.out" 2>&1; rc=$?
        echo "SURVEY rc=$rc"; tail -9 "$dev/survey.out"
        [ $rc -eq 0 ] || { echo STOPPED; exit 1; } ;;
    panel)
        python3 "$here/panel.py"; rc=$?
        echo "PANEL rc=$rc"; [ $rc -eq 0 ] || { echo STOPPED; exit 1; } ;;
    *) echo "unknown step $step"; exit 2 ;;
    esac
done
echo RUN_DONE
