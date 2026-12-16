#!/usr/bin/env bash
# GB10 DFlash2 managed decode on the matched base target, run half. Call it through window.sh.
#   run.sh [exact] [live] [ref] [trace] [survey] [check] [panel] [fixed] [sweep]   default: exact live panel fixed sweep
# exact:  test_cuda_verify trio on this target (the #94 run.sh step, unchanged)
# live:   test_managed_live.py at the widest draft (K = 7 with --draft-chain: two chained VERIFY blocks)
# panel:  panel.py, stock llama-server vs plain worker vs managed worker, ABBA          -> $R/run-plain
# fixed:  panel.py with A_MODE=fixed, the managed worker with the reflex off vs on      -> $R/run-fixed
# sweep:  fixed K = 3, 4, 6, 8 on the panel through rounds.py, against run-plain's reference
# Tuning only, on SET=heldout (default) or SET=prose, never on the panel:
# ref:    stock greedy reference for the set
# trace:  per-round cost and acceptance at fixed K. TRACE="N_MAX:K,K,..;N_MAX:K,.."; DRAFT_SPEC picks the
#         drafter types; TAG names the output (rounds-nN_MAX$TAG.json)
# survey: survey.py, the drafter's accept length at every position
# check:  the managed arm as shipped (the door chooses K), IDs against the set's reference
set -u
R=${R:?set R to the run directory (models/, llama-v/, llama-s/, ns/)}
old=$R/ns/receipts/2026-12-15-gb10-dflash2-managed-decode
here=$R/ns/receipts/2026-12-16-gb10-dflash2-base-quiet
native=$R/ns/layer-splice/native
export R CUDA_VISIBLE_DEVICES=0 LLAMA_BUILD=$R/llama-v/build-ls
export MODEL=${MODEL:-$R/models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}
export DRAFT=${DRAFT:?set DRAFT to dflash2-Q8_0.gguf}
log=$R/logs
dev=$R/dev
mkdir -p "$dev"
set_=${SET:-heldout}
case $set_ in
heldout) prompts=$R/ns/receipts/2026-12-14-rtx5060ti-qwen4-split-verify/heldout-prompts.json ;;
prose) prompts=$here/tuning-prose.json ;;
*) echo "unknown SET $set_"; exit 2 ;;
esac
ref=$dev/$set_-reference.json
(cd "$R" && sha256sum -c logs/runtime.sha256 > /dev/null) || { echo RUNTIME_CHANGED; exit 1; }
# window.sh stops SGLang; the three ~/llama.cpp servers stay loaded and are not this lane's to stop. Note every
# 5 s sample in which one of them used more than a fifth of a core, so a disturbed leg can be told from a quiet one.
watch_residents() {
    declare -A last
    local n=0
    while :; do
        # The one-minute load average every 30 s: another lane's CPU job shows here, not on the card.
        [ $((n++ % 6)) -eq 0 ] && echo "LOAD $(date -u +%FT%TZ) $(cut -d' ' -f1-3 /proc/loadavg)"
        for pid in $(pgrep -f "^$HOME/llama.cpp/build/bin/llama-server"); do
            now=$(awk '{print $14 + $15}' "/proc/$pid/stat" 2> /dev/null) || continue
            if [ -n "${last[$pid]-}" ] && [ $((now - last[$pid])) -gt 100 ]; then
                echo "RESIDENT_BUSY $(date -u +%FT%TZ) pid=$pid ticks=$((now - last[$pid]))"
            fi
            last[$pid]=$now
        done
        sleep 5
    done
}
echo "RUN $(date -u +%FT%TZ) $*" >> "$log/residents.log"
watch_residents >> "$log/residents.log" &
watch=$!
trap 'kill "$watch" 2> /dev/null' EXIT
# trace_k REFERENCE OUT_STEM N_MAX "K K ..": rounds.py on one resident worker, every pass checked against REFERENCE
trace_k() {
    # shellcheck disable=SC2086  # $4 is a list of K values
    WORKER_FLAGS="--draft-n-max $3 --draft-chain" python3 "$old/rounds.py" "$1" "$2.json" $4 > "$2.out" 2>&1 || return 1
    python3 "$old/rounds.py" --stats "$2.json" > "$2.stats.json"
}
# panel_run NAME [ENV=VALUE]: one panel.py ABBA, its directory renamed to $R/run-NAME
panel_run() {
    local name=$1; shift
    [ ! -e "$R/run-$name" ] || { echo "run-$name exists"; return 1; }
    env "$@" python3 "$here/panel.py" | tee "$log/panel-$name.out"
    [ "${PIPESTATUS[0]}" -eq 0 ] || return 1
    mv "$(ls -dt "$R"/panel-*/ | head -1)" "$R/run-$name"
}
for step in ${*:-exact live panel fixed sweep}; do
    case $step in
    exact)
        bash "$old/run.sh" exact || { echo STOPPED; exit 1; } ;;
    live)
        (cd "$native" && timeout 3000 python3 test_managed_live.py "$MODEL" --draft-spec draft-dflash2 --draft-model "$DRAFT" \
            --n-gpu-layers 99 --n-ctx 4096 --k 7 --n 128 -- --draft-n-max 7 --draft-chain) > "$log/managed-live.log" 2>&1; rc=$?
        echo "LIVE rc=$rc"; grep -E '^prompt|^drive|^door|^PASS|Error|assert' "$log/managed-live.log" | tail -12
        [ $rc -eq 0 ] || { tail -30 "$log/managed-live.log"; echo STOPPED; exit 1; } ;;
    ref)
        python3 "$here/panel.py" --reference "$prompts" "$ref" || { echo STOPPED; exit 1; } ;;
    trace)
        for spec in $(echo "${TRACE:-7:7,6,5,4,3,2,1,0;4:3}" | tr ';' ' '); do
            n=${spec%%:*}
            f=$dev/rounds-n$n${TAG-}
            trace_k "$ref" "$f" "$n" "$(echo "${spec#*:}" | tr ',' ' ')"; rc=$?
            echo "TRACE $set_ n_max=$n rc=$rc"; tail -3 "$f.out"
            [ $rc -eq 0 ] || { echo STOPPED; exit 1; }
        done ;;
    survey)
        WORKER_FLAGS="--draft-n-max ${SURVEY_N_MAX:-7}" python3 "$here/survey.py" "$ref" "$dev/survey${TAG-}.json" \
            > "$dev/survey${TAG-}.out" 2>&1; rc=$?
        echo "SURVEY $set_ rc=$rc"; tail -9 "$dev/survey${TAG-}.out"
        [ $rc -eq 0 ] || { echo STOPPED; exit 1; } ;;
    check)
        python3 "$here/panel.py" --check "$prompts" "$ref" "$dev/check-$set_" > "$dev/check-$set_.out" 2>&1; rc=$?
        echo "CHECK $set_ rc=$rc"; tail -12 "$dev/check-$set_.out" | cut -c1-330
        [ $rc -eq 0 ] || { echo STOPPED; exit 1; } ;;
    panel)
        panel_run plain A_MODE=plain; rc=$?
        echo "PANEL rc=$rc"; [ "$rc" -eq 0 ] || { echo STOPPED; exit 1; } ;;
    fixed)
        panel_run fixed A_MODE=fixed; rc=$?
        echo "FIXED rc=$rc"; [ "$rc" -eq 0 ] || { echo STOPPED; exit 1; } ;;
    sweep)
        trace_k "$R/run-plain/reference.json" "$R/run-plain/sweep" 7 "8 6 4 3 0"; rc=$?
        echo "SWEEP rc=$rc"; tail -4 "$R/run-plain/sweep.out"
        [ $rc -eq 0 ] || { echo STOPPED; exit 1; } ;;
    *) echo "unknown step $step"; exit 2 ;;
    esac
done
echo RUN_DONE
