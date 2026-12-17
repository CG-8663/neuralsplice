#!/usr/bin/env bash
# Reproduce what can be checked about the NeuralSplice paper on this machine, and say plainly what cannot.
#
#   scripts/reproduce_paper.sh            all stages, then a PDF build into a temp dir
#   scripts/reproduce_paper.sh --no-pdf   skip the LaTeX build
#   scripts/reproduce_paper.sh --strict   a skipped host leg counts as a failure (run this on a receipted host)
#
# Stages (each independent; the exit code is nonzero if any one fails):
#   1 pins       every receipt in paper/verified_receipts.json exists and matches its SHA-256
#   2 paper      paper/receipts.tex is exactly what the pinned receipts generate; the manuscript quotes no
#                hand-typed measurement and no unknown key
#   3 ratios     each engines-table speedup, re-derived from its per-leg rows, equals its receipt's number
#   4 pins-lean  the Lean model's source pins still match the files they were reviewed against
#   5 tests      the tools/ test suite, plus the ablation matrix (which re-runs the checked-in tests)
#   6 pdf        the manuscript builds with no undefined reference (into a temp dir; the tracked PDF is untouched)
#
# A "host leg" is a harness that needs a machine this script cannot supply (a CUDA llama.cpp, the Strata
# sources, PrismML, MLX binaries). It is reported as NOT reproduced, never as passed. The numbers it would
# check are pinned receipts from the runs that produced them; stages 1-3 prove the paper matches those
# receipts, not that the hardware would reproduce them.
set -uo pipefail
cd "$(dirname "$0")/.."

PDF=1
STRICT=0
for arg in "$@"; do
  case "$arg" in
    --no-pdf) PDF=0 ;;
    --strict) STRICT=1 ;;
    -h|--help) sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $arg (try --help)" >&2; exit 2 ;;
  esac
done

FAILED=()
SKIPPED=()
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

stage() {  # stage <name> <command...>
  local name="$1"; shift
  printf '\n== %s\n' "$name"
  if "$@"; then echo "-- $name: ok"; else echo "-- $name: FAILED"; FAILED+=("$name"); fi
}

stage "1 pins" python3 scripts/run_ablations.py --stage verify
stage "2 paper" python3 scripts/sync_paper_tables.py --check
stage "3 ratios" python3 tools/check_engine_ratios.py
stage "4 pins-lean" python3 formal/lean/verify_pin.py

printf '\n== 5 tests\n'
python3 -m pytest tools -q -p no:cacheprovider
TOOLS_RC=$?
python3 scripts/run_ablations.py --stage run > "$TMP/run.out" 2>&1
ABL_RC=$?
cat "$TMP/run.out"
python3 scripts/run_ablations.py --stage table --check
TABLE_RC=$?
if [ $TOOLS_RC -eq 0 ] && [ $ABL_RC -eq 0 ] && [ $TABLE_RC -eq 0 ]; then echo "-- 5 tests: ok"; else echo "-- 5 tests: FAILED"; FAILED+=("5 tests"); fi
while IFS= read -r line; do SKIPPED+=("$line"); done < <(grep -E '^skip ' "$TMP/run.out" || true)

if [ "$PDF" -eq 1 ]; then
  printf '\n== 6 pdf\n'
  if command -v latexmk >/dev/null 2>&1; then
    # Build in a temp dir so the tracked paper/neuralsplice.pdf is never rewritten by a check.
    cp -r paper "$TMP/paper"
    ( cd "$TMP/paper" && latexmk -pdf -interaction=nonstopmode neuralsplice.tex >"$TMP/latex.log" 2>&1 )
    LATEX_RC=$?
    TEX_LOG="$TMP/paper/neuralsplice.log"
    OVERFULL=0
    [ -f "$TEX_LOG" ] && OVERFULL=$(grep -c 'Overfull \\hbox' "$TEX_LOG" || true)
    if [ $LATEX_RC -eq 0 ] && [ -f "$TEX_LOG" ] && ! grep -qE 'Undefined|undefined' "$TEX_LOG" && [ "$OVERFULL" -eq 0 ]; then
      echo "-- 6 pdf: ok (0 overfull boxes)"
    else
      echo "-- 6 pdf: FAILED (rc=$LATEX_RC, overfull=$OVERFULL; see below)"
      [ -f "$TEX_LOG" ] && grep -E '^!|Undefined|undefined|Overfull \\hbox' "$TEX_LOG" | head -10
      FAILED+=("6 pdf")
    fi
  else
    echo "-- 6 pdf: NOT RUN (latexmk not installed)"; SKIPPED+=("skip     pdf  latexmk not installed")
  fi
fi

# The tests rewrite paper/ablations.json from the pins; on a consistent tree that is a no-op. If it is not,
# the tree was inconsistent and this script must not leave it quietly changed.
if git rev-parse --git-dir >/dev/null 2>&1 \
   && ! git diff --quiet -- paper/ablations.json paper/receipts.tex paper/verified_receipts.json; then
  echo "-- the run changed tracked paper files (git diff paper/):"; git diff --stat -- paper | tail -3
  FAILED+=("tracked paper files changed")
fi

printf '\n== summary\n'
if [ ${#SKIPPED[@]} -gt 0 ]; then
  echo "NOT reproduced here (needs a machine this script cannot supply):"
  printf '  %s\n' "${SKIPPED[@]}"
  [ "$STRICT" -eq 1 ] && FAILED+=("skipped host legs (--strict)")
fi
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "FAILED: ${FAILED[*]}"; exit 1
fi
echo "all stages that can run here passed; the paper matches its pinned receipts."
