#!/usr/bin/env bash
# macOS Metal parity ladder for the mlx family (ENGINE-MATRIX rows 2-4).
# Runs the conformance rungs on one host per engine venv:
#   full-model reference (g13c arm) -> 2-stage split -> component split,
#   same-backend reference throughout, --send-logits for near-tie margins.
#
# Run with exclusive access to the accelerator.
#
# Usage:
#   bash tools/mac-engine-parity.sh <engine-name> <venv-python> [model]
# Example:
#   bash tools/mac-engine-parity.sh mlx-lm .venv/bin/python
set -euo pipefail

engine=${1:?engine name (mlx-lm|omlx|mlx-serve)}
py=${2:?path to the engine venv python}
model=${3:-$HOME/models/Qwen3-4B-4bit}
ls=${LS_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
session="$engine-$$"
out="$ls/receipts/${session}-parity.json"
ids=/tmp/ls-prompt-ids.json

"$py" - <<'EOF'
import mlx.core, mlx_lm, numpy
print("engine venv:", "mlx", mlx.core.__version__,
      "mlx-lm", mlx_lm.__version__, "numpy", numpy.__version__)
EOF

IDS="$ids" python3 - <<'EOF'
import json, os
json.dump([i % 3000 + 10 for i in range(64)], open(os.environ["IDS"], "w"))
EOF

mkdir -p "$ls/receipts"
cd "$ls"
PYTHONPATH="$ls" LS_ENGINE="$engine" "$py" layersplice/ls_bench.py \
  --model "$model" \
  --arms g13c,split,compsplit_same \
  --prompt-ids-file "$ids" \
  --prompt-tokens 512 --n-tokens 32 \
  --send-logits \
  --session "$session" \
  --out "$out"

OUT="$out" "$py" - <<'EOF'
import json, os
r = json.load(open(os.environ["OUT"]))
for arm, a in r["arms"].items():
    pd = a.get("parity_detail") or {}
    print(arm, a["decode_tok_s"], "tok/s",
          "parity_vs_g13c=", a.get("parity_vs_g13c"),
          "verdict=", pd.get("verdict"))
EOF
