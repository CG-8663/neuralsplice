#!/usr/bin/env python3
"""One line per ls_bench report: speed, spec counters, token identity to the first report."""
import json
import sys

ref = None
for path in sys.argv[1:]:
    for arm, r in json.load(open(path))["arms"].items():
        toks = r.get("tokens")
        ref = ref or toks
        same = None if toks is None or ref is None else toks == ref
        print(arm, {k: r.get(k) for k in ("decode_tok_s", "decode_s", "prefill_s", "spec", "parity", "error") if k in r},
              "n_tokens", len(toks or []), "identical_to_first", same)
