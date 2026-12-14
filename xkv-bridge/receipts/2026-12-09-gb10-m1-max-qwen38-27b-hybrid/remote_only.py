"""remote_only.py URL PREFILLS PROMPTS.npz KEY REPEAT N_GEN : remote runs only, for a prompt the decode Mac
cannot prefill itself. Same service_run as `xkv_disagg.py service-sweep`; warms each path on n1023 first,
rotates the path order per repeat, prints one JSON receipt with per-path medians and token agreement."""

import json
import runpy
import sys
from pathlib import Path

import numpy as np

disagg = runpy.run_path(str(Path(__file__).resolve().parents[2] / "tools" / "xkv_disagg.py"))
url, prefills_arg, prompts, key, repeat, n_gen = sys.argv[1:7]
prefills = disagg["_prefills"](prefills_arg)
run = disagg["service_run"](url, prefills)
kinds = tuple(prefills)
sets = np.load(prompts)
for kind in kinds:
    run(kind, sets["n1023"], 2)
tokens = sets[key]
runs = []
for rep in range(int(repeat)):
    s = rep % len(kinds)
    out = {kind: run(kind, tokens, int(n_gen)) for kind in kinds[s:] + kinds[:s]}
    runs.append({"n_tokens": len(tokens), "rep": rep, **out})
summary = {"n_tokens": len(tokens), "runs": len(runs)}
for kind in kinds:
    for name, f in (
        ("ttft_s", lambda t: t["ttft_s"]),
        ("ready_s", lambda t: t["ready_s"]),
        ("kv_s", lambda t: t["kv_s"]),
        ("stream_s", lambda t: t["kv_s"] - t["ttft_s"]),
    ):
        summary[f"{kind}_{name}"] = disagg["_median"](runs, kind, f)
first = kinds[0]
summary["paths_agree_runs"] = sum(all(r[k]["tokens"] == r[first]["tokens"] for k in kinds) for r in runs)
print(json.dumps({"repeat": int(repeat), "n_gen": int(n_gen), "runs": runs, "summary": summary}, indent=1))
