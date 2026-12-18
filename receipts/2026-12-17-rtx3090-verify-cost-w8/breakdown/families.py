import collections
import json
import re
import sys
from pathlib import Path

# usage: families.py DIR   (DIR holds exact/ and stock/ with kprof-A-w1.json and kprof-B-w8.json)

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import kprof_report as kr

BATCHES = 28  # 4 warm + 24 timed batches of one width; one 255-token prefill batch is also in the totals


def fam(name):
    for pat, build in kr.RULES:
        m = re.search(pat, name)
        if m:
            return build(m)
    return "other"


def load(path):
    d = json.loads(Path(path).read_text())
    t, n = collections.Counter(), collections.Counter()
    for k in d["kernels"]:
        f = fam(k["name"])
        t[f] += k["ns"]
        n[f] += k["n"]
    return t, n, d["total_kernel_ns"], d["total_kernels"]


base = Path(sys.argv[1])
runs = {"exact W=1": base / "exact/kprof-A-w1.json", "exact W=8": base / "exact/kprof-B-w8.json",
        "stock W=8": base / "stock/kprof-B-w8.json", "stock W=1": base / "stock/kprof-A-w1.json"}
data = {k: load(v) for k, v in runs.items()}
for k, (t, n, tot, cnt) in data.items():
    print(f"{k}: {tot/1e6/BATCHES:.2f} ms/batch of kernel time incl. prefill share, {cnt/BATCHES:.0f} kernels/batch")
fams = set()
for t, n, *_ in data.values():
    fams |= set(t)
rows = []
for f in fams:
    e8, s8, e1 = (data["exact W=8"][0][f], data["stock W=8"][0][f], data["exact W=1"][0][f])
    rows.append((e8 - s8, f, e1, e8, s8))
print("\nfamily                               exact W=1   exact W=8   stock W=8   exact-stock   (ms per batch; launches per batch exact W=8 / stock W=8)")
for diff, f, e1, e8, s8 in sorted(rows, reverse=True)[:14] + [r for r in sorted(rows)[:6] if r[0] < 0]:
    ne, ns = data["exact W=8"][1][f], data["stock W=8"][1][f]
    print(f"{f:36s} {e1/1e6/BATCHES:9.2f} {e8/1e6/BATCHES:11.2f} {s8/1e6/BATCHES:11.2f} {diff/1e6/BATCHES:12.2f}   {ne/BATCHES:7.0f} / {ns/BATCHES:.0f}")
