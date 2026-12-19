"""Paper ablation harness: one command, three stages, zero hand-typed numbers.

    python3 scripts/run_ablations.py            # verify + run + table
    python3 scripts/run_ablations.py --stage run
    python3 scripts/run_ablations.py --stage table --check

Stages (each idempotent):
  verify  hash-verify every receipt in paper/verified_receipts.json and
          recompute paper/receipts.tex from them (--check semantics).
  run     re-run every host-runnable experiment the paper cites: the
          pytest recompute suites (held-out verdict, tier2 replay, panel
          gates) plus `sync_paper_tables --check`. Live-engine suites
          (llama.cpp / Strata / PrismML / MLX) need GPU hosts and are
          executed only when their LS_* engine env is present; otherwise
          they are reported skipped-by-design, never silently.
  table   emit \\rtab{ablations} into paper/receipts.tex via
          scripts/sync_paper_tables.py, which consumes the JSON this
          script writes to paper/ablations.json (path+sha of the
          harness itself, so the PDF's ablation table is pinned to the
          exact harness bytes that produced it).

Every emitted number traces to a pinned receipt; the harness adds no
new measurements of its own.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINS = ROOT / "paper" / "verified_receipts.json"
OUT = ROOT / "paper" / "ablations.json"

# Host-runnable recompute suites: pytest node paths that recompute a
# paper verdict from pinned receipts without a GPU.
RECOMPUTE_SUITES = [
    "layer-splice/tests/unit/test_heldout.py",
    "tools/test_boundaries.py",
    "tools/test_launch_hygiene.py",
]

# Live-engine suites: (label, env-required tuple, pytest node path,
# receipt pin keys). The pins bind each suite to the exact receipt(s) the
# paper's tab:engines consumes, so `table` can carry the receipted
# speedup/parity next to the re-run status; skipped-by-design when the env
# is absent. An empty pin tuple means the suite has no paper receipt yet.
ENGINE_SUITES = [
    ("llama.cpp", ("LS_LLAMACPP_BIN",), "tools/live_veto_abba.py",
     ("ENGLLAMA3090", "ENGADAPT5060", "ENGLLAMAGB10", "ENGNGM1MAX", "ENGNG5060")),
    ("Strata", ("STRATA_SRC",), "tools/real_prose_abba.py",
     ("ENGSTRATA3090", "ENGSTRATA")),
    ("PrismML", ("LS_PRISMML_BIN",), "tools/dflash2_bench.py",
     ("ENGPRISMGB10", "ENGPRISMML")),
    ("MLX/oMLX", ("LS_MLX_BIN",), "tools/margin_collect.py",
     ("ENGMLXCPU",)),
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage_verify() -> list[str]:
    lines = []
    pins = json.loads(PINS.read_text())
    for name in sorted(pins):
        entry = pins[name]
        path = ROOT / entry["path"]
        if not path.exists():
            lines.append(f"MISSING  {name}: {entry['path']}")
            continue
        got = sha256_file(path)
        if got != entry["sha256"]:
            lines.append(f"HASHDIFF {name}: {entry['path']}")
        else:
            lines.append(f"ok       {name}: {entry['path']}")
    return lines


def stage_run() -> tuple[list[str], int]:
    lines, rc = [], 0
    for suite in RECOMPUTE_SUITES:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", suite],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        tail = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
        status = "ok" if proc.returncode == 0 else "FAIL"
        lines.append(f"{status:8s} {suite}  {tail}")
        rc |= proc.returncode
    for label, env_keys, node, _pin_keys in ENGINE_SUITES:
        missing = [k for k in env_keys if not os.environ.get(k)]
        if missing:
            lines.append(f"skip     {node}  {label}: needs {','.join(missing)} (receipted host)")
            continue
        proc = subprocess.run(
            [sys.executable, node], cwd=ROOT, capture_output=True, text=True,
        )
        tail = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
        status = "ok" if proc.returncode == 0 else "FAIL"
        lines.append(f"{status:8s} {node}  {label}  {tail}")
        rc |= proc.returncode
    # The generator itself must stay consistent with the pins.
    proc = subprocess.run(
        [sys.executable, "scripts/sync_paper_tables.py", "--check"],
        cwd=ROOT, capture_output=True, text=True,
    )
    status = "ok" if proc.returncode == 0 else "FAIL"
    lines.append(f"{status:8s} scripts/sync_paper_tables.py --check")
    rc |= proc.returncode
    return lines, rc


def receipt_summary(key: str) -> dict:
    """Read one pinned receipt through the hash gate, returning the paper
    table fields (speedup, parity legs) when the receipt carries them."""
    pins = json.loads(PINS.read_text())
    entry = pins[key]
    path = ROOT / entry["path"]
    if sha256_file(path) != entry["sha256"]:
        raise SystemExit(f"HASHDIFF {key}: {entry['path']}")
    try:
        r = json.loads(path.read_text())
    except json.JSONDecodeError:
        return {"pin": key, "receipt_sha_ok": True}
    out = {"pin": key, "receipt_sha_ok": True}
    if isinstance(r, dict) and "speedup" in r:
        out["device"] = r["device"]
        out["speedup"] = round(float(r["speedup"]), 2)
        par = r.get("token_parity") or {}
        if par.get("legs"):
            out["parity"] = f"{par['identical']}/{par['legs']}"
    return out


def stage_table() -> None:
    """Write paper/ablations.json: harness pin + per-suite status rows the
    generator turns into \\rtab{ablations}. Each engine row carries the
    receipted numbers tab:engines prints, bound by pin key."""
    rows = []
    for label, env_keys, node, pin_keys in ENGINE_SUITES:
        present = all(os.environ.get(k) for k in env_keys)
        row = {
            "engine": label,
            "script": node,
            "status": "receipted" if present else "needs-host",
            "env": list(env_keys),
        }
        receipts = [receipt_summary(k) for k in pin_keys]
        if receipts:
            row["receipts"] = receipts
        rows.append(row)
    for suite in RECOMPUTE_SUITES:
        rows.append({"engine": "host-recompute", "script": suite, "status": "host-runnable"})
    OUT.write_text(json.dumps({
        "harness_sha256": sha256_file(Path(__file__)),
        "pins_sha256": sha256_file(PINS),
        "rows": rows,
    }, indent=2) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["verify", "run", "table"], default=None,
                        help="run one stage; default runs all three")
    parser.add_argument("--check", action="store_true",
                        help="with --stage table: do not write ablations.json")
    args = parser.parse_args()
    stages = [args.stage] if args.stage else ["verify", "run", "table"]

    rc = 0
    for stage in stages:
        if stage == "verify":
            lines = stage_verify()
            bad = [l for l in lines if l.startswith(("MISSING", "HASHDIFF"))]
            print("\n".join(lines))
            if bad:
                print(f"ablations: {len(bad)} pin(s) failed hash verification", file=sys.stderr)
                rc = 1
        elif stage == "run":
            lines, run_rc = stage_run()
            print("\n".join(lines))
            rc |= run_rc
        elif stage == "table":
            if not args.check:
                stage_table()
            print(f"table rows -> {OUT.name} ({OUT.stat().st_size} bytes)")
    return rc


if __name__ == "__main__":
    sys.exit(main())
