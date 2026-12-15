#!/usr/bin/env python3
"""splice verify-pr — contributor verification harness for the four seams.

Validates one PR against NeuralSplice's isolated-package boundaries, then runs the
seam's tests. Engine verification requires the changed worker and a supplied
model. Split vs uncut checks token equivalence, never a performance win.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)

SEAMS = {
    "engine": {
        "prefixes": ["layer-splice/layersplice/engines/",
                     "layer-splice/native/backends/", "layer-splice/tests/unit/"],
        "unit": ["layer-splice/tests/unit"],
        "parity": "python",
    },
    "kv": {
        "prefixes": ["xkv-bridge/xkv/", "xkv-bridge/tests/"],
        "unit": ["xkv-bridge/tests/unit"],
        "parity": "python",
    },
    "steering": {
        "prefixes": ["layer-splice/native/splice-core/src/rules.zig"],
        "unit": ["zig"],
        "parity": "python",
    },
    "tier2": {
        "prefixes": ["layer-splice/tier2-ane/",
                     "layer-splice/native/splice-core/src/tier2_",
                     "layer-splice/tests/unit/test_tier2_ane.py"],
        "unit": ["layer-splice/tests/unit/test_tier2_ane.py"],
        "parity": "python",
    },
}

CORE = {
    *(f"layer-splice/layersplice/{name}.py" for name in
      ("adapters", "auto_router", "planner", "mailbox", "splice_cli")),
    *(f"xkv-bridge/xkv/{name}.py" for name in ("wire", "transport", "node")),
    *(f"layer-splice/native/splice-core/src/{name}.zig" for name in
      ("driver", "door", "component_router")),
}

SMOKE_CFG = {"n_layer": 4, "n_embd": 8, "n_vocab": 16, "seed": 7}


def changed_paths(diff_text):
    """File paths a unified diff touches (new + old names, /dev/null-safe)."""
    paths = set(re.findall(r"^(?:rename|copy) (?:from|to) (.+)$", diff_text, re.MULTILINE))
    for old, new in re.findall(r"^diff --git a/(.+) b/(.+)$", diff_text, re.MULTILINE):
        paths.update((old, new))
    for m in re.finditer(r"^\+\+\+ b/(\S+)|^--- a/(\S+)", diff_text, re.MULTILINE):
        p = m.group(1) or m.group(2)
        if p and p != "/dev/null":
            paths.add(p)
    return sorted(paths)


def stage_boundary(paths, seam):
    allowed = SEAMS[seam]["prefixes"]
    outside = [p for p in paths
               if p in CORE or str(Path(p)) != p or ".." in Path(p).parts
               or not any(p.startswith(a) if a.endswith(("/", "_")) else p == a for a in allowed)]
    inside = [p for p in paths if p not in outside]
    return {"ok": not outside, "files": paths, "in_seam": inside,
            "outside": outside,
            "error": f"{len(outside)} file(s) outside the {seam} seam: "
                     f"{outside[:5]}" if outside else ""}


def stage_unit(seam, repo, pytest_args):
    """Run the seam's unit tests. Steering runs zig build test; the rest
    run pytest on the seam's unit dirs."""
    unit = SEAMS[seam]["unit"]
    if unit == ["zig"]:
        zig = shutil_which("zig")
        if not zig:
            return {"ok": False, "cmd": "zig build test",
                    "error": "zig not on PATH; install 0.17.1 to verify "
                             "the steering seam"}
        cmd = [zig, "build", "test"]
        cwd = Path(repo) / "layer-splice/native/splice-core"
        rule = subprocess.run([zig, "test", "src/rules.zig", "--test-filter", "depth rule"], cwd=cwd,
                              capture_output=True, text=True, timeout=300)
        if rule.returncode or not re.search(r"All [1-9]\d* tests passed", rule.stderr):
            return {"ok": False, "error": "depth rule tests missing or failed", "tail": rule.stderr[-400:]}
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                           check=False, timeout=1200)
        return {"ok": p.returncode == 0, "cmd": " ".join(cmd),
                "tail": (p.stdout + p.stderr)[-400:],
                "error": "" if p.returncode == 0 else "zig build test failed"}
    cmd = [sys.executable, "-m", "pytest", *unit, "-q",
           "-p", "no:cacheprovider",
           "--ignore=" + str(Path(repo) / "layer-splice/tests/unit/test_splice_verify_pr.py")]
    if pytest_args:
        cmd += pytest_args.split()
    lane = Path(repo) / unit[0].split("/")[0]
    p = subprocess.run(cmd, cwd=repo, capture_output=True, text=True,
                       env=dict(os.environ, PYTHONPATH=str(lane)), check=False, timeout=1800)
    tail = (p.stdout + p.stderr)[-400:]
    if p.returncode:
        return {"ok": False, "cmd": " ".join(cmd), "tail": tail,
                "error": "unit tests failed"}
    if not os.environ.get("SVPR_CHILD"):
        # the gate validates itself: the harness is --ignore'd above (its
        # children re-enter verify-pr), so run it exactly once here; children
        # carry SVPR_CHILD and skip this block, ending the recursion. The
        # existence check stays inside too: child verifiers (and the
        # harness's own minimal-copy fixtures) need no harness file.
        harness = Path(repo) / "layer-splice/tests/unit/test_splice_verify_pr.py"
        if not harness.is_file():
            return {"ok": False, "cmd": " ".join(cmd), "tail": tail,
                    "error": "verifier harness missing: the gate must be "
                             "able to validate itself"}
        hp = subprocess.run(
            [sys.executable, "-m", "pytest", str(harness), "-q",
             "-p", "no:cacheprovider"],
            cwd=repo, capture_output=True, text=True,
            env=dict(os.environ, PYTHONPATH=str(lane)), check=False,
            timeout=2400)
        tail += "\n--harness--\n" + (hp.stdout + hp.stderr)[-400:]
        if hp.returncode:
            return {"ok": False, "cmd": f"{' '.join(cmd)} + harness",
                    "tail": tail, "error": "verifier self-test failed"}
    return {"ok": True, "cmd": " ".join(cmd), "tail": tail, "error": ""}


def engine_entry(args, paths, repo):
    name = args.engine
    if not (name and re.fullmatch(r"[a-z][a-z0-9-]*", name) and args.layers >= 2
            and args.model and Path(args.model).exists() and args.steps > 0
            and re.fullmatch(r"[0-9]+(,[0-9]+)*", args.prompt_ids)):
        raise ValueError("engine verification needs --engine, --model, --layers and --prompt-ids")
    engines = "layer-splice/layersplice/engines/"
    manifest = engines + name + ".engine.json"
    allowed = {manifest}
    if Path(repo, manifest).is_file():
        spec = json.loads(Path(repo, manifest).read_text())
        if "worker" in spec:
            allowed.add(engines + spec["worker"])
        elif "bin" in spec:
            target = "ls-worker-" + name
            if spec["bin"] != target:
                raise ValueError(f"native verification requires {target}")
            native = Path(repo, "layer-splice/native")
            sources = {"nanoattention": ["ls_nano.zig"], "splash": ["ls_splash.cpp", "splash_module.hpp"]}
            allowed.update("layer-splice/native/backends/" + f for f in sources.get(name, [f"ls_{name}.c"]))
    elif name in {"smoke", "emmy", "sglang", "vllm"}:
        allowed = {engines + ("smoke.py" if name == "smoke" else name + "_backend.py")}
    else:
        raise ValueError(f"no engine manifest for {name}")
    changed = {p for p in paths if not p.startswith("layer-splice/tests/")}
    if not changed or not changed <= allowed:
        raise ValueError("changed engine files do not match the selected worker or require rebuilding")
    for suffix in ("_BIN", "_WORKER"):
        if os.getenv("LS_" + name.upper().replace("-", "_") + suffix):
            raise ValueError("unset worker overrides to verify this checkout")
    if Path(repo, manifest).is_file() and "bin" in spec:
        if subprocess.run(["make", "-B", target], cwd=native, timeout=600).returncode:
            raise ValueError(f"failed to rebuild {target}")
    return {"engine": name, "model": str(Path(args.model).resolve()), "layers": args.layers,
            "ids": args.prompt_ids, "steps": args.steps, "family": name}


def run_matrix(repo, receipt_path, entry, timeout=300):
    matrix = Path(receipt_path).with_name("matrix.json")
    matrix.write_text(json.dumps([entry]))
    cmd = [sys.executable, "layer-splice/tools/model_verify_matrix.py",
           "--matrix", str(matrix), "--receipt", str(receipt_path)]
    p = subprocess.run(cmd, cwd=repo, capture_output=True, text=True,
                       check=False, timeout=timeout)
    return p.returncode == 0 and Path(receipt_path).is_file(), cmd, \
        (p.stdout + p.stderr)[-300:]


def stage_parity(repo, workdir, entry):
    ok, cmd, tail = run_matrix(repo, Path(workdir) / "parity.json", entry)
    rec = {}
    if Path(workdir, "parity.json").is_file():
        rec = json.loads(Path(workdir, "parity.json").read_text())
    rows = rec.get("rows") or rec.get("families") or []
    parity = bool(rows) and all(r.get("parity") for r in rows
                                if not r.get("skipped"))
    ran = any(not r.get("skipped") for r in rows) if rows else False
    return {"ok": ok and parity and ran, "scope": entry["engine"], "cmd": " ".join(cmd), "tail": tail,
            "parity": parity, "ran": ran,
            "error": "" if (ok and parity and ran)
            else "parity stage failed (no row ran, a row mismatched, or "
                 "the matrix exited non-zero)"}


def stage_abba(repo, workdir, entry):
    """Check worker token repeatability under order reversal, not performance."""
    sys.path.insert(0, str(Path(repo) / "layer-splice/tools"))
    try:
        import model_verify_matrix as mvm
    except ImportError as e:
        return {"ok": False, "error": f"cannot import the matrix driver: {e}",
                "cmd": "", "tail": ""}
    prompts = [int(x) for x in entry["ids"].split(",")]
    cut = entry["layers"] // 2
    runs = []
    for order in (("split", "floor"), ("floor", "split")):
        toks = {}
        for arm in order:
            try:
                t, _ms = mvm._decode(entry, prompts, entry["steps"],
                                     cut if arm == "split" else None,
                                     str(workdir), 120)
            except Exception as e:
                return {"ok": False, "cmd": f"mvm._decode order={order} "
                        f"arm={arm}", "tail": str(e)[-200:],
                        "error": f"ABBA run failed: {e}"}
            toks[arm] = t
        runs.append(toks)
    identical = (runs[0]["split"] == runs[1]["split"]
                 == runs[0]["floor"] == runs[1]["floor"]
                 and len(runs[0]["split"]) == entry["steps"])
    return {"ok": identical, "scope": entry["engine"], "identical": identical,
            "orders": [list(r.keys()) for r in runs],
            "cmd": "model_verify_matrix._decode split/floor x A/B/B/A",
            "tail": f"tokens={runs[0]['split']}",
            "error": "" if identical
            else "ABBA stage failed (a run failed or tokens differ)"}


def shutil_which(name):
    from shutil import which
    return which(name)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="splice verify-pr",
                                 description=__doc__)
    ap.add_argument("--diff", required=True,
                    help="unified diff file, or '-' for stdin")
    ap.add_argument("--seam", required=True, choices=sorted(SEAMS))
    ap.add_argument("--repo-root", default=SRC)
    ap.add_argument("--receipt", default="")
    ap.add_argument("--pytest-args", default="",
                    help="extra args passed to the unit pytest stage")
    ap.add_argument("--engine")
    ap.add_argument("--model")
    ap.add_argument("--layers", type=int, default=0)
    ap.add_argument("--prompt-ids", default="")
    ap.add_argument("--steps", type=int, default=4)
    a = ap.parse_args(argv)

    text = sys.stdin.read() if a.diff == "-" else Path(a.diff).read_text()
    repo = str(Path(a.repo_root).resolve())
    receipt = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "seam": a.seam, "stages": {}}

    paths = changed_paths(text)
    if not paths:
        print("splice verify-pr: the diff touches no files", file=sys.stderr)
        return 2
    b = stage_boundary(paths, a.seam)
    receipt["stages"]["boundary"] = b
    print(f"boundary: {'OK' if b['ok'] else 'FAIL'} "
          f"({len(b['in_seam'])} in-seam files)")
    if not b["ok"]:
        print(b["error"], file=sys.stderr)
        _emit(receipt, a.receipt)
        return 2

    u = stage_unit(a.seam, repo, a.pytest_args)
    receipt["stages"]["unit"] = u
    print(f"unit: {'OK' if u['ok'] else 'FAIL'}")
    if not u["ok"]:
        print(u["error"], u.get("tail", ""), file=sys.stderr, sep="\n")
        _emit(receipt, a.receipt)
        return 3

    with tempfile.TemporaryDirectory(prefix="splice-verify-") as work:
        if a.seam == "engine":
            try:
                entry = engine_entry(a, paths, repo)
            except (ValueError, OSError) as e:
                receipt["stages"]["parity"] = {"ok": False, "error": str(e)}
                _emit(receipt, a.receipt)
                print(e, file=sys.stderr)
                return 4
        else:
            cfg = Path(work) / "cfg.json"
            cfg.write_text(json.dumps(SMOKE_CFG))
            entry = {"engine": "smoke", "model": str(cfg), "layers": 4,
                     "ids": "3,5,7", "steps": 4, "family": "smoke"}
        for code, name, stage in ((4, "parity", stage_parity), (5, "abba", stage_abba)):
            result = stage(repo, work, entry)
            receipt["stages"][name] = result
            print(f"{name} ({entry['engine']}): {'OK' if result['ok'] else 'FAIL'}")
            if not result["ok"]:
                print(result["error"], result.get("tail", ""), file=sys.stderr, sep="\n")
                _emit(receipt, a.receipt)
                return code

    receipt["ok"] = True
    print("splice verify-pr: unit and token checks passed; no performance verdict")
    _emit(receipt, a.receipt)
    return 0


def _emit(receipt, out):
    if out:
        Path(out).write_text(json.dumps(receipt, indent=1) + "\n")


if __name__ == "__main__":
    sys.exit(main())
