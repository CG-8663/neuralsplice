"""Paper ablation harness: hash-verify, host-rerun, and table emission.

The paper's repro story is one command: python3 scripts/run_ablations.py.
These tests pin that command's contract without needing a GPU host.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "scripts" / "run_ablations.py"
PINS = ROOT / "paper" / "verified_receipts.json"
ABL = ROOT / "paper" / "ablations.json"


def run_stage(*args):
    return subprocess.run(
        [sys.executable, str(HARNESS), *args],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )


def test_verify_stage_all_pins_ok():
    proc = run_stage("--stage", "verify")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert not any(l.startswith(("MISSING", "HASHDIFF")) for l in proc.stdout.splitlines())


def test_run_stage_green_and_engines_skip_by_design():
    proc = run_stage("--stage", "run")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    lines = proc.stdout.splitlines()
    # Every recompute suite ran and passed.
    for suite in ("test_heldout.py", "test_boundaries.py", "test_launch_hygiene.py"):
        assert any(l.startswith("ok") and suite in l for l in lines), lines
    # No live engine ran in this environment; each must say why, never silently.
    engine_lines = [l for l in lines if l.startswith("skip")]
    assert len(engine_lines) == 4
    assert all("receipted host" in l for l in engine_lines)
    # The generator must agree with the pins.
    assert any(l.startswith("ok") and "sync_paper_tables" in l for l in lines)


def test_table_stage_pins_harness_bytes(tmp_path):
    if ABL.exists():
        shutil.copy(ABL, tmp_path / "prev.json")
    proc = run_stage("--stage", "table")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    data = json.loads(ABL.read_text())
    import hashlib
    assert data["harness_sha256"] == hashlib.sha256(HARNESS.read_bytes()).hexdigest()
    assert data["pins_sha256"] == hashlib.sha256(PINS.read_bytes()).hexdigest()
    engines = {r["engine"] for r in data["rows"]}
    assert {"llama.cpp", "Strata", "PrismML", "MLX/oMLX", "host-recompute"} <= engines
    runs = {x["pin"]: x for row in data["rows"] for x in row.get("receipts", [])}
    assert {"ENGLLAMAGB10", "ENGPRISMGB10", "ENGNGM1MAX", "ENGNG5060"} <= runs.keys()
    assert runs["ENGSTRATA3090"]["speedup"] == 2.20
    assert runs["ENGSTRATA3090"]["parity"] == "48/48"


def test_verify_stage_detects_hashdiff(monkeypatch):
    """Teeth: a corrupted receipt must fail the verify stage, not pass silently."""
    import hashlib as hl
    pins = json.loads(PINS.read_text())
    first = min(pins)
    entry = pins[first]
    target = ROOT / entry["path"]
    orig = target.read_bytes()
    # Corrupt the file, run, restore.
    target.write_bytes(orig + b" ")
    try:
        proc = run_stage("--stage", "verify")
        assert proc.returncode == 1
        assert any(l.startswith("HASHDIFF") for l in proc.stdout.splitlines())
    finally:
        target.write_bytes(orig)
    assert hl.sha256(target.read_bytes()).hexdigest() == entry["sha256"]
