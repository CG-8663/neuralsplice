"""splice verify-pr harness: pass and fail paths, no mocking.

The pass path runs the real boundary check, the real seam unit tests, and
the real smoke-engine parity + ABBA runs (deterministic, no GPU). The fail
paths use real diffs: one that leaves the seam, and one whose pytest stage
fails on a generated failing test.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("SVPR_CHILD") == "1",
    reason="harness unit stage must not recurse into its own test file")

HERE = Path(__file__).resolve().parent
SRC = HERE.parent.parent            # layer-splice/
REPO = SRC.parent                   # repo root
TOOL = REPO / "tools/splice_verify_pr.py"

GOOD_ENGINE_DIFF = """\
--- a/layer-splice/layersplice/engines/myengine_backend.py
+++ b/layer-splice/layersplice/engines/myengine_backend.py
@@ -0,0 +1,3 @@
+\"\"\"myengine backend speaks the frozen lsp1 worker contract.\"\"\\"+
+def build_stage(cfg, lo, hi, parts):
+    raise NotImplementedError
"""


def _run(*args):
    child_env_guard = dict(os.environ, SVPR_CHILD="1", OPENBLAS_NUM_THREADS="1",
                           OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    return subprocess.run([sys.executable, str(TOOL), *args],
                          cwd=REPO, env=child_env_guard, capture_output=True, text=True,
                          timeout=2400)


def test_pass_path_engine_seam(tmp_path):
    import shutil
    repo = tmp_path / "checkout"
    root = repo / "layer-splice"
    shutil.copytree(SRC / "layersplice", root / "layersplice", ignore=shutil.ignore_patterns("__pycache__"))
    (root / "tools").mkdir()
    shutil.copy(SRC / "tools/model_verify_matrix.py", root / "tools")
    engines = root / "layersplice/engines"
    (engines / "myengine.engine.json").write_text('{"worker":"myengine_backend.py"}')
    marker = tmp_path / "called"
    (engines / "myengine_backend.py").write_text(
        "from layersplice.ls_worker_gpu import main\nimport sys\n"
        f"with open({str(marker)!r}, 'a') as f: print(sys.argv[sys.argv.index('--layers')+1], file=f)\n"
        "sys.argv.extend(['--engine', 'smoke'])\nmain()\n")
    (root / "tests/unit").mkdir(parents=True)
    (root / "tests/unit/test_load.py").write_text(
        "def test_load():\n    from layersplice import adapters\n    assert 'myengine' in adapters.SPECS\n")
    (root / "native").mkdir()
    shutil.copy(SRC / "native/liblsp1.so", root / "native")
    cfg = tmp_path / "model.json"
    cfg.write_text('{"n_layer":4,"n_embd":8,"n_vocab":16,"seed":7}')
    diff = tmp_path / "good.diff"
    diff.write_text(GOOD_ENGINE_DIFF)
    receipt = tmp_path / "verify.json"
    args = ["--diff", str(diff), "--seam", "engine", "--repo-root", str(repo), "--receipt", str(receipt)]
    p = _run(*args, "--engine", "myengine", "--model", str(cfg), "--layers", "4", "--prompt-ids", "3,5,7")
    assert p.returncode == 0, p.stdout + p.stderr
    rec = __import__("json").loads(receipt.read_text())
    assert rec["ok"] is True
    assert all(s["ok"] for s in rec["stages"].values())
    assert set(rec["stages"]) == {"boundary", "unit", "parity", "abba"}
    for stage in ("parity", "abba"):
        assert rec["stages"][stage]["scope"] == "myengine"
    assert set(marker.read_text().splitlines()) == {"0:2", "2:4", "0:4"}
    assert _run(*args).returncode == 4
    assert rec["stages"]["abba"]["orders"] == [["split", "floor"], ["floor", "split"]]


@pytest.mark.parametrize("seam,path", [
    ("kv", "xkv-bridge/xkv/wire.py"),
    ("kv", "xkv-bridge/xkv/transport.py"),
    ("kv", "xkv-bridge/xkv/node.py"),
    ("steering", "layer-splice/native/splice-core/src/door.zig"),
    ("steering", "layer-splice/native/splice-core/src/driver.zig"),
    ("steering", "layer-splice/native/splice-core/src/component_router.zig"),
    ("engine", "layer-splice/layersplice/engines/../planner.py"),
])
def test_reject_core(tmp_path, seam, path):
    diff = tmp_path / "core.diff"
    diff.write_text(f"--- a/{path}\n+++ b/{path}\n")
    p = _run("--diff", str(diff), "--seam", seam, "--repo-root", str(tmp_path))
    assert p.returncode == 2 and path in p.stderr


def test_fail_boundary_file_outside_seam(tmp_path):
    diff = tmp_path / "bad.diff"
    diff.write_text(GOOD_ENGINE_DIFF + """\
--- a/composer/src/hccomposer/router.py
+++ b/composer/src/hccomposer/router.py
@@ -1,2 +0,0 @@
-import os
-import sys
""")
    p = _run("--diff", str(diff), "--seam", "engine",
             "--repo-root", str(REPO))
    assert p.returncode == 2
    assert "outside the engine seam" in p.stderr
    assert "composer/src/hccomposer/router.py" in p.stderr


def test_fail_unit_stage(tmp_path):
    """A real failing pytest inside the seam: the harness must fail the unit
    stage (exit 3), not swallow it."""
    broken = tmp_path / "layer-splice/tests/unit/test_svpr_deliberate_fail.py"
    broken.parent.mkdir(parents=True)
    broken.write_text("def test_svpr_deliberate():\n    assert False\n")
    diff = tmp_path / "diff.diff"
    diff.write_text(GOOD_ENGINE_DIFF)
    p = _run("--diff", str(diff), "--seam", "engine", "--repo-root", str(tmp_path))
    assert p.returncode == 3, p.stdout + p.stderr
    assert "unit tests failed" in p.stderr


def test_fail_empty_diff(tmp_path):
    diff = tmp_path / "svpr-empty.diff"
    diff.write_text("")
    p = _run("--diff", str(diff), "--seam", "engine", "--repo-root", str(REPO))
    assert p.returncode == 2
    assert "touches no files" in p.stderr


def test_unknown_seam_rejected():
    p = _run("--diff", "/dev/null", "--seam", "nope", "--repo-root", str(REPO))
    assert p.returncode == 2
    assert "invalid choice" in (p.stderr + p.stdout)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))


def test_extending_md_engine_template_imports_standalone(tmp_path):
    """The EXTENDING.md engine template must import standalone inside the
    same layout from an unrelated working directory."""
    import re as _re
    md = (REPO / "docs/EXTENDING.md").read_text()
    m = _re.search(r"```python\n(.*?)```", md, _re.DOTALL)
    assert m, "no python template in EXTENDING.md"
    import shutil
    root = tmp_path / "checkout"
    pkg = root / "layersplice"
    shutil.copytree(SRC / "layersplice", pkg, ignore=shutil.ignore_patterns("__pycache__"))
    probe = pkg / "engines" / "svpr_probe_backend.py"
    probe.write_text(m.group(1))
    script = (
        "import sys\n"
        f"sys.path.insert(0, {str(probe.parent)!r})\n"
        "import svpr_probe_backend as b\n"
        "import layersplice.lsp1py\n"
        "assert b.lp is layersplice.lsp1py\n"
        f"assert b.lp.__file__ == {str(pkg / 'lsp1py.py')!r}\n")
    subprocess.run([sys.executable, "-I", "-c", script], cwd=tmp_path, check=True, timeout=120)
