"""Tests for hccomposer.strata_sdk — `splice install strata`."""

import subprocess
from pathlib import Path

import pytest

from hccomposer import strata_sdk


def make_strata(tmp_path: Path) -> Path:
    """A minimal fake Strata checkout: engine/src/q4lite plus one file a
    test patch modifies."""
    strata = tmp_path / "strata"
    (strata / "engine/src/q4lite").mkdir(parents=True)
    (strata / "engine/src/q4lite/flag.txt").write_text("old\n")
    subprocess.run(["git", "init", "-q"], cwd=strata, check=True)
    subprocess.run(["git", "add", "-A"], cwd=strata, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t",
         "commit", "-qm", "init"], cwd=strata, check=True)
    return strata


def make_root(tmp_path: Path, patch_text: str) -> Path:
    """A fake checkout root carrying every patch path, each with the same
    diff: the first applies and the rest then re-detect as already applied."""
    root = tmp_path / "repo"
    (root / "layer-splice/native").mkdir(parents=True)
    (root / "composer").mkdir()
    (root / "receipts/2026-12-19-rtx3090-strata-e2e-managed").mkdir(parents=True)
    (root / strata_sdk.PATCHES[0][0]).write_text(patch_text)
    for rel, _ in strata_sdk.PATCHES[1:]:
        (root / rel).write_text(patch_text)
    return root


PATCH = """\
diff --git a/engine/src/q4lite/flag.txt b/engine/src/q4lite/flag.txt
index 3b18e51..5bd3b8c 100644
--- a/engine/src/q4lite/flag.txt
+++ b/engine/src/q4lite/flag.txt
@@ -1 +1 @@
-old
+new
"""


def test_patch_state_clean_applied_conflict(tmp_path):
    strata = make_strata(tmp_path)
    patch = tmp_path / "p.diff"
    patch.write_text(PATCH)
    assert strata_sdk.patch_state(strata, patch) == "clean"
    subprocess.run(["git", "apply", str(patch)], cwd=strata, check=True)
    assert strata_sdk.patch_state(strata, patch) == "applied"
    (strata / "engine/src/q4lite/flag.txt").write_text("changed\n")
    assert strata_sdk.patch_state(strata, patch) == "conflict"


def test_install_dry_run_reports_states(tmp_path):
    strata = make_strata(tmp_path)
    root = make_root(tmp_path, PATCH)
    plan, rc = strata_sdk.install(strata, root=root, dry_run=True)
    assert rc == 0 and plan["dry_run"] is True
    assert [p["state"] for p in plan["patches"]] == ["clean"] * len(strata_sdk.PATCHES)
    assert any("not the verified" in n for n in plan["notes"])   # unpinned HEAD
    assert (strata / "engine/src/q4lite/flag.txt").read_text() == "old\n"


def test_install_applies_and_builds(tmp_path):
    strata = make_strata(tmp_path)
    root = make_root(tmp_path, PATCH)
    ran = []
    plan, rc = strata_sdk.install(
        strata, root=root, cuda_arch_arg="86",
        run=lambda argv, cwd, t: ran.append(list(map(str, argv))))
    assert rc == 0
    assert (strata / "engine/src/q4lite/flag.txt").read_text() == "new\n"
    # the fake repo carries the same diff for every patch, so the first
    # applies and the rest re-detect as already applied
    assert plan["applied"] == [strata_sdk.PATCHES[0][0]]
    assert [p["state"] for p in plan["patches"]] == ["clean"] + ["applied"] * (len(strata_sdk.PATCHES) - 1)
    kinds = [a[0] for a in ran]
    assert kinds[:3] == ["cmake", "cmake", "make"]
    assert "ls-worker-strata-q4" in ran[2]


def test_install_is_idempotent(tmp_path):
    strata = make_strata(tmp_path)
    root = make_root(tmp_path, PATCH)
    strata_sdk.install(strata, root=root, no_build=True)
    plan, rc = strata_sdk.install(
        strata, root=root, run=lambda *a: None)
    assert rc == 0
    assert plan["applied"] == []          # every patch detected as applied
    assert [p["state"] for p in plan["patches"]] == ["applied"] * len(strata_sdk.PATCHES)


def test_install_conflict_refuses(tmp_path):
    strata = make_strata(tmp_path)
    root = make_root(tmp_path, PATCH)
    (strata / "engine/src/q4lite/flag.txt").write_text("changed\n")
    plan, rc = strata_sdk.install(strata, root=root, dry_run=False,
                                  run=lambda *a: pytest.fail("no build on conflict"))
    assert rc == 3
    assert plan["applied"] == []


def test_install_rejects_non_strata(tmp_path):
    not_strata = tmp_path / "elsewhere"
    not_strata.mkdir()
    plan, rc = strata_sdk.install(not_strata, root=tmp_path)
    assert rc == 2 and plan is None


def test_no_build_skips_commands(tmp_path):
    strata = make_strata(tmp_path)
    root = make_root(tmp_path, PATCH)
    plan, rc = strata_sdk.install(strata, root=root, no_build=True,
                                  run=lambda *a: pytest.fail("no build with --no-build"))
    assert rc == 0
    assert plan["applied"] == [strata_sdk.PATCHES[0][0]]


def test_cli_dry_run(tmp_path, capsys, monkeypatch):
    strata = make_strata(tmp_path)
    from hccomposer.cli import main
    monkeypatch.setattr(strata_sdk, "install",
                        lambda src, **kw: ({"strata": str(src), "dry_run": True}, 0))
    rc = main(["install", "strata", "--strata-src", str(strata), "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "strata" in out
