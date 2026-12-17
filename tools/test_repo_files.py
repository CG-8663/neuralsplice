"""tools/repo_files.py: git ls-files in a checkout, filesystem walk on tarballs."""
import shutil
import subprocess
from pathlib import Path

import pytest

from repo_files import tracked_files

GIT = shutil.which("git")


def _tree(root: Path) -> None:
    (root / "docs").mkdir(parents=True)
    (root / "docs" / "guide.md").write_text("# guide\n")
    (root / "src").mkdir()
    (root / "src" / "mod.py").write_text("x = 1\n")
    (root / "src" / "notes.txt").write_text("n\n")
    cache = root / "src" / "__pycache__"
    cache.mkdir()
    (cache / "mod.cpython-311.pyc").write_bytes(b"\x00")


def test_gitless_tree_lists_every_regular_file(tmp_path: Path):
    _tree(tmp_path)
    assert tracked_files(tmp_path) == [
        "docs/guide.md", "src/mod.py", "src/notes.txt"]
    assert tracked_files(tmp_path, "*.md") == ["docs/guide.md"]


@pytest.mark.skipif(GIT is None, reason="git not installed")
def test_tree_inside_a_foreign_repo_still_walks(tmp_path: Path):
    """`git ls-files` exits 0 with no output in an untracked subdirectory of
    an unrelated checkout; the toplevel check must catch that and walk."""
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    subprocess.run([GIT, "init", "-q"], cwd=foreign, check=True)
    (foreign / "tracked_at_root.txt").write_text("t\n")
    subprocess.run([GIT, "add", "tracked_at_root.txt"], cwd=foreign, check=True)

    inner = foreign / "bundle"
    _tree(inner)
    assert tracked_files(inner) == [
        "docs/guide.md", "src/mod.py", "src/notes.txt"]


@pytest.mark.skipif(GIT is None, reason="git not installed")
def test_real_checkout_uses_the_index(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run([GIT, "init", "-q"], cwd=repo, check=True)
    (repo / "a.txt").write_text("a\n")
    (repo / "b.txt").write_text("b\n")
    subprocess.run([GIT, "add", "a.txt"], cwd=repo, check=True)
    (repo / "untracked.txt").write_text("u\n")
    # Only the index entry counts as tracked; the untracked file must not leak in.
    assert tracked_files(repo) == ["a.txt"]


def test_this_repository_lists_itself():
    root = Path(__file__).resolve().parents[1]
    names = tracked_files(root)
    assert "tools/repo_files.py" in names
    assert "tools/test_repo_files.py" in names
