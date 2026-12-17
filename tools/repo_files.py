"""Tracked-file listing that works in a git checkout and a release tarball.

`git ls-files` is the source of truth in a checkout (it honours the index).
A GitHub ZIP/tarball has no .git — scripts/reproduce_paper.sh must pass
there too — so every regular file under the root counts as tracked, minus
VCS internals and interpreter caches.
"""

import fnmatch
import subprocess
from pathlib import Path

_SKIP_PARTS = {".git", ".hg", ".svn", "__pycache__"}


def tracked_files(root: Path, pattern: str | None = None) -> list[str]:
    """Repo-relative posix paths of tracked files, sorted."""
    args = ["git", "ls-files", "-z"]
    if pattern:
        args.append(pattern)
    try:
        out = subprocess.check_output(args, cwd=root, stderr=subprocess.DEVNULL)
        return sorted(p for p in out.decode().split("\0") if p)
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    files = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if _SKIP_PARTS.intersection(rel.parts):
            continue
        posix = rel.as_posix()
        if pattern and not fnmatch.fnmatch(posix, pattern):
            continue
        files.append(posix)
    return sorted(files)
