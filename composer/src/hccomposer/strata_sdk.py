# SPDX-License-Identifier: Apache-2.0
"""`splice install strata`: Strata SDK patch + worker-build automation.

The managed-decode Strata path used to be three manual `git apply` steps and
four manual build commands from docs/standing-service.md. This module does
them: it detects whether each required patch is already applied (`git apply
--check -R`), applies the ones that apply cleanly, refuses on a patch that
matches neither state (dirty tree or moved upstream), then runs the CMake
q4lite build, the ls-worker-strata-q4 make and the splice-core zig build.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

# A clean Strata checkout at this revision is what the managed path is
# verified against (docs/standing-service.md, the 3090 e2e receipt).
STRATA_PINNED = "5a08db6123e230a898198923ce5bdb55b9fc3b84"

# (repo-relative patch path, label) — applied in this order, as documented.
PATCHES = (
    ("receipts/2026-12-19-rtx3090-strata-e2e-managed/strata-rtx3090-e2e-defaults.diff",
     "e2e kernel-selection defaults"),
    ("layer-splice/native/strata-q4-prefix.patch", "q4 prefix interface"),
    ("layer-splice/native/strata-q4-prefill.patch", "q4 cold prefill"),
    ("layer-splice/native/strata-q4-parity.patch", "q4 greedy parity"),
    ("layer-splice/native/strata-q4-sm86-win-exact.patch", "q4 SM86 exact-window speed"),
)

CMAKE_TARGETS = ("q4lite_gpu", "q4lite_core", "strata_zstd_dec")
BUILD_TIMEOUT_S = 3600.0


def repo_root(start: Path | None = None) -> Path | None:
    """The NeuralSplice checkout root (holds the patch files), or None when
    this is an installed package with no checkout beside it."""
    here = (start or Path(__file__)).resolve()
    for parent in (here, *here.parents):
        if (parent / "layer-splice/native").is_dir() and (parent / "composer").is_dir():
            return parent
    return None


def _git(strata: Path, *args: str, check: bool = False) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        ["git", "-C", str(strata), *args],
        capture_output=True, text=True, timeout=120,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"git -C {strata} {' '.join(args)} exited {proc.returncode}: "
            f"{(proc.stderr or proc.stdout).strip()[:400]}"
        )
    return proc


def patch_state(strata: Path, patch: Path) -> str:
    """'applied', 'clean' (applies), or 'conflict'. Detection only."""
    if _git(strata, "apply", "--check", str(patch)).returncode == 0:
        return "clean"
    if _git(strata, "apply", "--check", "-R", str(patch)).returncode == 0:
        return "applied"
    return "conflict"


def cuda_arch(strata: Path) -> str:
    """The worker build's Q4LITE_CUDA_ARCH: the first GPU's compute
    capability without the dot ('8.6' -> '86'), else the documented 86."""
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.run(
                [smi, "--query-gpu=compute_cap", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=15,
            )
            cap = out.stdout.strip().splitlines()[0].strip()
            if cap and cap.replace(".", "").isdigit():
                return cap.replace(".", "")
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            pass
    return "86"


def _default_run(argv: Sequence[str], cwd: Path | None, timeout_s: float) -> None:
    proc = subprocess.run(
        list(argv), cwd=cwd, capture_output=True, text=True, timeout=timeout_s,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{' '.join(str(a) for a in argv)} exited {proc.returncode}: "
            f"{(proc.stderr or proc.stdout).strip()[-400:]}"
        )


def plan(strata: Path, root: Path, *, cuda: str, jobs: int) -> dict[str, Any]:
    """The steps install() will take, with each patch's detected state."""
    patches = []
    for rel, label in PATCHES:
        path = root / rel
        patches.append({
            "patch": rel, "label": label,
            "state": patch_state(strata, path) if path.is_file() else "missing",
        })
    build = strata / "build"
    return {
        "strata": str(strata),
        "patches": patches,
        "commands": [
            ["cmake", "-S", str(strata / "engine/src/q4lite"), "-B", str(build),
             "-DCMAKE_BUILD_TYPE=Release", "-DQ4LITE_BW_Q4=ON",
             f"-DQ4LITE_CUDA_ARCH={cuda}"],
            ["cmake", "--build", str(build), "--target", *CMAKE_TARGETS,
             f"-j{jobs}"],
            ["make", "-B", "-C", str(root / "layer-splice/native"),
             "ls-worker-strata-q4", f"STRATA_SRC={strata}/engine",
             f"STRATA_Q4_BUILD={build}"],
        ],
        "zig": shutil.which("zig") is not None,
        "cuda_arch": cuda,
    }


def install(
    strata: Path,
    *,
    root: Path | None = None,
    cuda_arch_arg: str | None = None,
    jobs: int = 8,
    no_build: bool = False,
    dry_run: bool = False,
    run: Callable[[Sequence[str], Path | None, float], None] | None = None,
    err=sys.stderr,
) -> tuple[dict[str, Any] | None, int]:
    """Patch-detect, patch-apply, then rebuild the Strata worker.

    Returns (plan, exit_code): 0 done, 2 usage/precondition, 3 a patch that
    neither applies nor is already applied, 4 a build step that failed."""
    root = root or repo_root()
    if root is None:
        print("splice install strata: no NeuralSplice checkout found — the patches live in "
              "the repo (receipts/, layer-splice/native); run from a checkout", file=err)
        return None, 2
    strata = strata.resolve()
    if not (strata / "engine/src/q4lite").is_dir():
        print(f"splice install strata: {strata} is not a Strata checkout "
              "(engine/src/q4lite missing) — set --strata-src or $STRATA", file=err)
        return None, 2
    head = _git(strata, "rev-parse", "HEAD").stdout.strip()
    notes: list[str] = []
    if head != STRATA_PINNED:
        notes.append(
            f"checkout is at {head[:12]}, not the verified {STRATA_PINNED[:12]} — "
            "the patches were made against the pinned revision")
    for rel, _ in PATCHES:
        if not (root / rel).is_file():
            print(f"splice install strata: patch {rel} is missing from {root}", file=err)
            return None, 2
    cuda = cuda_arch_arg or cuda_arch(strata)
    result = plan(strata, root, cuda=cuda, jobs=jobs)
    result["head"] = head
    result["notes"] = notes
    if dry_run:
        result["dry_run"] = True
        return result, 0

    runner = run or _default_run
    applied: list[str] = []
    for entry in result["patches"]:
        # Re-detect right before applying: a previous patch may have moved
        # the tree under a state computed at plan time.
        state = patch_state(strata, root / entry["patch"])
        entry["state"] = state
        if state == "applied":
            continue
        if state == "conflict":
            print(f"splice install strata: {entry['patch']} neither applies cleanly nor is "
                  "already applied — is the checkout clean at the pinned revision?", file=err)
            result["applied"] = applied
            return result, 3
        proc = _git(strata, "apply", str(root / entry["patch"]))
        if proc.returncode != 0:
            print(f"splice install strata: git apply {entry['patch']} failed: "
                  f"{(proc.stderr or proc.stdout).strip()[:400]}", file=err)
            result["applied"] = applied
            return result, 3
        applied.append(entry["patch"])
    result["applied"] = applied

    if not no_build:
        build = strata / "build"
        steps = result["commands"]
        if result["zig"]:
            steps = steps + [["zig", "build", "-Doptimize=ReleaseFast"]]
        cwds: list[Path | None] = [None, None, None] + (
            [root / "layer-splice/native/splice-core"] if result["zig"] else [])
        try:
            for argv, cwd in zip(steps, cwds, strict=True):
                runner(argv, cwd, BUILD_TIMEOUT_S)
        except FileNotFoundError as exc:
            print(f"splice install strata: {exc.filename or argv[0]!r} not found — "
                  "cmake, make and (optionally) zig must be on PATH", file=err)
            return result, 4
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            print(f"splice install strata: build failed: {exc}", file=err)
            return result, 4
    elif result["zig"]:
        notes.append("--no-build: splice-core zig build skipped with the rest")
    if not result["zig"]:
        notes.append("zig not on PATH: splice-core was not rebuilt; install zig 0.17.1 "
                     "or build layer-splice/native/splice-core separately")
    return result, 0
