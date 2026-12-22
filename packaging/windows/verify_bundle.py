"""Check a Windows release zip: payload names, SHA256SUMS, PE headers."""

from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

REQUIRED = (
    "splice.exe",
    "ls-worker-llamacpp.exe",
    "splice-core.exe",
    "splice-engine-door.exe",
    "splice-heat-replay.exe",
    "splm-dump.exe",
    "tier2-shm-tool.exe",
    "splice-windows-smoke.ps1",
    "SHA256SUMS",
)


class BundleError(Exception):
    pass


def _entry_name(name: str) -> str:
    return name.replace("\\", "/").rsplit("/", 1)[-1]


def verify_windows_bundle(path: str | Path) -> None:
    with zipfile.ZipFile(path) as zf:
        names = {_entry_name(info.filename) for info in zf.infolist() if not info.is_dir()}
        missing = [name for name in REQUIRED if name not in names]
        if missing:
            raise BundleError(f"missing {missing}")
        extra = sorted(names - set(REQUIRED))
        if extra:
            raise BundleError(f"unexpected {extra}")
        listed = {}
        for raw in zf.read("SHA256SUMS").decode("ascii").splitlines():
            if not raw.strip():
                continue
            digest, sep, name = raw.partition(" *")
            if not sep or len(digest) != 64:
                raise BundleError(f"SHA256SUMS line is not 'hash *name': {raw}")
            listed[name] = digest.lower()
        payload = [name for name in REQUIRED if name != "SHA256SUMS"]
        if set(listed) != set(payload):
            raise BundleError("SHA256SUMS does not cover the payload")
        bodies = {_entry_name(info.filename): zf.read(info) for info in zf.infolist() if not info.is_dir()}
        for name in payload:
            body = bodies[name]
            if hashlib.sha256(body).hexdigest() != listed[name]:
                raise BundleError(f"SHA256SUMS mismatch for {name}")
            if name.endswith(".exe") and not body.startswith(b"MZ"):
                raise BundleError(f"{name} is not a PE image")


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: verify_bundle.py ZIP", file=sys.stderr)
        return 2
    try:
        verify_windows_bundle(argv[0])
    except (BundleError, zipfile.BadZipFile, OSError) as exc:
        print(f"release bundle: {exc}", file=sys.stderr)
        return 1
    print(f"release bundle ok: {argv[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
