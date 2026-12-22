"""Zero-copy read-only weight sharing between co-resident engines on one host.

Engines that mmap() the same weight file with MAP_SHARED all read the kernel's
single page-cache copy: the pages are resident in RAM once no matter how many
engine processes map them. A private copy (np.load, read() into a heap buffer)
costs N x size for N engines. On unified-memory parts the shared mapping is
not proof of accelerator residency: a backend may still copy into device buffers.

Three pieces:

  WeightManifest — the share contract. Engines prove they hold the same
    weight file by (dev, ino, size, mtime). Two different copies of a file
    that merely share a path never silently share pages.
  SharedWeights — the loader helper: a read-only shared mapping plus smaps
    accounting that separates shared (billed-once) pages from private ones.
  ShareTable — a small flocked registry where co-resident engines record
    which weight inode each maps, so a router can place a joiner on the host
    and engine whose pages already exist.
"""

from __future__ import annotations

import json
import mmap
import os
import sys
from dataclasses import dataclass, field

if sys.platform == "win32":
    import msvcrt

    fcntl = None
else:
    import fcntl

    msvcrt = None

PAGE = mmap.PAGESIZE


class ShareConflict(ValueError):
    """A path is registered to a different inode than the file being mapped."""


@dataclass(frozen=True)
class WeightManifest:
    """Identity of one weight file: the inode, not the name."""

    path: str
    size: int
    dev: int
    ino: int
    mtime_ns: int

    @staticmethod
    def of(path) -> WeightManifest:
        st = os.stat(path)
        return WeightManifest(os.path.realpath(path), st.st_size, st.st_dev, st.st_ino, st.st_mtime_ns)

    def same_inode(self, other: WeightManifest) -> bool:
        return (self.dev, self.ino) == (other.dev, other.ino)


class SharedWeights:
    """A read-only MAP_SHARED mapping of one weight file.

    view is the whole file as bytes; engines that need typed slices take
    memoryview slices of it without copying. resident_bytes() reads the
    mapping's Rss out of /proc -- the pages the kernel actually holds.
    """

    def __init__(self, manifest: WeightManifest, mm: mmap.mmap):
        self.manifest, self._mm = manifest, mm

    @staticmethod
    def open(path) -> SharedWeights:
        man = WeightManifest.of(path)
        fd = os.open(man.path, os.O_RDONLY)
        try:
            if sys.platform == "win32":
                mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
            else:
                mm = mmap.mmap(fd, 0, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ)
        finally:
            os.close(fd)
        return SharedWeights(man, mm)

    @property
    def view(self) -> memoryview:
        return memoryview(self._mm)

    @property
    def size(self) -> int:
        return self.manifest.size

    def smaps(self, pid="self") -> dict:
        return smaps(pid, self.manifest.path)

    def resident_bytes(self, pid="self") -> int:
        return self.smaps(pid)["rss"]

    def close(self) -> None:
        self._mm.close()

    def __enter__(self) -> SharedWeights:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


@dataclass
class ShareTable:
    """A flocked JSON registry of (canonical path -> weight inode -> holders).

    Lifecycle contract (launch supervisor owns both calls; never per-token):
    - join_checked(pid, path, holder) once the worker reports ready — admits
      the engine only if the pid actually file-maps this inode.
    - leave(path, holder) on exit, crash cleanup, or restart before re-join.

    join() returns (manifest, prior_holder): prior_holder is the engine name
    that already maps this inode (so the joiner's pages are likely already
    resident), or None when this engine is first. A path whose registered
    inode differs from the file on disk raises ShareConflict -- a replaced or
    copied weight file is never treated as the shared one.
    """

    path: str
    _entries: dict = field(default_factory=dict, init=False)

    def _locked(self, fn):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "a+b") as f:
            if sys.platform == "win32":
                _win_lock_span(f)
                msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
                try:
                    raw = f.read()
                    entries = json.loads(raw) if raw else {}
                    out = fn(entries)
                    f.seek(0)
                    f.truncate()
                    f.write(json.dumps(entries, sort_keys=True).encode())
                    f.flush()
                    return out
                finally:
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            raw = f.read()
            entries = json.loads(raw) if raw else {}
            out = fn(entries)
            f.seek(0)
            f.truncate()
            f.write(json.dumps(entries, sort_keys=True).encode())
            return out

    def join(self, path, holder: str) -> tuple[WeightManifest, str | None]:
        return self._join(WeightManifest.of(path), holder)

    def _join(self, man: WeightManifest, holder: str) -> tuple[WeightManifest, str | None]:
        def go(entries):
            rec = entries.get(man.path)
            if rec and (rec["dev"], rec["ino"]) != (man.dev, man.ino):
                raise ShareConflict(
                    f"{man.path} registered to dev:ino {rec['dev']}:{rec['ino']} but the file is {man.dev}:{man.ino}"
                )
            prior = rec["holders"][0] if rec and rec["holders"] else None
            rec = rec or {"dev": man.dev, "ino": man.ino, "size": man.size, "holders": []}
            if holder not in rec["holders"]:
                rec["holders"].append(holder)
            entries[man.path] = rec
            return prior

        return man, self._locked(go)

    def leave(self, path, holder: str) -> None:
        # realpath, not stat: the backing file may already be unlinked when
        # the worker exits (crash cleanup, replaced weights) — the holder
        # must still be removable.
        key = os.path.realpath(path)

        def go(entries):
            rec = entries.get(key)
            if rec and holder in rec["holders"]:
                rec["holders"].remove(holder)
                if not rec["holders"]:
                    del entries[key]

        self._locked(go)

    def holders(self) -> dict:
        return self._locked(lambda entries: dict(entries))

    def join_checked(self, pid, path, holder: str) -> tuple[WeightManifest, str | None]:
        """join() that additionally requires `pid` to actually file-map `path`.

        The manifest then describes the worker's real mapping (dev, ino read
        back out of /proc/<pid>/maps), not a caller claim. Raises ShareConflict
        if the worker maps a different inode, ValueError if it does not map
        the path at all.
        """
        man = WeightManifest.of(path)
        real = mapped_inodes(pid, path)
        if not real:
            raise ValueError(f"pid {pid} does not map {man.path}")
        if not any((d, i) == (man.dev, man.ino) for d, i in real):
            raise ShareConflict(f"pid {pid} maps {man.path} as {real}, expected {man.dev}:{man.ino}")
        return self._join(man, holder)


def _win_lock_span(handle):
    """msvcrt.locking refuses a range past EOF. A new registry has no bytes."""
    if handle.seek(0, os.SEEK_END) == 0:
        handle.write(b"{}")
        handle.flush()
    handle.seek(0)


def _btrfs_device(path):
    # maps reports the superblock device, stat the subvolume device. Match by mount ID.
    with open(path, "rb") as weight:
        st = os.fstat(weight.fileno())
        with open(f"/proc/self/fdinfo/{weight.fileno()}") as info:
            mount_id = next((line.split()[1] for line in info if line.startswith("mnt_id:")), None)
        with open("/proc/self/mountinfo") as mounts:
            for line in mounts:
                fields = line.split()
                if fields[0] == mount_id and fields[fields.index("-") + 1] == "btrfs":
                    major, minor = fields[2].split(":")
                    return os.makedev(int(major), int(minor)), st
    return None


def mapped_inodes(pid, path) -> list[tuple[int, int]]:
    """(dev, ino) pairs of the /proc/<pid>/maps entries backing `path`.

    The loader-side check: a worker that shares weights the mmap way shows
    the weight file's real inode here, whatever the caller says it opened.
    """
    want = os.path.realpath(path)
    out = []
    try:
        with open(f"/proc/{pid}/maps") as f:
            for line in f:
                parts = line.split(None, 5)
                if len(parts) == 6 and parts[5].rstrip("\n") == want:
                    dev_s, ino_s = parts[3], parts[4]
                    maj, _, minor = dev_s.partition(":")
                    out.append((os.makedev(int(maj, 16), int(minor, 16)), int(ino_s)))
    except FileNotFoundError:
        return []
    if out and os.stat(want).st_dev != out[0][0]:
        mapping = _btrfs_device(want)
        if mapping:
            dev, st = mapping
            return [(st.st_dev if d == dev and i == st.st_ino else d, i) for d, i in out]
    return out


def smaps(pid, path) -> dict:
    """smaps counters (bytes) of the /proc/<pid> mappings that back `path`.

    The split that proves sharing: rss counts the same pages in every mapper,
    while shared_clean is billed identically in each -- so pss (RSS / sharers)
    is the honest footprint of one engine's share.
    """
    want = os.path.realpath(path)
    keys = ("rss", "pss", "shared_clean", "shared_dirty", "private_clean", "private_dirty", "referenced")
    out = {k: 0 for k in keys} | {"maps": 0}
    inside = False
    with open(f"/proc/{pid}/smaps") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 5 and "-" in parts[0] and len(parts[1]) == 4:
                inside = len(parts) >= 6 and " ".join(parts[5:]) == want
                if inside:
                    out["maps"] += 1
                continue
            if inside and ":" in line:
                k, _, v = line.partition(":")
                key = k.strip().lower()
                if key in keys:
                    out[key] += int(v.strip().split()[0]) * 1024
    return out


def _main(argv) -> int:
    """Argv/JSON surface for callers outside the xkv-bridge lane.

    The repo lane boundary (tools/boundaries.py) forbids other lanes
    importing `xkv`, so the layer-splice F.4 harness drives these verbs
    as subprocesses instead. Each verb is a thin wrapper on the module
    functions — one implementation, two call sites. Machine callers get
    one JSON object on stdout; failures exit nonzero with the exception
    text on stderr.
    """
    import argparse
    import signal
    import sys
    import time

    ap = argparse.ArgumentParser(prog="wshare")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prewarm", help="MAP_SHARED-fault a weight file resident")
    p.add_argument("model")
    p.add_argument("--hold", action="store_true",
                   help="keep the mapping alive after reporting; caller kills the process")
    p = sub.add_parser("smaps", help="smaps counters of pid's mappings of model")
    p.add_argument("pid", type=int)
    p.add_argument("model")
    p = sub.add_parser("join-checked", help="ShareTable.join_checked")
    p.add_argument("table")
    p.add_argument("pid", type=int)
    p.add_argument("model")
    p.add_argument("holder")
    p = sub.add_parser("leave", help="ShareTable.leave (idempotent)")
    p.add_argument("table")
    p.add_argument("model")
    p.add_argument("holder")
    p = sub.add_parser("holders", help="ShareTable.holders snapshot")
    p.add_argument("table")
    args = ap.parse_args(argv)

    try:
        if args.cmd == "prewarm":
            w = SharedWeights.open(args.model)
            t0 = time.monotonic()
            mv = w.view
            for i in range(0, len(mv), 4096):
                mv[i]  # one read per page faults it resident
            print(json.dumps({"ms": (time.monotonic() - t0) * 1e3,
                              "size": w.size}), flush=True)
            if args.hold:
                if hasattr(signal, "pause"):
                    signal.pause()  # the live mapping pins the pages
                else:
                    while True:
                        time.sleep(3600)
            return 0
        if args.cmd == "smaps":
            print(json.dumps(smaps(args.pid, args.model)))
            return 0
        if args.cmd == "join-checked":
            _, prior = ShareTable(args.table).join_checked(
                args.pid, args.model, args.holder)
            print(json.dumps({"prior": prior}))
            return 0
        if args.cmd == "leave":
            ShareTable(args.table).leave(args.model, args.holder)
            return 0
        if args.cmd == "holders":
            print(json.dumps(ShareTable(args.table).holders()))
            return 0
    except Exception as ex:
        print(f"wshare {args.cmd}: {ex}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    import sys
    sys.exit(_main(sys.argv[1:]))
