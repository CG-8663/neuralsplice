import json
import os
import subprocess
import sys

import pytest

from xkv import wshare


@pytest.fixture
def weight_file(tmp_path):
    p = tmp_path / "model.gguf"
    with p.open("wb") as f:
        f.write(os.urandom(4 * wshare.PAGE + 123))
        f.flush()
        os.fsync(f.fileno())  # shared_clean excludes pages still awaiting writeback on Btrfs
    return p


def test_shared_view_matches_file_and_is_readonly(weight_file):
    data = weight_file.read_bytes()
    with wshare.SharedWeights.open(weight_file) as w:
        assert w.manifest.size == len(data)
        assert bytes(w.view) == data
        with pytest.raises(TypeError):
            w.view[0] = 0


def test_two_mappings_of_one_file_share_inodes(weight_file):
    with wshare.SharedWeights.open(weight_file) as a, wshare.SharedWeights.open(weight_file) as b:
        assert a.manifest.same_inode(b.manifest)


def test_share_table_join_leave_and_conflict(tmp_path, weight_file):
    table = wshare.ShareTable(str(tmp_path / "share.json"))
    man, prior = table.join(weight_file, "engine-a")
    assert prior is None
    _, prior = table.join(weight_file, "engine-b")
    assert prior == "engine-a"

    # same path, different inode -> refused, never silently shared
    replacement = weight_file.with_suffix(".new")
    replacement.write_bytes(os.urandom(weight_file.stat().st_size))
    os.replace(replacement, weight_file)
    with pytest.raises(wshare.ShareConflict):
        table.join(weight_file, "engine-c")

    table.leave(man.path, "engine-a")
    assert table.holders()[man.path]["holders"] == ["engine-b"]
    table.leave(man.path, "engine-b")
    assert table.holders() == {}


def test_leave_works_after_backing_file_unlinked(weight_file, tmp_path):
    table = wshare.ShareTable(str(tmp_path / "share.json"))
    table.join(weight_file, "engine-a")
    os.unlink(weight_file)  # worker died; weights file already replaced/gone
    table.leave(weight_file, "engine-a")  # must not raise os.stat
    assert table.holders() == {}


def test_join_checked_requires_real_mapping(weight_file, tmp_path):
    table = wshare.ShareTable(str(tmp_path / "share.json"))
    with pytest.raises(ValueError, match="does not map"):
        table.join_checked(os.getpid(), weight_file, "engine-a")
    with wshare.SharedWeights.open(weight_file):
        man, prior = table.join_checked(os.getpid(), weight_file, "engine-a")
        assert prior is None and man.size > 0
        _, prior = table.join_checked(os.getpid(), weight_file, "engine-b")
        assert prior == "engine-a"
    inodes = wshare.mapped_inodes(os.getpid(), weight_file)
    assert inodes == []  # mapping closed -> no live entry


def test_windows_lock_grows_an_empty_registry(tmp_path):
    """msvcrt.locking cannot lock a byte past EOF. A new share table is empty."""
    path = tmp_path / "empty.json"
    path.write_bytes(b"")
    with path.open("a+b") as handle:
        wshare._win_lock_span(handle)
        assert handle.tell() == 0
        assert path.stat().st_size >= 1
        assert handle.read() == b"{}"


def test_mapped_inodes_missing_proc_is_unmapped(tmp_path):
    weight = tmp_path / "w.bin"
    weight.write_bytes(b"x")
    assert wshare.mapped_inodes(2**31 - 1, weight) == []


def test_mapped_inodes_reports_dev_ino(weight_file):
    st = os.stat(weight_file)
    with wshare.SharedWeights.open(weight_file):
        real = wshare.mapped_inodes(os.getpid(), weight_file)
        assert real == [(st.st_dev, st.st_ino)]


def test_btrfs_maps_use_superblock_device_only_for_the_files_mount(weight_file, tmp_path, monkeypatch):
    import io

    st = weight_file.stat()
    device = os.minor(st.st_dev) + 300
    real_open = open

    def proc(path, *args, **kwargs):
        if path == "/proc/123/maps":
            return io.StringIO(f"1000-2000 r--s 0 00:{device:x} {st.st_ino} {weight_file}\n")
        if str(path).startswith("/proc/self/fdinfo/"):
            return io.StringIO("mnt_id:\t65\n")
        if path == "/proc/self/mountinfo":
            return io.StringIO(f"65 45 0:{mount_dev} /@home /home rw - btrfs /dev/disk rw\n")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", proc)
    table = wshare.ShareTable(str(tmp_path / "share.json"))
    mount_dev = device + 1
    with pytest.raises(wshare.ShareConflict):
        table.join_checked(123, weight_file, "wrong-device")
    mount_dev = device
    man, prior = table.join_checked(123, weight_file, "worker")
    assert prior is None and man.dev == st.st_dev and man.ino == st.st_ino


def test_smaps_reports_shared_resident_pages(weight_file):
    # smaps bills a page "shared" by mapcount: a second mapping of the same
    # file flips the same physical pages from Private to Shared, and Pss then
    # splits the RSS across the mappers -- the unit-level proof pages are held
    # once.
    with wshare.SharedWeights.open(weight_file) as w:
        sum(w.view)  # read every byte -> pages resident
        one = w.smaps()
        assert one["maps"] >= 1
        assert one["rss"] >= len(w.view) // 2
        with wshare.SharedWeights.open(weight_file) as other:
            sum(other.view)
            two = w.smaps()
            assert two["maps"] >= 2
            assert two["shared_clean"] > 0
            assert two["private_dirty"] == 0
            assert two["pss"] < two["rss"]  # each mapper is billed ~1/2


def test_smaps_ignores_other_files(tmp_path, weight_file):
    other = tmp_path / "other.bin"
    other.write_bytes(b"x" * 4096)
    with wshare.SharedWeights.open(other) as w:
        w.view[:]
        assert wshare.smaps("self", weight_file)["maps"] == 0


def test_manifest_identity_survives_rename(tmp_path, weight_file):
    man = wshare.WeightManifest.of(weight_file)
    moved = tmp_path / "renamed.gguf"
    os.rename(weight_file, moved)
    assert wshare.WeightManifest.of(moved).same_inode(man)


def _cli(*args):
    return subprocess.run([sys.executable, wshare.__file__, *map(str, args)],
                          capture_output=True, text=True)


def test_cli_prewarm_holds_mapping_and_reports(weight_file):
    hold = subprocess.Popen([sys.executable, wshare.__file__, "prewarm",
                             str(weight_file), "--hold"],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            text=True)
    try:
        rep = json.loads(hold.stdout.readline())
        assert rep["size"] == weight_file.stat().st_size
        assert rep["ms"] >= 0
        assert hold.poll() is None  # --hold keeps the shared mapping pinned
    finally:
        hold.terminate()
        hold.wait()


def test_cli_join_checked_leave_and_smaps(tmp_path, weight_file):
    table = tmp_path / "sharetab.json"
    hold = subprocess.Popen([sys.executable, wshare.__file__, "prewarm",
                             str(weight_file), "--hold"],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            text=True)
    try:
        json.loads(hold.stdout.readline())
        r = _cli("join-checked", table, hold.pid, weight_file, "engine-a")
        assert r.returncode == 0, r.stderr
        assert json.loads(r.stdout)["prior"] is None
        sm = json.loads(_cli("smaps", hold.pid, weight_file).stdout)
        assert sm["maps"] >= 1 and sm["rss"] > 0
        assert _cli("leave", table, weight_file, "engine-a").returncode == 0
        assert json.loads(_cli("holders", table).stdout) == {}
    finally:
        hold.terminate()
        hold.wait()


def test_cli_join_checked_rejects_unmapped_pid(tmp_path, weight_file):
    r = _cli("join-checked", tmp_path / "sharetab.json", os.getpid(),
             weight_file, "engine-a")
    assert r.returncode != 0
    assert "does not map" in r.stderr


def test_windows_wshare_imports_without_fcntl_and_uses_msvcrt_and_access_read(tmp_path, weight_file):
    """Windows lacks fcntl and mmap.MAP_SHARED/PROT_READ; wshare must import
    cleanly, map read-only via mmap.ACCESS_READ, and guard ShareTable with
    msvcrt.locking(LK_LOCK/LK_UNLCK)."""
    script = f"""
import importlib, mmap, os, sys, types

lock_ops = []
fake_msvcrt = types.SimpleNamespace(
    LK_LOCK=1,
    LK_UNLCK=0,
    locking=lambda fd, mode, nbytes: lock_ops.append((mode, nbytes)),
)
sys.platform = "win32"
sys.modules["fcntl"] = None
sys.modules["msvcrt"] = fake_msvcrt

real_mmap = mmap.mmap
mmap_calls = []
def spy_mmap(fd, length, **kwargs):
    mmap_calls.append(kwargs)
    assert "flags" not in kwargs and "prot" not in kwargs
    assert kwargs == {{"access": mmap.ACCESS_READ}}
    return real_mmap(fd, length, access=mmap.ACCESS_READ)

mmap.mmap = spy_mmap
wshare = importlib.import_module("xkv.wshare")
assert wshare.fcntl is None and wshare.msvcrt is fake_msvcrt

with wshare.SharedWeights.open({str(weight_file)!r}) as sw:
    assert sw.size == {weight_file.stat().st_size}
    assert len(sw.view) == sw.size
assert len(mmap_calls) == 1

table = wshare.ShareTable({str(tmp_path / "win-share.json")!r})
man, prior = table.join({str(weight_file)!r}, "win-engine-a")
assert prior is None
assert lock_ops == [(1, 1), (0, 1)]
table.leave(man.path, "win-engine-a")
assert table.holders() == {{}}
assert lock_ops == [(1, 1), (0, 1), (1, 1), (0, 1), (1, 1), (0, 1)]
"""
    res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
