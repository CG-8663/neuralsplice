"""f4_compose_abba F.3 wiring: prewarm + real-worker ShareTable admission.

Proves the composed path admits live pids that actually file-map the GGUF
inode, bills their shared pages via /proc smaps, and leaves cleanly.
"""

import importlib.util
import json
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="wshare reads /proc smaps; Linux only")

HERE = os.path.dirname(__file__)
REPO = os.path.join(HERE, "..", "..")
TOOL = os.path.join(REPO, "tools", "f4_compose_abba.py")
XKV = os.path.abspath(os.path.join(REPO, "..", "xkv-bridge"))


@pytest.fixture()
def f4(tmp_path, monkeypatch):
    monkeypatch.setenv("LS_F4_SRV", "/bin/true")
    monkeypatch.setenv("LS_F4_CLI", "/bin/true")
    monkeypatch.setenv("LS_F4_WORKER", "/bin/true")
    monkeypatch.setenv("LS_F4_MODELS", str(tmp_path))
    monkeypatch.setenv("LS_F4_LSDIR", REPO)
    monkeypatch.setenv("LS_F4_XKV", XKV)
    monkeypatch.setenv("LS_F4_SHARETAB", str(tmp_path / "sharetab.json"))
    spec = importlib.util.spec_from_file_location("f4_compose_abba", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def model(tmp_path):
    p = tmp_path / "m.gguf"
    p.write_bytes(os.urandom(4 * 4096 + 17))
    return str(p)


def _mapping_child(path):
    """A real subprocess that MAP_SHARED-maps `path`, faults it, sleeps."""
    code = (
        "import mmap,os,time,sys;"
        "mm=mmap.mmap(os.open(sys.argv[1],os.O_RDONLY),0,"
        "flags=mmap.MAP_SHARED,prot=mmap.PROT_READ);"
        "total=sum(mm[:]);"
        "sys.stdout.write(str(total)+'\\n');sys.stdout.flush();"
        "time.sleep(30)"
    )
    return subprocess.Popen([sys.executable, "-c", code, path],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def test_prewarm_makes_pages_resident(f4, model):
    w, ms = f4.prewarm_weights(model)
    try:
        # the --hold child keeps the shared mapping pinned for the leg
        assert w.poll() is None
        assert ms >= 0
        s = f4.workers_smaps({"h": w}, model)["h"]
        assert s["rss"] >= os.path.getsize(model) // 2
    finally:
        f4.release_prewarm(w)
    assert w.poll() is not None


def test_admit_two_real_workers_one_inode(f4, model):
    table = os.environ["LS_F4_SHARETAB"]
    pa, pb = _mapping_child(model), _mapping_child(model)
    try:
        assert pa.stdout.readline()  # faulted resident before admission
        assert pb.stdout.readline()
        workers = {"a": pa, "b": pb}
        admitted = f4.admit_workers(table, workers, model)
        assert admitted == {"a": None, "b": "a"}  # b shares a's inode
        s = f4.workers_smaps(workers, model)
        for tag in ("a", "b"):
            assert s[tag]["shared_clean"] + s[tag]["shared_dirty"] > 0
            assert s[tag]["private_dirty"] == 0
            assert s[tag]["pss"] < s[tag]["rss"]
        f4.leave_workers(table, workers, model)
        assert json.loads(f4._wshare_run("holders", table)) == {}
    finally:
        pa.kill()
        pb.kill()


def test_unmapped_worker_denied(f4, model):
    table = os.environ["LS_F4_SHARETAB"]
    p = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(30)"])
    try:
        with pytest.raises(RuntimeError, match="does not map"):
            f4.admit_workers(table, {"a": p}, model)
    finally:
        p.kill()
