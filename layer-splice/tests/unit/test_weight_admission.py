"""Supervisor lifecycle with a real file mapping and the xkv command protocol."""
import json
import os
import select
import subprocess
import sys
from unittest.mock import patch

import pytest

from layersplice.splice_cli import Children

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="requires /proc/PID/maps")

WORKER = """
import mmap, os, pathlib, sys, time
if sys.argv[3] == 'map':
    with open(sys.argv[1], 'rb') as f:
        weights = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
marker = pathlib.Path(sys.argv[2] + '.tmp')
marker.write_text(str(os.getpid()))
marker.replace(sys.argv[2])
time.sleep(60)
"""


def test_missing_ready_marker_fails_at_deadline(tmp_path):
    kids = Children()
    try:
        kids.spawn("stage0", ["/bin/sleep", "60"], ready_file=str(tmp_path / "missing"))
        with patch("time.monotonic", side_effect=[1, 1]), pytest.raises(TimeoutError):
            kids.wait_ready("stage0", 0)
    finally:
        kids.stop_all()


def test_weight_lifecycle(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    table = tmp_path / "splice" / "weights.json"
    model = tmp_path / "test weights.gguf"
    model.write_bytes(b"weights")
    ready = tmp_path / "worker.ready"
    kids = Children()
    cmd = [sys.executable, "-c", WORKER, str(model), str(ready), "map"]
    try:
        first = kids.spawn("stage1", cmd, ready_file=str(ready), weights=str(model))
        assert not table.exists()
        kids.wait_ready("stage1", 5)
        assert json.loads(table.read_text())[str(model)]["holders"] == [f"stage1:{first.pid}"]
        first.kill()
        first.wait(timeout=5)
        assert kids.respawn_dead() == ["stage1"]
        second = kids.procs["stage1"]
        kids.wait_ready("stage1", 5)
        assert json.loads(table.read_text())[str(model)]["holders"] == [f"stage1:{second.pid}"]
        ready.unlink()
        kids.spawn("stage0", [*cmd[:-1], "unmapped"], supervise=False,
                   ready_file=str(ready), weights=str(model))
        for _ in range(2):  # a rejected PID must not be cached as admitted
            with pytest.raises(subprocess.CalledProcessError):
                kids.wait_ready("stage0", 5)
        assert json.loads(table.read_text())[str(model)]["holders"] == [f"stage1:{second.pid}"]
    finally:
        kids.stop_all()
    assert json.loads(table.read_text()) == {}


@pytest.mark.parametrize("pidfds", [True, False])
def test_door_owned_replacement(tmp_path, monkeypatch, pidfds):
    if not pidfds:
        monkeypatch.delattr(os, "pidfd_open", raising=False)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    table = tmp_path / "splice" / "weights.json"
    model = tmp_path / "target.gguf"
    model.write_bytes(b"weights")
    ready = tmp_path / "target.ready"
    kids = Children()
    cmd = [sys.executable, "-c", WORKER, str(model), str(ready), "map"]
    try:
        first = kids.spawn("stage0", cmd, supervise=False, ready_file=str(ready), weights=str(model))
        kids.wait_ready("stage0", 5)
        first.kill()
        first.wait(timeout=5)
        ready.unlink()
        door = [sys.executable, "-c", "import subprocess, sys; subprocess.run(sys.argv[1:])"]
        kids.spawn("door", door + cmd, ready_file=str(ready))
        kids.wait_ready("door", 5)
        replacement = ready.read_text()
        for invalid in ("", "1", "2147483648", str(os.getpid()), str(kids.procs["door"].pid)):
            ready.write_text(invalid)
            assert kids.respawn_dead() == []
            assert json.loads(table.read_text()) == {}
        ready.write_text(replacement)
        with patch.object(select, "select", wraps=select.select) as poll:
            assert kids.respawn_dead() == []
            if kids.target_fd is not None:
                poll.assert_called_once_with([kids.target_fd], [], [], 0)
        assert json.loads(table.read_text())[str(model)]["holders"] == [f"stage0:{replacement}"]
        with patch.object(kids, "_registry", wraps=kids._registry) as registry:
            assert kids.respawn_dead() == []
            registry.assert_not_called()
    finally:
        kids.stop_all()
    assert json.loads(table.read_text()) == {}
