"""`splice-door tune`: re-measure this machine and hand the result to the doors serving on it."""
import json
import signal
from unittest import mock

import pytest

from layersplice import persist_state, splice_cli

PROFILE = {"version": 1, "chip": {"family": "M1", "tier": "max"}, "power": "performance",
           "ram_read_Bps": 6.1e10, "ssd_seq_read_Bps": 2.9e9, "ssd_random_read_Bps": 1.1e9,
           "accelerators": ["gpu:nvidia", "npu:apple"], "notes": []}


@pytest.fixture
def state(tmp_path, monkeypatch):
    monkeypatch.setenv("SPLICE_STATE_DIR", str(tmp_path))
    return tmp_path


def _measured(data=PROFILE):
    def probe(path):
        with open(path, "w") as out:
            json.dump(data, out)
        return "RAM 61.0 GB/s, storage 2.9 GB/s, power performance"
    return probe


def _ps(*rows):
    """`ps` output: pid and command line of every process the user can see."""
    return mock.Mock(returncode=0, stdout="".join(f"{pid} {cmd}\n" for pid, cmd in rows))


def test_tune_measures_into_the_profile_the_door_reads_and_signals_only_its_readers(state, capsys):
    path = str(persist_state.host_profile_path())
    other = str(state / "other.json")
    rows = [
        (101, f"/opt/splice-core serve --session a --host-profile {path} --timeout 300"),
        (102, f"/opt/splice-core serve --session b --host-profile {other}"),  # another profile
        (103, "/opt/splice-core serve --session c --timeout 300"),            # no USR1 handler: the signal would kill it
        (104, f"/opt/splice-core drive --host-profile {path}"),               # not a door
        (105, f"vim {path}"),
        (106, f"/opt/splice-core serve --session d --host-profile {path}.bak"),
    ]
    with mock.patch.object(splice_cli, "_probe_host_profile", side_effect=_measured()) as probe, \
         mock.patch.object(splice_cli.subprocess, "run", return_value=_ps(*rows)), \
         mock.patch.object(splice_cli.os, "kill") as kill:
        assert splice_cli.main(["tune"]) == 0
    probe.assert_called_once_with(path)
    assert json.loads(open(path).read()) == PROFILE
    kill.assert_called_once_with(101, signal.SIGUSR1)
    said = capsys.readouterr().out
    for fact in ("M1 max", "gpu:nvidia", "npu:apple", "61.0 GB/s", "2.9 GB/s", "performance", path):
        assert fact in said
    assert "1 running door" in said


def test_an_unmeasured_quantity_is_named_unmeasured_with_its_reason(state, capsys):
    # A container whose storage probe cannot get past the page cache: 0 is "no number", not a speed.
    partial = dict(PROFILE, chip={"family": None, "tier": None}, accelerators=[], power="unknown",
                   ssd_seq_read_Bps=0.0, ssd_random_read_Bps=0.0,
                   notes=["ssd sequential read: unmeasured (cold read 201 MB/s vs warm 279 MB/s)"])
    with mock.patch.object(splice_cli, "_probe_host_profile", side_effect=_measured(partial)), \
         mock.patch.object(splice_cli.subprocess, "run", return_value=_ps()), \
         mock.patch.object(splice_cli.os, "kill"):
        assert splice_cli.main(["tune"]) == 0
    said = capsys.readouterr().out
    assert "0.0 GB/s" not in said
    assert "storage read: unmeasured" in said and "cold read 201 MB/s vs warm 279 MB/s" in said
    assert "61.0 GB/s" in said


def test_tune_with_no_door_running_still_leaves_the_profile_for_the_next_start(state, capsys):
    with mock.patch.object(splice_cli, "_probe_host_profile", side_effect=_measured()), \
         mock.patch.object(splice_cli.subprocess, "run", return_value=_ps((7, "bash"))), \
         mock.patch.object(splice_cli.os, "kill") as kill:
        assert splice_cli.main(["tune"]) == 0
    kill.assert_not_called()
    assert persist_state.host_profile_path().is_file()
    assert "no door is running" in capsys.readouterr().out


def test_a_failed_probe_keeps_the_old_profile_and_signals_nobody(state, capsys):
    path = persist_state.host_profile_path()
    path.write_text(json.dumps(PROFILE))
    with mock.patch.object(splice_cli, "_probe_host_profile", return_value=None), \
         mock.patch.object(splice_cli.os, "kill") as kill:
        assert splice_cli.main(["tune"]) == 1
    kill.assert_not_called()
    assert json.loads(path.read_text()) == PROFILE
    assert "not measured" in capsys.readouterr().err


def test_tune_refreshes_an_explicit_profile_path(state):
    explicit = str(state / "mine.json")
    row = (55, f"splice-core serve --host-profile {explicit}")
    with mock.patch.object(splice_cli, "_probe_host_profile", side_effect=_measured()) as probe, \
         mock.patch.object(splice_cli.subprocess, "run", return_value=_ps(row)), \
         mock.patch.object(splice_cli.os, "kill") as kill:
        assert splice_cli.main(["tune", "--host-profile", explicit]) == 0
    probe.assert_called_once_with(explicit)
    kill.assert_called_once_with(55, signal.SIGUSR1)
    assert not persist_state.host_profile_path().exists()


def test_a_door_that_exits_before_the_signal_is_not_an_error(state):
    path = str(persist_state.host_profile_path())
    with mock.patch.object(splice_cli, "_probe_host_profile", side_effect=_measured()), \
         mock.patch.object(splice_cli.subprocess, "run",
                           return_value=_ps((9, f"splice-core serve --host-profile {path}"))), \
         mock.patch.object(splice_cli.os, "kill", side_effect=ProcessLookupError):
        assert splice_cli.main(["tune"]) == 0
