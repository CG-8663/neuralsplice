import argparse
from pathlib import Path

import pytest
import verify_strata_3090 as gate

# -- first_divergence: the "idx 51"/"idx 131" reporting Wiktor's report used --


def test_first_divergence_identical():
    assert gate.first_divergence([1, 2, 3], [1, 2, 3]) is None


def test_first_divergence_mid_sequence():
    a = [10, 11, 12, 13]
    b = [10, 11, 99, 13]
    assert gate.first_divergence(a, b) == 2


def test_first_divergence_prefix():
    assert gate.first_divergence([1, 2], [1, 2, 3]) == 2
    assert gate.first_divergence([1, 2, 3], [1, 2]) == 2


def test_first_divergence_immediate():
    assert gate.first_divergence([9], [8]) == 0


# -- prefill_rows: the worker's `prefill pos=… reused=…` log contract ---------


def test_prefill_rows_parse():
    log = ("noise\nprefill pos=240000 reused=0 ms=83600.0\n"
           "prefill pos=240500 reused=240000 ms=210.5\n")
    assert gate.prefill_rows(log) == [(240000, 0, 83600.0), (240500, 240000, 210.5)]


def test_prefill_rows_empty():
    assert gate.prefill_rows("nothing here") == []


def test_zero_reuse_is_detectable():
    # The Dec-19 miss shape: every expected cache hit logged reused=0.
    rows = gate.prefill_rows("prefill pos=240200 reused=0 ms=73000.0\n")
    assert rows[0][1] == 0


def test_drain_returns_appended_row(tmp_path):
    # The dead-rows_since class: a file object's read() yields only
    # bytes appended since the last read — slicing that return with an
    # absolute mark yields "" forever. The gate drains then parses new bytes.
    f = tmp_path / "stage0.log"
    f.write_text("prefill pos=1 reused=0 ms=1.0\n")
    h = f.open()
    h.read()  # drain existing content, like the pre-request drain
    with f.open("a") as w:
        w.write("prefill pos=240000 reused=239000 ms=2.0\n")
    rows = gate.prefill_rows(h.read())
    assert rows == [(240000, 239000, 2.0)]
    h.close()


# -- fnv64_strata: the cross-binary hash formula -------------------------------


def test_fnv64_known_vector():
    # FNV-1a 64 over a single token id 0: h ^= 0 then h *= prime.
    h = (1469598103934665603 * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    assert gate.fnv64_strata([0]) == f"{h:016x}"


def test_fnv64_distinct_sequences():
    assert gate.fnv64_strata([1, 2, 3]) != gate.fnv64_strata([1, 2, 4])


# -- clean_env: no opt-in env may leak into the proof --------------------------


def test_clean_env_strips_opt_in(monkeypatch):
    for k in gate.OPT_IN_VARS:
        monkeypatch.setenv(k, "1")
    env = gate.clean_env()
    for k in gate.OPT_IN_VARS:
        assert k not in env
    assert "PATH" in env


# -- watchdog probe stays a text prompt (goes through the chat/tokenize path) --


def test_watchdog_probe_is_text():
    assert "400" in gate.WATCHDOG_PROBE
    assert not gate.WATCHDOG_PROBE.strip().startswith("[")


# -- long_cache must refuse a vacuous run and a short receipt -----------------


def _ns(**kw):

    base = {"hits": 8, "model": Path("m"), "prompts": Path("p"), "port": 1,
                "model_name": "m", "out": Path("o")}
    base.update(kw)
    return argparse.Namespace(**base)


def test_long_cache_rejects_zero_hits():
    # The validation sits before the heavy imports — no GPU needed to hit it.

    with pytest.raises(AssertionError, match="vacuous"):
        gate.leg_long_cache(_ns(hits=0), None, [])
    with pytest.raises(AssertionError, match="vacuous"):
        gate.leg_long_cache(_ns(hits=-3), None, [])


def test_long_cache_rejects_zero_hits_at_parse():
    with pytest.raises(SystemExit):
        gate.main(["--legs", "long_cache", "--hits", "0",
                   "--model", "x", "--prompts", "x"])


# -- restart_managed proves coldness by a fresh worker, not eviction ----------


def _fake_launch(monkeypatch, row="prefill pos=240000 reused=0 ms=1.0\n"):
    """start_managed that actually materializes the per-launch TMPDIR contract:
    one splice-<session>-*/stage0.log inside the dir it is handed."""
    launched = []

    class FakeProc:
        pid = 4242
        def poll(self):
            return None

    def start(a, tmp, tag="warm"):
        d = Path(tmp) / f"splice-{tag}-x"
        d.mkdir(parents=True, exist_ok=True)
        (d / "stage0.log").write_text(row)
        p = FakeProc()
        launched.append((tmp, tag, p))
        return [p], d

    monkeypatch.setattr(gate, "start_managed", start)
    monkeypatch.setattr(gate, "wait_ready", lambda *a, **k: 0.1)
    return launched


def test_restart_managed_kills_old_and_waits(monkeypatch, tmp_path):
    killed = []
    monkeypatch.setattr(gate, "kill_group", lambda p: killed.append(p))
    launched = _fake_launch(monkeypatch)
    old = object()
    procs = [old]
    fh = gate.restart_managed(_ns(out=tmp_path), procs)
    assert killed == [old]                    # old proc group killed
    assert procs == [launched[0][2]]          # replaced by the fresh proc
    assert fh.name.endswith("stage0.log")
    fh.close()


def test_restart_managed_requires_stage0_log(monkeypatch, tmp_path):
    monkeypatch.setattr(gate, "kill_group", lambda p: None)
    monkeypatch.setattr(gate, "start_managed", lambda a, d, tag="warm": ([], d))
    monkeypatch.setattr(gate, "wait_ready", lambda *a, **k: None)
    with pytest.raises(AssertionError, match="stage0"):
        gate.restart_managed(_ns(out=tmp_path), [])


def test_restart_managed_ignores_stale_logs_in_same_out(monkeypatch, tmp_path):
    """Two cold restarts in one --out dir: each must read ITS OWN fresh
    stage0.log — a stale splice-*/stage0.log from an earlier launch must
    never satisfy (or fail) the cold check."""
    stale = tmp_path / "splice-stale-9"
    stale.mkdir()
    (stale / "stage0.log").write_text("prefill pos=9 reused=9 ms=9.0\n")
    launched = _fake_launch(monkeypatch, row="prefill pos=1 reused=0 ms=1.0\n")
    procs = []
    monkeypatch.setattr(gate, "kill_group", lambda p: None)
    fh1 = gate.restart_managed(_ns(out=tmp_path), procs)
    fh2 = gate.restart_managed(_ns(out=tmp_path), procs)
    assert fh1.read() == fh2.read() == "prefill pos=1 reused=0 ms=1.0\n"
    # each launch got its own unique TMPDIR under --out, never the stale one
    dirs = {Path(t[0]).name for t in launched}
    assert len(dirs) == len(launched)
    assert all(d.startswith("splice-gate-cold-") for d in dirs)
    fh1.close()
    fh2.close()
