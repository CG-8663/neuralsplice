"""The Neural Conductor keeps `splice serve`'s measured launch decision per machine
and model. A restart measures only the recorded arm and replays it while it is
token-identical to the recorded native reference and not slower than recorded;
anything else rolls the decision back and every arm is measured again."""
import json
import socket
import sys

import pytest
from test_auto_router import _mk_gguf

from layersplice import admission, splice_cli

TOKENS = [("tokenizer.ggml.tokens", 9, (b"a", b"b", b"c"))]
IDS = list(range(100, 228))


def _profile(us, ids=IDS, text="same"):
    samples = [{"tokens": 32, "text": text, "elapsed_us": us * 32}]
    return {"us_per_token": us, "ids": ids, "holdout_us": us * 128, "samples": samples}


def _host(signature):
    return {"version": 1, "power": "performance", "thermal": "nominal", "ram_read_Bps": 6e10,
            "ssd_seq_read_Bps": 3e9, "ssd_random_read_Bps": 1e9, "hardware_signature": signature}


@pytest.fixture
def conductor(tmp_path, monkeypatch):
    """serve() with every process boundary recorded and persistence on."""
    model = tmp_path / "model.gguf"
    _mk_gguf(model, arch="qwen4exp", n_layers=40, vocab=3, extra=TOKENS)
    for key in ("SPLICE_CORE_BIN", "LS_LLAMACPP_BIN", "LS_LLAMA_SERVER_BIN"):
        monkeypatch.setenv(key, sys.executable)
    monkeypatch.delenv("LS_DFLASH2_DRAFT", raising=False)
    monkeypatch.delenv("SPLICE_NO_PERSIST", raising=False)
    monkeypatch.setenv("SPLICE_STATE_DIR", str(tmp_path / "state"))
    host = {"signature": "hw-a"}

    def probe_host(path):
        (tmp_path / "state").mkdir(exist_ok=True)
        with open(path, "w") as out:
            json.dump(_host(host["signature"]), out)
        return "measured"

    monkeypatch.setattr(splice_cli, "_probe_host_profile", probe_host)
    monkeypatch.setattr(splice_cli, "_doors_reading", lambda _path: [])
    world = {"native": _profile(100), "door": _profile(80), "replayed_native": _profile(100)}
    calls = {}

    def run(*extra, cmd="serve"):
        calls.update(full=0, native_probes=[], door_probes=0, served=[], native=[])

        def fastest_native(_core, commands, _timeout):
            calls["full"] += 1
            return world["native"] and (world["native"], commands[0])

        def probe_native(_core, cmd, _timeout):
            calls["native_probes"].append(cmd)
            return world["replayed_native"]

        def run_plan(_args, _p, _r, _plan, door_cmd, _env, _tok_port, _tok_bin, _tok_kind, probe=0):
            if probe:
                calls["door_probes"] += 1
                return world["door"]
            calls["served"].append(door_cmd)
            return 0

        monkeypatch.setattr(splice_cli, "fastest_native", fastest_native)
        monkeypatch.setattr(splice_cli, "probe_native", probe_native)
        monkeypatch.setattr(splice_cli, "run_plan", run_plan)
        monkeypatch.setattr(splice_cli, "exec_native", lambda cmd, _port: calls["native"].append(cmd) or 0)
        if cmd == "tune":
            argv = ["tune", "--model", str(model)]
        else:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            argv = ["serve", "--model", str(model), "--port", str(port), *extra]
        rc = splice_cli.main(argv)
        return rc, dict(calls)

    def record():
        (path,) = (tmp_path / "state").glob("conductor-*.json")
        return json.loads(path.read_text())

    return run, world, host, record, model


def _flag(cmd, name):
    return cmd[cmd.index(name) + 1]


def test_the_first_start_measures_every_arm_and_the_next_replays_only_the_winner(conductor):
    run, _, _, record, _ = conductor
    rc, first = run()
    assert rc == 0 and first["full"] == 1 and first["door_probes"] == 1
    kept = record()
    assert kept["choice"] == "door" and kept["hardware_signature"] == "hw-a" and kept["native"]["ids"] == IDS

    rc, second = run()
    assert rc == 0 and second["full"] == 0 and second["door_probes"] == 1
    (door,) = second["served"]
    # The door still hands back to native when it falls behind the recorded reference.
    assert _flag(door, "--native-us-per-token") == "100"
    assert record()["measured_at"] == kept["measured_at"]


def test_a_replay_that_changes_one_token_is_rolled_back_and_every_arm_is_measured(conductor):
    run, world, _, record, _ = conductor
    run()
    world["door"] = _profile(70, ids=[*IDS[:-1], 7])
    world["native"] = _profile(100)
    rc, calls = run()
    # The lossy replay never serves: the fresh measurement rejects the same door and native serves.
    assert rc == 0 and calls["full"] == 1 and calls["served"] == [] and len(calls["native"]) == 1
    kept = record()
    assert kept["choice"] == "native"
    (rolled_back,) = kept["history"]
    assert rolled_back["choice"] == "door" and rolled_back["winner_us_per_token"] == 80
    assert rolled_back["reason"] == "it lost 100% token parity with the recorded native reference"


def test_a_replay_slower_than_its_record_is_a_regression_and_is_rolled_back(conductor):
    run, world, _, record, _ = conductor
    run()
    world["door"] = _profile(90)  # still beats native, but 12.5% slower than the recorded 80
    rc, calls = run()
    assert rc == 0 and calls["full"] == 1
    assert record()["history"][0]["reason"] == "it regressed: 90 us/token against 80 recorded"
    world["door"] = _profile(87)  # within 10% of the new record: replayed
    rc, calls = run()
    assert rc == 0 and calls["full"] == 0 and len(calls["served"]) == 1


def test_new_hardware_or_a_changed_binary_measures_again(conductor):
    run, _, host, record, model = conductor
    run()
    host["signature"] = "hw-b"
    splice_cli.main(["tune"])  # `splice tune` re-measures the host after the change
    rc, calls = run()
    assert rc == 0 and calls["full"] == 1 and record()["hardware_signature"] == "hw-b"
    model.write_bytes(model.read_bytes() + b"\0")
    rc, calls = run()
    assert rc == 0 and calls["full"] == 1


def test_a_recorded_native_choice_replays_only_that_native_server(conductor):
    run, world, _, record, _ = conductor
    world["door"] = _profile(130)
    run()
    assert record()["choice"] == "native"
    rc, calls = run()
    assert rc == 0 and calls["full"] == 0 and calls["door_probes"] == 0
    assert calls["native_probes"] == calls["native"] == [record()["native_cmd"]]
    world["replayed_native"] = _profile(100, text="other")  # the engine now answers differently
    rc, calls = run()
    assert calls["full"] == 1


def test_retune_and_a_corrupt_record_both_measure_every_arm(conductor, tmp_path):
    run, *_ = conductor
    run()
    assert run("--retune")[1]["full"] == 1
    (path,) = (tmp_path / "state").glob("conductor-*.json")
    path.write_text("{not json")
    assert run()[1]["full"] == 1


def test_tune_with_a_model_records_the_decision_and_serves_nothing(conductor, capsys):
    run, _, _, record, _ = conductor
    rc, calls = run(cmd="tune")
    assert rc == 0 and calls["full"] == 1 and calls["served"] == [] and calls["native"] == []
    assert record()["choice"] == "door"
    said = capsys.readouterr().out
    assert "door arm" in said and "1.25x native, token-identical" in said
    rc, calls = run(cmd="tune")  # tune always measures: it is how a decision is refreshed by hand
    assert calls["full"] == 1
    # `splice up MODEL` serves with the online controller: it replays what tune recorded.
    rc, calls = run("--metacontroller", "online")
    assert rc == 0 and calls["full"] == 0 and len(calls["served"]) == 1


def test_tune_names_decisions_measured_on_other_hardware(conductor, capsys):
    run, _, host, _, _ = conductor
    run()
    host["signature"] = "hw-b"
    assert splice_cli.main(["tune"]) == 0
    assert "1 recorded launch decision measured on other hardware" in capsys.readouterr().out


def test_no_record_is_written_when_persistence_is_off(conductor, monkeypatch, tmp_path):
    run, *_ = conductor
    monkeypatch.setenv("SPLICE_NO_PERSIST", "1")
    assert run()[0] == 0
    assert not list((tmp_path / "state").glob("conductor-*.json"))
    assert run()[1]["full"] == 1


def test_history_is_bounded(tmp_path):
    path = tmp_path / "conductor-x.json"
    decision = {"choice": "door", "native_cmd": ["n"], "native": _profile(100), "winner": _profile(80)}
    host = {"hardware_signature": "s", "power": "", "thermal": ""}
    for _ in range(admission.HISTORY + 3):
        admission.save(path, decision, host=host, files={})
    assert len(json.loads(path.read_text())["history"]) == admission.HISTORY
    admission.retire(path, "why")
    assert admission.load(path, signature="s", files={}) == (None, "no decision recorded")
