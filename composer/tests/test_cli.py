import hashlib
import itertools
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from hccomposer.cli import main
from hccomposer.parity import DEFAULT_PROMPTS

XKV = "xkv:spark->studio via 100g"


def _completion(prompt: str, max_tokens: int, salt: str) -> dict:
    tokens = [hashlib.sha256(f"{salt}{prompt}{i}".encode()).hexdigest()[:4] for i in range(max_tokens)]
    return {
        "choices": [{"text": "".join(tokens), "logprobs": {"tokens": tokens, "token_logprobs": [-0.5] * max_tokens}}],
        "usage": {"prompt_tokens": len(prompt.split()), "completion_tokens": max_tokens},
    }


SLOT_FAULTS = {"error-reply": {"error": {"code": 500, "message": "Unable to save slot"}}, "non-object": []}


def _engine(salt_for: dict[str, str], *, slots: str = "refuse") -> Iterator[str]:
    """A loopback completion endpoint; `salt_for` maps a prompt to a salt that changes its output. llama.cpp slot
    actions are refused by default, as llama-server does without --slot-save-path; `slots="save"` saves and
    restores the last prompt's state, and a SLOT_FAULTS key answers them with that body and status 200."""
    last_prompt_tokens = [0]

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            reply: Any
            if self.path.startswith("/slots/") and slots == "refuse":
                self.send_error(501, "This server does not support slots action")
                return
            if self.path.startswith("/slots/") and slots in SLOT_FAULTS:
                reply = SLOT_FAULTS[slots]
            elif self.path.startswith("/slots/"):
                saved = self.path.endswith("=save")
                reply = {"n_saved" if saved else "n_restored": last_prompt_tokens[0]}
                reply["n_written" if saved else "n_read"] = 4096
            else:
                reply = _completion(body["prompt"], body["max_tokens"], salt_for.get(body["prompt"], ""))
                last_prompt_tokens[0] = reply["usage"]["prompt_tokens"]
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.fixture
def reference():
    yield from _engine({})


@pytest.fixture
def exact():
    yield from _engine({})


@pytest.fixture
def drifting():
    yield from _engine({DEFAULT_PROMPTS[3]: "drift"})


@pytest.fixture(params=["save", "refuse", *SLOT_FAULTS])
def bench_server(request):
    for url in _engine({}, slots=request.param):
        yield url, request.param


@pytest.fixture
def plan_file(tmp_path):
    (tmp_path / "xkv-identity.json").write_text(json.dumps({"prefill": "spark llama.cpp b6000", "wire": "xkv/1"}))
    config = {
        "model": {"n_layers": 32, "n_heads": 32, "n_kv_heads": 8, "head_dim": 128, "kv_bytes_per_elem": 2},
        "engines": {
            "studio": {"prefill_s": [0.02, 2e-4, 0], "decode_s": [0.02, 1e-7]},
            "spark": {"prefill_s": [0.02, 2e-5, 0], "decode_s": [0.05, 1e-7]},
        },
        "links": {"100g": {"rtt_s": 5e-5, "Bps": 1.1e10}},
        "modes": [
            {"type": "single", "engine": "studio"},
            {"type": "single", "engine": "spark"},
            {
                "type": "xkv",
                "prefill": "spark",
                "decode": "studio",
                "link": "100g",
                "layer_pipelined": True,
                "handoff_s": 0.01,
                "identity": "xkv-identity.json",
            },
        ],
    }
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(config))
    return path


def run(capsys, *argv: str) -> tuple[int, dict]:
    code = main(list(argv))
    return code, json.loads(capsys.readouterr().out)


def parity(capsys, reference: str, candidate: str, plan_file, ledger) -> tuple[int, dict]:
    return run(
        capsys,
        "parity",
        *("--reference", reference, "--reference-model", "m", "--candidate", candidate, "--candidate-model", "m"),
        *("--mode", XKV, "--identity", str(plan_file.parent / "xkv-identity.json"), "--ledger", str(ledger)),
        *("--max-new-tokens", "8"),
    )


def winners(report: dict) -> set[str]:
    return {segment["winner"] for segment in report["segments"]}


def test_a_split_mode_activates_only_after_its_latest_parity_run_passes(
    capsys, tmp_path, plan_file, reference, exact, drifting
):
    ledger = tmp_path / "ledger"
    plan = ("plan", str(plan_file), "--ledger", str(ledger), "--prompt", "8192")

    _, report = run(capsys, *plan)
    assert report["gated"] == [XKV] and XKV not in winners(report)
    assert report["plan"]["chosen"]["label"] == "single:studio"

    code, receipt = parity(capsys, reference, drifting, plan_file, ledger)
    assert code == 1 and receipt["reasons"] == ["prompt 3: candidate diverges at token 0"]
    assert run(capsys, *plan)[1]["gated"] == [XKV]

    code, receipt = parity(capsys, reference, exact, plan_file, ledger)
    assert code == 0 and receipt["passed"]
    _, report = run(capsys, *plan)
    assert report["gated"] == []
    assert winners(report) == {"single:studio", XKV}
    assert report["plan"]["chosen"]["label"] == XKV


def test_assume_active_shows_crossovers_without_a_ledger(capsys, plan_file):
    _, report = run(capsys, "plan", str(plan_file), "--assume-active")
    assert report["gated"] == []
    assert [s["winner"] for s in report["segments"]] == ["single:studio", XKV]
    assert "plan" not in report


def test_plan_entries_can_be_bench_and_probe_receipts(capsys, plan_file):
    config = json.loads(plan_file.read_text())
    for engine in config["engines"].values():
        engine.update(kv_export_Bps=4e9, kv_import_Bps=8e9)
    inline_file = plan_file.parent / "inline.json"
    inline_file.write_text(json.dumps(config))
    receipts = plan_file.parent / "receipts"
    receipts.mkdir()
    for name, engine in config["engines"].items():
        bench = {"engine": {"name": name, **engine, "basis": "measured"}, "points": []}
        (receipts / f"{name}.json").write_text(json.dumps(bench))
        config["engines"][name] = f"receipts/{name}.json"
    probe = {"measurement": {}, "link": {"name": "100g", **config["links"]["100g"]}}
    (receipts / "link.json").write_text(json.dumps(probe))
    config["links"]["100g"] = "receipts/link.json"
    by_reference = plan_file.parent / "by-reference.json"
    by_reference.write_text(json.dumps(config))
    inline = run(capsys, "plan", str(inline_file), "--assume-active", "--prompt", "8192")[1]
    assert run(capsys, "plan", str(by_reference), "--assume-active", "--prompt", "8192")[1] == inline
    xkv = next(e for e in inline["plan"]["estimates"] if e["label"] == XKV)
    assert "unmeasured" not in xkv["detail"]


def test_bench_records_the_kv_handoff_or_why_it_failed(capsys, monkeypatch, bench_server):
    url, slots = bench_server
    ticks = itertools.count()
    # Each timed interval is longer than the last, so every fitted cost comes out positive.
    monkeypatch.setattr("hccomposer.cli.time.perf_counter", lambda: next(ticks) ** 2 * 1e-6)
    code, receipt = run(
        capsys, "bench", url, "m", "--name", "e", "--lengths", "16,32", "--kv-file", "kv.bin", "--kv-tokens", "32"
    )
    assert code == 0 and len(receipt["points"]) == 2
    engine = receipt["engine"]
    if slots == "save":
        kv = receipt["kv"]
        assert (kv["export_bytes"], kv["import_bytes"]) == (4096, 4096)
        assert engine["kv_export_Bps"] == pytest.approx(kv["export_bytes"] / kv["export_s"])
        assert engine["kv_import_Bps"] == pytest.approx(kv["import_bytes"] / kv["import_s"])
        return
    assert "kv" not in receipt
    expected = {"refuse": "501", "error-reply": "no positive n_saved", "non-object": "not an object"}[slots]
    assert expected in receipt["kv_error"]
    assert engine["kv_export_Bps"] is engine["kv_import_Bps"] is None


def test_misspelled_specfabric_scoring_is_rejected(tmp_path):
    engine = {"prefill_s": [0.0, 1e-4, 0.0], "decode_s": [0.01, 0.0]}
    mode = {"type": "specfabric", "draft": "a", "target": "b", "link": "l", "acceptance": 0.8, "scoring": "batcehd"}
    path = tmp_path / "plan.json"
    plan = {"engines": {"a": engine, "b": engine}, "links": {"l": {"rtt_s": 1e-4, "Bps": 1e9}}, "modes": [mode]}
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="scoring must be one of"):
        main(["plan", str(path)])


def test_unknown_mode_type_is_rejected(tmp_path):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"engines": {}, "modes": [{"type": "ring"}]}))
    with pytest.raises(ValueError, match="unknown mode type 'ring'"):
        main(["plan", str(path)])


def test_bare_engines_recommends_without_args(capsys):
    # `splice engines` with no subcommand defaults to recommend (rc 0)
    from hccomposer.cli import main
    assert main(["engines"]) == 0
    out = capsys.readouterr().out
    assert "recommendations" in out


def test_up_never_probes_its_own_port(tmp_path, monkeypatch):
    # splice up --port 8080 must not probe 127.0.0.1:8080 (its own bind)
    from dataclasses import replace as dc_replace
    from datetime import UTC, datetime
    import hccomposer.discovery as discovery
    from hccomposer import cli
    probed: list[str] = []
    host = discovery.probe_host()

    def fake_discover(urls=None, **kw):
        probed.extend(urls or ())
        from hccomposer.planner import EngineCost
        cost = EngineCost(name="m", prefill_s=(0.01, 0.0, 0.0),
                          decode_s=(0.02, 0.0), basis="measured")
        live = discovery.DiscoveredEngine(
            url="http://127.0.0.1:18080", family="llamacpp", models=("m",),
            healthy=True, latency_s=0.01,
            probed_at=datetime.now(UTC).isoformat(), cost=cost)
        return discovery.TopologySnapshot(
            probed_at=live.probed_at, host=host, engines=(live,), links=())

    monkeypatch.setattr(discovery, "discover", fake_discover)
    monkeypatch.setattr(cli.discovery, "discover", fake_discover)
    rc = cli.main(["up", "--state", str(tmp_path / "t.json"),
                   "--out", str(tmp_path / "svc"), "--port", "8080", "--dry-run"])
    assert rc == 0
    assert not [u for u in probed if u.endswith(":8080")], probed


def test_zig_found_in_common_locations(monkeypatch, tmp_path):
    import hccomposer.cli as cli
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    opt_zig = tmp_path / "opt" / "zig0.17.1" / "zig"
    opt_zig.parent.mkdir(parents=True)
    opt_zig.write_text("#!/bin/sh\n")
    opt_zig.chmod(0o755)
    monkeypatch.setattr(Path, "glob",
                        lambda self, pat: [opt_zig] if str(self) == "/opt" else [])
    found = cli._zig_from_common_locations()
    assert found == str(opt_zig)


def test_missing_zig_hint_is_actionable(tmp_path, monkeypatch):
    import hccomposer.cli as cli
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    monkeypatch.setattr(cli, "_zig_from_common_locations", lambda: None)
    # a source checkout with the door source but no zig: the hint names the fix
    src = tmp_path / "layer-splice/native/splice-core/src/engine_door.zig"
    src.parent.mkdir(parents=True)
    src.write_text("pub fn main() void {}\n")
    monkeypatch.setattr(cli, "__file__", str(tmp_path / "composer/src/hccomposer/cli.py"))
    with pytest.raises(FileNotFoundError, match="zig 0.17.1 not found"):
        cli._engine_door()


def test_splice_needs_router_flags_only_stateful_configs():
    from hccomposer.cli import _splice_needs_router

    plain = {"engines": {"a": {"url": "http://127.0.0.1:1", "model": "m"}}}
    assert not _splice_needs_router(plain)
    assert not _splice_needs_router({"engines": {"a": {"url": "u", "model": "m", "roles": ["decode"]}}})
    for key in ("xkv", "prefill_node", "slot_dir", "relay", "prefix_tokens", "offload_proof"):
        route = {"engines": {"a": {"url": "u", "model": "m", key: "v"}}}
        assert _splice_needs_router(route), key
    assert _splice_needs_router({"engines": {}, "specfabric_executor": True})
    assert not _splice_needs_router({"engines": "nope"})
    assert not _splice_needs_router(None)


def _serve_args(config: Path, port: int = 0):
    import argparse
    return argparse.Namespace(spec_url=None, config=config, bind="127.0.0.1", port=port)


def test_splice_serve_engine_only_route_still_execs_the_door(tmp_path, monkeypatch):
    import hccomposer.cli as cli
    config = tmp_path / "route.json"
    config.write_text(json.dumps({"engines": {"a": {"url": "http://127.0.0.1:1", "model": "m"}}}))
    calls = []
    monkeypatch.setattr(cli.os, "execv", lambda binary, argv: calls.append((binary, argv)))
    monkeypatch.setattr(cli, "_engine_door", lambda: "/fake/splice-engine-door")
    assert cli._splice_serve(_serve_args(config, 9)) == 0
    assert calls == [("/fake/splice-engine-door",
                      ["/fake/splice-engine-door", str(config), "127.0.0.1", "9"])]


def test_splice_serve_says_the_engine_door_only_routes(tmp_path, monkeypatch, capsys):
    """A first user read the engine door as acceleration: it forwards requests
    unchanged. The terminal has to say so and name the command that does speculate."""
    import hccomposer.cli as cli
    config = tmp_path / "route.json"
    config.write_text(json.dumps({"engines": {"a": {"url": "http://127.0.0.1:1", "model": "m"}}}))
    monkeypatch.setattr(cli.os, "execv", lambda binary, argv: None)
    monkeypatch.setattr(cli, "_engine_door", lambda: "/fake/splice-engine-door")
    assert cli._splice_serve(_serve_args(config, 9)) == 0
    said = capsys.readouterr().err
    assert "Routing only" in said and "no speedup" in said
    assert "splice up MODEL" in said


def test_splice_serve_stateful_route_uses_router_executor(tmp_path, monkeypatch):
    import hccomposer.cli as cli
    (tmp_path / "plan.json").write_text(json.dumps({
        "engines": {"a": {"prefill_s": [0, 0.001, 0], "decode_s": [0.01, 0]}},
        "links": {},
        "modes": [{"type": "single", "engine": "a"}],
    }))
    (tmp_path / "ledger").mkdir()
    config = tmp_path / "route.json"
    config.write_text(json.dumps({
        "plan": "plan.json",
        "ledger": "ledger",
        "engines": {"a": {"url": "http://127.0.0.1:1", "model": "m",
                          "slot_dir": str(tmp_path / "slots")}},
    }))
    served = []

    class FakeServer:
        server_address = ("127.0.0.1", 0)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def serve_forever(self):
            served.append(True)

    monkeypatch.setattr(cli, "make_server", lambda router, bind, port: FakeServer())
    monkeypatch.setattr(cli.os, "execv",
                        lambda *a: pytest.fail("engine-door exec on a stateful route"))
    monkeypatch.setattr(cli, "_engine_door",
                        lambda: pytest.fail("engine-door build on a stateful route"))
    assert cli._splice_serve(_serve_args(config)) == 0
    assert served == [True]
