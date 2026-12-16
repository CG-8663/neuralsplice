# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""plasm LSP1 adapter: mock OpenAI server + real ls_engine_plasm forwards.

The adapter (native/backends/ls_plasm.c) drives a ROCm/plasm engine over
its OpenAI completions endpoint. This test stands up a deterministic mock
plasm server (stdlib http.server) and runs the real adapter binary path:
open/attach, lm_head argmax forward, draft, named SEND_LOGITS refusal,
named non-lm_head refusal, and managed spawn + reap.

Run from the repository root:

    python3 -m pytest -q -x layer-splice/tests/test_plasm_lsp1_live.py

No GPU and no plasm binary needed - the engine under test is the adapter.
"""

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
NATIVE = TESTS.parent / "native"
V = 32000  # mock vocab


class PlasmMock(BaseHTTPRequestHandler):
    """Deterministic plasm server: /health, /props, /v1/completions.

    Completion contract: prompt [ids] -> token_ids [last_id + 1 mod V]
    repeated max_tokens times. Temperature is ignored on purpose - the
    adapter sends 0.0 and the mock proves what arrived."""

    # When set, /v1/completions replies with this literal JSON instead of the
    # well-formed rule below. Lets a test hand the adapter a malformed body.
    override = None

    def log_message(self, format, *args):
        pass

    def _reply(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._reply({"ok": True})
        elif self.path == "/props":
            self._reply({"n_vocab": V, "n_embd": 2048})
        elif self.path == "/v1/models":
            self._reply({"data": [{"id": "plasm-mock"}]})
        else:
            self._reply({"error": "no route"}, 404)

    def do_POST(self):
        if self.path != "/v1/completions":
            self._reply({"error": "no route"}, 404)
            return
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = req.get("prompt", [])
        k = int(req.get("max_tokens", 1))
        assert req.get("temperature") == 0.0, req  # adapter must pin greedy
        if type(self).override is not None:
            raw = json.dumps(type(self).override).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        last = int(prompt[-1]) if prompt else 0
        ids = [(last + 1 + i) % V for i in range(max(k, 1))]
        self._reply({
            "choices": [{"text": "x", "index": 0, "finish_reason": "length"}],
            "token_ids": ids,
            "usage": {"prompt_tokens": len(prompt), "completion_tokens": k},
        })


@pytest.fixture(scope="module")
def server():
    srv = HTTPServer(("127.0.0.1", 0), PlasmMock)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    out = tmp_path_factory.mktemp("plasm_driver") / "plasm_driver"
    cc = os.environ.get("CC", "cc")
    r = subprocess.run(
        [cc, "-O2", "-std=c99", "-Wall", "-Wextra",
         "-I", str(NATIVE),
         "-o", str(out),
         str(TESTS / "plasm_driver.c"),
         str(NATIVE / "backends" / "ls_plasm.c")],
        capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return out


def run(driver, *args, env_extra=None):
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    r = subprocess.run([str(driver), *args], capture_output=True,
                       text=True, timeout=60, env=env)
    assert r.returncode in (0, 3), r.stderr
    return json.loads(r.stdout.strip())


def test_open_attach_and_dims(driver, server):
    out = run(driver, "open", server)
    assert out["ok"], out
    assert out["n_vocab"] == V
    assert out["n_embd"] == 2048


def test_forward_argmax(driver, server):
    out = run(driver, "forward", server, "5,7,9")
    assert out["ok"], out
    assert out["token"] == 10  # mock rule: last_id + 1


def test_draft_ids(driver, server):
    out = run(driver, "draft", server, "41,4")
    assert out["ok"], out
    assert out["ids"] == [42, 43, 44, 45]


@pytest.mark.parametrize("token_ids", [
    [1, "x", 2],   # non-numeric element after a valid first id
    [1, None, 2],  # JSON null in the same slot
    [1, 2, {"n": 3}],  # an object where an id belongs
])
def test_draft_malformed_token_ids_bails(driver, server, token_ids):
    # The first element is a valid id on purpose: json_arr_first() then
    # accepts the array and the array walk in ls_engine_draft() is the code
    # that meets the malformed element. Before the end == q guard strtol()
    # made no progress there and the walk spun forever, so a hang is the
    # failure this test is written to catch - hence the short timeout.
    PlasmMock.override = {"token_ids": token_ids}
    try:
        r = subprocess.run([str(driver), "draft", server, "41,4"],
                           capture_output=True, text=True, timeout=10)
    except subprocess.TimeoutExpired:
        pytest.fail("ls_engine_draft hung on malformed token_ids %r" % (token_ids,))
    finally:
        PlasmMock.override = None
    # A clean refusal: the driver prints one JSON line and exits 3, and it
    # must not report ids it never parsed (no silent pad from a bad array).
    assert r.returncode == 3, (r.returncode, r.stdout, r.stderr)
    out = json.loads(r.stdout.strip())
    assert not out["ok"], out
    assert "token_ids" in out["error"], out


def test_send_logits_named_refusal(driver, server):
    out = run(driver, "logits", server, "1,2")
    assert not out["ok"]
    assert "SEND_LOGITS" in out["error"]


def test_non_lmhead_stage_named_refusal(driver, server):
    out = run(driver, "badparts", server)
    assert not out["ok"]
    assert "lm_head" in out["error"]


def test_spawn_mode_reaps_child(driver, server, tmp_path):
    """LS_PLASM_SPAWN spawns a child; close() must kill and reap it."""
    pidfile = tmp_path / "child.pid"
    # Child publishes its own pid (sh exec preserves pid across exec) then
    # sleeps with a unique arg; the mock server already answers /health.
    env = {"LS_PLASM_SPAWN":
           f"echo $$ > {pidfile} && exec sleep 4199"}
    out = run(driver, "spawn", server, env_extra=env)
    assert out["ok"], out
    assert pidfile.exists(), "spawned child never exec'd"
    pid = int(pidfile.read_text().strip())
    # After close() the child was SIGKILLed+waited: it must not exist.
    import time
    for _ in range(50):
        r = subprocess.run(["kill", "-0", str(pid)],
                           capture_output=True)
        if r.returncode != 0:
            break
        time.sleep(0.1)
    assert r.returncode != 0, f"spawned child {pid} still running after close"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-x", "-q"]))
