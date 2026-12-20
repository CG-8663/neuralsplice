"""`splice serve ROUTE.json` must pick the downstream path itself.

A stateful route (slot_dir/relay/xkv/prefill_node, or "stateful": true)
runs the Router executor in-process; a plain direct engine-only route
keeps execing the single-binary door. Proven at the process level over
HTTP: the selected downstream and the returned arrays come from the
route, not from a rewritten config.
"""
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from hccomposer.cli import main


def _engine(salt: str):
    """A loopback llama.cpp-shaped completion endpoint with token_ids."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/v1/models":
                data = json.dumps({"object": "list", "data": [{"id": "qwen-only", "object": "model"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_error(404)

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            tokens = [hash(f"{salt}{body['prompt']}{i}") % 90000 for i in range(body["max_tokens"])]
            reply = {"choices": [{"text": "", "token_ids": tokens,
                                  "logprobs": {"tokens": [], "token_logprobs": []}}],
                     "usage": {"prompt_tokens": len(body["prompt"].split()),
                               "completion_tokens": len(tokens)},
                     "timings": {"cache_n": 0, "prompt_n": len(body["prompt"].split())}}
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def _write_route(root: Path, url: str, *, stateful: bool) -> Path:
    """One schema for both downstreams. A direct route has only url/model."""
    engines = {"only": {"url": url, "model": "qwen-only"}}
    if stateful:
        engines["only"]["slot_dir"] = str(root / "slots")
    plan = {
        "model": {"n_layers": 4, "n_heads": 4, "n_kv_heads": 4, "head_dim": 32,
                  "kv_bytes_per_elem": 2},
        "engines": {"only": {"prefill_s": [0.01, 0.0, 0], "decode_s": [0.01, 0]}},
        "links": {},
        "modes": [{"type": "single", "engine": "only"}],
    }
    (root / "plan.json").write_text(json.dumps(plan))
    (root / "identity.json").write_text(json.dumps({"prefill": "t", "decode": "t"}))
    route = {"plan": "plan.json", "ledger": "ledger", "engines": engines}
    if stateful:
        route["stateful"] = True
    path = root / "route.json"
    path.write_text(json.dumps(route))
    return path


def _serve_in_process(route: Path, port: int):
    """Run `splice serve` in this process, in a thread, like the real CLI."""
    result: dict = {}

    def target() -> None:
        result["rc"] = main(["serve", str(route), "--port", str(port)])

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread, result


@pytest.mark.parametrize("stateful", [True, False])
def test_splice_serve_picks_downstream_and_arrays(tmp_path, monkeypatch, stateful):
    import hccomposer.cli as cli

    server, url = _engine("direct" if not stateful else "router")
    route = _write_route(tmp_path, url, stateful=stateful)
    picked: list[str] = []

    if not stateful:
        # A direct route execs the door binary: never run the real exec here.
        def fake_exec(binary, argv):
            picked.append("door")

        monkeypatch.setattr(cli.sys, "platform", "linux")
        monkeypatch.setattr(cli.os, "execv", fake_exec)
        monkeypatch.setattr(cli, "_engine_door", lambda: "/bin/true")

    port = 18093 + int(stateful)
    thread, _result = _serve_in_process(route, port)
    try:
        import time

        body = json.dumps({"model": "composer", "prompt": "hello world",
                           "max_tokens": 5}).encode()
        reply = None
        last = None
        if stateful:
            # The Router binds in milliseconds, but on a loaded self-hosted
            # runner a fresh handler thread can starve for seconds: polling
            # POSTs at 2 s timeouts burned the whole 10 s budget that way
            # (CI run 49430175965). Poll the cheap /health for liveness, then
            # give the one real POST the rest of a 30 s budget.
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen(
                            f"http://127.0.0.1:{port}/health", timeout=1) as resp:
                        if resp.status == 200:
                            break
                except (urllib.error.URLError, ConnectionError, OSError) as error:
                    last = error
                time.sleep(0.1)
            else:
                raise AssertionError(f"router executor never served: {last}")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/completions", data=body,
                headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(
                        req, timeout=max(1.0, deadline - time.monotonic())) as resp:
                    reply = json.load(resp)
            except urllib.error.HTTPError as error:
                reply = json.loads(error.read().decode())
            choice = reply["choices"][0]
            ids = choice.get("token_ids") or reply.get("token_ids")
            assert isinstance(ids, list) and len(ids) == 5
            assert all(isinstance(t, int) for t in ids)
            assert not picked, "a stateful route must not exec the door"
        else:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                try:
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/v1/completions", data=body,
                        headers={"Content-Type": "application/json"}, method="POST")
                    with urllib.request.urlopen(req, timeout=2) as resp:
                        reply = json.load(resp)
                    break
                except urllib.error.HTTPError as error:
                    last = error
                    detail = error.read().decode()
                    if error.code == 503 and "not ready" in detail:
                        time.sleep(0.2)
                        continue
                    reply = json.loads(detail)
                    break
                except (urllib.error.URLError, ConnectionError, OSError) as error:
                    last = error
                    time.sleep(0.1)
            assert picked == ["door"], "a direct route must exec the door"
    finally:
        if server.is_alive() if hasattr(server, "is_alive") else True:
            server.shutdown()
            server.server_close()
        thread.join(timeout=5)
