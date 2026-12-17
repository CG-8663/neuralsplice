"""In-process fake upstream engine + OECP adapter for tests."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from oecp.adapter import AdapterState, make_server
from oecp.fingerprint import compute_vocab_fingerprint

VOCAB = 1000
EOS = [1, 2]
PROBE_IDS = [11, 22, 33, 44]
FP = compute_vocab_fingerprint(VOCAB, EOS, PROBE_IDS)


class FakeUpstream(BaseHTTPRequestHandler):
    completions = 0

    def _json(self, obj: Any, status: int = 200) -> None:
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/props":
            self._json({"build_info": "fake-1.0", "model_alias": "fake-model"})
        elif self.path == "/v1/models":
            self._json({"data": [{"id": "fake-model"}]})
        elif self.path == "/health":
            self._json({"status": "ok"})
        elif self.path == "/tokenize":
            self._json({"tokens": PROBE_IDS})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        if self.path == "/tokenize":
            self._json({"tokens": PROBE_IDS})
        elif self.path == "/completion":
            type(self).completions += 1
            self._json({"tokens": [5, 6, 7, 8], "content": "fake"})
        else:
            self._json({"error": "not found"}, 404)

    def log_message(self, *args: Any) -> None:
        pass


def _serve(handler: type[BaseHTTPRequestHandler]) -> tuple[str, threading.Thread]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    return f"http://{host}:{port}", server


def make_stack(declared: dict[str, Any] | None = None) -> tuple[str, ThreadingHTTPServer, ThreadingHTTPServer]:
    """Return (adapter_base_url, upstream_server, adapter_server)."""
    upstream_url, upstream = _serve(FakeUpstream)
    state = AdapterState(
        upstream_url,
        engine="fake-engine",
        gguf=None,
        declared=declared or {"vocab_size": VOCAB, "eos_token_ids": EOS, "probe_token_ids": PROBE_IDS},
    )
    adapter = make_server(("127.0.0.1", 0), state)
    threading.Thread(target=adapter.serve_forever, daemon=True).start()
    host, port = adapter.server_address[:2]
    return f"http://{host}:{port}", upstream, adapter


def http_json(url: str, payload: dict[str, Any] | None = None) -> tuple[int, Any]:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:  # type: ignore[attr-defined]
        return exc.code, json.loads(exc.read())
