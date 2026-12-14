"""Tests for tools/tier1_smoke.py — stub server, no live engine needed."""

from __future__ import annotations

import http.server
import json
import threading
from pathlib import Path

import tier1_smoke

ROOT = Path(__file__).resolve().parents[1]


class _Stub(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/v1/models":
            body = {"data": [{"id": "stub-model"}]}
        elif self.path == "/props":
            body = {"default_generation_settings": {}}
        else:
            self.send_response(404)
            self.end_headers()
            return
        self._json(body)

    def do_POST(self):
        if self.path == "/v1/completions":
            body = {"choices": [{"text": " Paris.", "finish_reason": "length"}]}
        elif self.path == "/v1/chat/completions":
            body = {"choices": [{"message": {"content": " Paris."}}]}
        else:
            self.send_response(404)
            self.end_headers()
            return
        self._json(body)

    def _json(self, body):
        raw = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *_a):
        pass


def _stub():
    server = http.server.HTTPServer(("127.0.0.1", 0), _Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_port}"


def test_pass_on_live_stub():
    row = tier1_smoke.check_engine("llamacpp", _stub(), timeout=5)
    assert row["verdict"] == "PASS"
    assert row["family"] == "llamacpp"
    assert "Paris" in row["detail"]


def test_fail_on_dead_endpoint():
    row = tier1_smoke.check_engine("vllm", "http://127.0.0.1:1", timeout=1)
    assert row["verdict"] == "FAIL"


def test_tier1_set_matches_matrix():
    """Every Tier-1 engine in the smoke tool must appear in the matrix."""
    matrix = (ROOT / "layer-splice" / "ENGINE-MATRIX.md").read_text()
    names = {"llamacpp": "llama.cpp", "omarchy-mlx": "omarchy-mlx",
             "mlx-serve": "mlx-serve", "vllm": "vLLM", "sglang": "SGLang"}
    for engine in tier1_smoke.TIER1:
        assert names[engine] in matrix, f"{engine} missing from ENGINE-MATRIX.md"


def test_matrix_marks_tier1_rows():
    """The matrix labels which rows are Tier-1 live-CI engines."""
    matrix = (ROOT / "layer-splice" / "ENGINE-MATRIX.md").read_text()
    assert "Tier-1 (live CI)" in matrix
