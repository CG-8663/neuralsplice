"""Unit tests for strata vision handoff (mock loopback upstream, no Strata binary).

    python3 test_strata_vision_handoff.py [path/to/splice-core]
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _make_upstream(captured: dict) -> HTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            captured["path"] = self.path
            captured["body"] = body
            captured["auth"] = self.headers.get("Authorization")  # must stay unset (no credential relay)
            if json.loads(body).get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n')
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                payload = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload)

    return HTTPServer(("127.0.0.1", 0), Handler)


def test_handoff_preserves_body_and_streams(core: str):
    upstream_box: dict = {}
    upstream = _make_upstream(upstream_box)
    up_port = upstream.server_address[1]
    thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    thread.start()
    door_port = _free_port()
    session = f"vision-handoff-{os.getpid()}"
    body = {
        "model": "m",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,ab"}},
                ],
            }
        ],
        "stream": True,
        "max_tokens": 4,
    }
    raw = json.dumps(body).encode()
    proc = subprocess.Popen(
        [
            core,
            "serve",
            "--session",
            session,
            "--listen",
            f"127.0.0.1:{door_port}",
            "--in",
            "drv2a",
            "--out",
            "b2drv",
            "--chans",
            "drv2a:u32:1x256;b2drv:u32:1x1x64",
            "--engine",
            "strata",
            "--metacontroller",
            "off",
            "--managed-decode",
            "--strata-chat",
            "--strata-vision-url",
            f"http://127.0.0.1:{up_port}",
        ],
        stderr=subprocess.DEVNULL,
    )
    try:
        import time

        start = time.monotonic()
        while time.monotonic() - start < 5:
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{door_port}/v1/chat/completions",
                    data=raw,
                    headers={"Content-Type": "application/json", "Authorization": "Bearer tok"},
                )
                with urllib.request.urlopen(req, timeout=2) as resp:
                    assert resp.headers.get_content_type() == "text/event-stream"
                    chunks = resp.read()
                assert b"data:" in chunks
                break
            except OSError:
                if proc.poll() is not None:
                    raise AssertionError("door exited before handoff")
                time.sleep(0.05)
        else:
            raise AssertionError("door never answered")
        assert upstream_box.get("path") == "/v1/chat/completions"
        assert upstream_box.get("body") == raw
        assert upstream_box.get("auth") is None
    finally:
        proc.terminate()
        proc.wait(timeout=5)
        upstream.shutdown()


def test_unconfigured_image_errors(core: str):
    door_port = _free_port()
    proc = subprocess.Popen(
        [
            core,
            "serve",
            "--session",
            f"vision-err-{os.getpid()}",
            "--listen",
            f"127.0.0.1:{door_port}",
            "--in",
            "drv2a",
            "--out",
            "b2drv",
            "--chans",
            "drv2a:u32:1x256;b2drv:u32:1x1x64",
            "--strata-chat",
        ],
        stderr=subprocess.DEVNULL,
    )
    try:
        import time

        time.sleep(0.3)
        req = urllib.request.Request(
            f"http://127.0.0.1:{door_port}/v1/chat/completions",
            data=json.dumps(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": [{"type": "image_url", "image_url": {"url": "data:x"}}],
                        }
                    ]
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            urllib.request.urlopen(req, timeout=3)
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            assert b"not configured" in exc.read()
        else:
            raise AssertionError("expected 400 for unconfigured vision handoff")
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_truncated_upstream_sse_reports_error(core: str):
    class TruncHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            return

        def do_POST(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"part"}}]}\n\n')
            self.close_connection = True

    upstream = HTTPServer(("127.0.0.1", 0), TruncHandler)
    up_port = upstream.server_address[1]
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    door_port = _free_port()
    proc = subprocess.Popen(
        [
            core, "serve", "--session", f"trunc-{os.getpid()}", "--listen", f"127.0.0.1:{door_port}",
            "--in", "drv2a", "--out", "b2drv", "--chans", "drv2a:u32:1x256;b2drv:u32:1x1x64",
            "--strata-chat", "--strata-vision-url", f"http://127.0.0.1:{up_port}",
        ],
        stderr=subprocess.DEVNULL,
    )
    try:
        import time
        time.sleep(0.3)
        body = json.dumps({
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:x"}}]}],
            "stream": True,
        }).encode()
        with urllib.request.urlopen(
            urllib.request.Request(
                f"http://127.0.0.1:{door_port}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            ),
            timeout=5,
        ) as resp:
            payload = resp.read()
        assert b"data: [DONE]" not in payload
        assert b"upstream closed before" in payload
    finally:
        proc.terminate()
        proc.wait(timeout=5)
        upstream.shutdown()


def test_unsupported_video_errors(core: str):
    door_port = _free_port()
    proc = subprocess.Popen(
        [
            core, "serve", "--session", f"vid-{os.getpid()}", "--listen", f"127.0.0.1:{door_port}",
            "--in", "drv2a", "--out", "b2drv", "--chans", "drv2a:u32:1x256;b2drv:u32:1x1x64",
            "--strata-chat",
        ],
        stderr=subprocess.DEVNULL,
    )
    try:
        import time
        time.sleep(0.3)
        body = json.dumps({
            "messages": [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "file://x"}}]}],
        }).encode()
        try:
            urllib.request.urlopen(
                urllib.request.Request(
                    f"http://127.0.0.1:{door_port}/v1/chat/completions",
                    data=body,
                    headers={"Content-Type": "application/json"},
                ),
                timeout=3,
            )
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            assert b"unsupported multimodal" in exc.read()
        else:
            raise AssertionError("expected 400 for video content")
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def main(argv: list[str]) -> int:
    core = argv[1] if len(argv) > 1 else os.environ.get("SPLICE_CORE_BIN", "")
    if not core:
        guess = Path(__file__).resolve().parent / "splice-core" / "zig-out" / "bin" / "splice-core"
        core = str(guess) if guess.is_file() else ""
    if not core or not os.path.isfile(core):
        print("skip: no splice-core binary", file=sys.stderr)
        return 0
    test_unconfigured_image_errors(core)
    test_unsupported_video_errors(core)
    test_handoff_preserves_body_and_streams(core)
    test_truncated_upstream_sse_reports_error(core)
    print("strata vision handoff tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
