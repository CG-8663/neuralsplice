"""R4ZZ3/Augur discovery, header/session adapter, and SSE passthrough tests."""

from __future__ import annotations

import json
import threading
import time
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from hccomposer import augur, discovery
from hccomposer.splice_server import Splice


def NOW() -> datetime:
    return datetime(2026, 1, 2, tzinfo=UTC)


def test_augur_port_is_watched_and_advertised():
    assert augur.DEFAULT_PORT == 30255
    assert discovery.ENGINE_PORTS["augur"] == (30255,)
    assert "http://127.0.0.1:30255" in discovery.default_endpoint_urls()


def test_parse_augur_headers_extracts_prefixed_headers_and_json():
    headers = {
        "Content-Type": "application/json",
        "X-Augur-Engine": "r4zz3-augur",
        "X-Augur-Version": "0.9.1",
        "x-augur-session-id": "sess-123",
        "x-augur-telemetry": '{"queue_depth": 2, "draft_accept_rate": 0.5}',
    }
    parsed = augur.parse_augur_headers(headers)
    assert parsed == {
        "engine": "r4zz3-augur",
        "version": "0.9.1",
        "session_id": "sess-123",
        "telemetry": {"queue_depth": 2, "draft_accept_rate": 0.5},
    }


def test_parse_augur_telemetry_handles_mapping_json_and_garbage():
    assert augur.parse_augur_telemetry({"queue_depth": 1}) == {"queue_depth": 1}
    assert augur.parse_augur_telemetry(
        {"augur_telemetry": '{"requests_total": 7}'}
    ) == {"requests_total": 7}
    assert augur.parse_augur_telemetry("{not json") == {}
    assert augur.parse_augur_telemetry(None) == {}


def test_ready_and_models_fingerprints():
    assert augur.is_augur_ready({
        "ready": True, "version": "1.0", "model": "r4zz3-qwen",
        "augur_telemetry": {"queue_depth": 0},
    })
    assert augur.is_augur_ready({"engine": "R4ZZ3/Augur", "status": "ready"})
    assert augur.is_augur_ready({"augur_queue_depth": 0})
    assert not augur.is_augur_ready({"status": "ok"})
    assert not augur.is_augur_ready({"status": "ready", "model": "m"})  # no version/ready marker


def test_ready_requires_an_explicit_augur_marker():
    # A generic readiness shape is not augur: discovery probes augur before
    # mtplx/strata/tensorfold/yasakani, so a plain {"ready", "version",
    # "model"} object from any other engine must not be hijacked.
    assert not augur.is_augur_ready({
        "ready": True, "version": "1.0", "model": "some-model"})
    assert not augur.is_augur_ready({
        "status": "ready", "version": "1.0", "model": "some-model"})
    assert not augur.is_augur_ready({
        "status": "healthy", "version": "1.0", "model": "some-model"})
    # The same shapes classify once an explicit marker is present.
    assert augur.is_augur_ready({
        "ready": True, "version": "1.0", "model": "r4zz3-qwen",
        "product": "r4zz3"})
    assert augur.is_augur_ready({
        "status": "ok", "version": "1.0", "model": "m",
        "service": "augur"})
    assert augur.is_augur_ready({
        "ready": True, "augur_telemetry": {"queue_depth": 2}})
    assert augur.is_augur_models_reply({
        "object": "list",
        "data": [{"id": "r4zz3-qwen", "owned_by": "augur"}],
    })
    assert not augur.is_augur_models_reply({"data": [{"id": "plain-model"}]})


def test_probe_capabilities_collects_headers_and_telemetry():
    def get_json(url: str, timeout_s: float):
        if url.endswith("/ready"):
            return {
                "status": "ready",
                "engine": "augur",
                "version": "0.9.1",
                "model": "r4zz3-qwen",
                "augur_telemetry": {"queue_depth": 1, "draft_accept_rate": 0.42},
            }
        if url.endswith("/v1/models"):
            return {"data": [{"id": "r4zz3-qwen", "owned_by": "augur"}]}
        raise OSError("not found")

    def get_headers(url: str, timeout_s: float):
        if url.endswith("/ready"):
            return {
                "x-augur-engine": "augur",
                "x-augur-version": "0.9.1",
                "x-augur-session-id": "boot-session",
            }
        return {}

    caps = augur.probe_capabilities(
        "http://127.0.0.1:30255", get_json=get_json,
        get_headers=get_headers, timeout_s=1.0,
    )
    assert caps.probed is True
    assert caps.ready is True
    assert caps.status == "ready"
    assert caps.engine == "augur"
    assert caps.version == "0.9.1"
    assert caps.model_id == "r4zz3-qwen"
    assert caps.headers["session_id"] == "boot-session"
    assert caps.telemetry == {"queue_depth": 1, "draft_accept_rate": 0.42}
    assert caps.session_header == "x-session-id"

    restored = augur.AugurCapabilities.from_dict(caps.as_dict())
    assert restored == caps


def test_probe_capabilities_fails_open_on_dead_endpoint():
    def dead(url: str, timeout_s: float):
        raise OSError("connection refused")

    caps = augur.probe_capabilities(
        "http://127.0.0.1:1", get_json=dead, get_headers=dead, timeout_s=0.1
    )
    assert caps.probed is False
    assert caps.headers == {} and caps.telemetry == {}


def test_forward_session_headers_is_case_insensitive_and_filters_others():
    incoming = {"X-Session-Id": " sess-42 ", "Authorization": "Bearer secret"}
    assert augur.forward_session_headers(incoming) == {"x-session-id": "sess-42"}
    assert augur.forward_session_headers({"x-session-id": "   "}) == {}
    assert augur.extract_session_id([("X-SESSION-ID", "pair-9")]) == "pair-9"
    merged = augur.request_headers(
        incoming, base={"Content-Type": "application/json"}
    )
    assert merged == {"Content-Type": "application/json", "x-session-id": "sess-42"}


def test_sse_keepalive_comments_pass_through_cleanly():
    stream = [
        b": keep-alive\n",
        b"\n",
        b'data: {"choices":[{"delta":{"content":"hi"}}]}\n',
        b"\n",
        b": keep-alive\r\n",
        b"data: [DONE]\n",
    ]
    assert augur.is_sse_comment(stream[0])
    assert augur.is_keepalive_comment(stream[0])
    assert not augur.is_sse_comment(stream[2])
    assert augur.sse_comment_frame(stream[0]) == ": keep-alive\n\n"
    assert list(augur.iter_sse_lines(stream)) == [
        ": keep-alive\n",
        "\n",
        'data: {"choices":[{"delta":{"content":"hi"}}]}\n',
        "\n",
        ": keep-alive\n",
        "data: [DONE]\n",
    ]
    sent: list[str] = []
    augur.relay_sse(stream, sent.append)
    assert sent[:2] == [": keep-alive\n", "\n"]
    assert ": keep-alive\n" in sent

    events = list(augur.iter_sse_events(stream))
    assert [e.kind for e in events if e.kind == "comment"] == ["comment", "comment"]
    assert events[0].comment == "keep-alive"
    data_events = [e for e in events if e.kind == "data"]
    assert data_events[0].data == '{"choices":[{"delta":{"content":"hi"}}]}'
    assert data_events[-1].data == "[DONE]"


def _augur_server(recorded_headers: list[dict[str, str]] | None = None):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/v1/models":
                self._json({"data": [{"id": "r4zz3-qwen", "owned_by": "augur"}]})
                return
            if self.path == "/ready":
                self._json(
                    {
                        "status": "ready",
                        "engine": "augur",
                        "version": "0.9.1",
                        "model": "r4zz3-qwen",
                        "augur_telemetry": {"queue_depth": 1},
                    },
                    extra_headers={
                        "x-augur-engine": "augur",
                        "x-augur-version": "0.9.1",
                        "x-augur-session-id": "probe-session",
                    },
                )
                return
            self.send_error(404)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                self.rfile.read(length)
            if self.path == "/tokenize":
                self._json({"tokens": [1, 2, 3]})
                return
            if self.path == "/v1/chat/completions":
                if recorded_headers is not None:
                    recorded_headers.append({
                        key.lower(): value for key, value in self.headers.items()
                    })
                data = (
                    b": keep-alive\n\n"
                    b'data: {"id":"chatcmpl-a","object":"chat.completion.chunk",'
                    b'"choices":[{"index":0,"delta":{"content":"hi"},'
                    b'"finish_reason":null}]}\n\n'
                    b": keep-alive\n\n"
                    b'data: {"id":"chatcmpl-a","object":"chat.completion.chunk",'
                    b'"choices":[{"index":0,"delta":{},'
                    b'"finish_reason":"stop"}]}\n\n'
                    b"data: [DONE]\n\n"
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_error(404)

        def _json(self, payload: Any, extra_headers: dict[str, str] | None = None) -> None:
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for name, value in (extra_headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_discovery_probes_augur_port_and_ready_headers():
    for url in _augur_server():
        engine = discovery.probe_endpoint(
            url, clock=time.perf_counter, now=NOW,
        )
    assert engine.family == "augur"
    assert engine.healthy and engine.models == ("r4zz3-qwen",)
    assert engine.capabilities is not None
    caps = engine.capabilities
    assert caps["probed"] is True
    assert caps["ready"] is True
    assert caps["engine"] == "augur"
    assert caps["version"] == "0.9.1"
    assert caps["headers"]["session_id"] == "probe-session"
    assert caps["telemetry"]["queue_depth"] == 1


def test_discovery_detects_augur_from_x_augur_headers_only():
    def get_json(url: str, timeout_s: float):
        if url.endswith("/v1/models"):
            return {"data": [{"id": "plain-model"}]}
        return {}

    def get_headers(url: str, timeout_s: float):
        if url.endswith("/ready"):
            return {"x-augur-version": "1.2.3", "x-augur-engine": "augur"}
        return {}

    engine = discovery.probe_endpoint(
        "http://127.0.0.1:30255", get=get_json, get_headers=get_headers,
        clock=lambda: 0.0, now=NOW,
    )
    assert engine.family == "augur"
    assert engine.capabilities is not None
    assert engine.capabilities["probed"] is True
    assert engine.capabilities["version"] == "1.2.3"


def test_splice_forwards_session_header_and_passes_keepalive_comments():
    recorded: list[dict[str, str]] = []
    for url in _augur_server(recorded):
        class _Router:
            def uses_handoff(self, model: str) -> bool:
                return False

        splice = Splice(_Router())
        splice._passthrough_engine = lambda body: (url, "r4zz3-qwen", {
            "mode": "single:augur", "estimate_s": {"ttft": 0.0, "total": 0.0},
        })
        sent: list[str] = []
        body = {
            "model": "augur-model",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "tool", "tool_call_id": "c1", "content": "ok"},
            ],
            "stream": True,
            "max_tokens": 4,
        }
        splice.stream(body, sent.append, headers={"X-Session-Id": "sess-77"})
    assert recorded and recorded[0].get("x-session-id") == "sess-77"
    assert ": keep-alive\n\n" in sent
    assert sent[-1] == "data: [DONE]\n\n"
    assert any('"content": "hi"' in frame or '"content":"hi"' in frame for frame in sent)
