"""Bound concurrent handlers and frame reads before dispatching inference."""
import json
import threading
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_BODY = 64 << 20


class BoundedThreads:
    def __init__(self, *args, **kwargs):
        self._slots = threading.BoundedSemaphore(32)
        super().__init__(*args, **kwargs)

    def process_request(self, request, client_address):
        if not self._slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()


class LimitedServer(BoundedThreads, ThreadingHTTPServer):
    pass


class LimitedHandler(BaseHTTPRequestHandler):
    timeout = 30

    def read_object(self, error):
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or "Transfer-Encoding" in self.headers:
            raise error(400, "one Content-Length required")
        n = lengths[0]
        if not (len(n) <= 8 and n.isascii() and n.isdigit() and 0 < int(n) <= MAX_BODY):
            raise error(413 if n.isdigit() else 400, "invalid body length")
        data = self.rfile.read(int(n))
        if len(data) != int(n):
            raise error(400, "incomplete body")
        try:
            body = json.loads(data)
        except (ValueError, RecursionError) as exc:
            raise error(400, "the request body is not JSON") from exc
        if not isinstance(body, dict):
            raise error(400, "the request body must be a JSON object")
        for key, kind in (("model", str), ("stream", bool)):
            if key in body and not isinstance(body[key], kind):
                raise error(400, "model must be a string" if key == "model" else f"invalid {key}")
        if body.get("stream_options") is not None and not isinstance(body["stream_options"], Mapping):
            raise error(400, "invalid stream_options")
        if "messages" in body and not (isinstance(body["messages"], list) and body["messages"]
                                       and all(isinstance(m, dict) for m in body["messages"])):
            raise error(400, "invalid messages")
        budget = body.get("max_tokens", 16)
        if type(budget) is not int or not 0 < budget <= 1 << 20:
            raise error(400, "invalid max_tokens")
        return body
