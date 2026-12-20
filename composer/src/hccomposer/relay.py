"""The slot relay serves a llama-server's --slot-save-path to a router on another host.

GET /slots/<name> sends a composer slot file once: the request that renames the file sends it, and a request that
finds it gone gets 404. The relay serves no other file, and on every slot request it deletes composer slot files
older than STALE_S, which covers a router that saved a slot and never fetched it. Slot files hold prompt-derived
state, so the relay answers only loopback peers and the addresses it was told to allow (403 for any other); bound
to an address that is not loopback, it refuses to start without an allowed peer.
"""

import ipaddress
import json
import os
import re
import shutil
import time
import uuid
from collections.abc import Collection, Mapping
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

from .http_limits import LimitedServer

NAME = re.compile(r"composer-[0-9a-f]{32}\.bin")
STALE_S = 600.0


def _sweep(slot_dir: Path, now: float) -> None:
    for path in slot_dir.glob("composer-*"):
        claimed = re.fullmatch(r"composer-[0-9a-f]{32}\.claimed-[0-9a-f]{32}", path.name)
        if not claimed and not NAME.fullmatch(path.name):
            continue
        try:
            if now - path.stat().st_mtime > STALE_S:
                path.unlink(missing_ok=True)
        except FileNotFoundError:
            pass  # a concurrent request took it
        except PermissionError:
            if not claimed:
                raise
            # Windows can still have a slow transfer open. Retry on the next sweep.


def _address(text: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    address = ipaddress.ip_address(text)
    return getattr(address, "ipv4_mapped", None) or address


def _loopback(host: str) -> bool:
    try:
        return _address(host).is_loopback
    except ValueError:  # a host name: only localhost is known to stay on this machine
        return host == "localhost"


def make_relay(slot_dir: Path, bind: str, port: int, allow: Collection[str] = ()) -> LimitedServer:
    peers = frozenset(_address(peer) for peer in allow)
    if not peers and not _loopback(bind):
        raise ValueError(f"a slot relay bound to {bind!r} needs an allowed peer, such as the router's address")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            peer = _address(self.client_address[0])
            if not (peer.is_loopback or peer in peers):
                self._json(403, {"error": f"peer {peer} is not allowed"})
                return
            if self.path == "/health":
                self._json(200, {"status": "ok"})
                return
            name = self.path.removeprefix("/slots/")
            if not NAME.fullmatch(name):
                self._json(404, {"error": f"no route for {self.path}"})
                return
            _sweep(slot_dir, time.time())
            path = slot_dir / name
            claimed = path.with_suffix(f".claimed-{uuid.uuid4().hex}")
            with ExitStack() as stack:
                try:
                    path.rename(claimed)
                    stack.callback(claimed.unlink, missing_ok=True)
                    file = stack.enter_context(claimed.open("rb"))
                except FileNotFoundError:
                    self._json(404, {"error": f"no slot file {name}"})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(os.fstat(file.fileno()).st_size))
                self.end_headers()
                shutil.copyfileobj(file, self.wfile, 1 << 22)

        def _json(self, status: int, payload: Mapping[str, Any]) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: object) -> None:
            pass

    return LimitedServer((bind, port), Handler)
