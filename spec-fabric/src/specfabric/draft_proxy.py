"""SF1-framed persistent draft proxy.

Sits next to llama-server on the draft host. Accepts one SF1 TCP
connection, reads draft requests (context tail + depth), serves them
from llama-server over a single persistent localhost HTTP connection,
and answers with the standard SF1 DraftStep frame. This removes the
per-step HTTP/JSON round trip from the LAN leg — the wire protocol
already speaks compact binary framing.
"""

from __future__ import annotations

import http.client
import json
import socket
import struct
import sys

from .adapters import LlamaCppDraft
from .protocol import (
    MAX_STEP_BYTES,
    ProtocolError,
    decode_frame,
    encode_draft_step,
    encode_frame,
)
from .protocol import _pack_tokens, _unpack_tokens

FLAG_DRAFT_REQUEST = 0x0002
_U32 = struct.Struct("<I")


def encode_draft_request(step_id: int, tail: list[int], depth: int) -> bytes:
    payload = _pack_tokens(tuple(tail)) + _U32.pack(depth)
    body = encode_frame(step_id, FLAG_DRAFT_REQUEST, payload)
    return len(body).to_bytes(4, "little") + body


def decode_draft_request(raw: bytes) -> tuple[int, list[int], int]:
    _version, flags, step_id, payload = decode_frame(raw)
    if not flags & FLAG_DRAFT_REQUEST:
        raise ProtocolError("not a draft request frame")
    tokens = list(_unpack_tokens(payload[:-4]))
    (depth,) = _U32.unpack_from(payload, len(payload) - 4)
    return step_id, tokens, depth


def _read_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ProtocolError("connection closed mid-frame")
        buf.extend(chunk)
    return bytes(buf)


class _LocalLlama:
    """One persistent HTTP connection to the local llama-server."""

    def __init__(self, port: int) -> None:
        self._port = port
        self._conn: http.client.HTTPConnection | None = None

    def complete(self, body: bytes) -> dict:
        if self._conn is None:
            self._conn = http.client.HTTPConnection("127.0.0.1", self._port, timeout=120)
        self._conn.request(
            "POST", "/completion", body=body, headers={"Content-Type": "application/json"}
        )
        resp = self._conn.getresponse()
        payload = json.load(resp)
        return payload

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None


def _bind_problem(bind: str, peer: str) -> str:
    """Error text when the bind is unsafe, else "". The listener is AF_INET like
    sf1_verify, so IPv6 addresses are refused here rather than failing at bind().
    Loopback accepts any local client; a non-loopback listener is only allowed
    pinned to one trusted peer."""
    import ipaddress
    try:
        addr = ipaddress.ip_address(bind)
    except ValueError:
        return f"{bind!r} is not an IP address"
    if addr.version != 4:
        return f"{bind!r} is not an IPv4 address — the proxy listens on AF_INET"
    if peer:
        try:
            if ipaddress.ip_address(peer).version != 4:
                return f"peer {peer!r} is not an IPv4 address — the proxy listens on AF_INET"
        except ValueError:
            return f"peer {peer!r} is not an IP address"
    if not addr.is_loopback and not peer:
        return f"refusing to bind {bind} without a trusted --peer"
    return ""


def serve(listen_port: int, llama_port: int, draft: LlamaCppDraft, peer: str = "",
          bind: str = "127.0.0.1") -> None:
    problem = _bind_problem(bind, peer)
    if problem:
        raise SystemExit(f"draft proxy: {problem}")
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((bind, listen_port))
    srv.listen(1)
    print(f"draft proxy: listening on {bind}:{listen_port}, llama-server on {llama_port}", flush=True)
    llama = _LocalLlama(llama_port)
    while True:
        conn, addr = srv.accept()
        if peer and addr[0] != peer:
            print(f"draft proxy: refused peer {addr[0]} (trusted peer is {peer})", flush=True)
            conn.close()
            continue
        print(f"draft proxy: connection from {addr}", flush=True)
        try:
            while True:
                (blen,) = _U32.unpack(_read_exact(conn, 4))
                if blen < 32 or blen > 32 + MAX_STEP_BYTES:
                    raise ProtocolError(f"frame length {blen} outside the SF1 bound")
                step_id, tail, depth = decode_draft_request(_read_exact(conn, blen))
                payload = llama.complete(
                    json.dumps(
                        {
                            "prompt": tail,
                            "n_predict": depth,
                            "temperature": 0.0,
                            "n_probs": 16,
                            "cache_prompt": True,
                        }
                    ).encode()
                )
                probs = payload.get("completion_probabilities") or []
                tokens = tuple(int(e["id"]) for e in probs[:depth])
                if not tokens:
                    raise ProtocolError("draft engine produced no tokens")
                selected: list[float] = []
                tables: list[tuple[tuple[int, float], ...]] = []
                for entry in probs[: len(tokens)]:
                    table = draft._committed_table(entry)
                    drafted_id = int(entry["id"])
                    selected.append(next(lp for t, lp in table if t == drafted_id))
                    tables.append(table)
                step = draft.build_step(step_id, tokens, tuple(selected), tuple(tables))
                body = encode_draft_step(step)
                conn.sendall(len(body).to_bytes(4, "little") + body)
        except (ProtocolError, ConnectionError, OSError) as exc:
            print(f"draft proxy: session ended: {exc}", flush=True)
        finally:
            conn.close()


def main() -> None:
    args = sys.argv[1:]

    def flag(name: str) -> str:
        if name in args:
            i = args.index(name)
            if i + 1 >= len(args):
                raise SystemExit(f"draft proxy: {name} needs a value")
            value = args[i + 1]
            del args[i : i + 2]
            return value
        return ""

    peer_flag = flag("--peer")
    bind = flag("--bind") or "127.0.0.1"
    listen_port = int(args[0])
    llama_port = int(args[1])
    # The session fp is the shared canonical-vocab contract tag (the
    # verify side's value); the proxy only echoes it in DraftStep.
    fp = int(args[2], 16) if len(args) > 2 else 0
    n_vocab = int(args[3]) if len(args) > 3 else 151936
    peer = peer_flag or (args[4] if len(args) > 4 else "")  # only this peer may drive the proxy
    draft = LlamaCppDraft("proxy", n_vocab, fp)
    serve(listen_port, llama_port, draft, peer, bind)


if __name__ == "__main__":
    main()
