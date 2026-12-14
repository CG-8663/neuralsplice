"""Length-prefixed frame transport over TCP or Unix-domain sockets.

Wire form of one frame: u32 total length, then the 32-byte SF1 header
plus payload (see protocol.py). The same codec serves 1GbE/10GbE/100GbE
TCP and same-SoC Unix sockets; only the endpoint string differs.

Server binds are awaited: `bind_unix`/`bind_tcp` return a bound
`asyncio.Server`, so callers never poll socket files or sleep to wait
for readiness. Simulated-latency runs use `SimulatedDelay` with a
virtual clock (see tests), never real sleeps.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from .protocol import MAX_STEP_BYTES, ProtocolError

_LENGTH: int = 4
_MAX_FRAME: int = _LENGTH + 32 + MAX_STEP_BYTES


async def send_frame(writer: asyncio.StreamWriter, frame: bytes) -> None:
    if len(frame) > _MAX_FRAME:
        raise ProtocolError(f"frame {len(frame)} B exceeds transport maximum {_MAX_FRAME} B")
    writer.write(len(frame).to_bytes(_LENGTH, "little") + frame)
    await writer.drain()


async def read_frame(reader: asyncio.StreamReader, timeout: float | None = None) -> bytes:
    async def _read() -> bytes:
        raw_len = await reader.readexactly(_LENGTH)
        length = int.from_bytes(raw_len, "little")
        if length > _MAX_FRAME:
            raise ProtocolError(f"announced frame {length} B exceeds transport maximum {_MAX_FRAME} B")
        return await reader.readexactly(length)

    if timeout is None:
        return await _read()
    return await asyncio.wait_for(_read(), timeout)


async def bind_unix(path: Path | str, handler) -> asyncio.Server:
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    parent = path.parent.stat()
    if parent.st_uid != os.getuid() or parent.st_mode & 0o077:
        raise PermissionError("SF1 needs an owner-only socket directory")
    if os.path.lexists(path):
        raise FileExistsError(path)
    return await asyncio.start_unix_server(handler, path=str(path))


async def bind_tcp(host: str, port: int, handler) -> asyncio.Server:
    return await asyncio.start_server(handler, host=host, port=port)


async def connect_unix(path: Path | str) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    return await asyncio.open_unix_connection(str(path))


async def connect_tcp(host: str, port: int) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    return await asyncio.open_connection(host, port)
