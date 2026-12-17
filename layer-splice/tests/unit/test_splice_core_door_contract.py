"""End-to-end splice-core startup contract for the door argv the CLI builds.

The CLI's managed gate (splice_cli.main) exists to say BEFORE anything loads
what splice-core refuses at startup: --managed-decode replaces the drafter,
component arms, metacontroller and alt-target (native/splice-core/src/main.zig,
"the worker owns the drafter: a second one would only desync"). These tests
boot the real binary with the exact flag pairs, so the CLI gate can never
drift away from the door's actual contract the way the adaptive relaxation
on agent/rsi-links did.

Skipped unless a splice-core binary is found (SPLICE_CORE_BIN, PATH, or the
repo build at layer-splice/native/splice-core/zig-out/bin/splice-core).

Author-Model: local/selfforge-35b
"""
import socket
import subprocess

import pytest

from layersplice import splice_cli

CORE = splice_cli.find_splice_core()
pytestmark = pytest.mark.skipif(CORE is None, reason="no splice-core binary built")


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _core_args(meta: str) -> list:
    return [
        CORE, "serve",
        "--session", "door-contract",
        "--in", "w2d", "--out", "d2w",
        "--chans", "d2w:u32:1x64;w2d:fp32:1x64",
        "--listen", f"127.0.0.1:{_free_port()}",
        "--model", "m", "--engine", "llamacpp",
        "--metacontroller", meta,
        "--managed-decode",
    ]


def test_managed_decode_refuses_an_active_metacontroller():
    """The pair the relaxed CLI gate used to emit dies at startup, not after load."""
    p = subprocess.run(_core_args("adaptive"), capture_output=True, text=True, timeout=30)
    assert p.returncode == 1
    assert "--managed-decode replaces" in (p.stdout + p.stderr)


def test_managed_decode_starts_with_metacontroller_off():
    """The argv the current gate builds actually boots the door: the contract
    check passes and serve runs (bounded by the timeout below)."""
    p = subprocess.Popen(_core_args("off"), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    try:
        # Give the door a moment to pass the contract check; any refusal
        # exits(1) immediately, while a started door blocks in serve().
        try:
            rc = p.wait(timeout=3)
        except subprocess.TimeoutExpired:
            rc = None
        assert rc is None, f"door exited early rc={rc}"
    finally:
        p.terminate()
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
