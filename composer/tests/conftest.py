"""Composer unit tests never touch a live resolver: endpoint URLs and peer names in fixtures are loopback
literals or invented names, and a real gethostbyname on an invented name waits out a DNS timeout per call —
that alone made the suite take ~70 s. _resolve_host already answers IP literals and local names without DNS,
so the only live calls left are invented non-local names; this stub makes them fail fast like an NXDOMAIN
instead of waiting on a network the test does not need. Tests that must exercise the resolver seam itself
monkeypatch hccomposer.service._resolve_host or socket.gethostbyname per-test."""
import socket

import pytest


@pytest.fixture(autouse=True)
def _no_live_dns(monkeypatch):
    def refused(name, *args, **kwargs):
        raise OSError(f"unit tests do not resolve {name!r} over live DNS")

    monkeypatch.setattr(socket, "gethostbyname", refused)
