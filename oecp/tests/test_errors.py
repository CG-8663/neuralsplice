"""End-to-end tests for all 12 canonical OECP-1 status/error codes (SPEC.md section 2)."""

from __future__ import annotations

import json
import re
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fake_engine import FakeUpstream, http_json

import oecp
from oecp.adapter import AdapterState, OecpHandler, _error_payload
from oecp.errors import (
    ALL_STATUS_CODES,
    NAME_TO_STATUS,
    OECP_ERR_BUSY,
    OECP_ERR_CAPACITY,
    OECP_ERR_CARRIER_MISMATCH,
    OECP_ERR_EXACTNESS_LIMIT,
    OECP_ERR_INTEGRITY,
    OECP_ERR_INTERNAL,
    OECP_ERR_INVALID_ARG,
    OECP_ERR_ROLLBACK_RANGE,
    OECP_ERR_STATE_FORMAT,
    OECP_ERR_UNSUPPORTED,
    OECP_ERR_VOCAB_MISMATCH,
    OECP_OK,
    STATUS_DESCRIPTIONS,
    STATUS_HTTP_CODES,
    STATUS_NAMES,
    OecpError,
    OecpStatus,
    error_payload,
    parse_error_payload,
    raise_for_status,
    status_from_code,
    status_from_name,
    status_http_code,
)

EXPECTED_SPEC_CODES = [
    (0, "OECP_OK", OECP_OK),
    (1, "OECP_ERR_UNSUPPORTED", OECP_ERR_UNSUPPORTED),
    (2, "OECP_ERR_INVALID_ARG", OECP_ERR_INVALID_ARG),
    (3, "OECP_ERR_VOCAB_MISMATCH", OECP_ERR_VOCAB_MISMATCH),
    (4, "OECP_ERR_EXACTNESS_LIMIT", OECP_ERR_EXACTNESS_LIMIT),
    (5, "OECP_ERR_ROLLBACK_RANGE", OECP_ERR_ROLLBACK_RANGE),
    (6, "OECP_ERR_STATE_FORMAT", OECP_ERR_STATE_FORMAT),
    (7, "OECP_ERR_INTEGRITY", OECP_ERR_INTEGRITY),
    (8, "OECP_ERR_CARRIER_MISMATCH", OECP_ERR_CARRIER_MISMATCH),
    (9, "OECP_ERR_CAPACITY", OECP_ERR_CAPACITY),
    (10, "OECP_ERR_BUSY", OECP_ERR_BUSY),
    (11, "OECP_ERR_INTERNAL", OECP_ERR_INTERNAL),
]


def test_all_12_codes_match_normative_spec_table():
    assert len(ALL_STATUS_CODES) == 12
    assert len(OecpStatus) == 12

    spec_path = Path(__file__).resolve().parents[2] / "docs/standard/SPEC.md"
    spec_text = spec_path.read_text(encoding="utf-8")
    section2 = spec_text.split("## 2. Canonical Error Model", 1)[1].split("## 3.", 1)[0]
    spec_rows = re.findall(r"\|\s*`(\d+)`\s*\|\s*`(OECP_[A-Z_]+)`\s*\|", section2)
    assert [(int(c), name) for c, name in spec_rows] == [(c, name) for c, name, _ in EXPECTED_SPEC_CODES]


@pytest.mark.parametrize(("code", "name", "const"), EXPECTED_SPEC_CODES)
def test_each_status_code_roundtrip(code: int, name: str, const: OecpStatus):
    assert int(const) == code
    assert const.name == name
    assert getattr(oecp, name) is const
    assert STATUS_NAMES[code] == name
    assert NAME_TO_STATUS[name] is const
    assert status_from_code(code) is const
    assert status_from_name(name) is const
    assert const in STATUS_DESCRIPTIONS
    assert STATUS_DESCRIPTIONS[const]
    assert status_http_code(code) == STATUS_HTTP_CODES[const]

    raw = error_payload(code, f"msg-{code}")
    doc = json.loads(raw)
    assert doc == {"error": {"code": code, "name": name, "message": f"msg-{code}"}}
    assert _error_payload(code, name, f"msg-{code}") == raw

    if code == 0:
        assert raise_for_status(code, "ok") is None
        with pytest.raises(ValueError, match="OECP_OK"):
            OecpError(code)
        with pytest.raises(OecpError) as exc_info:
            parse_error_payload(doc)
        assert exc_info.value.code is OECP_ERR_INTEGRITY
    else:
        err = OecpError(const, f"detail-{code}")
        assert err.code is const
        assert err.name == name
        assert err.message == f"detail-{code}"
        parsed = parse_error_payload(json.loads(err.to_json_bytes()))
        assert parsed.code is const
        assert parsed.name == name
        assert parsed.message == f"detail-{code}"
        with pytest.raises(OecpError) as exc_info:
            raise_for_status(code, f"raised-{code}")
        assert exc_info.value.code is const
        assert exc_info.value.name == name


def test_unknown_and_mismatched_error_codes_fail_closed():
    for bad in (-1, 12, 99, True, False, "1"):
        with pytest.raises(ValueError):
            status_from_code(bad)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        status_from_name("OECP_ERR_DOES_NOT_EXIST")

    with pytest.raises(ValueError, match="disagrees"):
        error_payload(OECP_ERR_CAPACITY, "bad", name="OECP_ERR_BUSY")

    with pytest.raises(OecpError) as exc_info:
        raise_for_status(42, "mystery")
    assert exc_info.value.code is OECP_ERR_INTEGRITY

    with pytest.raises(OecpError) as exc_info:
        parse_error_payload({"error": {"code": 2, "name": "OECP_ERR_BUSY", "message": "mismatch"}})
    assert exc_info.value.code is OECP_ERR_INTEGRITY

    with pytest.raises(OecpError) as exc_info:
        parse_error_payload({"error": {"code": 99, "name": "OECP_ERR_UNKNOWN", "message": "bad"}})
    assert exc_info.value.code is OECP_ERR_INTEGRITY


def test_adapter_emits_all_11_error_codes_end_to_end():
    """Verify OecpHandler._route translates every OECP_ERR_* into its canonical HTTP + JSON error."""
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstream)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    u_host, u_port = upstream.server_address[:2]

    class ErrorProbeHandler(OecpHandler):
        def _proxy(self) -> None:
            path = self._path()
            if path.startswith("/test-error/"):
                code = int(path.rsplit("/", 1)[-1])
                raise OecpError(code, f"triggered-{code}")
            super()._proxy()

    state = AdapterState(f"http://{u_host}:{u_port}", "fake-engine", None, {})
    server = ThreadingHTTPServer(("127.0.0.1", 0), ErrorProbeHandler)
    server.state = state  # type: ignore[attr-defined]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address[:2]
    base = f"http://{host}:{port}"

    try:
        for code, name, const in EXPECTED_SPEC_CODES:
            if code == 0:
                continue
            status, body = http_json(f"{base}/test-error/{code}")
            assert status == STATUS_HTTP_CODES[const]
            assert body == {"error": {"code": code, "name": name, "message": f"triggered-{code}"}}
            parsed = parse_error_payload(body)
            assert parsed.code is const
    finally:
        server.shutdown()
        upstream.shutdown()
