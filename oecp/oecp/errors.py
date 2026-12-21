"""OECP-1.0 canonical error model (docs/standard/SPEC.md section 2).

Every OECP-1 binding (HTTP, binary UDS, cxl_shm/SHM, and C99 ABI) uses the
exact same 12 integer status codes (0..11) and symbolic names.
"""

from __future__ import annotations

import json
from enum import IntEnum
from typing import Any


class OecpStatus(IntEnum):
    """Canonical OECP-1 status codes (SPEC.md section 2 & section 7.1)."""

    OECP_OK = 0
    OECP_ERR_UNSUPPORTED = 1
    OECP_ERR_INVALID_ARG = 2
    OECP_ERR_VOCAB_MISMATCH = 3
    OECP_ERR_EXACTNESS_LIMIT = 4
    OECP_ERR_ROLLBACK_RANGE = 5
    OECP_ERR_STATE_FORMAT = 6
    OECP_ERR_INTEGRITY = 7
    OECP_ERR_CARRIER_MISMATCH = 8
    OECP_ERR_CAPACITY = 9
    OECP_ERR_BUSY = 10
    OECP_ERR_INTERNAL = 11


OECP_OK = OecpStatus.OECP_OK
OECP_ERR_UNSUPPORTED = OecpStatus.OECP_ERR_UNSUPPORTED
OECP_ERR_INVALID_ARG = OecpStatus.OECP_ERR_INVALID_ARG
OECP_ERR_VOCAB_MISMATCH = OecpStatus.OECP_ERR_VOCAB_MISMATCH
OECP_ERR_EXACTNESS_LIMIT = OecpStatus.OECP_ERR_EXACTNESS_LIMIT
OECP_ERR_ROLLBACK_RANGE = OecpStatus.OECP_ERR_ROLLBACK_RANGE
OECP_ERR_STATE_FORMAT = OecpStatus.OECP_ERR_STATE_FORMAT
OECP_ERR_INTEGRITY = OecpStatus.OECP_ERR_INTEGRITY
OECP_ERR_CARRIER_MISMATCH = OecpStatus.OECP_ERR_CARRIER_MISMATCH
OECP_ERR_CAPACITY = OecpStatus.OECP_ERR_CAPACITY
OECP_ERR_BUSY = OecpStatus.OECP_ERR_BUSY
OECP_ERR_INTERNAL = OecpStatus.OECP_ERR_INTERNAL

ALL_STATUS_CODES: tuple[OecpStatus, ...] = tuple(OecpStatus)
STATUS_NAMES: dict[int, str] = {int(s): s.name for s in OecpStatus}
NAME_TO_STATUS: dict[str, OecpStatus] = {s.name: s for s in OecpStatus}

STATUS_DESCRIPTIONS: dict[OecpStatus, str] = {
    OECP_OK: "Operation succeeded.",
    OECP_ERR_UNSUPPORTED: "Operation, tier, or flag is not supported for this engine or loaded model.",
    OECP_ERR_INVALID_ARG: "Malformed request, unknown model/session, invalid shape, or out-of-bounds parameter.",
    OECP_ERR_VOCAB_MISMATCH: "Caller vocab_fingerprint disagrees with the loaded model's tokenizer.",
    OECP_ERR_EXACTNESS_LIMIT: "Requested verify width exceeds greedy_batched_exact_max_width without ALLOW_INEXACT.",
    OECP_ERR_ROLLBACK_RANGE: "Requested keep_pos cannot be restored exactly.",
    OECP_ERR_STATE_FORMAT: "Incompatible KV/state descriptor or transport layout.",
    OECP_ERR_INTEGRITY: "CRC-32 / SHA-256 digest mismatch, bad magic, sequence gap, or truncated frame.",
    OECP_ERR_CARRIER_MISMATCH: "Level 3 activation carrier layout or width does not match peer stage.",
    OECP_ERR_CAPACITY: "Context length, slot limit, memory admission budget, or frame size budget exceeded.",
    OECP_ERR_BUSY: "Session or single-flight engine resource is currently busy; safe to retry.",
    OECP_ERR_INTERNAL: "Engine runtime or device fault; session state is undefined and must be reset or closed.",
}

# HTTP control-plane status mapping (SPEC.md section 2: 400, 404, 409, 422, 501, 503).
STATUS_HTTP_CODES: dict[OecpStatus, int] = {
    OECP_OK: 200,
    OECP_ERR_UNSUPPORTED: 501,
    OECP_ERR_INVALID_ARG: 400,
    OECP_ERR_VOCAB_MISMATCH: 422,
    OECP_ERR_EXACTNESS_LIMIT: 422,
    OECP_ERR_ROLLBACK_RANGE: 409,
    OECP_ERR_STATE_FORMAT: 422,
    OECP_ERR_INTEGRITY: 400,
    OECP_ERR_CARRIER_MISMATCH: 422,
    OECP_ERR_CAPACITY: 503,
    OECP_ERR_BUSY: 503,
    OECP_ERR_INTERNAL: 503,
}


def status_from_code(code: int) -> OecpStatus:
    """Validate and convert an integer status code into OecpStatus."""
    if isinstance(code, bool) or not isinstance(code, int):
        raise ValueError(f"OECP status code must be an int, got {type(code).__name__}")
    try:
        return OecpStatus(code)
    except ValueError as exc:
        raise ValueError(f"Unknown OECP status code: {code}") from exc


def status_from_name(name: str) -> OecpStatus:
    """Convert a canonical symbolic status name (e.g. 'OECP_ERR_CAPACITY') to OecpStatus."""
    if not isinstance(name, str) or name not in NAME_TO_STATUS:
        raise ValueError(f"Unknown OECP status name: {name!r}")
    return NAME_TO_STATUS[name]


def status_http_code(code: int | OecpStatus) -> int:
    """Return the canonical HTTP status code for an OECP status."""
    return STATUS_HTTP_CODES[status_from_code(int(code))]


class OecpError(Exception):
    """Structured exception carrying a canonical OECP-1 status code."""

    def __init__(
        self,
        code: int | OecpStatus,
        message: str = "",
        *,
        http_status: int | None = None,
    ) -> None:
        self.code: OecpStatus = status_from_code(int(code))
        if self.code == OECP_OK:
            raise ValueError("OecpError cannot be constructed with OECP_OK (0)")
        self.name: str = self.code.name
        self.message: str = message or STATUS_DESCRIPTIONS[self.code]
        self.http_status: int = STATUS_HTTP_CODES[self.code] if http_status is None else http_status
        super().__init__(f"{self.name} ({int(self.code)}): {self.message}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": {
                "code": int(self.code),
                "name": self.name,
                "message": self.message,
            }
        }

    def to_json_bytes(self) -> bytes:
        return json.dumps(self.to_dict()).encode("utf-8")


def error_payload(code: int | OecpStatus, message: str, name: str | None = None) -> bytes:
    """Serialize an OECP-1 HTTP error body matching SPEC.md section 2."""
    status = status_from_code(int(code))
    canonical_name = status.name
    if name is not None and name != canonical_name:
        raise ValueError(f"OECP error name {name!r} disagrees with code {int(status)} ({canonical_name})")
    return json.dumps({"error": {"code": int(status), "name": canonical_name, "message": message}}).encode("utf-8")


def parse_error_payload(data: dict[str, Any]) -> OecpError:
    """Parse a JSON HTTP error payload into an OecpError, rejecting mismatched/unknown codes."""
    if not isinstance(data, dict) or not isinstance(data.get("error"), dict):
        raise OecpError(OECP_ERR_INTEGRITY, "missing or malformed OECP error object")
    err = data["error"]
    raw_code = err.get("code")
    raw_name = err.get("name")
    raw_msg = err.get("message", "")
    try:
        status = status_from_code(raw_code)
    except ValueError as exc:
        raise OecpError(OECP_ERR_INTEGRITY, str(exc)) from exc
    if status == OECP_OK:
        raise OecpError(OECP_ERR_INTEGRITY, "error payload carried OECP_OK (0)")
    if raw_name != status.name:
        raise OecpError(
            OECP_ERR_INTEGRITY,
            f"error payload name {raw_name!r} disagrees with code {int(status)} ({status.name})",
        )
    if not isinstance(raw_msg, str):
        raise OecpError(OECP_ERR_INTEGRITY, "error payload message must be a string")
    return OecpError(status, raw_msg)


def raise_for_status(code: int, message: str = "") -> None:
    """Raise OecpError for any non-zero status; unknown codes raise OECP_ERR_INTEGRITY."""
    try:
        status = status_from_code(code)
    except ValueError as exc:
        raise OecpError(OECP_ERR_INTEGRITY, str(exc)) from exc
    if status != OECP_OK:
        raise OecpError(status, message)
