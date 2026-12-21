"""R4ZZ3/Augur discovery and HTTP adapter helpers (Workbook #225).

R4ZZ3/Augur is an OpenAI-compatible local inference engine that listens on
127.0.0.1:30255 by default. Its HTTP surface adds a few things the composer
uses for auto-discovery and request pass-through:

- ``GET /ready`` answers readiness JSON, usually carrying ``augur_telemetry``.
- Responses stamp ``x-augur-*`` headers with engine identity and telemetry.
- Requests may carry ``x-session-id`` for sticky session/prefix-cache lanes.
- Streaming replies may contain SSE comment heartbeats such as
  ``: keep-alive`` between data frames.

Every probe is optional and fails open: a 404, a keyed endpoint, or an older
build never raises out of discovery. The per-URL fingerprint is the /ready
schema, an x-augur-* response header, or augur_telemetry, never the port alone.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

GetJson = Callable[[str, float], Mapping[str, Any]]
GetHeaders = Callable[[str, float], Mapping[str, str]]

FAMILY = "augur"
DEFAULT_PORT = 30255
READY_PATH = "/ready"
MODELS_PATH = "/v1/models"
SESSION_HEADER = "x-session-id"
HEADER_PREFIX = "x-augur-"
TELEMETRY_KEY = "augur_telemetry"
KEEPALIVE_COMMENT = ": keep-alive"
PROBE_TIMEOUT_S = 2.0

_ENGINE_MARKERS = ("augur", "r4zz3")


def _default_get_json(url: str, timeout_s: float) -> Mapping[str, Any]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read())
    if not isinstance(body, Mapping):
        raise ValueError(f"{url} returned non-object JSON")
    return body


def _default_get_headers(url: str, timeout_s: float) -> Mapping[str, str]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return {str(name).lower(): str(value) for name, value in resp.headers.items()}


def _header_items(headers: Any) -> tuple[tuple[str, Any], ...]:
    """Normalize a headers mapping (including urllib's HTTPMessage) to pairs."""
    if headers is None:
        return ()
    items_method = getattr(headers, "items", None)
    if callable(items_method):
        try:
            return tuple((str(name), value) for name, value in items_method())
        except (AttributeError, TypeError, ValueError):
            pass
    pairs: list[tuple[str, Any]] = []
    try:
        iterator = iter(headers)
    except TypeError:
        return ()
    for entry in iterator:
        if isinstance(entry, (tuple, list)) and len(entry) == 2:
            pairs.append((str(entry[0]), entry[1]))
    return tuple(pairs)


def _mapping_get(mapping: Mapping[str, Any], key: str) -> Any:
    target = key.casefold()
    for name, value in mapping.items():
        if str(name).casefold() == target:
            return value
    return None


def _first_str(*values: Any) -> str | None:
    for value in values:
        if isinstance(value, str) and value.strip():
            return value
    return None


def _coerce_header_value(suffix: str, value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if suffix in {"telemetry", "stats", "metrics"} or text.startswith(("{", "[")):
        try:
            decoded = json.loads(text)
        except (TypeError, ValueError):
            return text
        if isinstance(decoded, (Mapping, list)):
            return decoded
    return text


def parse_augur_headers(headers: Any) -> dict[str, Any]:
    """Return the ``x-augur-*`` response headers keyed by snake_case suffix.

    ``x-augur-version`` becomes ``{"version": ...}`` and
    ``x-augur-session-id`` becomes ``{"session_id": ...}``. Telemetry-like
    header values (``x-augur-telemetry`` or any JSON object/array) are
    decoded rather than left as raw strings.
    """
    parsed: dict[str, Any] = {}
    for name, value in _header_items(headers):
        lowered = name.strip().lower()
        if not lowered.startswith(HEADER_PREFIX):
            continue
        suffix = lowered[len(HEADER_PREFIX):].strip().replace("_", "-")
        if not suffix:
            continue
        key = suffix.replace("-", "_")
        parsed[key] = _coerce_header_value(suffix, value)
    return parsed


def parse_augur_telemetry(value: Any) -> dict[str, Any]:
    """Parse an ``augur_telemetry`` payload (mapping or JSON string).

    A wrapper mapping carrying an ``augur_telemetry`` key is unwrapped; a
    plain mapping is taken as the telemetry itself. Malformed JSON fails
    soft to an empty mapping.
    """
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return {}
        try:
            decoded = json.loads(text)
        except (TypeError, ValueError):
            return {}
        return parse_augur_telemetry(decoded)
    if isinstance(value, Mapping):
        for key, item in value.items():
            if str(key).casefold() == TELEMETRY_KEY and item is not value:
                return parse_augur_telemetry(item)
        return {str(key): item for key, item in value.items()}
    return {}


def telemetry_from_reply(reply: Any) -> dict[str, Any]:
    """Return only the reply's ``augur_telemetry`` field as a mapping."""
    if not isinstance(reply, Mapping):
        return {}
    raw = _mapping_get(reply, TELEMETRY_KEY)
    return parse_augur_telemetry(raw) if raw is not None else {}


def _has_engine_marker(value: Any) -> bool:
    if value is None:
        return False
    text = str(value).casefold()
    return any(marker in text for marker in _ENGINE_MARKERS)


def _has_augur_key(reply: Mapping[str, Any]) -> bool:
    return any(str(key).casefold().startswith("augur_") for key in reply)


def is_augur_ready(ready_reply: Any) -> bool:
    """True when a ``GET /ready`` JSON reply carries Augur's schema."""
    if not isinstance(ready_reply, Mapping):
        return False
    for key in ("engine", "server", "service", "product", "name"):
        if _has_engine_marker(ready_reply.get(key)):
            return True
    if _has_augur_key(ready_reply):
        return True
    if _mapping_get(ready_reply, TELEMETRY_KEY) is not None:
        return True
    ready = ready_reply.get("ready")
    status = ready_reply.get("status")
    version = ready_reply.get("version")
    model = ready_reply.get("model", ready_reply.get("model_id"))
    if isinstance(ready, bool) and isinstance(version, str) and model is not None:
        return True
    return status in {"ready", "ok", "healthy"} and isinstance(version, str) and isinstance(model, str)


def is_augur_models_reply(models_reply: Any) -> bool:
    """True when ``/v1/models`` carries an Augur marker (served_by/owned_by/id)."""
    if not isinstance(models_reply, Mapping):
        return False
    for key in ("served_by", "engine", "provider", "product"):
        if _has_engine_marker(models_reply.get(key)):
            return True
    if _has_augur_key(models_reply):
        return True
    if _mapping_get(models_reply, TELEMETRY_KEY) is not None:
        return True
    data = models_reply.get("data")
    if isinstance(data, list):
        for entry in data:
            if not isinstance(entry, Mapping):
                continue
            for key in ("owned_by", "served_by", "engine", "id"):
                if _has_engine_marker(entry.get(key)):
                    return True
    return False


@dataclass(frozen=True)
class AugurCapabilities:
    """Probed capabilities and response metadata of an R4ZZ3/Augur endpoint."""

    probed: bool = False
    ready: bool | None = None
    status: str | None = None
    engine: str | None = None
    version: str | None = None
    model_id: str | None = None
    session_header: str = SESSION_HEADER
    headers: Mapping[str, Any] = field(default_factory=dict)
    telemetry: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "probed": self.probed,
            "ready": self.ready,
            "status": self.status,
            "engine": self.engine,
            "version": self.version,
            "model_id": self.model_id,
            "session_header": self.session_header,
            "headers": dict(self.headers),
            "telemetry": dict(self.telemetry),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AugurCapabilities:
        headers = data.get("headers")
        telemetry = data.get("telemetry")
        ready = data.get("ready")
        return cls(
            probed=bool(data.get("probed", False)),
            ready=ready if isinstance(ready, bool) else None,
            status=_first_str(data.get("status")),
            engine=_first_str(data.get("engine")),
            version=_first_str(data.get("version")),
            model_id=_first_str(data.get("model_id")),
            session_header=_first_str(data.get("session_header")) or SESSION_HEADER,
            headers=dict(headers) if isinstance(headers, Mapping) else {},
            telemetry=dict(telemetry) if isinstance(telemetry, Mapping) else {},
        )


def _ready_flag(ready: Mapping[str, Any], status: str | None) -> bool | None:
    flag = ready.get("ready")
    if isinstance(flag, bool):
        return flag
    if status is None:
        return None
    lowered = status.casefold()
    if lowered in {"ready", "ok", "healthy", "serving"}:
        return True
    if lowered in {"loading", "starting", "not-ready", "error", "unavailable"}:
        return False
    return None


def probe_capabilities(
    base_url: str,
    *,
    get_json: GetJson = _default_get_json,
    get_headers: GetHeaders | None = None,
    timeout_s: float = PROBE_TIMEOUT_S,
    ready_reply: Mapping[str, Any] | None = None,
    models_reply: Mapping[str, Any] | None = None,
) -> AugurCapabilities:
    """Probe Augur's /ready and /v1/models plus x-augur-* response headers.

    Every probe is optional and fails open. ``ready_reply`` and
    ``models_reply`` let discovery reuse already-fetched replies without a
    second round trip.
    """
    root = base_url.rstrip("/").removesuffix("/v1")
    ready: Mapping[str, Any] = {}
    if ready_reply is not None:
        if isinstance(ready_reply, Mapping):
            ready = ready_reply
    else:
        try:
            fetched = get_json(f"{root}{READY_PATH}", timeout_s)
            if isinstance(fetched, Mapping):
                ready = fetched
        except (OSError, ValueError, KeyError, TypeError, urllib.error.URLError):
            ready = {}

    models: Mapping[str, Any] = {}
    if models_reply is not None:
        if isinstance(models_reply, Mapping):
            models = models_reply
    else:
        try:
            fetched = get_json(f"{root}{MODELS_PATH}", timeout_s)
            if isinstance(fetched, Mapping):
                models = fetched
        except (OSError, ValueError, KeyError, TypeError, urllib.error.URLError):
            models = {}

    raw_headers: dict[str, Any] = {}
    if get_headers is not None:
        for url in (f"{root}{READY_PATH}", f"{root}{MODELS_PATH}"):
            try:
                fetched_headers = get_headers(url, timeout_s)
            except (OSError, ValueError, KeyError, TypeError, urllib.error.URLError):
                continue
            for name, value in _header_items(fetched_headers):
                raw_headers[name.casefold()] = value

    parsed_headers = parse_augur_headers(raw_headers)
    header_telemetry = (
        parse_augur_telemetry(parsed_headers["telemetry"])
        if "telemetry" in parsed_headers
        else {}
    )
    models_telemetry = telemetry_from_reply(models)
    body_telemetry = telemetry_from_reply(ready)
    telemetry = {**header_telemetry, **models_telemetry, **body_telemetry}

    engine = _first_str(
        ready.get("engine"),
        ready.get("service"),
        ready.get("server"),
        parsed_headers.get("engine"),
    )
    version = _first_str(
        ready.get("version"),
        parsed_headers.get("version"),
        models.get("version"),
    )
    model_id = _first_str(
        ready.get("model"),
        ready.get("model_id"),
        parsed_headers.get("model"),
        parsed_headers.get("model_id"),
    )
    if model_id is None:
        data = models.get("data")
        if isinstance(data, list):
            for entry in data:
                if isinstance(entry, Mapping) and _first_str(entry.get("id")):
                    model_id = str(entry["id"])
                    break
    status = _first_str(ready.get("status"))
    identified = (
        is_augur_ready(ready)
        or is_augur_models_reply(models)
        or bool(parsed_headers)
        or bool(telemetry)
    )
    return AugurCapabilities(
        probed=identified,
        ready=_ready_flag(ready, status),
        status=status,
        engine=engine,
        version=version,
        model_id=model_id,
        headers=parsed_headers,
        telemetry=telemetry,
    )


# --- request/session adapters -------------------------------------------------


def extract_session_id(headers: Any) -> str | None:
    """Return the first non-empty ``x-session-id`` header value, case-insensitive."""
    for name, value in _header_items(headers):
        if name.strip().casefold() == SESSION_HEADER:
            text = value.strip() if isinstance(value, str) else str(value).strip()
            if text:
                return text
    return None


def forward_session_headers(headers: Any) -> dict[str, str]:
    """The only caller header Augur needs forwarded: ``x-session-id``."""
    session_id = extract_session_id(headers)
    return {SESSION_HEADER: session_id} if session_id else {}


# Explicit aliases for callers that name the operation from the other side.
session_headers = forward_session_headers
response_session_headers = forward_session_headers


def request_headers(
    incoming: Any = None,
    *,
    base: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Merge forwarded ``x-session-id`` into a request header mapping."""
    merged = {str(name): str(value) for name, value in (base or {}).items()}
    merged.update(forward_session_headers(incoming))
    return merged


augur_request_headers = request_headers


def parse_augur_response(*, headers: Any = None, body: Any = None) -> dict[str, Any]:
    """Parse x-augur-* headers, augur_telemetry, and session id from a reply."""
    return {
        "headers": parse_augur_headers(headers),
        "telemetry": telemetry_from_reply(body),
        "session_id": extract_session_id(headers),
    }


# --- SSE keep-alive passthrough --------------------------------------------

def _line_text(line: bytes | str) -> str:
    if isinstance(line, (bytes, bytearray)):
        return bytes(line).decode("utf-8", "replace")
    return str(line)


def _strip_eol(line: bytes | str) -> str:
    return _line_text(line).rstrip("\r\n")


def is_sse_comment(line: bytes | str) -> bool:
    """True for SSE comment lines (including ``: keep-alive`` heartbeats)."""
    return _strip_eol(line).lstrip().startswith(":")


def sse_comment(line: bytes | str) -> str | None:
    """Return the comment text after ``:``, or None when this is not a comment."""
    text = _strip_eol(line).lstrip()
    if not text.startswith(":"):
        return None
    return text[1:].strip()


def is_keepalive_comment(line: bytes | str) -> bool:
    """True for ``: keep-alive`` and equivalent heartbeat comment lines."""
    text = sse_comment(line)
    if text is None:
        return False
    return text.casefold().replace("_", "-").replace(" ", "-") in {
        "keep-alive", "keepalive", "ping", "heartbeat",
    }


def sse_comment_frame(line: bytes | str) -> str:
    """Render a comment line as a complete blank-line-terminated SSE frame."""
    text = _strip_eol(line).lstrip()
    if not text.startswith(":"):
        return text + "\n\n"
    return text + "\n\n"


def iter_sse_lines(stream: Iterable[bytes | str]) -> Iterator[str]:
    """Yield SSE lines unchanged, preserving comments such as ``: keep-alive``.

    Line endings normalize to ``\\n`` and a missing trailing newline is added
    so a downstream writer never joins two frames. Comment lines are passed
    through verbatim instead of being parsed as data or dropped.
    """
    for raw in stream:
        text = _line_text(raw)
        if text.endswith("\r\n"):
            text = text[:-2] + "\n"
        elif text.endswith("\r"):
            text = text[:-1] + "\n"
        elif not text.endswith("\n"):
            text += "\n"
        yield text


def pass_through_sse(stream: Iterable[bytes | str]) -> Iterator[str]:
    """Alias for :func:`iter_sse_lines`: every upstream line, comments included."""
    return iter_sse_lines(stream)


def relay_sse(stream: Iterable[bytes | str], send: Callable[[str], None]) -> None:
    """Forward an SSE stream to ``send`` line by line, keeping comment frames."""
    for line in iter_sse_lines(stream):
        send(line)


@dataclass(frozen=True)
class SSEEvent:
    """One parsed SSE item: a data frame or a standalone comment heartbeat."""

    kind: str
    raw: str
    data: str | None = None
    comment: str | None = None


def iter_sse_events(stream: Iterable[bytes | str]) -> Iterator[SSEEvent]:
    """Parse SSE lines into data events while surfacing comment heartbeats.

    Comment lines (notably ``: keep-alive``) become standalone
    ``kind="comment"`` events and are never treated as malformed data. A
    frame's ``data:`` lines are joined with newlines in ``event.data``.
    """
    data_lines: list[str] = []
    raw_lines: list[str] = []
    for line in iter_sse_lines(stream):
        stripped = line.rstrip("\n")
        if not stripped:
            if raw_lines:
                yield SSEEvent(
                    kind="data" if data_lines else "other",
                    raw="".join(raw_lines),
                    data="\n".join(data_lines) if data_lines else None,
                )
                data_lines, raw_lines = [], []
            continue
        if stripped.startswith(":"):
            yield SSEEvent(
                kind="comment",
                raw=line,
                comment=stripped[1:].strip(),
            )
            continue
        raw_lines.append(line)
        if stripped.startswith("data:"):
            data_lines.append(stripped[5:].lstrip())
    if raw_lines:
        yield SSEEvent(
            kind="data" if data_lines else "other",
            raw="".join(raw_lines),
            data="\n".join(data_lines) if data_lines else None,
        )
