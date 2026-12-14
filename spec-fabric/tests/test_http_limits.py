"""Unit tests for specfabric.http_limits.LimitedHandler.read_object — the HTTP
request-admission trust boundary in front of the verify front door. This module
is a byte-identical copy of hccomposer.http_limits (which gained the same suite
in the composer package); the spec-fabric copy itself had no tests. No live
server: a stub headers/rfile feeds the validator directly, so the
Content-Length, body-JSON, messages and max_tokens guards are checked without a
socket."""
import pytest
from specfabric.http_limits import MAX_BODY, LimitedHandler


def _error():
    box = {}

    def error(code, msg):
        box["code"] = code
        return ValueError(msg)

    return error, box


class _Headers:
    def __init__(self, lengths, transfer):
        self._lengths = lengths
        self._transfer = transfer

    def get_all(self, name, default=()):
        k = name.lower()
        if k == "content-length":
            return list(self._lengths)
        if k == "transfer-encoding":
            return ["chunked"] if self._transfer else []
        return list(default)

    def __contains__(self, name):
        return name.lower() == "transfer-encoding" and self._transfer


class _RFile:
    def __init__(self, body):
        self._body = body

    def read(self, n):
        return self._body[:n]


def _handler(lengths, body, transfer=False):
    class _Stub:
        pass

    h = _Stub()
    h.headers = _Headers(lengths, transfer)
    h.rfile = _RFile(body)
    return h


def _call(lengths, body, transfer=False):
    error, box = _error()
    try:
        return LimitedHandler.read_object(_handler(lengths, body, transfer), error), None
    except ValueError:
        return None, box.get("code")


VALID = b'{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":4}'


def test_valid_body_returns_object():
    body, code = _call([str(len(VALID))], VALID)
    assert code is None
    assert body == {"model": "m", "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 4}


def test_empty_object_is_accepted():
    body = b"{}"
    out, code = _call([str(len(body))], body)
    assert code is None and out == {}


@pytest.mark.parametrize("lengths,transfer", [
    ([], False),
    (["5", "5"], False),
    (["abc"], False),
    (["0"], False),
    (["-1"], False),
    (["99999999999"], False),
    ([str(len(VALID))], True),
])
def test_bad_content_length_rejected(lengths, transfer):
    _, code = _call(lengths, VALID, transfer)
    assert code in (400, 413)


def test_oversize_length_is_413():
    _, code = _call([str(MAX_BODY + 1)], VALID)
    assert code == 413


def test_incomplete_body_rejected():
    _, code = _call(["100"], b'{"a":1}')
    assert code == 400


@pytest.mark.parametrize("body", [
    b"not json",
    b"[1,2]",
    b'{"model":5}',
    b'{"messages":"x"}',
    b'{"messages":[]}',
    b'{"messages":[{"role":"user"},"str"]}',
    b'{"max_tokens":true}',
    b'{"max_tokens":0}',
    b'{"max_tokens":999999999999}',
])
def test_bad_body_rejected(body):
    _, code = _call([str(len(body))], body)
    assert code == 400
